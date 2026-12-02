//! Request-scoped capability planning using bounded decisions. The caller owns permissions and execution.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

const MAX_TOOLS: usize = 128;
const MAX_FAMILIES: usize = 16;
const MAX_TASK_BYTES: usize = 8192;
const MAX_DESCRIPTION_BYTES: usize = 512;

fn names(value: &Value) -> Result<BTreeSet<String>> {
    let array = value.as_array().context("expected name array")?;
    ensure!(array.len() <= MAX_TOOLS, "too many names");
    let mut result = BTreeSet::new();
    for v in array {
        let n = v.as_str().context("invalid name")?;
        ensure!(
            !n.is_empty()
                && n.len() <= 128
                && n.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)),
            "invalid name"
        );
        ensure!(result.insert(n.to_owned()), "duplicate name");
    }
    Ok(result)
}

pub struct ToolPlan {
    tools: Vec<Value>,
    mandatory: BTreeSet<String>,
    families: BTreeMap<String, BTreeSet<String>>,
    pub decision: Value,
}
impl ToolPlan {
    pub fn prepare(input: &Value) -> Result<Self> {
        let model = input["model"].as_str().context("model required")?;
        let task = input["task"].as_str().context("task required")?;
        ensure!(
            !model.is_empty() && model.len() <= 256 && !model.chars().any(char::is_control),
            "invalid model"
        );
        ensure!(
            !task.trim().is_empty() && task.len() <= MAX_TASK_BYTES,
            "invalid task"
        );
        let allowed = names(&input["allowed_tools"])?;
        let mandatory = names(&input["required_tools"])?;
        ensure!(mandatory.is_subset(&allowed), "required tool not allowed");
        let definitions = input["tools"].as_array().context("tools required")?;
        ensure!(
            !allowed.is_empty() && definitions.len() <= MAX_TOOLS,
            "invalid tool catalogue size"
        );
        let mut seen = BTreeSet::new();
        let mut tools = Vec::new();
        for tool in definitions {
            ensure!(tool["type"] == "function", "only function tools supported");
            let n = tool["function"]["name"]
                .as_str()
                .context("function name required")?;
            ensure!(seen.insert(n.to_owned()), "duplicate tool definition");
            if allowed.contains(n) {
                tools.push(tool.clone());
            }
        }
        ensure!(allowed.is_subset(&seen), "allowed tool definition missing");
        let groups = input["families"].as_array().context("families required")?;
        ensure!(
            !groups.is_empty() && groups.len() <= MAX_FAMILIES,
            "invalid family count"
        );
        let mut questions = Map::new();
        let mut families = BTreeMap::new();
        let mut covered = mandatory.clone();
        for (i, g) in groups.iter().enumerate() {
            let desc = g["description"]
                .as_str()
                .context("family description required")?;
            ensure!(
                !desc.trim().is_empty() && desc.len() <= MAX_DESCRIPTION_BYTES,
                "invalid family description"
            );
            let members = names(&g["tools"])?;
            ensure!(
                !members.is_empty() && members.is_subset(&allowed),
                "family contains unauthorized or missing tools"
            );
            covered.extend(members.iter().cloned());
            let id = format!("family_{i}");
            questions.insert(id.clone(), json!({"type":"noul","instructions":format!("Is this capability family needed to complete the user's task, including any requested subtask? {desc}")}));
            families.insert(id, members);
        }
        ensure!(
            covered == allowed,
            "every allowed tool must belong to a family or be required"
        );
        Ok(Self {
            tools,
            mandatory,
            families,
            decision: json!({"model":model,"state":task,"questions":questions}),
        })
    }

    pub fn resolve(&self, answer: Option<&Value>) -> Value {
        let mut chosen = self.mandatory.clone();
        let mut reason = "decision_unavailable";
        let mut narrowed = false;
        if let Some(answer) = answer {
            if let Some(answers) = answer["answers"].as_object() {
                if answers.len() == self.families.len()
                    && self.families.keys().all(|id| answers.contains_key(id))
                {
                    let mut valid = true;
                    let mut positive = false;
                    for (id, members) in &self.families {
                        match answers[id]["noul"]
                            .as_f64()
                            .filter(|p| (0.0..=1.0).contains(p))
                        {
                            Some(p) if p >= 0.8 => {
                                positive = true;
                                chosen.extend(members.iter().cloned());
                            }
                            Some(p) if p <= 0.2 => {}
                            _ => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if valid && positive {
                        narrowed = true;
                        reason = "bounded_family_decision";
                    } else {
                        reason = "ambiguous_or_no_positive_family";
                    }
                } else {
                    reason = "incomplete_decisions";
                }
            } else {
                reason = "invalid_decision_response";
            }
        }
        let selected: Vec<_> = self
            .tools
            .iter()
            .filter(|t| !narrowed || chosen.contains(t["function"]["name"].as_str().unwrap_or("")))
            .cloned()
            .collect();
        let full_bytes = serde_json::to_vec(&self.tools).map_or(0, |v| v.len());
        let selected_bytes = serde_json::to_vec(&selected).map_or(0, |v| v.len());
        json!({"schema":"twarok.tool_plan.v1","status":if narrowed {"selected"} else {"fallback_all_allowed"},"reason":reason,
            "tools":selected,"allowed_tool_count":self.tools.len(),"selected_tool_count":selected.len(),
            "full_schema_bytes":full_bytes,"selected_schema_bytes":selected_bytes,
            "decision_usage":answer.and_then(|a| a.get("usage")),"net_token_savings":null,
            "note":"Prompt exposure only; caller must enforce permissions and may request additional allowed tools. Probabilities are not calibrated guarantees."})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Value {
        json!({"model":"decision-model","task":"inspect source","allowed_tools":["read","edit","search","render"],"required_tools":["search"],
          "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}},{"type":"function","function":{"name":"edit"}},{"type":"function","function":{"name":"search"}},{"type":"function","function":{"name":"render"}},{"type":"function","function":{"name":"private"}}],
          "families":[{"description":"read or edit source code","tools":["read","edit"]},{"description":"render graphics","tools":["render"]}]})
    }
    #[test]
    fn selects_relevant_family_preserving_required_and_schema() {
        let p = ToolPlan::prepare(&request()).unwrap();
        let answer = json!({"answers":{"family_0":{"noul":0.95},"family_1":{"noul":0.05}},"usage":{"input_tokens":24,"output_tokens":0}});
        let r = p.resolve(Some(&answer));
        assert_eq!(r["status"], "selected");
        assert_eq!(r["selected_tool_count"], 3);
        assert_eq!(r["tools"][0], request()["tools"][0]);
        assert!(
            r["selected_schema_bytes"].as_u64().unwrap() < r["full_schema_bytes"].as_u64().unwrap()
        );
        assert!(r["net_token_savings"].is_null());
    }
    #[test]
    fn ambiguity_missing_and_no_positive_preserve_all_allowed() {
        let p = ToolPlan::prepare(&request()).unwrap();
        for response in [
            None,
            Some(json!({"answers":{"family_0":{"noul":0.95},"family_1":{"noul":0.5}}})),
            Some(json!({"answers":{"family_0":{"noul":0.01},"family_1":{"noul":0.01}}})),
            Some(json!({"answers":{"family_0":{"noul":0.95}}})),
            Some(json!({"answers":{"family_0":{"noul":1.5},"family_1":{"noul":0.01}}})),
        ] {
            let r = p.resolve(response.as_ref());
            assert_eq!(r["status"], "fallback_all_allowed");
            assert_eq!(r["selected_tool_count"], 4);
            assert!(!r["tools"].to_string().contains("private"));
        }
    }
    #[test]
    fn rejects_incomplete_catalogue_and_unallowed_family() {
        let mut r = request();
        r["families"][0]["tools"] = json!(["private"]);
        assert!(ToolPlan::prepare(&r).is_err());
        let mut r = request();
        r["families"][0]["tools"] = json!(["read"]);
        assert!(ToolPlan::prepare(&r).is_err());
        let mut r = request();
        r["required_tools"] = json!(["private"]);
        assert!(ToolPlan::prepare(&r).is_err());
    }
}

#[cfg(test)]
mod exposure_benchmark {
    use super::*;

    /// Reproducible synthetic catalogue. Measures serialized schemas, not model tokens or quality.
    #[test]
    fn hundred_tool_catalogue_schema_bytes() {
        let mut tools = Vec::new();
        let mut allowed = Vec::new();
        let mut families = Vec::new();
        let mut answers = Map::new();
        for family in 0..10 {
            let mut members = Vec::new();
            for index in 0..10 {
                let name = format!("family_{family}_tool_{index}");
                members.push(name.clone());
                allowed.push(name.clone());
                tools.push(json!({"type":"function","function":{"name":name,"description":format!("Perform operation {index} in capability family {family}."),"parameters":{"type":"object","properties":{"path":{"type":"string","description":"Input path"},"options":{"type":"object","description":"Operation options"}},"required":["path"],"additionalProperties":false}}}));
            }
            families.push(
                json!({"description":format!("Operations in family {family}"),"tools":members}),
            );
            answers.insert(
                format!("family_{family}"),
                json!({"noul":if family==3{0.95}else{0.05}}),
            );
        }
        let request = json!({"model":"decision-model","task":"operation in family 3","tools":tools,"allowed_tools":allowed,"required_tools":[],"families":families});
        let plan = ToolPlan::prepare(&request).unwrap();
        let result = plan.resolve(Some(&json!({"answers":answers})));
        assert_eq!(result["selected_tool_count"], 10);
        let full = result["full_schema_bytes"].as_u64().unwrap();
        let selected = result["selected_schema_bytes"].as_u64().unwrap();
        let decision_bytes = serde_json::to_vec(&plan.decision).unwrap().len();
        println!("SCHEMA_EXPOSURE full={full} selected={selected} decision_request_bytes={decision_bytes} tools=100->10; model tokens/latency/quality not measured");
        assert!(selected + (decision_bytes as u64) < full);
    }
}
