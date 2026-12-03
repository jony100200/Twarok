use std::{fs, process::Command};
use twarok::expert_tuning::{Candidate, Evidence, Limits, Policy, Scope, Trial, TRIALS};

#[test]
fn expert_tune_selects_and_persists_offline() {
    let dir = std::env::temp_dir().join(format!("twarok-expert-tune-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let evidence_path = dir.join("evidence");
    let profile = dir.join("profile");
    let make = |share_q16, prefetch, elapsed_us| Candidate {
        policy: Policy {
            share_q16,
            prefetch,
        },
        trials: [Trial {
            elapsed_us,
            peak_host_bytes: 100,
            peak_device_bytes: 100,
            output_matches: true,
        }; TRIALS],
    };
    let evidence = Evidence {
        scope: Scope {
            model: "a".repeat(64),
            backend: "b".repeat(64),
            hardware: "c".repeat(64),
            workload: "d".repeat(64),
            limits: Limits {
                host_bytes: 1024,
                device_bytes: 1024,
            },
        },
        baseline: make(0, 0, 1000),
        candidates: vec![make(16384, 2, 850)],
    };
    fs::write(&evidence_path, evidence.encode().unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("expert-tune")
        .arg(&evidence_path)
        .arg("--save-profile")
        .arg(&profile)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["status"], "measured_candidate");
    assert_eq!(
        report["flags"],
        serde_json::json!(["--moe-cache-cpu-share", "0.25", "--moe-prefetch", "2"])
    );
    assert_eq!(
        Evidence::load_matching(&profile, &evidence.scope).unwrap(),
        evidence.candidates[0].policy
    );
    fs::remove_dir_all(dir).unwrap();
}
