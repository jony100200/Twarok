//! Measured expert placement and prefetch policy, with bounded reusable evidence.
//! A caller supplies comparable, paired trials with verified output and memory
//! measurements. This module does not launch models or infer benchmark provenance.
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::Path,
};

pub const SHARE_SCALE: u32 = 65_536;
pub const MAX_PREFETCH: u32 = 64;
pub const TRIALS: usize = 3;
const MAX_CANDIDATES: usize = 32;
const MAX_PROFILE_BYTES: u64 = 16 * 1024;
const VERSION: &str = "twarok-expert-tuning-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Policy {
    pub share_q16: u32,
    pub prefetch: u32,
}

impl Policy {
    fn valid(self) -> bool {
        self.share_q16 <= SHARE_SCALE && self.prefetch <= MAX_PREFETCH
    }

    pub fn cpu_share(self) -> f32 {
        self.share_q16 as f32 / SHARE_SCALE as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    pub elapsed_us: u64,
    pub peak_host_bytes: u64,
    pub peak_device_bytes: u64,
    pub output_matches: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub policy: Policy,
    pub trials: [Trial; TRIALS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub host_bytes: u64,
    pub device_bytes: u64,
}

/// Lowercase SHA-256 fingerprints of complete model contents, backend/runtime
/// closure, hardware/driver configuration and workload/settings respectively.
/// The workload fingerprint must include route mode, context, batch, cache
/// budgets, sampling, token counts, warmup protocol and any other fixed settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub model: String,
    pub backend: String,
    pub hardware: String,
    pub workload: String,
    pub limits: Limits,
}

impl Scope {
    fn valid(&self) -> bool {
        [&self.model, &self.backend, &self.hardware, &self.workload]
            .iter()
            .all(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
            && self.limits.host_bytes > 0
            && self.limits.device_bytes > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    InsufficientBaseline,
    KeepBaseline(Policy),
    MeasuredCandidate(Policy),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evidence {
    pub scope: Scope,
    pub baseline: Candidate,
    pub candidates: Vec<Candidate>,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn eligible(c: &Candidate, limits: Limits) -> bool {
    c.policy.valid()
        && c.trials.iter().all(|t| {
            t.elapsed_us > 0
                && t.peak_host_bytes > 0
                && t.peak_device_bytes > 0
                && t.output_matches
                && t.peak_host_bytes <= limits.host_bytes
                && t.peak_device_bytes <= limits.device_bytes
        })
}

fn median_elapsed(c: &Candidate) -> u64 {
    let mut values = c.trials.map(|t| t.elapsed_us);
    values.sort_unstable();
    values[1]
}

impl Evidence {
    /// Reject ambiguous duplicate policies and malformed scopes rather than
    /// selecting a favorable sample out of duplicate measurements.
    fn validate(&self) -> io::Result<()> {
        if !self.scope.valid()
            || !self.baseline.policy.valid()
            || self.candidates.len() > MAX_CANDIDATES
        {
            return Err(invalid("invalid tuning scope or candidate count"));
        }
        let mut seen = BTreeSet::from([self.baseline.policy]);
        for c in &self.candidates {
            if !c.policy.valid() || !seen.insert(c.policy) {
                return Err(invalid("duplicate or invalid tuning policy"));
            }
        }
        Ok(())
    }

    /// Require a 5% median elapsed-time reduction and no paired trial more
    /// than 2% slower. Prefer smaller prefetch depth, then lower CPU share
    /// when timings tie. Integer comparisons avoid floating-point overflow.
    pub fn choose(&self) -> io::Result<Selection> {
        self.validate()?;
        let baseline = &self.baseline;
        let limits = self.scope.limits;
        if !eligible(baseline, limits) {
            return Ok(Selection::InsufficientBaseline);
        }
        let base = median_elapsed(baseline) as u128;
        let mut best: Option<(u64, u32, u32)> = None;
        for c in &self.candidates {
            if !eligible(c, limits) {
                continue;
            }
            let median = median_elapsed(c);
            if (median as u128) * 100 > base * 95
                || c.trials
                    .iter()
                    .zip(&baseline.trials)
                    .any(|(a, b)| (a.elapsed_us as u128) * 100 > (b.elapsed_us as u128) * 102)
            {
                continue;
            }
            let key = (median, c.policy.prefetch, c.policy.share_q16);
            if best.is_none_or(|old| key < old) {
                best = Some(key);
            }
        }
        Ok(match best {
            Some((_, prefetch, share_q16)) => Selection::MeasuredCandidate(Policy {
                share_q16,
                prefetch,
            }),
            None => Selection::KeepBaseline(baseline.policy),
        })
    }

    /// Serialize complete evidence, not just the winning settings. No paths,
    /// prompt text, machine names or account data are stored in a profile.
    pub fn encode(&self) -> io::Result<String> {
        self.validate()?;
        let s = &self.scope;
        let mut out = format!(
            "{VERSION}\n{} {} {} {} {} {}\n{}\n",
            s.model,
            s.backend,
            s.hardware,
            s.workload,
            s.limits.host_bytes,
            s.limits.device_bytes,
            self.candidates.len()
        );
        for c in std::iter::once(&self.baseline).chain(&self.candidates) {
            out.push_str(&format!("{} {}", c.policy.share_q16, c.policy.prefetch));
            for t in c.trials {
                out.push_str(&format!(
                    " {} {} {} {}",
                    t.elapsed_us,
                    t.peak_host_bytes,
                    t.peak_device_bytes,
                    u8::from(t.output_matches)
                ));
            }
            out.push('\n');
        }
        Ok(out)
    }

    pub fn decode(input: &str) -> io::Result<Self> {
        if input.len() as u64 > MAX_PROFILE_BYTES || !input.is_ascii() {
            return Err(invalid("oversized or non-ASCII profile"));
        }
        let mut words = input.split_ascii_whitespace();
        if words.next() != Some(VERSION) {
            return Err(invalid("unsupported profile version"));
        }
        fn field<'a>(w: &mut impl Iterator<Item = &'a str>) -> io::Result<&'a str> {
            w.next().ok_or_else(|| invalid("truncated tuning profile"))
        }
        fn number<'a, T: std::str::FromStr>(
            w: &mut impl Iterator<Item = &'a str>,
        ) -> io::Result<T> {
            field(w)?
                .parse()
                .map_err(|_| invalid("invalid tuning number"))
        }
        fn candidate<'a>(w: &mut impl Iterator<Item = &'a str>) -> io::Result<Candidate> {
            let policy = Policy {
                share_q16: number(w)?,
                prefetch: number(w)?,
            };
            let mut trials = [Trial {
                elapsed_us: 0,
                peak_host_bytes: 0,
                peak_device_bytes: 0,
                output_matches: false,
            }; TRIALS];
            for t in &mut trials {
                t.elapsed_us = number(w)?;
                t.peak_host_bytes = number(w)?;
                t.peak_device_bytes = number(w)?;
                t.output_matches = match field(w)? {
                    "0" => false,
                    "1" => true,
                    _ => return Err(invalid("invalid parity field")),
                };
            }
            Ok(Candidate { policy, trials })
        }
        let scope = Scope {
            model: field(&mut words)?.to_owned(),
            backend: field(&mut words)?.to_owned(),
            hardware: field(&mut words)?.to_owned(),
            workload: field(&mut words)?.to_owned(),
            limits: Limits {
                host_bytes: number(&mut words)?,
                device_bytes: number(&mut words)?,
            },
        };
        let count: usize = number(&mut words)?;
        if count > MAX_CANDIDATES {
            return Err(invalid("too many tuning candidates"));
        }
        let baseline = candidate(&mut words)?;
        let mut candidates = Vec::with_capacity(count);
        for _ in 0..count {
            candidates.push(candidate(&mut words)?);
        }
        if words.next().is_some() {
            return Err(invalid("unexpected trailing profile data"));
        }
        let result = Self {
            scope,
            baseline,
            candidates,
        };
        result.validate()?;
        // Reject noncanonical or truncated encodings, including missing final
        // newline. Persisted profiles are generated only by encode().
        if result.encode()? != input {
            return Err(invalid("noncanonical profile"));
        }
        Ok(result)
    }

    /// Publish only valid, measured winners. Create a unique sibling temporary
    /// file and hard-link it into place: readers see complete content, and
    /// concurrent writers cannot overwrite a previously published profile.
    /// Filesystems without hard-link support fail without publishing.
    pub fn save_new(&self, path: &Path) -> io::Result<()> {
        if !matches!(self.choose()?, Selection::MeasuredCandidate(_)) {
            return Err(invalid("no qualified improvement to persist"));
        }
        let content = self.encode()?;
        let name = path
            .file_name()
            .ok_or_else(|| invalid("missing profile name"))?;
        let mut temporary = name.to_os_string();
        temporary.push(format!(".{}.tmp", std::process::id()));
        let tmp = path.with_file_name(temporary);
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let result = (|| {
            f.write_all(content.as_bytes())?;
            f.sync_all()?;
            drop(f);
            fs::hard_link(&tmp, path)?;
            Ok(())
        })();
        let cleanup = fs::remove_file(&tmp);
        result.and(cleanup)
    }

    /// Scope equality and all acceptance gates are checked again at reuse.
    /// Never trust a saved winning value or silently apply an older profile.
    pub fn read(path: &Path) -> io::Result<Self> {
        let mut input = String::new();
        File::open(path)?
            .take(MAX_PROFILE_BYTES + 1)
            .read_to_string(&mut input)?;
        Self::decode(&input)
    }

    pub fn load_matching(path: &Path, scope: &Scope) -> io::Result<Policy> {
        let evidence = Self::read(path)?;
        if &evidence.scope != scope {
            return Err(invalid("tuning profile scope mismatch"));
        }
        match evidence.choose()? {
            Selection::MeasuredCandidate(policy) => Ok(policy),
            _ => Err(invalid("no qualified policy in saved evidence")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope() -> Scope {
        Scope {
            model: "a".repeat(64),
            backend: "b".repeat(64),
            hardware: "c".repeat(64),
            workload: "d".repeat(64),
            limits: Limits {
                host_bytes: 1024,
                device_bytes: 1024,
            },
        }
    }

    fn c(share: u32, prefetch: u32, times: [u64; TRIALS]) -> Candidate {
        Candidate {
            policy: Policy {
                share_q16: share,
                prefetch,
            },
            trials: times.map(|elapsed_us| Trial {
                elapsed_us,
                peak_host_bytes: 100,
                peak_device_bytes: 100,
                output_matches: true,
            }),
        }
    }

    fn evidence(candidates: Vec<Candidate>) -> Evidence {
        Evidence {
            scope: scope(),
            baseline: c(0, 0, [1000; TRIALS]),
            candidates,
        }
    }

    #[test]
    fn joint_search_chooses_faster_policy() {
        let e = evidence(vec![
            c(16384, 0, [960; TRIALS]),
            c(0, 2, [900; TRIALS]),
            c(16384, 2, [850; TRIALS]),
        ]);
        assert_eq!(
            e.choose().unwrap(),
            Selection::MeasuredCandidate(Policy {
                share_q16: 16384,
                prefetch: 2
            })
        );
    }

    #[test]
    fn rejects_noise_and_tail_latency() {
        let e = evidence(vec![
            c(8192, 0, [990; TRIALS]),
            c(16384, 2, [800, 800, 1030]),
        ]);
        assert_eq!(
            e.choose().unwrap(),
            Selection::KeepBaseline(e.baseline.policy)
        );
    }

    #[test]
    fn rejects_parity_failure_and_missing_or_excess_memory() {
        let mut a = c(8192, 1, [800; TRIALS]);
        a.trials[1].output_matches = false;
        let mut b = c(16384, 2, [700; TRIALS]);
        b.trials[0].peak_host_bytes = 1025;
        let mut d = c(32768, 4, [600; TRIALS]);
        d.trials[2].peak_device_bytes = 0;
        let e = evidence(vec![a, b, d]);
        assert_eq!(
            e.choose().unwrap(),
            Selection::KeepBaseline(e.baseline.policy)
        );
    }

    #[test]
    fn invalid_baseline_never_authorizes_tuning() {
        let mut e = evidence(vec![c(16384, 2, [800; TRIALS])]);
        e.baseline.trials[0].elapsed_us = 0;
        assert_eq!(e.choose().unwrap(), Selection::InsufficientBaseline);
    }

    #[test]
    fn deterministic_ties_and_overflow_safety() {
        let e = evidence(vec![
            c(8192, 4, [800; TRIALS]),
            c(16384, 2, [800; TRIALS]),
            c(8192, 2, [800; TRIALS]),
        ]);
        assert_eq!(
            e.choose().unwrap(),
            Selection::MeasuredCandidate(Policy {
                share_q16: 8192,
                prefetch: 2
            })
        );
        let mut e = evidence(vec![c(SHARE_SCALE, MAX_PREFETCH, [u64::MAX / 2; TRIALS])]);
        e.baseline = c(0, 0, [u64::MAX; TRIALS]);
        assert!(matches!(
            e.choose().unwrap(),
            Selection::MeasuredCandidate(_)
        ));
    }

    #[test]
    fn rejects_duplicate_and_out_of_range_policies() {
        let a = c(8192, 1, [800; TRIALS]);
        assert!(evidence(vec![a, a]).choose().is_err());
        assert!(evidence(vec![c(0, 65, [800; TRIALS])]).choose().is_err());
        assert!(evidence(vec![c(SHARE_SCALE + 1, 0, [800; TRIALS])])
            .choose()
            .is_err());
    }

    #[test]
    fn scope_and_profile_validation() {
        let e = evidence(vec![c(16384, 2, [800; TRIALS])]);
        let raw = e.encode().unwrap();
        assert_eq!(Evidence::decode(&raw).unwrap(), e);
        assert!(Evidence::decode(raw.trim_end()).is_err());
        assert!(Evidence::decode(&(raw.clone() + "extra")).is_err());
        assert!(Evidence::decode(&raw.replace(VERSION, "old")).is_err());
        assert!(Evidence::decode(&"a".repeat(MAX_PROFILE_BYTES as usize + 1)).is_err());
        let mut bad = e.clone();
        bad.scope.model = "private/path".into();
        assert!(bad.encode().is_err());
    }

    #[test]
    fn atomic_new_profile_reuse_and_scope_mismatch() {
        let dir = std::env::temp_dir().join(format!("expert-tuning-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("profile");
        let e = evidence(vec![c(16384, 2, [800; TRIALS])]);
        e.save_new(&path).unwrap();
        assert_eq!(
            Evidence::load_matching(&path, &e.scope).unwrap(),
            e.candidates[0].policy
        );
        let before = fs::read(&path).unwrap();
        assert!(e.save_new(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), before);
        for field in 0..5 {
            let mut wrong = e.scope.clone();
            match field {
                0 => wrong.model = "e".repeat(64),
                1 => wrong.backend = "e".repeat(64),
                2 => wrong.hardware = "e".repeat(64),
                3 => wrong.workload = "e".repeat(64),
                _ => wrong.limits.host_bytes -= 1,
            }
            assert!(Evidence::load_matching(&path, &wrong).is_err());
        }
        fs::write(&path, &before[..before.len() - 1]).unwrap();
        assert!(Evidence::load_matching(&path, &e.scope).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_unqualified_profile_publication() {
        let path =
            std::env::temp_dir().join(format!("expert-tuning-no-winner-{}", std::process::id()));
        assert!(!path.exists());
        assert!(evidence(vec![]).save_new(&path).is_err());
        assert!(!path.exists());
    }
}
