//! Header-only validation of versioned tiled-code tensor extensions.
use super::trellis_math::{coded_bytes, descriptor_valid, FIRST_TYPE, LAST_TYPE, VERSION};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const MAX_HEADERS: usize = 16_384;
const MAX_BANDS: u32 = 1024;

#[derive(Default)]
pub(super) struct Headers {
    pub version: Option<u32>,
    pub descriptors: BTreeMap<String, Vec<i32>>,
    pub output_bands: Option<u32>,
    pub embed_bands: Option<u32>,
    tensors: BTreeMap<String, Tensor>,
}

struct Tensor {
    kind: u32,
    shape: Vec<u64>,
    offset: u64,
    bytes: u64,
}

impl Headers {
    pub fn metadata_valid(&self) -> Result<()> {
        if self.version.is_none() {
            ensure!(
                self.descriptors.is_empty()
                    && self.output_bands.is_none()
                    && self.embed_bands.is_none(),
                "trellis metadata without version"
            );
        } else {
            ensure!(self.version == Some(VERSION), "unsupported trellis version");
            for n in [self.output_bands, self.embed_bands].into_iter().flatten() {
                ensure!((1..=MAX_BANDS).contains(&n), "invalid trellis band count");
            }
            ensure!(
                self.descriptors.len() <= MAX_HEADERS,
                "too many trellis descriptors"
            );
        }
        Ok(())
    }

    pub fn size(&self, name: &str, kind: u32, shape: &[u64]) -> Result<Option<u64>> {
        if !(FIRST_TYPE..=LAST_TYPE).contains(&kind) {
            return Ok(None);
        }
        let v = self
            .version
            .context("coded tensor without trellis.version")?;
        ensure!(
            name.ends_with(".weight"),
            "coded tensor must be a weight matrix"
        );
        Ok(Some(
            coded_bytes(v, kind, shape).context("invalid trellis coded matrix size")?,
        ))
    }

    pub fn record(
        &mut self,
        name: &str,
        kind: u32,
        shape: &[u64],
        offset: u64,
        bytes: Option<u64>,
    ) -> Result<()> {
        if self.version.is_none() {
            return Ok(());
        }
        // Record extension tensors and the ordinary head names needed to
        // detect conflicting banded/unbanded representations.
        if (FIRST_TYPE..=LAST_TYPE).contains(&kind)
            || name.contains(".trellis_")
            || name.starts_with("output.band")
            || name.starts_with("token_embd.band")
            || matches!(
                name,
                "output.weight"
                    | "token_embd.weight"
                    | "output.vocab_gather"
                    | "token_embd.vocab_gather"
            )
        {
            ensure!(
                self.tensors.len() < MAX_HEADERS,
                "too many trellis tensor headers"
            );
            let bytes = bytes.context("unknown trellis-associated tensor size")?;
            ensure!(bytes > 0, "empty trellis-associated tensor");
            self.tensors.insert(
                name.to_owned(),
                Tensor {
                    kind,
                    shape: shape.to_vec(),
                    offset,
                    bytes,
                },
            );
        }
        Ok(())
    }

    fn side(
        &self,
        name: &str,
        kind: u32,
        dim: u64,
        required: bool,
        used: &mut BTreeSet<String>,
    ) -> Result<()> {
        if let Some(t) = self.tensors.get(name) {
            ensure!(
                t.kind == kind && t.shape == [dim],
                "invalid trellis side tensor shape/type: {name}"
            );
            used.insert(name.to_owned());
        } else {
            ensure!(!required, "missing trellis side tensor: {name}");
        }
        Ok(())
    }

    pub fn finish(
        self,
        file_bytes: u64,
        data_offset: u64,
        alignment: u64,
    ) -> Result<Option<Value>> {
        if self.version.is_none() {
            return Ok(None);
        }
        let mut ranges = Vec::with_capacity(self.tensors.len());
        for t in self.tensors.values() {
            ensure!(t.offset % alignment == 0, "unaligned trellis tensor");
            let start = data_offset
                .checked_add(t.offset)
                .context("trellis offset overflow")?;
            let end = start
                .checked_add(t.bytes)
                .context("trellis range overflow")?;
            ensure!(end <= file_bytes, "trellis tensor extends past file");
            ranges.push((start, end));
        }
        ranges.sort_unstable();
        ensure!(
            ranges.windows(2).all(|w| w[0].1 <= w[1].0),
            "overlapping trellis tensor ranges"
        );
        let mut used = BTreeSet::new();
        let mut used_desc = BTreeSet::new();
        let mut count = 0u64;
        let mut coded_total = 0u64;
        for (name, t) in &self.tensors {
            if !(FIRST_TYPE..=LAST_TYPE).contains(&t.kind) {
                continue;
            }
            let base = name
                .strip_suffix(".weight")
                .context("invalid coded weight name")?;
            let [k, n] = t.shape.as_slice() else {
                anyhow::bail!("invalid coded shape")
            };
            let desc = self
                .descriptors
                .get(base)
                .context("missing trellis descriptor")?;
            ensure!(
                descriptor_valid(*k, *n, desc),
                "unsupported trellis descriptor"
            );
            used_desc.insert(base.to_owned());
            self.side(&format!("{base}.trellis_s16"), 1, k / 16, true, &mut used)?;
            self.side(&format!("{base}.trellis_pre"), 0, *k, true, &mut used)?;
            self.side(&format!("{base}.trellis_post"), 0, *n, true, &mut used)?;
            self.side(&format!("{base}.trellis_pin"), 26, *k, false, &mut used)?;
            self.side(&format!("{base}.trellis_pout"), 26, *n, false, &mut used)?;
            count += 1;
            coded_total = coded_total
                .checked_add(t.bytes)
                .context("coded bytes overflow")?;
        }
        ensure!(count > 0, "trellis version declared without coded weights");
        ensure!(
            used_desc.len() == self.descriptors.len(),
            "orphan trellis descriptor"
        );
        for (head, count) in [
            ("output", self.output_bands),
            ("token_embd", self.embed_bands),
        ] {
            let prefix = format!("{head}.band");
            let band_weights: Vec<_> = self
                .tensors
                .iter()
                .filter(|(name, _)| name.starts_with(&prefix) && name.ends_with(".weight"))
                .collect();
            let gather = format!("{head}.vocab_gather");
            if let Some(count) = count {
                ensure!(
                    band_weights.len() == count as usize,
                    "trellis band count mismatch"
                );
                ensure!(
                    !self.tensors.contains_key(&format!("{head}.weight")),
                    "mixed banded and unbanded head"
                );
                let mut indices = BTreeSet::new();
                let mut width = None;
                let mut rows = 0u64;
                for (name, t) in band_weights {
                    let idx = name
                        .strip_prefix(&prefix)
                        .and_then(|s| s.strip_suffix(".weight"))
                        .and_then(|s| s.parse::<u32>().ok())
                        .context("invalid trellis band index")?;
                    ensure!(
                        idx < count && indices.insert(idx),
                        "duplicate/out-of-range trellis band"
                    );
                    ensure!(
                        (FIRST_TYPE..=LAST_TYPE).contains(&t.kind) && t.shape.len() == 2,
                        "invalid trellis band tensor"
                    );
                    ensure!(
                        width.is_none_or(|w| w == t.shape[0]),
                        "inconsistent trellis band widths"
                    );
                    width = Some(t.shape[0]);
                    rows = rows
                        .checked_add(t.shape[1])
                        .context("trellis band size overflow")?;
                }
                self.side(&gather, 26, rows, true, &mut used)?;
            } else {
                ensure!(
                    band_weights.is_empty() && !self.tensors.contains_key(&gather),
                    "undeclared trellis bands"
                );
            }
        }
        for name in self.tensors.keys().filter(|s| s.contains(".trellis_")) {
            ensure!(used.contains(name), "orphan trellis side tensor");
        }
        Ok(Some(json!({
            "format_version": VERSION,
            "coded_tensors": count,
            "coded_bytes": coded_total,
            "header_validation": "passed",
            "native_runtime_supported": false,
            "note": "Header checks only. Tensor contents, gathers, transforms, model graph and inference are not qualified."
        })))
    }
}
