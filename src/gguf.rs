use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const MAX_METADATA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ENTRIES: u64 = 100_000;
const MAX_KEY_BYTES: u64 = 8 * 1024 * 1024;
const MAX_ARRAY_ENTRIES: u64 = 4_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_TENSOR_NAME_BYTES: u64 = 32 * 1024 * 1024;
const GGML_MAX_NAME: usize = 64;
const GGML_MAX_DIMS: u32 = 4;
const GGML_TYPE_COUNT: u32 = 44;
mod trellis_headers;
pub mod trellis_math;

/// Resolve all shards if `path` is shard 1 of a split GGUF (`*-00001-of-NNNNN.gguf`).
pub fn split_shard_paths(path: &Path) -> Option<Vec<std::path::PathBuf>> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    let (prefix, tail) = stem.rsplit_once("-of-")?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = tail.parse().ok()?;
    if !(2..=512).contains(&total) {
        return None;
    }
    let (base, first) = prefix.rsplit_once('-')?;
    if first.len() != tail.len() || !first.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if first.parse::<usize>().ok()? != 1 {
        return None;
    }
    let ext = &name[stem.len()..];
    let width = tail.len();
    let parent = path.parent();
    let mut paths = Vec::with_capacity(total);
    for idx in 1..=total {
        let shard_name = format!("{base}-{idx:0width$}-of-{total:0width$}{ext}");
        let shard_path = match parent {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(shard_name),
            _ => std::path::PathBuf::from(shard_name),
        };
        if !shard_path.is_file() {
            return None;
        }
        paths.push(shard_path);
    }
    Some(paths)
}

/// Total file bytes across a single GGUF or all shards of a split GGUF set.
pub fn model_total_bytes(path: &Path) -> Result<u64> {
    if let Some(shards) = split_shard_paths(path) {
        let mut total = 0_u64;
        for shard in shards {
            total = total.saturating_add(std::fs::metadata(&shard)?.len());
        }
        return Ok(total);
    }
    Ok(std::fs::metadata(path)?.len())
}

pub fn inspect(path: &Path) -> Result<Value> {
    if let Some(shards) = split_shard_paths(path) {
        let mut iter = shards.iter();
        let first_path = iter.next().context("missing first GGUF shard")?;
        let first_file = File::open(first_path).context("cannot open GGUF model shard")?;
        let first_len = first_file.metadata()?.len();
        let mut merged = inspect_reader(first_file, first_len)?;
        ensure!(
            merged["trellis"].is_null(),
            "split trellis GGUF inspection is not qualified"
        );

        let mut total_file_bytes = merged["file_bytes"].as_u64().unwrap_or(first_len);
        let mut total_tensors = merged["tensor_count"].as_u64().unwrap_or(0);
        let mut all_complete = merged["tensors"]["sizes_complete"].as_bool() == Some(true);
        let mut total_weight_bytes = merged["tensors"]["weight_bytes"].as_u64().unwrap_or(0);
        let mut total_expert_bytes = merged["tensors"]["expert_bytes"].as_u64().unwrap_or(0);
        let mut total_layer_embedding_bytes = merged["tensors"]["layer_embedding_bytes"]
            .as_u64()
            .unwrap_or(0);
        let mut by_layer: BTreeMap<u64, u64> = BTreeMap::new();
        if let Some(map) = merged["tensors"]["expert_bytes_by_layer"].as_object() {
            for (k, v) in map {
                if let (Ok(layer), Some(bytes)) = (k.parse::<u64>(), v.as_u64()) {
                    *by_layer.entry(layer).or_default() += bytes;
                }
            }
        }

        for shard in iter {
            let file = File::open(shard)
                .with_context(|| format!("cannot open GGUF shard {}", shard.display()))?;
            let length = file.metadata()?.len();
            let report = inspect_reader(file, length)?;
            ensure!(
                report["trellis"].is_null(),
                "split trellis GGUF inspection is not qualified"
            );
            total_file_bytes =
                total_file_bytes.saturating_add(report["file_bytes"].as_u64().unwrap_or(length));
            total_tensors =
                total_tensors.saturating_add(report["tensor_count"].as_u64().unwrap_or(0));
            if report["tensors"]["sizes_complete"].as_bool() != Some(true) {
                all_complete = false;
            } else if all_complete {
                total_weight_bytes = total_weight_bytes
                    .saturating_add(report["tensors"]["weight_bytes"].as_u64().unwrap_or(0));
                total_expert_bytes = total_expert_bytes
                    .saturating_add(report["tensors"]["expert_bytes"].as_u64().unwrap_or(0));
                total_layer_embedding_bytes = total_layer_embedding_bytes.saturating_add(
                    report["tensors"]["layer_embedding_bytes"]
                        .as_u64()
                        .unwrap_or(0),
                );
                if let Some(map) = report["tensors"]["expert_bytes_by_layer"].as_object() {
                    for (k, v) in map {
                        if let (Ok(layer), Some(bytes)) = (k.parse::<u64>(), v.as_u64()) {
                            let entry = by_layer.entry(layer).or_default();
                            *entry = entry.saturating_add(bytes);
                        }
                    }
                }
            }
        }

        merged["file_bytes"] = json!(total_file_bytes);
        merged["tensor_count"] = json!(total_tensors);
        merged["split_count"] = json!(shards.len());
        if all_complete {
            let expert_layers = by_layer.len() as u64;
            let by_layer_json: serde_json::Map<String, Value> = by_layer
                .into_iter()
                .map(|(layer, bytes)| (layer.to_string(), json!(bytes)))
                .collect();
            merged["tensors"] = json!({
                "weight_bytes": total_weight_bytes,
                "expert_bytes": total_expert_bytes,
                "layer_embedding_bytes": total_layer_embedding_bytes,
                "expert_layers": expert_layers,
                "expert_bytes_by_layer": Value::Object(by_layer_json),
                "sizes_complete": true,
            });
        } else {
            merged["tensors"] = json!({
                "weight_bytes": Value::Null,
                "expert_bytes": Value::Null,
                "layer_embedding_bytes": Value::Null,
                "expert_layers": by_layer.len() as u64,
                "expert_bytes_by_layer": json!({}),
                "sizes_complete": false,
            });
        }
        return Ok(merged);
    }

    let file = File::open(path).context("cannot open GGUF model")?;
    let length = file.metadata()?.len();
    inspect_reader(file, length)
}

/// Byte ranges of every routed-expert tensor, from the headers only. This is
/// the data contract a bounded expert reader needs: expert id -> file bytes.
pub fn expert_index(path: &Path) -> Result<ExpertIndex> {
    let file = File::open(path).context("cannot open GGUF model")?;
    let length = file.metadata()?.len();
    let parsed = parse(file, length)?;
    ensure!(
        parsed.trellis.is_none(),
        "expert range indexing is not supported for trellis GGUF"
    );
    Ok(parsed.expert_index())
}

/// Execute one bounded coded linear operation directly from a single GGUF.
/// This does not instantiate a transformer, embedding or generation graph.
pub fn trellis_linear(path: &Path, weight: &str, input: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        split_shard_paths(path).is_none(),
        "split trellis GGUF is not qualified"
    );
    let mut file = File::open(path).context("cannot open GGUF model")?;
    let length = file.metadata()?.len();
    trellis_linear_reader(&mut file, length, weight, input)
}

fn trellis_linear_reader<R: Read + Seek>(
    reader: &mut R,
    length: u64,
    weight: &str,
    input: &[f32],
) -> Result<Vec<f32>> {
    let parsed = parse(&mut *reader, length)?;
    ensure!(parsed.trellis.is_some(), "not a version-1 trellis GGUF");
    parsed
        .trellis_headers
        .execute_linear(reader, parsed.data_offset, weight, input)
}

const DEFAULT_ALIGNMENT: u64 = 32;

struct Parsed {
    version: u32,
    tensor_count: u64,
    file_bytes: u64,
    selected: Map<String, Value>,
    trellis: Option<Value>,
    trellis_headers: trellis_headers::Headers,
    tensors: TensorSummary,
    alignment: u64,
    /// Absolute file offset of the tensor-data section (header end, aligned).
    data_offset: u64,
}

impl Parsed {
    fn expert_index(self) -> ExpertIndex {
        ExpertIndex {
            file_bytes: self.file_bytes,
            alignment: self.alignment,
            data_offset: self.data_offset,
            tensors: self.tensors.expert_tensors,
        }
    }
}

// Reads metadata and tensor headers only. Tensor bytes are never loaded.
fn inspect_reader<R: Read + Seek>(reader: R, file_bytes: u64) -> Result<Value> {
    let parsed = parse(reader, file_bytes)?;
    Ok(json!({
        "gguf_version": parsed.version,
        "file_bytes": parsed.file_bytes,
        "tensor_count": parsed.tensor_count,
        "data_offset": parsed.data_offset,
        "metadata": parsed.selected,
        "trellis": parsed.trellis,
        "tensors": parsed.tensors.to_json(),
        "note": "Tensor headers were checked. Tensor bytes and inference are not verified."
    }))
}

fn parse<R: Read + Seek>(reader: R, file_bytes: u64) -> Result<Parsed> {
    let mut reader = Header {
        reader,
        limit: file_bytes.min(MAX_METADATA_BYTES),
    };
    ensure!(reader.read_fixed::<4>()? == *b"GGUF", "invalid GGUF magic");
    let version = reader.read_u32()?;
    ensure!((2..=3).contains(&version), "unsupported GGUF version");
    let tensor_count = reader.read_u64()?;
    let entry_count = reader.read_u64()?;
    ensure!(entry_count <= MAX_ENTRIES, "too many GGUF metadata entries");

    let mut selected = Map::new();
    let mut trellis = trellis_headers::Headers::default();
    let mut seen_keys = HashSet::new();
    let mut seen_key_bytes = 0u64;
    for _ in 0..entry_count {
        let key = reader
            .read_string(true)?
            .context("missing GGUF metadata key")?;
        ensure!(!key.is_empty(), "empty GGUF metadata key");
        ensure!(key.len() <= 4096, "GGUF metadata key too long");
        seen_key_bytes = seen_key_bytes.saturating_add(key.len() as u64);
        ensure!(
            seen_key_bytes <= MAX_KEY_BYTES,
            "GGUF metadata keys exceed budget"
        );
        ensure!(seen_keys.insert(key.clone()), "duplicate GGUF metadata key");
        let kind = reader.read_u32()?;
        // Read the extension metadata with exact type checks. Its version
        // cannot be inferred from a tensor ID used by a downstream fork.
        match key.as_str() {
            "trellis.version" | "trellis.lm_head_bands" | "trellis.embed_bands" => {
                ensure!(kind == 4, "trellis version/count must be UINT32");
                let v = reader.read_u32()?;
                match key.as_str() {
                    "trellis.version" => trellis.version = Some(v),
                    "trellis.lm_head_bands" => trellis.output_bands = Some(v),
                    _ => trellis.embed_bands = Some(v),
                }
                continue;
            }
            _ if key.starts_with("trellis.desc.") => {
                ensure!(
                    kind == 9 && reader.read_u32()? == 5,
                    "trellis descriptor must be INT32 array"
                );
                let count = reader.read_u64()?;
                ensure!(
                    (7..=15).contains(&count),
                    "invalid trellis descriptor length"
                );
                let mut d = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    d.push(i32::from_le_bytes(reader.read_fixed()?));
                }
                ensure!(
                    trellis.descriptors.len() < 16_384,
                    "too many trellis descriptors"
                );
                let name = key.strip_prefix("trellis.desc.").unwrap_or_default();
                ensure!(!name.is_empty(), "empty trellis descriptor name");
                trellis.descriptors.insert(name.to_owned(), d);
                continue;
            }
            _ => {}
        }
        // Alignment and split count are structural, not merely descriptive
        // metadata; retain them even if the report's optional field budget is full.
        let keep = matches!(key.as_str(), "general.alignment" | "split.count")
            || (should_include(&key) && selected.len() < 32);
        if let Some(value) = reader.read_value(kind, keep)? {
            if keep {
                selected.insert(key, value);
            }
        }
    }

    trellis.metadata_valid()?;
    let tensors = read_tensor_headers(&mut reader, tensor_count, file_bytes, &mut trellis)?;
    let alignment = match selected.get("general.alignment").and_then(Value::as_u64) {
        None => DEFAULT_ALIGNMENT,
        Some(a) if a > 0 && a.is_power_of_two() && a <= 1 << 20 => a,
        Some(_) => bail!("invalid GGUF general.alignment"),
    };
    let header_end = reader.reader.stream_position()?;
    let data_offset = header_end
        .checked_add(alignment - 1)
        .map(|n| n / alignment * alignment)
        .context("GGUF data offset overflows")?;
    if trellis.version.is_some() {
        ensure!(
            !selected.contains_key("split.count") || selected["split.count"].as_u64() == Some(1),
            "split trellis GGUF is not qualified"
        );
    }
    let trellis_report = trellis.finish(file_bytes, data_offset, alignment)?;
    Ok(Parsed {
        version,
        tensor_count,
        file_bytes,
        selected,
        trellis: trellis_report,
        trellis_headers: trellis,
        tensors,
        alignment,
        data_offset,
    })
}

/// Which of the three routed-expert projections a tensor holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertKind {
    Up,
    Gate,
    Down,
}

impl ExpertKind {
    pub const ALL: [ExpertKind; 3] = [ExpertKind::Up, ExpertKind::Gate, ExpertKind::Down];

    pub fn name(self) -> &'static str {
        match self {
            ExpertKind::Up => "up",
            ExpertKind::Gate => "gate",
            ExpertKind::Down => "down",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "up" => Some(ExpertKind::Up),
            "gate" => Some(ExpertKind::Gate),
            "down" => Some(ExpertKind::Down),
            _ => None,
        }
    }
}

/// One routed-expert tensor (`blk.N.ffn_{up,gate,down}_exps`) as described by
/// its header: shape `[ne0, ne1, n_expert]`, ggml type and offset into the
/// tensor-data section. ggml stores each expert contiguously, so expert `e`
/// occupies `[e * bytes_per_expert, (e + 1) * bytes_per_expert)` of the tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTensor {
    pub name: String,
    pub layer: u64,
    pub kind: ExpertKind,
    pub ggml_type: u32,
    pub shape: Vec<u64>,
    /// Offset relative to the tensor-data section, as stored in the header.
    pub offset: u64,
    /// Whole-tensor bytes from shape and type; `None` for an unknown ggml type.
    pub bytes: Option<u64>,
}

impl ExpertTensor {
    /// Experts in this tensor (`ne2`), if the tensor has the routed-expert rank.
    pub fn n_expert(&self) -> Option<u64> {
        (self.shape.len() == 3).then(|| self.shape[2])
    }

    /// Bytes of one expert slice: `ne0 / block × type_size × ne1`, exactly
    /// ggml's `nb[2]`. Fails for an unknown type, a rank other than 3 or a row
    /// that is not a whole number of quantisation blocks.
    pub fn bytes_per_expert(&self) -> Result<u64> {
        ensure!(
            self.shape.len() == 3,
            "{}: routed-expert tensor must have rank 3, found {}",
            self.name,
            self.shape.len()
        );
        let (block, size) = ggml_type_size(self.ggml_type)
            .with_context(|| format!("{}: unknown ggml type {}", self.name, self.ggml_type))?;
        ensure!(
            self.shape[0] > 0 && self.shape[0].is_multiple_of(block),
            "{}: row of {} elements is not a whole number of {}-element blocks",
            self.name,
            self.shape[0],
            block
        );
        (self.shape[0] / block)
            .checked_mul(size)
            .and_then(|row| row.checked_mul(self.shape[1]))
            .filter(|bytes| *bytes > 0)
            .with_context(|| format!("{}: expert byte size overflows or is zero", self.name))
    }
}

/// Absolute byte range inside the GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub bytes: u64,
}

/// Header-derived map from (layer, projection, expert) to file bytes. Built
/// without reading tensor data; `expert_range` is the only place that decides
/// whether a slice lies inside the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertIndex {
    pub file_bytes: u64,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensors: Vec<ExpertTensor>,
}

impl ExpertIndex {
    pub fn tensor(&self, layer: u64, kind: ExpertKind) -> Option<&ExpertTensor> {
        self.tensors
            .iter()
            .find(|t| t.layer == layer && t.kind == kind)
    }

    /// Distinct layers that carry routed experts, ascending.
    pub fn layers(&self) -> Vec<u64> {
        let mut layers: Vec<u64> = self.tensors.iter().map(|t| t.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// The expert count shared by every tensor, or `None` when they disagree
    /// or any tensor lacks the routed-expert rank.
    pub fn n_expert(&self) -> Option<u64> {
        let mut counts = self.tensors.iter().map(ExpertTensor::n_expert);
        let first = counts.next().flatten()?;
        counts.all(|c| c == Some(first)).then_some(first)
    }

    /// File bytes of expert `expert` in projection `kind` of layer `layer`.
    pub fn expert_range(&self, layer: u64, kind: ExpertKind, expert: u64) -> Result<ByteRange> {
        let tensor = self
            .tensor(layer, kind)
            .with_context(|| format!("layer {layer} has no ffn_{}_exps tensor", kind.name()))?;
        let n_expert = tensor.n_expert().context("tensor is not rank 3")?;
        ensure!(
            expert < n_expert,
            "{}: expert {expert} is outside 0..{n_expert}",
            tensor.name
        );
        let per_expert = tensor.bytes_per_expert()?;
        let start = self
            .data_offset
            .checked_add(tensor.offset)
            .and_then(|base| base.checked_add(per_expert.checked_mul(expert)?))
            .context("expert offset overflows")?;
        let end = start
            .checked_add(per_expert)
            .context("expert range overflows")?;
        ensure!(
            end <= self.file_bytes,
            "{}: expert {expert} bytes {start}..{end} extend past the {} byte file",
            tensor.name,
            self.file_bytes
        );
        Ok(ByteRange {
            offset: start,
            bytes: per_expert,
        })
    }

    /// Header-only summary; no byte range in it has been read or verified.
    pub fn to_json(&self) -> Value {
        let layers = self.layers();
        let per_kind: Map<String, Value> = ExpertKind::ALL
            .iter()
            .filter_map(|kind| {
                let first = layers
                    .first()
                    .and_then(|layer| self.tensor(*layer, *kind))?;
                Some((
                    kind.name().to_string(),
                    json!({
                        "ggml_type": first.ggml_type,
                        "shape": first.shape,
                        "bytes_per_expert": first.bytes_per_expert().ok(),
                    }),
                ))
            })
            .collect();
        let uniform = layers.iter().all(|layer| {
            ExpertKind::ALL.iter().all(|kind| {
                match (self.tensor(*layer, *kind), self.tensor(layers[0], *kind)) {
                    (Some(a), Some(b)) => a.ggml_type == b.ggml_type && a.shape == b.shape,
                    (None, None) => true,
                    _ => false,
                }
            })
        });
        json!({
            "schema": "twarok.expert_index.v1",
            "file_bytes": self.file_bytes,
            "alignment": self.alignment,
            "data_offset": self.data_offset,
            "expert_layers": layers.len(),
            "layer_range": layers.first().zip(layers.last()).map(|(a, b)| json!([a, b])),
            "n_expert": self.n_expert(),
            "expert_tensors": self.tensors.len(),
            "first_layer_projections": per_kind,
            "uniform_layout": uniform,
            "note": "Byte ranges from tensor headers only; nothing was read or executed."
        })
    }
}

/// Byte totals derived from tensor headers only (shape and ggml type), never from tensor data.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TensorSummary {
    /// Sum of every tensor's bytes, or `None` if any tensor has an unknown ggml type.
    pub weight_bytes: Option<u64>,
    /// Bytes of routed-expert tensors (`blk.N.ffn_{up,down,gate}_exps`), same caveat.
    pub expert_bytes: Option<u64>,
    /// Bytes of the separately addressable per-layer embedding table, if known.
    /// This is storage accounting, not a claim about runtime memory placement.
    pub layer_embedding_bytes: Option<u64>,
    /// Number of distinct layers that carry routed-expert tensors.
    pub expert_layers: u64,
    /// Exact routed-expert bytes by layer. Sparse indices are preserved rather
    /// than assumed to be uniform or contiguous.
    pub expert_bytes_by_layer: BTreeMap<u64, u64>,
    /// Every routed-expert tensor header, in file order.
    pub expert_tensors: Vec<ExpertTensor>,
}

impl TensorSummary {
    fn to_json(&self) -> Value {
        json!({
            "weight_bytes": self.weight_bytes,
            "expert_bytes": self.expert_bytes,
            "layer_embedding_bytes": self.layer_embedding_bytes,
            "expert_layers": self.expert_layers,
            "expert_bytes_by_layer": self.expert_bytes_by_layer,
            "sizes_complete": self.weight_bytes.is_some(),
        })
    }
}

/// `(block_size, type_size)` of a ggml tensor type as stored in GGUF files.
/// Mirrors `GGML_QUANT_SIZES` in the engine's gguf-py; removed types return `None`.
fn ggml_type_size(kind: u32) -> Option<(u64, u64)> {
    match kind {
        0 => Some((1, 4)),      // F32
        1 => Some((1, 2)),      // F16
        2 => Some((32, 18)),    // Q4_0
        3 => Some((32, 20)),    // Q4_1
        6 => Some((32, 22)),    // Q5_0
        7 => Some((32, 24)),    // Q5_1
        8 => Some((32, 34)),    // Q8_0
        9 => Some((32, 36)),    // Q8_1
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        15 => Some((256, 292)), // Q8_K
        16 => Some((256, 66)),  // IQ2_XXS
        17 => Some((256, 74)),  // IQ2_XS
        18 => Some((256, 98)),  // IQ3_XXS
        19 => Some((256, 50)),  // IQ1_S
        20 => Some((32, 18)),   // IQ4_NL
        21 => Some((256, 110)), // IQ3_S
        22 => Some((256, 82)),  // IQ2_S
        23 => Some((256, 136)), // IQ4_XS
        24 => Some((1, 1)),     // I8
        25 => Some((1, 2)),     // I16
        26 => Some((1, 4)),     // I32
        27 => Some((1, 8)),     // I64
        28 => Some((1, 8)),     // F64
        29 => Some((256, 56)),  // IQ1_M
        30 => Some((1, 2)),     // BF16
        34 => Some((256, 54)),  // TQ1_0
        35 => Some((256, 66)),  // TQ2_0
        39 => Some((32, 17)),   // MXFP4
        40 => Some((64, 36)),   // NVFP4
        41 => Some((128, 18)),  // Q1_0
        42 => Some((64, 18)),   // Q2_0
        _ => None,
    }
}

fn blk_layer_index(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, _) = rest.split_once('.')?;
    layer.parse().ok()
}

/// Layer index and projection of a routed-expert tensor name such as
/// `blk.12.ffn_up_exps.weight`.
fn expert_tensor_key(name: &str) -> Option<(u64, ExpertKind)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, tail) = rest.split_once('.')?;
    let tail = tail.strip_prefix("ffn_")?;
    let (kind, tail) = [
        ("up_exps", ExpertKind::Up),
        ("down_exps", ExpertKind::Down),
        ("gate_exps", ExpertKind::Gate),
    ]
    .iter()
    .find_map(|(prefix, kind)| tail.strip_prefix(prefix).map(|rest| (*kind, rest)))?;
    (tail == ".weight" || tail.is_empty())
        .then(|| layer.parse().ok())?
        .map(|layer| (layer, kind))
}

/// Layer index of a routed-expert tensor name such as `blk.12.ffn_up_exps.weight`.
#[cfg(test)]
fn expert_layer(name: &str) -> Option<u64> {
    expert_tensor_key(name).map(|(layer, _)| layer)
}

fn read_tensor_headers<R: Read + Seek>(
    reader: &mut Header<R>,
    tensor_count: u64,
    file_bytes: u64,
    trellis: &mut trellis_headers::Headers,
) -> Result<TensorSummary> {
    let mut summary = TensorSummary {
        weight_bytes: Some(0),
        expert_bytes: Some(0),
        layer_embedding_bytes: Some(0),
        expert_layers: 0,
        expert_bytes_by_layer: BTreeMap::new(),
        expert_tensors: Vec::new(),
    };
    ensure!(tensor_count <= MAX_TENSORS, "too many GGUF tensors");
    ensure!(
        tensor_count.saturating_mul(16) <= reader.remaining()?,
        "truncated GGUF tensor headers"
    );
    let mut names = HashSet::new();
    let mut expert_layer_set = HashSet::new();
    let mut layer_total_bytes: BTreeMap<u64, u64> = BTreeMap::new();
    let mut nextn_layers = HashSet::new();
    let mut name_bytes = 0u64;
    for _ in 0..tensor_count {
        let name = reader
            .read_string(true)?
            .context("missing GGUF tensor name")?;
        ensure!(
            !name.is_empty() && name.len() < GGML_MAX_NAME,
            "invalid GGUF tensor name"
        );
        name_bytes = name_bytes.saturating_add(name.len() as u64);
        ensure!(
            name_bytes <= MAX_TENSOR_NAME_BYTES,
            "GGUF tensor names exceed budget"
        );
        let blk_layer = blk_layer_index(&name);
        if let Some(layer) = blk_layer {
            if name.contains(".nextn.") {
                nextn_layers.insert(layer);
            }
        }
        let key = expert_tensor_key(&name);
        ensure!(names.insert(name.clone()), "duplicate GGUF tensor name");
        let rank = reader.read_u32()?;
        ensure!(rank <= GGML_MAX_DIMS, "invalid GGUF tensor rank");
        let mut elements: i64 = 1;
        let mut shape = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            let dim = reader.read_i64()?;
            ensure!(dim >= 0, "negative GGUF tensor dimension");
            shape.push(dim as u64);
            elements = elements
                .checked_mul(dim)
                .context("GGUF tensor shape overflows")?;
        }
        let kind_id = reader.read_u32()?;
        let coded = trellis.size(&name, kind_id, &shape)?;
        ensure!(
            kind_id < GGML_TYPE_COUNT || coded.is_some(),
            "invalid GGUF tensor type"
        );
        // Offset is into the tensor-data region, so it cannot exceed the file.
        let offset = reader.read_u64()?;
        ensure!(
            offset <= file_bytes,
            "GGUF tensor offset is outside the file"
        );
        // Bytes follow from shape and type exactly as ggml computes them; a type
        // this table does not know makes every total unknown rather than wrong.
        let bytes = coded.or_else(|| {
            ggml_type_size(kind_id)
                .map(|(block, size)| (elements as u64).div_ceil(block).saturating_mul(size))
        });
        trellis.record(&name, kind_id, &shape, offset, bytes)?;
        if let (Some(layer), Some(b)) = (blk_layer, bytes) {
            let entry = layer_total_bytes.entry(layer).or_default();
            *entry = entry.saturating_add(b);
        }
        summary.weight_bytes = match (summary.weight_bytes, bytes) {
            (Some(total), Some(bytes)) => Some(total.saturating_add(bytes)),
            _ => None,
        };
        if name == "per_layer_token_embd.weight" {
            summary.layer_embedding_bytes = bytes;
        }
        if let Some((layer, kind)) = key {
            expert_layer_set.insert(layer);
            summary.expert_tensors.push(ExpertTensor {
                name,
                layer,
                kind,
                ggml_type: kind_id,
                shape,
                offset,
                bytes,
            });
            if let Some(bytes) = bytes {
                let entry = summary.expert_bytes_by_layer.entry(layer).or_default();
                *entry = entry.saturating_add(bytes);
            }
            summary.expert_bytes = match (summary.expert_bytes, bytes) {
                (Some(total), Some(bytes)) => Some(total.saturating_add(bytes)),
                _ => None,
            };
        }
    }
    if summary.weight_bytes.is_none() {
        summary.expert_bytes = None;
        summary.layer_embedding_bytes = None;
        summary.expert_bytes_by_layer.clear();
    } else if !nextn_layers.is_empty() {
        // NextN/MTP speculative layers (e.g. blk.48.nextn.*) are skipped by default inference.
        for layer in &nextn_layers {
            if let Some(layer_bytes) = layer_total_bytes.get(layer) {
                if let Some(ref mut total) = summary.weight_bytes {
                    *total = total.saturating_sub(*layer_bytes);
                }
            }
            if let Some(exp_bytes) = summary.expert_bytes_by_layer.remove(layer) {
                if let Some(ref mut total) = summary.expert_bytes {
                    *total = total.saturating_sub(exp_bytes);
                }
            }
            expert_layer_set.remove(layer);
        }
        summary
            .expert_tensors
            .retain(|tensor| !nextn_layers.contains(&tensor.layer));
    }
    summary.expert_layers = expert_layer_set.len() as u64;
    Ok(summary)
}

fn should_include(key: &str) -> bool {
    matches!(
        key,
        "general.architecture" | "general.name" | "general.file_type" | "general.alignment"
    ) || key.ends_with(".block_count")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".nextn_predict_layers")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
}

struct Header<R> {
    reader: R,
    limit: u64,
}

impl<R: Read + Seek> Header<R> {
    fn check(&mut self, bytes: u64) -> Result<()> {
        let pos = self.reader.stream_position()?;
        ensure!(
            pos.checked_add(bytes).is_some_and(|end| end <= self.limit),
            "truncated or oversized GGUF metadata"
        );
        Ok(())
    }

    fn read_fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.check(N as u64)?;
        let mut data = [0; N];
        self.reader.read_exact(&mut data)?;
        Ok(data)
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_fixed()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_fixed()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_fixed()?))
    }

    fn remaining(&mut self) -> Result<u64> {
        let pos = self.reader.stream_position()?;
        Ok(self.limit.saturating_sub(pos))
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        self.check(bytes)?;
        let pos = self.reader.stream_position()?;
        self.reader.seek(SeekFrom::Start(pos + bytes))?;
        Ok(())
    }

    fn read_string(&mut self, keep: bool) -> Result<Option<String>> {
        let length = self.read_u64()?;
        ensure!(length <= MAX_STRING_BYTES, "GGUF metadata string too long");
        self.check(length)?;
        if !keep {
            self.skip(length)?;
            return Ok(None);
        }
        ensure!(length <= 4096, "selected GGUF string too long");
        let mut bytes = vec![0; length as usize];
        self.reader.read_exact(&mut bytes)?;
        Ok(Some(
            String::from_utf8(bytes).context("invalid GGUF UTF-8")?,
        ))
    }

    fn read_value(&mut self, kind: u32, keep: bool) -> Result<Option<Value>> {
        let (bytes, signed, floating) = match kind {
            0 => (1, false, false),
            1 => (1, true, false),
            2 => (2, false, false),
            3 => (2, true, false),
            4 => (4, false, false),
            5 => (4, true, false),
            6 => (4, false, true),
            7 => (1, false, false),
            10 => (8, false, false),
            11 => (8, true, false),
            12 => (8, false, true),
            8 => return Ok(self.read_string(keep)?.map(Value::String)),
            9 => {
                let element = self.read_u32()?;
                let count = self.read_u64()?;
                ensure!(count <= MAX_ARRAY_ENTRIES, "GGUF metadata array too long");
                let remaining = self.remaining()?;
                if element == 8 {
                    ensure!(
                        count.saturating_mul(8) <= remaining,
                        "GGUF string array exceeds metadata"
                    );
                    for _ in 0..count {
                        self.read_string(false)?;
                    }
                } else {
                    let width = match element {
                        0 | 1 | 7 => 1_u64,
                        2 | 3 => 2,
                        4..=6 => 4,
                        10..=12 => 8,
                        _ => bail!("unsupported GGUF array type"),
                    };
                    let bytes = width.checked_mul(count).context("GGUF array overflow")?;
                    ensure!(bytes <= remaining, "GGUF array exceeds metadata");
                    self.skip(bytes)?;
                }
                return Ok(None);
            }
            _ => bail!("unsupported GGUF metadata type"),
        };

        if !keep {
            self.skip(bytes)?;
            return Ok(None);
        }

        let mut data = [0_u8; 8];
        self.check(bytes)?;
        self.reader.read_exact(&mut data[..bytes as usize])?;
        let value = if floating {
            if bytes == 4 {
                Value::from(f32::from_le_bytes(data[..4].try_into()?) as f64)
            } else {
                Value::from(f64::from_le_bytes(data))
            }
        } else if kind == 7 {
            ensure!(data[0] <= 1, "invalid GGUF bool");
            Value::Bool(data[0] == 1)
        } else if signed {
            let number = match bytes {
                1 => i8::from_le_bytes([data[0]]) as i64,
                2 => i16::from_le_bytes(data[..2].try_into()?) as i64,
                4 => i32::from_le_bytes(data[..4].try_into()?) as i64,
                _ => i64::from_le_bytes(data),
            };
            Value::from(number)
        } else {
            let number = match bytes {
                1 => u8::from_le_bytes([data[0]]) as u64,
                2 => u16::from_le_bytes(data[..2].try_into()?) as u64,
                4 => u32::from_le_bytes(data[..4].try_into()?) as u64,
                _ => u64::from_le_bytes(data),
            };
            Value::from(number)
        };
        Ok(Some(value))
    }
}

#[cfg(test)]
mod tests;
