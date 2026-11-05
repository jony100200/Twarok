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
const GGML_TYPE_COUNT: u32 = 45;

pub fn inspect(path: &Path) -> Result<Value> {
    let file = File::open(path).context("cannot open GGUF model")?;
    let length = file.metadata()?.len();
    inspect_reader(file, length)
}

// Reads metadata and tensor headers only. Tensor bytes are never loaded.
fn inspect_reader<R: Read + Seek>(reader: R, file_bytes: u64) -> Result<Value> {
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
        let keep = should_include(&key) && selected.len() < 32;
        if let Some(value) = reader.read_value(kind, keep)? {
            if keep {
                selected.insert(key, value);
            }
        }
    }

    let tensors = read_tensor_headers(&mut reader, tensor_count, file_bytes)?;
    Ok(json!({
        "gguf_version": version,
        "file_bytes": file_bytes,
        "tensor_count": tensor_count,
        "metadata": selected,
        "tensors": tensors.to_json(),
        "note": "Tensor headers were checked. Tensor bytes and inference are not verified."
    }))
}

/// Byte totals derived from tensor headers only (shape and ggml type), never from tensor data.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TensorSummary {
    /// Sum of every tensor's bytes, or `None` if any tensor has an unknown ggml type.
    pub weight_bytes: Option<u64>,
    /// Bytes of routed-expert tensors (`blk.N.ffn_{up,down,gate}_exps`), same caveat.
    pub expert_bytes: Option<u64>,
    /// Number of distinct layers that carry routed-expert tensors.
    pub expert_layers: u64,
    /// Exact routed-expert bytes by layer. Sparse indices are preserved rather
    /// than assumed to be uniform or contiguous.
    pub expert_bytes_by_layer: BTreeMap<u64, u64>,
}

impl TensorSummary {
    fn to_json(&self) -> Value {
        json!({
            "weight_bytes": self.weight_bytes,
            "expert_bytes": self.expert_bytes,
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

/// Layer index of a routed-expert tensor name such as `blk.12.ffn_up_exps.weight`.
fn expert_layer(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, tail) = rest.split_once('.')?;
    let tail = tail.strip_prefix("ffn_")?;
    let tail = ["up_exps", "down_exps", "gate_exps"]
        .iter()
        .find_map(|kind| tail.strip_prefix(kind))?;
    (tail == ".weight" || tail.is_empty()).then(|| layer.parse().ok())?
}

fn read_tensor_headers<R: Read + Seek>(
    reader: &mut Header<R>,
    tensor_count: u64,
    file_bytes: u64,
) -> Result<TensorSummary> {
    let mut summary = TensorSummary {
        weight_bytes: Some(0),
        expert_bytes: Some(0),
        expert_layers: 0,
        expert_bytes_by_layer: BTreeMap::new(),
    };
    ensure!(tensor_count <= MAX_TENSORS, "too many GGUF tensors");
    ensure!(
        tensor_count.saturating_mul(16) <= reader.remaining()?,
        "truncated GGUF tensor headers"
    );
    let mut names = HashSet::new();
    let mut expert_layer_set = HashSet::new();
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
        let layer = expert_layer(&name);
        ensure!(names.insert(name), "duplicate GGUF tensor name");
        let rank = reader.read_u32()?;
        ensure!(rank <= GGML_MAX_DIMS, "invalid GGUF tensor rank");
        let mut elements: i64 = 1;
        for _ in 0..rank {
            let dim = reader.read_i64()?;
            ensure!(dim >= 0, "negative GGUF tensor dimension");
            elements = elements
                .checked_mul(dim)
                .context("GGUF tensor shape overflows")?;
        }
        let kind = reader.read_u32()?;
        ensure!(kind < GGML_TYPE_COUNT, "invalid GGUF tensor type");
        // Offset is into the tensor-data region, so it cannot exceed the file.
        let offset = reader.read_u64()?;
        ensure!(
            offset <= file_bytes,
            "GGUF tensor offset is outside the file"
        );
        // Bytes follow from shape and type exactly as ggml computes them; a type
        // this table does not know makes every total unknown rather than wrong.
        let bytes = ggml_type_size(kind)
            .map(|(block, size)| (elements as u64).div_ceil(block).saturating_mul(size));
        summary.weight_bytes = match (summary.weight_bytes, bytes) {
            (Some(total), Some(bytes)) => Some(total.saturating_add(bytes)),
            _ => None,
        };
        if let Some(layer) = layer {
            expert_layer_set.insert(layer);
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
        summary.expert_bytes_by_layer.clear();
    }
    summary.expert_layers = expert_layer_set.len() as u64;
    Ok(summary)
}

fn should_include(key: &str) -> bool {
    matches!(
        key,
        "general.architecture" | "general.name" | "general.file_type"
    ) || key.ends_with(".block_count")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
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
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn exposes_bounded_moe_expert_counts_without_reading_tensors() {
        let mut bytes = bare(0, 3);
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut bytes, "qwen3moe");
        string(&mut bytes, "qwen3moe.expert_count");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&128_u32.to_le_bytes());
        string(&mut bytes, "qwen3moe.expert_used_count");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        let result = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(result["metadata"]["qwen3moe.expert_count"], 128);
        assert_eq!(result["metadata"]["qwen3moe.expert_used_count"], 8);
        assert_eq!(result["tensor_count"], 0);
    }

    fn string(buf: &mut Vec<u8>, value: &str) {
        buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buf.extend_from_slice(value.as_bytes());
    }

    fn sample() -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&3_u64.to_le_bytes());
        string(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut out, "llama");
        string(&mut out, "llama.block_count");
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&32_u32.to_le_bytes());
        string(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9_u32.to_le_bytes());
        out.extend_from_slice(&8_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        string(&mut out, "first");
        string(&mut out, "second");
        tensor(&mut out, "token.weight");
        tensor(&mut out, "output.weight");
        out
    }

    fn tensor(buf: &mut Vec<u8>, name: &str) {
        string(buf, name);
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&4_i64.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());
    }

    fn bare(tensors: u64, entries: u64) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&tensors.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        out
    }

    #[test]
    fn reads_selected_metadata_without_loading_arrays() {
        let bytes = sample();
        let result = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(result["gguf_version"], 3);
        assert_eq!(result["tensor_count"], 2);
        assert_eq!(result["metadata"]["general.architecture"], "llama");
        assert_eq!(result["metadata"]["llama.block_count"], 32);
        assert!(result["metadata"]["tokenizer.ggml.tokens"].is_null());
    }

    #[test]
    fn sums_weight_and_routed_expert_bytes_from_headers_only() {
        let result = inspect_reader(Cursor::new(sample()), sample().len() as u64).unwrap();
        // two rank-1 F32 tensors of 4 elements, neither a routed expert
        assert_eq!(result["tensors"]["weight_bytes"], 32);
        assert_eq!(result["tensors"]["expert_bytes"], 0);
        assert_eq!(result["tensors"]["expert_layers"], 0);
        assert_eq!(result["tensors"]["sizes_complete"], true);

        let mut bytes = bare(3, 0);
        tensor(&mut bytes, "blk.0.ffn_up_exps.weight");
        tensor(&mut bytes, "blk.0.ffn_gate_exps.weight");
        tensor(&mut bytes, "blk.7.ffn_down_exps.weight");
        let result = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(result["tensors"]["weight_bytes"], 48);
        assert_eq!(result["tensors"]["expert_bytes"], 48);
        assert_eq!(result["tensors"]["expert_layers"], 2);
        assert_eq!(result["tensors"]["expert_bytes_by_layer"]["0"], 32);
        assert_eq!(result["tensors"]["expert_bytes_by_layer"]["7"], 16);

        // A removed/unknown ggml type makes the totals unknown, not wrong.
        let mut bytes = bare(1, 0);
        string(&mut bytes, "blk.0.ffn_up_exps.weight");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&4_i64.to_le_bytes());
        bytes.extend_from_slice(&4_u32.to_le_bytes()); // Q4_2, removed
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        let result = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert!(result["tensors"]["weight_bytes"].is_null());
        assert!(result["tensors"]["expert_bytes"].is_null());
        assert_eq!(result["tensors"]["sizes_complete"], false);
        assert_eq!(result["tensors"]["expert_layers"], 1);
        assert_eq!(result["tensors"]["expert_bytes_by_layer"], json!({}));
    }

    #[test]
    fn quantised_block_sizes_match_ggml() {
        // 256-element Q4_K block is 144 bytes; 32-element Q8_0 block is 34 bytes.
        assert_eq!(ggml_type_size(12), Some((256, 144)));
        assert_eq!(ggml_type_size(8), Some((32, 34)));
        assert_eq!(ggml_type_size(4), None);
        assert_eq!(expert_layer("blk.12.ffn_up_exps.weight"), Some(12));
        assert_eq!(expert_layer("blk.12.ffn_up_shexp.weight"), None);
        assert_eq!(expert_layer("blk.12.ffn_up.weight"), None);
        assert_eq!(expert_layer("output.weight"), None);
    }

    #[test]
    fn refuses_truncated_and_invalid_metadata() {
        let mut bytes = sample();
        bytes[0] = b'X';
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
        let bytes = sample();
        assert!(inspect_reader(Cursor::new(&bytes), (bytes.len() - 3) as u64).is_err());
        let mut bytes = sample();
        bytes[4..8].copy_from_slice(&4_u32.to_le_bytes());
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }

    #[test]
    fn refuses_unbounded_entry_counts() {
        let mut bytes = sample();
        bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }

    #[test]
    fn refuses_duplicate_and_empty_keys() {
        let mut bytes = bare(0, 2);
        string(&mut bytes, "general.name");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut bytes, "alpha");
        string(&mut bytes, "general.name");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut bytes, "beta");
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());

        let mut bytes = bare(0, 1);
        string(&mut bytes, "");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }

    #[test]
    fn refuses_a_header_whose_tensor_table_is_missing() {
        assert!(inspect_reader(Cursor::new(bare(1, 0)), 24).is_err());
    }

    #[test]
    fn refuses_an_array_larger_than_the_file() {
        let mut bytes = bare(0, 1);
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9_u32.to_le_bytes());
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&100_000_u64.to_le_bytes());
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }

    #[test]
    fn refuses_selected_bool_values_other_than_zero_or_one() {
        let mut bytes = bare(0, 1);
        string(&mut bytes, "general.file_type");
        bytes.extend_from_slice(&7_u32.to_le_bytes());
        bytes.push(2);
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }
}
