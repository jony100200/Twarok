use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const MAX_METADATA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ENTRIES: u64 = 100_000;
const MAX_ARRAY_ENTRIES: u64 = 4_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;

pub fn inspect(path: &Path) -> Result<Value> {
    let file = File::open(path).context("cannot open GGUF model")?;
    let length = file.metadata()?.len();
    inspect_reader(file, length)
}

// Reads metadata only; never loads or executes model tensors.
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
    for _ in 0..entry_count {
        let key = reader.read_string(true)?.context("missing GGUF metadata key")?;
        ensure!(key.len() <= 4096, "GGUF metadata key too long");
        let kind = reader.read_u32()?;
        let keep = should_include(&key) && selected.len() < 32;
        if let Some(value) = reader.read_value(kind, keep)? {
            if keep {
                selected.insert(key, value);
            }
        }
    }
    Ok(json!({
        "gguf_version": version,
        "file_bytes": file_bytes,
        "tensor_count": tensor_count,
        "metadata": selected,
        "note": "Metadata only; tensors and inference are not verified."
    }))
}

fn should_include(key: &str) -> bool {
    matches!(key, "general.architecture" | "general.name" | "general.file_type")
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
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
        Ok(Some(String::from_utf8(bytes).context("invalid GGUF UTF-8")?))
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
                if element == 8 {
                    for _ in 0..count {
                        self.read_string(false)?;
                    }
                } else {
                    let width = match element {
                        0 | 1 | 7 => 1_u64,
                        2 | 3 => 2,
                        4 | 5 | 6 => 4,
                        10 | 11 | 12 => 8,
                        _ => bail!("unsupported GGUF array type"),
                    };
                    self.skip(width.checked_mul(count).context("GGUF array overflow")?)?;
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
            Value::Bool(data[0] != 0)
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
}
