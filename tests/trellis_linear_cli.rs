use std::{fs, process::Command};

fn string(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
}

#[test]
fn trellis_cli_executes_one_file_backed_matrix_without_model_launch() {
    let dir = std::env::temp_dir().join(format!("twarok-trellis-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let model = dir.join("fixture.gguf");
    let input = dir.join("input.json");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    string(&mut bytes, "trellis.version");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    string(&mut bytes, "trellis.desc.blk.0.ffn_up");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&5u32.to_le_bytes());
    bytes.extend_from_slice(&7u64.to_le_bytes());
    bytes.extend_from_slice(&[0; 28]);
    for (name, dims, kind, offset) in [
        ("blk.0.ffn_up.weight", vec![16i64, 16], 44u32, 0u64),
        ("blk.0.ffn_up.trellis_s16", vec![1], 1, 32),
        ("blk.0.ffn_up.trellis_pre", vec![16], 0, 64),
        ("blk.0.ffn_up.trellis_post", vec![16], 0, 128),
    ] {
        string(&mut bytes, name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
    }
    let data = bytes.len().div_ceil(32) * 32;
    bytes.resize(data + 192, 0);
    bytes[data + 32..data + 34].copy_from_slice(&0x3800u16.to_le_bytes());
    for word in bytes[data + 64..data + 192].as_chunks_mut::<4>().0 {
        word.copy_from_slice(&1.0f32.to_le_bytes());
    }
    fs::write(&model, &bytes).unwrap();
    fs::write(&input, serde_json::to_vec(&vec![1.0f32; 16]).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_twarok"))
        .arg("trellis-linear")
        .arg(&model)
        .args(["--weight", "blk.0.ffn_up.weight", "--input"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["full_model_inference"], false);
    assert_eq!(report["output"], serde_json::json!(vec![-1008.0f32; 16]));
    fs::remove_dir_all(dir).unwrap();
}
