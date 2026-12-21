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
fn reports_separate_layer_embedding_storage_without_subtracting_weights() {
    let mut bytes = bare(3, 0);
    tensor(&mut bytes, "token_embd.weight");
    tensor(&mut bytes, "per_layer_token_embd.weight");
    tensor(&mut bytes, "blk.0.ffn_up_exps.weight");
    let report = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    assert_eq!(report["tensors"]["weight_bytes"], 48);
    assert_eq!(report["tensors"]["layer_embedding_bytes"], 16);
    assert_eq!(report["tensors"]["expert_bytes"], 16);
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

/// A rank-3 Q8_0 expert tensor `[32, 2, 4]`: 4 experts of 68 bytes each.
fn expert_tensor(buf: &mut Vec<u8>, name: &str, offset: u64) {
    string(buf, name);
    buf.extend_from_slice(&3_u32.to_le_bytes());
    for dim in [32_i64, 2, 4] {
        buf.extend_from_slice(&dim.to_le_bytes());
    }
    buf.extend_from_slice(&8_u32.to_le_bytes()); // Q8_0: 32-element blocks of 34 bytes
    buf.extend_from_slice(&offset.to_le_bytes());
}

/// Header with alignment 64, one dense tensor and two expert layers, then
/// the padded data section filled with a byte pattern.
fn moe_file() -> (Vec<u8>, u64) {
    let mut bytes = bare(5, 1);
    string(&mut bytes, "general.alignment");
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    bytes.extend_from_slice(&64_u32.to_le_bytes());
    tensor(&mut bytes, "token_embd.weight"); // 16 bytes at 0
    expert_tensor(&mut bytes, "blk.0.ffn_up_exps.weight", 64);
    expert_tensor(&mut bytes, "blk.0.ffn_gate_exps.weight", 64 + 272);
    expert_tensor(&mut bytes, "blk.3.ffn_down_exps.weight", 64 + 544);
    expert_tensor(&mut bytes, "blk.3.ffn_up_exps.weight", 64 + 816);
    let data_offset = (bytes.len() as u64).div_ceil(64) * 64;
    bytes.resize(data_offset as usize, 0);
    let data_len = 64 + 1088;
    bytes.extend((0..data_len).map(|i| (i % 251) as u8));
    (bytes, data_offset)
}

#[test]
fn expert_index_maps_expert_ids_to_file_bytes_from_headers_only() {
    let (bytes, data_offset) = moe_file();
    let parsed = parse(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    assert_eq!(parsed.alignment, 64);
    assert_eq!(parsed.data_offset, data_offset);
    let index = parsed.expert_index();
    assert_eq!(index.layers(), vec![0, 3]);
    assert_eq!(index.n_expert(), Some(4));
    assert_eq!(index.tensors.len(), 4);
    let up = index.tensor(0, ExpertKind::Up).unwrap();
    assert_eq!(up.bytes_per_expert().unwrap(), 68);
    assert_eq!(up.bytes, Some(272));

    let range = index.expert_range(0, ExpertKind::Up, 2).unwrap();
    assert_eq!(range.offset, data_offset + 64 + 2 * 68);
    assert_eq!(range.bytes, 68);
    let range = index.expert_range(3, ExpertKind::Down, 3).unwrap();
    assert_eq!(range.offset, data_offset + 64 + 544 + 3 * 68);
    // The byte at that offset is the pattern value for that data position.
    assert_eq!(
        bytes[range.offset as usize],
        ((64 + 544 + 3 * 68) % 251) as u8
    );

    assert!(index.expert_range(0, ExpertKind::Up, 4).is_err());
    assert!(index.expert_range(0, ExpertKind::Down, 0).is_err());
    assert!(index.expert_range(1, ExpertKind::Up, 0).is_err());

    let summary = index.to_json();
    assert_eq!(summary["expert_layers"], 2);
    assert_eq!(summary["n_expert"], 4);
    assert_eq!(
        summary["first_layer_projections"]["up"]["bytes_per_expert"],
        68
    );
    assert_eq!(summary["uniform_layout"], false); // layer 3 has no gate tensor
    let report = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    assert_eq!(report["data_offset"], data_offset);
}

#[test]
fn expert_range_refuses_slices_outside_the_file_and_bad_layouts() {
    let (bytes, _) = moe_file();
    // Truncate the data section: the last expert of the last tensor no longer fits.
    let short = bytes.len() as u64 - 10;
    let index = parse(Cursor::new(&bytes[..short as usize]), short)
        .unwrap()
        .expert_index();
    assert!(index.expert_range(3, ExpertKind::Up, 3).is_err());
    assert!(index.expert_range(3, ExpertKind::Up, 2).is_ok());

    // A rank-2 expert tensor or a row that is not a whole block has no per-expert size.
    let mut rank2 = bare(1, 0);
    tensor(&mut rank2, "blk.0.ffn_up_exps.weight");
    let index = parse(Cursor::new(&rank2), rank2.len() as u64)
        .unwrap()
        .expert_index();
    assert!(index.tensors[0].bytes_per_expert().is_err());
    assert_eq!(index.n_expert(), None);
    let mut odd = bare(1, 0);
    string(&mut odd, "blk.0.ffn_up_exps.weight");
    odd.extend_from_slice(&3_u32.to_le_bytes());
    for dim in [33_i64, 2, 4] {
        odd.extend_from_slice(&dim.to_le_bytes());
    }
    odd.extend_from_slice(&8_u32.to_le_bytes());
    odd.extend_from_slice(&0_u64.to_le_bytes());
    let index = parse(Cursor::new(&odd), odd.len() as u64)
        .unwrap()
        .expert_index();
    assert!(index.expert_range(0, ExpertKind::Up, 0).is_err());

    // A non-power-of-two alignment is refused.
    let mut bad = bare(0, 1);
    string(&mut bad, "general.alignment");
    bad.extend_from_slice(&4_u32.to_le_bytes());
    bad.extend_from_slice(&48_u32.to_le_bytes());
    assert!(parse(Cursor::new(&bad), bad.len() as u64).is_err());
}

#[test]
fn expert_index_feeds_the_bounded_reader_with_exact_slices() {
    let (bytes, data_offset) = moe_file();
    let path = std::env::temp_dir().join(format!(
        "twarok-gguf-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let index = expert_index(&path).unwrap();
    let range = index.expert_range(3, ExpertKind::Up, 1).unwrap();
    assert_eq!(range.offset, data_offset + 64 + 816 + 68);
    let report = crate::expert_io::probe(
        &path,
        &[crate::expert_io::ReadSpan {
            offset: range.offset,
            bytes: range.bytes,
        }],
        crate::expert_io::IoConfig {
            chunk_bytes: 4096,
            workers: 1,
            budget_bytes: 4096,
            unbuffered: false,
            volume_read_bytes: None,
        },
    )
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(report["read_bytes"], 68);
    assert_eq!(report["read_operations"], 1);
}

#[test]
fn aggregates_split_gguf_shards_when_inspecting_first_shard() {
    let dir = std::env::temp_dir().join(format!(
        "twarok-split-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let shard1 = dir.join("model-00001-of-00002.gguf");
    let shard2 = dir.join("model-00002-of-00002.gguf");

    let mut b1 = bare(1, 1);
    string(&mut b1, "general.architecture");
    b1.extend_from_slice(&8_u32.to_le_bytes());
    string(&mut b1, "qwen3moe");
    tensor(&mut b1, "token_embd.weight");

    let mut b2 = bare(2, 0);
    tensor(&mut b2, "blk.0.ffn_up_exps.weight");
    tensor(&mut b2, "blk.1.ffn_down_exps.weight");

    std::fs::write(&shard1, &b1).unwrap();
    std::fs::write(&shard2, &b2).unwrap();

    let report = inspect(&shard1).unwrap();
    assert_eq!(report["split_count"], 2);
    assert_eq!(report["file_bytes"], (b1.len() + b2.len()) as u64);
    assert_eq!(report["tensor_count"], 3);
    assert_eq!(report["tensors"]["weight_bytes"], 48);
    assert_eq!(report["tensors"]["expert_bytes"], 32);
    assert_eq!(report["tensors"]["expert_layers"], 2);
    assert_eq!(report["tensors"]["expert_bytes_by_layer"]["0"], 16);
    assert_eq!(report["tensors"]["expert_bytes_by_layer"]["1"], 16);
    assert_eq!(
        model_total_bytes(&shard1).unwrap(),
        (b1.len() + b2.len()) as u64
    );
    let _ = std::fs::remove_dir_all(&dir);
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

fn trellis_test_file(
    kind: u32,
    version: u32,
    version_type: u32,
    bad_side: bool,
    with_version: bool,
) -> Vec<u8> {
    let mut out = bare(4, 1 + u64::from(with_version));
    if with_version {
        string(&mut out, "trellis.version");
        out.extend_from_slice(&version_type.to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
    }
    string(&mut out, "trellis.desc.blk.0.ffn_up");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());
    for v in [0i32, 0, 0, 0, 0, 0, 0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let bytes = u64::from(kind.saturating_sub(43)) * 32;
    let side = bytes;
    for (name, dims, ty, offset) in [
        ("blk.0.ffn_up.weight", vec![16i64, 16], kind, 0u64),
        ("blk.0.ffn_up.trellis_s16", vec![1], 1, side),
        (
            "blk.0.ffn_up.trellis_pre",
            vec![if bad_side { 15 } else { 16 }],
            0,
            side + 32,
        ),
        ("blk.0.ffn_up.trellis_post", vec![16], 0, side + 96),
    ] {
        string(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    out.resize(out.len().div_ceil(32) * 32 + (side + 160) as usize, 0);
    out
}

#[test]
fn trellis_header_validation_all_six_rates() {
    for kind in 44..=49 {
        let bytes = trellis_test_file(kind, 1, 4, false, true);
        let report = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        assert_eq!(report["trellis"]["format_version"], 1);
        assert_eq!(report["trellis"]["coded_tensors"], 1);
        assert_eq!(report["trellis"]["coded_bytes"], (kind - 43) * 32);
        assert_eq!(report["trellis"]["native_runtime_supported"], false);
        assert_eq!(report["tensors"]["weight_bytes"], (kind - 43) * 32 + 130);
    }
}

#[test]
fn trellis_refuses_wrong_version_type_side_shape_and_truncation() {
    for bytes in [
        trellis_test_file(44, 2, 4, false, true),
        trellis_test_file(44, 1, 5, false, true),
        trellis_test_file(44, 1, 4, true, true),
        trellis_test_file(44, 1, 4, false, false),
    ] {
        assert!(inspect_reader(Cursor::new(&bytes), bytes.len() as u64).is_err());
    }
    let bytes = trellis_test_file(49, 1, 4, false, true);
    assert!(inspect_reader(Cursor::new(&bytes), (bytes.len() - 1) as u64).is_err());
}

#[test]
fn ordinary_gguf_does_not_claim_trellis_support() {
    let bytes = sample();
    let report = inspect_reader(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    assert!(report["trellis"].is_null());
}

#[test]
fn trellis_linear_reads_real_tensor_bytes_and_rejects_bad_content() {
    for kind in 44..=49 {
        let mut bytes = trellis_test_file(kind, 1, 4, false, true);
        let code_bytes = (kind - 43) as usize * 32;
        let data = bytes.len() - code_bytes - 160;
        // Zero code ring decodes to -126. Scale is 0.5, pre and post are 1.
        bytes[data + code_bytes..data + code_bytes + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        for offset in [data + code_bytes + 32, data + code_bytes + 96] {
            for word in bytes[offset..offset + 64].as_chunks_mut::<4>().0 {
                word.copy_from_slice(&1.0f32.to_le_bytes());
            }
        }
        let length = bytes.len() as u64;
        let mut reader = Cursor::new(&bytes);
        let output =
            trellis_linear_reader(&mut reader, length, "blk.0.ffn_up.weight", &[1.0; 16]).unwrap();
        assert_eq!(output, vec![-1008.0; 16]);
        assert!(trellis_linear_reader(&mut reader, length, "missing.weight", &[1.0; 16]).is_err());
        assert!(
            trellis_linear_reader(&mut reader, length, "blk.0.ffn_up.weight", &[1.0; 15]).is_err()
        );
        bytes[data + code_bytes..data + code_bytes + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(trellis_linear_reader(
            &mut Cursor::new(&bytes),
            length,
            "blk.0.ffn_up.weight",
            &[1.0; 16]
        )
        .is_err());
    }
}

#[test]
fn trellis_split_metadata_is_checked_even_when_not_named_as_a_shard() {
    let original = trellis_test_file(44, 1, 4, false, true);
    let mut extra = Vec::new();
    string(&mut extra, "split.count");
    extra.extend_from_slice(&2u32.to_le_bytes()); // UINT16
    extra.extend_from_slice(&2u16.to_le_bytes());
    let mut bytes = bare(4, 3);
    bytes.extend_from_slice(&extra);
    bytes.extend_from_slice(&original[24..]);
    bytes.resize(bytes.len() + 64, 0);
    let length = bytes.len() as u64;
    assert!(inspect_reader(Cursor::new(&bytes), length).is_err());
    assert!(trellis_linear_reader(
        &mut Cursor::new(&bytes),
        length,
        "blk.0.ffn_up.weight",
        &[1.0; 16]
    )
    .is_err());
}
