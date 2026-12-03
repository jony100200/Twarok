//! Version-1 trellis tile reference math. No inference backend or file loading.
pub const FIRST_TYPE: u32 = 44;
pub const LAST_TYPE: u32 = 49;
pub const VERSION: u32 = 1;
pub const TILE: usize = 16;

pub fn bits(kind: u32) -> Option<u32> {
    (FIRST_TYPE..=LAST_TYPE)
        .contains(&kind)
        .then(|| kind - FIRST_TYPE + 1)
}

/// Coded matrices are stored as complete 16x16 tiles, not independent rows.
pub fn coded_bytes(version: u32, kind: u32, shape: &[u64]) -> Option<u64> {
    let b = u64::from(bits(kind)?);
    if version != VERSION || shape.len() != 2 || shape.iter().any(|&n| n == 0 || n % 16 != 0) {
        return None;
    }
    (shape[0] / 16)
        .checked_mul(shape[1] / 16)?
        .checked_mul(32 * b)
}

fn valid_slice(n: u64) -> bool {
    [1, 12, 20, 68]
        .iter()
        .any(|&m| n.is_multiple_of(m) && (n / m).is_power_of_two())
}

fn side_valid(n: u64, kind: i32, block: i32, shards: i32, parts: &[i32]) -> bool {
    match kind {
        0 => parts.is_empty(),
        1 => {
            parts.is_empty()
                && block >= 2
                && (block as u32).is_power_of_two()
                && n.is_multiple_of(block as u64)
        }
        2 => {
            if shards < 1 || !n.is_multiple_of(shards as u64) || !valid_slice(n / shards as u64) {
                return false;
            }
            parts.is_empty()
                || (parts.iter().all(|&p| p > 0 && p % shards == 0)
                    && parts.iter().map(|&p| p as u64).sum::<u64>() == n)
        }
        _ => false,
    }
}

/// Shape and descriptor checks only. Buffer contents, permutations and model
/// graph compatibility must be validated separately before executing anything.
pub fn descriptor_valid(k: u64, n: u64, d: &[i32]) -> bool {
    k > 0
        && n > 0
        && k.is_multiple_of(16)
        && n.is_multiple_of(16)
        && (7..=15).contains(&d.len())
        && (0..=8).contains(&d[6])
        && d.len() == 7 + d[6] as usize
        && side_valid(n, d[0], d[1], d[2], &d[7..])
        && side_valid(k, d[3], d[4], d[5], &[])
}

/// Decode one little-endian tile into the rotated basis, row-major. Each
/// coefficient derives from a circular 16-bit state; no allocation or unsafe
/// pointer arithmetic is needed. A caller applies scale and basis transforms.
pub fn decode_tile(kind: u32, packed: &[u8]) -> Option<[i8; 256]> {
    let width = bits(kind)? as usize;
    if packed.len() != width * 32 {
        return None;
    }
    let mut words = [0u32; 48];
    let count = width * 8;
    for (dst, chunk) in words[..count].iter_mut().zip(packed.chunks_exact(4)) {
        *dst = u32::from_le_bytes(chunk.try_into().ok()?);
    }
    let ring = width * 256;
    let mut output = [0i8; 256];
    for p in 0..256 {
        let start = ((p + 1) * width + ring - 16) % ring;
        let word = start / 32;
        let shift = start % 32;
        let pair = (u64::from(words[word]) << 32) | u64::from(words[(word + 1) % count]);
        let state = ((pair >> (48 - shift)) & 0xffff) as u32;
        let h = state.wrapping_mul(0x83dc_d12d);
        let value = [2, 10, 18, 26]
            .iter()
            .map(|s| ((h >> s) & 63) as i32)
            .sum::<i32>()
            - 126;
        let row = p / 32 + ((p / 4) % 2) * 8;
        let col = ((p / 8) % 4) * 2 + p % 2 + ((p / 2) % 2) * 8;
        output[row * TILE + col] = value as i8;
    }
    Some(output)
}

/// Multiply a coded matrix in its rotated basis by an already transformed
/// input vector. Decode one tile at a time; never materialize a dense matrix.
/// Output is preallocated by caller. This is a correctness reference, not an
/// optimized GEMV, and does not apply input/output gathers or transforms.
pub fn rotated_gemv(
    kind: u32,
    k: usize,
    n: usize,
    codes: &[u8],
    scale: &[f32],
    input: &[f32],
    out: &mut [f32],
) -> Option<()> {
    let bytes = usize::try_from(coded_bytes(VERSION, kind, &[k as u64, n as u64])?).ok()?;
    let tile_bytes = bits(kind)? as usize * 32;
    if codes.len() != bytes
        || scale.len() != k / 16
        || input.len() != k
        || out.len() != n
        || scale.iter().chain(input).any(|v| !v.is_finite())
    {
        return None;
    }
    out.fill(0.0);
    for (j, rows) in out.chunks_exact_mut(16).enumerate() {
        for (i, x) in input.chunks_exact(16).enumerate() {
            let off = (j * (k / 16) + i) * tile_bytes;
            let tile = decode_tile(kind, &codes[off..off + tile_bytes])?;
            for (y, row) in rows.iter_mut().zip(tile.chunks_exact(16)) {
                let mut sum = 0.0f32;
                for (&w, &v) in row.iter().zip(x) {
                    sum += (w as f32 * scale[i]) * v;
                }
                *y += sum;
            }
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent slow oracle: explicitly extract each bit, rather than
    // reading a pair of words, and construct row/column inverse mappings.
    fn bit_oracle(kind: u32, code: &[u8]) -> [i8; 256] {
        let b = bits(kind).unwrap() as usize;
        let mut stream = Vec::new();
        for chunk in code.chunks_exact(4) {
            let word = u32::from_le_bytes(chunk.try_into().unwrap());
            stream.extend((0..32).rev().map(|s| (word >> s) & 1));
        }
        let mut result = [0; 256];
        for row in 0..16 {
            for col in 0..16 {
                let p = (row % 8 * 4 + (col % 8) / 2) * 8 + (row / 8) * 4 + (col / 8) * 2 + col % 2;
                let mut state = 0u32;
                for q in 0..16 {
                    let pos = ((p + 1) * b + stream.len() - 16 + q) % stream.len();
                    state = state * 2 + stream[pos];
                }
                let h = (u64::from(state) * 0x83dcd12d) as u32;
                result[row * 16 + col] =
                    (((h / 4) % 64 + (h / 1024) % 64 + (h / 262144) % 64 + (h / 67108864) % 64)
                        as i32
                        - 126) as i8;
            }
        }
        result
    }

    #[test]
    fn all_rates_and_random_rings_match_bit_oracle() {
        let mut seed = 9u32;
        for kind in FIRST_TYPE..=LAST_TYPE {
            for _ in 0..64 {
                let code: Vec<u8> = (0..bits(kind).unwrap() * 32)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as u8
                    })
                    .collect();
                assert_eq!(decode_tile(kind, &code).unwrap(), bit_oracle(kind, &code));
            }
        }
    }

    #[test]
    fn zero_tile_and_bad_inputs() {
        for kind in FIRST_TYPE..=LAST_TYPE {
            assert_eq!(
                decode_tile(kind, &vec![0; bits(kind).unwrap() as usize * 32]),
                Some([-126; 256])
            );
        }
        assert!(decode_tile(43, &[]).is_none());
        assert!(decode_tile(44, &[0; 31]).is_none());
        assert!(decode_tile(50, &[0; 32]).is_none());
    }

    #[test]
    fn shape_size_and_version_checks() {
        for kind in FIRST_TYPE..=LAST_TYPE {
            assert_eq!(
                coded_bytes(1, kind, &[32, 48]),
                Some(192 * u64::from(bits(kind).unwrap()))
            );
        }
        assert_eq!(coded_bytes(2, 44, &[16, 16]), None);
        assert_eq!(coded_bytes(1, 44, &[0, 16]), None);
        assert_eq!(coded_bytes(1, 44, &[17, 16]), None);
        assert_eq!(coded_bytes(1, 44, &[16, 16, 16]), None);
        assert_eq!(coded_bytes(1, 49, &[u64::MAX - 15, u64::MAX - 15]), None);
    }

    #[test]
    fn descriptors_are_bounded() {
        assert!(descriptor_valid(32, 32, &[0, 0, 0, 1, 16, 1, 0]));
        assert!(descriptor_valid(192, 320, &[2, 0, 2, 2, 0, 1, 2, 160, 160]));
        assert!(!descriptor_valid(32, 32, &[1, 3, 1, 0, 0, 0, 0]));
        assert!(!descriptor_valid(32, 32, &[2, 0, 0, 0, 0, 0, 0]));
        assert!(!descriptor_valid(32, 32, &[2, 0, 1, 0, 0, 0, 2, 16, 32]));
        assert!(!descriptor_valid(32, 32, &[0, 0, 0, 0, 0, 0, 9]));
        assert!(!descriptor_valid(0, 32, &[0, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn streaming_product_matches_dense_rotated_reference() {
        let code: Vec<u8> = (0..384).map(|i| (i * 37 + 11) as u8).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 8.0).collect();
        let mut got = [0.; 48];
        rotated_gemv(45, 32, 48, &code, &[0.5, 0.25], &x, &mut got).unwrap();
        let mut expected = [0.; 48];
        for j in 0..3 {
            for i in 0..2 {
                let t = bit_oracle(45, &code[(j * 2 + i) * 64..(j * 2 + i + 1) * 64]);
                for r in 0..16 {
                    let mut acc = 0.;
                    for c in 0..16 {
                        acc += t[r * 16 + c] as f32 * [0.5, 0.25][i] * x[i * 16 + c];
                    }
                    expected[j * 16 + r] += acc;
                }
            }
        }
        assert_eq!(got, expected);
        assert!(rotated_gemv(45, 32, 48, &code, &[f32::NAN, 0.25], &x, &mut got).is_none());
        assert!(rotated_gemv(45, 32, 48, &code[..383], &[0.5, 0.25], &x, &mut got).is_none());
    }
}
