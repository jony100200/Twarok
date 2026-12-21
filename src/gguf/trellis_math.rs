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
    for (dst, &chunk) in words[..count].iter_mut().zip(packed.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(chunk);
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
    if codes.len() != bytes {
        return None;
    }
    let mut source = codes;
    rotated_gemv_with(kind, k, n, scale, input, out, |tile| {
        std::io::Read::read_exact(&mut source, tile).ok()
    })
}

/// Read the coded matrix sequentially, retaining only one packed tile.
fn rotated_gemv_with(
    kind: u32,
    k: usize,
    n: usize,
    scale: &[f32],
    input: &[f32],
    out: &mut [f32],
    mut read_tile: impl FnMut(&mut [u8]) -> Option<()>,
) -> Option<()> {
    coded_bytes(VERSION, kind, &[k as u64, n as u64])?;
    let tile_bytes = bits(kind)? as usize * 32;
    if scale.len() != k / 16
        || input.len() != k
        || out.len() != n
        || scale.iter().chain(input).any(|v| !v.is_finite())
    {
        return None;
    }
    let mut packed = [0u8; 192];
    out.fill(0.0);
    for rows in out.as_chunks_mut::<16>().0 {
        for (i, x) in input.as_chunks::<16>().0.iter().enumerate() {
            read_tile(&mut packed[..tile_bytes])?;
            let tile = decode_tile(kind, &packed[..tile_bytes])?;
            for (y, row) in rows.iter_mut().zip(tile.as_chunks::<16>().0) {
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
        for &chunk in code.as_chunks::<4>().0 {
            let word = u32::from_le_bytes(chunk);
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

/// Apply a normalized Sylvester transform in place.
fn sylvester(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for pair in v.chunks_exact_mut(2 * h) {
            let (a, b) = pair.split_at_mut(h);
            for (x, y) in a.iter_mut().zip(b) {
                let (p, q) = (*x, *y);
                *x = p + q;
                *y = p - q;
            }
        }
        h *= 2;
    }
    let c = (1.0 / (n as f64).sqrt()) as f32;
    v.iter_mut().for_each(|x| *x *= c);
}

// Paley H=I+S; the supported odd prime orders are 11,19,67.
fn paley_sign(m: usize, i: usize, j: usize) -> f32 {
    if i == j || i == 0 {
        return 1.0;
    }
    if j == 0 {
        return -1.0;
    }
    let q = m - 1;
    let d = (j + q - i) % q;
    if (1..q).any(|x| x * x % q == d) {
        1.0
    } else {
        -1.0
    }
}

fn cross_paley(v: &mut [f32], m: usize, run: usize, inverse: bool, scratch: &mut [f32]) {
    let c = (1.0 / (m as f64).sqrt()) as f32;
    for a in 0..m {
        let row = &mut scratch[a * run..(a + 1) * run];
        row.fill(0.0);
        for b in 0..m {
            let sign = if inverse {
                paley_sign(m, b, a)
            } else {
                paley_sign(m, a, b)
            };
            for (dst, src) in row.iter_mut().zip(&v[b * run..(b + 1) * run]) {
                *dst += sign * src;
            }
        }
        row.iter_mut().for_each(|x| *x *= c);
    }
    v.copy_from_slice(&scratch[..v.len()]);
}

/// Descriptor validation must precede this operation. Scratch allocation is
/// proportional to one transform slice, not to the coded matrix dimensions.
fn transform(
    v: &mut [f32],
    kind: i32,
    block: i32,
    shards: i32,
    parts: &[i32],
    inverse: bool,
) -> Option<()> {
    match kind {
        0 => {}
        1 => {
            for chunk in v.chunks_exact_mut(block as usize) {
                sylvester(chunk);
            }
        }
        2 => {
            let shards = shards as usize;
            let len = v.len() / shards;
            let m = [1usize, 12, 20, 68]
                .into_iter()
                .find(|&m| len.is_multiple_of(m) && (len / m).is_power_of_two())?;
            let run = len / m;
            let mut slice = vec![0.0; len];
            let mut scratch = vec![0.0; len];
            let mut sizes = [0usize; 8];
            let count = if parts.is_empty() {
                sizes[0] = v.len();
                1
            } else {
                for (dst, &size) in sizes.iter_mut().zip(parts) {
                    *dst = size as usize;
                }
                parts.len()
            };
            for r in 0..shards {
                let mut start = 0;
                let mut local = 0;
                for &size in &sizes[..count] {
                    let part_len = size / shards;
                    let off = start + r * part_len;
                    slice[local..local + part_len].copy_from_slice(&v[off..off + part_len]);
                    start += size;
                    local += part_len;
                }
                if inverse && m > 1 {
                    cross_paley(&mut slice, m, run, true, &mut scratch);
                }
                for chunk in slice.chunks_exact_mut(run) {
                    sylvester(chunk);
                }
                if !inverse && m > 1 {
                    cross_paley(&mut slice, m, run, false, &mut scratch);
                }
                start = 0;
                local = 0;
                for &size in &sizes[..count] {
                    let part_len = size / shards;
                    let off = start + r * part_len;
                    v[off..off + part_len].copy_from_slice(&slice[local..local + part_len]);
                    start += size;
                    local += part_len;
                }
            }
        }
        _ => return None,
    }
    v.iter().all(|x| x.is_finite()).then_some(())
}

fn permutation_valid(p: Option<&[i32]>, len: usize) -> bool {
    let Some(p) = p else { return true };
    if p.len() != len {
        return false;
    }
    let mut seen = vec![false; len];
    for &i in p {
        let Ok(i) = usize::try_from(i) else {
            return false;
        };
        if i >= len || std::mem::replace(&mut seen[i], true) {
            return false;
        }
    }
    true
}

/// Reference execution of one complete coded linear layer, including both
/// basis transforms, scaling and optional gathers. The caller supplies decoded
/// F16 scales as F32 and validated side buffers. This is not a full model graph
/// or a hardware-optimized kernel. Only O(K+N) scratch is allocated.
pub struct Linear<'a> {
    pub kind: u32,
    pub k: usize,
    pub n: usize,
    pub codes: &'a [u8],
    pub scale: &'a [f32],
    pub pre: &'a [f32],
    pub post: &'a [f32],
    pub pin: Option<&'a [i32]>,
    pub pout: Option<&'a [i32]>,
    pub descriptor: &'a [i32],
}

impl Linear<'_> {
    pub fn execute(&self, input: &[f32], output: &mut [f32]) -> Option<()> {
        if self.codes.len() as u64
            != coded_bytes(VERSION, self.kind, &[self.k as u64, self.n as u64])?
        {
            return None;
        }
        let mut codes = self.codes;
        self.execute_from_reader(input, output, &mut codes)
    }

    /// Stream exactly one matrix from a reader positioned at its first tile.
    /// The caller may supply a buffered reader. The in-memory codes field is ignored.
    pub fn execute_from_reader(
        &self,
        input: &[f32],
        output: &mut [f32],
        reader: &mut impl std::io::Read,
    ) -> Option<()> {
        let (k, n, d) = (self.k, self.n, self.descriptor);
        if !descriptor_valid(k as u64, n as u64, d)
            || input.len() != k
            || output.len() != n
            || self.pre.len() != k
            || self.post.len() != n
            || self.scale.len() != k / 16
            || input
                .iter()
                .chain(self.pre)
                .chain(self.post)
                .chain(self.scale)
                .any(|x| !x.is_finite())
            || !permutation_valid(self.pin, k)
            || !permutation_valid(self.pout, n)
        {
            return None;
        }
        let mut x: Vec<f32> = (0..k)
            .map(|i| self.pre[i] * input[self.pin.map_or(i, |p| p[i] as usize)])
            .collect();
        transform(&mut x, d[3], d[4], d[5], &[], false)?;
        let mut y = vec![0.0; n];
        rotated_gemv_with(self.kind, k, n, self.scale, &x, &mut y, |tile| {
            reader.read_exact(tile).ok()
        })?;
        transform(&mut y, d[0], d[1], d[2], &d[7..], true)?;
        for (v, &s) in y.iter_mut().zip(self.post) {
            *v *= s;
        }
        if y.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for (i, v) in output.iter_mut().enumerate() {
            *v = y[self.pout.map_or(i, |p| p[i] as usize)];
        }
        Some(())
    }
}

/// Side data for one independently coded expert. Descriptors and permutations
/// may differ between experts even when their matrix dimensions are identical.
pub struct ExpertSide<'a> {
    pub scale: &'a [f32],
    pub pre: &'a [f32],
    pub post: &'a [f32],
    pub pin: Option<&'a [i32]>,
    pub pout: Option<&'a [i32]>,
    pub descriptor: &'a [i32],
}

/// Internal rank-3 [K, N, experts] reference execution contract. The caller
/// supplies a bank of equal-sized, independently coded matrices in expert
/// order, starting at code_offset. This is NOT a new GGUF format: external
/// rank-3 metadata remains unsupported until the actual format is qualified.
pub struct ExpertBank<'a> {
    pub kind: u32,
    pub k: usize,
    pub n: usize,
    pub code_offset: u64,
    pub sides: &'a [ExpertSide<'a>],
}

impl ExpertBank<'_> {
    /// Checked storage range for one expert, without touching other weights.
    pub fn expert_range(&self, expert: usize) -> Option<(u64, u64)> {
        self.sides.get(expert)?;
        let stride = coded_bytes(VERSION, self.kind, &[self.k as u64, self.n as u64])?;
        let total = stride.checked_mul(u64::try_from(self.sides.len()).ok()?)?;
        self.code_offset.checked_add(total)?;
        let start = self
            .code_offset
            .checked_add(stride.checked_mul(u64::try_from(expert).ok()?)?)?;
        Some((start, stride))
    }

    /// Execute only the routed expert. No full-bank read or dense expansion.
    pub fn execute_selected<R: std::io::Read + std::io::Seek>(
        &self,
        expert: usize,
        reader: &mut R,
        input: &[f32],
        output: &mut [f32],
    ) -> Option<()> {
        let (start, bytes) = self.expert_range(expert)?;
        let side = self.sides.get(expert)?;
        let linear = Linear {
            kind: self.kind,
            k: self.k,
            n: self.n,
            codes: &[],
            scale: side.scale,
            pre: side.pre,
            post: side.post,
            pin: side.pin,
            pout: side.pout,
            descriptor: side.descriptor,
        };
        reader.seek(std::io::SeekFrom::Start(start)).ok()?;
        let bounded = std::io::Read::take(reader, bytes);
        let mut buffered = std::io::BufReader::with_capacity(64 * 1024, bounded);
        linear.execute_from_reader(input, output, &mut buffered)
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    #[test]
    fn paley_and_sylvester_inverse_all_supported_orders() {
        for m in [1usize, 12, 20, 68] {
            for run in [1, 2, 4, 8] {
                let n = m * run;
                let original: Vec<f32> = (0..n)
                    .map(|i| ((i * 17 % 37) as f32 - 18.0) / 19.0)
                    .collect();
                let mut v = original.clone();
                transform(&mut v, 2, 0, 1, &[], false).unwrap();
                transform(&mut v, 2, 0, 1, &[], true).unwrap();
                for (a, b) in v.iter().zip(&original) {
                    assert!((a - b).abs() < 0.00001);
                }
            }
        }
        let mut v: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        let original = v.clone();
        transform(&mut v, 1, 16, 1, &[], false).unwrap();
        transform(&mut v, 1, 16, 1, &[], true).unwrap();
        assert!(v.iter().zip(original).all(|(a, b)| (a - b).abs() < 0.00001));
    }
    #[test]
    fn fused_shards_inverse_and_isolation() {
        let mut v: Vec<f32> = (0..96).map(|i| i as f32 / 96.0).collect();
        let orig = v.clone();
        transform(&mut v, 2, 0, 2, &[32, 64], false).unwrap();
        transform(&mut v, 2, 0, 2, &[32, 64], true).unwrap();
        assert!(v.iter().zip(orig).all(|(a, b)| (a - b).abs() < 0.00001));
    }
    #[test]
    fn streamed_matrix_matches_memory_at_all_rates_and_rejects_truncation() {
        for kind in FIRST_TYPE..=LAST_TYPE {
            let bytes = coded_bytes(VERSION, kind, &[32, 48]).unwrap() as usize;
            let codes: Vec<u8> = (0..bytes).map(|i| (i * 73 + 7) as u8).collect();
            let layer = Linear {
                kind,
                k: 32,
                n: 48,
                codes: &codes,
                scale: &[0.25, 0.5],
                pre: &[1.0; 32],
                post: &[1.0; 48],
                pin: None,
                pout: None,
                descriptor: &[0, 0, 0, 0, 0, 0, 0],
            };
            let mut expected = [0.0; 48];
            let mut streamed = [0.0; 48];
            layer.execute(&[0.5; 32], &mut expected).unwrap();
            let mut reader = std::io::Cursor::new(&codes);
            layer
                .execute_from_reader(&[0.5; 32], &mut streamed, &mut reader)
                .unwrap();
            assert_eq!(streamed, expected);
            assert_eq!(reader.position(), bytes as u64);
            assert!(layer
                .execute_from_reader(&[0.5; 32], &mut streamed, &mut &codes[..bytes - 1])
                .is_none());
        }
    }
    #[test]
    fn expert_bank_reads_only_selected_matrix_and_rejects_bad_ranges() {
        for kind in FIRST_TYPE..=LAST_TYPE {
            let stride = coded_bytes(VERSION, kind, &[16, 32]).unwrap() as usize;
            let first: Vec<u8> = (0..stride).map(|i| (i * 73 + 7) as u8).collect();
            let second: Vec<u8> = (0..stride).map(|i| (i * 19 + 31) as u8).collect();
            let identity = [0, 0, 0, 0, 0, 0, 0];
            let transformed = [1, 16, 1, 1, 16, 1, 0];
            let sides = [
                ExpertSide {
                    scale: &[0.25],
                    pre: &[1.0; 16],
                    post: &[1.0; 32],
                    pin: None,
                    pout: None,
                    descriptor: &identity,
                },
                ExpertSide {
                    scale: &[0.5],
                    pre: &[0.75; 16],
                    post: &[1.0; 32],
                    pin: None,
                    pout: None,
                    descriptor: &transformed,
                },
            ];
            let mut file = vec![0xa5; 32];
            file.extend_from_slice(&first);
            file.extend_from_slice(&second);
            let mut bank = ExpertBank {
                kind,
                k: 16,
                n: 32,
                code_offset: 32,
                sides: &sides,
            };
            let mut reader = std::io::Cursor::new(&file);
            let input = [0.5; 16];
            for (id, packed) in [&first, &second].into_iter().enumerate() {
                let s = &sides[id];
                let linear = Linear {
                    kind,
                    k: 16,
                    n: 32,
                    codes: packed,
                    scale: s.scale,
                    pre: s.pre,
                    post: s.post,
                    pin: s.pin,
                    pout: s.pout,
                    descriptor: s.descriptor,
                };
                let mut expected = [0.0; 32];
                let mut actual = [0.0; 32];
                linear.execute(&input, &mut expected).unwrap();
                bank.execute_selected(id, &mut reader, &input, &mut actual)
                    .unwrap();
                assert_eq!(actual, expected);
                assert_eq!(reader.position(), 32 + (id as u64 + 1) * stride as u64);
            }
            assert!(bank.expert_range(2).is_none());
            let mut actual = [99.0; 32];
            let mut truncated = std::io::Cursor::new(&file[..file.len() - 1]);
            assert!(bank
                .execute_selected(1, &mut truncated, &input, &mut actual)
                .is_none());
            assert_eq!(actual, [99.0; 32]);
            bank.code_offset = u64::MAX;
            assert!(bank.expert_range(0).is_none());
        }
    }

    #[test]
    fn identity_linear_gathers_and_scales_match_dense() {
        let codes: Vec<u8> = (0..64).map(|i| (i * 73 + 7) as u8).collect();
        let pre: Vec<f32> = (0..16).map(|i| (i + 1) as f32 / 16.0).collect();
        let post: Vec<f32> = (0..16).map(|i| (16 - i) as f32 / 16.0).collect();
        let pin: Vec<i32> = (0..16).rev().collect();
        let pout: Vec<i32> = (0..16).map(|i| (i + 3) % 16).collect();
        let x: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) / 8.0).collect();
        let mut out = [0.0; 16];
        let mut l = Linear {
            kind: 45,
            k: 16,
            n: 16,
            codes: &codes,
            scale: &[0.25],
            pre: &pre,
            post: &post,
            pin: Some(&pin),
            pout: Some(&pout),
            descriptor: &[0, 0, 0, 0, 0, 0, 0],
        };
        l.execute(&x, &mut out).unwrap();
        let tile = decode_tile(45, &codes).unwrap();
        for i in 0..16 {
            let r = pout[i] as usize;
            let expected = (0..16)
                .map(|j| tile[r * 16 + j] as f32 * 0.25 * (pre[j] * x[pin[j] as usize]))
                .sum::<f32>()
                * post[r];
            assert_eq!(out[i], expected);
        }
        l.pin = Some(&[0; 16]);
        assert!(l.execute(&x, &mut out).is_none());
    }
    #[test]
    fn complete_linear_matches_explicit_hadamard_matrix() {
        let codes: Vec<u8> = (0..96).map(|i| (i * 19 + 31) as u8).collect();
        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 7.0) / 8.0).collect();
        let mut got = [0.0; 16];
        let l = Linear {
            kind: 46,
            k: 16,
            n: 16,
            codes: &codes,
            scale: &[0.125],
            pre: &[1.0; 16],
            post: &[1.0; 16],
            pin: None,
            pout: None,
            descriptor: &[1, 16, 1, 1, 16, 1, 0],
        };
        l.execute(&input, &mut got).unwrap();
        let h = |i: usize, j: usize| {
            if (i & j).count_ones().is_multiple_of(2) {
                0.25f32
            } else {
                -0.25f32
            }
        };
        let tile = decode_tile(46, &codes).unwrap();
        let mut expected = [0.0; 16];
        for (a, y) in expected.iter_mut().enumerate() {
            for (b, &x) in input.iter().enumerate() {
                let mut w = 0.0;
                for i in 0..16 {
                    for j in 0..16 {
                        w += h(a, i) * tile[i * 16 + j] as f32 * 0.125 * h(j, b);
                    }
                }
                *y += w * x;
            }
        }
        assert!(got
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 0.0001));
    }
}
