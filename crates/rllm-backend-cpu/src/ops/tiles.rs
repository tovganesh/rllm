//! Weights repacked into interleaved groups of eight rows for the x86 tile kernels in
//! [`super::x86`] (`DType::Q8_0x8`, `Q4_0x8`, `Q4_1x8`, `Q5_1x8`, `Q4_Kx8`, `Q5_Kx8`, `Q6_Kx8`).
//!
//! The quantized values of a group are stored in 32-byte chunks holding four
//! consecutive bytes of each of the eight rows, so one 256-bit load is the same four
//! values of all eight rows, and a broadcast 4-byte chunk of activations gives eight row
//! partial sums per `maddubs` (as in llama.cpp's x86 `q4_0_8x8` / `q4_K_8x8` repacking).
//! Per 32-value block (`Q8_0x8`, `Q4_0x8`):
//!
//! ```text
//! [d_r0 .. d_r7]                                     8 × f16 scales          (16 bytes)
//! chunk 0: [r0 q[0..4]][r1 q[0..4]] .. [r7 q[0..4]]   4 bytes of each row     (32 bytes)
//! chunk 1: [r0 q[4..8]] ..                                                    (32 bytes)
//! ..
//! ```
//!
//! with 8 chunks for `Q8_0` (the 32 int8 values) and 4 for `Q4_0` (its 16 nibble bytes;
//! byte `i` holds values `i` (low nibble) and `16 + i` (high)). `Q4_1x8` is `Q4_0x8` with
//! the f16 offsets `m[8]` after the scales. `Q5_1x8` adds one chunk of fifth bits after the
//! nibbles, reordered (see [`fifth_bits`]) so that each nibble chunk finds its bits at one
//! position of every byte. Per 256-value
//! super-block (`Q4_Kx8`, 1,184 bytes): `d[8]`, `dmin[8]` (f16), the 6-bit sub-block
//! scales and mins unpacked to bytes as `[sub-block][row]` (64 + 64), then 32 chunks of
//! `qs`. `Q5_Kx8` (1,440 bytes) is the same followed by 8 chunks of `qh` (the fifth bits).
//! `Q6_Kx8` (1,680 bytes): `d[8]`, the int8 sub-block scales as `[sub-block][row]`
//! (128), 32 chunks of `ql`, 16 chunks of `qh`. All but `Q4_Kx8` and `Q5_Kx8` keep the source size.

#![allow(clippy::chunks_exact_to_as_chunks)]

use super::kdot::q4_k_scales_mins;
#[cfg(target_arch = "x86_64")]
use super::kdot::quantize_q8_k;
#[cfg(target_arch = "x86_64")]
use super::qdot::{quantize_activations_impl, QK};
use super::quant::{
    dequantize_q4_0, dequantize_q4_1, dequantize_q4_k, dequantize_q5_1, dequantize_q5_k, dequantize_q6_k,
    dequantize_q8_0,
};
use rayon::prelude::*;
use rllm_core::dtype::DType;

/// Rows per interleaved group.
pub const GROUP: usize = 8;

/// The packed dtype for a source format, or `None` if it has no tile layout.
pub fn packed_dtype(dtype: DType) -> Option<DType> {
    Some(match dtype {
        DType::Q8_0 => DType::Q8_0x8,
        DType::Q4_0 => DType::Q4_0x8,
        DType::Q4_1 => DType::Q4_1x8,
        DType::Q5_1 => DType::Q5_1x8,
        DType::Q4_K => DType::Q4_Kx8,
        DType::Q5_K => DType::Q5_Kx8,
        DType::Q6_K => DType::Q6_Kx8,
        _ => return None,
    })
}

/// The source format of a packed dtype.
fn source_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Q8_0x8 => DType::Q8_0,
        DType::Q4_0x8 => DType::Q4_0,
        DType::Q4_1x8 => DType::Q4_1,
        DType::Q5_1x8 => DType::Q5_1,
        DType::Q4_Kx8 => DType::Q4_K,
        DType::Q5_Kx8 => DType::Q5_K,
        DType::Q6_Kx8 => DType::Q6_K,
        other => panic!("{other} is not an 8-row tile layout"),
    }
}

/// Copies 4-byte chunks: row `r`'s bytes `src[4c..4c + 4]` to `dst[32c + 4r..]`
/// (`pack == true`), or back.
fn chunks(dst: &mut [u8], src: &mut [u8], r: usize, n_chunks: usize, pack: bool) {
    for c in 0..n_chunks {
        let (t, s) = (&mut dst[32 * c + 4 * r..32 * c + 4 * r + 4], &mut src[4 * c..4 * c + 4]);
        if pack {
            t.copy_from_slice(s);
        } else {
            s.copy_from_slice(t);
        }
    }
}

/// Inverse of [`q4_k_scales_mins`]: the 12 packed bytes of eight 6-bit scales and mins.
fn encode_q4_k_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        q[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        q[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
    }
    q
}

/// Reorders `Q5_1`'s fifth bits (bit `i` of `qh` belongs to value `i`) for `Q5_1x8`, or back
/// (`pack == false`): byte `v` holds the bits of the values at position `v` of the four nibble
/// chunks `c`, bit `2c` for the low nibble (value `4c + v`) and `2c + 1` for the high one
/// (value `16 + 4c + v`).
fn fifth_bits(qh: u32, pack: bool) -> u32 {
    let mut out = 0;
    for c in 0..4 {
        for v in 0..4 {
            for hi in 0..2 {
                let (src, packed) = (16 * hi + 4 * c + v, 8 * v + 2 * c + hi);
                let (from, to) = if pack { (src, packed) } else { (packed, src) };
                out |= ((qh >> from) & 1) << to;
            }
        }
    }
    out
}

/// Converts row `r`'s source block `blk` into / out of a packed group block `grp`
/// (`pack` selects the direction). `blk` is one block of the source format.
fn convert_block(src_dtype: DType, grp: &mut [u8], blk: &mut [u8], r: usize, pack: bool) {
    // grp[t] <- blk[s] (pack) or blk[s] <- grp[t].
    let copy = |grp: &mut [u8], blk: &mut [u8], t: std::ops::Range<usize>, s: std::ops::Range<usize>| {
        if pack {
            grp[t].copy_from_slice(&blk[s]);
        } else {
            blk[s].copy_from_slice(&grp[t]);
        }
    };
    match src_dtype {
        DType::Q8_0 | DType::Q4_0 => {
            copy(grp, blk, 2 * r..2 * r + 2, 0..2);
            let n_chunks = if src_dtype == DType::Q8_0 { 8 } else { 4 };
            chunks(&mut grp[16..], &mut blk[2..], r, n_chunks, pack);
        }
        DType::Q4_1 | DType::Q5_1 => {
            copy(grp, blk, 2 * r..2 * r + 2, 0..2);
            copy(grp, blk, 16 + 2 * r..16 + 2 * r + 2, 2..4);
            let q5 = src_dtype == DType::Q5_1;
            chunks(&mut grp[32..], &mut blk[if q5 { 8 } else { 4 }..], r, 4, pack);
            if q5 {
                let (g, b) = (&mut grp[160 + 4 * r..164 + 4 * r], &mut blk[4..8]);
                let (from, to) = if pack { (b, g) } else { (g, b) };
                let bits = u32::from_le_bytes(from.try_into().unwrap());
                to.copy_from_slice(&fifth_bits(bits, pack).to_le_bytes());
            }
        }
        DType::Q4_K | DType::Q5_K => {
            copy(grp, blk, 2 * r..2 * r + 2, 0..2);
            copy(grp, blk, 16 + 2 * r..16 + 2 * r + 2, 2..4);
            if pack {
                let (sc, mn) = q4_k_scales_mins(&blk[4..16]);
                for j in 0..8 {
                    grp[32 + 8 * j + r] = sc[j];
                    grp[96 + 8 * j + r] = mn[j];
                }
            } else {
                let sc: [u8; 8] = std::array::from_fn(|j| grp[32 + 8 * j + r]);
                let mn: [u8; 8] = std::array::from_fn(|j| grp[96 + 8 * j + r]);
                blk[4..16].copy_from_slice(&encode_q4_k_scales(&sc, &mn));
            }
            let q5 = src_dtype == DType::Q5_K;
            chunks(&mut grp[160..], &mut blk[if q5 { 48 } else { 16 }..], r, 32, pack);
            if q5 {
                chunks(&mut grp[1184..], &mut blk[16..48], r, 8, pack);
            }
        }
        DType::Q6_K => {
            copy(grp, blk, 2 * r..2 * r + 2, 208..210);
            for j in 0..16 {
                copy(grp, blk, 16 + 8 * j + r..16 + 8 * j + r + 1, 192 + j..193 + j);
            }
            chunks(&mut grp[144..], &mut blk[..128], r, 32, pack);
            chunks(&mut grp[1168..], &mut blk[128..192], r, 16, pack);
        }
        other => panic!("no 8-row tile layout for {other}"),
    }
}

/// `(values per block, source bytes per block, packed bytes per row and block)`.
fn geometry(src_dtype: DType) -> (usize, usize, usize) {
    let (bv, bb) = src_dtype.block_info().expect("block format");
    let packed = packed_dtype(src_dtype).expect("tile layout").block_info().unwrap().1;
    (bv, bb, packed)
}

/// Repacks a row-major matrix of a format with a tile layout ([`packed_dtype`]; `n % 8 == 0`,
/// `k` a multiple of the block) into the 8-row layout. Returns the packed dtype and bytes.
pub fn pack(dtype: DType, src: &[u8], n: usize, k: usize) -> (DType, Vec<u8>) {
    let (bv, bb, pb) = geometry(dtype);
    assert!(n.is_multiple_of(GROUP) && k.is_multiple_of(bv));
    let nb = k / bv;
    let row_bytes = nb * bb;
    assert_eq!(src.len(), n * row_bytes);
    let mut out = vec![0u8; n * nb * pb];
    out.par_chunks_mut(GROUP * nb * pb).enumerate().for_each(|(g, dst)| {
        let mut blk = vec![0u8; bb];
        for b in 0..nb {
            let o = &mut dst[b * GROUP * pb..(b + 1) * GROUP * pb];
            for r in 0..GROUP {
                blk.copy_from_slice(&src[(GROUP * g + r) * row_bytes + b * bb..][..bb]);
                convert_block(dtype, o, &mut blk, r, true);
            }
        }
    });
    (packed_dtype(dtype).unwrap(), out)
}

/// One row (`row`) of a packed `[n, k]` matrix in its source format.
fn unpack_row(dtype: DType, src: &[u8], k: usize, row: usize, out: &mut [u8]) {
    let src_dtype = source_dtype(dtype);
    let (bv, bb, pb) = geometry(src_dtype);
    let nb = k / bv;
    let start = (row / GROUP) * GROUP * nb * pb;
    let mut grp = vec![0u8; GROUP * pb];
    for b in 0..nb {
        grp.copy_from_slice(&src[start + b * GROUP * pb..start + (b + 1) * GROUP * pb]);
        convert_block(src_dtype, &mut grp, &mut out[b * bb..(b + 1) * bb], row % GROUP, false);
    }
}

/// Inverse of [`pack`]: the source dtype and row-major bytes.
pub fn unpack(dtype: DType, src: &[u8], n: usize, k: usize) -> (DType, Vec<u8>) {
    let src_dtype = source_dtype(dtype);
    let row_bytes = src_dtype.storage_bytes(k);
    let mut out = vec![0u8; n * row_bytes];
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, row)| unpack_row(dtype, src, k, r, row));
    (src_dtype, out)
}

/// Dequantizes row `row` of a packed `[n, k]` matrix into `out` (`k` values).
pub fn dequantize_row(dtype: DType, src: &[u8], k: usize, row: usize, out: &mut [f32]) {
    let src_dtype = source_dtype(dtype);
    let mut tmp = vec![0u8; src_dtype.storage_bytes(k)];
    unpack_row(dtype, src, k, row, &mut tmp);
    match src_dtype {
        DType::Q8_0 => dequantize_q8_0(&tmp, out),
        DType::Q4_0 => dequantize_q4_0(&tmp, out),
        DType::Q4_1 => dequantize_q4_1(&tmp, out),
        DType::Q5_1 => dequantize_q5_1(&tmp, out),
        DType::Q4_K => dequantize_q4_k(&tmp, out),
        DType::Q5_K => dequantize_q5_k(&tmp, out),
        _ => dequantize_q6_k(&tmp, out),
    }
}

/// Raw output pointer shared by tasks writing disjoint elements.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: tasks write disjoint output columns (see `linear`).
#[cfg(target_arch = "x86_64")]
unsafe impl Send for OutPtr {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for OutPtr {}
#[cfg(target_arch = "x86_64")]
impl OutPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Activation rows per tile (the kernels keep one accumulator per row).
#[cfg(target_arch = "x86_64")]
const TILE_ROWS: usize = 4;

/// Quantized activations for a packed format.
#[cfg(target_arch = "x86_64")]
enum Acts {
    Q8(super::qdot::Q8Activations),
    K(super::kdot::Q8KActivations),
}

/// `out[M, N] = X[M, K] · W[N, K]ᵀ` for a weight in an 8-row tile layout. Requires
/// [`super::x86::has_avx2`] (the only kernels for these layouts).
#[cfg(target_arch = "x86_64")]
pub fn linear(dtype: DType, weight: &[u8], x: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    assert!(super::x86::has_avx2());
    let (bv, _, pb) = geometry(source_dtype(dtype));
    let nb = k / bv;
    let group_bytes = GROUP * nb * pb;
    assert!(n.is_multiple_of(GROUP) && weight.len() == n / GROUP * group_bytes);
    assert!(x.len() == m * k && out.len() == m * n);
    let a = match dtype {
        DType::Q8_0x8 => Acts::Q8(quantize_activations_impl(x, false)),
        // These take the offset (`-8` or `m`) from per-block activation sums.
        DType::Q4_0x8 | DType::Q4_1x8 | DType::Q5_1x8 => Acts::Q8(quantize_activations_impl(x, true)),
        _ => Acts::K(quantize_q8_k(x)),
    };
    let groups = n / GROUP;
    // ~64 KB of weights per task, at least two tasks per thread; large batches walk the
    // activations in ~128 KB blocks so both stay in cache.
    let min_tasks = 2 * crate::threads::decode_threads();
    let per_task = (64 * 1024 / group_bytes).clamp(1, groups.div_ceil(min_tasks).max(1));
    let act_block = (128 * 1024 / (k + 8 * k / QK)).max(TILE_ROWS) / TILE_ROWS * TILE_ROWS;
    let tasks = groups.div_ceil(per_task);
    let ptr = OutPtr(out.as_mut_ptr());
    crate::pool::for_each_index(tasks, |t| {
        let (g0, g1) = (t * per_task, ((t + 1) * per_task).min(groups));
        for i0 in (0..m).step_by(act_block) {
            let i1 = (i0 + act_block).min(m);
            for g in g0..g1 {
                let grp = &weight[g * group_bytes..(g + 1) * group_bytes];
                let mut i = i0;
                while i < i1 {
                    let rows = (i1 - i).min(TILE_ROWS);
                    let at = OutPtr(ptr.get().wrapping_add(i * n + g * GROUP));
                    match rows {
                        4 => tile::<4>(dtype, grp, &a, i, nb, at, n),
                        3 => tile::<3>(dtype, grp, &a, i, nb, at, n),
                        2 => tile::<2>(dtype, grp, &a, i, nb, at, n),
                        _ => tile::<1>(dtype, grp, &a, i, nb, at, n),
                    }
                    i += rows;
                }
            }
        }
    });
}

/// One tile: the group's eight weight rows against activation rows `i..i + R`, written
/// to `at + r * n` (eight floats per row).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn tile<const R: usize>(dtype: DType, grp: &[u8], a: &Acts, i: usize, nb: usize, at: OutPtr, n: usize) {
    let rows: [usize; R] = std::array::from_fn(|r| i + r);
    let mut res = [[0f32; GROUP]; R];
    // SAFETY: AVX2 checked by `linear`; `tile_isa` only names instruction sets the CPU has.
    unsafe { kernel::<R>(super::x86::tile_isa(), dtype, grp, a, rows, nb, &mut res) };
    for (r, v) in res.iter().enumerate() {
        // SAFETY: `at + r * n .. + 8` lies in the output (row i + r, columns of this
        // group); each such span is written by exactly one task.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), at.get().add(r * n), GROUP) };
    }
}

/// Runs the `isa` tile kernel for `dtype`.
///
/// # Safety
///
/// The CPU must have `isa`. The kernels assert their slice bounds.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn kernel<const R: usize>(
    isa: super::x86::TileIsa,
    dtype: DType,
    grp: &[u8],
    a: &Acts,
    rows: [usize; R],
    nb: usize,
    res: &mut [[f32; GROUP]; R],
) {
    use super::x86::{self, TileIsa::*};
    use super::x86_vnni as vnni;
    match (dtype, a, isa) {
        (DType::Q8_0x8, Acts::Q8(a), Avx2) => x86::tile_q8_0x8::<R>(grp, a, rows, nb, res),
        (DType::Q8_0x8, Acts::Q8(a), AvxVnni) => vnni::tile_q8_0x8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q8_0x8, Acts::Q8(a), Vnni256) => vnni::tile_q8_0x8::<R>(grp, a, rows, nb, res),
        (DType::Q8_0x8, Acts::Q8(a), Vnni512) => vnni::tile_q8_0x8_z::<R>(grp, a, rows, nb, res),
        (DType::Q4_0x8, Acts::Q8(a), Avx2) => x86::tile_q4_0x8::<R>(grp, a, rows, nb, res),
        (DType::Q4_0x8, Acts::Q8(a), AvxVnni) => vnni::tile_q4_0x8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q4_0x8, Acts::Q8(a), Vnni256) => vnni::tile_q4_0x8::<R>(grp, a, rows, nb, res),
        (DType::Q4_0x8, Acts::Q8(a), Vnni512) => vnni::tile_q4_0x8_z::<R>(grp, a, rows, nb, res),
        (DType::Q4_1x8, Acts::Q8(a), Avx2) => x86::tile_qx1x8::<false, R>(grp, a, rows, nb, res),
        (DType::Q4_1x8, Acts::Q8(a), AvxVnni) => vnni::tile_q4_1x8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q4_1x8, Acts::Q8(a), Vnni256) => vnni::tile_q4_1x8::<R>(grp, a, rows, nb, res),
        (DType::Q4_1x8, Acts::Q8(a), Vnni512) => vnni::tile_qx1x8_z::<false, R>(grp, a, rows, nb, res),
        (DType::Q5_1x8, Acts::Q8(a), Avx2) => x86::tile_qx1x8::<true, R>(grp, a, rows, nb, res),
        (DType::Q5_1x8, Acts::Q8(a), AvxVnni) => vnni::tile_q5_1x8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q5_1x8, Acts::Q8(a), Vnni256) => vnni::tile_q5_1x8::<R>(grp, a, rows, nb, res),
        (DType::Q5_1x8, Acts::Q8(a), Vnni512) => vnni::tile_qx1x8_z::<true, R>(grp, a, rows, nb, res),
        (DType::Q4_Kx8, Acts::K(a), Avx2) => x86::tile_q45_kx8::<false, R>(grp, a, rows, nb, res),
        (DType::Q4_Kx8, Acts::K(a), AvxVnni) => vnni::tile_q4_kx8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q4_Kx8, Acts::K(a), Vnni256) => vnni::tile_q4_kx8::<R>(grp, a, rows, nb, res),
        (DType::Q4_Kx8, Acts::K(a), Vnni512) => vnni::tile_q45_kx8_z::<false, R>(grp, a, rows, nb, res),
        (DType::Q5_Kx8, Acts::K(a), Avx2) => x86::tile_q45_kx8::<true, R>(grp, a, rows, nb, res),
        (DType::Q5_Kx8, Acts::K(a), AvxVnni) => vnni::tile_q5_kx8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q5_Kx8, Acts::K(a), Vnni256) => vnni::tile_q5_kx8::<R>(grp, a, rows, nb, res),
        (DType::Q5_Kx8, Acts::K(a), Vnni512) => vnni::tile_q45_kx8_z::<true, R>(grp, a, rows, nb, res),
        (DType::Q6_Kx8, Acts::K(a), Avx2) => x86::tile_q6_kx8::<R>(grp, a, rows, nb, res),
        (DType::Q6_Kx8, Acts::K(a), AvxVnni) => vnni::tile_q6_kx8_vex::<R>(grp, a, rows, nb, res),
        (DType::Q6_Kx8, Acts::K(a), Vnni256) => vnni::tile_q6_kx8::<R>(grp, a, rows, nb, res),
        (DType::Q6_Kx8, Acts::K(a), Vnni512) => vnni::tile_q6_kx8_z::<R>(grp, a, rows, nb, res),
        _ => unreachable!("activations do not match {dtype}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::quant::{quantize_f32_to_q4_0, quantize_f32_to_q8_0};

    fn data(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    const SOURCES: [DType; 7] = [
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_1,
        DType::Q4_K,
        DType::Q5_K,
        DType::Q6_K,
    ];

    fn weights(dtype: DType, wf: &[f32]) -> Vec<u8> {
        let mut w = vec![0u8; dtype.storage_bytes(wf.len())];
        match dtype {
            DType::Q8_0 => quantize_f32_to_q8_0(wf, &mut w),
            DType::Q4_0 => quantize_f32_to_q4_0(wf, &mut w),
            DType::Q4_1 => w = crate::ops::quant::quantize_f32_to_q4_1(wf),
            DType::Q5_1 => w = crate::ops::quant::quantize_f32_to_q5_1(wf),
            DType::Q4_K => w = crate::ops::quant::quantize_f32_to_q4_k(wf),
            DType::Q5_K => w = crate::ops::quant::quantize_f32_to_q5_k(wf),
            _ => w = crate::ops::quant::quantize_f32_to_q6_k(wf),
        }
        w
    }

    #[test]
    fn pack_round_trips_and_rows_dequantize() {
        let (n, k) = (24, 512);
        let wf = data(n * k, 3);
        for dtype in SOURCES {
            let w = weights(dtype, &wf);
            let (packed, p) = pack(dtype, &w, n, k);
            assert_eq!(p.len(), packed.storage_bytes(n * k));
            assert_eq!(unpack(packed, &p, n, k), (dtype, w.clone()));
            let mut full = vec![0f32; n * k];
            crate::ops::quant::dequantize_into(dtype, &w, &mut full).unwrap();
            let mut row = vec![0f32; k];
            for r in [0, 7, 8, 13, 23] {
                dequantize_row(packed, &p, k, r, &mut row);
                assert_eq!(row, full[r * k..(r + 1) * k], "{dtype} row {r}");
            }
        }
    }

    /// The tile kernels against the row-major integer path, for decode (1 row), tile
    /// remainders and a batch spanning two activation blocks (300 rows at k = 512).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tile_kernels_match_row_major_kernels() {
        if !crate::ops::x86::has_avx2() {
            eprintln!("skipping: no AVX2");
            return;
        }
        use crate::ops::qdot::{linear_quantized, QFormat};
        let (n, k) = (40, 512);
        let wf = data(n * k, 5);
        for (dtype, fmt) in [
            (DType::Q8_0, QFormat::Q8_0),
            (DType::Q4_0, QFormat::Q4_0),
            (DType::Q4_1, QFormat::Q4_1),
            (DType::Q5_1, QFormat::Q5_1),
            (DType::Q4_K, QFormat::Q4K),
            (DType::Q5_K, QFormat::Q5K),
            (DType::Q6_K, QFormat::Q6K),
        ] {
            let w = weights(dtype, &wf);
            let (packed, p) = pack(dtype, &w, n, k);
            for m in [1, 2, 3, 5, 9, 300] {
                let x = data(m * k, 7 + m as u32);
                let mut want = vec![0f32; m * n];
                linear_quantized(fmt, &w, &x, &mut want, m, n, k);
                let mut got = vec![0f32; m * n];
                linear(packed, &p, &x, &mut got, m, n, k);
                for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                        "{dtype} m={m} [{}, {}]: {g} vs {w}",
                        idx / n,
                        idx % n
                    );
                }
            }
        }
    }

    /// The tile instruction sets this CPU has, whether or not they are the ones selected.
    #[cfg(target_arch = "x86_64")]
    fn available_isas() -> Vec<crate::ops::x86::TileIsa> {
        use crate::ops::x86::TileIsa::*;
        let mut isas = vec![];
        if crate::ops::x86::has_avx2() {
            isas.push(Avx2);
            if std::arch::is_x86_feature_detected!("avxvnni") {
                isas.push(AvxVnni);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                isas.push(Vnni256);
                if std::arch::is_x86_feature_detected!("avx512bw") {
                    isas.push(Vnni512);
                }
            }
        }
        isas
    }

    /// One group of `nb` random packed blocks: every value byte random (`Q8_0` without
    /// -128, which no quantizer writes), scales finite.
    #[cfg(target_arch = "x86_64")]
    fn random_group(dtype: DType, nb: usize, next: &mut impl FnMut() -> u32) -> Vec<u8> {
        let (_, _, pb) = geometry(source_dtype(dtype));
        // Bytes of f16 scales (and offsets) at the start of each 8-row block; then Q4_K's and Q5_K's sub-block
        // scales and mins are 6-bit values.
        let (scales, six_bit) = match dtype {
            DType::Q4_1x8 | DType::Q5_1x8 => (32, 0),
            DType::Q4_Kx8 | DType::Q5_Kx8 => (32, 128),
            _ => (16, 0),
        };
        let mut g: Vec<u8> = (0..GROUP * nb * pb).map(|_| (next() >> 13) as u8).collect();
        for blk in g.chunks_exact_mut(GROUP * pb) {
            for s in blk[..scales].chunks_exact_mut(2) {
                let v = half::f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0);
                s.copy_from_slice(&v.to_le_bytes());
            }
            for v in &mut blk[scales..scales + six_bit] {
                *v &= 63;
            }
            if dtype == DType::Q8_0x8 {
                for v in blk[scales..].iter_mut().filter(|v| **v == 0x80) {
                    *v = 0x81;
                }
            }
        }
        g
    }

    /// Every kernel set this CPU has gives bit-identical results on random blocks: the
    /// integer sums are exact and the float steps are the same.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tile_instruction_sets_agree_on_random_blocks() {
        let isas = available_isas();
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        fn run<const R: usize>(isa: crate::ops::x86::TileIsa, dt: DType, g: &[u8], a: &Acts, nb: usize) -> Vec<u32> {
            // Rows out of order, so a kernel can't get away with ignoring `rows`.
            let rows: [usize; R] = std::array::from_fn(|r| (r + 2) % 4);
            let mut out = [[0f32; GROUP]; R];
            // SAFETY: `isa` comes from `available_isas`.
            unsafe { kernel::<R>(isa, dt, g, a, rows, nb, &mut out) };
            out.iter().flatten().map(|v| v.to_bits()).collect()
        }
        for dtype in [
            DType::Q8_0x8,
            DType::Q4_0x8,
            DType::Q4_1x8,
            DType::Q5_1x8,
            DType::Q4_Kx8,
            DType::Q5_Kx8,
            DType::Q6_Kx8,
        ] {
            let k_quant = matches!(dtype, DType::Q4_Kx8 | DType::Q5_Kx8 | DType::Q6_Kx8);
            for nb in [1, 2, 3] {
                for round in 0..20 {
                    let g = random_group(dtype, nb, &mut next);
                    let k = nb * if k_quant { 256 } else { 32 };
                    // Half the rounds use full-scale activations, to reach the extremes.
                    let x: Vec<f32> = (0..4 * k)
                        .map(|_| {
                            let v = (next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
                            if round % 2 == 0 {
                                v
                            } else {
                                v.signum()
                            }
                        })
                        .collect();
                    let a = if k_quant {
                        Acts::K(quantize_q8_k(&x))
                    } else {
                        Acts::Q8(quantize_activations_impl(&x, dtype != DType::Q8_0x8))
                    };
                    for &isa in isas.iter().skip(1) {
                        let ctx = format!("{dtype} {isa:?} nb={nb} round={round}");
                        assert_eq!(
                            run::<1>(isa, dtype, &g, &a, nb),
                            run::<1>(isas[0], dtype, &g, &a, nb),
                            "{ctx} R=1"
                        );
                        assert_eq!(
                            run::<2>(isa, dtype, &g, &a, nb),
                            run::<2>(isas[0], dtype, &g, &a, nb),
                            "{ctx} R=2"
                        );
                        assert_eq!(
                            run::<3>(isa, dtype, &g, &a, nb),
                            run::<3>(isas[0], dtype, &g, &a, nb),
                            "{ctx} R=3"
                        );
                        assert_eq!(
                            run::<4>(isa, dtype, &g, &a, nb),
                            run::<4>(isas[0], dtype, &g, &a, nb),
                            "{ctx} R=4"
                        );
                    }
                }
            }
        }
    }

    /// Largest weights and activations, all of one sign: the 16-bit sums of the AVX2
    /// kernels must not saturate or wrap. Random blocks never get near the limit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn extreme_values_match_row_major_kernels() {
        use crate::ops::qdot::{linear_quantized, QFormat};
        let k = 256;
        for (dtype, fmt) in [
            (DType::Q8_0x8, QFormat::Q8_0),
            (DType::Q4_0x8, QFormat::Q4_0),
            (DType::Q4_1x8, QFormat::Q4_1),
            (DType::Q5_1x8, QFormat::Q5_1),
            (DType::Q4_Kx8, QFormat::Q4K),
            (DType::Q5_Kx8, QFormat::Q5K),
            (DType::Q6_Kx8, QFormat::Q6K),
        ] {
            let (bv, _, pb) = geometry(source_dtype(dtype));
            for fill in [0x00u8, 0x7F, 0x81, 0xFF] {
                let mut s = 7u32;
                let mut g = random_group(dtype, k / bv, &mut || {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    s >> 4
                });
                let header = match dtype {
                    DType::Q8_0x8 | DType::Q4_0x8 => 16,
                    DType::Q4_1x8 | DType::Q5_1x8 => 32,
                    DType::Q6_Kx8 => 144,
                    _ => 160,
                };
                g.chunks_exact_mut(GROUP * pb).for_each(|b| b[header..].fill(fill));
                let (_, w) = unpack(dtype, &g, GROUP, k);
                for x in [vec![1f32; k], vec![-1f32; k]] {
                    let mut want = [0f32; GROUP];
                    linear_quantized(fmt, &w, &x, &mut want, 1, GROUP, k);
                    let a = match dtype {
                        DType::Q8_0x8 | DType::Q4_0x8 | DType::Q4_1x8 | DType::Q5_1x8 => {
                            Acts::Q8(quantize_activations_impl(&x, dtype != DType::Q8_0x8))
                        }
                        _ => Acts::K(quantize_q8_k(&x)),
                    };
                    for isa in available_isas() {
                        let mut got = [[0f32; GROUP]; 1];
                        // SAFETY: `isa` comes from `available_isas`.
                        unsafe { kernel::<1>(isa, dtype, &g, &a, [0], k / bv, &mut got) };
                        for (g, w) in got[0].iter().zip(&want) {
                            assert!(
                                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                                "{dtype} {isa:?} fill={fill:#x} x={}: {g} vs {w}",
                                x[0]
                            );
                        }
                    }
                }
            }
        }
    }

    /// Single-thread speed of each kernel set on in-cache weights, interleaved:
    /// `cargo test --release -p rllm-backend-cpu --lib tile_kernel_bench -- --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "benchmark"]
    fn tile_kernel_bench() {
        fn gmacs<const R: usize>(isa: crate::ops::x86::TileIsa, dt: DType, w: &[u8], a: &Acts, k: usize) -> f64 {
            let (bv, _, pb) = geometry(source_dtype(dt));
            let nb = k / bv;
            let groups = w.len() / (GROUP * nb * pb);
            let reps = 400 / R;
            let mut out = [[0f32; GROUP]; R];
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for g in w.chunks_exact(GROUP * nb * pb) {
                    // SAFETY: `isa` comes from `available_isas`.
                    unsafe { kernel::<R>(isa, dt, g, a, std::array::from_fn(|r| r), nb, &mut out) };
                    std::hint::black_box(&mut out);
                }
            }
            (reps * groups * GROUP * R * k) as f64 / t.elapsed().as_secs_f64() / 1e9
        }
        let (n, k) = (128, 2048);
        let (wf, x) = (data(n * k, 1), data(4 * k, 2));
        for dtype in SOURCES {
            let (packed, w) = pack(dtype, &weights(dtype, &wf), n, k);
            let a = match packed {
                DType::Q8_0x8 | DType::Q4_0x8 | DType::Q4_1x8 | DType::Q5_1x8 => {
                    Acts::Q8(quantize_activations_impl(&x, packed != DType::Q8_0x8))
                }
                _ => Acts::K(quantize_q8_k(&x)),
            };
            let isas = available_isas();
            let mut t = vec![[vec![], vec![]]; isas.len()];
            for _ in 0..41 {
                for (i, &isa) in isas.iter().enumerate() {
                    t[i][0].push(gmacs::<1>(isa, packed, &w, &a, k));
                    t[i][1].push(gmacs::<4>(isa, packed, &w, &a, k));
                }
            }
            for (isa, t) in isas.iter().zip(&mut t) {
                let [r1, r4] = t.each_mut().map(|v| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                });
                println!(
                    "{dtype:<5} {:<8} 1 row {r1:6.1}   4 rows {r4:6.1} GMAC/s (median)",
                    format!("{isa:?}")
                );
            }
        }
    }
}
