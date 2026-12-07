//! Batched K-quant (`Q4_K`, `Q5_K`, `Q6_K`) matrix products with the i8mm `SMMLA`
//! instruction, for prompts and other multi-row batches on aarch64.
//!
//! `SMMLA` multiplies a 2×8 int8 matrix by the transpose of another 2×8 matrix into a
//! 2×2 int32 tile. Activation rows are quantized to `Q8_K` and packed in pairs
//! ([`PackedK`]), so a 16-byte load is the left operand. Pairs of weight rows are
//! unpacked and interleaved on the fly (64-bit zips), so no repacked copy of the weight
//! is needed. Each 2×2 tile of sub-block sums is scaled by the sub-block scales of the
//! two weight rows in integer arithmetic, and converted to f32 once per super-block, as
//! in [`super::kdot`]:
//!
//! `dot = d_a · (d_w · Σ_j sc_j · Σ_l q_l·a_l − dmin_w · Σ_j m_j · Σ_l a_l)`
//!
//! `Q6_K` values are made signed (`q − 32`) before the multiply, so it needs no sums.

#[cfg(any(target_arch = "aarch64", test))]
use super::kdot::QK_K;
#[cfg(target_arch = "aarch64")]
use super::kdot::{quantize_q8_k, Q8KActivations};
use super::qdot::QFormat;
#[cfg(target_arch = "aarch64")]
use super::repack::{has_i8mm, OutPtr, SMALL_BATCH_ROWS};
#[cfg(target_arch = "aarch64")]
use rayon::prelude::*;

/// Bytes of packed activations per row pair and super-block: 32 chunks of
/// `[row 0: 8 values][row 1: 8 values]`.
#[cfg(target_arch = "aarch64")]
const PAIR_BLOCK_BYTES: usize = 2 * QK_K;

/// `Q8_K` activations of rows `2p, 2p+1` interleaved in 8-value chunks per super-block
/// (the `SMMLA` left operand). An odd last row is paired with zeros.
#[cfg(target_arch = "aarch64")]
struct PackedK {
    qs: Vec<i8>,
    /// Per pair and super-block: `[d0, d0, d1, d1]` (the lane order of an `SMMLA` tile).
    d: Vec<f32>,
    /// Per pair and super-block: the sums of each 32-value sub-block of row 0, then of
    /// row 1 (for the `Q4_K` / `Q5_K` mins).
    sums: Vec<i16>,
}

#[cfg(target_arch = "aarch64")]
fn pack_pairs(a: &Q8KActivations, m: usize, nb: usize) -> PackedK {
    let pairs = m.div_ceil(2);
    let mut qs = vec![0i8; pairs * nb * PAIR_BLOCK_BYTES];
    let mut d = vec![0f32; pairs * nb * 4];
    let mut sums = vec![0i16; pairs * nb * 16];
    qs.par_chunks_mut(nb * PAIR_BLOCK_BYTES)
        .zip(d.par_chunks_mut(nb * 4))
        .zip(sums.par_chunks_mut(nb * 16))
        .enumerate()
        .for_each(|(p, ((qs, d), sums))| {
            for h in 0..2 {
                let row = 2 * p + h;
                if row >= m {
                    continue;
                }
                for b in 0..nb {
                    let src = &a.qs[(row * nb + b) * QK_K..][..QK_K];
                    let dst = &mut qs[b * PAIR_BLOCK_BYTES..][..PAIR_BLOCK_BYTES];
                    for c in 0..QK_K / 8 {
                        dst[c * 16 + h * 8..c * 16 + h * 8 + 8].copy_from_slice(&src[c * 8..c * 8 + 8]);
                    }
                    d[b * 4 + 2 * h] = a.d[row * nb + b];
                    d[b * 4 + 2 * h + 1] = a.d[row * nb + b];
                    let bs = &a.bsums[(row * nb + b) * 16..][..16];
                    for j in 0..8 {
                        sums[b * 16 + h * 8 + j] = bs[2 * j] + bs[2 * j + 1];
                    }
                }
            }
        });
    PackedK { qs, d, sums }
}

/// `out[M, N] = X[M, K] · W[N, K]ᵀ` for a row-major K-quant weight using `SMMLA`, or
/// `None` without i8mm (or for a format other than `Q4_K` / `Q5_K` / `Q6_K`). A last
/// odd weight row is computed with the per-row dot product.
pub fn gemm_k_i8mm(
    fmt: QFormat,
    weight: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Option<()> {
    if !matches!(fmt, QFormat::Q4K | QFormat::Q5K | QFormat::Q6K) {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !has_i8mm() {
            return None;
        }
        let nb = k / QK_K;
        let row_bytes = nb * fmt.block().1;
        debug_assert_eq!(weight.len(), n * row_bytes);
        debug_assert_eq!(x.len(), m * k);
        let a = quantize_q8_k(x);
        let packed = pack_pairs(&a, m, nb);
        let groups = n / 2;
        let ptr = OutPtr(out.as_mut_ptr());
        let groups_per_task = (super::gemv_rows_per_task(row_bytes) / (2 * m.div_ceil(2))).max(1);
        let task = |t: usize| {
            let g0 = t * groups_per_task;
            let g1 = (g0 + groups_per_task).min(groups);
            // SAFETY: i8mm detected; the task writes only columns 2*g0..2*g1.
            unsafe { neon::gemm_task(fmt, weight, row_bytes, &packed, m, n, nb, g0, g1, ptr.get()) };
        };
        let tasks = groups.div_ceil(groups_per_task);
        if m < SMALL_BATCH_ROWS {
            crate::pool::for_each_index(tasks, task);
        } else {
            crate::threads::run_large(m * n * k, || (0..tasks).into_par_iter().for_each(task));
        }
        if n % 2 == 1 {
            let j = n - 1;
            let w = &weight[j * row_bytes..(j + 1) * row_bytes];
            for i in 0..m {
                out[i * n + j] = match fmt {
                    QFormat::Q4K => super::kdot::vec_dot_q4_k_q8_k(w, &a, i * nb, nb),
                    QFormat::Q5K => super::kdot::vec_dot_q5_k_q8_k(w, &a, i * nb, nb),
                    _ => super::kdot::vec_dot_q6_k_q8_k(w, &a, i * nb, nb),
                };
            }
        }
        Some(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (weight, x, out, m, n, k);
        None
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use crate::ops::kdot::{k45_layout, q4_k_scales_mins, Q6_K_BYTES};
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// `acc(2×2) += a(2×8) · b(2×8)ᵀ` on int8 rows; lanes are `[a0·b0, a0·b1, a1·b0, a1·b1]`.
    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        acc
    }

    /// Two little-endian f16 values (at `p0` and `p1`) as `[v0, v1, v0, v1]` (`FCVTL`).
    #[inline(always)]
    unsafe fn f16_pair(p0: *const u8, p1: *const u8) -> float32x4_t {
        let a = std::ptr::read_unaligned(p0 as *const u16);
        let b = std::ptr::read_unaligned(p1 as *const u16);
        let h = vcreate_u16(a as u64 | (b as u64) << 16 | (a as u64) << 32 | (b as u64) << 48);
        let out: float32x4_t;
        asm!("fcvtl {o:v}.4s, {i:v}.4h", o = out(vreg) out, i = in(vreg) h, options(pure, nomem, nostack));
        out
    }

    /// 8 bytes of each of two rows as one `SMMLA` right operand: `(bytes 0..8, 8..16)`.
    #[inline(always)]
    unsafe fn zip_rows(r0: *const u8, r1: *const u8) -> (uint8x16_t, uint8x16_t) {
        let a = vreinterpretq_u64_u8(vld1q_u8(r0));
        let b = vreinterpretq_u64_u8(vld1q_u8(r1));
        (
            vreinterpretq_u8_u64(vzip1q_u64(a, b)),
            vreinterpretq_u8_u64(vzip2q_u64(a, b)),
        )
    }

    /// `[Σ_j b0_j·m0_j, Σ b0·m1, Σ b1·m0, Σ b1·m1]` (8 terms each): the mins of weight
    /// rows 0/1 against the sub-block sums of activation rows 0/1, in `SMMLA` lane order.
    #[inline(always)]
    unsafe fn mins_tile(b0: int16x8_t, b1: int16x8_t, m0: int16x8_t, m1: int16x8_t) -> int32x4_t {
        let p = |b: int16x8_t, m: int16x8_t| vmlal_high_s16(vmull_s16(vget_low_s16(b), vget_low_s16(m)), b, m);
        vpaddq_s32(vpaddq_s32(p(b0, m0), p(b0, m1)), vpaddq_s32(p(b1, m0), p(b1, m1)))
    }

    /// Weight-row pairs `g0..g1` of a row-major K-quant matrix against all `m`
    /// activation rows, up to 4 activation row pairs at a time.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn gemm_task(
        fmt: QFormat,
        weight: &[u8],
        row_bytes: usize,
        packed: &PackedK,
        m: usize,
        n: usize,
        nb: usize,
        g0: usize,
        g1: usize,
        out: *mut f32,
    ) {
        assert!(weight.len() >= 2 * g1 * row_bytes);
        let pairs = m.div_ceil(2);
        assert!(
            packed.qs.len() >= pairs * nb * PAIR_BLOCK_BYTES
                && packed.d.len() >= pairs * nb * 4
                && packed.sums.len() >= pairs * nb * 16
        );
        macro_rules! run {
            ($tile:ident $(, $q5:literal)?) => {{
                let mut p = 0;
                while p < pairs {
                    let tp = (pairs - p).min(4);
                    for g in g0..g1 {
                        let w = weight.as_ptr().add(2 * g * row_bytes);
                        match tp {
                            4 => $tile::<4 $(, $q5)?>(w, row_bytes, packed, nb, p, g, m, n, out),
                            3 => $tile::<3 $(, $q5)?>(w, row_bytes, packed, nb, p, g, m, n, out),
                            2 => $tile::<2 $(, $q5)?>(w, row_bytes, packed, nb, p, g, m, n, out),
                            _ => $tile::<1 $(, $q5)?>(w, row_bytes, packed, nb, p, g, m, n, out),
                        }
                    }
                    p += tp;
                }
            }};
        }
        match fmt {
            QFormat::Q4K => run!(tile_q45k, false),
            QFormat::Q5K => run!(tile_q45k, true),
            _ => run!(tile_q6k),
        }
    }

    /// Stores tile `t` (activation rows `2(p0+t)`, `+1`) of weight rows `2g`, `2g+1`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn store<const TP: usize>(acc: &[float32x4_t; TP], p0: usize, g: usize, m: usize, n: usize, out: *mut f32) {
        for (t, acc) in acc.iter().enumerate() {
            let row0 = 2 * (p0 + t);
            vst1_f32(out.add(row0 * n + 2 * g), vget_low_f32(*acc));
            if row0 + 1 < m {
                vst1_f32(out.add((row0 + 1) * n + 2 * g), vget_high_f32(*acc));
            }
        }
    }

    /// Weight rows `2g, 2g+1` (`Q4_K`, or `Q5_K` when `Q5`) × `TP` activation row pairs.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn tile_q45k<const TP: usize, const Q5: bool>(
        w: *const u8,
        row_bytes: usize,
        packed: &PackedK,
        nb: usize,
        p0: usize,
        g: usize,
        m: usize,
        n: usize,
        out: *mut f32,
    ) {
        let (bytes, qs_off) = k45_layout(Q5);
        let rows = [w, w.add(row_bytes)];
        let m4 = vdupq_n_u8(0x0F);
        let one = vdupq_n_u8(1);
        let two = vdupq_n_u8(2);
        // TBL indices picking `[s0_j, s1_j, s0_j, s1_j]` as u32 lanes out of the zipped
        // scales `[s0_0, s1_0, s0_1, s1_1, ..]` (out-of-range indices read 0).
        const BASE: [u8; 16] = [
            0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80,
        ];
        let base = vld1q_u8(BASE.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); TP];
        for b in 0..nb {
            let blk = [rows[0].add(b * bytes), rows[1].add(b * bytes)];
            let (s0, mn0) = q4_k_scales_mins(std::slice::from_raw_parts(blk[0].add(4), 12));
            let (s1, mn1) = q4_k_scales_mins(std::slice::from_raw_parts(blk[1].add(4), 12));
            let sc = vzip1q_u8(
                vcombine_u8(vld1_u8(s0.as_ptr()), vdup_n_u8(0)),
                vcombine_u8(vld1_u8(s1.as_ptr()), vdup_n_u8(0)),
            );
            let mins = [
                vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn0.as_ptr()))),
                vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn1.as_ptr()))),
            ];
            // Fifth bits, zipped like the nibbles (Q5_K).
            let mut qh = [vdupq_n_u8(0); 4];
            if Q5 {
                let (a, b2) = zip_rows(blk[0].add(16), blk[1].add(16));
                let (c, d) = zip_rows(blk[0].add(32), blk[1].add(32));
                qh = [a, b2, c, d];
            }
            let mut iacc = [vdupq_n_s32(0); TP];
            for c in 0..4 {
                // Nibbles of bytes 32c..32c+32 of both rows: sub-blocks 2c (low) and 2c+1 (high).
                let q = blk.map(|r| r.add(qs_off + 32 * c));
                let (z0, z1) = zip_rows(q[0], q[1]);
                let (z2, z3) = zip_rows(q[0].add(16), q[1].add(16));
                let z = [z0, z1, z2, z3];
                let mut lo = z.map(|v| vandq_u8(v, m4));
                let mut hi = z.map(|v| vshrq_n_u8::<4>(v));
                if Q5 {
                    for i in 0..4 {
                        lo[i] = vorrq_u8(lo[i], vshlq_n_u8::<4>(vandq_u8(qh[i], one)));
                        hi[i] = vorrq_u8(hi[i], vshlq_n_u8::<3>(vandq_u8(qh[i], two)));
                        qh[i] = vshrq_n_u8::<2>(qh[i]);
                    }
                }
                let lo = lo.map(|v| vreinterpretq_s8_u8(v));
                let hi = hi.map(|v| vreinterpretq_s8_u8(v));
                let idx = vaddq_u8(base, vdupq_n_u8(4 * c as u8));
                let sc_lo = vreinterpretq_s32_u8(vqtbl1q_u8(sc, idx));
                let sc_hi = vreinterpretq_s32_u8(vqtbl1q_u8(sc, vaddq_u8(idx, two)));
                for (t, iacc) in iacc.iter_mut().enumerate() {
                    let ap = packed.qs.as_ptr().add(((p0 + t) * nb + b) * PAIR_BLOCK_BYTES + 128 * c);
                    let mut s_lo = smmla(vdupq_n_s32(0), vld1q_s8(ap), lo[0]);
                    let mut s_hi = smmla(vdupq_n_s32(0), vld1q_s8(ap.add(64)), hi[0]);
                    for i in 1..4 {
                        s_lo = smmla(s_lo, vld1q_s8(ap.add(16 * i)), lo[i]);
                        s_hi = smmla(s_hi, vld1q_s8(ap.add(64 + 16 * i)), hi[i]);
                    }
                    *iacc = vmlaq_s32(vmlaq_s32(*iacc, s_lo, sc_lo), s_hi, sc_hi);
                }
            }
            let d = f16_pair(blk[0], blk[1]);
            let dmin = f16_pair(blk[0].add(2), blk[1].add(2));
            for t in 0..TP {
                let pb = (p0 + t) * nb + b;
                let ad = vld1q_f32(packed.d.as_ptr().add(pb * 4));
                let sp = packed.sums.as_ptr().add(pb * 16);
                let msum = mins_tile(vld1q_s16(sp), vld1q_s16(sp.add(8)), mins[0], mins[1]);
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(iacc[t]), vmulq_f32(d, ad));
                acc[t] = vfmsq_f32(acc[t], vcvtq_f32_s32(msum), vmulq_f32(dmin, ad));
            }
        }
        store(&acc, p0, g, m, n, out);
    }

    /// Weight rows `2g, 2g+1` (`Q6_K`) × `TP` activation row pairs.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn tile_q6k<const TP: usize>(
        w: *const u8,
        row_bytes: usize,
        packed: &PackedK,
        nb: usize,
        p0: usize,
        g: usize,
        m: usize,
        n: usize,
        out: *mut f32,
    ) {
        let rows = [w, w.add(row_bytes)];
        let m4 = vdupq_n_u8(0x0F);
        let m3 = vdupq_n_u8(0x03);
        let off32 = vdupq_n_s8(32);
        // TBL indices putting `[s0_j, s1_j, s0_j, s1_j]` in the top byte of each u32 lane
        // (an arithmetic shift then sign-extends the int8 scales).
        const BASE: [u8; 16] = [
            0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 1,
        ];
        let base = vld1q_u8(BASE.as_ptr());
        let two = vdupq_n_u8(2);
        let mut acc = [vdupq_n_f32(0.0); TP];
        for b in 0..nb {
            let blk = [rows[0].add(b * Q6_K_BYTES), rows[1].add(b * Q6_K_BYTES)];
            let mut iacc = [vdupq_n_s32(0); TP];
            for half in 0..2 {
                // Scales of this half's 8 sub-blocks of 16 values, zipped.
                let sc = vzip1q_u8(
                    vcombine_u8(vld1_u8(blk[0].add(192 + 8 * half)), vdup_n_u8(0)),
                    vcombine_u8(vld1_u8(blk[1].add(192 + 8 * half)), vdup_n_u8(0)),
                );
                let ql = blk.map(|r| r.add(64 * half));
                let qhp = blk.map(|r| r.add(128 + 32 * half));
                // ql bytes 0..64 and qh bytes 0..32 of both rows, zipped 8 at a time.
                let mut l = [vdupq_n_u8(0); 8];
                for i in 0..4 {
                    (l[2 * i], l[2 * i + 1]) = zip_rows(ql[0].add(16 * i), ql[1].add(16 * i));
                }
                let (h0, h1) = zip_rows(qhp[0], qhp[1]);
                let (h2, h3) = zip_rows(qhp[0].add(16), qhp[1].add(16));
                let mut qh = [h0, h1, h2, h3];
                // Values 32·gq..32·gq+32 of this half: nibble gq/2 of ql bytes
                // 32·(gq%2)..+32, with bits 2gq..2gq+2 of qh.
                for gq in 0..4 {
                    let v: [int8x16_t; 4] = std::array::from_fn(|i| {
                        let lq = l[(gq % 2) * 4 + i];
                        let nib = if gq < 2 { vandq_u8(lq, m4) } else { vshrq_n_u8::<4>(lq) };
                        let q = vorrq_u8(nib, vshlq_n_u8::<4>(vandq_u8(qh[i], m3)));
                        vsubq_s8(vreinterpretq_s8_u8(q), off32)
                    });
                    for h in qh.iter_mut() {
                        *h = vshrq_n_u8::<2>(*h);
                    }
                    let idx = vaddq_u8(base, vdupq_n_u8(4 * gq as u8));
                    let sc_a = vshrq_n_s32::<24>(vreinterpretq_s32_u8(vqtbl1q_u8(sc, idx)));
                    let sc_b = vshrq_n_s32::<24>(vreinterpretq_s32_u8(vqtbl1q_u8(sc, vaddq_u8(idx, two))));
                    for (t, iacc) in iacc.iter_mut().enumerate() {
                        let ap = packed
                            .qs
                            .as_ptr()
                            .add(((p0 + t) * nb + b) * PAIR_BLOCK_BYTES + 256 * half + 64 * gq);
                        let mut s_a = smmla(vdupq_n_s32(0), vld1q_s8(ap), v[0]);
                        let mut s_b = smmla(vdupq_n_s32(0), vld1q_s8(ap.add(32)), v[2]);
                        s_a = smmla(s_a, vld1q_s8(ap.add(16)), v[1]);
                        s_b = smmla(s_b, vld1q_s8(ap.add(48)), v[3]);
                        *iacc = vmlaq_s32(vmlaq_s32(*iacc, s_a, sc_a), s_b, sc_b);
                    }
                }
            }
            let d = f16_pair(blk[0].add(208), blk[1].add(208));
            for t in 0..TP {
                let ad = vld1q_f32(packed.d.as_ptr().add(((p0 + t) * nb + b) * 4));
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(iacc[t]), vmulq_f32(d, ad));
            }
        }
        store(&acc, p0, g, m, n, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kdot::{quantize_q8_k, scalar_dot_q4_k_q8_k, scalar_dot_q5_k_q8_k, scalar_dot_q6_k_q8_k};

    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 400.0)
            .collect()
    }

    /// Random super-blocks (every bit pattern of the scales, mins, nibbles and high
    /// bits, including negative `Q6_K` scales) with sane f16 `d` / `dmin` fields.
    fn weights(fmt: QFormat, n: usize, k: usize) -> Vec<u8> {
        let bytes = fmt.block().1;
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ bytes as u64;
        let mut w: Vec<u8> = (0..n * k / QK_K * bytes)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect();
        let d_offsets: &[usize] = if fmt == QFormat::Q6K { &[208] } else { &[0, 2] };
        for (b, blk) in w.chunks_exact_mut(bytes).enumerate() {
            for (i, &o) in d_offsets.iter().enumerate() {
                let d = half::f16::from_f32(0.001 + 0.0007 * ((b * 3 + i) % 11) as f32);
                blk[o..o + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        w
    }

    /// Every format, odd and even row counts on both sides, against the scalar dots.
    #[test]
    fn gemm_matches_scalar_dots() {
        if !crate::ops::repack::has_i8mm() {
            return;
        }
        for fmt in [QFormat::Q4K, QFormat::Q5K, QFormat::Q6K] {
            let (n, k) = (13, 3 * QK_K);
            let nb = k / QK_K;
            let row_bytes = nb * fmt.block().1;
            let w = weights(fmt, n, k);
            for m in [1usize, 2, 7, 9, 33] {
                let x = data(m * k, m);
                let mut out = vec![0f32; m * n];
                gemm_k_i8mm(fmt, &w, &x, &mut out, m, n, k).unwrap();
                let a = quantize_q8_k(&x);
                for i in 0..m {
                    for j in 0..n {
                        let wr = &w[j * row_bytes..(j + 1) * row_bytes];
                        let want = match fmt {
                            QFormat::Q4K => scalar_dot_q4_k_q8_k(wr, &a, i * nb, nb),
                            QFormat::Q5K => scalar_dot_q5_k_q8_k(wr, &a, i * nb, nb),
                            _ => scalar_dot_q6_k_q8_k(wr, &a, i * nb, nb),
                        };
                        let got = out[i * n + j];
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "{fmt:?} m={m} [{i},{j}]: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod bench {
    use super::*;
    use crate::ops::qdot::linear_quantized;

    /// `cargo test --release -p rllm-backend-cpu kmm_bench -- --ignored --nocapture`:
    /// GOPS of the i8mm GEMM, the SDOT multi-row path and dequantize + F32 GEMM.
    #[test]
    #[ignore]
    fn kmm_bench() {
        let shapes = [(2048usize, 2048usize), (8192, 2048), (2048, 8192)];
        for fmt in [QFormat::Q4K, QFormat::Q5K, QFormat::Q6K] {
            let ws: Vec<Vec<u8>> = shapes
                .iter()
                .map(|&(n, k)| {
                    let w: Vec<f32> = (0..n * k)
                        .map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 400.0)
                        .collect();
                    match fmt {
                        QFormat::Q4K => crate::ops::quant::quantize_f32_to_q4_k(&w),
                        QFormat::Q5K => crate::ops::quant::quantize_f32_to_q5_k(&w),
                        _ => crate::ops::quant::quantize_f32_to_q6_k(&w),
                    }
                })
                .collect();
            for m in [2usize, 4, 8, 16, 32, 64, 128, 256] {
                let mut line = format!("{fmt:?} m={m:4}");
                for path in 0..3 {
                    let mut total = 0.0;
                    for (&(n, k), w) in shapes.iter().zip(&ws) {
                        let x: Vec<f32> = (0..m * k)
                            .map(|i| ((i * 104729 % 2001) as f32 - 1000.0) / 400.0)
                            .collect();
                        let mut out = vec![0f32; m * n];
                        let mut wf = vec![0f32; n * k];
                        let mut run = || match path {
                            0 => {
                                gemm_k_i8mm(fmt, w, &x, &mut out, m, n, k).unwrap();
                            }
                            1 => linear_quantized(fmt, w, &x, &mut out, m, n, k),
                            _ => {
                                let dt = match fmt {
                                    QFormat::Q4K => rllm_core::dtype::DType::Q4_K,
                                    QFormat::Q5K => rllm_core::dtype::DType::Q5_K,
                                    _ => rllm_core::dtype::DType::Q6_K,
                                };
                                let rb = dt.storage_bytes(k);
                                wf.par_chunks_mut(k)
                                    .zip(w.par_chunks(rb))
                                    .for_each(|(d, s)| crate::ops::quant::dequantize_into(dt, s, d).unwrap());
                                crate::ops::blas::sgemm_nt(&x, &wf, &mut out, m, k, n);
                            }
                        };
                        run();
                        let reps = 10;
                        let t = std::time::Instant::now();
                        for _ in 0..reps {
                            run();
                        }
                        total += t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                    }
                    line += &format!("  {:>7.0}us", total);
                }
                println!("{line}   (i8mm, sdot, dequant+blas)");
            }
        }
    }
}
