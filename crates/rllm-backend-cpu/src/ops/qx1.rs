//! Dot products for the legacy "type-1" formats `Q4_1` and `Q5_1`: 32-value blocks with
//! an f16 scale `d` and an f16 offset `m`, so each value is `d·q + m` (`q` in 0..16 or
//! 0..32; `Q5_1` stores the fifth bits in a 32-bit `qh`).
//!
//! Activations are quantized to `Q8_0` blocks with their per-block sums, which fold the
//! offset in once per block, as llama.cpp's `Q8_1` does:
//!
//! `dot = Σ_b d_a · (d_w · Σ q·a + m_w · Σ a)`

#![allow(clippy::chunks_exact_to_as_chunks)]

use super::qdot::{Q8Activations, QK};
use half::f16;

/// Bytes of one `Q4_1` block: `d`, `m`, 16 nibble bytes.
pub const Q4_1_BYTES: usize = 20;
/// Bytes of one `Q5_1` block: `d`, `m`, 32 fifth bits, 16 nibble bytes.
pub const Q5_1_BYTES: usize = 24;

/// `(bytes per block, offset of the nibbles)` of `Q4_1` (`Q5 = false`) or `Q5_1`.
#[inline(always)]
const fn layout(q5: bool) -> (usize, usize) {
    if q5 {
        (Q5_1_BYTES, 8)
    } else {
        (Q4_1_BYTES, 4)
    }
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

#[cfg(target_arch = "aarch64")]
fn has_dotprod() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// Dot products of one `Q4_1` (`Q5 = false`) or `Q5_1` weight row with `R` activation
/// rows whose blocks start at `offs[r]` (`nb` blocks each). The activations must carry
/// their per-block sums.
#[inline]
pub fn dot_rows<const R: usize, const Q5: bool>(w: &[u8], a: &Q8Activations, offs: [usize; R], nb: usize) -> [f32; R] {
    #[cfg(target_arch = "aarch64")]
    if has_dotprod() {
        // SAFETY: dotprod detected at runtime; bounds are asserted inside.
        return unsafe {
            if R == 1 {
                std::array::from_fn(|_| neon::dot_one::<Q5>(w, a, offs[0], nb))
            } else {
                neon::dot_rows::<R, Q5>(w, a, offs, nb)
            }
        };
    }
    std::array::from_fn(|r| scalar_dot::<Q5>(w, a, offs[r], nb))
}

/// Portable reference implementation of [`dot_rows`] for one activation row.
pub fn scalar_dot<const Q5: bool>(w: &[u8], a: &Q8Activations, off: usize, nb: usize) -> f32 {
    let (bytes, qs_off) = layout(Q5);
    let mut sum = 0f32;
    for b in 0..nb {
        let wb = &w[b * bytes..(b + 1) * bytes];
        let qh = if Q5 {
            u32::from_le_bytes([wb[4], wb[5], wb[6], wb[7]])
        } else {
            0
        };
        let aq = &a.qs[(off + b) * QK..(off + b + 1) * QK];
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = wb[qs_off + j];
            let x0 = (byte & 0x0F) as i32 | (((qh >> j) & 1) << 4) as i32;
            let x1 = (byte >> 4) as i32 | (((qh >> (j + 16)) & 1) << 4) as i32;
            isum += x0 * aq[j] as i32 + x1 * aq[j + 16] as i32;
        }
        let da = a.d[off + b];
        sum += da * (f16_at(wb, 0) * isum as f32 + f16_at(wb, 2) * a.sums[off + b] as f32);
    }
    sum
}

/// `out[M, N] = X[M, K] · W[N, K]ᵀ` for a row-major `Q4_1` (`Q5 = false`) or `Q5_1`
/// weight using i8mm `SMMLA`, or `None` without i8mm. Pairs of weight rows are unpacked
/// and interleaved on the fly (as for `Q8_0` in [`super::repack::gemm_q8_0_i8mm`]); rows
/// past the last multiple of four use [`dot_rows`].
pub fn gemm_i8mm<const Q5: bool>(
    weight: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Option<()> {
    if !super::repack::has_i8mm() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use super::repack::{pack_pairs, OutPtr, SMALL_BATCH_ROWS};
        use rayon::prelude::*;
        let nb = k / QK;
        let row_bytes = nb * layout(Q5).0;
        debug_assert_eq!(weight.len(), n * row_bytes);
        debug_assert_eq!(x.len(), m * k);
        let a = super::qdot::quantize_activations_impl(x, true);
        let packed = pack_pairs(&a, m, nb);
        let groups = n / 4;
        let ptr = OutPtr(out.as_mut_ptr());
        let groups_per_task = (super::gemv_rows_per_task(row_bytes) / (4 * m.div_ceil(4))).max(1);
        let task = |t: usize| {
            let g0 = t * groups_per_task;
            let g1 = (g0 + groups_per_task).min(groups);
            // SAFETY: i8mm detected; the task writes only columns 4*g0..4*g1.
            unsafe { neon::gemm_task::<Q5>(weight, row_bytes, &packed, m, n, nb, g0, g1, ptr.get()) };
        };
        let tasks = groups.div_ceil(groups_per_task);
        if m < SMALL_BATCH_ROWS {
            crate::pool::for_each_index(tasks, task);
        } else {
            crate::threads::run_large(m * n * k, || (0..tasks).into_par_iter().for_each(task));
        }
        for j in 4 * groups..n {
            let w = &weight[j * row_bytes..(j + 1) * row_bytes];
            for i in 0..m {
                out[i * n + j] = dot_rows::<1, Q5>(w, &a, [i * nb], nb)[0];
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
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        acc
    }

    /// The fifth bits of a `Q5_1` block (`qh` at `p`) as `0x10` bytes: `(values 0..16,
    /// values 16..32)`. One `TBL` spreads each `qh` byte over eight lanes, a bit test
    /// against `[1, 2, 4, .., 128]` picks each lane's bit.
    #[inline(always)]
    unsafe fn high_bits(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        const IDX: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
        let v = vreinterpretq_u8_u32(vdupq_n_u32(std::ptr::read_unaligned(p as *const u32)));
        let idx = vld1q_u8(IDX.as_ptr());
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let bit16 = vdupq_n_u8(0x10);
        let h_lo = vqtbl1q_u8(v, idx);
        let h_hi = vqtbl1q_u8(v, vaddq_u8(idx, vdupq_n_u8(2)));
        (
            vandq_u8(vtstq_u8(h_lo, bits), bit16),
            vandq_u8(vtstq_u8(h_hi, bits), bit16),
        )
    }

    /// `[d, m]` of the block at `p` as f32 (`FCVTL`).
    #[inline(always)]
    unsafe fn dm(p: *const u8) -> float32x2_t {
        let h = vreinterpret_u16_u32(vld1_dup_u32(p as *const u32));
        let out: float32x4_t;
        asm!("fcvtl {o:v}.4s, {i:v}.4h", o = out(vreg) out, i = in(vreg) h, options(pure, nomem, nostack));
        vget_low_f32(out)
    }

    /// One activation row (decode): two blocks per iteration for instruction-level
    /// parallelism. `[d_w, m_w]·[d_a, d_a·Σa]` gives both scales in one multiply; lane 1
    /// of its running sum is the offset term.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn dot_one<const Q5: bool>(w: &[u8], a: &Q8Activations, off: usize, nb: usize) -> f32 {
        let (bytes, qs_off) = layout(Q5);
        assert!(w.len() >= nb * bytes);
        assert!(a.qs.len() >= (off + nb) * QK && a.dsum.len() >= 2 * (off + nb));
        let wp = w.as_ptr();
        let ap = a.qs.as_ptr().add(off * QK);
        let ds = a.dsum.as_ptr().add(2 * off);
        let mask = vdupq_n_u8(0x0F);
        let block = |b: usize| -> (int32x4_t, float32x2_t) {
            let p = wp.add(b * bytes);
            let q = vld1q_u8(p.add(qs_off));
            let mut lo = vandq_u8(q, mask);
            let mut hi = vshrq_n_u8::<4>(q);
            if Q5 {
                let (h_lo, h_hi) = high_bits(p.add(4));
                lo = vorrq_u8(lo, h_lo);
                hi = vorrq_u8(hi, h_hi);
            }
            let x = ap.add(b * QK);
            let i = sdot(
                sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(lo), vld1q_s8(x)),
                vreinterpretq_s8_u8(hi),
                vld1q_s8(x.add(16)),
            );
            (i, vmul_f32(dm(p), vld1_f32(ds.add(2 * b))))
        };
        let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut off0, mut off1) = (vdup_n_f32(0.0), vdup_n_f32(0.0));
        let mut b = 0;
        while b + 1 < nb {
            let (i0, f0) = block(b);
            let (i1, f1) = block(b + 1);
            acc0 = vfmaq_lane_f32::<0>(acc0, vcvtq_f32_s32(i0), f0);
            acc1 = vfmaq_lane_f32::<0>(acc1, vcvtq_f32_s32(i1), f1);
            off0 = vadd_f32(off0, f0);
            off1 = vadd_f32(off1, f1);
            b += 2;
        }
        if b < nb {
            let (i0, f0) = block(b);
            acc0 = vfmaq_lane_f32::<0>(acc0, vcvtq_f32_s32(i0), f0);
            off0 = vadd_f32(off0, f0);
        }
        vaddvq_f32(vaddq_f32(acc0, acc1)) + vget_lane_f32::<1>(vadd_f32(off0, off1))
    }

    /// Each weight block is unpacked once for all `R` activation rows; the offset term
    /// `m_w·d_a·Σa` is accumulated separately in scalar registers.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn dot_rows<const R: usize, const Q5: bool>(
        w: &[u8],
        a: &Q8Activations,
        offs: [usize; R],
        nb: usize,
    ) -> [f32; R] {
        let (bytes, qs_off) = layout(Q5);
        assert!(w.len() >= nb * bytes);
        for &o in &offs {
            assert!(a.qs.len() >= (o + nb) * QK && a.d.len() >= o + nb && a.sums.len() >= o + nb);
        }
        let wp = w.as_ptr();
        let mask = vdupq_n_u8(0x0F);
        let mut acc = [vdupq_n_f32(0.0); R];
        let mut offset = [0f32; R];
        for b in 0..nb {
            let p = wp.add(b * bytes);
            let q = vld1q_u8(p.add(qs_off));
            let mut lo = vandq_u8(q, mask);
            let mut hi = vshrq_n_u8::<4>(q);
            if Q5 {
                let (h_lo, h_hi) = high_bits(p.add(4));
                lo = vorrq_u8(lo, h_lo);
                hi = vorrq_u8(hi, h_hi);
            }
            let (lo, hi) = (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi));
            let (dw, mw) = (f16_at(w, b * bytes), f16_at(w, b * bytes + 2));
            for r in 0..R {
                let blk = offs[r] + b;
                let ap = a.qs.as_ptr().add(blk * QK);
                let i = sdot(sdot(vdupq_n_s32(0), lo, vld1q_s8(ap)), hi, vld1q_s8(ap.add(16)));
                let da = *a.d.get_unchecked(blk);
                acc[r] = vmlaq_n_f32(acc[r], vcvtq_f32_s32(i), dw * da);
                offset[r] += mw * da * *a.sums.get_unchecked(blk) as f32;
            }
        }
        std::array::from_fn(|r| vaddvq_f32(acc[r]) + offset[r])
    }

    /// `acc(2×2) += a(2×8) · b(2×8)ᵀ` on int8 rows; lanes are `[a0·b0, a0·b1, a1·b0, a1·b1]`.
    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
        acc
    }

    /// Four f16 bit patterns as f32 (`FCVTL`).
    #[inline(always)]
    unsafe fn f16x4_from(h: uint16x4_t) -> float32x4_t {
        let out: float32x4_t;
        asm!("fcvtl {o:v}.4s, {i:v}.4h", o = out(vreg) out, i = in(vreg) h, options(pure, nomem, nostack));
        out
    }

    /// Bytes of one unpacked block of a 4-row group: eight 16-byte `SMMLA` operands.
    const UNPACKED: usize = 128;

    /// One block of a 4-row group, ready for the tile: the `SMMLA` right operands
    /// `c0_01, c1_01, c2_01, c3_01, c0_23, ..` (values 0..8, 8..16, 16..24, 24..32 of
    /// rows 0 and 1, then rows 2 and 3), `[16·d0..16·d3]` and the offsets `[m0..m3]`.
    struct Block {
        c: [int8x16_t; 8],
        d: float32x4_t,
        m: float32x4_t,
    }

    /// The u32 at byte `o` of each of the four rows.
    #[inline(always)]
    unsafe fn lanes4(rows: &[*const u8; 4], o: usize) -> uint32x4_t {
        let ld = |r: usize| std::ptr::read_unaligned(rows[r].add(o) as *const u32);
        let v = vdupq_n_u32(ld(0));
        let v = vsetq_lane_u32::<1>(ld(1), v);
        let v = vsetq_lane_u32::<2>(ld(2), v);
        vsetq_lane_u32::<3>(ld(3), v)
    }

    /// The nibble bytes of two rows are interleaved in 8-byte halves first, so their
    /// low nibbles are already the operands for values 0..8 and 8..16 (high nibbles:
    /// 16..24, 24..32). `Q5_1` values are stored as `q - 16` in -16..16: `SLI` inserts
    /// the inverted fifth bit's mask (`0xF0`, i.e. -16, where the bit is 0) above each
    /// nibble, and the offset becomes `m + 16·d`.
    #[inline(always)]
    unsafe fn block<const Q5: bool>(rows: &[*const u8; 4], o: usize) -> Block {
        let qs_off = layout(Q5).1;
        let zip = |a: *const u8, b: *const u8| {
            let (a, b) = (
                vld1q_u64(a.add(o + qs_off) as *const u64),
                vld1q_u64(b.add(o + qs_off) as *const u64),
            );
            (
                vreinterpretq_u8_u64(vzip1q_u64(a, b)),
                vreinterpretq_u8_u64(vzip2q_u64(a, b)),
            )
        };
        let (a01, b01) = zip(rows[0], rows[1]);
        let (a23, b23) = zip(rows[2], rows[3]);
        let mask = vdupq_n_u8(0x0F);
        let c = if Q5 {
            // Inverted qh of rows 0..3; byte 4r + j holds the bits of values 8j..8j+8.
            let nqh = vmvnq_u32(lanes4(rows, o + 4));
            let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            const IDX01: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4];
            const IDX23: [u8; 16] = [8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12];
            let (i01, i23) = (vld1q_u8(IDX01.as_ptr()), vld1q_u8(IDX23.as_ptr()));
            // Masks for byte j of each row: qh shifted down by 8j.
            let h = [
                nqh,
                vshrq_n_u32::<8>(nqh),
                vshrq_n_u32::<16>(nqh),
                vshrq_n_u32::<24>(nqh),
            ]
            .map(|v| vreinterpretq_u8_u32(v));
            let hm = |j: usize, idx: uint8x16_t| vtstq_u8(vqtbl1q_u8(h[j], idx), bits);
            let ins = |q: uint8x16_t, j: usize, idx: uint8x16_t| vreinterpretq_s8_u8(vsliq_n_u8::<4>(q, hm(j, idx)));
            [
                ins(a01, 0, i01),
                ins(b01, 1, i01),
                ins(vshrq_n_u8::<4>(a01), 2, i01),
                ins(vshrq_n_u8::<4>(b01), 3, i01),
                ins(a23, 0, i23),
                ins(b23, 1, i23),
                ins(vshrq_n_u8::<4>(a23), 2, i23),
                ins(vshrq_n_u8::<4>(b23), 3, i23),
            ]
        } else {
            [
                vandq_u8(a01, mask),
                vandq_u8(b01, mask),
                vshrq_n_u8::<4>(a01),
                vshrq_n_u8::<4>(b01),
                vandq_u8(a23, mask),
                vandq_u8(b23, mask),
                vshrq_n_u8::<4>(a23),
                vshrq_n_u8::<4>(b23),
            ]
            .map(|v| vreinterpretq_s8_u8(v))
        };
        // The four rows' [d, m] pairs (one u32 lane each): d in even, m in odd u16 lanes.
        let dm = vreinterpretq_u16_u32(lanes4(rows, o));
        let (d, m) = (vuzp1q_u16(dm, dm), vuzp2q_u16(dm, dm));
        let d = vmulq_f32(f16x4_from(vget_low_u16(d)), vdupq_n_f32(16.0));
        let m = f16x4_from(vget_low_u16(m));
        Block {
            c,
            d,
            m: if Q5 { vaddq_f32(m, d) } else { m },
        }
    }

    /// Unpacks the `nb` blocks of weight rows `w`, `+row_bytes`, .. (4 rows) into
    /// `SMMLA` operands (`ops`, 8 per block) and scales (`sc`: per block `d`, then `m`).
    #[inline(always)]
    unsafe fn unpack_group<const Q5: bool>(w: *const u8, row_bytes: usize, nb: usize, ops: *mut i8, sc: *mut f32) {
        let bytes = layout(Q5).0;
        let rows = [w, w.add(row_bytes), w.add(2 * row_bytes), w.add(3 * row_bytes)];
        for b in 0..nb {
            let blk = block::<Q5>(&rows, b * bytes);
            let dst = ops.add(b * UNPACKED);
            for (i, c) in blk.c.iter().enumerate() {
                vst1q_s8(dst.add(16 * i), *c);
            }
            vst1q_f32(sc.add(8 * b), blk.d);
            vst1q_f32(sc.add(8 * b + 4), blk.m);
        }
    }

    /// Weight-row groups `g0..g1` (4 rows each) against all `m` activation rows, up to
    /// 4 row pairs at a time. Up to 8 rows each group is unpacked in registers; for more,
    /// once into a buffer (8 KB per 2048 columns), so the unpacking is not repeated for
    /// every 4 activation row pairs.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "dotprod,i8mm")]
    pub(super) unsafe fn gemm_task<const Q5: bool>(
        weight: &[u8],
        row_bytes: usize,
        packed: &crate::ops::repack::PackedPairs,
        m: usize,
        n: usize,
        nb: usize,
        g0: usize,
        g1: usize,
        out: *mut f32,
    ) {
        assert!(weight.len() >= 4 * g1 * row_bytes);
        let pairs = m.div_ceil(2);
        assert!(
            packed.qs.len() >= pairs * nb * 64
                && packed.scales.len() >= pairs * nb * 4
                && packed.sums.len() >= pairs * nb * 4
        );
        thread_local! {
            /// Per-thread unpacking buffers, reused across tasks (never shrunk).
            static BUF: std::cell::RefCell<(Vec<i8>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        BUF.with_borrow_mut(|(ops, sc)| {
            let (ol, sl) = ((g1 - g0) * nb * UNPACKED, (g1 - g0) * nb * 8);
            if ops.len() < ol {
                ops.resize(ol, 0);
            }
            if sc.len() < sl {
                sc.resize(sl, 0.0);
            }
            run_groups::<Q5>(weight, row_bytes, packed, m, n, nb, g0, g1, out, ops, sc);
        });
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn run_groups<const Q5: bool>(
        weight: &[u8],
        row_bytes: usize,
        packed: &crate::ops::repack::PackedPairs,
        m: usize,
        n: usize,
        nb: usize,
        g0: usize,
        g1: usize,
        out: *mut f32,
        ops: &mut [i8],
        sc: &mut [f32],
    ) {
        let pairs = m.div_ceil(2);
        if pairs <= 4 {
            // One pass over the activations (up to 8 rows): unpack in registers, no
            // buffer. Re-unpacking per pass is no faster than the buffer for more rows.
            let bytes = layout(Q5).0;
            for g in g0..g1 {
                let w = weight.as_ptr().add(4 * g * row_bytes);
                let rows = [w, w.add(row_bytes), w.add(2 * row_bytes), w.add(3 * row_bytes)];
                let src = |b: usize| block::<Q5>(&rows, b * bytes);
                match pairs {
                    4 => tile::<4>(src, packed, nb, 0, g, m, n, out),
                    3 => tile::<3>(src, packed, nb, 0, g, m, n, out),
                    2 => tile::<2>(src, packed, nb, 0, g, m, n, out),
                    _ => tile::<1>(src, packed, nb, 0, g, m, n, out),
                }
            }
            return;
        }
        for g in g0..g1 {
            let i = g - g0;
            unpack_group::<Q5>(
                weight.as_ptr().add(4 * g * row_bytes),
                row_bytes,
                nb,
                ops.as_mut_ptr().add(i * nb * UNPACKED),
                sc.as_mut_ptr().add(i * nb * 8),
            );
        }
        let mut p = 0;
        while p < pairs {
            let tp = (pairs - p).min(4);
            for g in g0..g1 {
                let i = g - g0;
                let (o, s) = (ops.as_ptr().add(i * nb * UNPACKED), sc.as_ptr().add(i * nb * 8));
                let src = |b: usize| {
                    let c = o.add(b * UNPACKED);
                    Block {
                        c: std::array::from_fn(|j| vld1q_s8(c.add(16 * j))),
                        d: vld1q_f32(s.add(8 * b)),
                        m: vld1q_f32(s.add(8 * b + 4)),
                    }
                };
                match tp {
                    4 => tile::<4>(src, packed, nb, p, g, m, n, out),
                    3 => tile::<3>(src, packed, nb, p, g, m, n, out),
                    2 => tile::<2>(src, packed, nb, p, g, m, n, out),
                    _ => tile::<1>(src, packed, nb, p, g, m, n, out),
                }
            }
            p += tp;
        }
    }

    /// A 4-row group (block `b` from `src(b)`) × `TP` activation row pairs over all
    /// `nb` blocks.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn tile<const TP: usize>(
        src: impl Fn(usize) -> Block,
        packed: &crate::ops::repack::PackedPairs,
        nb: usize,
        p0: usize,
        g: usize,
        m: usize,
        n: usize,
        out: *mut f32,
    ) {
        let mut acc01 = [vdupq_n_f32(0.0); TP];
        let mut acc23 = [vdupq_n_f32(0.0); TP];
        for b in 0..nb {
            let Block { c, d, m: mv } = src(b);
            let [c0_01, c1_01, c2_01, c3_01, c0_23, c1_23, c2_23, c3_23] = c;
            let d01 = vcombine_f32(vget_low_f32(d), vget_low_f32(d));
            let d23 = vcombine_f32(vget_high_f32(d), vget_high_f32(d));
            let m01 = vcombine_f32(vget_low_f32(mv), vget_low_f32(mv));
            let m23 = vcombine_f32(vget_high_f32(mv), vget_high_f32(mv));
            for t in 0..TP {
                let pb = (p0 + t) * nb + b;
                let ap = packed.qs.as_ptr().add(pb * 64);
                let (x0, x1, x2, x3) = (
                    vld1q_s8(ap),
                    vld1q_s8(ap.add(16)),
                    vld1q_s8(ap.add(32)),
                    vld1q_s8(ap.add(48)),
                );
                let mut i01 = smmla(vdupq_n_s32(0), x0, c0_01);
                let mut i23 = smmla(vdupq_n_s32(0), x0, c0_23);
                i01 = smmla(i01, x1, c1_01);
                i23 = smmla(i23, x1, c1_23);
                i01 = smmla(i01, x2, c2_01);
                i23 = smmla(i23, x2, c2_23);
                i01 = smmla(i01, x3, c3_01);
                i23 = smmla(i23, x3, c3_23);
                let xs = vld1q_f32(packed.scales.as_ptr().add(pb * 4));
                let xsum = vld1q_f32(packed.sums.as_ptr().add(pb * 4));
                acc01[t] = vfmaq_f32(vfmaq_f32(acc01[t], m01, xsum), vcvtq_f32_s32(i01), vmulq_f32(d01, xs));
                acc23[t] = vfmaq_f32(vfmaq_f32(acc23[t], m23, xsum), vcvtq_f32_s32(i23), vmulq_f32(d23, xs));
            }
        }
        for t in 0..TP {
            let row0 = 2 * (p0 + t);
            vst1q_f32(
                out.add(row0 * n + 4 * g),
                vcombine_f32(vget_low_f32(acc01[t]), vget_low_f32(acc23[t])),
            );
            if row0 + 1 < m {
                vst1q_f32(
                    out.add((row0 + 1) * n + 4 * g),
                    vcombine_f32(vget_high_f32(acc01[t]), vget_high_f32(acc23[t])),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::qdot::quantize_activations;
    use crate::ops::quant::{dequantize_q4_1, dequantize_q5_1};

    fn data(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 400.0)
            .collect()
    }

    /// Random blocks (every bit pattern of nibbles and fifth bits) with sane `d`, `m`.
    pub(crate) fn random_blocks(q5: bool, nb: usize, seed: u64) -> Vec<u8> {
        let bytes = layout(q5).0;
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        let mut w: Vec<u8> = (0..nb * bytes)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect();
        for (b, blk) in w.chunks_exact_mut(bytes).enumerate() {
            let d = f16::from_f32(0.002 + 0.001 * (b % 7) as f32);
            let m = f16::from_f32(-0.03 + 0.01 * (b % 5) as f32);
            blk[..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&m.to_le_bytes());
        }
        w
    }

    #[test]
    fn dots_match_dequantized_reference() {
        for q5 in [false, true] {
            let nb = 9;
            let w = random_blocks(q5, nb, 3);
            let mut wf = vec![0f32; nb * QK];
            if q5 {
                dequantize_q5_1(&w, &mut wf);
            } else {
                dequantize_q4_1(&w, &mut wf);
            }
            let x = data(3 * nb * QK, 4);
            let a = quantize_activations(&x);
            let offs = [0, nb, 2 * nb];
            let got = if q5 {
                dot_rows::<3, true>(&w, &a, offs, nb)
            } else {
                dot_rows::<3, false>(&w, &a, offs, nb)
            };
            for r in 0..3 {
                let slow = if q5 {
                    scalar_dot::<true>(&w, &a, offs[r], nb)
                } else {
                    scalar_dot::<false>(&w, &a, offs[r], nb)
                };
                // The quantized activations against the exact weights.
                let dense: f32 = (0..nb * QK)
                    .map(|i| wf[i] * a.qs[offs[r] * QK + i] as f32 * a.d[offs[r] + i / QK])
                    .sum();
                assert!(
                    (got[r] - slow).abs() <= 1e-4 * slow.abs().max(1.0),
                    "q5={q5} r={r}: {} vs {slow}",
                    got[r]
                );
                // The single-row (decode) kernel.
                let one = if q5 {
                    dot_rows::<1, true>(&w, &a, [offs[r]], nb)
                } else {
                    dot_rows::<1, false>(&w, &a, [offs[r]], nb)
                };
                assert!(
                    (one[0] - slow).abs() <= 1e-4 * slow.abs().max(1.0),
                    "q5={q5} r={r}: {} vs {slow}",
                    one[0]
                );
                assert!(
                    (slow - dense).abs() <= 1e-3 * dense.abs().max(1.0),
                    "q5={q5} r={r}: {slow} vs {dense}"
                );
            }
        }
    }

    #[test]
    fn gemm_matches_scalar_dots() {
        if !crate::ops::repack::has_i8mm() {
            return;
        }
        for q5 in [false, true] {
            let (n, nb) = (13, 3);
            let k = nb * QK;
            let w = random_blocks(q5, n * nb, 7);
            let row_bytes = nb * layout(q5).0;
            for m in [1usize, 2, 7, 9, 33] {
                let x = data(m * k, m);
                let mut out = vec![0f32; m * n];
                if q5 {
                    gemm_i8mm::<true>(&w, &x, &mut out, m, n, k).unwrap();
                } else {
                    gemm_i8mm::<false>(&w, &x, &mut out, m, n, k).unwrap();
                }
                let a = quantize_activations(&x);
                for i in 0..m {
                    for j in 0..n {
                        let wr = &w[j * row_bytes..(j + 1) * row_bytes];
                        let want = if q5 {
                            scalar_dot::<true>(wr, &a, i * nb, nb)
                        } else {
                            scalar_dot::<false>(wr, &a, i * nb, nb)
                        };
                        let got = out[i * n + j];
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "q5={q5} m={m} [{i},{j}]: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
    /// Micro-benchmark against the `Q8_0` i8mm GEMM on the same shapes:
    /// `cargo test --release -p rllm-backend-cpu qx1_gemm_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    #[cfg(target_arch = "aarch64")]
    fn qx1_gemm_bench() {
        let shapes = [(2048usize, 2048usize), (8192, 2048), (2048, 8192)];
        for m in [8usize, 16, 32, 64, 128] {
            let mut line = format!("m={m:4}");
            for fmt in 0..3 {
                let mut total = 0.0;
                for &(n, k) in &shapes {
                    let w = match fmt {
                        0 => {
                            let mut w = vec![0u8; n * k / 32 * 34];
                            crate::ops::quant::quantize_f32_to_q8_0(&data(n * k, 1), &mut w);
                            w
                        }
                        f => random_blocks(f == 2, n * k / QK, 1),
                    };
                    let x = data(m * k, 2);
                    let mut out = vec![0f32; m * n];
                    let run = |out: &mut [f32]| match fmt {
                        0 => crate::ops::repack::gemm_q8_0_i8mm(&w, &x, out, m, n, k).unwrap(),
                        1 => gemm_i8mm::<false>(&w, &x, out, m, n, k).unwrap(),
                        _ => gemm_i8mm::<true>(&w, &x, out, m, n, k).unwrap(),
                    };
                    run(&mut out);
                    let reps = 30;
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        run(&mut out);
                    }
                    total += t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                }
                line += &format!("  {}={total:6.0}us", ["q8_0", "q4_1", "q5_1"][fmt]);
            }
            println!("{line}");
        }
    }
}
