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

    /// The 32 values of one block as `(values 0..16, values 16..32)`, unsigned.
    #[inline(always)]
    unsafe fn unpack<const Q5: bool>(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        let qs_off = layout(Q5).1;
        let q = vld1q_u8(p.add(qs_off));
        let mut lo = vandq_u8(q, vdupq_n_u8(0x0F));
        let mut hi = vshrq_n_u8::<4>(q);
        if Q5 {
            let (h_lo, h_hi) = high_bits(p.add(4));
            lo = vorrq_u8(lo, h_lo);
            hi = vorrq_u8(hi, h_hi);
        }
        (lo, hi)
    }

    /// Bytes of one unpacked block of a 4-row group: eight 16-byte `SMMLA` operands.
    const UNPACKED: usize = 128;

    /// Unpacks the `nb` blocks of weight rows `w`, `+row_bytes`, .. (4 rows) into
    /// `SMMLA` operands (`ops`: per block `c0_01, c1_01, c2_01, c3_01, c0_23, ..`) and
    /// scales (`sc`: per block `[16·d0..16·d3]`, then `[m0..m3]`).
    #[inline(always)]
    unsafe fn unpack_group<const Q5: bool>(w: *const u8, row_bytes: usize, nb: usize, ops: *mut i8, sc: *mut f32) {
        let bytes = layout(Q5).0;
        let rows = [w, w.add(row_bytes), w.add(2 * row_bytes), w.add(3 * row_bytes)];
        let sixteen = vdupq_n_f32(16.0);
        let zip = |a: uint8x16_t, b: uint8x16_t, dst: *mut i8| {
            let (a, b) = (vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b));
            vst1q_s8(dst, vreinterpretq_s8_u64(vzip1q_u64(a, b)));
            vst1q_s8(dst.add(16), vreinterpretq_s8_u64(vzip2q_u64(a, b)));
        };
        for b in 0..nb {
            let o = b * bytes;
            let dst = ops.add(b * UNPACKED);
            let (l0, h0) = unpack::<Q5>(rows[0].add(o));
            let (l1, h1) = unpack::<Q5>(rows[1].add(o));
            let (l2, h2) = unpack::<Q5>(rows[2].add(o));
            let (l3, h3) = unpack::<Q5>(rows[3].add(o));
            zip(l0, l1, dst);
            zip(h0, h1, dst.add(32));
            zip(l2, l3, dst.add(64));
            zip(h2, h3, dst.add(96));
            // The four rows' [d, m] pairs: d in even, m in odd u16 lanes.
            let dm = |r: usize| std::ptr::read_unaligned(rows[r].add(o) as *const u32);
            let dm01 = vcreate_u16(dm(0) as u64 | (dm(1) as u64) << 32);
            let dm23 = vcreate_u16(dm(2) as u64 | (dm(3) as u64) << 32);
            vst1q_f32(sc.add(8 * b), vmulq_f32(f16x4_from(vuzp1_u16(dm01, dm23)), sixteen));
            vst1q_f32(sc.add(8 * b + 4), f16x4_from(vuzp2_u16(dm01, dm23)));
        }
    }

    /// Weight-row groups `g0..g1` (4 rows each) against all `m` activation rows, up to
    /// 4 row pairs at a time. Each group is unpacked once into a buffer (8 KB per 2048
    /// columns), so the unpacking is not repeated for every activation row pair.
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
                match tp {
                    4 => tile::<4>(o, s, packed, nb, p, g, m, n, out),
                    3 => tile::<3>(o, s, packed, nb, p, g, m, n, out),
                    2 => tile::<2>(o, s, packed, nb, p, g, m, n, out),
                    _ => tile::<1>(o, s, packed, nb, p, g, m, n, out),
                }
            }
            p += tp;
        }
    }

    /// An unpacked 4-row group × `TP` activation row pairs over all `nb` blocks.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn tile<const TP: usize>(
        ops: *const i8,
        sc: *const f32,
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
            let c = ops.add(b * UNPACKED);
            let ld = |i: usize| vld1q_s8(c.add(16 * i));
            let (c0_01, c1_01, c2_01, c3_01) = (ld(0), ld(1), ld(2), ld(3));
            let (c0_23, c1_23, c2_23, c3_23) = (ld(4), ld(5), ld(6), ld(7));
            let d = vld1q_f32(sc.add(8 * b));
            let mv = vld1q_f32(sc.add(8 * b + 4));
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
}
