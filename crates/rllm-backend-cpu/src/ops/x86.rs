//! AVX2 kernels for x86_64 (with FMA and F16C), chosen at run time by [`has_avx2`].
//!
//! The int8 dot products follow llama.cpp's AVX2 kernels (MIT): a signed×signed byte
//! product is formed as `maddubs(|x|, sign(y, x))` (unsigned × signed, 16-bit pair sums)
//! and widened with `madd(·, 1)`; K-quant sub-block scales are applied with a second
//! `madd` against the 16-bit pair sums. F16 data is widened with F16C.
//!
//! # Safety
//!
//! Every function here is `unsafe`: callers must have checked [`has_avx2`] and pass
//! slices holding the blocks they name (asserted at entry).

#![allow(clippy::missing_safety_doc)]

use super::kdot::{Q8KActivations, Q6_K_BYTES, QK_K};
use super::qdot::{Q8Activations, QK};
use super::qx1::{Q4_1_BYTES, Q5_1_BYTES};
use half::f16;
use std::arch::x86_64::*;

const Q8_0_BYTES: usize = 34;
const Q4_0_BYTES: usize = 18;

/// Whether the CPU has AVX2, FMA and F16C (every x86_64 CPU since Haswell / Zen 1).
pub fn has_avx2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    })
}

/// Whether the CPU also has AVX-512 VNNI with 256-bit (VL) encodings, for the
/// `vpdpbusd` tile kernels in [`super::x86_vnni`] (Intel Ice Lake / Sapphire Rapids and
/// later, AMD Zen 4 and later).
pub fn has_vnni() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        has_avx2()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::env::var_os("RLLM_NO_VNNI").is_none()
    })
}

/// Whether the 512-bit VNNI tile kernels ([`super::x86_vnni`]'s `*_z`) are used: VNNI
/// plus AVX-512BW, on AMD Zen 5 or later (CPUID family 0x1A+). Measured in same-binary
/// A/Bs against the 256-bit kernels on 4-vCPU runners: Zen 5 (EPYC 9V45) +8-21% on
/// prompts and +16-22% on decode; Zen 4 (EPYC 9V74, 512-bit ops split in two) -12% on
/// Q4_0 / Q4_K prompts; Intel Xeon 6975P -2 to -7%. `RLLM_VNNI512=1` / `RLLM_VNNI256=1`
/// force them on / off.
pub fn has_vnni512() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if !has_vnni() || !std::arch::is_x86_feature_detected!("avx512bw") || std::env::var_os("RLLM_VNNI256").is_some()
        {
            return false;
        }
        std::env::var_os("RLLM_VNNI512").is_some() || amd_family() >= Some(0x1A)
    })
}

/// Whether the CPU has AVX-VNNI, the VEX encoding of 256-bit `vpdpbusd` (Intel client CPUs
/// since Alder Lake, which have no AVX-512; also Sapphire Rapids and Zen 5).
pub fn has_avx_vnni() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        has_avx2() && std::arch::is_x86_feature_detected!("avxvnni") && std::env::var_os("RLLM_NO_VNNI").is_none()
    })
}

/// The instruction set of the tile kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileIsa {
    Avx2,
    /// 256-bit `vpdpbusd`, VEX-encoded ([`has_avx_vnni`]).
    AvxVnni,
    /// 256-bit `vpdpbusd`, AVX-512VL ([`has_vnni`]).
    Vnni256,
    /// 512-bit `vpdpbusd` ([`has_vnni512`]).
    Vnni512,
}

/// The tile kernels used on this CPU (which must have AVX2).
pub fn tile_isa() -> TileIsa {
    if has_vnni512() {
        TileIsa::Vnni512
    } else if has_vnni() {
        TileIsa::Vnni256
    } else if has_avx_vnni() {
        TileIsa::AvxVnni
    } else {
        TileIsa::Avx2
    }
}

/// The CPU family (base + extended) on AMD CPUs, `None` on other vendors.
fn amd_family() -> Option<u32> {
    // SAFETY: CPUID is available on every x86_64 CPU. (`__cpuid` is a safe function in
    // newer Rust versions than the minimum supported one, hence the allow.)
    #[allow(unused_unsafe)]
    let (vendor, sig) = unsafe { (__cpuid(0), __cpuid(1).eax) };
    let name: Vec<u8> = [vendor.ebx, vendor.edx, vendor.ecx]
        .iter()
        .flat_map(|r| r.to_le_bytes())
        .collect();
    (name == b"AuthenticAMD").then(|| ((sig >> 8) & 0xF) + ((sig >> 20) & 0xFF))
}

#[inline(always)]
unsafe fn f16_at(p: *const u8) -> f32 {
    let bits = u16::from_le_bytes([*p, *p.add(1)]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[inline(always)]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Eight 32-bit sums of the products of the signed bytes of `x` and `y` (pairs of four).
#[inline(always)]
unsafe fn mul_sum_i8(x: __m256i, y: __m256i) -> __m256i {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1))
}

/// The 32 unsigned nibbles `q` (0..15) of a `Q4_0` block: low nibbles (values 0..16)
/// in the low lane, high nibbles (16..32) in the high lane. The block's value is
/// `q - 8`; the `-8` is applied through the activation block sums.
#[inline(always)]
unsafe fn q4_0_nibbles(p: *const u8) -> __m256i {
    let t = _mm_loadu_si128(p as *const __m128i);
    let m4 = _mm_set1_epi8(0x0F);
    let lo = _mm_and_si128(t, m4);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(t), m4);
    _mm256_set_m128i(hi, lo)
}

/// Eight 32-bit sums of products of unsigned bytes `x` (< 128) and signed bytes `y`.
#[inline(always)]
unsafe fn mul_sum_u8_i8(x: __m256i, y: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(x, y), _mm256_set1_epi16(1))
}

/// One `Q8_0` or `Q4_0` weight row against activation blocks `off..off + nb`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0(w: &[u8], a: &Q8Activations, off: usize, nb: usize) -> f32 {
    assert!(w.len() >= nb * Q8_0_BYTES && a.qs.len() >= (off + nb) * QK && a.d.len() >= off + nb);
    let (wp, ap) = (w.as_ptr(), a.qs.as_ptr().add(off * QK));
    // Two blocks per step into separate accumulators (one chain was latency-bound).
    let mut acc = [_mm256_setzero_ps(); 2];
    let block = |b: usize| {
        let blk = wp.add(b * Q8_0_BYTES);
        let x = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let y = _mm256_loadu_si256(ap.add(b * QK) as *const __m256i);
        (
            _mm256_set1_ps(f16_at(blk) * *a.d.get_unchecked(off + b)),
            _mm256_cvtepi32_ps(mul_sum_i8(x, y)),
        )
    };
    let mut b = 0;
    while b + 2 <= nb {
        let (d0, p0) = block(b);
        let (d1, p1) = block(b + 1);
        acc[0] = _mm256_fmadd_ps(d0, p0, acc[0]);
        acc[1] = _mm256_fmadd_ps(d1, p1, acc[1]);
        b += 2;
    }
    if b < nb {
        let (d0, p0) = block(b);
        acc[0] = _mm256_fmadd_ps(d0, p0, acc[0]);
    }
    hsum_ps(_mm256_add_ps(acc[0], acc[1]))
}

/// As [`dot_q8_0`] for `Q4_0` weights; `a` must carry its block sums.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0(w: &[u8], a: &Q8Activations, off: usize, nb: usize) -> f32 {
    assert!(w.len() >= nb * Q4_0_BYTES && a.qs.len() >= (off + nb) * QK && a.d.len() >= off + nb);
    assert!(a.sums.len() >= off + nb);
    let (wp, ap) = (w.as_ptr(), a.qs.as_ptr().add(off * QK));
    // Two blocks per step into separate accumulators (one chain was latency-bound).
    let mut acc = [_mm256_setzero_ps(); 2];
    let mut offset = [0f32; 2];
    let block = |b: usize| {
        let blk = wp.add(b * Q4_0_BYTES);
        let x = q4_0_nibbles(blk.add(2));
        let y = _mm256_loadu_si256(ap.add(b * QK) as *const __m256i);
        let d = f16_at(blk) * *a.d.get_unchecked(off + b);
        (
            d,
            _mm256_cvtepi32_ps(mul_sum_u8_i8(x, y)),
            *a.sums.get_unchecked(off + b) as f32,
        )
    };
    let mut b = 0;
    while b + 2 <= nb {
        let (d0, p0, s0) = block(b);
        let (d1, p1, s1) = block(b + 1);
        acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(d0), p0, acc[0]);
        acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(d1), p1, acc[1]);
        offset[0] += d0 * s0;
        offset[1] += d1 * s1;
        b += 2;
    }
    if b < nb {
        let (d0, p0, s0) = block(b);
        acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(d0), p0, acc[0]);
        offset[0] += d0 * s0;
    }
    hsum_ps(_mm256_add_ps(acc[0], acc[1])) - 8.0 * (offset[0] + offset[1])
}

/// One `Q8_0` weight row against `R` activation rows (blocks from `offs[r]`); each
/// weight block is loaded once for all rows.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_rows<const R: usize>(w: &[u8], a: &Q8Activations, offs: [usize; R], nb: usize) -> [f32; R] {
    assert!(w.len() >= nb * Q8_0_BYTES);
    for &o in &offs {
        assert!(a.qs.len() >= (o + nb) * QK && a.d.len() >= o + nb);
    }
    let wp = w.as_ptr();
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = wp.add(b * Q8_0_BYTES);
        let x = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(x, x);
        let dw = f16_at(blk);
        for r in 0..R {
            let y = _mm256_loadu_si256(a.qs.as_ptr().add((offs[r] + b) * QK) as *const __m256i);
            let s = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x)), _mm256_set1_epi16(1));
            let d = _mm256_set1_ps(dw * *a.d.get_unchecked(offs[r] + b));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum_ps(acc[r]);
    }
    out
}

/// `Q5_K`'s fifth bits for chunk `j`, as 16 in the bytes of the low (`.0`) and high
/// (`.1`) nibbles; `qh` holds the 32 `qh` bytes.
#[inline(always)]
unsafe fn q5_k_high(qh: __m256i, j: usize) -> (__m256i, __m256i) {
    let one = _mm256_set1_epi8(1);
    let s = _mm_cvtsi32_si128(2 * j as i32);
    let lo = _mm256_and_si256(_mm256_srl_epi16(qh, s), one);
    let hi = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j as i32 + 1)), one);
    (_mm256_slli_epi16::<4>(lo), _mm256_slli_epi16::<4>(hi))
}

/// One `Q4_K` (`Q5 = false`) or `Q5_K` weight row against `Q8_K` activation
/// super-blocks `off..off + nb`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q45_k<const Q5: bool>(w: &[u8], a: &Q8KActivations, off: usize, nb: usize) -> f32 {
    let (bytes, qs_off) = super::kdot::k45_layout(Q5);
    assert!(w.len() >= nb * bytes && a.qs.len() >= (off + nb) * QK_K && a.bsums.len() >= (off + nb) * 16);
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * bytes);
        let da = *a.d.get_unchecked(off + i);
        let d = da * f16_at(blk);
        let dmin = -da * f16_at(blk.add(2));
        let (scales, mins) = super::kdot::q4_k_scales_mins(std::slice::from_raw_parts(blk.add(4), 12));
        let mut sm = [0u8; 16];
        sm[..8].copy_from_slice(&scales);
        sm[8..].copy_from_slice(&mins);
        // 16-bit scales (low lane) and mins (high lane).
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(sm.as_ptr() as *const __m128i));
        // Sums of each 32-value sub-block of the activations, times the mins.
        let q8sums = _mm256_loadu_si256(a.bsums.as_ptr().add((off + i) * 16) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256::<1>(q8sums));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        let sc128 = _mm256_castsi256_si128(mins_and_scales);
        let scales = _mm256_set_m128i(sc128, sc128);
        let mut q4 = blk.add(qs_off);
        let mut q8 = a.qs.as_ptr().add((off + i) * QK_K);
        let mut sumi = _mm256_setzero_si256();
        let qh = if Q5 {
            _mm256_loadu_si256(blk.add(16) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        for j in 0..4 {
            // Broadcast 16-bit scale 2j (low nibbles) and 2j + 1 (high nibbles): bytes
            // 2s, 2s + 1 of each lane.
            let (sl, sh) = (4 * j, 4 * j + 2);
            let scale_l = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(((sl + 1) << 8) | sl));
            let scale_h = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(((sh + 1) << 8) | sh));
            let bits = _mm256_loadu_si256(q4 as *const __m256i);
            q4 = q4.add(32);
            let mut q4l = _mm256_and_si256(bits, m4);
            let mut q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
            if Q5 {
                let (hl, hh) = q5_k_high(qh, j as usize);
                q4l = _mm256_or_si256(q4l, hl);
                q4h = _mm256_or_si256(q4h, hh);
            }
            let q8l = _mm256_loadu_si256(q8 as *const __m256i);
            let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);
            q8 = q8.add(64);
            let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
            let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    let m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let m = _mm_add_ss(m, _mm_movehdup_ps(m));
    hsum_ps(acc) + _mm_cvtss_f32(m)
}

/// One `Q6_K` weight row against `Q8_K` activation super-blocks `off..off + nb`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k(w: &[u8], a: &Q8KActivations, off: usize, nb: usize) -> f32 {
    assert!(w.len() >= nb * Q6_K_BYTES && a.qs.len() >= (off + nb) * QK_K && a.d.len() >= off + nb);
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(3);
    let m32s = _mm256_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let blk = w.as_ptr().add(i * Q6_K_BYTES);
        let d = *a.d.get_unchecked(off + i) * f16_at(blk.add(208));
        let scales = _mm_loadu_si128(blk.add(192) as *const __m128i);
        let (mut ql, mut qh) = (blk, blk.add(128));
        let mut q8 = a.qs.as_ptr().add((off + i) * QK_K);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..2 {
            let bits1 = _mm256_loadu_si256(ql as *const __m256i);
            let bits2 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let bits_h = _mm256_loadu_si256(qh as *const __m256i);
            ql = ql.add(64);
            qh = qh.add(32);
            // 6-bit values of the four 32-value groups of this half.
            let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(bits_h, m2));
            let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(bits_h), m2));
            let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(bits_h), m2));
            let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(bits_h), m2));
            let q = [
                _mm256_or_si256(_mm256_and_si256(bits1, m4), h0),
                _mm256_or_si256(_mm256_and_si256(bits2, m4), h1),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits1), m4), h2),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits2), m4), h3),
            ];
            for (k, &qk) in q.iter().enumerate() {
                let y = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                // (q - 32)·y = q·y - 32·y, both as 16-bit pair sums.
                let p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(qk, y), _mm256_maddubs_epi16(m32s, y));
                // Scales 2s and 2s + 1 (s = 4j + k) for the two 16-value halves.
                let s = (4 * j + k) as i8;
                let sel = _mm_unpacklo_epi64(_mm_set1_epi8(2 * s), _mm_set1_epi8(2 * s + 1));
                let sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sel));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(sc, p16));
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}

/// Dot product of F16 values (`w`) with F32 values (`x`), `w.len() == x.len()`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16(w: &[f16], x: &[f32]) -> f32 {
    let n = w.len().min(x.len());
    let (wp, xp) = (w.as_ptr() as *const __m128i, x.as_ptr());
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 16 <= n {
        a0 = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i / 8))),
            _mm256_loadu_ps(xp.add(i)),
            a0,
        );
        a1 = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i / 8 + 1))),
            _mm256_loadu_ps(xp.add(i + 8)),
            a1,
        );
        i += 16;
    }
    if i + 8 <= n {
        a0 = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i / 8))),
            _mm256_loadu_ps(xp.add(i)),
            a0,
        );
        i += 8;
    }
    let mut s = hsum_ps(_mm256_add_ps(a0, a1));
    while i < n {
        s += w[i].to_f32() * x[i];
        i += 1;
    }
    s
}

/// `out += s · v` for F16 `v`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn axpy_f16(out: &mut [f32], s: f32, v: &[f16]) {
    let n = out.len().min(v.len());
    let (op, vp) = (out.as_mut_ptr(), v.as_ptr() as *const __m128i);
    let sv = _mm256_set1_ps(s);
    let mut i = 0;
    while i + 8 <= n {
        let y = _mm256_fmadd_ps(
            sv,
            _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i / 8))),
            _mm256_loadu_ps(op.add(i)),
        );
        _mm256_storeu_ps(op.add(i), y);
        i += 8;
    }
    while i < n {
        out[i] += s * v[i].to_f32();
        i += 1;
    }
}

/// Widens `n` little-endian F16 values at `src` to F32 at `dst`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn widen_f16(src: &[u8], dst: &mut [f32]) {
    let n = (src.len() / 2).min(dst.len());
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_cvtph_ps(_mm_loadu_si128(sp.add(2 * i) as *const __m128i)),
        );
        i += 8;
    }
    while i < n {
        dst[i] = f16::from_le_bytes([src[2 * i], src[2 * i + 1]]).to_f32();
        i += 1;
    }
}

/// Largest of the eight lanes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax_ps(m: __m256) -> f32 {
    let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)))
}

/// 32 `i32`s to `i8`s in order, saturating.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_i32_to_i8(q: [__m256i; 4]) -> __m256i {
    let q = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
    // Undoes the per-128-bit-lane interleaving of the two packs.
    _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
}

/// Quantizes activations to `Q8_K` super-blocks, bit-identical to the portable version
/// for finite input, except in blocks below ~1e-36, where `-127 / max` overflows: their
/// values can differ, but their stored scale is 0.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_q8_k(x: &[f32]) -> Q8KActivations {
    let nb = x.len() / QK_K;
    let mut a = Q8KActivations {
        d: Vec::with_capacity(nb),
        qs: vec![0i8; x.len()],
        bsums: vec![0i16; nb * 16],
    };
    let sign = _mm256_set1_ps(-0.0);
    let blocks = x.as_chunks::<QK_K>().0.iter();
    let outs = a.qs.as_chunks_mut::<QK_K>().0.iter_mut();
    for ((block, out), sums) in blocks.zip(outs).zip(a.bsums.as_chunks_mut::<16>().0) {
        let load = |i: usize| _mm256_loadu_ps(block.as_ptr().add(8 * i));
        let mut m = [_mm256_setzero_ps(); 4];
        for i in 0..QK_K / 8 {
            m[i % 4] = _mm256_max_ps(_mm256_andnot_ps(sign, load(i)), m[i % 4]);
        }
        let amax = hmax_ps(_mm256_max_ps(_mm256_max_ps(m[0], m[1]), _mm256_max_ps(m[2], m[3])));
        if amax == 0.0 {
            a.d.push(0.0);
            continue;
        }
        // The scale takes the sign of the first value of largest magnitude.
        let max = *block.iter().find(|v| v.abs() == amax).unwrap();
        let iscale = -127.0 / max;
        let s = _mm256_set1_ps(iscale);
        // Sums of adjacent pairs, 32 values per vector.
        let mut p = [_mm256_setzero_si256(); QK_K / 32];
        for (i, p) in p.iter_mut().enumerate() {
            // Rounds halves to even; the packs saturate at 127.
            let q = std::array::from_fn(|j| _mm256_cvtps_epi32(_mm256_mul_ps(load(4 * i + j), s)));
            let q = pack_i32_to_i8(q);
            _mm256_storeu_si256(out.as_mut_ptr().add(32 * i) as *mut __m256i, q);
            *p = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
        }
        // Each 128-bit lane of `p[i]` holds one run of 16: the even runs end up in the low
        // lane, the odd ones in the high lane.
        let h: [__m256i; 4] = std::array::from_fn(|i| _mm256_hadd_epi16(p[2 * i], p[2 * i + 1]));
        let h = _mm256_hadd_epi16(_mm256_hadd_epi16(h[0], h[1]), _mm256_hadd_epi16(h[2], h[3]));
        let (even, odd) = (_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
        _mm_storeu_si128(sums.as_mut_ptr() as *mut __m128i, _mm_unpacklo_epi16(even, odd));
        _mm_storeu_si128(sums.as_mut_ptr().add(8) as *mut __m128i, _mm_unpackhi_epi16(even, odd));
        a.d.push(1.0 / iscale);
    }
    a
}

/// Quantizes activations to `Q8_0` blocks, bit-identical to the portable
/// version for finite input, except in blocks below ~1e-36, where `1 / scale` overflows: their
/// values can differ, but their stored scale is 0. `f32::round` (halves away
/// from zero) is `trunc(v + copysign(0.5 - ulp, v))`; adding a full 0.5 would round
/// 0.49999997 up.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_q8_0(x: &[f32], with_sums: bool) -> Q8Activations {
    let nb = x.len() / QK;
    let mut a = Q8Activations {
        d: Vec::with_capacity(nb),
        qs: vec![0i8; x.len()],
        sums: Vec::with_capacity(if with_sums { nb } else { 0 }),
        dsum: Vec::with_capacity(if with_sums { 2 * nb } else { 0 }),
    };
    let sign = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5f32.next_down());
    for (block, out) in x.as_chunks::<QK>().0.iter().zip(a.qs.as_chunks_mut::<QK>().0) {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(block.as_ptr().add(8 * i)));
        let abs = v.map(|v| _mm256_andnot_ps(sign, v));
        let m = _mm256_max_ps(_mm256_max_ps(abs[0], abs[1]), _mm256_max_ps(abs[2], abs[3]));
        let amax = hmax_ps(m);
        let scale = amax / 127.0;
        let inv = _mm256_set1_ps(if scale != 0.0 { 1.0 / scale } else { 0.0 });
        let q = v.map(|v| {
            let p = _mm256_mul_ps(v, inv);
            _mm256_cvttps_epi32(_mm256_add_ps(p, _mm256_or_ps(_mm256_and_ps(p, sign), half)))
        });
        let q = pack_i32_to_i8(q);
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, q);
        let d = f16::from_f32(scale).to_f32();
        a.d.push(d);
        if with_sums {
            let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
            let sum = hsum_i32(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            a.sums.push(sum);
            a.dsum.extend_from_slice(&[d, d * sum as f32]);
        }
    }
    a
}

/// Dot product of two F32 slices of equal length.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (u, s) in acc.iter_mut().enumerate() {
            *s = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8 * u)),
                _mm256_loadu_ps(bp.add(i + 8 * u)),
                *s,
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc[0]);
        i += 8;
    }
    let mut s = hsum_ps(_mm256_add_ps(
        _mm256_add_ps(acc[0], acc[1]),
        _mm256_add_ps(acc[2], acc[3]),
    ));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// One `Q4_0` weight row against `R` activation rows (blocks from `offs[r]`); each
/// weight block is unpacked once for all rows.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0_rows<const R: usize>(w: &[u8], a: &Q8Activations, offs: [usize; R], nb: usize) -> [f32; R] {
    assert!(w.len() >= nb * Q4_0_BYTES);
    for &o in &offs {
        assert!(a.qs.len() >= (o + nb) * QK && a.d.len() >= o + nb);
    }
    for &o in &offs {
        assert!(a.sums.len() >= o + nb);
    }
    let wp = w.as_ptr();
    let mut acc = [_mm256_setzero_ps(); R];
    let mut offset = [0f32; R];
    for b in 0..nb {
        let blk = wp.add(b * Q4_0_BYTES);
        let x = q4_0_nibbles(blk.add(2));
        let dw = f16_at(blk);
        for r in 0..R {
            let y = _mm256_loadu_si256(a.qs.as_ptr().add((offs[r] + b) * QK) as *const __m256i);
            let d = dw * *a.d.get_unchecked(offs[r] + b);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(mul_sum_u8_i8(x, y)), acc[r]);
            offset[r] += d * *a.sums.get_unchecked(offs[r] + b) as f32;
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum_ps(acc[r]) - 8.0 * offset[r];
    }
    out
}

/// One `Q4_K` (`Q5 = false`) or `Q5_K` weight row against `R` `Q8_K` activation rows
/// (super-blocks from `offs[r]`); each weight super-block is unpacked once for all rows.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q45_k_rows<const R: usize, const Q5: bool>(
    w: &[u8],
    a: &Q8KActivations,
    offs: [usize; R],
    nb: usize,
) -> [f32; R] {
    let (bytes, qs_off) = super::kdot::k45_layout(Q5);
    assert!(w.len() >= nb * bytes);
    for &o in &offs {
        assert!(a.qs.len() >= (o + nb) * QK_K && a.bsums.len() >= (o + nb) * 16 && a.d.len() >= o + nb);
    }
    let m4 = _mm256_set1_epi8(0x0F);
    let mut out = [0f32; R];
    for i in 0..nb {
        let blk = w.as_ptr().add(i * bytes);
        let (dw, dmw) = (f16_at(blk), f16_at(blk.add(2)));
        let (scales, mins) = super::kdot::q4_k_scales_mins(std::slice::from_raw_parts(blk.add(4), 12));
        let mut sm = [0u8; 16];
        sm[..8].copy_from_slice(&scales);
        sm[8..].copy_from_slice(&mins);
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_loadu_si128(sm.as_ptr() as *const __m128i));
        let mins16 = _mm256_extracti128_si256::<1>(mins_and_scales);
        let sc128 = _mm256_castsi256_si128(mins_and_scales);
        let scales = _mm256_set_m128i(sc128, sc128);
        let mut sumi = [_mm256_setzero_si256(); R];
        let qh = if Q5 {
            _mm256_loadu_si256(blk.add(16) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        for j in 0..4 {
            let (sl, sh) = (4 * j as i16, 4 * j as i16 + 2);
            let scale_l = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(((sl + 1) << 8) | sl));
            let scale_h = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(((sh + 1) << 8) | sh));
            let bits = _mm256_loadu_si256(blk.add(qs_off + 32 * j) as *const __m256i);
            let mut q4l = _mm256_and_si256(bits, m4);
            let mut q4h = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
            if Q5 {
                let (hl, hh) = q5_k_high(qh, j);
                q4l = _mm256_or_si256(q4l, hl);
                q4h = _mm256_or_si256(q4h, hh);
            }
            for r in 0..R {
                let q8 = a.qs.as_ptr().add((offs[r] + i) * QK_K + 64 * j);
                let q8l = _mm256_loadu_si256(q8 as *const __m256i);
                let q8h = _mm256_loadu_si256(q8.add(32) as *const __m256i);
                let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                sumi[r] = _mm256_add_epi32(sumi[r], _mm256_add_epi32(p16l, p16h));
            }
        }
        for r in 0..R {
            let da = *a.d.get_unchecked(offs[r] + i);
            let q8sums = _mm256_loadu_si256(a.bsums.as_ptr().add((offs[r] + i) * 16) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256::<1>(q8sums));
            let msum = hsum_i32_128(_mm_madd_epi16(mins16, q8s));
            out[r] += da * dw * hsum_i32(sumi[r]) as f32 - da * dmw * msum as f32;
        }
    }
    out
}

/// One `Q6_K` weight row against `R` `Q8_K` activation rows (super-blocks from
/// `offs[r]`); each weight super-block is unpacked once for all rows.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k_rows<const R: usize>(w: &[u8], a: &Q8KActivations, offs: [usize; R], nb: usize) -> [f32; R] {
    assert!(w.len() >= nb * Q6_K_BYTES);
    for &o in &offs {
        assert!(a.qs.len() >= (o + nb) * QK_K && a.d.len() >= o + nb);
    }
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(3);
    let m32s = _mm256_set1_epi8(32);
    let mut out = [0f32; R];
    for i in 0..nb {
        let blk = w.as_ptr().add(i * Q6_K_BYTES);
        let dw = f16_at(blk.add(208));
        let scales = _mm_loadu_si128(blk.add(192) as *const __m128i);
        let mut sumi = [_mm256_setzero_si256(); R];
        for j in 0..2 {
            let bits1 = _mm256_loadu_si256(blk.add(64 * j) as *const __m256i);
            let bits2 = _mm256_loadu_si256(blk.add(64 * j + 32) as *const __m256i);
            let bits_h = _mm256_loadu_si256(blk.add(128 + 32 * j) as *const __m256i);
            let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(bits_h, m2));
            let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(bits_h), m2));
            let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(bits_h), m2));
            let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(bits_h), m2));
            let q = [
                _mm256_or_si256(_mm256_and_si256(bits1, m4), h0),
                _mm256_or_si256(_mm256_and_si256(bits2, m4), h1),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits1), m4), h2),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(bits2), m4), h3),
            ];
            for (k, &qk) in q.iter().enumerate() {
                let s = (4 * j + k) as i8;
                let sel = _mm_unpacklo_epi64(_mm_set1_epi8(2 * s), _mm_set1_epi8(2 * s + 1));
                let sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, sel));
                for r in 0..R {
                    let y = _mm256_loadu_si256(
                        a.qs.as_ptr().add((offs[r] + i) * QK_K + 128 * j + 32 * k) as *const __m256i
                    );
                    let p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(qk, y), _mm256_maddubs_epi16(m32s, y));
                    sumi[r] = _mm256_add_epi32(sumi[r], _mm256_madd_epi16(sc, p16));
                }
            }
        }
        for r in 0..R {
            out[r] += *a.d.get_unchecked(offs[r] + i) * dw * hsum_i32(sumi[r]) as f32;
        }
    }
    out
}

#[inline(always)]
unsafe fn hsum_i32_128(v: __m128i) -> i32 {
    let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)))
}

#[inline(always)]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    hsum_i32_128(_mm_add_epi32(
        _mm256_castsi256_si128(v),
        _mm256_extracti128_si256::<1>(v),
    ))
}

/// One 8-row `Q8_0x8` group (see [`super::tiles`]) against activation rows `rows`
/// (`nb` blocks each): `out[r][j]` = dot of weight row `j` of the group with activation
/// row `rows[r]`. Each 32-byte chunk holds four values of all eight rows, so a
/// broadcast 4-byte activation chunk gives eight row partial sums per instruction.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile_q8_0x8<const R: usize>(
    grp: &[u8],
    a: &Q8Activations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    assert!(grp.len() >= nb * 8 * Q8_0_BYTES);
    for &r in &rows {
        assert!(a.qs.len() >= (r + 1) * nb * QK && a.d.len() >= (r + 1) * nb);
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * 8 * Q8_0_BYTES);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm256_setzero_si256(); R];
        for c in 0..8 {
            let w = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
            let aw = _mm256_sign_epi8(w, w);
            for r in 0..R {
                let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c) as *const i32;
                let y = _mm256_set1_epi32(ap.read_unaligned());
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(y, w)), ones);
                isum[r] = _mm256_add_epi32(isum[r], p);
            }
        }
        for r in 0..R {
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(rows[r] * nb + b)));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(isum[r]), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// As [`tile_q8_0x8`] for `Q4_0x8` (four chunks of nibble bytes per block). Nibbles are
/// used unsigned; `a` must carry per-block sums, and `-8 · Σy` is folded into each
/// block's integer sum. Eight `maddubs` results (at most 2·15·127 each) fit in 16 bits,
/// so a block is summed in 16-bit lanes and widened once.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile_q4_0x8<const R: usize>(
    grp: &[u8],
    a: &Q8Activations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    assert!(grp.len() >= nb * 8 * Q4_0_BYTES);
    for &r in &rows {
        assert!(a.qs.len() >= (r + 1) * nb * QK && a.d.len() >= (r + 1) * nb && a.sums.len() >= (r + 1) * nb);
    }
    let ones = _mm256_set1_epi16(1);
    let m4 = _mm256_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * 8 * Q4_0_BYTES);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm256_setzero_si256(); R];
        for c in 0..4 {
            let w = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
            let lo = _mm256_and_si256(w, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), m4);
            for r in 0..R {
                let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c);
                let ylo = _mm256_set1_epi32((ap as *const i32).read_unaligned());
                let yhi = _mm256_set1_epi32((ap.add(16) as *const i32).read_unaligned());
                let p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, ylo), _mm256_maddubs_epi16(hi, yhi));
                isum[r] = _mm256_add_epi16(isum[r], p);
            }
        }
        for r in 0..R {
            let blk_idx = rows[r] * nb + b;
            let s = _mm256_sub_epi32(
                _mm256_madd_epi16(isum[r], ones),
                _mm256_set1_epi32(8 * *a.sums.get_unchecked(blk_idx)),
            );
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(blk_idx)));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// Weight values of nibble chunk `c` of a `Q4_1x8` / `Q5_1x8` block: values `4c..4c + 4` (low
/// nibbles) and `16 + 4c..` (high) of each row, with `Q5_1`'s fifth bits from `qh`.
#[inline(always)]
pub(super) unsafe fn qx1_values<const Q5: bool>(blk: *const u8, qh: __m256i, c: usize) -> (__m256i, __m256i) {
    let m4 = _mm256_set1_epi8(0x0F);
    let w = _mm256_loadu_si256(blk.add(32 + 32 * c) as *const __m256i);
    let lo = _mm256_and_si256(w, m4);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), m4);
    if !Q5 {
        return (lo, hi);
    }
    let (fl, fh) = q5_fifth(qh, c);
    (_mm256_or_si256(lo, fl), _mm256_or_si256(hi, fh))
}

/// Adds nibble chunk `c` of a `Q4_1x8` / `Q5_1x8` block to each activation row's 16-bit sums.
/// `ap` points at the rows' blocks.
#[inline(always)]
unsafe fn qx1_chunk<const Q5: bool, const R: usize>(
    blk: *const u8,
    qh: __m256i,
    c: usize,
    ap: &[*const i8; R],
    s16: &mut [__m256i; R],
) {
    let (lo, hi) = qx1_values::<Q5>(blk, qh, c);
    for r in 0..R {
        let ap = ap[r].add(4 * c);
        let p = _mm256_add_epi16(
            _mm256_maddubs_epi16(lo, bcast4(ap)),
            _mm256_maddubs_epi16(hi, bcast4(ap.add(16))),
        );
        s16[r] = _mm256_add_epi16(s16[r], p);
    }
}

/// As [`tile_q4_0x8`] for `Q4_1x8` (`Q5 = false`) or `Q5_1x8`, whose rows have an offset `m`
/// per block: `d_a · (d_w · Σ q·a + m_w · Σ a)`; `a` must carry per-block sums. The 16-bit
/// sums hold a whole block of 4-bit values (8 · 2 · 15 · 127 = 30,480) but only half of one
/// of 5-bit values (4 · 2 · 31 · 127 = 31,496).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile_qx1x8<const Q5: bool, const R: usize>(
    grp: &[u8],
    a: &Q8Activations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    let bytes = 8 * if Q5 { Q5_1_BYTES } else { Q4_1_BYTES };
    assert!(grp.len() >= nb * bytes);
    for &r in &rows {
        assert!(a.qs.len() >= (r + 1) * nb * QK && a.dsum.len() >= 2 * (r + 1) * nb);
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * bytes);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mw = _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i));
        let ap: [*const i8; R] = rows.map(|r| a.qs.as_ptr().add((r * nb + b) * QK));
        let mut s16 = [_mm256_setzero_si256(); R];
        let mut isum = [_mm256_setzero_si256(); R];
        // Literal `c`, so that the fifth bits' shift counts are constants.
        let qh = if Q5 {
            _mm256_loadu_si256(blk.add(160) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        qx1_chunk::<Q5, R>(blk, qh, 0, &ap, &mut s16);
        qx1_chunk::<Q5, R>(blk, qh, 1, &ap, &mut s16);
        if Q5 {
            for r in 0..R {
                isum[r] = _mm256_madd_epi16(s16[r], ones);
                s16[r] = _mm256_setzero_si256();
            }
        }
        qx1_chunk::<Q5, R>(blk, qh, 2, &ap, &mut s16);
        qx1_chunk::<Q5, R>(blk, qh, 3, &ap, &mut s16);
        for r in 0..R {
            let s = _mm256_add_epi32(isum[r], _mm256_madd_epi16(s16[r], ones));
            // `[d_a, d_a · Σ a]` of the block.
            let ds = a.dsum.as_ptr().add(2 * (rows[r] * nb + b));
            let d = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*ds));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
            acc[r] = _mm256_fmadd_ps(mw, _mm256_broadcast_ss(&*ds.add(1)), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// 16-bit lanes `[v_r0, v_r0, v_r1, v_r1, ..]` from eight per-row bytes at `p` (the
/// 16-bit pair sums of row `r` sit in 32-bit lane `r`), unsigned or signed.
#[inline(always)]
pub(super) unsafe fn row_pairs_u8(p: *const u8) -> __m256i {
    let b = _mm_loadl_epi64(p as *const __m128i);
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(b, b))
}
#[inline(always)]
pub(super) unsafe fn row_pairs_i8(p: *const u8) -> __m256i {
    let b = _mm_loadl_epi64(p as *const __m128i);
    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(b, b))
}

/// Broadcast of the four activation bytes at `p`.
#[inline(always)]
pub(super) unsafe fn bcast4(p: *const i8) -> __m256i {
    _mm256_set1_epi32((p as *const i32).read_unaligned())
}

/// Bits `2j` and `2j + 1` of each byte of `qh`, as 16 in each byte: the fifth bits of `Q5_K`
/// sub-blocks `2j` and `2j + 1`, or of `Q5_1x8` chunk `j`'s low and high nibbles.
#[inline(always)]
pub(super) unsafe fn q5_fifth(qh: __m256i, j: usize) -> (__m256i, __m256i) {
    let m16 = _mm256_set1_epi8(0x10);
    let (lo, hi) = match j {
        0 => (_mm256_slli_epi16::<4>(qh), _mm256_slli_epi16::<3>(qh)),
        1 => (_mm256_slli_epi16::<2>(qh), _mm256_slli_epi16::<1>(qh)),
        2 => (qh, _mm256_srli_epi16::<1>(qh)),
        _ => (_mm256_srli_epi16::<2>(qh), _mm256_srli_epi16::<3>(qh)),
    };
    (_mm256_and_si256(lo, m16), _mm256_and_si256(hi, m16))
}

/// Weight values of chunk `8j + t` of a `Q4_Kx8` / `Q5_Kx8` super-block: sub-blocks `2j`
/// (low nibbles) and `2j + 1` (high), with `Q5_K`'s fifth bits.
#[inline(always)]
pub(super) unsafe fn q45_values<const Q5: bool>(blk: *const u8, j: usize, t: usize) -> (__m256i, __m256i) {
    let m4 = _mm256_set1_epi8(0x0F);
    let w = _mm256_loadu_si256(blk.add(160 + 32 * (8 * j + t)) as *const __m256i);
    let lo = _mm256_and_si256(w, m4);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), m4);
    if !Q5 {
        return (lo, hi);
    }
    let (fl, fh) = q5_fifth(_mm256_loadu_si256(blk.add(1184 + 32 * t) as *const __m256i), j);
    (_mm256_or_si256(lo, fl), _mm256_or_si256(hi, fh))
}

/// Adds sub-blocks `2j` and `2j + 1` of a `Q4_Kx8` / `Q5_Kx8` super-block, times their
/// scales, to each activation row's `isum`. `ap` points at the rows' super-blocks.
#[inline(always)]
unsafe fn q45_sub_blocks<const Q5: bool, const R: usize>(
    blk: *const u8,
    j: usize,
    ap: &[*const i8; R],
    isum: &mut [__m256i; R],
) {
    let sc_lo = row_pairs_u8(blk.add(32 + 16 * j));
    let sc_hi = row_pairs_u8(blk.add(40 + 16 * j));
    // 16-bit sums hold 8 chunks of 4-bit values (8 · 2 · 15 · 127 = 30,480) but only 4 of
    // 5-bit ones (4 · 2 · 31 · 127 = 31,496).
    let run = if Q5 { 4 } else { 8 };
    for t0 in (0..8).step_by(run) {
        let mut lo16 = [_mm256_setzero_si256(); R];
        let mut hi16 = [_mm256_setzero_si256(); R];
        for t in t0..t0 + run {
            let (lo, hi) = q45_values::<Q5>(blk, j, t);
            for r in 0..R {
                let ap = ap[r].add(64 * j + 4 * t);
                lo16[r] = _mm256_add_epi16(lo16[r], _mm256_maddubs_epi16(lo, bcast4(ap)));
                hi16[r] = _mm256_add_epi16(hi16[r], _mm256_maddubs_epi16(hi, bcast4(ap.add(32))));
            }
        }
        for r in 0..R {
            let s = _mm256_add_epi32(_mm256_madd_epi16(lo16[r], sc_lo), _mm256_madd_epi16(hi16[r], sc_hi));
            isum[r] = _mm256_add_epi32(isum[r], s);
        }
    }
}

/// One 8-row `Q4_Kx8` (`Q5 = false`) or `Q5_Kx8` group (see [`super::tiles`]) against `Q8_K` activation rows
/// `rows` (`nb` super-blocks each); see [`tile_q8_0x8`]. Per sub-block, eight `maddubs`
/// of nibbles (at most 2·15·127 each) are summed in 16-bit lanes, then multiplied by the
/// rows' sub-block scales with `madd`; the mins use the activation sums.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile_q45_kx8<const Q5: bool, const R: usize>(
    grp: &[u8],
    a: &Q8KActivations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    let sb = 8 * if Q5 { 180 } else { 148 };
    assert!(grp.len() >= nb * sb);
    for &r in &rows {
        assert!(a.qs.len() >= (r + 1) * nb * QK_K && a.d.len() >= (r + 1) * nb && a.bsums.len() >= (r + 1) * nb * 16);
    }
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * sb);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let dmw = _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i));
        let mut isum = [_mm256_setzero_si256(); R];
        let ap: [*const i8; R] = rows.map(|r| a.qs.as_ptr().add((r * nb + b) * QK_K));
        if Q5 {
            // Literal `j`, so that the fifth bits' shift counts are constants.
            q45_sub_blocks::<Q5, R>(blk, 0, &ap, &mut isum);
            q45_sub_blocks::<Q5, R>(blk, 1, &ap, &mut isum);
            q45_sub_blocks::<Q5, R>(blk, 2, &ap, &mut isum);
            q45_sub_blocks::<Q5, R>(blk, 3, &ap, &mut isum);
        } else {
            for j in 0..4 {
                q45_sub_blocks::<Q5, R>(blk, j, &ap, &mut isum);
            }
        }
        // Σ_sb min[sb][row] · (sum of the sub-block's activations), two sub-blocks per madd.
        let mut mn = [_mm256_setzero_si256(); 4];
        for (p, v) in mn.iter_mut().enumerate() {
            let lo = _mm_loadl_epi64(blk.add(96 + 16 * p) as *const __m128i);
            let hi = _mm_loadl_epi64(blk.add(104 + 16 * p) as *const __m128i);
            *v = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
        }
        for r in 0..R {
            let bs = a.bsums.as_ptr().add((rows[r] * nb + b) * 16);
            let mut msum = _mm256_setzero_si256();
            for (p, &v) in mn.iter().enumerate() {
                let s0 = *bs.add(4 * p) as i32 + *bs.add(4 * p + 1) as i32;
                let s1 = *bs.add(4 * p + 2) as i32 + *bs.add(4 * p + 3) as i32;
                let pair = _mm256_set1_epi32((s0 & 0xFFFF) | (s1 << 16));
                msum = _mm256_add_epi32(msum, _mm256_madd_epi16(v, pair));
            }
            let da = _mm256_set1_ps(*a.d.get_unchecked(rows[r] * nb + b));
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(dw, da), _mm256_cvtepi32_ps(isum[r]), acc[r]);
            acc[r] = _mm256_fnmadd_ps(_mm256_mul_ps(dmw, da), _mm256_cvtepi32_ps(msum), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// One 8-row `Q6_Kx8` group (see [`super::tiles`]) against `Q8_K` activation rows
/// `rows`; see [`tile_q8_0x8`]. Values are used unsigned (0..63) and `-32 · Σ sc·Σy` is
/// subtracted using the activation sums (per 16 values, one per sub-block).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn tile_q6_kx8<const R: usize>(
    grp: &[u8],
    a: &Q8KActivations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    const SB: usize = 8 * Q6_K_BYTES;
    assert!(grp.len() >= nb * SB);
    for &r in &rows {
        assert!(a.qs.len() >= (r + 1) * nb * QK_K && a.d.len() >= (r + 1) * nb && a.bsums.len() >= (r + 1) * nb * 16);
    }
    let m4 = _mm256_set1_epi8(0x0F);
    let m2 = _mm256_set1_epi8(3);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * SB);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm256_setzero_si256(); R];
        for h in 0..2 {
            for q in 0..2 {
                // Values 16q..16q + 16 of each 32-value group: chunks t = 4q..4q + 4.
                let sc: [__m256i; 4] = std::array::from_fn(|g| row_pairs_i8(blk.add(16 + 8 * (8 * h + q + 2 * g))));
                // The four 32-byte vectors of chunk t (6-bit values of groups 0..4).
                let values = |t: usize| {
                    let qla = _mm256_loadu_si256(blk.add(144 + 32 * (16 * h + t)) as *const __m256i);
                    let qlb = _mm256_loadu_si256(blk.add(144 + 32 * (16 * h + 8 + t)) as *const __m256i);
                    let qh = _mm256_loadu_si256(blk.add(1168 + 32 * (8 * h + t)) as *const __m256i);
                    [
                        _mm256_or_si256(
                            _mm256_and_si256(qla, m4),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(qh, m2)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(qlb, m4),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(qh), m2)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qla), m4),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(qh), m2)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qlb), m4),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(qh), m2)),
                        ),
                    ]
                };
                if R == 1 {
                    // Decode: two chunks of the same sub-blocks summed in 16-bit lanes
                    // (each maddubs is at most 2·63·127, two fit) before the scale madd.
                    for t in (4 * q..4 * q + 4).step_by(2) {
                        let (v0, v1) = (values(t), values(t + 1));
                        let ap = a.qs.as_ptr().add((rows[0] * nb + b) * QK_K + 128 * h + 4 * t);
                        for g in 0..4 {
                            let p = _mm256_add_epi16(
                                _mm256_maddubs_epi16(v0[g], bcast4(ap.add(32 * g))),
                                _mm256_maddubs_epi16(v1[g], bcast4(ap.add(32 * g + 4))),
                            );
                            isum[0] = _mm256_add_epi32(isum[0], _mm256_madd_epi16(p, sc[g]));
                        }
                    }
                    continue;
                }
                for t in 4 * q..4 * q + 4 {
                    let v = values(t);
                    for r in 0..R {
                        let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK_K + 128 * h + 4 * t);
                        for g in 0..4 {
                            let p = _mm256_maddubs_epi16(v[g], bcast4(ap.add(32 * g)));
                            isum[r] = _mm256_add_epi32(isum[r], _mm256_madd_epi16(p, sc[g]));
                        }
                    }
                }
            }
        }
        // -32 · Σ_sb sc[sb][row] · bsum[sb], two sub-blocks per madd.
        let scp: [__m256i; 8] = std::array::from_fn(|p| {
            let lo = _mm_loadl_epi64(blk.add(16 + 16 * p) as *const __m128i);
            let hi = _mm_loadl_epi64(blk.add(24 + 16 * p) as *const __m128i);
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi))
        });
        for r in 0..R {
            let bs = a.bsums.as_ptr().add((rows[r] * nb + b) * 16);
            let mut corr = _mm256_setzero_si256();
            for (p, &v) in scp.iter().enumerate() {
                let pair = _mm256_set1_epi32((bs.add(2 * p) as *const i32).read_unaligned());
                corr = _mm256_add_epi32(corr, _mm256_madd_epi16(v, pair));
            }
            let s = _mm256_sub_epi32(isum[r], _mm256_slli_epi32::<5>(corr));
            let da = _mm256_set1_ps(*a.d.get_unchecked(rows[r] * nb + b));
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(dw, da), _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}
