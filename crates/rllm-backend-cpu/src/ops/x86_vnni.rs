//! VNNI versions of the x86 8-row tile kernels (see [`super::tiles`] for the layouts and
//! [`super::x86`] for the AVX2 kernels they replace when [`super::x86::has_vnni`] or
//! [`super::x86::has_avx_vnni`]).
//!
//! `vpdpbusd` multiplies unsigned by signed bytes and adds groups of four products into
//! 32-bit lanes in one instruction, replacing AVX2's `maddubs` → `madd` → `add` (and
//! with no 16-bit saturation, so no pairing limits). The kernels are 256 bits wide, as the
//! 8-row chunks are 32 bytes. Each has one body, compiled for two encodings
//! ([`Dpbusd`]): AVX-512VL ([`Evex`], 32 vector registers for the per-row accumulators)
//! and AVX-VNNI ([`Vex`], `*_vex`, 16 registers) for client CPUs without AVX-512 (Intel
//! Alder Lake and later). Weights that are unsigned (the 4- and 5-bit formats, Q6_K's
//! 6-bit values) go in the unsigned operand directly; Q8_0's signed weights take the
//! activations shifted to unsigned (`a + 128`) and subtract `128 · Σw` per block.
//! Sub-block scales are applied with one `vpmulld` per sub-block.
//!
//! # Safety
//!
//! Callers must have checked the CPU features each kernel enables; slice bounds are asserted.

#![allow(clippy::missing_safety_doc)]

use super::kdot::{Q8KActivations, Q6_K_BYTES, QK_K};
use super::qdot::{Q8Activations, QK};
use super::qx1::{Q4_1_BYTES, Q5_1_BYTES};
use super::x86::{bcast4, q45_values, qx1_values};
use std::arch::x86_64::*;

const Q8_0_BYTES: usize = 34;
const Q4_0_BYTES: usize = 18;

/// A 256-bit encoding of `vpdpbusd`: `acc + Σ_4 a_u8 · b_i8` per 32-bit lane.
trait Dpbusd {
    unsafe fn dp(acc: __m256i, a: __m256i, b: __m256i) -> __m256i;
}

/// AVX-512 VNNI + VL.
struct Evex;
impl Dpbusd for Evex {
    #[inline(always)]
    unsafe fn dp(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_dpbusd_epi32(acc, a, b)
    }
}

/// AVX-VNNI.
struct Vex;
impl Dpbusd for Vex {
    #[inline(always)]
    unsafe fn dp(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_dpbusd_avx_epi32(acc, a, b)
    }
}

/// Compiles a kernel body for both encodings. The bodies are `inline(always)`, so they
/// take on the features of these wrappers.
macro_rules! encodings {
    ($body:ident, $acts:ty, $evex:ident, $vex:ident, $avx2:literal) => {
        #[doc = concat!("[`super::x86::", $avx2, "`] with AVX-512 VNNI.")]
        #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
        pub unsafe fn $evex<const R: usize>(
            grp: &[u8],
            a: &$acts,
            rows: [usize; R],
            nb: usize,
            out: &mut [[f32; 8]; R],
        ) {
            $body::<Evex, R>(grp, a, rows, nb, out)
        }

        #[doc = concat!("[`super::x86::", $avx2, "`] with AVX-VNNI.")]
        #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
        pub unsafe fn $vex<const R: usize>(
            grp: &[u8],
            a: &$acts,
            rows: [usize; R],
            nb: usize,
            out: &mut [[f32; 8]; R],
        ) {
            $body::<Vex, R>(grp, a, rows, nb, out)
        }
    };
}
encodings!(q8_0x8, Q8Activations, tile_q8_0x8, tile_q8_0x8_vex, "tile_q8_0x8");
encodings!(q4_0x8, Q8Activations, tile_q4_0x8, tile_q4_0x8_vex, "tile_q4_0x8");
encodings!(q4_1x8, Q8Activations, tile_q4_1x8, tile_q4_1x8_vex, "tile_qx1x8");
encodings!(q5_1x8, Q8Activations, tile_q5_1x8, tile_q5_1x8_vex, "tile_qx1x8");
encodings!(q4_kx8, Q8KActivations, tile_q4_kx8, tile_q4_kx8_vex, "tile_q45_kx8");
encodings!(q5_kx8, Q8KActivations, tile_q5_kx8, tile_q5_kx8_vex, "tile_q45_kx8");
encodings!(q6_kx8, Q8KActivations, tile_q6_kx8, tile_q6_kx8_vex, "tile_q6_kx8");

/// Eight per-row bytes at `p` as 32-bit lanes (row `r` in lane `r`), unsigned or signed.
#[inline(always)]
unsafe fn rows_u8_i32(p: *const u8) -> __m256i {
    _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i))
}
#[inline(always)]
unsafe fn rows_i8_i32(p: *const u8) -> __m256i {
    _mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i))
}

/// Body of [`tile_q8_0x8`] / [`tile_q8_0x8_vex`].
#[inline(always)]
unsafe fn q8_0x8<D: Dpbusd, const R: usize>(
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
    let bias = _mm256_set1_epi8(-128);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * 8 * Q8_0_BYTES);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        // Σ (a + 128) · w per row, and 128 · Σ w to take back out.
        let mut isum = [_mm256_setzero_si256(); R];
        let mut wsum = _mm256_setzero_si256();
        for c in 0..8 {
            let w = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
            wsum = D::dp(wsum, bias, w);
            for r in 0..R {
                let y = bcast4(a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c));
                isum[r] = D::dp(isum[r], _mm256_xor_si256(y, bias), w);
            }
        }
        for r in 0..R {
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(rows[r] * nb + b)));
            let s = _mm256_sub_epi32(isum[r], wsum);
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// Body of [`tile_q4_0x8`] / [`tile_q4_0x8_vex`]; `a` must carry per-block sums.
#[inline(always)]
unsafe fn q4_0x8<D: Dpbusd, const R: usize>(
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
                isum[r] = D::dp(isum[r], lo, bcast4(ap));
                isum[r] = D::dp(isum[r], hi, bcast4(ap.add(16)));
            }
        }
        for r in 0..R {
            let blk_idx = rows[r] * nb + b;
            let s = _mm256_sub_epi32(isum[r], _mm256_set1_epi32(8 * *a.sums.get_unchecked(blk_idx)));
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(blk_idx)));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// Adds nibble chunk `c` of a `Q4_1x8` / `Q5_1x8` block to each activation row's `isum`.
/// `ap` points at the rows' blocks.
#[inline(always)]
unsafe fn qx1_chunk<D: Dpbusd, const Q5: bool, const R: usize>(
    blk: *const u8,
    qh: __m256i,
    c: usize,
    ap: &[*const i8; R],
    isum: &mut [__m256i; R],
) {
    let (lo, hi) = qx1_values::<Q5>(blk, qh, c);
    for r in 0..R {
        let ap = ap[r].add(4 * c);
        isum[r] = D::dp(isum[r], lo, bcast4(ap));
        isum[r] = D::dp(isum[r], hi, bcast4(ap.add(16)));
    }
}

/// `Q4_1x8` (`Q5 = false`) or `Q5_1x8`; `a` must carry per-block sums.
#[inline(always)]
unsafe fn qx1x8<D: Dpbusd, const Q5: bool, const R: usize>(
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
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * bytes);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mw = _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i));
        let ap: [*const i8; R] = rows.map(|r| a.qs.as_ptr().add((r * nb + b) * QK));
        let mut isum = [_mm256_setzero_si256(); R];
        let qh = if Q5 {
            _mm256_loadu_si256(blk.add(160) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        // Literal `c`, so that the fifth bits' shift counts are constants.
        qx1_chunk::<D, Q5, R>(blk, qh, 0, &ap, &mut isum);
        qx1_chunk::<D, Q5, R>(blk, qh, 1, &ap, &mut isum);
        qx1_chunk::<D, Q5, R>(blk, qh, 2, &ap, &mut isum);
        qx1_chunk::<D, Q5, R>(blk, qh, 3, &ap, &mut isum);
        for r in 0..R {
            let ds = a.dsum.as_ptr().add(2 * (rows[r] * nb + b));
            let d = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*ds));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(isum[r]), acc[r]);
            acc[r] = _mm256_fmadd_ps(mw, _mm256_broadcast_ss(&*ds.add(1)), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// Body of [`tile_q4_1x8`] / [`tile_q4_1x8_vex`].
#[inline(always)]
unsafe fn q4_1x8<D: Dpbusd, const R: usize>(
    grp: &[u8],
    a: &Q8Activations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    qx1x8::<D, false, R>(grp, a, rows, nb, out)
}

/// Body of [`tile_q5_1x8`] / [`tile_q5_1x8_vex`].
#[inline(always)]
unsafe fn q5_1x8<D: Dpbusd, const R: usize>(
    grp: &[u8],
    a: &Q8Activations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    qx1x8::<D, true, R>(grp, a, rows, nb, out)
}

/// Adds sub-blocks `2j` and `2j + 1` of a `Q4_Kx8` / `Q5_Kx8` super-block, times their
/// scales, to each activation row's `isum`. `ap` points at the rows' super-blocks.
#[inline(always)]
unsafe fn q45_sub_blocks<D: Dpbusd, const Q5: bool, const R: usize>(
    blk: *const u8,
    j: usize,
    ap: &[*const i8; R],
    isum: &mut [__m256i; R],
) {
    let mut lo32 = [_mm256_setzero_si256(); R];
    let mut hi32 = [_mm256_setzero_si256(); R];
    for t in 0..8 {
        let (lo, hi) = q45_values::<Q5>(blk, j, t);
        for r in 0..R {
            let ap = ap[r].add(64 * j + 4 * t);
            lo32[r] = D::dp(lo32[r], lo, bcast4(ap));
            hi32[r] = D::dp(hi32[r], hi, bcast4(ap.add(32)));
        }
    }
    let sc_lo = rows_u8_i32(blk.add(32 + 16 * j));
    let sc_hi = rows_u8_i32(blk.add(40 + 16 * j));
    for r in 0..R {
        let s = _mm256_add_epi32(_mm256_mullo_epi32(lo32[r], sc_lo), _mm256_mullo_epi32(hi32[r], sc_hi));
        isum[r] = _mm256_add_epi32(isum[r], s);
    }
}

/// `Q4_Kx8` (`Q5 = false`) or `Q5_Kx8`.
#[inline(always)]
unsafe fn q45_kx8<D: Dpbusd, const Q5: bool, const R: usize>(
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
            q45_sub_blocks::<D, Q5, R>(blk, 0, &ap, &mut isum);
            q45_sub_blocks::<D, Q5, R>(blk, 1, &ap, &mut isum);
            q45_sub_blocks::<D, Q5, R>(blk, 2, &ap, &mut isum);
            q45_sub_blocks::<D, Q5, R>(blk, 3, &ap, &mut isum);
        } else {
            for j in 0..4 {
                q45_sub_blocks::<D, Q5, R>(blk, j, &ap, &mut isum);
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

/// Body of [`tile_q4_kx8`] / [`tile_q4_kx8_vex`].
#[inline(always)]
unsafe fn q4_kx8<D: Dpbusd, const R: usize>(
    grp: &[u8],
    a: &Q8KActivations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    q45_kx8::<D, false, R>(grp, a, rows, nb, out)
}

/// Body of [`tile_q5_kx8`] / [`tile_q5_kx8_vex`].
#[inline(always)]
unsafe fn q5_kx8<D: Dpbusd, const R: usize>(
    grp: &[u8],
    a: &Q8KActivations,
    rows: [usize; R],
    nb: usize,
    out: &mut [[f32; 8]; R],
) {
    q45_kx8::<D, true, R>(grp, a, rows, nb, out)
}

/// Body of [`tile_q6_kx8`] / [`tile_q6_kx8_vex`].
#[inline(always)]
unsafe fn q6_kx8<D: Dpbusd, const R: usize>(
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
                // Values 16q..16q + 16 of each 32-value group g: one sub-block each,
                // chunks t = 4q..4q + 4.
                let mut g32 = [[_mm256_setzero_si256(); 4]; R];
                for t in 4 * q..4 * q + 4 {
                    let qla = _mm256_loadu_si256(blk.add(144 + 32 * (16 * h + t)) as *const __m256i);
                    let qlb = _mm256_loadu_si256(blk.add(144 + 32 * (16 * h + 8 + t)) as *const __m256i);
                    let qh = _mm256_loadu_si256(blk.add(1168 + 32 * (8 * h + t)) as *const __m256i);
                    let v = [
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
                    ];
                    for r in 0..R {
                        let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK_K + 128 * h + 4 * t);
                        for g in 0..4 {
                            g32[r][g] = D::dp(g32[r][g], v[g], bcast4(ap.add(32 * g)));
                        }
                    }
                }
                let mut sc = [_mm256_setzero_si256(); 4];
                for (g, v) in sc.iter_mut().enumerate() {
                    *v = rows_i8_i32(blk.add(16 + 8 * (8 * h + q + 2 * g)));
                }
                for (s, g) in isum.iter_mut().zip(&g32) {
                    for (&gv, &scv) in g.iter().zip(&sc) {
                        *s = _mm256_add_epi32(*s, _mm256_mullo_epi32(gv, scv));
                    }
                }
            }
        }
        // -32 · Σ_sb sc[sb][row] · bsum[sb], two sub-blocks per madd.
        let mut scp = [_mm256_setzero_si256(); 8];
        for (p, v) in scp.iter_mut().enumerate() {
            *v = row_pairs_i8_interleaved(blk.add(16 + 16 * p));
        }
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

/// 16-bit lanes `[s0_r0, s1_r0, s0_r1, s1_r1, ..]` from two runs of eight per-row signed
/// bytes at `p` (`s0`) and `p + 8` (`s1`), for a two-sub-block `madd`.
#[inline(always)]
unsafe fn row_pairs_i8_interleaved(p: *const u8) -> __m256i {
    let lo = _mm_loadl_epi64(p as *const __m128i);
    let hi = _mm_loadl_epi64(p.add(8) as *const __m128i);
    _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi))
}

// ── 512-bit variants (`*_z`, used when [`super::x86::has_vnni512`]) ──
// Chunks t and t + 1 of a group are adjacent 32-byte runs, so one 512-bit load holds
// both. One `vpermd` per load (shared by every activation row of the tile) interleaves
// them so that lanes 2r and 2r + 1 hold row r's bytes of chunks t and t + 1; the eight
// matching activation bytes then load with a single memory `vpbroadcastq`, and each
// `vpdpbusd` does two chunks. Lane pairs are added once per block or sub-block. (A first
// version spread the activations over the two halves with a `vpermd` per activation row
// instead: 14-22% slower than the 256-bit kernels for Q4_0 / Q4_K prompts on Intel
// Xeon 8573C and AMD EPYC 9V74, as that shuffle runs on a single port.)

/// Two adjacent 32-byte chunks at `p`, interleaved: lane 2r = row r of chunk t, lane
/// 2r + 1 = row r of chunk t + 1.
#[inline(always)]
unsafe fn load2(p: *const u8) -> __m512i {
    let idx = _mm512_set_epi32(15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0);
    _mm512_permutexvar_epi32(idx, _mm512_loadu_si512(p as *const __m512i))
}

/// The eight activation bytes at `p` (chunks t and t + 1) in every 64-bit lane.
#[inline(always)]
unsafe fn act2(p: *const i8) -> __m512i {
    _mm512_set1_epi64((p as *const i64).read_unaligned())
}

/// Lane pairs of `v` added: row r's sum (chunks t and t + 1) in lane r.
#[inline(always)]
unsafe fn fold(v: __m512i) -> __m256i {
    _mm512_cvtepi64_epi32(_mm512_add_epi32(v, _mm512_srli_epi64::<32>(v)))
}

/// [`tile_q8_0x8`] on 512-bit registers.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn tile_q8_0x8_z<const R: usize>(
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
    let bias = _mm512_set1_epi8(-128);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * 8 * Q8_0_BYTES);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm512_setzero_si512(); R];
        let mut wsum = _mm512_setzero_si512();
        for c in (0..8).step_by(2) {
            let w = load2(blk.add(16 + 32 * c));
            wsum = _mm512_dpbusd_epi32(wsum, bias, w);
            for r in 0..R {
                let y = act2(a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c));
                isum[r] = _mm512_dpbusd_epi32(isum[r], _mm512_xor_si512(y, bias), w);
            }
        }
        let ws = fold(wsum);
        for r in 0..R {
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(rows[r] * nb + b)));
            let s = _mm256_sub_epi32(fold(isum[r]), ws);
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// [`tile_q4_0x8`] on 512-bit registers; `a` must carry per-block sums.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn tile_q4_0x8_z<const R: usize>(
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
    let m4 = _mm512_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * 8 * Q4_0_BYTES);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm512_setzero_si512(); R];
        for c in (0..4).step_by(2) {
            let w = load2(blk.add(16 + 32 * c));
            let lo = _mm512_and_si512(w, m4);
            let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(w), m4);
            for r in 0..R {
                let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c);
                isum[r] = _mm512_dpbusd_epi32(isum[r], lo, act2(ap));
                isum[r] = _mm512_dpbusd_epi32(isum[r], hi, act2(ap.add(16)));
            }
        }
        for r in 0..R {
            let blk_idx = rows[r] * nb + b;
            let s = _mm256_sub_epi32(fold(isum[r]), _mm256_set1_epi32(8 * *a.sums.get_unchecked(blk_idx)));
            let d = _mm256_mul_ps(dw, _mm256_set1_ps(*a.d.get_unchecked(blk_idx)));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// [`super::x86::tile_qx1x8`] on 512-bit registers; `a` must carry per-block sums.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn tile_qx1x8_z<const Q5: bool, const R: usize>(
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
    let m4 = _mm512_set1_epi8(0x0F);
    let m16 = _mm512_set1_epi8(0x10);
    // Row r's fifth bits in lanes 2r and 2r + 1, as `load2` places its nibbles.
    let twice = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * bytes);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mw = _mm256_cvtph_ps(_mm_loadu_si128(blk.add(16) as *const __m128i));
        let mut isum = [_mm512_setzero_si512(); R];
        let qh = if Q5 {
            let h = _mm256_loadu_si256(blk.add(160) as *const __m256i);
            _mm512_permutexvar_epi32(twice, _mm512_castsi256_si512(h))
        } else {
            _mm512_setzero_si512()
        };
        for c in (0..4).step_by(2) {
            let w = load2(blk.add(32 + 32 * c));
            let mut lo = _mm512_and_si512(w, m4);
            let mut hi = _mm512_and_si512(_mm512_srli_epi16::<4>(w), m4);
            if Q5 {
                // Bit 2c of each byte (2c + 2 in the odd lanes, which hold chunk c + 1) to bit
                // 4, and the bit above it for the high nibbles. Rotates take counts mod 32.
                let bit = 2 * c as i64;
                let to4 = |b: i64| _mm512_set1_epi64((((b + 2 - 4) & 31) << 32) | ((b - 4) & 31));
                lo = _mm512_or_si512(lo, _mm512_and_si512(_mm512_rorv_epi32(qh, to4(bit)), m16));
                hi = _mm512_or_si512(hi, _mm512_and_si512(_mm512_rorv_epi32(qh, to4(bit + 1)), m16));
            }
            for r in 0..R {
                let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK + 4 * c);
                isum[r] = _mm512_dpbusd_epi32(isum[r], lo, act2(ap));
                isum[r] = _mm512_dpbusd_epi32(isum[r], hi, act2(ap.add(16)));
            }
        }
        for r in 0..R {
            let ds = a.dsum.as_ptr().add(2 * (rows[r] * nb + b));
            let d = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*ds));
            acc[r] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold(isum[r])), acc[r]);
            acc[r] = _mm256_fmadd_ps(mw, _mm256_broadcast_ss(&*ds.add(1)), acc[r]);
        }
    }
    for r in 0..R {
        _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]);
    }
}

/// [`q45_values`] for the interleaved chunks `t` and `t + 1`.
#[inline(always)]
unsafe fn q45_values_z<const Q5: bool>(blk: *const u8, j: usize, t: usize) -> (__m512i, __m512i) {
    let m4 = _mm512_set1_epi8(0x0F);
    let w = load2(blk.add(160 + 32 * (8 * j + t)));
    let lo = _mm512_and_si512(w, m4);
    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(w), m4);
    if !Q5 {
        return (lo, hi);
    }
    let m16 = _mm512_set1_epi8(0x10);
    let qh = load2(blk.add(1184 + 32 * t));
    let (fl, fh) = match j {
        0 => (_mm512_slli_epi16::<4>(qh), _mm512_slli_epi16::<3>(qh)),
        1 => (_mm512_slli_epi16::<2>(qh), _mm512_slli_epi16::<1>(qh)),
        2 => (qh, _mm512_srli_epi16::<1>(qh)),
        _ => (_mm512_srli_epi16::<2>(qh), _mm512_srli_epi16::<3>(qh)),
    };
    (
        _mm512_or_si512(lo, _mm512_and_si512(fl, m16)),
        _mm512_or_si512(hi, _mm512_and_si512(fh, m16)),
    )
}

/// 512-bit [`q45_sub_blocks`].
#[inline(always)]
unsafe fn q45_sub_blocks_z<const Q5: bool, const R: usize>(
    blk: *const u8,
    j: usize,
    ap: &[*const i8; R],
    isum: &mut [__m256i; R],
) {
    let mut lo32 = [_mm512_setzero_si512(); R];
    let mut hi32 = [_mm512_setzero_si512(); R];
    for t in (0..8).step_by(2) {
        let (lo, hi) = q45_values_z::<Q5>(blk, j, t);
        for r in 0..R {
            let ap = ap[r].add(64 * j + 4 * t);
            lo32[r] = _mm512_dpbusd_epi32(lo32[r], lo, act2(ap));
            hi32[r] = _mm512_dpbusd_epi32(hi32[r], hi, act2(ap.add(32)));
        }
    }
    let sc_lo = rows_u8_i32(blk.add(32 + 16 * j));
    let sc_hi = rows_u8_i32(blk.add(40 + 16 * j));
    for r in 0..R {
        let s = _mm256_add_epi32(
            _mm256_mullo_epi32(fold(lo32[r]), sc_lo),
            _mm256_mullo_epi32(fold(hi32[r]), sc_hi),
        );
        isum[r] = _mm256_add_epi32(isum[r], s);
    }
}

/// [`tile_q4_kx8`] on 512-bit registers.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn tile_q45_kx8_z<const Q5: bool, const R: usize>(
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
            q45_sub_blocks_z::<Q5, R>(blk, 0, &ap, &mut isum);
            q45_sub_blocks_z::<Q5, R>(blk, 1, &ap, &mut isum);
            q45_sub_blocks_z::<Q5, R>(blk, 2, &ap, &mut isum);
            q45_sub_blocks_z::<Q5, R>(blk, 3, &ap, &mut isum);
        } else {
            for j in 0..4 {
                q45_sub_blocks_z::<Q5, R>(blk, j, &ap, &mut isum);
            }
        }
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

/// [`tile_q6_kx8`] on 512-bit registers.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn tile_q6_kx8_z<const R: usize>(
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
    let m4 = _mm512_set1_epi8(0x0F);
    let m2 = _mm512_set1_epi8(3);
    let mut acc = [_mm256_setzero_ps(); R];
    for b in 0..nb {
        let blk = grp.as_ptr().add(b * SB);
        let dw = _mm256_cvtph_ps(_mm_loadu_si128(blk as *const __m128i));
        let mut isum = [_mm256_setzero_si256(); R];
        for h in 0..2 {
            for q in 0..2 {
                let mut g32 = [[_mm512_setzero_si512(); 4]; R];
                for t in (4 * q..4 * q + 4).step_by(2) {
                    let qla = load2(blk.add(144 + 32 * (16 * h + t)));
                    let qlb = load2(blk.add(144 + 32 * (16 * h + 8 + t)));
                    let qh = load2(blk.add(1168 + 32 * (8 * h + t)));
                    let v = [
                        _mm512_or_si512(
                            _mm512_and_si512(qla, m4),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(qh, m2)),
                        ),
                        _mm512_or_si512(
                            _mm512_and_si512(qlb, m4),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srli_epi16::<2>(qh), m2)),
                        ),
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(qla), m4),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srli_epi16::<4>(qh), m2)),
                        ),
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(qlb), m4),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srli_epi16::<6>(qh), m2)),
                        ),
                    ];
                    for r in 0..R {
                        let ap = a.qs.as_ptr().add((rows[r] * nb + b) * QK_K + 128 * h + 4 * t);
                        for g in 0..4 {
                            g32[r][g] = _mm512_dpbusd_epi32(g32[r][g], v[g], act2(ap.add(32 * g)));
                        }
                    }
                }
                let sc: [__m256i; 4] = std::array::from_fn(|g| rows_i8_i32(blk.add(16 + 8 * (8 * h + q + 2 * g))));
                for (s, g) in isum.iter_mut().zip(&g32) {
                    for (&gv, &scv) in g.iter().zip(&sc) {
                        *s = _mm256_add_epi32(*s, _mm256_mullo_epi32(fold(gv), scv));
                    }
                }
            }
        }
        let scp: [__m256i; 8] = std::array::from_fn(|p| row_pairs_i8_interleaved(blk.add(16 + 16 * p)));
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
