//! Pure-Rust, zero-dependency CPU kernels for ComfyUI-Mie-Tela face refine and RefMods.
//!
//! Exposed through a flat C ABI for Python `ctypes` with zero Python-version coupling.
//! Every exported function guards against null pointers and catches panics before unwinding
//! across the FFI boundary.

use std::f64::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::thread;

const PAR_THRESHOLD: usize = 262_144;
const MAX_THREADS: usize = 8;

/// Convert IEEE-754 binary16 bits to f32 (exact for all finite, subnormal, inf, and NaN values).
#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp32 = ((e + 127) as u32) << 23;
        let mant32 = (m & 0x03FF) << 13;
        f32::from_bits(sign | exp32 | mant32)
    } else if exp == 0x1F {
        let mant32 = if mant != 0 {
            mant << 13 | 0x0040_0000
        } else {
            0
        };
        f32::from_bits(sign | 0x7F80_0000 | mant32)
    } else {
        let exp32 = (exp + 112) << 23;
        let mant32 = mant << 13;
        f32::from_bits(sign | exp32 | mant32)
    }
}

/// Convert f32 to IEEE-754 binary16 bits using round-to-nearest-even.
#[inline(always)]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN.
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }

    let unb = exp - 127;
    if unb > 15 {
        return sign | 0x7C00; // Overflow -> Inf.
    }
    if unb < -24 {
        return sign; // Underflow -> signed zero.
    }
    if unb < -14 {
        // Subnormal half.
        let shift = (-14 - unb) as u32;
        let sig = mant | 0x0080_0000;
        let round_bit = 1u32 << (shift + 12);
        let sticky_mask = round_bit - 1;
        let mut h = (sig >> (shift + 13)) as u16;
        let rem = sig & (sticky_mask | round_bit);
        if rem > round_bit || (rem == round_bit && (h & 1) != 0) {
            h = h.wrapping_add(1);
        }
        return sign | h;
    }

    let exp16 = ((unb + 15) as u16) << 10;
    let mut h = sign | exp16 | ((mant >> 13) as u16);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h = h.wrapping_add(1);
    }
    h
}

#[inline]
fn median3(a: f64, b: f64, c: f64) -> f64 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if a > c {
        a
    } else if b > c {
        c
    } else {
        b
    }
}

#[inline]
fn despike_slice(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if n < 3 {
        dst[..n].copy_from_slice(src);
        return;
    }
    dst[0] = src[0];
    for i in 1..(n - 1) {
        dst[i] = median3(src[i - 1], src[i], src[i + 1]);
    }
    dst[n - 1] = src[n - 1];
}

#[inline]
fn one_euro_alpha(cutoff: f64) -> f64 {
    let c = cutoff.max(1e-4);
    let tau = 1.0 / (2.0 * PI * c);
    1.0 / (1.0 + tau)
}

fn one_euro_pass(
    vals: &[f64],
    out: &mut [f64],
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    reverse: bool,
) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    let a_d = one_euro_alpha(d_cutoff);
    let first = if reverse { vals[n - 1] } else { vals[0] };
    let mut x_prev = first;
    let mut dx_prev = 0.0;
    if reverse {
        out[n - 1] = x_prev;
        for i in (0..(n - 1)).rev() {
            let x = vals[i];
            let dx = x - x_prev;
            let dx_hat = a_d * dx + (1.0 - a_d) * dx_prev;
            let a = one_euro_alpha(min_cutoff + beta * dx_hat.abs());
            let x_hat = a * x + (1.0 - a) * x_prev;
            out[i] = x_hat;
            x_prev = x_hat;
            dx_prev = dx_hat;
        }
    } else {
        out[0] = x_prev;
        for i in 1..n {
            let x = vals[i];
            let dx = x - x_prev;
            let dx_hat = a_d * dx + (1.0 - a_d) * dx_prev;
            let a = one_euro_alpha(min_cutoff + beta * dx_hat.abs());
            let x_hat = a * x + (1.0 - a) * x_prev;
            out[i] = x_hat;
            x_prev = x_hat;
            dx_prev = dx_hat;
        }
    }
}

#[inline]
fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (aa + ab - inter).max(1e-6)
}

fn worker_count(len: usize) -> usize {
    if len < PAR_THRESHOLD {
        return 1;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    avail.clamp(1, MAX_THREADS)
}

fn catch_i32<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(-1)
}

fn catch_usize<F: FnOnce() -> usize>(f: F) -> usize {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(0)
}

/// 3-frame median despike filter.
///
/// # Safety
/// `src` and `dst` must be valid for `n` contiguous `f64` elements and may not overlap.
#[no_mangle]
pub unsafe extern "C" fn mt_despike_1d(src: *const f64, dst: *mut f64, n: usize) -> i32 {
    catch_i32(|| {
        if n == 0 {
            return 0;
        }
        if src.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, n);
        let d = slice::from_raw_parts_mut(dst, n);
        despike_slice(s, d);
        0
    })
}

/// Fused zero-phase forward-backward One-Euro filter (with optional despike).
///
/// # Safety
/// `src` and `dst` must be valid for `n` contiguous `f64` elements and may not overlap.
#[no_mangle]
pub unsafe extern "C" fn mt_one_euro_bidir(
    src: *const f64,
    dst: *mut f64,
    n: usize,
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    despike: u8,
) -> i32 {
    catch_i32(|| {
        if n == 0 {
            return 0;
        }
        if src.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, n);
        let d = slice::from_raw_parts_mut(dst, n);
        if n < 3 {
            d.copy_from_slice(s);
            return 0;
        }
        let mut work = Vec::new();
        let input: &[f64] = if despike != 0 {
            work.resize(n, 0.0f64);
            despike_slice(s, &mut work);
            &work
        } else {
            s
        };
        let mut fwd = vec![0.0f64; n];
        one_euro_pass(input, &mut fwd, min_cutoff, beta, d_cutoff, false);
        one_euro_pass(input, d, min_cutoff, beta, d_cutoff, true);
        for i in 0..n {
            d[i] = 0.5 * (fwd[i] + d[i]);
        }
        0
    })
}

/// Class-agnostic IoU NMS. Returns the number of kept box indices written to `out_indices`.
///
/// # Safety
/// `boxes` must be valid for `n * 4` `f64` values (x0, y0, x1, y1), `confs` for `n` `f64` values,
/// and `out_indices` for `n` `usize` values.
#[no_mangle]
pub unsafe extern "C" fn mt_nms_boxes(
    boxes: *const f64,
    confs: *const f64,
    n: usize,
    iou_threshold: f64,
    out_indices: *mut usize,
) -> usize {
    catch_usize(|| {
        if n == 0 || boxes.is_null() || confs.is_null() || out_indices.is_null() {
            return 0;
        }
        let b = slice::from_raw_parts(boxes, n * 4);
        let c = slice::from_raw_parts(confs, n);
        let out = slice::from_raw_parts_mut(out_indices, n);

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| c[j].partial_cmp(&c[i]).unwrap_or(std::cmp::Ordering::Equal));

        let mut kept = 0usize;
        for idx in order {
            let cand = [b[idx * 4], b[idx * 4 + 1], b[idx * 4 + 2], b[idx * 4 + 3]];
            let mut keep = true;
            for &prev_idx in &out[..kept] {
                let prev = [
                    b[prev_idx * 4],
                    b[prev_idx * 4 + 1],
                    b[prev_idx * 4 + 2],
                    b[prev_idx * 4 + 3],
                ];
                if box_iou(cand, prev) >= iou_threshold {
                    keep = false;
                    break;
                }
            }
            if keep {
                out[kept] = idx;
                kept += 1;
            }
        }
        kept
    })
}

/// Compute per-frame composite fade weights across detection gaps.
///
/// # Safety
/// `detected` must be valid for `n` bytes and `out_weights` for `n` `f64` values.
#[no_mangle]
pub unsafe extern "C" fn mt_detection_weights(
    detected: *const u8,
    n: usize,
    fade: usize,
    causal: u8,
    out_weights: *mut f64,
) -> i32 {
    catch_i32(|| {
        if n == 0 {
            return 0;
        }
        if detected.is_null() || out_weights.is_null() {
            return -1;
        }
        let det = slice::from_raw_parts(detected, n);
        let w = slice::from_raw_parts_mut(out_weights, n);
        for i in 0..n {
            w[i] = if det[i] != 0 { 1.0 } else { 0.0 };
        }
        if fade == 0 || n < 2 {
            return 0;
        }
        if causal != 0 {
            let f = fade as f64;
            for i in 1..n {
                if det[i] != 0 && det[i - 1] == 0 {
                    for offset in 0..fade {
                        let pos = i + offset;
                        if pos >= n || det[pos] == 0 {
                            break;
                        }
                        let ramp = (offset + 1) as f64 / f;
                        if ramp < w[pos] {
                            w[pos] = ramp;
                        }
                    }
                }
            }
        } else {
            let denom = (fade + 1) as f64;
            for i in 0..n {
                if det[i] != 0 {
                    continue;
                }
                let mut dist = fade + 1;
                for d in 1..=fade {
                    let left = i >= d && det[i - d] != 0;
                    let right = i + d < n && det[i + d] != 0;
                    if left || right {
                        dist = d;
                        break;
                    }
                }
                if dist <= fade {
                    w[i] = (1.0 - dist as f64 / denom).max(0.0);
                }
            }
        }
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn residual_f32_to_f16_avx2(clean: &mut [u16], refined: &[f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = clean.len();
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let c16 = _mm_loadu_si128(clean.as_ptr().add(i) as *const __m128i);
        let c32 = _mm256_cvtph_ps(c16);
        let r32 = _mm256_loadu_ps(refined.as_ptr().add(i));
        let diff = _mm256_sub_ps(r32, c32);
        let out16 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(diff);
        _mm_storeu_si128(clean.as_mut_ptr().add(i) as *mut __m128i, out16);
        i += 8;
    }
    while i < len {
        clean[i] = f32_to_f16(refined[i] - f16_to_f32(clean[i]));
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn residual_f16_to_f16_avx2(clean: &mut [u16], refined: &[u16]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = clean.len();
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let c16 = _mm_loadu_si128(clean.as_ptr().add(i) as *const __m128i);
        let r16 = _mm_loadu_si128(refined.as_ptr().add(i) as *const __m128i);
        let diff = _mm256_sub_ps(_mm256_cvtph_ps(r16), _mm256_cvtph_ps(c16));
        let out16 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(diff);
        _mm_storeu_si128(clean.as_mut_ptr().add(i) as *mut __m128i, out16);
        i += 8;
    }
    while i < len {
        clean[i] = f32_to_f16(f16_to_f32(refined[i]) - f16_to_f32(clean[i]));
        i += 1;
    }
}

#[inline]
fn has_avx2_f16c() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn residual_f32_chunk(clean: &mut [u16], refined: &[f32], use_simd: bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_simd {
        // SAFETY: `use_simd` is only true when `has_avx2_f16c()` verified AVX2 + F16C.
        unsafe { residual_f32_to_f16_avx2(clean, refined) };
        return;
    }
    let _ = use_simd;
    for (c, &r) in clean.iter_mut().zip(refined.iter()) {
        *c = f32_to_f16(r - f16_to_f32(*c));
    }
}

#[inline]
fn residual_f16_chunk(clean: &mut [u16], refined: &[u16], use_simd: bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_simd {
        // SAFETY: `use_simd` is only true when `has_avx2_f16c()` verified AVX2 + F16C.
        unsafe { residual_f16_to_f16_avx2(clean, refined) };
        return;
    }
    let _ = use_simd;
    for (c, &r) in clean.iter_mut().zip(refined.iter()) {
        *c = f32_to_f16(f16_to_f32(r) - f16_to_f32(*c));
    }
}

/// In-place residual computation: `clean_f16[i] = f16(refined_f32[i] - f32(clean_f16[i]))`.
/// Uses runtime-dispatched AVX2+F16C SIMD and parallel chunks on large buffers with zero allocation.
///
/// # Safety
/// `clean_f16` must be valid for `count` writable `u16` values (IEEE-754 binary16),
/// `refined_f32` must be valid for `count` readable `f32` values, and they must not overlap.
#[no_mangle]
pub unsafe extern "C" fn mt_residual_f32_to_f16(
    clean_f16: *mut u16,
    refined_f32: *const f32,
    count: usize,
) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if clean_f16.is_null() || refined_f32.is_null() {
            return -1;
        }
        let clean = slice::from_raw_parts_mut(clean_f16, count);
        let refined = slice::from_raw_parts(refined_f32, count);
        let use_simd = has_avx2_f16c();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            residual_f32_chunk(clean, refined, use_simd);
            return 0;
        }
        // Align chunk sizes to 8 elements so every worker runs full SIMD lanes.
        let chunk = (count.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (c_part, r_part) in clean.chunks_mut(chunk).zip(refined.chunks(chunk)) {
                scope.spawn(move || {
                    residual_f32_chunk(c_part, r_part, use_simd);
                });
            }
        });
        0
    })
}

/// In-place residual computation: `clean_f16[i] = f16(f32(refined_f16[i]) - f32(clean_f16[i]))`.
/// Uses runtime-dispatched AVX2+F16C SIMD and parallel chunks on large buffers with zero allocation.
///
/// # Safety
/// Both buffers must be valid for `count` `u16` elements and must not overlap.
#[no_mangle]
pub unsafe extern "C" fn mt_residual_f16_to_f16(
    clean_f16: *mut u16,
    refined_f16: *const u16,
    count: usize,
) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if clean_f16.is_null() || refined_f16.is_null() {
            return -1;
        }
        let clean = slice::from_raw_parts_mut(clean_f16, count);
        let refined = slice::from_raw_parts(refined_f16, count);
        let use_simd = has_avx2_f16c();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            residual_f16_chunk(clean, refined, use_simd);
            return 0;
        }
        let chunk = (count.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (c_part, r_part) in clean.chunks_mut(chunk).zip(refined.chunks(chunk)) {
                scope.spawn(move || {
                    residual_f16_chunk(c_part, r_part, use_simd);
                });
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn rasterize_ellipse_row_avx2(row: &mut [f32], cx: f32, inv_rx: f32, dy2: f32, min_r: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let cw = row.len();
    let v_cx = _mm256_set1_ps(cx);
    let v_inv_rx = _mm256_set1_ps(inv_rx);
    let v_dy2 = _mm256_set1_ps(dy2);
    let v_min_r = _mm256_set1_ps(min_r);
    let v_one = _mm256_set1_ps(1.0);
    let v_half = _mm256_set1_ps(0.5);
    let v_zero = _mm256_setzero_ps();
    let v_step = _mm256_set1_ps(8.0);
    let mut v_x = _mm256_setr_ps(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5);

    let mut x = 0usize;
    let simd_end = cw & !7;
    while x < simd_end {
        let dx = _mm256_mul_ps(_mm256_sub_ps(v_x, v_cx), v_inv_rx);
        let r2 = _mm256_fmadd_ps(dx, dx, v_dy2);
        let radius = _mm256_sqrt_ps(r2);
        let signed = _mm256_fmadd_ps(_mm256_sub_ps(v_one, radius), v_min_r, v_half);
        let clamped = _mm256_min_ps(_mm256_max_ps(signed, v_zero), v_one);
        _mm256_storeu_ps(row.as_mut_ptr().add(x), clamped);
        v_x = _mm256_add_ps(v_x, v_step);
        x += 8;
    }
    while x < cw {
        let dx = (x as f32 + 0.5 - cx) * inv_rx;
        let radius = (dx * dx + dy2).sqrt();
        let signed_px = (1.0 - radius) * min_r;
        row[x] = (signed_px + 0.5).clamp(0.0, 1.0);
        x += 1;
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Rasterize fractional-coverage ellipse masks for `n` face rects `(x, y, w, h)` into `[n, ch, cw]`.
/// Uses runtime-dispatched AVX2+FMA SIMD and multi-threaded frame batching.
///
/// # Safety
/// `rects` must be valid for `n * 4` `f64` values and `out_mask` for `n * ch * cw` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn mt_rasterize_ellipses_mask(
    rects: *const f64,
    n: usize,
    ch: usize,
    cw: usize,
    dilation: f64,
    grow_percent: f64,
    out_mask: *mut f32,
) -> i32 {
    catch_i32(|| {
        if n == 0 || ch == 0 || cw == 0 {
            return 0;
        }
        if rects.is_null() || out_mask.is_null() {
            return -1;
        }
        let rs = slice::from_raw_parts(rects, n * 4);
        let frame_len = ch * cw;
        let out = slice::from_raw_parts_mut(out_mask, n * frame_len);
        let n_threads = worker_count(n * frame_len).min(n);
        let use_simd = has_avx2_fma();

        let raster_one = |rect: &[f64], dst: &mut [f32]| {
            let fhd_raw = rect[3];
            let dil = if grow_percent > 0.0 {
                fhd_raw * (grow_percent / 100.0)
            } else {
                dilation
            };
            let fx = rect[0] - dil;
            let fy = rect[1] - dil;
            let fwd = rect[2] + 2.0 * dil;
            let fhd = fhd_raw + 2.0 * dil;
            let cx = (fx + fwd * 0.5) as f32;
            let cy = (fy + fhd * 0.5) as f32;
            let rx = (fwd * 0.5).max(1.0) as f32;
            let ry = (fhd * 0.5).max(1.0) as f32;
            let inv_rx = 1.0f32 / rx;
            let inv_ry = 1.0f32 / ry;
            let min_r = rx.min(ry);
            for y in 0..ch {
                let dy = (y as f32 + 0.5 - cy) * inv_ry;
                let dy2 = dy * dy;
                let row = &mut dst[y * cw..(y + 1) * cw];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    // SAFETY: `use_simd` is only true when `has_avx2_fma()` verified AVX2 + FMA.
                    unsafe { rasterize_ellipse_row_avx2(row, cx, inv_rx, dy2, min_r) };
                    continue;
                }
                let _ = use_simd;
                for (x, pixel) in row.iter_mut().enumerate() {
                    let dx = (x as f32 + 0.5 - cx) * inv_rx;
                    let radius = (dx * dx + dy2).sqrt();
                    let signed_px = (1.0 - radius) * min_r;
                    *pixel = (signed_px + 0.5).clamp(0.0, 1.0);
                }
            }
        };

        if n_threads <= 1 {
            for (i, dst) in out.chunks_mut(frame_len).enumerate() {
                raster_one(&rs[i * 4..(i + 1) * 4], dst);
            }
            return 0;
        }
        let per = n.div_ceil(n_threads);
        thread::scope(|scope| {
            for (g, dst_group) in out.chunks_mut(per * frame_len).enumerate() {
                let r_start = g * per;
                let r_slice = &rs[r_start * 4..];
                scope.spawn(move || {
                    for (local_i, dst) in dst_group.chunks_mut(frame_len).enumerate() {
                        raster_one(&r_slice[local_i * 4..(local_i + 1) * 4], dst);
                    }
                });
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dedup_plane_f32_avx2(cur: &[f32], prev: &[f32]) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = cur.len();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut acc_diff = _mm256_setzero_ps();
    let mut acc_cur = _mm256_setzero_ps();
    let mut acc_prev = _mm256_setzero_ps();
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let c = _mm256_loadu_ps(cur.as_ptr().add(i));
        let p = _mm256_loadu_ps(prev.as_ptr().add(i));
        acc_diff = _mm256_add_ps(acc_diff, _mm256_andnot_ps(sign_mask, _mm256_sub_ps(c, p)));
        acc_cur = _mm256_add_ps(acc_cur, _mm256_andnot_ps(sign_mask, c));
        acc_prev = _mm256_add_ps(acc_prev, _mm256_andnot_ps(sign_mask, p));
        i += 8;
    }
    let mut buf_d = [0.0f32; 8];
    let mut buf_c = [0.0f32; 8];
    let mut buf_p = [0.0f32; 8];
    _mm256_storeu_ps(buf_d.as_mut_ptr(), acc_diff);
    _mm256_storeu_ps(buf_c.as_mut_ptr(), acc_cur);
    _mm256_storeu_ps(buf_p.as_mut_ptr(), acc_prev);
    let mut sum_diff: f64 = buf_d.iter().map(|&v| v as f64).sum();
    let mut sum_cur: f64 = buf_c.iter().map(|&v| v as f64).sum();
    let mut sum_prev: f64 = buf_p.iter().map(|&v| v as f64).sum();
    while i < len {
        let cf = cur[i] as f64;
        let pf = prev[i] as f64;
        sum_diff += (cf - pf).abs();
        sum_cur += cf.abs();
        sum_prev += pf.abs();
        i += 1;
    }
    (sum_diff, sum_cur, sum_prev)
}

/// Greedy temporal frame deduplication on contiguous `[1, C, T, H, W]` float32 data.
/// Writes kept frame indices to `out_indices` and returns count kept.
///
/// # Safety
/// `data` must be valid for `channels * t * spatial` `f32` values, `out_indices` for `t` `usize` values.
#[no_mangle]
pub unsafe extern "C" fn mt_dedup_frames_f32(
    data: *const f32,
    channels: usize,
    t: usize,
    spatial: usize,
    threshold: f64,
    out_indices: *mut usize,
) -> usize {
    catch_usize(|| {
        if t == 0 || out_indices.is_null() {
            return 0;
        }
        let out = slice::from_raw_parts_mut(out_indices, t);
        if t == 1 || threshold <= 0.0 || channels == 0 || spatial == 0 || data.is_null() {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = i;
            }
            return t;
        }
        let Some(total) = channels.checked_mul(t).and_then(|v| v.checked_mul(spatial)) else {
            return 0;
        };
        let d = slice::from_raw_parts(data, total);
        let c_stride = t * spatial;
        let frame_elems = (channels * spatial) as f64;
        let use_simd = has_avx2();
        out[0] = 0;
        let mut kept = 1usize;
        let mut prev_i = 0usize;

        for cur_i in 1..t {
            let mut sum_diff = 0.0f64;
            let mut sum_cur = 0.0f64;
            let mut sum_prev = 0.0f64;
            for c in 0..channels {
                let base = c * c_stride;
                let cur = &d[base + cur_i * spatial..base + (cur_i + 1) * spatial];
                let prev = &d[base + prev_i * spatial..base + (prev_i + 1) * spatial];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    // SAFETY: `use_simd` is only true when `has_avx2()` verified AVX2.
                    let (sd, sc, sp) = dedup_plane_f32_avx2(cur, prev);
                    sum_diff += sd;
                    sum_cur += sc;
                    sum_prev += sp;
                    continue;
                }
                let _ = use_simd;
                for (&cv, &pv) in cur.iter().zip(prev.iter()) {
                    let cf = cv as f64;
                    let pf = pv as f64;
                    sum_diff += (cf - pf).abs();
                    sum_cur += cf.abs();
                    sum_prev += pf.abs();
                }
            }
            let diff_mean = sum_diff / frame_elems;
            let denom = (sum_cur / frame_elems + sum_prev / frame_elems) * 0.5 + 1e-6;
            if diff_mean / denom >= threshold {
                out[kept] = cur_i;
                kept += 1;
                prev_i = cur_i;
            }
        }
        kept
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dedup_plane_f16_avx2(cur: &[u16], prev: &[u16]) -> (f64, f64, f64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = cur.len();
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut acc_diff = _mm256_setzero_ps();
    let mut acc_cur = _mm256_setzero_ps();
    let mut acc_prev = _mm256_setzero_ps();
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let c = _mm256_cvtph_ps(_mm_loadu_si128(cur.as_ptr().add(i) as *const __m128i));
        let p = _mm256_cvtph_ps(_mm_loadu_si128(prev.as_ptr().add(i) as *const __m128i));
        acc_diff = _mm256_add_ps(acc_diff, _mm256_andnot_ps(sign_mask, _mm256_sub_ps(c, p)));
        acc_cur = _mm256_add_ps(acc_cur, _mm256_andnot_ps(sign_mask, c));
        acc_prev = _mm256_add_ps(acc_prev, _mm256_andnot_ps(sign_mask, p));
        i += 8;
    }
    let mut buf_d = [0.0f32; 8];
    let mut buf_c = [0.0f32; 8];
    let mut buf_p = [0.0f32; 8];
    _mm256_storeu_ps(buf_d.as_mut_ptr(), acc_diff);
    _mm256_storeu_ps(buf_c.as_mut_ptr(), acc_cur);
    _mm256_storeu_ps(buf_p.as_mut_ptr(), acc_prev);
    let mut sum_diff: f64 = buf_d.iter().map(|&v| v as f64).sum();
    let mut sum_cur: f64 = buf_c.iter().map(|&v| v as f64).sum();
    let mut sum_prev: f64 = buf_p.iter().map(|&v| v as f64).sum();
    while i < len {
        let cf = f16_to_f32(cur[i]) as f64;
        let pf = f16_to_f32(prev[i]) as f64;
        sum_diff += (cf - pf).abs();
        sum_cur += cf.abs();
        sum_prev += pf.abs();
        i += 1;
    }
    (sum_diff, sum_cur, sum_prev)
}

/// Greedy temporal frame deduplication directly on contiguous `[1, C, T, H, W]` IEEE-754 binary16 data.
///
/// # Safety
/// `data` must be valid for `channels * t * spatial` `u16` values, `out_indices` for `t` `usize` values.
#[no_mangle]
pub unsafe extern "C" fn mt_dedup_frames_f16(
    data: *const u16,
    channels: usize,
    t: usize,
    spatial: usize,
    threshold: f64,
    out_indices: *mut usize,
) -> usize {
    catch_usize(|| {
        if t == 0 || out_indices.is_null() {
            return 0;
        }
        let out = slice::from_raw_parts_mut(out_indices, t);
        if t == 1 || threshold <= 0.0 || channels == 0 || spatial == 0 || data.is_null() {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = i;
            }
            return t;
        }
        let d = slice::from_raw_parts(data, channels * t * spatial);
        let c_stride = t * spatial;
        let frame_elems = (channels * spatial) as f64;
        let use_simd = has_avx2_f16c();
        out[0] = 0;
        let mut kept = 1usize;
        let mut prev_i = 0usize;

        for cur_i in 1..t {
            let mut sum_diff = 0.0f64;
            let mut sum_cur = 0.0f64;
            let mut sum_prev = 0.0f64;
            for c in 0..channels {
                let base = c * c_stride;
                let cur = &d[base + cur_i * spatial..base + (cur_i + 1) * spatial];
                let prev = &d[base + prev_i * spatial..base + (prev_i + 1) * spatial];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    let (sd, sc, sp) = dedup_plane_f16_avx2(cur, prev);
                    sum_diff += sd;
                    sum_cur += sc;
                    sum_prev += sp;
                    continue;
                }
                let _ = use_simd;
                for (&cv, &pv) in cur.iter().zip(prev.iter()) {
                    let cf = f16_to_f32(cv) as f64;
                    let pf = f16_to_f32(pv) as f64;
                    sum_diff += (cf - pf).abs();
                    sum_cur += cf.abs();
                    sum_prev += pf.abs();
                }
            }
            let diff_mean = sum_diff / frame_elems;
            let denom = (sum_cur / frame_elems + sum_prev / frame_elems) * 0.5 + 1e-6;
            if diff_mean / denom >= threshold {
                out[kept] = cur_i;
                kept += 1;
                prev_i = cur_i;
            }
        }
        kept
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn abs_diff_sum_f32_avx2(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign_mask, _mm256_sub_ps(va, vb)));
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut sum: f64 = buf.iter().map(|&v| v as f64).sum();
    while i < len {
        sum += (a[i] as f64 - b[i] as f64).abs();
        i += 1;
    }
    sum
}

/// Fused spatial gradient energy score for contiguous `[C, H, W]` float32 data (AVX2 accelerated).
///
/// # Safety
/// `data` must be valid for `channels * h * w` `f32` values and `out_score` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn mt_latent_detail_score_f32(
    data: *const f32,
    channels: usize,
    h: usize,
    w: usize,
    out_score: *mut f64,
) -> i32 {
    catch_i32(|| {
        if out_score.is_null() {
            return -1;
        }
        if channels == 0 || h == 0 || w == 0 || data.is_null() {
            *out_score = 0.0;
            return 0;
        }
        let Some(total) = channels.checked_mul(h).and_then(|v| v.checked_mul(w)) else {
            return -1;
        };
        let d = slice::from_raw_parts(data, total);
        let plane = h * w;
        let use_simd = has_avx2();
        let mut dh = 0.0f64;
        let mut dw = 0.0f64;
        for c in 0..channels {
            let p = &d[c * plane..(c + 1) * plane];
            if h > 1 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    dh += abs_diff_sum_f32_avx2(&p[w..], &p[..plane - w]);
                } else {
                    for (&cv, &pv) in p[w..].iter().zip(p[..plane - w].iter()) {
                        dh += (cv as f64 - pv as f64).abs();
                    }
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                for (&cv, &pv) in p[w..].iter().zip(p[..plane - w].iter()) {
                    dh += (cv as f64 - pv as f64).abs();
                }
            }
            if w > 1 {
                for y in 0..h {
                    let row = &p[y * w..(y + 1) * w];
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if use_simd {
                        dw += abs_diff_sum_f32_avx2(&row[1..], &row[..w - 1]);
                        continue;
                    }
                    let _ = use_simd;
                    for x in 1..w {
                        dw += (row[x] as f64 - row[x - 1] as f64).abs();
                    }
                }
            }
        }
        let mut score = 0.0;
        if h > 1 {
            score += dh / (channels * (h - 1) * w) as f64;
        }
        if w > 1 {
            score += dw / (channels * h * (w - 1)) as f64;
        }
        *out_score = score;
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn pearson_corr_f32_avx2(sa: &[f32], sb: &[f32]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = sa.len();
    let simd_end = n & !7;

    // Pass 1: sums in f64 (4x f64 lanes via cvtps_pd).
    let mut sum_a0 = _mm256_setzero_pd();
    let mut sum_a1 = _mm256_setzero_pd();
    let mut sum_b0 = _mm256_setzero_pd();
    let mut sum_b1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i < simd_end {
        let a_lo = _mm256_cvtps_pd(_mm_loadu_ps(sa.as_ptr().add(i)));
        let a_hi = _mm256_cvtps_pd(_mm_loadu_ps(sa.as_ptr().add(i + 4)));
        let b_lo = _mm256_cvtps_pd(_mm_loadu_ps(sb.as_ptr().add(i)));
        let b_hi = _mm256_cvtps_pd(_mm_loadu_ps(sb.as_ptr().add(i + 4)));
        sum_a0 = _mm256_add_pd(sum_a0, a_lo);
        sum_a1 = _mm256_add_pd(sum_a1, a_hi);
        sum_b0 = _mm256_add_pd(sum_b0, b_lo);
        sum_b1 = _mm256_add_pd(sum_b1, b_hi);
        i += 8;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(sum_a0, sum_a1));
    let mut sum_a: f64 = tmp.iter().sum();
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(sum_b0, sum_b1));
    let mut sum_b: f64 = tmp.iter().sum();
    while i < n {
        sum_a += sa[i] as f64;
        sum_b += sb[i] as f64;
        i += 1;
    }

    let mean_a = sum_a / n as f64;
    let mean_b = sum_b / n as f64;
    let v_ma = _mm256_set1_pd(mean_a);
    let v_mb = _mm256_set1_pd(mean_b);
    let sign_mask = _mm256_set1_pd(-0.0f64);
    let mut v_cov = _mm256_setzero_pd();
    let mut v_na2 = _mm256_setzero_pd();
    let mut v_nb2 = _mm256_setzero_pd();
    let mut v_md = _mm256_setzero_pd();

    let mut j = 0usize;
    let simd4 = n & !3;
    while j < simd4 {
        let da = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(sa.as_ptr().add(j))), v_ma);
        let db = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(sb.as_ptr().add(j))), v_mb);
        v_cov = _mm256_fmadd_pd(da, db, v_cov);
        v_na2 = _mm256_fmadd_pd(da, da, v_na2);
        v_nb2 = _mm256_fmadd_pd(db, db, v_nb2);
        v_md = _mm256_max_pd(v_md, _mm256_andnot_pd(sign_mask, _mm256_sub_pd(da, db)));
        j += 4;
    }
    _mm256_storeu_pd(tmp.as_mut_ptr(), v_cov);
    let mut cov: f64 = tmp.iter().sum();
    _mm256_storeu_pd(tmp.as_mut_ptr(), v_na2);
    let mut norm_a2: f64 = tmp.iter().sum();
    _mm256_storeu_pd(tmp.as_mut_ptr(), v_nb2);
    let mut norm_b2: f64 = tmp.iter().sum();
    _mm256_storeu_pd(tmp.as_mut_ptr(), v_md);
    let mut max_diff = tmp[0].max(tmp[1]).max(tmp[2].max(tmp[3]));
    while j < n {
        let da = sa[j] as f64 - mean_a;
        let db = sb[j] as f64 - mean_b;
        cov += da * db;
        norm_a2 += da * da;
        norm_b2 += db * db;
        let diff = (da - db).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        j += 1;
    }
    let denom = norm_a2.sqrt() * norm_b2.sqrt();
    if denom < 1e-8 {
        if max_diff < 1e-6 {
            1.0
        } else {
            0.0
        }
    } else {
        cov / denom
    }
}

/// Two-pass numerically stable Pearson correlation on contiguous float32 slices (AVX2+FMA f64).
///
/// # Safety
/// `a` and `b` must be valid for `n` `f32` values and `out_corr` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn mt_pearson_corr_f32(
    a: *const f32,
    b: *const f32,
    n: usize,
    out_corr: *mut f64,
) -> i32 {
    catch_i32(|| {
        if out_corr.is_null() {
            return -1;
        }
        if n == 0 || a.is_null() || b.is_null() {
            *out_corr = 0.0;
            return 0;
        }
        let sa = slice::from_raw_parts(a, n);
        let sb = slice::from_raw_parts(b, n);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma() {
            *out_corr = pearson_corr_f32_avx2(sa, sb);
            return 0;
        }
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        for (&va, &vb) in sa.iter().zip(sb.iter()) {
            sum_a += va as f64;
            sum_b += vb as f64;
        }
        let mean_a = sum_a / n as f64;
        let mean_b = sum_b / n as f64;
        let mut cov = 0.0f64;
        let mut norm_a2 = 0.0f64;
        let mut norm_b2 = 0.0f64;
        let mut max_diff = 0.0f64;
        for (&va, &vb) in sa.iter().zip(sb.iter()) {
            let da = va as f64 - mean_a;
            let db = vb as f64 - mean_b;
            cov += da * db;
            norm_a2 += da * da;
            norm_b2 += db * db;
            let diff = (da - db).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        let denom = norm_a2.sqrt() * norm_b2.sqrt();
        *out_corr = if denom < 1e-8 {
            if max_diff < 1e-6 {
                1.0
            } else {
                0.0
            }
        } else {
            cov / denom
        };
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn weaken_blend_avx2(src: &[f32], blurred: &[f32], dst: &mut [f32], strength: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len();
    let v_str = _mm256_set1_ps(strength);
    let v_inv = _mm256_set1_ps(1.0 - strength);
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let s = _mm256_loadu_ps(src.as_ptr().add(i));
        let b = _mm256_loadu_ps(blurred.as_ptr().add(i));
        let out = _mm256_fmadd_ps(v_str, s, _mm256_mul_ps(v_inv, b));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    let inv = 1.0 - strength;
    while i < len {
        dst[i] = strength * src[i] + inv * blurred[i];
        i += 1;
    }
}

#[inline]
fn weaken_blend_chunk(
    src: &[f32],
    blurred: &[f32],
    dst: &mut [f32],
    strength: f32,
    use_simd: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_simd {
        unsafe { weaken_blend_avx2(src, blurred, dst, strength) };
        return;
    }
    let _ = use_simd;
    let inv = 1.0f32 - strength;
    for ((d, &s), &b) in dst.iter_mut().zip(src.iter()).zip(blurred.iter()) {
        *d = strength * s + inv * b;
    }
}

/// Fused parallel AVX2+FMA linear weaken blend: `dst[i] = strength * src[i] + (1 - strength) * blurred[i]`.
///
/// # Safety
/// All buffers must be valid for `count` `f32` values, and `dst` must not overlap `src` or `blurred`.
#[no_mangle]
pub unsafe extern "C" fn mt_weaken_blend_f32(
    src: *const f32,
    blurred: *const f32,
    dst: *mut f32,
    count: usize,
    strength: f32,
) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if src.is_null() || blurred.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, count);
        let b = slice::from_raw_parts(blurred, count);
        let d = slice::from_raw_parts_mut(dst, count);
        let use_simd = has_avx2_fma();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            weaken_blend_chunk(s, b, d, strength, use_simd);
            return 0;
        }
        let chunk = (count.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for ((sp, bp), dp) in s
                .chunks(chunk)
                .zip(b.chunks(chunk))
                .zip(d.chunks_mut(chunk))
            {
                scope.spawn(move || weaken_blend_chunk(sp, bp, dp, strength, use_simd));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn u8_to_f32_norm_avx2(src: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len();
    let inv255 = _mm256_set1_ps(1.0f32 / 255.0f32);
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let bytes = _mm_loadl_epi64(src.as_ptr().add(i) as *const __m128i);
        let ints = _mm256_cvtepu8_epi32(bytes);
        let floats = _mm256_mul_ps(_mm256_cvtepi32_ps(ints), inv255);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), floats);
        i += 8;
    }
    while i < len {
        dst[i] = src[i] as f32 * (1.0f32 / 255.0f32);
        i += 1;
    }
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn u8_to_f32_chunk(src: &[u8], dst: &mut [f32], use_avx2: bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        unsafe { u8_to_f32_norm_avx2(src, dst) };
        return;
    }
    let _ = use_avx2;
    const INV255: f32 = 1.0 / 255.0;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s as f32 * INV255;
    }
}

/// Parallel AVX2 fused `uint8 -> float32 / 255.0` conversion (single pass, zero temporaries).
///
/// # Safety
/// `src` must be valid for `count` `u8` values and `dst` for `count` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn mt_u8_to_f32_norm(src: *const u8, dst: *mut f32, count: usize) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if src.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, count);
        let d = slice::from_raw_parts_mut(dst, count);
        let use_avx2 = has_avx2();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            u8_to_f32_chunk(s, d, use_avx2);
            return 0;
        }
        let chunk = (count.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (s_part, d_part) in s.chunks(chunk).zip(d.chunks_mut(chunk)) {
                scope.spawn(move || u8_to_f32_chunk(s_part, d_part, use_avx2));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn f32_to_u8_round_avx2(src: &[f32], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len();
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let mut i = 0usize;
    let simd_end = len & !31;
    while i < simd_end {
        // Clamp NaN -> 0 because max(0, NaN) on x86 MAXPS returns second operand when second is 0.
        let f0 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f1 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 8)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f2 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 16)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f3 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 24)), v_zero),
                v_one,
            ),
            v_255,
        );
        let i0 = _mm256_cvtps_epi32(f0);
        let i1 = _mm256_cvtps_epi32(f1);
        let i2 = _mm256_cvtps_epi32(f2);
        let i3 = _mm256_cvtps_epi32(f3);
        let p01 = _mm256_packus_epi32(i0, i1);
        let p23 = _mm256_packus_epi32(i2, i3);
        let p0123 = _mm256_packus_epi16(p01, p23);
        // Fix AVX2 128-bit lane interleaving from packus_epi32 + packus_epi16.
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let ordered = _mm256_permutevar8x32_epi32(p0123, perm);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, ordered);
        i += 32;
    }
    while i < len {
        let s = src[i];
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
        dst[i] = (clamped * 255.0).round_ties_even() as u8;
        i += 1;
    }
}

#[inline]
fn f32_to_u8_chunk(src: &[f32], dst: &mut [u8], use_avx2: bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        unsafe { f32_to_u8_round_avx2(src, dst) };
        return;
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
        *d = (clamped * 255.0).round_ties_even() as u8;
    }
}

/// Parallel AVX2 fused `clamp(0, 1) * 255 -> round_ties_even -> uint8` conversion (single pass, zero temporaries).
///
/// # Safety
/// `src` must be valid for `count` `f32` values and `dst` for `count` `u8` values.
#[no_mangle]
pub unsafe extern "C" fn mt_f32_to_u8_round(src: *const f32, dst: *mut u8, count: usize) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if src.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, count);
        let d = slice::from_raw_parts_mut(dst, count);
        let use_avx2 = has_avx2();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            f32_to_u8_chunk(s, d, use_avx2);
            return 0;
        }
        let chunk = (count.div_ceil(n_threads) + 31) & !31;
        thread::scope(|scope| {
            for (s_part, d_part) in s.chunks(chunk).zip(d.chunks_mut(chunk)) {
                scope.spawn(move || f32_to_u8_chunk(s_part, d_part, use_avx2));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn f32_to_u8_trunc_avx2(src: &[f32], dst: &mut [u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = src.len();
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut i = 0usize;
    let simd_end = len & !31;
    while i < simd_end {
        let f0 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f1 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 8)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f2 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 16)), v_zero),
                v_one,
            ),
            v_255,
        );
        let f3 = _mm256_mul_ps(
            _mm256_min_ps(
                _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i + 24)), v_zero),
                v_one,
            ),
            v_255,
        );
        let p01 = _mm256_packus_epi32(_mm256_cvttps_epi32(f0), _mm256_cvttps_epi32(f1));
        let p23 = _mm256_packus_epi32(_mm256_cvttps_epi32(f2), _mm256_cvttps_epi32(f3));
        let ordered = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, ordered);
        i += 32;
    }
    while i < len {
        let s = src[i];
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
        dst[i] = (clamped * 255.0) as u8;
        i += 1;
    }
}

#[inline]
fn f32_to_u8_trunc_chunk(src: &[f32], dst: &mut [u8], use_avx2: bool) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        unsafe { f32_to_u8_trunc_avx2(src, dst) };
        return;
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let clamped = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
        *d = (clamped * 255.0) as u8;
    }
}

/// Parallel AVX2 fused `(clamp(0, 1) * 255).byte()` truncating conversion (matches PyTorch `.byte()`).
///
/// # Safety
/// `src` must be valid for `count` `f32` values and `dst` for `count` `u8` values.
#[no_mangle]
pub unsafe extern "C" fn mt_f32_to_u8_trunc(src: *const f32, dst: *mut u8, count: usize) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return 0;
        }
        if src.is_null() || dst.is_null() {
            return -1;
        }
        let s = slice::from_raw_parts(src, count);
        let d = slice::from_raw_parts_mut(dst, count);
        let use_avx2 = has_avx2();
        let n_threads = worker_count(count);
        if n_threads == 1 {
            f32_to_u8_trunc_chunk(s, d, use_avx2);
            return 0;
        }
        let chunk = (count.div_ceil(n_threads) + 31) & !31;
        thread::scope(|scope| {
            for (s_part, d_part) in s.chunks(chunk).zip(d.chunks_mut(chunk)) {
                scope.spawn(move || f32_to_u8_trunc_chunk(s_part, d_part, use_avx2));
            }
        });
        0
    })
}

#[inline]
fn f32_to_u8_scalar(s: f32) -> u8 {
    let clamped = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
    (clamped * 255.0).round_ties_even() as u8
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rgb_f32_to_bgr_u8_avx2(sp: &[f32], dp: &mut [u8], in_channels: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let pixels = dp.len() / 3;
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut p = 0usize;

    if in_channels == 3 {
        // Process 8 pixels (24 floats -> 24 bytes) via 3x8 AVX2 loads + pack + BGR byte shuffle.
        // We need at least 32 floats readable (or 11 pixels) to do a safe 32-float load, or 8 pixels + stack staging.
        let mut tmp = [0u8; 32];
        let simd_pixels = if pixels >= 11 { (pixels - 3) & !7 } else { 0 };
        while p < simd_pixels {
            let base = p * 3;
            let f0 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(base)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f1 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(base + 8)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f2 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(base + 16)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f3 = _mm256_setzero_ps();
            let p01 = _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1));
            let p23 = _mm256_packus_epi32(_mm256_cvtps_epi32(f2), _mm256_cvtps_epi32(f3));
            let ordered = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ordered);
            let dst = &mut dp[base..base + 24];
            for k in 0..8 {
                let o = k * 3;
                dst[o] = tmp[o + 2];
                dst[o + 1] = tmp[o + 1];
                dst[o + 2] = tmp[o];
            }
            p += 8;
        }
    } else {
        // 4-channel RGBA: 8 pixels = 32 floats -> 32 bytes -> drop alpha & swap R/B.
        let mut tmp = [0u8; 32];
        let simd_pixels = pixels & !7;
        while p < simd_pixels {
            let sbase = p * 4;
            let f0 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(sbase)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f1 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(sbase + 8)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f2 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(sbase + 16)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let f3 = _mm256_mul_ps(
                _mm256_min_ps(
                    _mm256_max_ps(_mm256_loadu_ps(sp.as_ptr().add(sbase + 24)), v_zero),
                    v_one,
                ),
                v_255,
            );
            let p01 = _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1));
            let p23 = _mm256_packus_epi32(_mm256_cvtps_epi32(f2), _mm256_cvtps_epi32(f3));
            let ordered = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ordered);
            let dst = &mut dp[p * 3..(p + 8) * 3];
            for k in 0..8 {
                dst[k * 3] = tmp[k * 4 + 2];
                dst[k * 3 + 1] = tmp[k * 4 + 1];
                dst[k * 3 + 2] = tmp[k * 4];
            }
            p += 8;
        }
    }

    while p < pixels {
        let sbase = p * in_channels;
        let dbase = p * 3;
        dp[dbase] = f32_to_u8_scalar(sp[sbase + 2]);
        dp[dbase + 1] = f32_to_u8_scalar(sp[sbase + 1]);
        dp[dbase + 2] = f32_to_u8_scalar(sp[sbase]);
        p += 1;
    }
}

/// Parallel AVX2 fused RGB `f32 [0, 1]` -> BGR `u8` conversion (eliminates clamp/mul/round/flip temporaries).
/// Supports 3-channel RGB or 4-channel RGBA input (`in_channels` 3 or 4); always writes 3-channel BGR.
///
/// # Safety
/// `src` must be valid for `pixels * in_channels` `f32` values and `dst` for `pixels * 3` `u8` values.
#[no_mangle]
pub unsafe extern "C" fn mt_rgb_f32_to_bgr_u8(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    in_channels: usize,
) -> i32 {
    catch_i32(|| {
        if pixels == 0 {
            return 0;
        }
        if (in_channels != 3 && in_channels != 4) || src.is_null() || dst.is_null() {
            return -1;
        }
        let (Some(src_len), Some(dst_len)) =
            (pixels.checked_mul(in_channels), pixels.checked_mul(3))
        else {
            return -1;
        };
        let s = slice::from_raw_parts(src, src_len);
        let d = slice::from_raw_parts_mut(dst, dst_len);
        let use_avx2 = has_avx2();
        let process = |sp: &[f32], dp: &mut [u8]| {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if use_avx2 {
                unsafe { rgb_f32_to_bgr_u8_avx2(sp, dp, in_channels) };
                return;
            }
            let _ = use_avx2;
            let (d_pix, _) = dp.as_chunks_mut::<3>();
            for (sin, dout) in sp.chunks_exact(in_channels).zip(d_pix.iter_mut()) {
                dout[0] = f32_to_u8_scalar(sin[2]);
                dout[1] = f32_to_u8_scalar(sin[1]);
                dout[2] = f32_to_u8_scalar(sin[0]);
            }
        };
        let n_threads = worker_count(dst_len);
        if n_threads == 1 {
            process(s, d);
            return 0;
        }
        let pix_per = (pixels.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (sp, dp) in s
                .chunks(pix_per * in_channels)
                .zip(d.chunks_mut(pix_per * 3))
            {
                scope.spawn(move || process(sp, dp));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn rgb_f32_to_gray_u8_avx2(sp: &[f32], dp: &mut [u8], in_channels: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let pixels = dp.len();
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_r = _mm256_set1_ps(0.299f32 * 255.0f32);
    let v_g = _mm256_set1_ps(0.587f32 * 255.0f32);
    let v_b = _mm256_set1_ps(0.114f32 * 255.0f32);
    let mut p = 0usize;
    let simd_pixels = pixels & !7;
    let mut rb = [0.0f32; 8];
    let mut gb = [0.0f32; 8];
    let mut bb = [0.0f32; 8];
    let mut out_i32 = [0i32; 8];
    while p < simd_pixels {
        for k in 0..8 {
            let base = (p + k) * in_channels;
            rb[k] = sp[base];
            gb[k] = sp[base + 1];
            bb[k] = sp[base + 2];
        }
        let vr = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(rb.as_ptr()), v_zero), v_one);
        let vg = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(gb.as_ptr()), v_zero), v_one);
        let vb = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(bb.as_ptr()), v_zero), v_one);
        let luma = _mm256_fmadd_ps(vr, v_r, _mm256_fmadd_ps(vg, v_g, _mm256_mul_ps(vb, v_b)));
        _mm256_storeu_si256(
            out_i32.as_mut_ptr() as *mut __m256i,
            _mm256_cvtps_epi32(luma),
        );
        for k in 0..8 {
            dp[p + k] = out_i32[k] as u8;
        }
        p += 8;
    }
    while p < pixels {
        let base = p * in_channels;
        let r = if sp[base].is_nan() {
            0.0
        } else {
            sp[base].clamp(0.0, 1.0)
        };
        let g = if sp[base + 1].is_nan() {
            0.0
        } else {
            sp[base + 1].clamp(0.0, 1.0)
        };
        let b = if sp[base + 2].is_nan() {
            0.0
        } else {
            sp[base + 2].clamp(0.0, 1.0)
        };
        dp[p] = ((0.299f32 * r + 0.587f32 * g + 0.114f32 * b) * 255.0).round_ties_even() as u8;
        p += 1;
    }
}

/// Parallel AVX2+FMA fused RGB `f32 [0, 1]` -> Rec.601 grayscale `u8` conversion (for optical flow).
///
/// # Safety
/// `src` must be valid for `pixels * in_channels` `f32` values and `dst` for `pixels` `u8` values.
#[no_mangle]
pub unsafe extern "C" fn mt_rgb_f32_to_gray_u8(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    in_channels: usize,
) -> i32 {
    catch_i32(|| {
        if pixels == 0 {
            return 0;
        }
        if (in_channels != 3 && in_channels != 4) || src.is_null() || dst.is_null() {
            return -1;
        }
        let Some(src_len) = pixels.checked_mul(in_channels) else {
            return -1;
        };
        let s = slice::from_raw_parts(src, src_len);
        let d = slice::from_raw_parts_mut(dst, pixels);
        let use_simd = has_avx2_fma();
        let process = |sp: &[f32], dp: &mut [u8]| {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if use_simd {
                unsafe { rgb_f32_to_gray_u8_avx2(sp, dp, in_channels) };
                return;
            }
            let _ = use_simd;
            for (sin, dout) in sp.chunks_exact(in_channels).zip(dp.iter_mut()) {
                let r = if sin[0].is_nan() {
                    0.0
                } else {
                    sin[0].clamp(0.0, 1.0)
                };
                let g = if sin[1].is_nan() {
                    0.0
                } else {
                    sin[1].clamp(0.0, 1.0)
                };
                let b = if sin[2].is_nan() {
                    0.0
                } else {
                    sin[2].clamp(0.0, 1.0)
                };
                *dout =
                    ((0.299f32 * r + 0.587f32 * g + 0.114f32 * b) * 255.0).round_ties_even() as u8;
            }
        };
        let n_threads = worker_count(src_len);
        if n_threads == 1 {
            process(s, d);
            return 0;
        }
        let pix_per = (pixels.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (sp, dp) in s.chunks(pix_per * in_channels).zip(d.chunks_mut(pix_per)) {
                scope.spawn(move || process(sp, dp));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn voronoi_row_avx2(
    out_tracks: &mut [&mut [f32]],
    params: &[[f32; 6]],
    geom: [f32; 3],
    rw: usize,
    d_buf: &mut [[f32; 8]],
    d_sc: &mut [f32],
) {
    let [rx0, y_val, inv_2tau] = geom;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n_tracks = params.len();
    let v_big = _mm256_set1_ps(1e6);
    let v_one = _mm256_set1_ps(1.0);
    let v_half = _mm256_set1_ps(0.5);
    let v_zero = _mm256_setzero_ps();
    let v_inv_2tau = _mm256_set1_ps(inv_2tau);
    let v_step = _mm256_set1_ps(8.0);
    let mut v_x = _mm256_setr_ps(
        rx0 + 0.5,
        rx0 + 1.5,
        rx0 + 2.5,
        rx0 + 3.5,
        rx0 + 4.5,
        rx0 + 5.5,
        rx0 + 6.5,
        rx0 + 7.5,
    );

    let mut x = 0usize;
    let simd_end = rw & !7;
    while x < simd_end {
        let mut d1 = v_big;
        let mut d2 = v_big;
        for (ti, p) in params.iter().enumerate() {
            let d = if p[5] > 0.5 {
                let cx = _mm256_set1_ps(p[0]);
                let dy = (y_val - p[1]) * p[3];
                let dy2 = _mm256_set1_ps(dy * dy);
                let inv_rx = _mm256_set1_ps(p[2]);
                let rmin = _mm256_set1_ps(p[4]);
                let dx = _mm256_mul_ps(_mm256_sub_ps(v_x, cx), inv_rx);
                let ell = _mm256_sqrt_ps(_mm256_fmadd_ps(dx, dx, dy2));
                _mm256_mul_ps(_mm256_sub_ps(ell, v_one), rmin)
            } else {
                v_big
            };
            _mm256_storeu_ps(d_buf[ti].as_mut_ptr(), d);
            let lt1 = _mm256_cmp_ps::<_CMP_LT_OQ>(d, d1);
            let new_d2 = _mm256_blendv_ps(_mm256_min_ps(d, d2), d1, lt1);
            let new_d1 = _mm256_blendv_ps(d1, d, lt1);
            d1 = new_d1;
            d2 = new_d2;
        }
        for ti in 0..n_tracks {
            let d = _mm256_loadu_ps(d_buf[ti].as_ptr());
            let is_min = _mm256_cmp_ps::<_CMP_EQ_OQ>(d, d1);
            let d_other = _mm256_blendv_ps(d1, d2, is_min);
            let margin = _mm256_sub_ps(d_other, d);
            let w = _mm256_fmadd_ps(margin, v_inv_2tau, v_half);
            let clamped = _mm256_min_ps(_mm256_max_ps(w, v_zero), v_one);
            _mm256_storeu_ps(out_tracks[ti].as_mut_ptr().add(x), clamped);
        }
        v_x = _mm256_add_ps(v_x, v_step);
        x += 8;
    }

    while x < rw {
        let xv = rx0 + x as f32 + 0.5;
        let mut d1 = 1e6f32;
        let mut d2 = 1e6f32;
        for (ti, p) in params.iter().enumerate() {
            let d = if p[5] > 0.5 {
                let dx = (xv - p[0]) * p[2];
                let dy = (y_val - p[1]) * p[3];
                ((dx * dx + dy * dy).sqrt() - 1.0) * p[4]
            } else {
                1e6f32
            };
            d_sc[ti] = d;
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
        for ti in 0..n_tracks {
            let d = d_sc[ti];
            let d_other = if d == d1 { d2 } else { d1 };
            out_tracks[ti][x] = (0.5 + (d_other - d) * inv_2tau).clamp(0.0, 1.0);
        }
        x += 1;
    }
}

/// Fused O(T) AVX2+FMA multi-threaded signed-pixel-distance Voronoi track weights `[T, N, rh, rw]`.
///
/// `boxes` layout: `[T, N, 4]` f32 `(x0, y0, x1, y1)`, `active` layout: `[T, N]` u8 (`0` or `1`).
///
/// # Safety
/// `boxes` must be valid for `n_tracks * n_frames * 4` `f32`, `active` for `n_tracks * n_frames` `u8`,
/// and `out` for `n_tracks * n_frames * rh * rw` `f32`.
#[no_mangle]
pub unsafe extern "C" fn mt_voronoi_track_weights_f32(
    boxes: *const f32,
    active: *const u8,
    n_tracks: usize,
    n_frames: usize,
    rx0: i32,
    ry0: i32,
    rw: usize,
    rh: usize,
    transition_px: f32,
    out: *mut f32,
) -> i32 {
    catch_i32(|| {
        if n_tracks == 0 || n_frames == 0 || rw == 0 || rh == 0 {
            return 0;
        }
        if boxes.is_null() || active.is_null() || out.is_null() {
            return -1;
        }
        let frame_plane = rh * rw;
        let track_stride = n_frames * frame_plane;
        let total = n_tracks * track_stride;
        let out_slice = slice::from_raw_parts_mut(out, total);
        if n_tracks == 1 {
            out_slice.fill(1.0);
            return 0;
        }
        let b_slice = slice::from_raw_parts(boxes, n_tracks * n_frames * 4);
        let a_slice = slice::from_raw_parts(active, n_tracks * n_frames);
        let inv_2tau = 1.0f32 / (2.0f32 * transition_px.max(1.0));
        let rx0_f = rx0 as f32;
        let ry0_f = ry0 as f32;
        let use_simd = has_avx2_fma();

        // Precompute per-frame per-track ellipse params [cx, cy, inv_rx, inv_ry, rmin, active_f].
        let mut frame_params: Vec<Vec<[f32; 6]>> = Vec::with_capacity(n_frames);
        for fi in 0..n_frames {
            let mut ps = Vec::with_capacity(n_tracks);
            for ti in 0..n_tracks {
                let idx = ti * n_frames + fi;
                if a_slice[idx] != 0 {
                    let x0 = b_slice[idx * 4];
                    let y0 = b_slice[idx * 4 + 1];
                    let x1 = b_slice[idx * 4 + 2];
                    let y1 = b_slice[idx * 4 + 3];
                    let rx = ((x1 - x0) * 0.5).max(4.0);
                    let ry = ((y1 - y0) * 0.5).max(4.0);
                    ps.push([
                        (x0 + x1) * 0.5,
                        (y0 + y1) * 0.5,
                        1.0 / rx,
                        1.0 / ry,
                        rx.min(ry),
                        1.0,
                    ]);
                } else {
                    ps.push([0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
                }
            }
            frame_params.push(ps);
        }

        // Write frame by frame; parallelize across rows when plane is large.
        let out_addr = out_slice.as_mut_ptr() as usize;
        let run_rows = |fi: usize,
                        y0: usize,
                        y1: usize,
                        params: &[[f32; 6]],
                        row_ptrs: &mut Vec<&mut [f32]>,
                        d_buf: &mut [[f32; 8]],
                        d_sc: &mut [f32]| {
            let base_ptr = out_addr as *mut f32;
            for y in y0..y1 {
                let y_val = ry0_f + y as f32 + 0.5;
                row_ptrs.clear();
                for ti in 0..n_tracks {
                    let off = ti * track_stride + fi * frame_plane + y * rw;
                    // SAFETY: each (ti, fi, y) row is disjoint across all tracks, frames, and threads.
                    row_ptrs.push(unsafe { slice::from_raw_parts_mut(base_ptr.add(off), rw) });
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    unsafe {
                        voronoi_row_avx2(
                            row_ptrs,
                            params,
                            [rx0_f, y_val, inv_2tau],
                            rw,
                            d_buf,
                            d_sc,
                        )
                    };
                    continue;
                }
                let _ = &d_buf;
                #[expect(
                    clippy::needless_range_loop,
                    reason = "x indexes across all n_tracks slices simultaneously"
                )]
                for x in 0..rw {
                    let xv = rx0_f + x as f32 + 0.5;
                    let mut d1 = 1e6f32;
                    let mut d2 = 1e6f32;
                    for (ti, p) in params.iter().enumerate() {
                        let d = if p[5] > 0.5 {
                            let dx = (xv - p[0]) * p[2];
                            let dy = (y_val - p[1]) * p[3];
                            ((dx * dx + dy * dy).sqrt() - 1.0) * p[4]
                        } else {
                            1e6f32
                        };
                        d_sc[ti] = d;
                        if d < d1 {
                            d2 = d1;
                            d1 = d;
                        } else if d < d2 {
                            d2 = d;
                        }
                    }
                    for ti in 0..n_tracks {
                        let d = d_sc[ti];
                        let d_other = if d == d1 { d2 } else { d1 };
                        row_ptrs[ti][x] = (0.5 + (d_other - d) * inv_2tau).clamp(0.0, 1.0);
                    }
                }
            }
        };

        let n_threads = worker_count(total).min(rh);
        if n_threads <= 1 {
            let mut row_ptrs = Vec::with_capacity(n_tracks);
            let mut d_buf = vec![[0.0f32; 8]; n_tracks];
            let mut d_sc = vec![1e6f32; n_tracks];
            for (fi, ps) in frame_params.iter().enumerate() {
                run_rows(fi, 0, rh, ps, &mut row_ptrs, &mut d_buf, &mut d_sc);
            }
        } else {
            let rows_per = rh.div_ceil(n_threads);
            thread::scope(|scope| {
                for t in 0..n_threads {
                    let y0 = t * rows_per;
                    let y1 = (y0 + rows_per).min(rh);
                    if y0 >= y1 {
                        break;
                    }
                    let fp = &frame_params;
                    scope.spawn(move || {
                        let mut row_ptrs = Vec::with_capacity(n_tracks);
                        let mut d_buf = vec![[0.0f32; 8]; n_tracks];
                        let mut d_sc = vec![1e6f32; n_tracks];
                        for (fi, ps) in fp.iter().enumerate() {
                            run_rows(fi, y0, y1, ps, &mut row_ptrs, &mut d_buf, &mut d_sc);
                        }
                    });
                }
            });
        }
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn rgb_affine_clamp_avx2(
    sf: &[f32],
    df: &mut [f32],
    channels: usize,
    gain: [f32; 3],
    bias: [f32; 3],
) {
    let [g0, g1, g2] = gain;
    let [b0, b1, b2] = bias;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let len = sf.len();
    let mut i = 0usize;

    if channels == 3 {
        // 8 pixels = 24 floats per iteration, zero shuffles.
        let vg0 = _mm256_setr_ps(g0, g1, g2, g0, g1, g2, g0, g1);
        let vg1 = _mm256_setr_ps(g2, g0, g1, g2, g0, g1, g2, g0);
        let vg2 = _mm256_setr_ps(g1, g2, g0, g1, g2, g0, g1, g2);
        let vb0 = _mm256_setr_ps(b0, b1, b2, b0, b1, b2, b0, b1);
        let vb1 = _mm256_setr_ps(b2, b0, b1, b2, b0, b1, b2, b0);
        let vb2 = _mm256_setr_ps(b1, b2, b0, b1, b2, b0, b1, b2);
        let simd_end = (len / 24) * 24;
        while i < simd_end {
            let x0 = _mm256_fmadd_ps(_mm256_loadu_ps(sf.as_ptr().add(i)), vg0, vb0);
            let x1 = _mm256_fmadd_ps(_mm256_loadu_ps(sf.as_ptr().add(i + 8)), vg1, vb1);
            let x2 = _mm256_fmadd_ps(_mm256_loadu_ps(sf.as_ptr().add(i + 16)), vg2, vb2);
            _mm256_storeu_ps(
                df.as_mut_ptr().add(i),
                _mm256_min_ps(_mm256_max_ps(x0, v_zero), v_one),
            );
            _mm256_storeu_ps(
                df.as_mut_ptr().add(i + 8),
                _mm256_min_ps(_mm256_max_ps(x1, v_zero), v_one),
            );
            _mm256_storeu_ps(
                df.as_mut_ptr().add(i + 16),
                _mm256_min_ps(_mm256_max_ps(x2, v_zero), v_one),
            );
            i += 24;
        }
        while i + 3 <= len {
            df[i] = (sf[i] * g0 + b0).clamp(0.0, 1.0);
            df[i + 1] = (sf[i + 1] * g1 + b1).clamp(0.0, 1.0);
            df[i + 2] = (sf[i + 2] * g2 + b2).clamp(0.0, 1.0);
            i += 3;
        }
    } else {
        // 4-channel RGBA: 2 pixels = 8 floats per iteration, alpha copied unchanged.
        let vg = _mm256_setr_ps(g0, g1, g2, 1.0, g0, g1, g2, 1.0);
        let vb = _mm256_setr_ps(b0, b1, b2, 0.0, b0, b1, b2, 0.0);
        let simd_end = len & !7;
        while i < simd_end {
            let s = _mm256_loadu_ps(sf.as_ptr().add(i));
            let y = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(s, vg, vb), v_zero), v_one);
            let out = _mm256_blend_ps::<0b1000_1000>(y, s);
            _mm256_storeu_ps(df.as_mut_ptr().add(i), out);
            i += 8;
        }
        while i + 4 <= len {
            df[i] = (sf[i] * g0 + b0).clamp(0.0, 1.0);
            df[i + 1] = (sf[i + 1] * g1 + b1).clamp(0.0, 1.0);
            df[i + 2] = (sf[i + 2] * g2 + b2).clamp(0.0, 1.0);
            df[i + 3] = sf[i + 3];
            i += 4;
        }
    }
}

/// Parallel AVX2+FMA fused per-frame RGB affine color match: `dst = clamp(src * gain[f] + bias[f], 0, 1)`.
/// Supports RGB (`channels == 3`) or RGBA (`channels == 4`, alpha copied unchanged).
///
/// # Safety
/// `src` and `dst` must be valid for `frames * pixels_per_frame * channels` `f32` values and must not overlap.
/// `gains` and `biases` must be valid for `frames * 3` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn mt_rgb_affine_clamp_f32(
    src: *const f32,
    dst: *mut f32,
    frames: usize,
    pixels_per_frame: usize,
    channels: usize,
    gains: *const f32,
    biases: *const f32,
) -> i32 {
    catch_i32(|| {
        if frames == 0 || pixels_per_frame == 0 {
            return 0;
        }
        if (channels != 3 && channels != 4)
            || src.is_null()
            || dst.is_null()
            || gains.is_null()
            || biases.is_null()
        {
            return -1;
        }
        let Some(frame_elems) = pixels_per_frame.checked_mul(channels) else {
            return -1;
        };
        let Some(total) = frames.checked_mul(frame_elems) else {
            return -1;
        };
        let s = slice::from_raw_parts(src, total);
        let d = slice::from_raw_parts_mut(dst, total);
        let g = slice::from_raw_parts(gains, frames * 3);
        let b = slice::from_raw_parts(biases, frames * 3);
        let use_simd = has_avx2_fma();

        let process_frame = |fi: usize, sf: &[f32], df: &mut [f32]| {
            let g0 = g[fi * 3];
            let g1 = g[fi * 3 + 1];
            let g2 = g[fi * 3 + 2];
            let b0 = b[fi * 3];
            let b1 = b[fi * 3 + 1];
            let b2 = b[fi * 3 + 2];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if use_simd {
                unsafe { rgb_affine_clamp_avx2(sf, df, channels, [g0, g1, g2], [b0, b1, b2]) };
                return;
            }
            let _ = use_simd;
            if channels == 3 {
                let (s_pix, _) = sf.as_chunks::<3>();
                let (d_pix, _) = df.as_chunks_mut::<3>();
                for (sp, dp) in s_pix.iter().zip(d_pix.iter_mut()) {
                    dp[0] = (sp[0] * g0 + b0).clamp(0.0, 1.0);
                    dp[1] = (sp[1] * g1 + b1).clamp(0.0, 1.0);
                    dp[2] = (sp[2] * g2 + b2).clamp(0.0, 1.0);
                }
            } else {
                let (s_pix, _) = sf.as_chunks::<4>();
                let (d_pix, _) = df.as_chunks_mut::<4>();
                for (sp, dp) in s_pix.iter().zip(d_pix.iter_mut()) {
                    dp[0] = (sp[0] * g0 + b0).clamp(0.0, 1.0);
                    dp[1] = (sp[1] * g1 + b1).clamp(0.0, 1.0);
                    dp[2] = (sp[2] * g2 + b2).clamp(0.0, 1.0);
                    dp[3] = sp[3];
                }
            }
        };

        let n_threads = worker_count(total).min(frames);
        if n_threads <= 1 {
            for (fi, (sf, df)) in s
                .chunks_exact(frame_elems)
                .zip(d.chunks_exact_mut(frame_elems))
                .enumerate()
            {
                process_frame(fi, sf, df);
            }
            return 0;
        }
        let per = frames.div_ceil(n_threads);
        thread::scope(|scope| {
            for (grp, (sg, dg)) in s
                .chunks(per * frame_elems)
                .zip(d.chunks_mut(per * frame_elems))
                .enumerate()
            {
                let start_f = grp * per;
                scope.spawn(move || {
                    for (local_i, (sf, df)) in sg
                        .chunks_exact(frame_elems)
                        .zip(dg.chunks_exact_mut(frame_elems))
                        .enumerate()
                    {
                        process_frame(start_f + local_i, sf, df);
                    }
                });
            }
        });
        0
    })
}

/// Parallel fused H3 Soft Reinhard tone curve + Rec.709 saturation + blend + clamp `[0, 1]`.
///
/// # Safety
/// `src` and `dst` must be valid for `pixels * channels` `f32` values (`channels` 3 or 4) and must not overlap.
#[no_mangle]
pub unsafe extern "C" fn mt_h3_soft_tone_f32(
    src: *const f32,
    dst: *mut f32,
    pixels: usize,
    channels: usize,
    strength: f32,
    exposure: f32,
    contrast: f32,
    saturation: f32,
) -> i32 {
    catch_i32(|| {
        if pixels == 0 {
            return 0;
        }
        if (channels != 3 && channels != 4) || src.is_null() || dst.is_null() {
            return -1;
        }
        let total = pixels * channels;
        let s = slice::from_raw_parts(src, total);
        let d = slice::from_raw_parts_mut(dst, total);
        let exp_scale = 2.0f32.powf(exposure) / 0.69f32;
        let do_sat = (saturation - 1.0f32).abs() > 1e-7;
        let inv_str = 1.0f32 - strength;

        let map_ch = |v: f32| -> f32 {
            let mut x = (v.max(0.0) * exp_scale).powf(contrast) * 0.69f32;
            let t = (1.0f32 - x).clamp(0.0, 1.0);
            x += t * t * 0.0375f32;
            0.03f32 + 0.97f32 * x / (x + 1.27f32)
        };

        let process = |sf: &[f32], df: &mut [f32]| {
            for (sp, dp) in sf.chunks_exact(channels).zip(df.chunks_exact_mut(channels)) {
                let mut r = map_ch(sp[0]);
                let mut g = map_ch(sp[1]);
                let mut b = map_ch(sp[2]);
                if do_sat {
                    let gray = 0.2126f32 * r + 0.7152f32 * g + 0.0722f32 * b;
                    r = gray + (r - gray) * saturation;
                    g = gray + (g - gray) * saturation;
                    b = gray + (b - gray) * saturation;
                }
                dp[0] = (sp[0] * inv_str + r * strength).clamp(0.0, 1.0);
                dp[1] = (sp[1] * inv_str + g * strength).clamp(0.0, 1.0);
                dp[2] = (sp[2] * inv_str + b * strength).clamp(0.0, 1.0);
                if channels == 4 {
                    dp[3] = sp[3];
                }
            }
        };

        let n_threads = worker_count(total);
        if n_threads <= 1 {
            process(s, d);
            return 0;
        }
        let pix_per = pixels.div_ceil(n_threads);
        let elems_per = pix_per * channels;
        thread::scope(|scope| {
            for (sg, dg) in s.chunks(elems_per).zip(d.chunks_mut(elems_per)) {
                scope.spawn(move || process(sg, dg));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn face_blend_uniform_avx2(base: &[f32], fg: &[f32], out: &mut [f32], weight: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = fg.len();
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    let simd_end = len & !7;
    while i < simd_end {
        let vb = _mm256_loadu_ps(base.as_ptr().add(i));
        let vf = _mm256_loadu_ps(fg.as_ptr().add(i));
        let res = _mm256_fmadd_ps(_mm256_sub_ps(vf, vb), vw, vb);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < len {
        out[i] = base[i] + (fg[i] - base[i]) * weight;
        i += 1;
    }
}

/// Parallel AVX2+FMA fused single-pass FaceBlend frame composite:
/// `out[p, c] = base[p, c] + (fg[p, c] - base[p, c]) * (weight * (1 - clamp(shield[p], 0, 1)))`
/// (exact `base` copy where effective alpha == 0).
/// `base_channels` may be 3 or 4; `fg` and `out` are 3-channel RGB; `shield` may be null.
///
/// # Safety
/// `base` must be valid for `pixels * base_channels` `f32`, `fg` and `out` for `pixels * 3` `f32`,
/// and `shield` (if non-null) for `pixels` `f32`. `out` must not overlap `base` or `fg`.
#[no_mangle]
pub unsafe extern "C" fn mt_face_blend_frame_f32(
    base: *const f32,
    fg: *const f32,
    shield: *const f32,
    out: *mut f32,
    pixels: usize,
    base_channels: usize,
    weight: f32,
) -> i32 {
    catch_i32(|| {
        if pixels == 0 {
            return 0;
        }
        if (base_channels != 3 && base_channels != 4)
            || base.is_null()
            || fg.is_null()
            || out.is_null()
        {
            return -1;
        }
        let (Some(base_len), Some(rgb_len)) =
            (pixels.checked_mul(base_channels), pixels.checked_mul(3))
        else {
            return -1;
        };
        let b = slice::from_raw_parts(base, base_len);
        let f = slice::from_raw_parts(fg, rgb_len);
        let o = slice::from_raw_parts_mut(out, rgb_len);
        let sh = if shield.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(shield, pixels))
        };
        let use_simd = has_avx2_fma();

        let process = |bp: &[f32], fp: &[f32], shp: Option<&[f32]>, op: &mut [f32]| {
            if let Some(mask) = shp {
                for (p, &sv) in mask.iter().enumerate() {
                    let sb = p * base_channels;
                    let sf = p * 3;
                    let clamped = if sv.is_nan() { 0.0 } else { sv.clamp(0.0, 1.0) };
                    let a = weight * (1.0f32 - clamped);
                    if a == 0.0 {
                        op[sf] = bp[sb];
                        op[sf + 1] = bp[sb + 1];
                        op[sf + 2] = bp[sb + 2];
                    } else {
                        op[sf] = bp[sb] + (fp[sf] - bp[sb]) * a;
                        op[sf + 1] = bp[sb + 1] + (fp[sf + 1] - bp[sb + 1]) * a;
                        op[sf + 2] = bp[sb + 2] + (fp[sf + 2] - bp[sb + 2]) * a;
                    }
                }
            } else if base_channels == 3 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if use_simd {
                    unsafe { face_blend_uniform_avx2(bp, fp, op, weight) };
                    return;
                }
                let _ = use_simd;
                for ((dst, &bv), &fv) in op.iter_mut().zip(bp.iter()).zip(fp.iter()) {
                    *dst = bv + (fv - bv) * weight;
                }
            } else {
                let n_pix = fp.len() / 3;
                for p in 0..n_pix {
                    let sb = p * 4;
                    let sf = p * 3;
                    op[sf] = bp[sb] + (fp[sf] - bp[sb]) * weight;
                    op[sf + 1] = bp[sb + 1] + (fp[sf + 1] - bp[sb + 1]) * weight;
                    op[sf + 2] = bp[sb + 2] + (fp[sf + 2] - bp[sb + 2]) * weight;
                }
            }
        };

        let n_threads = worker_count(rgb_len);
        if n_threads == 1 {
            process(b, f, sh, o);
            return 0;
        }
        let pix_per = (pixels.div_ceil(n_threads) + 7) & !7;
        thread::scope(|scope| {
            for (idx, ((bp, fp), op)) in b
                .chunks(pix_per * base_channels)
                .zip(f.chunks(pix_per * 3))
                .zip(o.chunks_mut(pix_per * 3))
                .enumerate()
            {
                let shp = sh.map(|s| {
                    let start = idx * pix_per;
                    &s[start..(start + pix_per).min(pixels)]
                });
                scope.spawn(move || process(bp, fp, shp, op));
            }
        });
        0
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn draw_face_ellipse_row_avx2(
    row: &mut [f32],
    x_start: f32,
    cx: f32,
    inv_rx: f32,
    dy2: f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let cw = row.len();
    let v_cx = _mm256_set1_ps(cx);
    let v_inv_rx = _mm256_set1_ps(inv_rx);
    let v_one_minus_dy2 = _mm256_set1_ps(1.0 - dy2);
    let v_four = _mm256_set1_ps(4.0);
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_step = _mm256_set1_ps(8.0);
    let mut v_x = _mm256_setr_ps(
        x_start,
        x_start + 1.0,
        x_start + 2.0,
        x_start + 3.0,
        x_start + 4.0,
        x_start + 5.0,
        x_start + 6.0,
        x_start + 7.0,
    );
    let mut x = 0usize;
    let simd_end = cw & !7;
    while x < simd_end {
        let dx = _mm256_mul_ps(_mm256_sub_ps(v_x, v_cx), v_inv_rx);
        let val = _mm256_mul_ps(_mm256_fnmadd_ps(dx, dx, v_one_minus_dy2), v_four);
        let clamped = _mm256_min_ps(_mm256_max_ps(val, v_zero), v_one);
        _mm256_storeu_ps(row.as_mut_ptr().add(x), clamped);
        v_x = _mm256_add_ps(v_x, v_step);
        x += 8;
    }
    while x < cw {
        let dx = (x_start + x as f32 - cx) * inv_rx;
        row[x] = ((1.0 - dy2 - dx * dx) * 4.0).clamp(0.0, 1.0);
        x += 1;
    }
}

/// AVX2+FMA fused face ellipse rasterizer for `face_detection.draw_face`.
/// Writes `clamp((1 - ((y - cy)/ry)^2 - ((x - cx)/rx)^2) * 4, 0, 1)` into the ROI `[y0..y1, x0..x1]`
/// of a contiguous `[h, w]` float32 mask. If `protect` is non-null and no pixel in the ROI has
/// `mask > 0.02 && protect < 1.0`, zeros the ROI and writes `0` to `out_visible`; else writes `1`.
///
/// # Safety
/// `mask` must be valid for `h * w` writable `f32`, `protect` (if non-null) for `h * w` readable `f32`,
/// and `out_visible` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn mt_draw_face_ellipse_f32(
    mask: *mut f32,
    protect: *const f32,
    h: usize,
    w: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    out_visible: *mut u8,
) -> i32 {
    catch_i32(|| {
        if mask.is_null() || out_visible.is_null() || h == 0 || w == 0 || rx <= 0.0 || ry <= 0.0 {
            return -1;
        }
        let Some(total) = h.checked_mul(w) else {
            return -1;
        };
        let m = slice::from_raw_parts_mut(mask, total);
        let p = if protect.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(protect, total))
        };
        let x0 = ((cx - rx) as isize).max(0) as usize;
        let y0 = ((cy - ry) as isize).max(0) as usize;
        let x1 = ((cx + rx).ceil() as isize).clamp(0, w as isize) as usize;
        let y1 = ((cy + ry).ceil() as isize).clamp(0, h as isize) as usize;
        if x0 >= x1 || y0 >= y1 {
            *out_visible = if p.is_some() { 0 } else { 1 };
            return 0;
        }
        let inv_rx = 1.0f32 / rx;
        let inv_ry = 1.0f32 / ry;
        let use_simd = has_avx2_fma();
        let mut visible = p.is_none();
        for y in y0..y1 {
            let dy = (y as f32 - cy) * inv_ry;
            let dy2 = dy * dy;
            let row = &mut m[y * w + x0..y * w + x1];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if use_simd {
                unsafe { draw_face_ellipse_row_avx2(row, x0 as f32, cx, inv_rx, dy2) };
            } else {
                for (k, slot) in row.iter_mut().enumerate() {
                    let dx = ((x0 + k) as f32 - cx) * inv_rx;
                    *slot = ((1.0 - dy2 - dx * dx) * 4.0).clamp(0.0, 1.0);
                }
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            for (k, slot) in row.iter_mut().enumerate() {
                let dx = ((x0 + k) as f32 - cx) * inv_rx;
                *slot = ((1.0 - dy2 - dx * dx) * 4.0).clamp(0.0, 1.0);
            }
            if let Some(prot) = p {
                if !visible {
                    let prow = &prot[y * w + x0..y * w + x1];
                    for (&mv, &pv) in row.iter().zip(prow.iter()) {
                        if mv > 0.02 && pv < 1.0 {
                            visible = true;
                            break;
                        }
                    }
                }
            }
        }
        if !visible {
            for y in y0..y1 {
                m[y * w + x0..y * w + x1].fill(0.0);
            }
        }
        *out_visible = u8::from(visible);
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_normals_and_edges() {
        let vals = [0.0f32, -0.0, 1.0, -1.0, 0.5, 0.123_45, 1e-5, -0.99, 65504.0];
        for v in vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (back - v).abs() <= v.abs().max(1.0) * 1e-3,
                "v={v} back={back}"
            );
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn despike_and_one_euro_remove_spike() {
        let src = [1.0, 1.0, 100.0, 1.0, 1.0];
        let mut dst = [0.0; 5];
        assert_eq!(
            unsafe { mt_despike_1d(src.as_ptr(), dst.as_mut_ptr(), 5) },
            0
        );
        assert_eq!(dst, [1.0, 1.0, 1.0, 1.0, 1.0]);

        let mut smoothed = [0.0; 5];
        assert_eq!(
            unsafe {
                mt_one_euro_bidir(
                    src.as_ptr(),
                    smoothed.as_mut_ptr(),
                    5,
                    1.0 / 9.0,
                    0.04,
                    1.0,
                    1,
                )
            },
            0
        );
        for v in smoothed {
            assert!((v - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn nms_keeps_best_non_overlapping() {
        let boxes = [
            10.0, 10.0, 50.0, 50.0, 11.0, 11.0, 51.0, 51.0, 100.0, 100.0, 140.0, 140.0,
        ];
        let confs = [0.9, 0.8, 0.7];
        let mut out = [0usize; 3];
        let kept =
            unsafe { mt_nms_boxes(boxes.as_ptr(), confs.as_ptr(), 3, 0.5, out.as_mut_ptr()) };
        assert_eq!(&out[..kept], &[0, 2]);
    }

    #[test]
    fn detection_weights_causal() {
        let det = [1u8, 1, 0, 1, 1, 1];
        let mut w = [0.0; 6];
        assert_eq!(
            unsafe { mt_detection_weights(det.as_ptr(), 6, 3, 1, w.as_mut_ptr()) },
            0
        );
        assert_eq!(w[0], 1.0);
        assert_eq!(w[1], 1.0);
        assert_eq!(w[2], 0.0);
        assert!(w[3] < w[4]);
        assert!((w[5] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn residual_f32_to_f16_parallel_and_serial() {
        let n = PAR_THRESHOLD + 17;
        let mut clean = vec![f32_to_f16(0.4); n];
        let refined = vec![0.65f32; n];
        assert_eq!(
            unsafe { mt_residual_f32_to_f16(clean.as_mut_ptr(), refined.as_ptr(), n) },
            0
        );
        let first = f16_to_f32(clean[0]);
        let last = f16_to_f32(clean[n - 1]);
        assert!((first - 0.25).abs() < 1e-3);
        assert!((last - 0.25).abs() < 1e-3);
    }

    #[test]
    fn dedup_and_detail_and_corr() {
        // C=1, T=3, spatial=4: frame 0 and 1 identical, frame 2 different.
        let data = [
            1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
        ];
        let mut out = [0usize; 3];
        let kept = unsafe { mt_dedup_frames_f32(data.as_ptr(), 1, 3, 4, 0.02, out.as_mut_ptr()) };
        assert_eq!(&out[..kept], &[0, 2]);

        let data16: Vec<u16> = data.iter().map(|&v| f32_to_f16(v)).collect();
        let kept16 =
            unsafe { mt_dedup_frames_f16(data16.as_ptr(), 1, 3, 4, 0.02, out.as_mut_ptr()) };
        assert_eq!(&out[..kept16], &[0, 2]);

        let plane = [0.0f32, 1.0, 0.0, 1.0];
        let mut score = 0.0;
        assert_eq!(
            unsafe { mt_latent_detail_score_f32(plane.as_ptr(), 1, 2, 2, &mut score) },
            0
        );
        assert!((score - 1.0).abs() < 1e-6);

        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [2.0f32, 4.0, 6.0, 8.0];
        let mut corr = 0.0;
        assert_eq!(
            unsafe { mt_pearson_corr_f32(a.as_ptr(), b.as_ptr(), 4, &mut corr) },
            0
        );
        assert!((corr - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ellipse_mask_fractional_edges() {
        let rects = [10.3f64, 12.7, 20.4, 24.2];
        let mut mask = vec![0.0f32; 64 * 64];
        assert_eq!(
            unsafe {
                mt_rasterize_ellipses_mask(rects.as_ptr(), 1, 64, 64, 0.0, 0.0, mask.as_mut_ptr())
            },
            0
        );
        assert!(mask.iter().any(|&v| v > 0.0 && v < 1.0));
        assert!(mask[24 * 64 + 20] > 0.9);
        assert!(mask[0] < 0.01);
    }

    #[test]
    fn u8_f32_and_color_tone_kernels() {
        let raw = [0u8, 128, 255, 64, 32, 200, 10, 250, 99];
        let mut floats = [0.0f32; 9];
        assert_eq!(
            unsafe { mt_u8_to_f32_norm(raw.as_ptr(), floats.as_mut_ptr(), 9) },
            0
        );
        assert!((floats[2] - 1.0).abs() < 1e-6);
        assert!((floats[1] - 128.0 / 255.0).abs() < 1e-6);

        let mut back = [0u8; 9];
        assert_eq!(
            unsafe { mt_f32_to_u8_round(floats.as_ptr(), back.as_mut_ptr(), 9) },
            0
        );
        assert_eq!(back, raw);

        let src = [0.5f32, 0.25, 0.75, 0.1, 0.2, 0.3];
        let mut dst = [0.0f32; 6];
        let gains = [1.0f32, 2.0, 0.5];
        let biases = [0.1f32, 0.0, 0.0];
        assert_eq!(
            unsafe {
                mt_rgb_affine_clamp_f32(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    1,
                    2,
                    3,
                    gains.as_ptr(),
                    biases.as_ptr(),
                )
            },
            0
        );
        assert!((dst[0] - 0.6).abs() < 1e-6);
        assert!((dst[1] - 0.5).abs() < 1e-6);
        assert!((dst[2] - 0.375).abs() < 1e-6);

        let mut toned = [0.0f32; 6];
        assert_eq!(
            unsafe {
                mt_h3_soft_tone_f32(
                    src.as_ptr(),
                    toned.as_mut_ptr(),
                    2,
                    3,
                    0.2,
                    0.09,
                    0.84,
                    1.05,
                )
            },
            0
        );
        assert!(toned
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }

    #[test]
    fn rgb_to_bgr_gray_and_voronoi_avx2_kernels() {
        // Test >32 floats to exercise the AVX2 32-lane path in mt_f32_to_u8_round.
        let vals: Vec<f32> = (0..67).map(|i| (i as f32) / 66.0).collect();
        let mut u8s = vec![0u8; 67];
        assert_eq!(
            unsafe { mt_f32_to_u8_round(vals.as_ptr(), u8s.as_mut_ptr(), vals.len()) },
            0
        );
        for (i, &v) in vals.iter().enumerate() {
            let expected = (v * 255.0).round() as u8;
            assert!(
                (u8s[i] as i32 - expected as i32).abs() <= 1,
                "idx={i} got={} exp={expected}",
                u8s[i]
            );
        }

        // RGB -> BGR and Gray.
        let rgb = [1.0f32, 0.5, 0.0, 0.0, 1.0, 0.25];
        let mut bgr = [0u8; 6];
        assert_eq!(
            unsafe { mt_rgb_f32_to_bgr_u8(rgb.as_ptr(), bgr.as_mut_ptr(), 2, 3) },
            0
        );
        assert_eq!(bgr, [0, 128, 255, 64, 255, 0]);

        let mut gray = [0u8; 2];
        assert_eq!(
            unsafe { mt_rgb_f32_to_gray_u8(rgb.as_ptr(), gray.as_mut_ptr(), 2, 3) },
            0
        );
        assert_eq!(gray[0], ((0.299f32 + 0.587 * 0.5) * 255.0).round() as u8);
        assert_eq!(gray[1], ((0.587f32 + 0.114 * 0.25) * 255.0).round() as u8);

        // Voronoi signed-pixel-distance kernel: large [20..180] vs small [190..220].
        let boxes = [
            20.0f32, 20.0, 180.0, 180.0, // track 0, frame 0
            190.0, 85.0, 220.0, 115.0, // track 1, frame 0
        ];
        let active = [1u8, 1u8];
        let rw = 256usize;
        let rh = 200usize;
        let mut out = vec![0.0f32; 2 * rw * rh];
        assert_eq!(
            unsafe {
                mt_voronoi_track_weights_f32(
                    boxes.as_ptr(),
                    active.as_ptr(),
                    2,
                    1,
                    0,
                    0,
                    rw,
                    rh,
                    6.0,
                    out.as_mut_ptr(),
                )
            },
            0
        );
        let plane = rw * rh;
        // Center of track 0 -> 1.0 for track 0, 0.0 for track 1.
        assert!(out[100 * rw + 100] > 0.99);
        assert!(out[plane + 100 * rw + 100] < 0.01);
        // Far right of small track 1 (x=230, y=100) -> belongs to track 1 (no wrap-around).
        assert!(out[plane + 100 * rw + 230] > 0.99);
        assert!(out[100 * rw + 230] < 0.01);
    }

    #[test]
    fn trunc_face_blend_and_draw_ellipse_kernels() {
        // Test mt_f32_to_u8_trunc (>32 elements to exercise AVX2 path).
        let vals: Vec<f32> = (0..67).map(|i| (i as f32) / 66.0).collect();
        let mut trunc = vec![0u8; 67];
        assert_eq!(
            unsafe { mt_f32_to_u8_trunc(vals.as_ptr(), trunc.as_mut_ptr(), vals.len()) },
            0
        );
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(trunc[i], (v.clamp(0.0, 1.0) * 255.0) as u8);
        }

        // Test mt_face_blend_frame_f32 (uniform + shield).
        let base = [0.2f32; 36];
        let fg = [0.8f32; 36];
        let mut out = vec![0.0f32; 36];
        assert_eq!(
            unsafe {
                mt_face_blend_frame_f32(
                    base.as_ptr(),
                    fg.as_ptr(),
                    std::ptr::null(),
                    out.as_mut_ptr(),
                    12,
                    3,
                    0.5,
                )
            },
            0
        );
        for &v in &out {
            assert!((v - 0.5).abs() < 1e-6);
        }

        let shield = [
            1.0f32, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(
            unsafe {
                mt_face_blend_frame_f32(
                    base.as_ptr(),
                    fg.as_ptr(),
                    shield.as_ptr(),
                    out.as_mut_ptr(),
                    12,
                    3,
                    1.0,
                )
            },
            0
        );
        assert!((out[0] - 0.2).abs() < 1e-6); // fully shielded
        assert!((out[3] - 0.8).abs() < 1e-6); // unshielded
        assert!((out[6] - 0.5).abs() < 1e-6); // half shielded

        // Test mt_draw_face_ellipse_f32.
        let mut mask = vec![0.0f32; 64 * 64];
        let mut vis = 0u8;
        assert_eq!(
            unsafe {
                mt_draw_face_ellipse_f32(
                    mask.as_mut_ptr(),
                    std::ptr::null(),
                    64,
                    64,
                    32.0,
                    32.0,
                    12.0,
                    14.0,
                    &mut vis,
                )
            },
            0
        );
        assert_eq!(vis, 1);
        assert!((mask[32 * 64 + 32] - 1.0).abs() < 1e-6);
        assert_eq!(mask[0], 0.0);

        // Fully protected -> zeroed and vis == 0.
        let protect = vec![1.0f32; 64 * 64];
        assert_eq!(
            unsafe {
                mt_draw_face_ellipse_f32(
                    mask.as_mut_ptr(),
                    protect.as_ptr(),
                    64,
                    64,
                    32.0,
                    32.0,
                    12.0,
                    14.0,
                    &mut vis,
                )
            },
            0
        );
        assert_eq!(vis, 0);
        assert!(mask.iter().all(|&v| v == 0.0));
    }
}
