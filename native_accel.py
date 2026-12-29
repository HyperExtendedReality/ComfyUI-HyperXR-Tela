"""Optional ctypes bridge to the pure-Rust `mie_tela_native` CPU kernels.

Falls back cleanly to pure Python/PyTorch whenever the compiled shared library is absent.
"""

import ctypes as c
import logging
import os
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

_LIB = None
_TRIED = False


def _candidate_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parent / "native"
    names = ("mie_tela_native.dll",) if os.name == "nt" else ("libmie_tela_native.so", "libmie_tela_native.dylib")
    return tuple(root / "target" / "release" / name for name in names) + tuple(root / name for name in names)


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            lib = c.CDLL(str(path))
            lib.mt_despike_1d.argtypes = [c.POINTER(c.c_double), c.POINTER(c.c_double), c.c_size_t]
            lib.mt_despike_1d.restype = c.c_int

            lib.mt_one_euro_bidir.argtypes = [
                c.POINTER(c.c_double), c.POINTER(c.c_double), c.c_size_t,
                c.c_double, c.c_double, c.c_double, c.c_uint8,
            ]
            lib.mt_one_euro_bidir.restype = c.c_int

            lib.mt_nms_boxes.argtypes = [
                c.POINTER(c.c_double), c.POINTER(c.c_double), c.c_size_t,
                c.c_double, c.POINTER(c.c_size_t),
            ]
            lib.mt_nms_boxes.restype = c.c_size_t

            lib.mt_detection_weights.argtypes = [
                c.POINTER(c.c_uint8), c.c_size_t, c.c_size_t, c.c_uint8, c.POINTER(c.c_double),
            ]
            lib.mt_detection_weights.restype = c.c_int

            lib.mt_residual_f32_to_f16.argtypes = [c.POINTER(c.c_uint16), c.POINTER(c.c_float), c.c_size_t]
            lib.mt_residual_f32_to_f16.restype = c.c_int

            lib.mt_residual_f16_to_f16.argtypes = [c.POINTER(c.c_uint16), c.POINTER(c.c_uint16), c.c_size_t]
            lib.mt_residual_f16_to_f16.restype = c.c_int

            lib.mt_rasterize_ellipses_mask.argtypes = [
                c.POINTER(c.c_double), c.c_size_t, c.c_size_t, c.c_size_t,
                c.c_double, c.c_double, c.POINTER(c.c_float),
            ]
            lib.mt_rasterize_ellipses_mask.restype = c.c_int

            lib.mt_dedup_frames_f32.argtypes = [
                c.POINTER(c.c_float), c.c_size_t, c.c_size_t, c.c_size_t,
                c.c_double, c.POINTER(c.c_size_t),
            ]
            lib.mt_dedup_frames_f32.restype = c.c_size_t

            lib.mt_dedup_frames_f16.argtypes = [
                c.POINTER(c.c_uint16), c.c_size_t, c.c_size_t, c.c_size_t,
                c.c_double, c.POINTER(c.c_size_t),
            ]
            lib.mt_dedup_frames_f16.restype = c.c_size_t

            lib.mt_latent_detail_score_f32.argtypes = [
                c.POINTER(c.c_float), c.c_size_t, c.c_size_t, c.c_size_t, c.POINTER(c.c_double),
            ]
            lib.mt_latent_detail_score_f32.restype = c.c_int

            lib.mt_pearson_corr_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float), c.c_size_t, c.POINTER(c.c_double),
            ]
            lib.mt_pearson_corr_f32.restype = c.c_int

            lib.mt_weaken_blend_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float), c.POINTER(c.c_float),
                c.c_size_t, c.c_float,
            ]
            lib.mt_weaken_blend_f32.restype = c.c_int

            lib.mt_u8_to_f32_norm.argtypes = [c.POINTER(c.c_uint8), c.POINTER(c.c_float), c.c_size_t]
            lib.mt_u8_to_f32_norm.restype = c.c_int

            lib.mt_f32_to_u8_round.argtypes = [c.POINTER(c.c_float), c.POINTER(c.c_uint8), c.c_size_t]
            lib.mt_f32_to_u8_round.restype = c.c_int

            lib.mt_f32_to_u8_trunc.argtypes = [c.POINTER(c.c_float), c.POINTER(c.c_uint8), c.c_size_t]
            lib.mt_f32_to_u8_trunc.restype = c.c_int

            lib.mt_face_blend_frame_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float), c.POINTER(c.c_float),
                c.POINTER(c.c_float), c.c_size_t, c.c_size_t, c.c_float,
            ]
            lib.mt_face_blend_frame_f32.restype = c.c_int

            lib.mt_draw_face_ellipse_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float),
                c.c_size_t, c.c_size_t,
                c.c_float, c.c_float, c.c_float, c.c_float,
                c.POINTER(c.c_uint8),
            ]
            lib.mt_draw_face_ellipse_f32.restype = c.c_int

            lib.mt_rgb_f32_to_bgr_u8.argtypes = [c.POINTER(c.c_float), c.POINTER(c.c_uint8), c.c_size_t, c.c_size_t]
            lib.mt_rgb_f32_to_bgr_u8.restype = c.c_int

            lib.mt_rgb_f32_to_gray_u8.argtypes = [c.POINTER(c.c_float), c.POINTER(c.c_uint8), c.c_size_t, c.c_size_t]
            lib.mt_rgb_f32_to_gray_u8.restype = c.c_int

            lib.mt_voronoi_track_weights_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_uint8),
                c.c_size_t, c.c_size_t, c.c_int32, c.c_int32, c.c_size_t, c.c_size_t,
                c.c_float, c.POINTER(c.c_float),
            ]
            lib.mt_voronoi_track_weights_f32.restype = c.c_int

            lib.mt_rgb_affine_clamp_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float),
                c.c_size_t, c.c_size_t, c.c_size_t,
                c.POINTER(c.c_float), c.POINTER(c.c_float),
            ]
            lib.mt_rgb_affine_clamp_f32.restype = c.c_int

            lib.mt_h3_soft_tone_f32.argtypes = [
                c.POINTER(c.c_float), c.POINTER(c.c_float),
                c.c_size_t, c.c_size_t, c.c_float, c.c_float, c.c_float, c.c_float,
            ]
            lib.mt_h3_soft_tone_f32.restype = c.c_int

            _LIB = lib
            logger.debug("[Mie-Tela] Loaded Rust acceleration library: %s", path)
            return lib
        except OSError as exc:
            logger.debug("[Mie-Tela] Could not load %s: %s", path, exc)
    return None


def is_available() -> bool:
    return _load() is not None


def despike_1d(vals: np.ndarray) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    src = np.ascontiguousarray(vals, dtype=np.float64)
    dst = np.empty_like(src)
    rc = lib.mt_despike_1d(
        src.ctypes.data_as(c.POINTER(c.c_double)),
        dst.ctypes.data_as(c.POINTER(c.c_double)),
        src.size,
    )
    return dst if rc == 0 else None


def one_euro_bidir(vals: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float = 1.0,
                   *, despike: bool = False) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    src = np.ascontiguousarray(vals, dtype=np.float64)
    dst = np.empty_like(src)
    rc = lib.mt_one_euro_bidir(
        src.ctypes.data_as(c.POINTER(c.c_double)),
        dst.ctypes.data_as(c.POINTER(c.c_double)),
        src.size, float(min_cutoff), float(beta), float(d_cutoff), 1 if despike else 0,
    )
    return dst if rc == 0 else None


def nms_boxes(boxes: list, confs: list, iou_threshold: float = 0.5) -> tuple[list, list] | None:
    lib = _load()
    if lib is None:
        return None
    n = len(boxes)
    b = np.ascontiguousarray(boxes, dtype=np.float64).reshape(n, 4)
    cf = np.ascontiguousarray(confs, dtype=np.float64)
    out_idx = np.empty(n, dtype=np.uintp)
    kept = lib.mt_nms_boxes(
        b.ctypes.data_as(c.POINTER(c.c_double)),
        cf.ctypes.data_as(c.POINTER(c.c_double)),
        n, float(iou_threshold),
        out_idx.ctypes.data_as(c.POINTER(c.c_size_t)),
    )
    indices = out_idx[:kept].tolist()
    return [boxes[i] for i in indices], [confs[i] for i in indices]


def detection_weights(detected: list[bool], fade: int = 4, *, causal: bool = True) -> list[float] | None:
    lib = _load()
    if lib is None:
        return None
    n = len(detected)
    det = np.ascontiguousarray(detected, dtype=np.uint8)
    out = np.empty(n, dtype=np.float64)
    rc = lib.mt_detection_weights(
        det.ctypes.data_as(c.POINTER(c.c_uint8)), n, max(0, int(fade)), 1 if causal else 0,
        out.ctypes.data_as(c.POINTER(c.c_double)),
    )
    return out.tolist() if rc == 0 else None


def _non_overlapping(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a1 <= b0 or b1 <= a0


def residual_inplace_f16(clean_f16: torch.Tensor, refined: torch.Tensor) -> bool:
    """Compute `clean_f16 = f16(refined - f32(clean_f16))` in place on CPU with zero extra allocation."""
    lib = _load()
    if lib is None:
        return False
    if (clean_f16.device.type != "cpu" or clean_f16.dtype != torch.float16 or not clean_f16.is_contiguous()
            or refined.device.type != "cpu" or not refined.is_contiguous()
            or clean_f16.numel() != refined.numel() or not _non_overlapping(clean_f16, refined)):
        return False
    count = clean_f16.numel()
    c_ptr = c.cast(clean_f16.data_ptr(), c.POINTER(c.c_uint16))
    if refined.dtype == torch.float32:
        r_ptr = c.cast(refined.data_ptr(), c.POINTER(c.c_float))
        return lib.mt_residual_f32_to_f16(c_ptr, r_ptr, count) == 0
    if refined.dtype == torch.float16:
        r_ptr = c.cast(refined.data_ptr(), c.POINTER(c.c_uint16))
        return lib.mt_residual_f16_to_f16(c_ptr, r_ptr, count) == 0
    return False


def rasterize_ellipses_mask(ch: int, cw: int, face_rects, dilation: float, grow_percent: float) -> torch.Tensor | None:
    lib = _load()
    if lib is None:
        return None
    n = len(face_rects)
    rects = np.ascontiguousarray(face_rects, dtype=np.float64).reshape(n, 4)
    out = torch.empty((n, ch, cw), dtype=torch.float32, device="cpu")
    rc = lib.mt_rasterize_ellipses_mask(
        rects.ctypes.data_as(c.POINTER(c.c_double)), n, ch, cw,
        float(dilation), float(grow_percent),
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
    )
    return out if rc == 0 else None


def dedup_frames(z: torch.Tensor, threshold: float = 0.02) -> list[int] | None:
    lib = _load()
    if lib is None or z.device.type != "cpu" or not z.is_contiguous() or z.ndim != 5 or z.shape[0] != 1:
        return None
    _, channels, t, h, w = z.shape
    spatial = h * w
    out_idx = np.empty(t, dtype=np.uintp)
    if z.dtype == torch.float32:
        kept = lib.mt_dedup_frames_f32(
            c.cast(z.data_ptr(), c.POINTER(c.c_float)), channels, t, spatial, float(threshold),
            out_idx.ctypes.data_as(c.POINTER(c.c_size_t)),
        )
        return out_idx[:kept].tolist()
    if z.dtype == torch.float16:
        kept = lib.mt_dedup_frames_f16(
            c.cast(z.data_ptr(), c.POINTER(c.c_uint16)), channels, t, spatial, float(threshold),
            out_idx.ctypes.data_as(c.POINTER(c.c_size_t)),
        )
        return out_idx[:kept].tolist()
    return None


def latent_detail_score(z: torch.Tensor) -> float | None:
    lib = _load()
    if (lib is None or z.device.type != "cpu" or z.dtype != torch.float32
            or not z.is_contiguous() or z.ndim != 5 or z.shape[0] != 1):
        return None
    _, channels, t, h, w = z.shape
    if t != 1:
        return None
    out = c.c_double(0.0)
    rc = lib.mt_latent_detail_score_f32(
        c.cast(z.data_ptr(), c.POINTER(c.c_float)), channels, h, w, c.byref(out),
    )
    return float(out.value) if rc == 0 else None


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float | None:
    lib = _load()
    if (lib is None or a.device.type != "cpu" or b.device.type != "cpu"
            or a.dtype != torch.float32 or b.dtype != torch.float32
            or not a.is_contiguous() or not b.is_contiguous() or a.numel() != b.numel()):
        return None
    out = c.c_double(0.0)
    rc = lib.mt_pearson_corr_f32(
        c.cast(a.data_ptr(), c.POINTER(c.c_float)),
        c.cast(b.data_ptr(), c.POINTER(c.c_float)),
        a.numel(), c.byref(out),
    )
    return float(out.value) if rc == 0 else None


def weaken_blend(src: torch.Tensor, blurred: torch.Tensor, strength: float) -> torch.Tensor | None:
    lib = _load()
    if (lib is None or src.device.type != "cpu" or blurred.device.type != "cpu"
            or src.dtype != torch.float32 or blurred.dtype != torch.float32
            or not src.is_contiguous() or not blurred.is_contiguous()
            or src.numel() != blurred.numel()):
        return None
    out = torch.empty_like(src)
    rc = lib.mt_weaken_blend_f32(
        c.cast(src.data_ptr(), c.POINTER(c.c_float)),
        c.cast(blurred.data_ptr(), c.POINTER(c.c_float)),
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
        src.numel(), float(strength),
    )
    return out if rc == 0 else None


def u8_to_f32_norm(arr: np.ndarray, out: torch.Tensor | None = None) -> torch.Tensor | None:
    """Fused parallel AVX2 `uint8 -> float32 / 255.0` conversion into a new or pre-allocated CPU tensor."""
    lib = _load()
    if lib is None or arr.dtype != np.uint8:
        return None
    src = np.ascontiguousarray(arr)
    if out is None:
        dst = torch.empty(src.shape, dtype=torch.float32, device="cpu")
    else:
        if out.device.type != "cpu" or out.dtype != torch.float32 or not out.is_contiguous() or out.numel() != src.size:
            return None
        dst = out
    rc = lib.mt_u8_to_f32_norm(
        src.ctypes.data_as(c.POINTER(c.c_uint8)),
        c.cast(dst.data_ptr(), c.POINTER(c.c_float)),
        src.size,
    )
    return dst if rc == 0 else None


def f32_to_u8_round(tensor: torch.Tensor) -> np.ndarray | None:
    """Fused parallel `clamp(0, 1) * 255 -> round -> uint8` conversion on CPU."""
    lib = _load()
    if lib is None or tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not tensor.is_contiguous():
        return None
    dst = np.empty(tuple(tensor.shape), dtype=np.uint8)
    rc = lib.mt_f32_to_u8_round(
        c.cast(tensor.data_ptr(), c.POINTER(c.c_float)),
        dst.ctypes.data_as(c.POINTER(c.c_uint8)),
        dst.size,
    )
    return dst if rc == 0 else None


def f32_to_u8_trunc(tensor: torch.Tensor, out: np.ndarray | None = None) -> np.ndarray | None:
    """Fused parallel AVX2 `(clamp(0, 1) * 255).byte()` truncating conversion on CPU."""
    lib = _load()
    if lib is None or tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not tensor.is_contiguous():
        return None
    if out is None:
        dst = np.empty(tuple(tensor.shape), dtype=np.uint8)
    else:
        if out.dtype != np.uint8 or not out.flags["C_CONTIGUOUS"] or out.size != tensor.numel():
            return None
        dst = out
    rc = lib.mt_f32_to_u8_trunc(
        c.cast(tensor.data_ptr(), c.POINTER(c.c_float)),
        dst.ctypes.data_as(c.POINTER(c.c_uint8)),
        dst.size,
    )
    return dst if rc == 0 else None


def face_blend_frame_f32(
    base: torch.Tensor,
    fg: torch.Tensor,
    out: torch.Tensor,
    weight: float,
    shield: torch.Tensor | None = None,
) -> bool:
    """Fused parallel AVX2+FMA single-pass FaceBlend composite on CPU."""
    lib = _load()
    if (lib is None or base.device.type != "cpu" or fg.device.type != "cpu" or out.device.type != "cpu"
            or base.dtype != torch.float32 or fg.dtype != torch.float32 or out.dtype != torch.float32
            or not base.is_contiguous() or not fg.is_contiguous() or not out.is_contiguous()
            or base.ndim != 3 or fg.ndim != 3 or out.ndim != 3
            or base.shape[:2] != fg.shape[:2] or out.shape != fg.shape
            or base.shape[2] not in (3, 4) or fg.shape[2] != 3
            or not _non_overlapping(out, base) or not _non_overlapping(out, fg)):
        return False
    h, w, base_ch = base.shape
    sh_ptr = c.POINTER(c.c_float)()
    if shield is not None:
        if (shield.device.type != "cpu" or shield.dtype != torch.float32
                or not shield.is_contiguous() or shield.shape != (h, w)):
            return False
        sh_ptr = c.cast(shield.data_ptr(), c.POINTER(c.c_float))
    rc = lib.mt_face_blend_frame_f32(
        c.cast(base.data_ptr(), c.POINTER(c.c_float)),
        c.cast(fg.data_ptr(), c.POINTER(c.c_float)),
        sh_ptr,
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
        h * w, base_ch, float(weight),
    )
    return rc == 0


def draw_face_ellipse_f32(
    mask: torch.Tensor,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    protect: torch.Tensor | None = None,
) -> bool | None:
    """AVX2+FMA fused face ellipse rasterizer for `face_detection.draw_face` on CPU."""
    lib = _load()
    if (lib is None or mask.device.type != "cpu" or mask.dtype != torch.float32
            or not mask.is_contiguous() or mask.ndim != 2 or rx <= 0.0 or ry <= 0.0):
        return None
    h, w = mask.shape
    p_ptr = c.POINTER(c.c_float)()
    if protect is not None:
        if (protect.device.type != "cpu" or protect.dtype != torch.float32
                or not protect.is_contiguous() or protect.shape != (h, w)):
            return None
        p_ptr = c.cast(protect.data_ptr(), c.POINTER(c.c_float))
    vis = c.c_uint8(0)
    rc = lib.mt_draw_face_ellipse_f32(
        c.cast(mask.data_ptr(), c.POINTER(c.c_float)),
        p_ptr, h, w, float(cx), float(cy), float(rx), float(ry), c.byref(vis),
    )
    return bool(vis.value) if rc == 0 else None


def rgb_affine_clamp_f32(images: torch.Tensor, gains: torch.Tensor, biases: torch.Tensor) -> torch.Tensor | None:
    """Fused parallel per-frame RGB affine color match + clamp `[0, 1]` on CPU."""
    lib = _load()
    if (lib is None or images.device.type != "cpu" or images.dtype != torch.float32
            or not images.is_contiguous() or images.ndim != 4 or images.shape[-1] not in (3, 4)):
        return None
    frames, h, w, channels = images.shape
    g = gains.detach().to("cpu", dtype=torch.float32).contiguous()
    b = biases.detach().to("cpu", dtype=torch.float32).contiguous()
    if g.shape != (frames, 3) or b.shape != (frames, 3):
        return None
    out = torch.empty_like(images)
    rc = lib.mt_rgb_affine_clamp_f32(
        c.cast(images.data_ptr(), c.POINTER(c.c_float)),
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
        frames, h * w, channels,
        c.cast(g.data_ptr(), c.POINTER(c.c_float)),
        c.cast(b.data_ptr(), c.POINTER(c.c_float)),
    )
    return out if rc == 0 else None


def h3_soft_tone_f32(images: torch.Tensor, strength: float, exposure: float,
                     contrast: float, saturation: float) -> torch.Tensor | None:
    """Fused parallel Reinhard H3 soft tone curve + Rec.709 saturation + clamp `[0, 1]` on CPU."""
    lib = _load()
    if (lib is None or images.device.type != "cpu" or images.dtype != torch.float32
            or not images.is_contiguous() or images.ndim != 4 or images.shape[-1] not in (3, 4)):
        return None
    frames, h, w, channels = images.shape
    out = torch.empty_like(images)
    rc = lib.mt_h3_soft_tone_f32(
        c.cast(images.data_ptr(), c.POINTER(c.c_float)),
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
        frames * h * w, channels,
        float(strength), float(exposure), float(contrast), float(saturation),
    )
    return out if rc == 0 else None


def rgb_f32_to_bgr_u8(tensor: torch.Tensor) -> np.ndarray | None:
    """Fused parallel RGB float32 [0, 1] -> BGR uint8 conversion on CPU (supports 3 or 4 channels)."""
    lib = _load()
    if (lib is None or tensor.device.type != "cpu" or tensor.dtype != torch.float32
            or not tensor.is_contiguous() or tensor.ndim < 3 or tensor.shape[-1] not in (3, 4)):
        return None
    in_ch = int(tensor.shape[-1])
    out_shape = (*tensor.shape[:-1], 3)
    pixels = int(tensor.numel() // in_ch)
    dst = np.empty(out_shape, dtype=np.uint8)
    rc = lib.mt_rgb_f32_to_bgr_u8(
        c.cast(tensor.data_ptr(), c.POINTER(c.c_float)),
        dst.ctypes.data_as(c.POINTER(c.c_uint8)),
        pixels, in_ch,
    )
    return dst if rc == 0 else None


def rgb_f32_to_gray_u8(tensor: torch.Tensor) -> np.ndarray | None:
    """Fused parallel RGB float32 [0, 1] -> Rec.601 grayscale uint8 conversion on CPU."""
    lib = _load()
    if (lib is None or tensor.device.type != "cpu" or tensor.dtype != torch.float32
            or not tensor.is_contiguous() or tensor.ndim < 3 or tensor.shape[-1] not in (3, 4)):
        return None
    in_ch = int(tensor.shape[-1])
    out_shape = tuple(tensor.shape[:-1])
    pixels = int(tensor.numel() // in_ch)
    dst = np.empty(out_shape, dtype=np.uint8)
    rc = lib.mt_rgb_f32_to_gray_u8(
        c.cast(tensor.data_ptr(), c.POINTER(c.c_float)),
        dst.ctypes.data_as(c.POINTER(c.c_uint8)),
        pixels, in_ch,
    )
    return dst if rc == 0 else None


def voronoi_track_weights(
    face_boxes_per_track: list,
    rx0: int,
    ry0: int,
    rw: int,
    rh: int,
    transition_px: float = 6.0,
) -> list[torch.Tensor] | None:
    """Fused AVX2+FMA multi-threaded signed-pixel-distance Voronoi track weights on CPU."""
    lib = _load()
    n_tracks = len(face_boxes_per_track)
    n_frames = len(face_boxes_per_track[0]) if n_tracks else 0
    if lib is None or n_tracks == 0 or n_frames == 0 or rw <= 0 or rh <= 0:
        return None
    boxes_arr = np.zeros((n_tracks, n_frames, 4), dtype=np.float32)
    active_arr = np.zeros((n_tracks, n_frames), dtype=np.uint8)
    for ti, t_boxes in enumerate(face_boxes_per_track):
        for fi, b in enumerate(t_boxes):
            if b is not None:
                boxes_arr[ti, fi] = b
                active_arr[ti, fi] = 1
    out = torch.empty((n_tracks, n_frames, 1, rh, rw), dtype=torch.float32, device="cpu")
    rc = lib.mt_voronoi_track_weights_f32(
        boxes_arr.ctypes.data_as(c.POINTER(c.c_float)),
        active_arr.ctypes.data_as(c.POINTER(c.c_uint8)),
        n_tracks, n_frames, int(rx0), int(ry0), int(rw), int(rh),
        float(transition_px),
        c.cast(out.data_ptr(), c.POINTER(c.c_float)),
    )
    if rc != 0:
        return None
    return [out[ti] for ti in range(n_tracks)]
