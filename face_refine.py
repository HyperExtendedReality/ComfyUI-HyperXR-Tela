"""Base-model multi-face refinement pass for Mie-Tela H3 generations.

Detects every face across the decoded clip, groups detections into stable
per-face tracks, crops each tracked face to fill a normalized H3 canvas,
refines each crop using the base H3 model without image references (holding
audio fixed), cancels the Video VAE round-trip baseline for clean residual
transfer, and stitches every refined face back with feathered, colour-matched
blending.

Inspired by ComfyUI-H3-FaceRefine and ComfyUI-H3-FaceRefine-Plus.
"""

from functools import lru_cache
import logging
import math
import os

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy import model_management, utils

from . import native_accel
from .backend import release_comfy_dynamic_vram
from .nodes import VIDEO_VAE
from .refine_request import align_audio_latent, h3_audio_steps, sampling_profile, simple_refine_sigmas, video_geometry
from .residency import AUTOMATIC

logger = logging.getLogger(__name__)

_DETECTOR_CACHE: dict = {}
_IDENTITY_CACHE: dict = {}
_REFMOD_EMB_CACHE: dict = {}
_REFMOD_EMB_CACHE_MAX = 32
_GAUSSIAN_KERNEL_CACHE: dict = {}
_FEATHER_MASK_CACHE: dict = {}
_TEXT_COND_CACHE: dict = {}
_TEXT_COND_CACHE_MAX = 4
# Scratch VRAM for one chunk of detection, crop or stitch frames.
_WORK_BYTES = 1 << 30

DEFAULT_FACE_REFINE = {
    "enabled": False,
    "region": "face",
    "detector": "face_yolov8m.pt",
    "fallback_detector": "person_yolov8m-seg.pt",
    "detection_quality": "balanced",
    "confidence": 0.35,
    "padding": 2.5,
    "canvas_size": 768,
    "steps": 4,
    "denoise": 0.3,
    "auto_denoise": False,
    "smooth_window": 9,
    "paste_region": "face_ellipse",
    "mask_preset": "core_face",
    "mask_dilation": 16,
    "mask_grow_percent": 0.0,
    "feather": 6,
    "feather_percent": 0.0,
    "colour_match": 1.0,
    "blend_mode": "multiband",
    "blend": 1.0,
    "min_face_frames": 3,
    "max_faces": 0,
    "vae_roundtrip_cancel": True,
    "use_pipeline_refmods": False,
    "identity_match": True,
    "refmod_max_blocks": 2,
    "refmod_scale": 1.0,
    "refmod_max_tokens": 4096,
    "face_spectral": "inherit",
    "face_step_cache": "inherit",
}

# Fixed by Auto. Small reference sets keep full detail and only large ones shrink to the token cap.
AUTO_FACE_REFINE = {
    "detector": "auto",
    "fallback_detector": "auto",
    "refmod_max_blocks": 4,
    "refmod_scale": 1.0,
}

DEFAULT_BODY_REFINE = {
    **DEFAULT_FACE_REFINE,
    **AUTO_FACE_REFINE,
    "region": "body",
    "fallback_detector": "none",
    "canvas_size": 0,
    "denoise": 0.20,
    "padding": 1.15,
    "paste_region": "face_semantic",
    "mask_dilation": 8,
    "feather": 12,
    "blend_mode": "multiband",
}

DEFAULT_FACE_REFINE_V2 = {
    **DEFAULT_FACE_REFINE,
    **AUTO_FACE_REFINE,
    "two_stage": True,
    "coarse_canvas": 384,
    "coarse_steps": 3,
    "coarse_denoise": 0.20,
    "feature_canvas": 384,
    "feature_steps": 3,
    "feature_denoise": 0.20,
    "feature_padding": 1.5,
    "feature_mask_dilation": 6,
    "feature_feather": 10,
    "blend_mode": "multiband",
}


def detector_list() -> list[str]:
    """Return available YOLO face detectors from ComfyUI model folders."""
    names: list[str] = []
    for key in ("ultralytics_bbox", "ultralytics"):
        try:
            names.extend(folder_paths.get_filename_list(key))
        except Exception:
            pass
    if not names:
        base = getattr(folder_paths, "models_dir", "")
        if base:
            for sub in ("ultralytics/bbox", "ultralytics"):
                folder = os.path.join(base, *sub.split("/"))
                if os.path.isdir(folder):
                    for entry in sorted(os.listdir(folder)):
                        if entry.endswith((".pt", ".onnx")):
                            names.append(entry)
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    # Exclude non-face person/segmentation/body/hand/pose models from the face detector menu
    # whenever at least one face detector is present.
    def _is_non_face_model(name: str) -> bool:
        low = os.path.basename(name).lower()
        if "face" in low:
            return False
        return any(tok in low for tok in ("-seg", "person", "body", "hand", "pose"))

    face_only = [n for n in out if not _is_non_face_model(n)]
    if face_only:
        out = face_only
    if "face_yolov8m.pt" in out:
        out.remove("face_yolov8m.pt")
        out.insert(0, "face_yolov8m.pt")
    return out or ["face_yolov8m.pt"]


def _is_person_detector_model(detector, name: str = "") -> bool:
    """Return True if a YOLO detector is a person/body/COCO model rather than a dedicated face detector."""
    low = os.path.basename(str(name or "")).lower()
    if "face" in low:
        return False
    names = getattr(detector, "names", None)
    if isinstance(names, dict):
        vals = [str(v).lower() for v in names.values()]
        if any("face" in v or "head" in v for v in vals):
            return False
        if any(v == "person" for v in vals):
            return True
    elif isinstance(names, (list, tuple)):
        vals = [str(v).lower() for v in names]
        if any("face" in v or "head" in v for v in vals):
            return False
        if any(v == "person" for v in vals):
            return True
    return any(tok in low for tok in ("person", "-seg", "body"))


def fallback_detector_list() -> list[str]:
    """Return available YOLO person/segm fallback detectors (including yolo26*-seg.pt)."""
    names: list[str] = ["person_yolov8m-seg.pt", "none"]
    for key in ("ultralytics_segm", "ultralytics_bbox", "ultralytics"):
        try:
            names.extend(folder_paths.get_filename_list(key))
        except Exception:
            pass
    base = getattr(folder_paths, "models_dir", "")
    if base:
        for sub in ("ultralytics/segm", "ultralytics/bbox", "ultralytics"):
            folder = os.path.join(base, *sub.split("/"))
            if os.path.isdir(folder):
                for entry in sorted(os.listdir(folder)):
                    if entry.endswith((".pt", ".onnx")):
                        names.append(entry)
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _best_installed(names, wanted):
    """Largest installed file whose name matches. Larger YOLO variants detect more reliably."""
    found = []
    for name in names:
        lower = os.path.basename(name).lower()
        if not wanted(lower):
            continue
        for key in ("ultralytics_segm", "ultralytics_bbox", "ultralytics"):
            try:
                path = folder_paths.get_full_path(key, name)
            except Exception:
                path = None
            if path:
                break
        else:
            path = next((p for sub in ("ultralytics/bbox", "ultralytics", "ultralytics/segm")
                         if os.path.exists(p := os.path.join(getattr(folder_paths, "models_dir", "models"), *sub.split("/"), name))), None)
        if path:
            found.append((os.path.getsize(path), name))
    return max(found)[1] if found else None


def resolve_detector(name: str, kind: str) -> str:
    """Replace "auto" with the best installed detector for faces or people."""
    if name != "auto":
        return name
    if kind == "face":
        return _best_installed(detector_list(), lambda n: "face" in n) or "face_yolov8m.pt"
    # COCO segmentation models and person models use class 0 for people. Clothing models do not.
    return _best_installed(fallback_detector_list(), lambda n: "person" in n or (n.startswith("yolo") and "-seg" in n)) \
        or "person_yolov8m-seg.pt"


def load_detector(name: str):
    if name in _DETECTOR_CACHE:
        return _DETECTOR_CACHE[name]
    path = None
    for key in ("ultralytics_segm", "ultralytics_bbox", "ultralytics"):
        try:
            path = folder_paths.get_full_path(key, name)
        except Exception:
            path = None
        if path:
            break
    if path is None:
        base = getattr(folder_paths, "models_dir", "models")
        for sub in ("ultralytics/bbox", "ultralytics", "ultralytics/segm"):
            cand = os.path.join(base, *sub.split("/"), name)
            if os.path.exists(cand):
                path = cand
                break
    if path is None:
        raise FileNotFoundError(
            f"Detector '{name}' not found in models/ultralytics/bbox/ or registered ultralytics paths."
        )
    from ultralytics import YOLO

    model = YOLO(path)
    _DETECTOR_CACHE[name] = model
    return model


def _offload_module_to_cpu(obj) -> None:
    """Best-effort move a PyTorch module or ComfyUI VAE wrapper off CUDA to free VRAM."""
    if obj is None:
        return
    for attr in ("first_stage_model", "model", "vae"):
        sub = getattr(obj, attr, None)
        if sub is not None and hasattr(sub, "to"):
            try:
                sub.to("cpu")
            except Exception:
                pass
    if hasattr(obj, "to"):
        try:
            obj.to("cpu")
        except Exception:
            pass


def _unload_comfy_object(obj) -> None:
    """Release ComfyUI DynamicVRAM/VBAR pages and move a VAE/CLIP/patcher off CUDA before dropping refs."""
    if obj is None:
        return
    patcher = getattr(obj, "patcher", None)
    if patcher is not None:
        try:
            if callable(getattr(patcher, "partially_unload", None)):
                load_dev = getattr(patcher, "load_device", None)
                if load_dev is not None:
                    patcher.partially_unload(load_dev, 1e30)
        except Exception:
            pass
        try:
            inner = getattr(patcher, "model", None)
            vbars = getattr(inner, "dynamic_vbars", None)
            if isinstance(vbars, dict):
                for vbar in list(vbars.values()):
                    try:
                        if callable(getattr(vbar, "free_memory", None)):
                            vbar.free_memory(1 << 50)
                        if callable(getattr(vbar, "close", None)):
                            vbar.close()
                    except Exception:
                        pass
                vbars.clear()
        except Exception:
            pass
    _offload_module_to_cpu(obj)


def _release_detector_cache() -> None:
    """Release cached YOLO detectors and clear their predictor state."""
    for model in _DETECTOR_CACHE.values():
        try:
            pred = getattr(model, "predictor", None)
            if pred is not None:
                _offload_module_to_cpu(getattr(pred, "model", None))
                if hasattr(pred, "results"):
                    pred.results = None
                model.predictor = None
            _offload_module_to_cpu(model)
        except Exception:
            pass
    _DETECTOR_CACHE.clear()


def _release_identity_cache() -> None:
    """Release cached InsightFace analyzers and tear down ONNX Runtime sessions."""
    had_any = bool(_IDENTITY_CACHE)
    for app in _IDENTITY_CACHE.values():
        if app is None:
            continue
        try:
            models = getattr(app, "models", None)
            if isinstance(models, dict):
                for m in models.values():
                    if hasattr(m, "session"):
                        m.session = None
                models.clear()
            if hasattr(app, "det_model"):
                det = getattr(app, "det_model", None)
                if det is not None and hasattr(det, "session"):
                    det.session = None
                app.det_model = None
        except Exception:
            pass
    _IDENTITY_CACHE.clear()
    if had_any:
        import gc
        gc.collect()


def release_face_refine_vram() -> None:
    """Release cached YOLO detectors, InsightFace ONNX GPU sessions, DynamicVRAM cast buffers, and CUDA blocks."""
    _release_detector_cache()
    _release_identity_cache()
    release_comfy_dynamic_vram(model_management)
    import gc
    gc.collect()
    model_management.soft_empty_cache()
    if torch.cuda.is_available():
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _reserve_vram(device, frames: int, frame_bytes: int) -> int:
    """Pick a frame chunk that fits the work budget and make room for it (parks an idle Tela worker if needed)."""
    chunk = max(1, min(32, _WORK_BYTES // max(frame_bytes, 1), frames))
    model_management.free_memory(chunk * frame_bytes, device)
    return chunk


def _make_cut_detector(threshold: float = 3.0):
    """Optional PySceneDetect AdaptiveDetector riding along on the face-detection pass."""
    try:
        from scenedetect.detectors import AdaptiveDetector

        return AdaptiveDetector(adaptive_threshold=float(threshold))
    except Exception:
        return None


def _segments(n: int, cuts) -> list[tuple[int, int]]:
    marks = sorted({int(c) for c in (cuts or ()) if 0 < int(c) < n})
    bounds = [0] + marks + [n]
    return [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]


def _containment(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ab = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / max(min(aa, ab), 1e-6)


def _nms_boxes(boxes: list, confs: list, iou_threshold: float = 0.5, *, containment_threshold: float = 0.72):
    """Class-agnostic IoU + nested-containment NMS for deduplicating full-frame and tiled YOLO detections."""
    if len(boxes) <= 1:
        return boxes, confs
    native = native_accel.nms_boxes(boxes, confs, iou_threshold=iou_threshold)
    if native is not None:
        kept_b, kept_c = native
    else:
        order = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
        kept_b, kept_c = [], []
        for i in order:
            cand = boxes[i]
            if all(_iou(cand, prev) < iou_threshold for prev in kept_b):
                kept_b.append(cand)
                kept_c.append(confs[i])
    if containment_threshold > 0.0 and len(kept_b) > 1:
        out_b, out_c = [], []
        for cand, score in zip(kept_b, kept_c):
            if all(_containment(cand, prev) < containment_threshold for prev in out_b):
                out_b.append(cand)
                out_c.append(score)
        return out_b, out_c
    return kept_b, kept_c


def _yolo_half(detector, device) -> bool:
    """Use FP16 inference for PyTorch YOLO models on CUDA; avoid FP16 mismatch on FP32 ONNX models."""
    if torch.device(device).type != "cuda":
        return False
    ckpt = str(getattr(detector, "ckpt_path", None) or getattr(detector, "model_name", None) or "").lower()
    return not ckpt.endswith(".onnx")


@lru_cache(maxsize=1)
def _ultralytics_uses_quantize() -> bool:
    """Return True on Ultralytics releases where ``half`` is deprecated in favor of ``quantize``."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        return "quantize" in DEFAULT_CFG_DICT
    except Exception:
        return False


def _yolo_precision_kwargs(detector, device) -> dict:
    """Precision kwargs for ``detector.predict()`` without triggering Ultralytics' ``half`` deprecation warning."""
    use_half = _yolo_half(detector, device)
    if _ultralytics_uses_quantize():
        return {"quantize": 16 if use_half else None}
    return {"half": use_half}


def _yolo_imgsz_kwargs(detector, h: int, w: int, *, maximum: bool = False) -> dict:
    """Use higher YOLO inference resolution on >=960px frames for PyTorch models so tiny faces don't vanish."""
    ckpt = str(getattr(detector, "ckpt_path", None) or getattr(detector, "model_name", None) or "").lower()
    if ckpt.endswith(".onnx"):
        return {}
    longest = max(int(h), int(w))
    if maximum and longest >= 1280:
        return {"imgsz": 1280}
    if longest >= 960:
        return {"imgsz": 960}
    return {}


def _predict_tiled(detector, bgr_list, confidence: float, device, overlap: float = 0.2):
    """Run overlapping 2x2 tiled YOLO inference to catch small/distant faces."""
    tiled_out = [[] for _ in bgr_list]
    if not bgr_list:
        return tiled_out
    h, w = bgr_list[0].shape[:2]
    if min(h, w) < 256:
        return tiled_out
    tw = int(round(w * (0.5 + overlap * 0.5)))
    th = int(round(h * (0.5 + overlap * 0.5)))
    offsets = [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]
    prec = _yolo_precision_kwargs(detector, device)
    imgsz_kw = _yolo_imgsz_kwargs(detector, th, tw)
    for ox, oy in offsets:
        crops = [frame[oy : oy + th, ox : ox + tw] for frame in bgr_list]
        results = detector.predict(crops, conf=float(confidence), device=str(device), verbose=False, **prec, **imgsz_kw)
        for fi, result in enumerate(results):
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                for (x0, y0, x1, y1), score in zip(xyxy, scores):
                    if x1 > x0 and y1 > y0:
                        tiled_out[fi].append(((x0 + ox, y0 + oy, x1 + ox, y1 + oy), float(score)))
    return tiled_out


def detect_faces(
    images: torch.Tensor,
    detector,
    confidence: float = 0.35,
    progress=None,
    cuts_out=None,
    detection_quality: str = "balanced",
    classes=None,
):
    """Run YOLO detector on batches of frames. Returns per-frame list of (box_xyxy, conf).

    If ``cuts_out`` is a list, populates it with adaptive hard-cut frame indices using
    the BGR frames already converted for YOLO (zero extra decode).
    When ``detection_quality == "maximum"``, also runs 2x2 overlapping tiled detection.
    """
    device = model_management.get_torch_device()
    _, h, w, _ = images.shape
    on_cpu = images.device.type == "cpu"
    chunk = _reserve_vram(device, images.shape[0], h * w * (4 if on_cpu else 16))
    cut_det = _make_cut_detector() if cuts_out is not None else None
    use_tiled = str(detection_quality) == "maximum"
    per_frame = []
    for c0 in range(0, images.shape[0], chunk):
        model_management.throw_exception_if_processing_interrupted()
        if on_cpu:
            # Rust AVX2 SIMD RGB->BGR u8 on CPU avoids PCIe float32 upload + download roundtrip.
            bgr = _tensor_to_bgr_u8(images[c0 : c0 + chunk])
        else:
            bgr = images[c0 : c0 + chunk, ..., :3].to(device, non_blocking=True).clamp(0, 1).mul(255).round()
            bgr = bgr.to(torch.uint8).flip(-1).cpu().numpy()
        if cut_det is not None:
            # Stride-subsample full-res frames to ~320px for AdaptiveDetector HSV mean diffs (~16x faster on CPU).
            step = max(1, max(h, w) // 320)
            for offset, frame_bgr in enumerate(bgr):
                try:
                    found = cut_det.process_frame(c0 + offset, frame_bgr[::step, ::step] if step > 1 else frame_bgr)
                    if found:
                        cuts_out.extend(int(f) for f in found)
                except Exception:
                    cut_det = None
                    break
        bgr_list = list(bgr)
        only = {} if classes is None else {"classes": classes}
        prec = _yolo_precision_kwargs(detector, device)
        imgsz_kw = _yolo_imgsz_kwargs(detector, h, w, maximum=use_tiled)
        results = detector.predict(
            bgr_list, conf=float(confidence), device=str(device), verbose=False, **prec, **imgsz_kw, **only,
        )
        tiled = _predict_tiled(detector, bgr_list, confidence, device) if use_tiled else None
        for fi, result in enumerate(results):
            boxes = []
            confs = []
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                for (x0, y0, x1, y1), score in zip(xyxy, scores):
                    if x1 > x0 and y1 > y0:
                        boxes.append((x0, y0, x1, y1))
                        confs.append(score)
            if tiled is not None and tiled[fi]:
                for tbox, tscore in tiled[fi]:
                    boxes.append(tbox)
                    confs.append(tscore)
                boxes, confs = _nms_boxes(boxes, confs, iou_threshold=0.50)
            elif len(boxes) > 1:
                # Suppress overlapping duplicate boxes from YOLO (e.g. IoU 0.54-0.79 double hits on one face).
                boxes, confs = _nms_boxes(boxes, confs, iou_threshold=0.50)
            per_frame.append((boxes, confs))
        if progress is not None:
            progress.update(len(bgr))
        del bgr, bgr_list, results, tiled
    return per_frame


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ab = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / max(aa + ab - inter, 1e-6)


# Crowd-aware reach constants from ComfyUI-H3-FaceRefine: tight reach in multi-person shots
# prevents a briefly lost track from jumping onto a nearby person.
_REACH = 0.75
_REACH_PER_FRAME = 0.05
_REACH_GAP_MAX = 0.25
_REACH_HISTORY = 12


def _continuity_cost(box, last) -> float:
    """Distance from predicted position with size-change and IoU penalties."""
    acx, acy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
    bcx, bcy = (last[0] + last[2]) * 0.5, (last[1] + last[3]) * 0.5
    aw, ah = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    bw, bh = max(last[2] - last[0], 1.0), max(last[3] - last[1], 1.0)
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    size_pen = abs(ah - bh) * 1.5 + abs(aw - bw) * 0.75
    iou_pen = (1.0 - _iou(box, last)) * max(bh, 1.0) * 0.35
    return dist + size_pen + iou_pen


def _typical_height(heights) -> float:
    """Median of the subject's recent face heights; avoids shrinking reach when a face turns."""
    h = sorted(heights[-_REACH_HISTORY:])
    return float(h[len(h) // 2]) if h else 0.0


def _holds_crowd(per_frame, a: int, b: int) -> bool:
    return any(len(per_frame[j][0]) > 1 for j in range(max(0, a), min(b, len(per_frame))))


def _within_reach(box, last, gap: int, height: float = 0.0, *, crowd: bool = True) -> bool:
    acx, acy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
    bcx, bcy = (last[0] + last[2]) * 0.5, (last[1] + last[3]) * 0.5
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    ref_h = max(last[3] - last[1], float(height), 1.0)
    ah = max(box[3] - box[1], 1.0)
    if crowd:
        # Reject impossible single-frame scale jumps (e.g. a bogus box merged across two close faces).
        if gap <= 2 and (ah > ref_h * 1.85 or ah < ref_h * 0.50):
            return False
        reach_h = max(ref_h, 18.0)
        grow = min(_REACH_PER_FRAME * max(int(gap) - 1, 0), _REACH_GAP_MAX)
        return dist <= (_REACH + grow) * reach_h
    if gap <= 2 and (ah > ref_h * 2.40 or ah < ref_h * 0.38):
        return False
    reach_h = max(ref_h, 24.0)
    return dist <= reach_h * (1.25 + 0.35 * min(max(gap, 1), 10))


def _predict_box(tr: dict, frame_idx: int):
    """Extrapolate track box along damped translation and scale velocity so fast motion/zooms survive blur gaps."""
    box = tr["last_box"]
    vx, vy = tr.get("vel", (0.0, 0.0))
    vh = float(tr.get("vel_h", 0.0))
    gap = max(0, frame_idx - tr["last_frame"])
    # Exponentially damp velocity over multi-frame gaps to prevent runaway drift onto a neighbor.
    step = sum(0.75 ** k for k in range(min(gap, 4)))
    cx = (box[0] + box[2]) * 0.5 + vx * step
    cy = (box[1] + box[3]) * 0.5 + vy * step
    old_w = max(box[2] - box[0], 1.0)
    old_h = max(box[3] - box[1], 1.0)
    pred_h = max(old_h * 0.65, min(old_h * 1.50, old_h + vh * step))
    pred_w = old_w * (pred_h / old_h)
    return (cx - pred_w * 0.5, cy - pred_h * 0.5, cx + pred_w * 0.5, cy + pred_h * 0.5)


def _optimal_pairs(pairs: list[tuple[float, int, int]]) -> list[tuple[float, int, int]]:
    """Solve minimum-cost 1-to-1 track-detection assignment via Hungarian algorithm (greedy fallback)."""
    if len(pairs) <= 1:
        return pairs
    t_ids = sorted({ti for _, ti, _ in pairs})
    b_ids = sorted({bi for _, _, bi in pairs})
    if len(t_ids) == 1 or len(b_ids) == 1:
        return sorted(pairs, key=lambda item: item[0])
    try:
        from scipy.optimize import linear_sum_assignment

        t_idx = {ti: i for i, ti in enumerate(t_ids)}
        b_idx = {bi: j for j, bi in enumerate(b_ids)}
        big = 1e9
        cost = np.full((len(t_ids), len(b_ids)), big, dtype=np.float64)
        valid_map: dict[tuple[int, int], float] = {}
        for c, ti, bi in pairs:
            i, j = t_idx[ti], b_idx[bi]
            if c < cost[i, j]:
                cost[i, j] = c
                valid_map[(i, j)] = c
        rows, cols = linear_sum_assignment(cost)
        chosen = []
        used_t, used_b = set(), set()
        for r, c_i in zip(rows, cols):
            if (int(r), int(c_i)) in valid_map:
                ti, bi = t_ids[int(r)], b_ids[int(c_i)]
                chosen.append((valid_map[(int(r), int(c_i))], ti, bi))
                used_t.add(ti)
                used_b.add(bi)
        # Append remaining gated pairs in cost order so identity rejection can still fall back cleanly.
        remainder = sorted(
            (item for item in pairs if not (item[1] in used_t and item[2] in used_b)),
            key=lambda item: item[0],
        )
        return sorted(chosen, key=lambda item: item[0]) + remainder
    except Exception:
        return sorted(pairs, key=lambda item: item[0])


def _deduplicate_overlapping_tracks(tracks: list[dict], iou_threshold: float = 0.6) -> list[dict]:
    """Merge duplicate tracks in the same shot that heavily overlap on co-detected frames."""
    if len(tracks) < 2:
        return tracks
    order = sorted(range(len(tracks)), key=lambda i: (tracks[i]["det_count"], tracks[i]["mean_area"]), reverse=True)
    kept: list[dict] = []
    for idx in order:
        cand = tracks[idx]
        merged = False
        for prev in kept:
            if prev.get("seg", 0) != cand.get("seg", 0):
                continue
            both = 0
            high_iou = 0
            for a_d, b_d, a_b, b_b in zip(prev["detected"], cand["detected"], prev["boxes"], cand["boxes"]):
                if a_d and b_d and a_b is not None and b_b is not None:
                    both += 1
                    if _iou(a_b, b_b) >= iou_threshold:
                        high_iou += 1
            if both > 0 and high_iou >= max(1, (both + 1) // 2):
                for fi in range(len(prev["boxes"])):
                    if not prev["detected"][fi] and cand["detected"][fi]:
                        prev["boxes"][fi] = cand["boxes"][fi]
                        prev["detected"][fi] = True
                prev["det_count"] = sum(prev["detected"])
                areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in prev["boxes"] if b is not None]
                prev["mean_area"] = float(sum(areas) / max(len(areas), 1))
                merged = True
                break
        if not merged:
            kept.append(cand)
    return kept


def track_all_faces(
    per_frame,
    min_face_frames: int = 3,
    max_faces: int = 0,
    cuts=None,
    *,
    identity_app=None,
    images: torch.Tensor | None = None,
    identity_checkpoint: int = 12,
    identity_threshold: float = 0.45,
    high_conf: float | None = None,
) -> list[dict]:
    """Group per-frame face detections into persistent multi-face tracks.

    Respects hard-cut boundaries (``cuts``), applies a tight crowd-aware typical-height
    reach gate (from ComfyUI-H3-FaceRefine) so occluded tracks never jump to another person,
    supports BYTETrack two-threshold hysteresis (forward gap recovery + backward leading-frame
    extension when ``high_conf`` is set), and optionally validates ambiguous/gap/crowd-transition
    re-associations inline with ArcFace using periodic checkpoints and negative-tracklet caching.
    """
    n_frames = len(per_frame)
    segs = _segments(n_frames, cuts)
    seg_of = [0] * n_frames
    seg_crowd = []
    for si, (a, b) in enumerate(segs):
        seg_crowd.append(_holds_crowd(per_frame, a, b))
        for fi in range(a, b):
            seg_of[fi] = si
    tracks: list[dict] = []
    use_inline_id = identity_app is not None and images is not None
    claimed_boxes: list[set[int]] = [set() for _ in range(n_frames)]

    def _crop_emb(fi: int, box):
        x0, y0, x1, y1 = box
        h, w = int(images.shape[1]), int(images.shape[2])
        pad = 0.35 * max(x1 - x0, y1 - y0)
        cx0, cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        cx1, cy1 = min(w, int(x1 + pad)), min(h, int(y1 + pad))
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        return _face_embedding(images[fi, cy0:cy1, cx0:cx1], identity_app)

    def _update_track(tr: dict, fi: int, new_box, n_boxes: int) -> None:
        gap = fi - tr["last_frame"]
        old_box = tr["last_box"]
        old_cx = (old_box[0] + old_box[2]) * 0.5
        old_cy = (old_box[1] + old_box[3]) * 0.5
        new_cx = (new_box[0] + new_box[2]) * 0.5
        new_cy = (new_box[1] + new_box[3]) * 0.5
        typ_h = max(_typical_height(tr["heights"]), 1.0)
        v_cap = 0.45 * typ_h
        dvx = max(-v_cap, min(v_cap, (new_cx - old_cx) / gap))
        dvy = max(-v_cap, min(v_cap, (new_cy - old_cy) / gap))
        pvx, pvy = tr.get("vel", (0.0, 0.0))
        tr["vel"] = (0.5 * pvx + 0.5 * dvx, 0.5 * pvy + 0.5 * dvy)
        old_h = max(old_box[3] - old_box[1], 1.0)
        new_h = max(new_box[3] - new_box[1], 1.0)
        vh_cap = 0.15 * typ_h
        dvh = max(-vh_cap, min(vh_cap, (new_h - old_h) / gap))
        tr["vel_h"] = 0.5 * float(tr.get("vel_h", 0.0)) + 0.5 * dvh
        tr["boxes"][fi] = new_box
        tr["detected"][fi] = True
        tr["last_box"] = new_box
        tr["last_frame"] = fi
        tr["last_n_boxes"] = n_boxes
        tr["heights"].append(float(new_h))

    for fi, (boxes, confs) in enumerate(per_frame):
        if not boxes:
            continue
        cur_seg = seg_of[fi]
        crowd = seg_crowd[cur_seg]
        max_gap = 18 if crowd else 24
        if high_conf is not None:
            strong_ids = [bi for bi, c in enumerate(confs) if float(c) >= float(high_conf)]
            weak_ids = [bi for bi, c in enumerate(confs) if float(c) < float(high_conf)]
        else:
            strong_ids = list(range(len(boxes)))
            weak_ids = []

        # Stage A: match high-confidence detections to active tracks in the SAME shot.
        pairs = []
        for ti, tr in enumerate(tracks):
            if tr["seg"] != cur_seg:
                continue
            gap = fi - tr["last_frame"]
            if gap <= 0 or gap > max_gap:
                continue
            pred_box = _predict_box(tr, fi)
            typ_h = _typical_height(tr["heights"])
            for bi in strong_ids:
                box = boxes[bi]
                if _within_reach(box, pred_box, gap, typ_h, crowd=crowd):
                    pairs.append((_continuity_cost(box, pred_box), ti, bi))
        pairs = _optimal_pairs(pairs)
        track_cand_count: dict[int, int] = {}
        box_cand_count: dict[int, int] = {}
        for _c, ti, bi in pairs:
            track_cand_count[ti] = track_cand_count.get(ti, 0) + 1
            box_cand_count[bi] = box_cand_count.get(bi, 0) + 1

        used_tracks = set()
        used_boxes = set()
        for _cost, ti, bi in pairs:
            if ti in used_tracks or bi in used_boxes:
                continue
            tr = tracks[ti]
            new_box = boxes[bi]
            gap = fi - tr["last_frame"]
            if use_inline_id and crowd and tr.get("emb") is not None:
                ambiguous = track_cand_count.get(ti, 0) > 1 or box_cand_count.get(bi, 0) > 1
                need_check = (
                    gap > 1
                    or ambiguous
                    or (fi - tr.get("last_id_frame", -identity_checkpoint)) >= identity_checkpoint
                    or len(boxes) != tr.get("last_n_boxes", len(boxes))
                )
                # Sparse negative-tracklet cache: skip repeated checks on an unchanged rejected box
                # while the frame's detection count stays the same.
                if (need_check and tr.get("neg_box") is not None
                        and _iou(new_box, tr["neg_box"]) > 0.7
                        and len(boxes) == tr.get("last_neg_n_boxes", len(boxes))):
                    if (fi - tr.get("last_neg_frame", -identity_checkpoint)) < identity_checkpoint:
                        continue
                if need_check:
                    cand_emb = _crop_emb(fi, new_box)
                    if cand_emb is not None:
                        sim = float(np.dot(tr["emb"], cand_emb))
                        tr["last_id_frame"] = fi
                        if sim < identity_threshold:
                            tr["neg_box"] = new_box
                            tr["last_neg_frame"] = fi
                            tr["last_neg_n_boxes"] = len(boxes)
                            continue
                        tr["neg_box"] = None
                        # Smoothly update running identity anchor.
                        updated = 0.8 * tr["emb"] + 0.2 * cand_emb
                        unorm = float(np.linalg.norm(updated))
                        if unorm > 1e-6:
                            tr["emb"] = updated / unorm
            used_tracks.add(ti)
            used_boxes.add(bi)
            _update_track(tr, fi, new_box, len(boxes))

        # Stage B (BYTETrack): recover dipped-confidence faces on unmatched active tracks under a tight gate.
        if weak_ids:
            weak_pairs = []
            for ti, tr in enumerate(tracks):
                if ti in used_tracks or tr["seg"] != cur_seg:
                    continue
                gap = fi - tr["last_frame"]
                if gap <= 0 or gap > 10:
                    continue
                pred_box = _predict_box(tr, fi)
                typ_h = _typical_height(tr["heights"])
                ref_h = max(typ_h, pred_box[3] - pred_box[1], 1.0)
                for bi in weak_ids:
                    if bi in used_boxes:
                        continue
                    box = boxes[bi]
                    ah = max(box[3] - box[1], 1.0)
                    if not (0.60 <= ah / ref_h <= 1.65):
                        continue
                    if _within_reach(box, pred_box, min(gap, 2), typ_h, crowd=crowd):
                        weak_pairs.append((_continuity_cost(box, pred_box), ti, bi))
            for _cost, ti, bi in _optimal_pairs(weak_pairs):
                if ti in used_tracks or bi in used_boxes:
                    continue
                tr = tracks[ti]
                new_box = boxes[bi]
                if use_inline_id and crowd and tr.get("emb") is not None:
                    cand_emb = _crop_emb(fi, new_box)
                    if cand_emb is not None and float(np.dot(tr["emb"], cand_emb)) < identity_threshold:
                        continue
                used_tracks.add(ti)
                used_boxes.add(bi)
                _update_track(tr, fi, new_box, len(boxes))

        # Spawn new tracks ONLY from unmatched high-confidence detections (weak noise never spawns tracks).
        for bi in strong_ids:
            if bi in used_boxes:
                continue
            box = boxes[bi]
            used_boxes.add(bi)
            t_boxes = [None] * n_frames
            t_det = [False] * n_frames
            t_boxes[fi] = box
            t_det[fi] = True
            emb = _crop_emb(fi, box) if (use_inline_id and crowd) else None
            tracks.append({
                "boxes": t_boxes,
                "detected": t_det,
                "last_box": box,
                "last_frame": fi,
                "last_n_boxes": len(boxes),
                "vel": (0.0, 0.0),
                "vel_h": 0.0,
                "heights": [float(box[3] - box[1])],
                "seg": cur_seg,
                "emb": emb,
                "last_id_frame": fi,
            })
        claimed_boxes[fi].update(used_boxes)

    # Backward extension pass (BYTETrack leading-frame recovery): extend tracks backward into
    # earlier low-confidence frames (e.g. distant face entering frame before crossing high_conf).
    if high_conf is not None and tracks:
        for tr in tracks:
            det_frames = [i for i, d in enumerate(tr["detected"]) if d and tr["boxes"][i] is not None]
            if not det_frames:
                continue
            cur_seg = tr["seg"]
            seg_start = segs[cur_seg][0]
            crowd = seg_crowd[cur_seg]
            first_f = det_frames[0]
            if first_f <= seg_start:
                continue
            first_box = tr["boxes"][first_f]
            bvx, bvy = 0.0, 0.0
            if len(det_frames) >= 2:
                f0, f1 = det_frames[0], det_frames[1]
                b0, b1 = tr["boxes"][f0], tr["boxes"][f1]
                dt = max(1, f1 - f0)
                fh0 = max(b0[3] - b0[1], 1.0)
                vcap = 0.45 * fh0
                bvx = max(-vcap, min(vcap, ((b0[0] + b0[2]) - (b1[0] + b1[2])) * 0.5 / dt))
                bvy = max(-vcap, min(vcap, ((b0[1] + b0[3]) - (b1[1] + b1[3])) * 0.5 / dt))
            missed = 0
            for fi in range(first_f - 1, seg_start - 1, -1):
                boxes_f, _confs_f = per_frame[fi]
                if not boxes_f:
                    missed += 1
                    if missed > 6:
                        break
                    continue
                gap = first_f - fi
                step = sum(0.75 ** k for k in range(min(gap, 4)))
                fcx = (first_box[0] + first_box[2]) * 0.5 + bvx * step
                fcy = (first_box[1] + first_box[3]) * 0.5 + bvy * step
                fw = max(first_box[2] - first_box[0], 1.0)
                fh = max(first_box[3] - first_box[1], 1.0)
                pred_b = (fcx - fw * 0.5, fcy - fh * 0.5, fcx + fw * 0.5, fcy + fh * 0.5)
                best_bi = None
                best_cost = float("inf")
                for bi, cand in enumerate(boxes_f):
                    if bi in claimed_boxes[fi]:
                        continue
                    ah = max(cand[3] - cand[1], 1.0)
                    if not (0.60 <= ah / fh <= 1.65):
                        continue
                    if _within_reach(cand, pred_b, min(gap, 2), fh, crowd=crowd):
                        c = _continuity_cost(cand, pred_b)
                        if c < best_cost:
                            best_cost = c
                            best_bi = bi
                if best_bi is not None:
                    matched_box = boxes_f[best_bi]
                    claimed_boxes[fi].add(best_bi)
                    tr["boxes"][fi] = matched_box
                    tr["detected"][fi] = True
                    ncx = (matched_box[0] + matched_box[2]) * 0.5
                    ncy = (matched_box[1] + matched_box[3]) * 0.5
                    ocx = (first_box[0] + first_box[2]) * 0.5
                    ocy = (first_box[1] + first_box[3]) * 0.5
                    vcap = 0.45 * fh
                    bvx = 0.5 * bvx + 0.5 * max(-vcap, min(vcap, (ncx - ocx) / gap))
                    bvy = 0.5 * bvy + 0.5 * max(-vcap, min(vcap, (ncy - ocy) / gap))
                    first_box = matched_box
                    first_f = fi
                    missed = 0
                else:
                    missed += 1
                    if missed > 6:
                        break

    # Keep tracks meeting minimum detection count.
    kept = []
    for tr in tracks:
        det_count = sum(tr["detected"])
        if det_count < max(1, int(min_face_frames)):
            continue
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in tr["boxes"] if b is not None]
        mean_area = float(sum(areas) / max(len(areas), 1))
        kept.append({
            "boxes": tr["boxes"],
            "detected": tr["detected"],
            "det_count": det_count,
            "mean_area": mean_area,
            "seg": tr["seg"],
        })

    kept = _deduplicate_overlapping_tracks(kept)
    kept.sort(key=lambda t: (t["mean_area"], t["det_count"]), reverse=True)
    if max_faces and int(max_faces) > 0:
        kept = kept[: int(max_faces)]
    return kept


def _despike_1d(vals: np.ndarray) -> np.ndarray:
    """3-frame median filter: removes isolated 1-frame detector spikes with zero lag on pans."""
    if len(vals) < 3:
        return vals.copy()
    native = native_accel.despike_1d(vals)
    if native is not None:
        return native
    out = np.asarray(vals, dtype=np.float64).copy()
    out[1:-1] = np.median(np.stack((out[:-2], out[1:-1], out[2:]), axis=0), axis=0)
    return out


def _interp_gaps(vals: np.ndarray, valid: np.ndarray) -> np.ndarray:
    idx = np.arange(len(vals), dtype=np.float64)
    if not valid.any():
        return vals.copy()
    return np.interp(idx, idx[valid], vals[valid])


def _one_euro_pass(vals: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> np.ndarray:
    """Single-direction One-Euro adaptive low-pass filter (per-frame dt = 1)."""
    def _alpha(cutoff: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau)

    out = np.empty_like(vals, dtype=np.float64)
    x_prev = float(vals[0])
    dx_prev = 0.0
    out[0] = x_prev
    a_d = _alpha(d_cutoff)
    for i in range(1, len(vals)):
        x = float(vals[i])
        dx = x - x_prev
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = _alpha(cutoff)
        x_hat = a * x + (1.0 - a) * x_prev
        out[i] = x_hat
        x_prev = x_hat
        dx_prev = dx_hat
    return out


def _smooth_1d(vals: np.ndarray, window: int, *, beta: float = 0.04) -> np.ndarray:
    """Zero-phase forward-backward One-Euro filter: steady when still, near-zero lag on fast motion."""
    w = int(window)
    if w <= 1 or len(vals) < 3:
        return vals.copy()
    min_cutoff = 1.0 / float(w)
    native = native_accel.one_euro_bidir(vals, min_cutoff, beta, 1.0, despike=False)
    if native is not None:
        return native
    vals64 = np.asarray(vals, dtype=np.float64)
    fwd = _one_euro_pass(vals64, min_cutoff, beta)
    bwd = _one_euro_pass(vals64[::-1], min_cutoff, beta)[::-1]
    return 0.5 * (fwd + bwd)


def _detection_weights(detected: list[bool], fade: int = 4, *, causal: bool = True) -> list[float]:
    """Composite opacity across detection gaps.

    When ``causal=True`` (default, from H3-FaceRefine-Plus), never pre-fades a still-valid
    frame before a dropout; only fades back IN after a dropout ends.
    """
    n = len(detected)
    native = native_accel.detection_weights(detected, fade=fade, causal=causal)
    if native is not None:
        return native
    valid = [bool(d) for d in detected]
    w = [1.0 if d else 0.0 for d in valid]
    if fade <= 0 or n < 2:
        return w
    if causal:
        f = max(1, int(fade))
        for i in range(1, n):
            if valid[i] and not valid[i - 1]:
                for offset in range(f):
                    pos = i + offset
                    if pos >= n or not valid[pos]:
                        break
                    w[pos] = min(w[pos], float(offset + 1) / float(f))
        return w
    out = w[:]
    for i in range(n):
        if valid[i]:
            continue
        dist = fade + 1
        for d in range(1, fade + 1):
            if (i - d >= 0 and valid[i - d]) or (i + d < n and valid[i + d]):
                dist = d
                break
        if dist <= fade:
            out[i] = max(0.0, 1.0 - dist / (fade + 1.0))
    return out


def _despike_seg(vals: np.ndarray, segs) -> np.ndarray:
    if len(segs) <= 1:
        return _despike_1d(vals)
    out = np.asarray(vals, dtype=np.float64).copy()
    for a, b in segs:
        out[a:b] = _despike_1d(out[a:b])
    return out


def _bound_center_lag(
    resp_cx: np.ndarray,
    resp_cy: np.ndarray,
    smooth_cx: np.ndarray,
    smooth_cy: np.ndarray,
    face_h: np.ndarray,
    *,
    max_lag_frac: float = 0.08,
    min_lag_px: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp stabilized crop center to within ``max_lag_frac`` of face height from responsive center."""
    scx = np.asarray(smooth_cx, dtype=np.float64).copy()
    scy = np.asarray(smooth_cy, dtype=np.float64).copy()
    dx = resp_cx - scx
    dy = resp_cy - scy
    dist = np.hypot(dx, dy)
    limit = np.maximum(float(min_lag_px), np.maximum(face_h, 1.0) * float(max_lag_frac))
    active = dist > limit
    if active.any():
        corr = (dist[active] - limit[active]) / np.maximum(dist[active], 1e-12)
        scx[active] += dx[active] * corr
        scy[active] += dy[active] * corr
    return scx, scy


def _interp_gaps_seg(vals: np.ndarray, valid: np.ndarray, segs) -> np.ndarray:
    if len(segs) <= 1:
        return _interp_gaps(vals, valid)
    clipwide = _interp_gaps(vals, valid)
    out = np.asarray(vals, dtype=np.float64).copy()
    for a, b in segs:
        out[a:b] = _interp_gaps(vals[a:b], valid[a:b]) if valid[a:b].any() else clipwide[a:b]
    return out


def _smooth_despiked_1d(vals: np.ndarray, window: int, *, beta: float = 0.04) -> np.ndarray:
    """Fused despike + bidirectional One-Euro filter (single Rust FFI call when native library is loaded)."""
    w = int(window)
    if w <= 1 or len(vals) < 3:
        return _despike_1d(vals)
    native = native_accel.one_euro_bidir(vals, 1.0 / float(w), beta, 1.0, despike=True)
    if native is not None:
        return native
    return _smooth_1d(_despike_1d(vals), w, beta=beta)


def _smooth_seg(vals: np.ndarray, window: int, segs, *, beta: float = 0.04) -> np.ndarray:
    if len(segs) <= 1:
        return _smooth_despiked_1d(vals, window, beta=beta)
    out = np.asarray(vals, dtype=np.float64).copy()
    for a, b in segs:
        out[a:b] = _smooth_despiked_1d(out[a:b], window, beta=beta)
    return out


def _smooth_center_seg(vals: np.ndarray, face_h: np.ndarray, window: int, segs) -> np.ndarray:
    """Scale-invariant zero-phase One-Euro center smoothing: rock-steady on large faces, instant on small fast faces."""
    out = np.asarray(vals, dtype=np.float64).copy()
    for a, b in segs:
        if b <= a:
            continue
        med_fh = float(np.median(face_h[a:b])) if b > a else 64.0
        beta_eff = max(0.025, min(0.22, 0.04 * (64.0 / max(med_fh, 16.0))))
        out[a:b] = _smooth_despiked_1d(out[a:b], window, beta=beta_eff)
    return out


def _hysteresis_1d(vals: np.ndarray, deadband: float) -> np.ndarray:
    """Bidirectional zero-phase hysteresis deadband: eliminates micro-breathing while tracking real zooms."""
    n = len(vals)
    if n < 2 or deadband <= 0.0:
        return vals.copy()
    fwd = np.empty(n, dtype=np.float64)
    a = float(vals[0])
    fwd[0] = a
    for i in range(1, n):
        x = float(vals[i])
        diff = x - a
        if diff > deadband:
            a = x - deadband
        elif diff < -deadband:
            a = x + deadband
        fwd[i] = a
    bwd = np.empty(n, dtype=np.float64)
    a = float(vals[n - 1])
    bwd[n - 1] = a
    for i in range(n - 2, -1, -1):
        x = float(vals[i])
        diff = x - a
        if diff > deadband:
            a = x - deadband
        elif diff < -deadband:
            a = x + deadband
        bwd[i] = a
    return 0.5 * (fwd + bwd)


def _stabilize_scale_1d(vals: np.ndarray, window: int, *, deadband: float = 0.035) -> np.ndarray:
    """Zero-phase log-scale stabilization: kills 1-2 frame YOLO box chatter and steady-shot breathing."""
    w = int(window)
    arr = np.maximum(np.asarray(vals, dtype=np.float64), 1.0)
    n = len(arr)
    if w <= 1 or n < 3:
        return _despike_1d(arr)
    # 5-frame median removes 1-2 frame detector box chatter (mouth open/close, anchor snaps) without blur.
    med = _despike_1d(arr)
    if n >= 5:
        med5 = med.copy()
        stacked = np.stack((arr[:-4], arr[1:-3], arr[2:-2], arr[3:-1], arr[4:]), axis=0)
        med5[2:-2] = np.median(stacked, axis=0)
        med = med5
    log_s = np.log(np.maximum(med, 1.0))
    locked = _hysteresis_1d(log_s, deadband=deadband)
    min_cutoff = 1.0 / float(max(w * 2, 18))
    # Cascaded forward-backward One-Euro (true zero-phase filtfilt) in log-space:
    # steady shots have dx=0 after hysteresis (zero breathing); genuine zooms (|d log s| ~0.04..0.12) track cleanly.
    fwd = _one_euro_pass(locked, min_cutoff, beta=1.5)
    bwd = _one_euro_pass(fwd[::-1], min_cutoff, beta=1.5)[::-1]
    return np.exp(bwd)


def _stabilize_scale_seg(vals: np.ndarray, window: int, segs, *, deadband: float = 0.035) -> np.ndarray:
    if len(segs) <= 1:
        return _stabilize_scale_1d(vals, window, deadband=deadband)
    out = np.asarray(vals, dtype=np.float64).copy()
    for a, b in segs:
        out[a:b] = _stabilize_scale_1d(out[a:b], window, deadband=deadband)
    return out


def denoise_for_face_area(area_fraction: float, base_denoise: float) -> float:
    """Scale face-refine denoise smoothly by face area fraction (preserving strength on small/medium faces)."""
    scaled = max(0.0, min(1.0, (float(area_fraction) - 0.006) / 0.074))
    ratio = 1.0 - scaled * 0.45
    return max(0.0, min(1.0, round(float(base_denoise) * ratio, 4)))


def build_track_transform(
    track: dict,
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    padding: float = 2.5,
    smooth_window: int = 9,
    cuts=None,
    images: torch.Tensor | None = None,
    taper_closeups: bool = True,
) -> dict:
    """Compute smoothed sub-pixel square/aspect crop boxes and face rects for one track."""
    n = len(track["boxes"])
    segs = _segments(n, cuts)
    raw = np.zeros((n, 4), dtype=np.float64)
    for i, b in enumerate(track["boxes"]):
        if b is not None:
            raw[i] = b

    # Use fallback person-head boxes wherever present when interpolating gaps.
    has_box = np.array([b is not None for b in track["boxes"]], dtype=bool)
    raw_x0 = _interp_gaps_seg(raw[:, 0], has_box, segs)
    raw_y0 = _interp_gaps_seg(raw[:, 1], has_box, segs)
    raw_x1 = _interp_gaps_seg(raw[:, 2], has_box, segs)
    raw_y1 = _interp_gaps_seg(raw[:, 3], has_box, segs)
    raw_fw = np.maximum(raw_x1 - raw_x0, 1.0)
    raw_fh = np.maximum(raw_y1 - raw_y0, 1.0)
    raw_cx = (raw_x0 + raw_x1) * 0.5
    raw_cy = (raw_y0 + raw_y1) * 0.5

    # Bridge short missed-detection gaps with Lucas-Kanade optical flow when images are provided.
    flow_center = _flow_bridge_center(images, track["boxes"], has_box, segs) if not has_box.all() else None
    base_cx = flow_center[0] if flow_center is not None else raw_cx
    base_cy = flow_center[1] if flow_center is not None else raw_cy

    # Despike isolated 1-frame detector glitches before One-Euro smoothing, per shot.
    # Keep a separate median-3 responsive face trajectory for paste masks and bound crop lag to <=8% of face height.
    resp_x0 = _despike_seg(raw_x0, segs)
    resp_y0 = _despike_seg(raw_y0, segs)
    resp_x1 = _despike_seg(raw_x1, segs)
    resp_y1 = _despike_seg(raw_y1, segs)
    resp_fw = np.maximum(resp_x1 - resp_x0, 1.0)
    resp_fh = np.maximum(resp_y1 - resp_y0, 1.0)
    resp_cx = (resp_x0 + resp_x1) * 0.5
    resp_cy = (resp_y0 + resp_y1) * 0.5

    # Preserve optical-flow centers during missed-detection gaps instead of snapping back to linear interpolation.
    target_cx = np.where(has_box, resp_cx, base_cx)
    target_cy = np.where(has_box, resp_cy, base_cy)
    cx = _smooth_center_seg(base_cx, resp_fh, smooth_window, segs)
    cy = _smooth_center_seg(base_cy, resp_fh, smooth_window, segs)
    cx, cy = _bound_center_lag(target_cx, target_cy, cx, cy, resp_fh, max_lag_frac=0.08)

    # Stabilize the single aspect-normalized crop size in log-space with a deadband + cascaded zero-phase filter:
    # eliminates width/height crossover kinks and multi-frame YOLO box breathing while tracking real zooms smoothly.
    aspect = float(canvas_w) / max(float(canvas_h), 1.0)
    raw_side = np.maximum(raw_fw, raw_fh * aspect)
    resp_side = np.maximum(resp_fw, resp_fh * aspect)
    smooth_side = _stabilize_scale_seg(raw_side, smooth_window, segs)
    crop_side = np.maximum(smooth_side, resp_side * 0.84)
    smooth_fh = _stabilize_scale_seg(raw_fh, smooth_window, segs)

    side = crop_side * float(padding)
    # Cap crop size at the source frame size while keeping aspect ratio, but do NOT hard-clamp
    # bx/by to [0, max_w - bw]: letting the box cross the edge smoothly prevents edge-slam jitter.
    max_w = float(src_w)
    max_h = float(src_h)
    bw = side
    bh = side / aspect
    scale = np.minimum(1.0, np.minimum(max_w / np.maximum(bw, 1e-6), max_h / np.maximum(bh, 1e-6)))
    bw = np.maximum(bw * scale, 16.0)
    bh = np.maximum(bh * scale, 16.0)

    bx = cx - bw * 0.5
    by = cy - bh * 0.5

    crop_boxes = [(float(bx[i]), float(by[i]), float(bw[i]), float(bh[i])) for i in range(n)]
    # Project the despiked responsive face bbox (flow-shifted during missed gaps) into crop space so the
    # paste mask rejects 1-frame detector spikes while tracking real motion with zero lag.
    mask_x0 = np.where(has_box, resp_x0, base_cx - resp_fw * 0.5)
    mask_y0 = np.where(has_box, resp_y0, base_cy - resp_fh * 0.5)
    face_rects = []
    for i in range(n):
        rx = (float(mask_x0[i]) - crop_boxes[i][0]) * (canvas_w / crop_boxes[i][2])
        ry = (float(mask_y0[i]) - crop_boxes[i][1]) * (canvas_h / crop_boxes[i][3])
        rw = float(resp_fw[i]) * (canvas_w / crop_boxes[i][2])
        rh = float(resp_fh[i]) * (canvas_h / crop_boxes[i][3])
        face_rects.append((rx, ry, rw, rh))

    # Bridge short flanked interior dropouts (<=3 frames within the same shot) so a brief
    # close-face detection blink does not snap refine opacity to 0 or drop Voronoi protection.
    eff_detected = list(track["detected"])
    for a, b in segs:
        i = a + 1
        while i < b:
            if eff_detected[i] or not eff_detected[i - 1]:
                i += 1
                continue
            g0 = i
            while i < b and not eff_detected[i]:
                i += 1
            if i < b and eff_detected[i] and (i - g0) <= 3:
                for k in range(g0, i):
                    eff_detected[k] = True

    # Taper refine strength down on already-large close-up faces (H3 already renders them well,
    # and re-refining near-full-frame faces causes boil/jitter). Uses stabilized height so opacity never flickers.
    det_weights = _detection_weights(eff_detected)
    fh_scale = float(track.get("box_height_scale", 1.0))
    face_frac = (smooth_fh * fh_scale) / max(float(src_h), 1.0)
    size_weights = np.clip((0.60 - face_frac) / 0.25, 0.0, 1.0) if taper_closeups else np.ones(n)
    weights = [float(d * s) for d, s in zip(det_weights, size_weights.tolist())]

    return {
        "boxes": crop_boxes,
        "face_rect": face_rects,
        "detected": eff_detected,
        "weights": weights,
        "canvas": (int(canvas_w), int(canvas_h)),
        "src_size": (int(src_w), int(src_h)),
    }


def _track_face_size(track: dict) -> float:
    """Representative median linear face size sqrt(w*h) across detected frames of a track."""
    boxes = [b for b, seen in zip(track["boxes"], track["detected"]) if seen and b is not None]
    if not boxes:
        boxes = [b for b in track["boxes"] if b is not None]
    if not boxes:
        return 0.0
    arr = np.asarray(boxes, dtype=np.float64)
    fw = np.maximum(arr[:, 2] - arr[:, 0], 1.0)
    fh = np.maximum(arr[:, 3] - arr[:, 1], 1.0)
    return float(np.median(np.sqrt(fw * fh)))


def _scene_face_canvases(tracks: list[dict], max_canvas: int, *, min_canvas: int = 256) -> list[int]:
    """Assign scene-relative canvas sizes: largest face gets max_canvas, smaller faces scale proportionally.

    Every returned size is snapped to a multiple of 32 and clamped to [min(min_canvas, max_canvas), max_canvas].
    """
    cap = max(256, (int(max_canvas) // 32) * 32)
    floor = min(max(256, (int(min_canvas) // 32) * 32), cap)
    if not tracks:
        return []
    sizes = [_track_face_size(tr) for tr in tracks]
    largest = max(sizes, default=0.0)
    if largest <= 0.0:
        return [cap] * len(tracks)
    out: list[int] = []
    for s in sizes:
        if s >= largest:
            out.append(cap)
        else:
            ratio = max(0.0, s / largest)
            target = int(round((cap * ratio) / 32.0)) * 32
            out.append(max(floor, min(cap, target)))
    return out


def _adaptive_face_canvas(track: dict, src_w: int, src_h: int, padding: float, max_canvas: int,
                          *, largest_face_size: float | None = None) -> int:
    """Scene-relative face canvas helper. Largest face (or single face) uses max_canvas directly."""
    cap = max(256, (int(max_canvas) // 32) * 32)
    if largest_face_size is None or largest_face_size <= 0.0:
        return cap
    size = _track_face_size(track)
    if size <= 0.0 or size >= largest_face_size:
        return cap
    target = int(round((cap * (size / largest_face_size)) / 32.0)) * 32
    return max(min(256, cap), min(cap, target))


def _core_feature_track(track: dict) -> dict:
    """Tighten a face track's boxes onto the inner eyes + nose + mouth core region.

    Keeps both eyes, nose, and mouth together in a single tight crop so H3 preserves gaze
    symmetry, lip-sync, and lighting while delivering higher pixel density at a smaller canvas.
    """
    core_boxes = []
    areas = []
    for b in track["boxes"]:
        if b is None:
            core_boxes.append(None)
            continue
        x0, y0, x1, y1 = b
        fw = max(x1 - x0, 1.0)
        fh = max(y1 - y0, 1.0)
        h_inset = 0.05 if (fw / fh) < 0.70 else 0.10
        cx0 = x0 + fw * h_inset
        cx1 = x1 - fw * h_inset
        cy0 = y0 + fh * 0.14
        cy1 = y0 + fh * 0.88
        if cx1 <= cx0 + 1.0:
            cx0, cx1 = x0, x1
        if cy1 <= cy0 + 1.0:
            cy0, cy1 = y0, y1
        core_boxes.append((cx0, cy0, cx1, cy1))
        areas.append((cx1 - cx0) * (cy1 - cy0))
    return {
        **track,
        "boxes": core_boxes,
        "mean_area": float(sum(areas) / max(len(areas), 1)) if areas else track.get("mean_area", 0.0),
        "box_height_scale": float(track.get("box_height_scale", 1.0)) / 0.74,
    }


def _active_frame_span(weights: list[float], n_frames: int) -> tuple[int, int]:
    """Minimal valid H3 (17k+5) frame span covering active frames, aligned to 3 frames for exact audio slicing."""
    if n_frames <= 22:
        return 0, n_frames
    active = [i for i, w in enumerate(weights) if w > 0.0]
    if not active:
        return 0, n_frames
    f0, f1 = active[0], active[-1]
    s0 = (f0 // 3) * 3
    need = (f1 + 1) - s0
    k = 0 if need <= 5 else (need - 5 + 16) // 17
    span = 5 + 17 * k
    if span >= n_frames:
        return 0, n_frames
    if s0 + span > n_frames:
        s0 = ((n_frames - span) // 3) * 3
    if s0 < 0 or s0 + span > n_frames or s0 > f0 or s0 + span <= f1:
        return 0, n_frames
    return s0, s0 + span


def _body_canvas(track: dict, src_w: int, src_h: int, padding: float, size: int) -> tuple[int, int]:
    """Person-shaped canvas. Size 0 gives 1.5x the crop's own resolution, between 0.26 and 1 MP."""
    raw_boxes = [b for b, seen in zip(track["boxes"], track["detected"]) if seen and b is not None]
    if not raw_boxes:
        raw_boxes = [b for b in track["boxes"] if b is not None]
    if not raw_boxes:
        side = max(256, (int(size) // 32) * 32) if size else 512
        return (side, side)
    boxes = np.array(raw_boxes, dtype=np.float64)
    bw, bh = np.median(boxes[:, 2] - boxes[:, 0]), np.median(boxes[:, 3] - boxes[:, 1])
    aspect = min(1.6, max(0.4, float(bw / max(bh, 1.0))))
    crop_h = min(float(max(bh, bw / aspect)) * padding, src_h, src_w / aspect)
    area = size * size if size else min(1024 * 1024, max(512 * 512, crop_h * crop_h * aspect * 2.25))
    return tuple(max(256, round(side / 32) * 32) for side in ((area * aspect) ** 0.5, (area / aspect) ** 0.5))


def _scene_body_canvases(tracks: list[dict], src_w: int, src_h: int, padding: float, body_canvas: int) -> list[tuple[int, int]]:
    """Assign person-shaped canvases; when body_canvas > 0, scale smaller people relative to the largest person."""
    if not tracks:
        return []
    if body_canvas <= 0:
        return [_body_canvas(tr, src_w, src_h, padding, 0) for tr in tracks]
    sizes = [_track_face_size(tr) for tr in tracks]
    largest = max(sizes, default=0.0)
    out: list[tuple[int, int]] = []
    for tr, s in zip(tracks, sizes):
        eff_size = body_canvas if (largest <= 0.0 or s >= largest) else max(256, int(round((body_canvas * (s / largest)) / 32.0)) * 32)
        out.append(_body_canvas(tr, src_w, src_h, padding, eff_size))
    return out


def _luma(nchw: torch.Tensor) -> torch.Tensor:
    return nchw[:, 0] * 0.299 + nchw[:, 1] * 0.587 + nchw[:, 2] * 0.114


def _gray_frame(frame_hwc: torch.Tensor, scale: float) -> np.ndarray:
    """Convert one [H, W, C] RGB float frame to scaled grayscale uint8 (Rust SIMD fast path when scale == 1)."""
    if scale >= 1.0:
        fr = frame_hwc.detach()
        if fr.device.type == "cpu" and fr.dtype == torch.float32 and fr.is_contiguous() and fr.shape[-1] in (3, 4):
            fast = native_accel.rgb_f32_to_gray_u8(fr)
            if fast is not None:
                return fast
    small = F.interpolate(frame_hwc[None, ..., :3].movedim(-1, 1).float(), scale_factor=scale, mode="area") if scale < 1 \
        else frame_hwc[None, ..., :3].movedim(-1, 1).float()
    return (_luma(small)[0] * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def _gray_frames(images: torch.Tensor, scale: float) -> list:
    if scale >= 1.0 and images.device.type == "cpu" and images.dtype == torch.float32 and images.is_contiguous() and images.shape[-1] in (3, 4):
        fast = native_accel.rgb_f32_to_gray_u8(images)
        if fast is not None:
            return list(fast)
    small = F.interpolate(images[..., :3].movedim(-1, 1).float(), scale_factor=scale, mode="area") if scale < 1 \
        else images[..., :3].movedim(-1, 1).float()
    return list((_luma(small) * 255).clamp(0, 255).to(torch.uint8).cpu().numpy())


def _follow_bodies(images: torch.Tensor, tracks: list[dict], cuts, limit: int = 24) -> None:
    """Carry a found person forward & backward through missed frames using cached DIS optical flow."""
    import cv2

    n, h, w, _ = images.shape
    scale = min(1.0, 384 / max(h, w))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gray_cache: dict[int, np.ndarray] = {}
    flow_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_gray(idx: int) -> np.ndarray:
        g = gray_cache.get(idx)
        if g is None:
            g = _gray_frame(images[idx], scale)
            gray_cache[idx] = g
        return g

    def _get_flow(src_i: int, dst_i: int) -> np.ndarray:
        key = (src_i, dst_i)
        fl = flow_cache.get(key)
        if fl is None:
            fl = dis.calc(_get_gray(src_i), _get_gray(dst_i), None)
            flow_cache[key] = fl
        return fl

    def _step_box(src_box, src_i: int, dst_i: int):
        flow = _get_flow(src_i, dst_i)
        x0, y0, x1, y1 = src_box
        # The middle of the box is mostly person, so background motion does not lead.
        mx, my = (x1 - x0) * 0.3, (y1 - y0) * 0.2
        rows = slice(max(0, int((y0 + my) * scale)), max(1, int((y1 - my) * scale)))
        cols = slice(max(0, int((x0 + mx) * scale)), max(1, int((x1 - mx) * scale)))
        inside = flow[rows, cols]
        if not inside.size:
            return None
        dx, dy = np.median(inside.reshape(-1, 2), axis=0) / scale
        box = (float(x0 + dx), float(y0 + dy), float(x1 + dx), float(y1 + dy))
        if not (0 < (box[0] + box[2]) / 2 < w and 0 < (box[1] + box[3]) / 2 < h):
            return None
        return box

    segs = _segments(n, cuts)
    for track in tracks:
        for a, b in segs:
            # Forward pass: carry through trailing / interior missed frames.
            missed = 0
            for i in range(a + 1, b):
                if track["detected"][i]:
                    missed = 0
                    continue
                if not track["detected"][i - 1] or missed >= limit:
                    continue
                box = _step_box(track["boxes"][i - 1], i - 1, i)
                if box is None:
                    continue
                track["boxes"][i], track["detected"][i] = box, True
                missed += 1
            # Backward pass: carry back into leading missed frames (e.g., person starts turned away).
            missed = 0
            for i in range(b - 2, a - 1, -1):
                if track["detected"][i]:
                    missed = 0
                    continue
                if not track["detected"][i + 1] or missed >= limit:
                    continue
                box = _step_box(track["boxes"][i + 1], i + 1, i)
                if box is None:
                    continue
                track["boxes"][i], track["detected"][i] = box, True
                missed += 1
    gray_cache.clear()
    flow_cache.clear()


def _person_masks(crops: torch.Tensor, detector, rects, dilation: int, cuts=None) -> torch.Tensor | None:
    """Silhouette [N, 1, H, W] of the tracked person in each crop. None if the detector has no masks."""
    n, ch, cw, _ = crops.shape
    device = model_management.get_torch_device()
    masks = [None] * n
    close_r = 2 if min(ch, cw) >= 64 else 0
    for c0 in range(0, n, 16):
        model_management.throw_exception_if_processing_interrupted()
        bgr = _tensor_to_bgr_u8(crops[c0:c0 + 16])
        prec = _yolo_precision_kwargs(detector, device)
        results = detector.predict(list(bgr), conf=0.25, classes=[0], device=str(device), retina_masks=True, verbose=False, **prec)
        for i, res in enumerate(results, c0):
            if res.masks is None or not len(res.boxes):
                continue
            x, y, w, h = rects[i]
            target_box = (x, y, x + w, y + h)
            det_boxes = res.boxes.xyxy.cpu().tolist()
            overlap = [_iou(box, target_box) for box in det_boxes]
            best = max(range(len(overlap)), key=overlap.__getitem__)
            if overlap[best] < 0.3:
                continue
            mask = res.masks.data[best].float()[None, None]
            if mask.shape[-2:] != (ch, cw):
                mask = F.interpolate(mask, size=(ch, cw), mode="bilinear", align_corners=False)
            # Morphological closing fills tiny interior YOLO-seg holes (arms, fabric folds) without growing edges.
            if close_r > 0:
                mask = _morph_mask(_morph_mask(mask, close_r, dilate=True), close_r, dilate=False)
            # Exclude any distinct neighboring person's mask before dilating so silhouettes don't bleed.
            if len(det_boxes) > 1:
                for oi, obox in enumerate(det_boxes):
                    if oi == best or overlap[oi] >= 0.35:
                        continue
                    om = res.masks.data[oi].float()[None, None]
                    if om.shape[-2:] != (ch, cw):
                        om = F.interpolate(om, size=(ch, cw), mode="bilinear", align_corners=False)
                    mask = (mask * (1.0 - om.clamp(0.0, 1.0))).clamp(0.0, 1.0)
            masks[i] = _morph_mask(mask, dilation, dilate=True)[0].to("cpu", torch.float16)
            del mask
        del bgr, results
    if all(mask is None for mask in masks):
        return None

    segs = _segments(n, cuts)
    # Propagate silhouettes forward and backward within each shot segment with cached DIS optical flow.
    if any(m is None for m in masks):
        import cv2

        scale = min(1.0, 384 / max(ch, cw))
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        gray_cache: dict[int, np.ndarray] = {}
        base_grid = F.affine_grid(torch.eye(2, 3)[None], (1, 1, ch, cw), align_corners=False)

        def _get_g(idx: int) -> np.ndarray:
            g = gray_cache.get(idx)
            if g is None:
                g = _gray_frame(crops[idx], scale)
                gray_cache[idx] = g
            return g

        def _warp_mask(src_mask: torch.Tensor, src_i: int, dst_i: int) -> torch.Tensor:
            flow = torch.from_numpy(dis.calc(_get_g(dst_i), _get_g(src_i), None)).movedim(-1, 0)[None]
            fh, fw = flow.shape[-2:]
            flow = F.interpolate(flow, size=(ch, cw), mode="bilinear", align_corners=False)
            grid = base_grid + torch.stack((flow[:, 0] * 2 / fw, flow[:, 1] * 2 / fh), dim=-1)
            return F.grid_sample(src_mask[None].float(), grid, padding_mode="border", align_corners=False)[0].to(torch.float16)

        for a, b in segs:
            for i in range(a + 1, b):
                if masks[i] is None and masks[i - 1] is not None:
                    masks[i] = _warp_mask(masks[i - 1], i - 1, i)
            for i in range(b - 2, a - 1, -1):
                if masks[i] is None and masks[i + 1] is not None:
                    masks[i] = _warp_mask(masks[i + 1], i + 1, i)
        gray_cache.clear()

    seen = [i for i, mask in enumerate(masks) if mask is not None]
    stacked = torch.stack([masks[min(seen, key=lambda j: abs(j - i))] for i in range(n)])
    # Light 3-frame temporal edge smoothing suppresses 1-frame YOLO-seg silhouette chatter,
    # restricted to within-shot frames and gated on adjacent-frame mask overlap so hard cuts never ghost.
    if n >= 3:
        sf = stacked.float()
        smoothed = sf.clone()
        any_smoothed = False
        for a, b in segs:
            if b - a < 3:
                continue
            seg_sf = sf[a:b]
            bin_m = (seg_sf > 0.5)
            inter_prev = (bin_m[1:-1] & bin_m[:-2]).sum(dim=(1, 2, 3)).float()
            union_prev = (bin_m[1:-1] | bin_m[:-2]).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
            inter_next = (bin_m[1:-1] & bin_m[2:]).sum(dim=(1, 2, 3)).float()
            union_next = (bin_m[1:-1] | bin_m[2:]).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
            ok = ((inter_prev / union_prev) >= 0.5) & ((inter_next / union_next) >= 0.5)
            if ok.any():
                blended = 0.2 * seg_sf[:-2] + 0.6 * seg_sf[1:-1] + 0.2 * seg_sf[2:]
                smoothed[a + 1 : b - 1] = torch.where(ok.view(-1, 1, 1, 1), blended, seg_sf[1:-1])
                any_smoothed = True
        if any_smoothed:
            stacked = smoothed.to(torch.float16)
    return stacked


def crop_track_frames(images: torch.Tensor, transform: dict) -> torch.Tensor:
    """Sub-pixel crop+resize of every frame onto the canvas, batched on the compute device.

    Uses bicubic when upscaling small faces, bilinear for near-1:1 crops, and area prefiltering
    before grid_sample when downscaling >1.5x (e.g. Body Refiner on 1080p/4K frames) to prevent aliasing.
    """
    cw, ch = transform["canvas"]
    n, h, w, _ = images.shape
    device = model_management.get_torch_device()
    chunk = _reserve_vram(device, n, h * w * 12 + ch * cw * 20)
    out = torch.empty((n, ch, cw, 3), dtype=images.dtype, device=images.device)
    boxes = transform["boxes"]
    med_bw = float(np.median([b[2] for b in boxes])) if boxes else float(cw)
    med_bh = float(np.median([b[3] for b in boxes])) if boxes else float(ch)
    use_bicubic = med_bw < cw * 0.9 or med_bh < ch * 0.9
    mode = "bicubic" if use_bicubic else "bilinear"
    down_x = med_bw / max(float(cw), 1.0)
    down_y = med_bh / max(float(ch), 1.0)
    pre_w = max(cw, int(round(w / (down_x / 1.35)))) if down_x > 1.5 else w
    pre_h = max(ch, int(round(h / (down_y / 1.35)))) if down_y > 1.5 else h
    need_prefilter = (pre_w < w or pre_h < h) and pre_w >= 32 and pre_h >= 32
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        theta = torch.tensor(
            [[[bw / w, 0.0, (2.0 * x + bw) / w - 1.0], [0.0, bh / h, (2.0 * y + bh) / h - 1.0]]
             for x, y, bw, bh in boxes[c0:c1]],
            dtype=torch.float32, device=device,
        )
        src = images[c0:c1, ..., :3].to(device, non_blocking=True).movedim(-1, 1).float()
        if need_prefilter:
            src = F.interpolate(src, size=(pre_h, pre_w), mode="area")
        grid = F.affine_grid(theta, (c1 - c0, 3, ch, cw), align_corners=False)
        crop = F.grid_sample(src, grid, mode=mode, padding_mode="border", align_corners=False)
        if use_bicubic:
            crop = crop.clamp(0.0, 1.0)
        out[c0:c1] = crop.movedim(1, -1).to(out.device, out.dtype)
    return out


def _gaussian_blur_mask(mask: torch.Tensor, feather: int) -> torch.Tensor:
    if feather <= 0:
        return mask
    k = 2 * int(feather) + 1
    shortest = min(mask.shape[-2], mask.shape[-1])
    if shortest <= k:
        k = max(3, int(shortest / 2) | 1)
    key = (k, mask.device, mask.dtype)
    cached = _GAUSSIAN_KERNEL_CACHE.get(key)
    if cached is None:
        sigma = max(k / 6.0, 0.5)
        x = torch.arange(k, device=mask.device, dtype=torch.float32) - k // 2
        g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).to(mask.dtype)
        cached = (g.view(1, 1, 1, k), g.view(1, 1, k, 1))
        if len(_GAUSSIAN_KERNEL_CACHE) >= 32:
            _GAUSSIAN_KERNEL_CACHE.clear()
        _GAUSSIAN_KERNEL_CACHE[key] = cached
    g_h, g_v = cached
    pad = k // 2
    m = F.conv2d(F.pad(mask, (pad, pad, 0, 0), mode="replicate"), g_h)
    m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="replicate"), g_v)
    return m


def _face_region_masks(ch: int, cw: int, face_rects, dilation: int, feather: int,
                       shape: str, device, grid=None, *, grow_percent: float = 0.0) -> torch.Tensor:
    """Build [N, 1, ch, cw] fractional-coverage ellipse or rect paste masks for a batch of face rects."""
    if shape == "ellipse" and torch.device(device).type == "cpu":
        native_m = native_accel.rasterize_ellipses_mask(ch, cw, face_rects, float(dilation), float(grow_percent))
        if native_m is not None:
            return _gaussian_blur_mask(native_m.unsqueeze(1), feather).clamp(0, 1)

    fx, fy, fwd, fhd = torch.tensor(face_rects, dtype=torch.float32, device=device).view(-1, 4, 1, 1).unbind(1)
    if grow_percent > 0.0:
        dil = fhd * (float(grow_percent) / 100.0)
    else:
        dil = float(dilation)
    fx = fx - dil
    fy = fy - dil
    fwd = fwd + 2.0 * dil
    fhd = fhd + 2.0 * dil
    if grid is None:
        yy = torch.arange(ch, device=device, dtype=torch.float32).view(1, -1, 1)
        xx = torch.arange(cw, device=device, dtype=torch.float32).view(1, 1, -1)
    else:
        yy, xx = grid

    if shape == "ellipse":
        cx = fx + fwd * 0.5
        cy = fy + fhd * 0.5
        rx = (fwd * 0.5).clamp_min(1.0)
        ry = (fhd * 0.5).clamp_min(1.0)
        radius = torch.sqrt(((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2)
        signed_px = (1.0 - radius) * torch.minimum(rx, ry)
        m = (signed_px + 0.5).clamp(0.0, 1.0)
    else:
        cov_x = (torch.minimum(xx + 1.0, fx + fwd) - torch.maximum(xx, fx)).clamp(0.0, 1.0)
        cov_y = (torch.minimum(yy + 1.0, fy + fhd) - torch.maximum(yy, fy)).clamp(0.0, 1.0)
        m = cov_y * cov_x

    return _gaussian_blur_mask(m.unsqueeze(1).float(), feather).clamp(0, 1)


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp_min(0.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * (c.clamp_min(0.0031308) ** (1.0 / 2.4)) - 0.055)


def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert [N, C, H, W] sRGB in [0, 1] to CIELAB (D65)."""
    lin = _srgb_to_linear(rgb.clamp(0.0, 1.0))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    delta = 6.0 / 29.0
    t_cube = delta ** 3
    def _f(v):
        return torch.where(v > t_cube, v.clamp_min(t_cube) ** (1.0 / 3.0), v / (3.0 * delta * delta) + 4.0 / 29.0)
    fx, fy, fz = _f(x), _f(y), _f(z)
    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.cat((l_ch, a_ch, b_ch), dim=1)


def _lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert [N, 3, H, W] CIELAB (D65) back to sRGB in [0, 1]."""
    fy = (lab[:, 0:1] + 16.0) / 116.0
    fx = fy + lab[:, 1:2] / 500.0
    fz = fy - lab[:, 2:3] / 200.0
    delta = 6.0 / 29.0
    def _finv(v):
        return torch.where(v > delta, v ** 3, 3.0 * delta * delta * (v - 4.0 / 29.0))
    x = 0.95047 * _finv(fx)
    y = _finv(fy)
    z = 1.08883 * _finv(fz)
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(torch.cat((r, g, b), dim=1)).clamp(0.0, 1.0)


def _morph_mask(mask: torch.Tensor, radius: int, *, dilate: bool) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * int(radius) + 1
    if dilate:
        return F.max_pool2d(mask, kernel_size=k, stride=1, padding=radius)
    return -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=radius)


def _local_lab_color_match(original_nchw: torch.Tensor, processed_nchw: torch.Tensor,
                           mask_nchw: torch.Tensor, strength: float) -> torch.Tensor:
    """Match processed crop colors to original inside a narrow LAB boundary ring (from Ultimate-Face-Fix)."""
    if strength <= 0.0:
        return processed_nchw
    active = (mask_nchw > 0.35).float()
    area = float(active.sum(dim=(1, 2, 3)).mean().item())
    radius = max(2, min(16, int(round(max(area, 1.0) ** 0.25))))
    ring = (_morph_mask(active, radius, dilate=True) - _morph_mask(active, radius, dilate=False)).clamp(0.0, 1.0)
    fallback = (mask_nchw > 0.1).float()
    use_ring = (ring.sum(dim=(2, 3), keepdim=True) >= 16.0).float()
    w = ring * use_ring + fallback * (1.0 - use_ring)
    wsum = w.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    orig_lab = _rgb_to_lab(original_nchw)
    proc_lab = _rgb_to_lab(processed_nchw)
    omu = (orig_lab * w).sum(dim=(2, 3), keepdim=True) / wsum
    pmu = (proc_lab * w).sum(dim=(2, 3), keepdim=True) / wsum
    osd = (((orig_lab - omu) ** 2 * w).sum(dim=(2, 3), keepdim=True) / wsum).sqrt().clamp_min(1e-4)
    psd = (((proc_lab - pmu) ** 2 * w).sum(dim=(2, 3), keepdim=True) / wsum).sqrt().clamp_min(1e-4)
    scale = (osd / psd).clamp(0.75, 1.25)
    adj_lab = (proc_lab - pmu) * scale + omu
    return _lab_to_rgb(proc_lab.lerp(adj_lab, float(strength)))


def _remove_residual_bias(delta_nchw: torch.Tensor, mask_nchw: torch.Tensor, amount: float) -> torch.Tensor:
    """Remove patch-wide residual per-channel DC bias without touching absolute source pixels."""
    if amount <= 0.0:
        return delta_nchw
    w = mask_nchw.clamp(0.0, 1.0)
    wsum = w.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    mean = (delta_nchw * w).sum(dim=(2, 3), keepdim=True) / wsum
    return delta_nchw - mean * float(amount)


def _multiband_blend_nchw(original: torch.Tensor, processed: torch.Tensor,
                          alpha: torch.Tensor, levels: int = 4) -> torch.Tensor:
    """Laplacian pyramid multiband blend on [N, 3, H, W] tensors (from Ultimate-Face-Fix)."""
    og, pg, ag = [original], [processed], [alpha]
    for _ in range(max(1, levels) - 1):
        if min(og[-1].shape[-2:]) <= 8:
            break
        nh, nw = max(1, og[-1].shape[-2] // 2), max(1, og[-1].shape[-1] // 2)
        og.append(F.interpolate(og[-1], size=(nh, nw), mode="bilinear", align_corners=False, antialias=True))
        pg.append(F.interpolate(pg[-1], size=(nh, nw), mode="bilinear", align_corners=False, antialias=True))
        ag.append(F.interpolate(ag[-1], size=(nh, nw), mode="bilinear", align_corners=False, antialias=True))
    ol, pl = [], []
    for i in range(len(og) - 1):
        sz = og[i].shape[-2:]
        ol.append(og[i] - F.interpolate(og[i + 1], size=sz, mode="bilinear", align_corners=False))
        pl.append(pg[i] - F.interpolate(pg[i + 1], size=sz, mode="bilinear", align_corners=False))
    ol.append(og[-1])
    pl.append(pg[-1])
    bl = [o * (1.0 - a) + p * a for o, p, a in zip(ol, pl, ag)]
    res = bl[-1]
    for i in range(len(bl) - 2, -1, -1):
        res = F.interpolate(res, size=bl[i].shape[-2:], mode="bilinear", align_corners=False) + bl[i]
    # Keep multiband output strictly bounded inside the alpha support without amplifying faint feather tails.
    gate = (alpha * 4.0).clamp(0.0, 1.0)
    return torch.lerp(original, res.clamp(0.0, 1.0), gate)


def _prefilter_for_warp(tensor_nchw: torch.Tensor, boxes_chunk) -> torch.Tensor:
    """Area-downsample canvas tensors before grid_sample to prevent aliasing on downscaled faces."""
    ch, cw = int(tensor_nchw.shape[-2]), int(tensor_nchw.shape[-1])
    max_bw = max((float(b[2]) for b in boxes_chunk), default=float(cw))
    max_bh = max((float(b[3]) for b in boxes_chunk), default=float(ch))
    if cw > max_bw * 2.25 or ch > max_bh * 2.25:
        factor = 2.0
    elif cw > max_bw * 1.45 or ch > max_bh * 1.45:
        factor = 1.35
    else:
        return tensor_nchw
    tw = max(32, min(cw, int(round(max_bw * factor))))
    th = max(32, min(ch, int(round(max_bh * factor))))
    if tw >= cw and th >= ch:
        return tensor_nchw
    return F.interpolate(tensor_nchw, size=(th, tw), mode="area")


def _feather_mask(h: int, w: int, feather: int, device, dtype) -> torch.Tensor:
    f = int(max(0, min(feather, min(h, w) // 2 - 1)))
    key = (int(h), int(w), f, device, dtype)
    cached = _FEATHER_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    m = torch.ones((h, w), device=device, dtype=dtype)
    if f > 0:
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0, np.pi, f, device=device, dtype=dtype)))
        m[:f, :] *= ramp.unsqueeze(1)
        m[-f:, :] *= ramp.flip(0).unsqueeze(1)
        m[:, :f] *= ramp.unsqueeze(0)
        m[:, -f:] *= ramp.flip(0).unsqueeze(0)
    if len(_FEATHER_MASK_CACHE) >= 32:
        _FEATHER_MASK_CACHE.clear()
    _FEATHER_MASK_CACHE[key] = m
    return m


def _build_paste_masks(
    ch: int,
    cw: int,
    rects,
    paste_region: str,
    mask_dilation: int,
    f_can: int,
    dev,
    mask_grid,
    hulls=None,
    semantic_masks=None,
    mask_grow_percent: float = 0.0,
    constrain_semantic_to_face: bool = False,
) -> torch.Tensor:
    n = len(rects)
    border_f = max(int(f_can), min(ch, cw) // 16)
    border_taper = _feather_mask(ch, cw, border_f, dev, torch.float32).view(1, 1, ch, cw)
    if paste_region == "full_crop":
        return border_taper.expand(n, 1, ch, cw)
    if paste_region == "face_semantic" and semantic_masks is not None:
        sem = semantic_masks.to(dev, torch.float32)
        if constrain_semantic_to_face:
            # Restrict face semantic masks to the target face neighborhood so exposed body skin,
            # neck/clothing, or neighboring faces inside the 2.5x crop are never pasted over.
            gate_dil = max(int(mask_dilation), 8)
            gate = _face_region_masks(
                ch, cw, rects, gate_dil, max(4, f_can), "ellipse", dev,
                grid=mask_grid, grow_percent=max(float(mask_grow_percent), 20.0),
            )
            sem = (sem * gate).clamp(0.0, 1.0)
        m = _gaussian_blur_mask(sem, f_can).clamp(0.0, 1.0)
        return (m * border_taper).clamp(0.0, 1.0)
    if paste_region in ("face_hull", "face_semantic") and hulls is not None:
        m = _hull_region_masks(ch, cw, hulls, rects, int(mask_dilation), f_can, dev)
        return (m * border_taper).clamp(0.0, 1.0)
    shape = "ellipse" if paste_region in ("face_ellipse", "face_hull", "face_semantic") else "rect"
    m = _face_region_masks(
        ch, cw, rects, int(mask_dilation), f_can, shape, dev,
        grid=mask_grid, grow_percent=mask_grow_percent,
    )
    return (m * border_taper).clamp(0.0, 1.0)


def _feather_canvas_radius(transform: dict, n_total: int, feather: int, feather_percent: float) -> int:
    cw, ch = transform["canvas"]
    boxes = transform["boxes"]
    face_rects = transform.get("face_rect")
    fh_ref = float(np.median([r[3] for r in face_rects[:n_total]])) if (face_rects and n_total) else float(ch)
    if feather_percent > 0.0 and face_rects:
        return max(1, min(int(round(fh_ref * float(feather_percent) / 100.0)), ch // 3))
    if int(feather) <= 0:
        return 0
    bh_ref = float(np.median([b[3] for b in boxes[:n_total]])) if n_total else float(ch)
    raw = int(round(feather * (ch / max(bh_ref, 1.0))))
    # Keep feather smooth on close-ups (floor >=8% face height) while capping tiny distant faces (<=16%).
    if face_rects:
        min_r = max(2, int(round(fh_ref * 0.08)))
        max_r = min(ch // 3, max(4, int(round(fh_ref * 0.16))))
        return max(1, min(max(raw, min_r), max_r))
    return max(1, min(raw, ch // 3))


def _effective_mask_dilation(transform: dict, n_total: int, mask_dilation: int, mask_grow_percent: float) -> int:
    """Scale pixel dilation with canvas size relative to 512px and cap by face height."""
    if mask_grow_percent > 0.0 or int(mask_dilation) <= 0:
        return int(mask_dilation)
    cw, ch = transform["canvas"]
    scaled = int(round(float(mask_dilation) * (min(cw, ch) / 512.0)))
    face_rects = transform.get("face_rect")
    if face_rects and n_total:
        fh_ref = float(np.median([r[3] for r in face_rects[:n_total]]))
        return max(0, min(scaled, max(2, int(round(fh_ref * 0.20)))))
    return max(0, scaled)


def _source_face_box(transform: dict, i: int) -> tuple[float, float, float, float]:
    """Return face bbox (x0, y0, x1, y1) in source-frame pixel coordinates for local frame index i."""
    bx, by, bw, bh = transform["boxes"][i]
    cw, ch = transform["canvas"]
    face_rects = transform.get("face_rect")
    if face_rects and i < len(face_rects):
        rx, ry, rw, rh = face_rects[i]
        sx0 = bx + rx * (bw / max(float(cw), 1.0))
        sy0 = by + ry * (bh / max(float(ch), 1.0))
        sx1 = sx0 + rw * (bw / max(float(cw), 1.0))
        sy1 = sy0 + rh * (bh / max(float(ch), 1.0))
        return (sx0, sy0, sx1, sy1)
    return (bx + bw * 0.25, by + bh * 0.25, bx + bw * 0.75, by + bh * 0.75)


def _tensor_to_bgr_u8(tensor: torch.Tensor) -> np.ndarray:
    """Convert an RGB/RGBA [..., H, W, C] float tensor to contiguous BGR uint8, using Rust SIMD on CPU."""
    t = tensor.detach()
    if t.device.type == "cpu" and t.dtype == torch.float32 and t.is_contiguous() and t.shape[-1] in (3, 4):
        fast = native_accel.rgb_f32_to_bgr_u8(t)
        if fast is not None:
            return fast
    return t[..., :3].clamp(0, 1).mul(255).round().to(torch.uint8).flip(-1).cpu().numpy()


def _voronoi_track_weights(
    face_boxes_per_track: list[list[tuple[float, float, float, float] | None]],
    rx0: int,
    ry0: int,
    rw: int,
    rh: int,
    device,
    *,
    transition_px: float = 6.0,
) -> list[torch.Tensor]:
    """Compute smooth, symmetric exclusive Voronoi ownership weights [N, 1, rh, rw] for competing faces.

    Uses signed pixel distance outside each face's ellipse with O(T) two-smallest tracking so the
    midline sits equidistant between face boundaries with a uniform pixel feather regardless of
    face size ratio. Dispatches to AVX2+FMA Rust on CPU and fused O(T) ops on GPU.
    """
    n_tracks = len(face_boxes_per_track)
    n_frames = len(face_boxes_per_track[0]) if n_tracks else 0
    if n_tracks <= 1 or n_frames == 0:
        return [torch.ones((n_frames, 1, rh, rw), dtype=torch.float32, device=device) for _ in range(n_tracks)]

    if torch.device(device).type == "cpu":
        native = native_accel.voronoi_track_weights(
            face_boxes_per_track, rx0, ry0, rw, rh, transition_px=transition_px,
        )
        if native is not None:
            return native

    yy = torch.arange(ry0, ry0 + rh, device=device, dtype=torch.float32).view(1, rh, 1) + 0.5
    xx = torch.arange(rx0, rx0 + rw, device=device, dtype=torch.float32).view(1, 1, rw) + 0.5
    dists = []
    d1 = torch.full((n_frames, rh, rw), 1e6, device=device, dtype=torch.float32)
    d2 = torch.full_like(d1, 1e6)
    for t_boxes in face_boxes_per_track:
        cx_l, cy_l, rx_l, ry_l, rmin_l, active_l = [], [], [], [], [], []
        for b in t_boxes:
            if b is None:
                cx_l.append(0.0)
                cy_l.append(0.0)
                rx_l.append(1.0)
                ry_l.append(1.0)
                rmin_l.append(1.0)
                active_l.append(False)
            else:
                x0, y0, x1, y1 = b
                rx = max((x1 - x0) * 0.5, 4.0)
                ry = max((y1 - y0) * 0.5, 4.0)
                cx_l.append((x0 + x1) * 0.5)
                cy_l.append((y0 + y1) * 0.5)
                rx_l.append(rx)
                ry_l.append(ry)
                rmin_l.append(min(rx, ry))
                active_l.append(True)
        cx_t = torch.tensor(cx_l, device=device, dtype=torch.float32).view(n_frames, 1, 1)
        cy_t = torch.tensor(cy_l, device=device, dtype=torch.float32).view(n_frames, 1, 1)
        rx_t = torch.tensor(rx_l, device=device, dtype=torch.float32).view(n_frames, 1, 1)
        ry_t = torch.tensor(ry_l, device=device, dtype=torch.float32).view(n_frames, 1, 1)
        rmin_t = torch.tensor(rmin_l, device=device, dtype=torch.float32).view(n_frames, 1, 1)
        act_t = torch.tensor(active_l, device=device, dtype=torch.bool).view(n_frames, 1, 1)
        ell_d = torch.sqrt(((xx - cx_t) / rx_t) ** 2 + ((yy - cy_t) / ry_t) ** 2)
        signed_px = torch.where(act_t, (ell_d - 1.0) * rmin_t, torch.full_like(ell_d, 1e6))
        dists.append(signed_px)
        lt1 = signed_px < d1
        d2 = torch.where(lt1, d1, torch.minimum(d2, signed_px))
        d1 = torch.where(lt1, signed_px, d1)

    inv_2tau = 1.0 / (2.0 * max(float(transition_px), 1.0))
    weights_out: list[torch.Tensor] = []
    for d in dists:
        d_other = torch.where(d == d1, d2, d1)
        v = (0.5 + (d_other - d) * inv_2tau).clamp(0.0, 1.0)
        weights_out.append(v.unsqueeze(1))
    return weights_out


def _suppress_neighbor_faces_in_mask(
    mask_can: torch.Tensor,
    boxes_chunk,
    cw: int,
    ch: int,
    neighbor_src_boxes: list[list[tuple[float, float, float, float]]] | None,
    device,
    *,
    mask_grid=None,
) -> torch.Tensor:
    """Zero out neighboring faces inside a track's canvas mask before DC bias estimation.

    Fully on-device (zero GPU->CPU syncs). Falls back to the unsuppressed mask on any frame where
    suppression removes >75% of the mask (e.g. heavy overlap), preventing DC color-bias spikes.
    """
    if not neighbor_src_boxes or not any(neighbor_src_boxes):
        return mask_can
    n = int(mask_can.shape[0])
    # Skip GPU work completely if no neighbor actually intersects any frame's crop box.
    any_intersect = False
    for i in range(n):
        nbrs = neighbor_src_boxes[i]
        if not nbrs:
            continue
        bx, by, bw, bh = boxes_chunk[i]
        for nx0, ny0, nx1, ny1 in nbrs:
            if nx1 > bx and nx0 < bx + bw and ny1 > by and ny0 < by + bh:
                any_intersect = True
                break
        if any_intersect:
            break
    if not any_intersect:
        return mask_can
    if mask_grid is not None:
        yy = mask_grid[0].squeeze(0) + 0.5
        xx = mask_grid[1].squeeze(0) + 0.5
    else:
        yy = torch.arange(ch, device=device, dtype=torch.float32).view(ch, 1) + 0.5
        xx = torch.arange(cw, device=device, dtype=torch.float32).view(1, cw) + 0.5
    keep = torch.ones((n, 1, ch, cw), device=device, dtype=torch.float32)
    for i in range(n):
        nbrs = neighbor_src_boxes[i]
        if not nbrs:
            continue
        bx, by, bw, bh = boxes_chunk[i]
        sx, sy = float(cw) / max(bw, 1e-6), float(ch) / max(bh, 1e-6)
        k_i = keep[i, 0]
        for nx0, ny0, nx1, ny1 in nbrs:
            if nx1 <= bx or nx0 >= bx + bw or ny1 <= by or ny0 >= by + bh:
                continue
            cx = ((nx0 + nx1) * 0.5 - bx) * sx
            cy = ((ny0 + ny1) * 0.5 - by) * sy
            rx = max((nx1 - nx0) * 0.5 * sx, 2.0)
            ry = max((ny1 - ny0) * 0.5 * sy, 2.0)
            r = torch.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            k_i = torch.minimum(k_i, ((r - 0.90) / 0.20).clamp(0.0, 1.0))
        keep[i, 0] = k_i
    suppressed = mask_can * keep
    orig_sum = mask_can.sum(dim=(1, 2, 3), keepdim=True)
    supp_sum = suppressed.sum(dim=(1, 2, 3), keepdim=True)
    use_supp = supp_sum >= torch.maximum(torch.full_like(orig_sum, 32.0), orig_sum * 0.25)
    return torch.where(use_supp, suppressed, mask_can)


def _chunk_tracks_are_close(
    chunk_face_boxes: dict[int, list[tuple[float, float, float, float] | None]],
    active_t_ids: list[int],
    pad_frac: float = 1.0,
) -> bool:
    """Fast AABB proximity check: True iff any two active tracks come within padded face distance."""
    if len(active_t_ids) < 2:
        return False
    n = len(chunk_face_boxes[active_t_ids[0]])
    for k in range(n):
        active_b = []
        for ti in active_t_ids:
            b = chunk_face_boxes[ti][k]
            if b is not None:
                active_b.append(b)
        m = len(active_b)
        if m < 2:
            continue
        for i in range(m):
            ax0, ay0, ax1, ay1 = active_b[i]
            ap = max(ax1 - ax0, ay1 - ay0) * pad_frac + 16.0
            for j in range(i + 1, m):
                bx0, by0, bx1, by1 = active_b[j]
                bp = max(bx1 - bx0, by1 - by0) * pad_frac + 16.0
                pad = max(ap, bp)
                if ax0 - pad < bx1 and ax1 + pad > bx0 and ay0 - pad < by1 and ay1 + pad > by0:
                    return True
    return False


def _roi_bounds(boxes_list, w: int, h: int, pad: int) -> tuple[int, int, int, int] | None:
    """Integer union bounding box [rx0, ry0, rx1, ry1] clamped to [0, w] x [0, h], or None if empty."""
    xs0 = [b[0] for b in boxes_list]
    ys0 = [b[1] for b in boxes_list]
    xs1 = [b[0] + b[2] for b in boxes_list]
    ys1 = [b[1] + b[3] for b in boxes_list]
    if not xs0:
        return None
    rx0 = max(0, int(np.floor(min(xs0))) - pad)
    ry0 = max(0, int(np.floor(min(ys0))) - pad)
    rx1 = min(w, int(np.ceil(max(xs1))) + pad)
    ry1 = min(h, int(np.ceil(max(ys1))) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    return rx0, ry0, rx1, ry1


def stitch_track_frames(
    base_images: torch.Tensor,
    refined_crops: torch.Tensor,
    transform: dict,
    *,
    paste_region: str = "face_ellipse",
    mask_dilation: int = 16,
    mask_grow_percent: float = 0.0,
    feather: int = 6,
    feather_percent: float = 0.0,
    colour_match: float = 1.0,
    blend_mode: str = "alpha",
    blend: float = 1.0,
    hulls=None,
    semantic_masks=None,
    delta_crops: torch.Tensor | None = None,
    neighbor_face_boxes: list[list[tuple[float, float, float, float]]] | None = None,
    in_place: bool = False,
    constrain_semantic_to_face: bool = False,
) -> torch.Tensor:
    """Composite refined crops (or pure residual ``delta_crops``) back into base_images."""
    boxes = transform["boxes"]
    weights = transform.get("weights")
    face_rects = transform.get("face_rect")
    cw, ch = transform["canvas"]
    w, h = transform["src_size"]
    s0, _s1 = transform.get("frame_span", (0, base_images.shape[0]))
    src_tensor = delta_crops if delta_crops is not None else refined_crops
    n_total = min(len(boxes), src_tensor.shape[0], max(0, base_images.shape[0] - s0))

    dev = model_management.get_torch_device()
    dt = base_images.dtype
    out = base_images if (in_place and base_images.shape[-1] == 3) else base_images[..., :3].clone()
    if n_total <= 0:
        return out
    roi_pad = 16 if blend_mode == "multiband" else 2
    max_roi = _roi_bounds(boxes[:n_total], int(w), int(h), roi_pad)
    roi_px = (max_roi[2] - max_roi[0]) * (max_roi[3] - max_roi[1]) if max_roi is not None else int(h) * int(w)
    chunk = _reserve_vram(dev, n_total, roi_px * 80 + ch * cw * 16)
    mask_grid = (
        (torch.arange(ch, device=dev, dtype=torch.float32).view(1, -1, 1),
         torch.arange(cw, device=dev, dtype=torch.float32).view(1, 1, -1))
        if paste_region != "full_crop" else None
    )
    f_can = _feather_canvas_radius(transform, n_total, feather, feather_percent)
    eff_dilation = _effective_mask_dilation(transform, n_total, mask_dilation, mask_grow_percent)

    for c0 in range(0, n_total, chunk):
        c1 = min(c0 + chunk, n_total)
        n = c1 - c0
        wv = [float(blend) * (float(weights[i]) if weights is not None and i < len(weights) else 1.0)
              for i in range(c0, c1)]
        if max(wv, default=0.0) <= 0.0:
            continue
        roi = _roi_bounds(boxes[c0:c1], int(w), int(h), roi_pad)
        if roi is None:
            continue
        rx0, ry0, rx1, ry1 = roi
        rw, rh = rx1 - rx0, ry1 - ry0

        rects = [face_rects[i] if face_rects and i < len(face_rects)
                 else (cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5) for i in range(c0, c1)]
        mask_can = _build_paste_masks(
            ch, cw, rects, paste_region, eff_dilation, f_can, dev, mask_grid,
            hulls=hulls[c0:c1] if hulls is not None else None,
            semantic_masks=semantic_masks[c0:c1] if semantic_masks is not None else None,
            mask_grow_percent=mask_grow_percent,
            constrain_semantic_to_face=constrain_semantic_to_face,
        )
        nbr_chunk = neighbor_face_boxes[c0:c1] if neighbor_face_boxes is not None else None
        if nbr_chunk is not None:
            mask_can = _suppress_neighbor_faces_in_mask(mask_can, boxes[c0:c1], cw, ch, nbr_chunk, dev, mask_grid=mask_grid)

        th = torch.tensor(
            [[[rw / bw, 0.0, (2.0 * rx0 + rw - 2.0 * x) / bw - 1.0],
              [0.0, rh / bh, (2.0 * ry0 + rh - 2.0 * y) / bh - 1.0]]
             for x, y, bw, bh in boxes[c0:c1]],
            dtype=torch.float32, device=dev,
        )
        grid = F.affine_grid(th, (n, 4, rh, rw), align_corners=False)
        wv_t = torch.tensor(wv, device=dev, dtype=torch.float32).view(n, 1, 1, 1)
        base_nchw = out[s0 + c0 : s0 + c1, ry0:ry1, rx0:rx1].to(dev, non_blocking=True).movedim(-1, 1).float()

        vor_w = None
        if nbr_chunk is not None and any(nbr_chunk):
            self_boxes = [_source_face_box(transform, i) for i in range(c0, c1)]
            max_nbrs = max((len(nb) for nb in nbr_chunk), default=0)
            if max_nbrs > 0:
                per_t = [self_boxes] + [
                    [nbr_chunk[k][ni] if ni < len(nbr_chunk[k]) else None for k in range(n)]
                    for ni in range(max_nbrs)
                ]
                vor_w = _voronoi_track_weights(per_t, rx0, ry0, rw, rh, dev)[0]

        if delta_crops is not None:
            # Residual-only transfer: never warp absolute pixels back over the untouched source.
            d_can = delta_crops[c0:c1, ..., :3].to(dev, non_blocking=True).movedim(-1, 1).float()
            d_can = _remove_residual_bias(d_can, mask_can, float(colour_match))
            # Zero unmasked surround residuals before prefiltering/warping so background/body noise
            # in the 2.5x crop cannot bleed across the mask boundary during downscale or multiband pyramid.
            d_can = d_can * (mask_can * 8.0).clamp(0.0, 1.0)
            dm_warp = _prefilter_for_warp(torch.cat((d_can, mask_can), dim=1), boxes[c0:c1])
            dm_nchw = F.grid_sample(dm_warp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            delta_nchw = dm_nchw[:, :3]
            mm_nchw = dm_nchw[:, 3:4].clamp(0, 1) * wv_t
            if vor_w is not None:
                mm_nchw = mm_nchw * vor_w
            if blend_mode == "multiband":
                mb_delta = delta_nchw * (mm_nchw * 8.0).clamp(0.0, 1.0)
                composed = _multiband_blend_nchw(base_nchw, (base_nchw + mb_delta).clamp(0.0, 1.0), mm_nchw)
            else:
                composed = (base_nchw + delta_nchw * mm_nchw).clamp(0.0, 1.0)
        else:
            patch_can = refined_crops[c0:c1, ..., :3].to(dev, non_blocking=True).movedim(-1, 1).float()
            pm_warp = _prefilter_for_warp(torch.cat((patch_can, mask_can), dim=1), boxes[c0:c1])
            pm_nchw = F.grid_sample(pm_warp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            patch_nchw = pm_nchw[:, :3]
            m_nchw = pm_nchw[:, 3:4].clamp(0, 1)
            if vor_w is not None:
                m_nchw = m_nchw * vor_w
            mm_nchw = m_nchw * wv_t
            if colour_match > 0.0:
                patch_nchw = _local_lab_color_match(base_nchw, patch_nchw, m_nchw, float(colour_match))
            if blend_mode == "multiband":
                composed = _multiband_blend_nchw(base_nchw, patch_nchw, mm_nchw)
            else:
                composed = torch.lerp(base_nchw, patch_nchw, mm_nchw).clamp(0.0, 1.0)

        out[s0 + c0 : s0 + c1, ry0:ry1, rx0:rx1] = composed.movedim(1, -1).to(out.device, dt)

    return out


def stitch_residual_tracks(
    base_images: torch.Tensor,
    delta_list: list[torch.Tensor],
    transforms: list[dict],
    *,
    paste_region: str = "face_ellipse",
    mask_dilation: int = 16,
    mask_grow_percent: float = 0.0,
    feather: int = 6,
    feather_percent: float = 0.0,
    colour_match: float = 1.0,
    blend_mode: str = "alpha",
    blend: float = 1.0,
    hulls_list: list | None = None,
    semantic_list: list | None = None,
    in_place: bool = False,
    constrain_semantic_to_face: bool = False,
) -> torch.Tensor:
    """Symmetrically accumulate residual deltas from multiple tracks (delta_accum / weight_accum)."""
    if not transforms:
        return base_images
    if len(transforms) == 1:
        return stitch_track_frames(
            base_images, delta_list[0], transforms[0],
            paste_region=paste_region, mask_dilation=mask_dilation,
            mask_grow_percent=mask_grow_percent, feather=feather,
            feather_percent=feather_percent, colour_match=colour_match,
            blend_mode=blend_mode, blend=blend,
            hulls=hulls_list[0] if hulls_list else None,
            semantic_masks=semantic_list[0] if semantic_list else None,
            delta_crops=delta_list[0],
            in_place=in_place,
            constrain_semantic_to_face=constrain_semantic_to_face,
        )

    dev = model_management.get_torch_device()
    dt = base_images.dtype
    n_total, h, w = int(base_images.shape[0]), int(base_images.shape[1]), int(base_images.shape[2])
    out = base_images if (in_place and base_images.shape[-1] == 3) else base_images[..., :3].clone()
    roi_pad = 16 if blend_mode == "multiband" else 2
    spans = []
    all_boxes = []
    for tr, dc in zip(transforms, delta_list):
        s0, s1 = tr.get("frame_span", (0, len(tr["boxes"])))
        s1 = min(s1, s0 + len(tr["boxes"]), s0 + int(dc.shape[0]), n_total)
        spans.append((s0, s1))
        if s1 > s0:
            all_boxes.extend(tr["boxes"][: s1 - s0])
    max_roi = _roi_bounds(all_boxes, w, h, roi_pad)
    roi_px = (max_roi[2] - max_roi[0]) * (max_roi[3] - max_roi[1]) if max_roi is not None else h * w
    chunk = _reserve_vram(dev, n_total, roi_px * 96)

    grid_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    f_cans = [_feather_canvas_radius(tr, len(tr["boxes"]), feather, feather_percent) for tr in transforms]
    eff_dils = [_effective_mask_dilation(tr, len(tr["boxes"]), mask_dilation, mask_grow_percent) for tr in transforms]

    for c0 in range(0, n_total, chunk):
        c1 = min(c0 + chunk, n_total)
        n = c1 - c0
        active_slices = []
        active_boxes = []
        for ti, tr in enumerate(transforms):
            s0, s1 = spans[ti]
            o0, o1 = max(c0, s0), min(c1, s1)
            if o1 <= o0:
                active_slices.append(None)
                continue
            lo0, lo1 = o0 - s0, o1 - s0
            tr_w = tr.get("weights")
            wv = [float(blend) * (float(tr_w[i]) if tr_w is not None and i < len(tr_w) else 1.0)
                  for i in range(lo0, lo1)]
            if max(wv, default=0.0) <= 0.0:
                active_slices.append(None)
                continue
            active_slices.append((o0 - c0, o1 - c0, lo0, lo1, wv))
            active_boxes.extend(tr["boxes"][lo0:lo1])
        if not active_boxes:
            continue
        roi = _roi_bounds(active_boxes, w, h, roi_pad)
        if roi is None:
            continue
        rx0, ry0, rx1, ry1 = roi
        rw, rh = rx1 - rx0, ry1 - ry0

        # Build per-track source face boxes for exclusive Voronoi partitioning so close faces never
        # bleed uncorrelated residuals or noise onto each other.
        active_t_ids = [ti for ti, sl in enumerate(active_slices) if sl is not None]
        chunk_face_boxes: dict[int, list[tuple[float, float, float, float] | None]] = {}
        for ti in active_t_ids:
            co0, co1, lo0, lo1, wv = active_slices[ti]
            tr = transforms[ti]
            fboxes: list[tuple[float, float, float, float] | None] = [None] * n
            for k, loc_i in enumerate(range(lo0, lo1)):
                if wv[k] > 0.0:
                    fboxes[co0 + k] = _source_face_box(tr, loc_i)
            chunk_face_boxes[ti] = fboxes
        vor_weights: dict[int, torch.Tensor] = {}
        tracks_close = _chunk_tracks_are_close(chunk_face_boxes, active_t_ids)
        if tracks_close:
            vw_list = _voronoi_track_weights(
                [chunk_face_boxes[ti] for ti in active_t_ids], rx0, ry0, rw, rh, dev,
            )
            for ti, vw in zip(active_t_ids, vw_list):
                vor_weights[ti] = vw

        base_nchw = out[c0:c1, ry0:ry1, rx0:rx1].to(dev, non_blocking=True).movedim(-1, 1).float()
        delta_accum = torch.zeros_like(base_nchw)
        weight_accum = torch.zeros((n, 1, rh, rw), dtype=torch.float32, device=dev)
        max_raw_accum = torch.zeros_like(weight_accum)

        for ti, (delta_crops, transform) in enumerate(zip(delta_list, transforms)):
            sl = active_slices[ti]
            if sl is None:
                continue
            co0, co1, lo0, lo1, wv = sl
            m = lo1 - lo0
            cw, ch = transform["canvas"]
            boxes = transform["boxes"]
            face_rects = transform.get("face_rect")
            f_can = f_cans[ti]
            if paste_region != "full_crop":
                mask_grid = grid_cache.get((ch, cw))
                if mask_grid is None:
                    mask_grid = (
                        torch.arange(ch, device=dev, dtype=torch.float32).view(1, -1, 1),
                        torch.arange(cw, device=dev, dtype=torch.float32).view(1, 1, -1),
                    )
                    grid_cache[(ch, cw)] = mask_grid
            else:
                mask_grid = None
            rects = [face_rects[i] if face_rects and i < len(face_rects)
                     else (cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5) for i in range(lo0, lo1)]
            mask_can = _build_paste_masks(
                ch, cw, rects, paste_region, eff_dils[ti], f_can, dev, mask_grid,
                hulls=hulls_list[ti][lo0:lo1] if (hulls_list and hulls_list[ti] is not None) else None,
                semantic_masks=semantic_list[ti][lo0:lo1] if (semantic_list and semantic_list[ti] is not None) else None,
                mask_grow_percent=mask_grow_percent,
                constrain_semantic_to_face=constrain_semantic_to_face,
            )
            if tracks_close:
                # Suppress distinct neighboring faces inside this track's canvas mask before DC bias estimation.
                self_fb = chunk_face_boxes[ti]
                nbrs_per_frame = []
                for k in range(m):
                    sb = self_fb[co0 + k]
                    frame_nbrs = []
                    for oj in active_t_ids:
                        if oj == ti:
                            continue
                        ob = chunk_face_boxes[oj][co0 + k]
                        if ob is not None and (sb is None or _iou(sb, ob) < 0.85):
                            frame_nbrs.append(ob)
                    nbrs_per_frame.append(frame_nbrs)
                bias_mask = _suppress_neighbor_faces_in_mask(mask_can, boxes[lo0:lo1], cw, ch, nbrs_per_frame, dev, mask_grid=mask_grid)
            else:
                bias_mask = mask_can
            d_can = delta_crops[lo0:lo1, ..., :3].to(dev, non_blocking=True).movedim(-1, 1).float()
            d_can = _remove_residual_bias(d_can, bias_mask, float(colour_match))
            d_can = d_can * (mask_can * 8.0).clamp(0.0, 1.0)

            th = torch.tensor(
                [[[rw / bw, 0.0, (2.0 * rx0 + rw - 2.0 * x) / bw - 1.0],
                  [0.0, rh / bh, (2.0 * ry0 + rh - 2.0 * y) / bh - 1.0]]
                 for x, y, bw, bh in boxes[lo0:lo1]],
                dtype=torch.float32, device=dev,
            )
            grid = F.affine_grid(th, (m, 4, rh, rw), align_corners=False)
            dm_warp = _prefilter_for_warp(torch.cat((d_can, mask_can), dim=1), boxes[lo0:lo1])
            dm_src = F.grid_sample(dm_warp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            d_src = dm_src[:, :3]
            m_src = dm_src[:, 3:4].clamp(0, 1)
            mw_raw = m_src * torch.tensor(wv, device=dev, dtype=torch.float32).view(m, 1, 1, 1)
            mw = mw_raw * vor_weights[ti][co0:co1] if ti in vor_weights else mw_raw
            delta_accum[co0:co1] += d_src * mw
            weight_accum[co0:co1] += mw
            max_raw_accum[co0:co1] = torch.maximum(max_raw_accum[co0:co1], mw_raw)

        eff_alpha = torch.minimum(weight_accum, max_raw_accum).clamp(0.0, 1.0)
        norm_delta = delta_accum / weight_accum.clamp_min(1e-7)
        if blend_mode == "multiband":
            mb_delta = norm_delta * (eff_alpha * 8.0).clamp(0.0, 1.0)
            composed = _multiband_blend_nchw(base_nchw, (base_nchw + mb_delta).clamp(0.0, 1.0), eff_alpha)
        else:
            composed = (base_nchw + norm_delta * eff_alpha).clamp(0.0, 1.0)
        out[c0:c1, ry0:ry1, rx0:rx1] = composed.movedim(1, -1).to(out.device, dt)

    return out


def _temporal_face_mask(detected: list[bool], latent_t: int, frame_weights: list[float] | None = None) -> torch.Tensor:
    """Map per-frame face detections/weights to a strictly binary H3 [1, 1, T, 1, 1] temporal noise mask.

    Always outputs 0.0 or 1.0: Tela's denoise kernel scales predicted velocity by the mask value, so
    fractional latent masks leave (1 - m) * sigma of un-denoised Gaussian noise in the latent. Smooth
    fade-in and close-up tapering are applied cleanly in pixel space during stitching instead.
    """
    # H3 packs 17k+5 frames into 5k+2 latents: the first latent of each 5-latent block holds one frame, the rest four.
    weights = torch.zeros((1, 1, latent_t, 1, 1), dtype=torch.float32)
    f0 = 0
    for ti in range(latent_t):
        f1 = f0 + (1 if ti % 5 == 0 else 4)
        if any(detected[f0:f1]):
            if frame_weights is not None:
                active = any(
                    float(frame_weights[i]) > 0.0
                    for i in range(f0, min(f1, len(frame_weights)))
                    if detected[i]
                )
                if active:
                    weights[0, 0, ti, 0, 0] = 1.0
            else:
                weights[0, 0, ti, 0, 0] = 1.0
        f0 = f1
    return weights


def _tracks_overlap(a: dict, b: dict) -> bool:
    """Return True if two tracks' crop boxes overlap on any frame."""
    for (ax, ay, aw, ah), (bx, by, bw, bh) in zip(a["boxes"], b["boxes"]):
        if ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by:
            return True
    return False


def _head_box_from_person(pbox, mask_pts=None):
    """Estimate a tight head bounding box at the crown of a detected person, adapting to framing aspect ratio."""
    x0, y0, x1, y1 = pbox
    pw, ph = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    # Adapt head proportion by person framing: full body (ar>=2.2) ~15%, seated/3-4 ~22%, waist-up/bust ~28%.
    ar = ph / pw
    if ar >= 2.2:
        head_frac = 0.15
    elif ar >= 1.3:
        head_frac = 0.15 + (2.2 - ar) * (0.09 / 0.9)
    else:
        head_frac = min(0.30, 0.24 + (1.3 - ar) * 0.08)
    hh = ph * head_frac
    hw = min(pw * 0.50, hh * 0.85)
    cx = (x0 + x1) * 0.5
    if mask_pts is not None:
        pts = np.asarray(mask_pts, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] >= 2:
            # Slice strictly above shoulders and use median x + crown spread for robustness.
            top_pts = pts[pts[:, 1] <= y0 + hh * 0.88]
            if top_pts.shape[0] >= 3:
                cx = float(np.median(top_pts[:, 0]))
                p10, p90 = np.percentile(top_pts[:, 0], (10.0, 90.0))
                crown_w = float(p90 - p10)
                if crown_w >= 4.0:
                    hw = max(hh * 0.55, min(hh * 1.05, crown_w * 1.15))
    return (cx - hw * 0.5, y0, cx + hw * 0.5, y0 + hh)


def _detect_person_heads(
    images: torch.Tensor,
    fallback_name: str,
    frame_indices: list[int],
    confidence: float = 0.35,
) -> dict[int, list[tuple[tuple[float, float, float, float], tuple[float, float, float, float], float]]]:
    """Run YOLO person/seg detector (class 0) on selected frames and return {fi: [(head_box, pbox, conf), ...]}."""
    person_heads: dict[int, list[tuple[tuple[float, float, float, float], tuple[float, float, float, float], float]]] = {}
    if not fallback_name or fallback_name == "none" or not frame_indices:
        return person_heads
    try:
        person_det = load_detector(fallback_name)
    except Exception as exc:
        logger.debug("[Mie-Tela] Fallback detector '%s' unavailable: %s", fallback_name, exc)
        return person_heads
    if not callable(getattr(person_det, "predict", None)):
        _release_detector_cache()
        return person_heads

    device = model_management.get_torch_device()
    n_idx = len(frame_indices)
    _, h, w, _ = images.shape
    on_cpu = images.device.type == "cpu"
    chunk = _reserve_vram(device, n_idx, h * w * (4 if on_cpu else 16))
    try:
        for c0 in range(0, n_idx, chunk):
            model_management.throw_exception_if_processing_interrupted()
            idx = frame_indices[c0 : c0 + chunk]
            if on_cpu:
                bgr = _tensor_to_bgr_u8(images[idx])
            else:
                bgr = images[idx, ..., :3].to(device, non_blocking=True).clamp(0, 1).mul(255).round()
                bgr = bgr.to(torch.uint8).flip(-1).cpu().numpy()
            prec = _yolo_precision_kwargs(person_det, device)
            results = person_det.predict(list(bgr), conf=float(confidence), classes=[0], device=str(device), verbose=False, **prec)
            for fi, res in zip(idx, results):
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().tolist()
                    cls_ids = res.boxes.cls.cpu().tolist() if res.boxes.cls is not None else [0] * len(xyxy)
                    confs = res.boxes.conf.cpu().tolist() if res.boxes.conf is not None else [1.0] * len(xyxy)
                    masks = getattr(res, "masks", None)
                    polys = getattr(masks, "xy", None) if masks is not None else None
                    # Filter strictly to class 0 (person); works identically for YOLOv8/v11/v26 seg & bbox models.
                    heads = []
                    for di, (b, cid, conf) in enumerate(zip(xyxy, cls_ids, confs)):
                        if int(cid) != 0:
                            continue
                        pbox = tuple(float(v) for v in b)
                        poly = polys[di] if (polys is not None and di < len(polys)) else None
                        heads.append((_head_box_from_person(pbox, poly), pbox, float(conf)))
                    if heads:
                        person_heads[fi] = heads
            del bgr, results
    finally:
        person_det = None
        _release_detector_cache()
    return person_heads


def _person_matches_existing_track(pbox, track_box) -> bool:
    """Return True if an existing face track lies inside this person's bounding box."""
    if track_box is None:
        return False
    pw = max(pbox[2] - pbox[0], 1.0)
    ph = max(pbox[3] - pbox[1], 1.0)
    mx, my = pw * 0.10, ph * 0.10
    tcx = (track_box[0] + track_box[2]) * 0.5
    tcy = (track_box[1] + track_box[3]) * 0.5
    return (pbox[0] - mx) <= tcx <= (pbox[2] + mx) and (pbox[1] - my) <= tcy <= (pbox[3] + my)


def _zoom_crop_upper_body(
    frame_rgb: torch.Tensor,
    pbox: tuple[float, float, float, float],
    device,
) -> tuple[np.ndarray, int, int, float] | None:
    """Extract and bicubic-upscale a person's upper-body crop for zoomed tiny-face detection."""
    h, w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    x0, y0, x1, y1 = pbox
    pw, ph = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    cx0 = max(0, int(round(x0 - pw * 0.20)))
    cx1 = min(w, int(round(x1 + pw * 0.20)))
    cy0 = max(0, int(round(y0 - ph * 0.05)))
    cy1 = min(h, int(round(y0 + ph * 0.42)))
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 6 or ch < 6:
        return None
    crop = frame_rgb[cy0:cy1, cx0:cx1, :3].to(device, non_blocking=True).movedim(-1, 0).unsqueeze(0).float()
    scale = max(1.0, 256.0 / float(min(cw, ch)))
    if scale > 1.0:
        crop = F.interpolate(
            crop,
            size=(max(16, int(round(ch * scale))), max(16, int(round(cw * scale)))),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)
    bgr = crop[0].movedim(0, -1).clamp(0, 1).mul(255).round().to(torch.uint8).flip(-1).cpu().numpy()
    return bgr, cx0, cy0, scale


def _filter_zoom_face_result(
    result,
    pbox: tuple[float, float, float, float],
    cx0: int,
    cy0: int,
    scale: float,
) -> tuple[tuple[float, float, float, float], float] | None:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return None
    x0, y0, x1, y1 = pbox
    pw, ph = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    xyxy = result.boxes.xyxy.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    for bi in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True):
        fx0, fy0, fx1, fy1 = xyxy[bi]
        if fx1 <= fx0 or fy1 <= fy0:
            continue
        bx0, by0, bx1, by1 = cx0 + fx0 / scale, cy0 + fy0 / scale, cx0 + fx1 / scale, cy0 + fy1 / scale
        fw, fh = bx1 - bx0, by1 - by0
        fcy = (by0 + by1) * 0.5
        # Guard against false-positive torso/body boxes: face must be face-proportioned and in upper body.
        if not (0.40 <= fw / max(fh, 1e-6) <= 2.4):
            continue
        if fcy > y0 + ph * 0.48 or fw > pw * 0.90:
            continue
        if ph >= pw * 1.2 and fh > ph * 0.48:
            continue
        return ((bx0, by0, bx1, by1), float(scores[bi]))
    return None


def _zoom_detect_face_in_person(
    frame_rgb: torch.Tensor,
    pbox: tuple[float, float, float, float],
    face_det,
    confidence: float,
    device,
) -> tuple[tuple[float, float, float, float], float] | None:
    """Crop and upscale a person's upper body and re-run face YOLO to snap tightly to a distant face."""
    prep = _zoom_crop_upper_body(frame_rgb, pbox, device)
    if prep is None:
        return None
    bgr, cx0, cy0, scale = prep
    prec = _yolo_precision_kwargs(face_det, device)
    res = face_det.predict([bgr], conf=max(0.10, float(confidence) * 0.5), device=str(device), verbose=False, **prec)
    return _filter_zoom_face_result(res[0] if res else None, pbox, cx0, cy0, scale)


def _has_unmatched_person_on_probe(
    images: torch.Tensor,
    existing_tracks: list[dict],
    fallback_name: str,
    confidence: float = 0.35,
    max_probes: int = 6,
) -> bool:
    """Fast keyframe probe: True iff a person detector spots any person not already covered by `existing_tracks`."""
    n_frames = int(images.shape[0])
    if n_frames <= 0 or not fallback_name or fallback_name == "none":
        return False
    probe_idx = sorted(set(np.linspace(0, n_frames - 1, min(n_frames, max_probes), dtype=int).tolist()))
    probed = _detect_person_heads(images, fallback_name, probe_idx, confidence=confidence)
    for fi, heads in probed.items():
        for _head_box, pbox, _conf in heads:
            if not any(_person_matches_existing_track(pbox, tr["boxes"][fi]) for tr in existing_tracks):
                return True
    return False


def _discover_fallback_person_tracks(
    images: torch.Tensor,
    existing_tracks: list[dict],
    fallback_name: str,
    detector_name: str | None = None,
    confidence: float = 0.35,
    min_face_frames: int = 3,
    cuts=None,
) -> list[dict]:
    """Build tight face/head tracks for distant people missed by full-frame face YOLO.

    Skips any person whose body box already contains a tracked face, runs batched zoomed face
    detection on unmatched people's upper bodies to snap to the actual face, and only falls back
    to the tight seg head box for truly ultra-distant, upright, non-cropped full-body silhouettes.
    """
    n_frames, src_h = int(images.shape[0]), int(images.shape[1])
    person_heads = _detect_person_heads(images, fallback_name, list(range(n_frames)), confidence=confidence)
    if not person_heads:
        return []

    face_det = None
    device = model_management.get_torch_device()
    if detector_name:
        try:
            cand = load_detector(detector_name)
            if callable(getattr(cand, "predict", None)) and not _is_person_detector_model(cand, detector_name):
                face_det = cand
        except Exception:
            face_det = None

    unmatched_per_frame = [([], []) for _ in range(n_frames)]
    max_blind_head_h = min(36.0, float(src_h) * 0.08)
    pending_zoom: list[tuple[int, tuple, tuple, float, np.ndarray, int, int, float]] = []
    try:
        for fi in range(n_frames):
            for head_box, pbox, conf in person_heads.get(fi, ()):
                if any(_person_matches_existing_track(pbox, tr["boxes"][fi]) for tr in existing_tracks):
                    continue
                if face_det is not None:
                    prep = _zoom_crop_upper_body(images[fi], pbox, device)
                    if prep is not None:
                        bgr, cx0, cy0, scale = prep
                        pending_zoom.append((fi, head_box, pbox, conf, bgr, cx0, cy0, scale))
                        continue
                # Without zoomed face confirmation, only accept ultra-distant upright full-body silhouettes.
                pw = max(pbox[2] - pbox[0], 1.0)
                ph = max(pbox[3] - pbox[1], 1.0)
                hh = head_box[3] - head_box[1]
                if pbox[1] > 2.0 and hh <= max_blind_head_h and ph >= pw * 1.5:
                    unmatched_per_frame[fi][0].append(head_box)
                    unmatched_per_frame[fi][1].append(conf)

        if pending_zoom and face_det is not None:
            prec = _yolo_precision_kwargs(face_det, device)
            z_conf = max(0.10, float(confidence) * 0.5)
            batch_sz = 32
            for b0 in range(0, len(pending_zoom), batch_sz):
                batch = pending_zoom[b0 : b0 + batch_sz]
                bgr_batch = [item[4] for item in batch]
                results = face_det.predict(bgr_batch, conf=z_conf, device=str(device), verbose=False, **prec)
                for (fi, head_box, pbox, conf, _bgr, cx0, cy0, scale), res in zip(batch, results):
                    zoomed = _filter_zoom_face_result(res, pbox, cx0, cy0, scale)
                    if zoomed is not None:
                        unmatched_per_frame[fi][0].append(zoomed[0])
                        unmatched_per_frame[fi][1].append(zoomed[1])
                        continue
                    pw = max(pbox[2] - pbox[0], 1.0)
                    ph = max(pbox[3] - pbox[1], 1.0)
                    hh = head_box[3] - head_box[1]
                    if pbox[1] > 2.0 and hh <= max_blind_head_h and ph >= pw * 1.5:
                        unmatched_per_frame[fi][0].append(head_box)
                        unmatched_per_frame[fi][1].append(conf)
    finally:
        pending_zoom.clear()
        if face_det is not None:
            face_det = None
            _release_detector_cache()

    fb_tracks = track_all_faces(
        unmatched_per_frame,
        min_face_frames=min_face_frames,
        max_faces=0,
        cuts=cuts,
    )
    for tr in fb_tracks:
        tr["is_fallback"] = True
    return fb_tracks


def _apply_person_fallback(
    images: torch.Tensor,
    tracks: list[dict],
    fallback_name: str,
    confidence: float = 0.35,
    cuts=None,
):
    """Fill missing-face frames in active tracks with the nearest person's head box (keeps detected=False).

    Restricts anchor lookup to the same shot segment so a gap never grabs a box from across a hard cut,
    and preserves the tracked face's dimensions so person fallback can never expand onto the body.
    """
    if not fallback_name or fallback_name == "none" or not tracks:
        return
    n_frames = int(images.shape[0])
    segs = _segments(n_frames, cuts)
    seg_of = [0] * n_frames
    for si, (a, b) in enumerate(segs):
        for fi in range(a, b):
            seg_of[fi] = si
    # Skip loading a second YOLO seg model when every gap is a tiny <=2-frame interior dropout
    # already bridged cleanly by Lucas-Kanade optical flow.
    gap_set: set[int] = set()
    for tr in tracks:
        det = tr["detected"]
        tr_seg = tr.get("seg")
        for a, b in segs:
            if tr_seg is not None and seg_of[a] != tr_seg:
                continue
            i = a
            while i < b:
                if det[i]:
                    i += 1
                    continue
                g0 = i
                while i < b and not det[i]:
                    i += 1
                g_len = i - g0
                flanked = g0 > a and i < b and det[g0 - 1] and det[i]
                if not (flanked and g_len <= 2):
                    gap_set.update(range(g0, i))
    gap_frames = sorted(gap_set)
    if not gap_frames:
        return
    person_heads = _detect_person_heads(images, fallback_name, gap_frames, confidence=confidence)
    person_pairs_by_frame = {fi: [(hb, pb) for hb, pb, _c in heads] for fi, heads in person_heads.items()}

    for ti_idx, tr in enumerate(tracks):
        tr_seg = tr.get("seg")
        known = [i for i, d in enumerate(tr["detected"]) if d and tr["boxes"][i] is not None]
        if not known:
            continue
        crowd_seg = sum(1 for other in tracks if other.get("seg") == tr_seg) > 1
        max_reach = 1.2 if crowd_seg else 1.8
        for fi in gap_frames:
            if tr["detected"][fi] or fi not in person_pairs_by_frame:
                continue
            cur_seg = seg_of[fi]
            if tr_seg is not None and cur_seg != tr_seg:
                continue
            seg_known = [k for k in known if seg_of[k] == cur_seg]
            if not seg_known:
                continue
            # Interpolate expected head position between flanking detections so a walking/turning person
            # stays locked across multi-frame gaps instead of anchoring to one stale endpoint.
            prev_k = max((k for k in seg_known if k < fi), default=None)
            next_k = min((k for k in seg_known if k > fi), default=None)
            if prev_k is not None and next_k is not None:
                pb_k, nb_k = tr["boxes"][prev_k], tr["boxes"][next_k]
                t_a = float(fi - prev_k) / float(next_k - prev_k)
                ref_b = tuple(pb_k[j] * (1.0 - t_a) + nb_k[j] * t_a for j in range(4))
            else:
                ref_b = tr["boxes"][prev_k if prev_k is not None else next_k]
            ref_cx, ref_cy = (ref_b[0] + ref_b[2]) * 0.5, (ref_b[1] + ref_b[3]) * 0.5
            ref_w = max(ref_b[2] - ref_b[0], 1.0)
            ref_h = max(ref_b[3] - ref_b[1], 1.0)
            # Exclude person heads that already belong to another active track on this frame.
            other_boxes = [
                other["boxes"][fi]
                for oi, other in enumerate(tracks)
                if oi != ti_idx and other["detected"][fi] and other["boxes"][fi] is not None
            ]
            cands = []
            for hb, pb in person_pairs_by_frame[fi]:
                # Skip top-cropped person boxes (neck/shoulders at y=0) unless the tracked face was also at the top.
                if pb[1] <= 2.0 and ref_b[1] > 12.0:
                    continue
                hb_h = max(hb[3] - hb[1], 1.0)
                if hb_h < ref_h * 0.45 or hb_h > ref_h * 1.65:
                    continue
                hcx, hcy = (hb[0] + hb[2]) * 0.5, (hb[1] + hb[3]) * 0.5
                claimed = False
                for ob in other_boxes:
                    ocx, ocy = (ob[0] + ob[2]) * 0.5, (ob[1] + ob[3]) * 0.5
                    oh = max(ob[3] - ob[1], 1.0)
                    if _iou(hb, ob) > 0.2 or (((hcx - ocx) ** 2 + (hcy - ocy) ** 2) ** 0.5) < oh * 0.75:
                        claimed = True
                        break
                if not claimed:
                    cands.append(hb)
            if not cands:
                continue
            best = min(cands, key=lambda b: (((b[0] + b[2]) * 0.5 - ref_cx) ** 2 + ((b[1] + b[3]) * 0.5 - ref_cy) ** 2) ** 0.5)
            bcx, bcy = (best[0] + best[2]) * 0.5, (best[1] + best[3]) * 0.5
            if ((bcx - ref_cx) ** 2 + (bcy - ref_cy) ** 2) ** 0.5 <= ref_h * max_reach:
                # Keep the tracked face's dimensions centered on the fallback head so a gap never inflates onto body.
                bw = min(max(best[2] - best[0], 1.0), ref_w * 1.15)
                bh = min(max(best[3] - best[1], 1.0), ref_h * 1.15)
                tr["boxes"][fi] = (bcx - bw * 0.5, bcy - bh * 0.5, bcx + bw * 0.5, bcy + bh * 0.5)


def _flow_bridge_center(images: torch.Tensor | None, boxes: list, valid: np.ndarray, segs, max_gap: int = 12):
    """Bridge missed-detection gaps with downscaled bidirectional Lucas-Kanade optical flow."""
    if images is None:
        return None
    try:
        import cv2
    except Exception:
        return None

    h, w = int(images.shape[1]), int(images.shape[2])
    scale = min(1.0, 640.0 / max(h, w, 1))
    inv_scale = 1.0 / scale
    cx = np.array([(b[0] + b[2]) * 0.5 if b is not None else 0.0 for b in boxes], dtype=np.float64)
    cy = np.array([(b[1] + b[3]) * 0.5 if b is not None else 0.0 for b in boxes], dtype=np.float64)
    out_cx = _interp_gaps_seg(cx, valid, segs)
    out_cy = _interp_gaps_seg(cy, valid, segs)

    gray_cache: dict[int, np.ndarray] = {}

    def get_gray(i: int) -> np.ndarray:
        g = gray_cache.get(i)
        if g is None:
            g = _gray_frame(images[i], scale)
            gray_cache[i] = g
        return g

    def _track_dir(anchor_i: int, target_indices: list[int], end_i: int | None):
        box = boxes[anchor_i]
        if box is None:
            return None
        prev_g = get_gray(anchor_i)
        gh, gw = prev_g.shape[:2]
        x0, y0, x1, y1 = box
        gx0, gy0 = max(0, int(round(x0 * scale))), max(0, int(round(y0 * scale)))
        gx1, gy1 = min(gw, int(round(x1 * scale))), min(gh, int(round(y1 * scale)))
        # Pad tiny distant head patches up to >=16px so optical flow never gives up on small faces.
        if gx1 - gx0 < 16:
            pad_x = (16 - (gx1 - gx0) + 1) // 2
            gx0, gx1 = max(0, gx0 - pad_x), min(gw, gx1 + pad_x)
        if gy1 - gy0 < 16:
            pad_y = (16 - (gy1 - gy0) + 1) // 2
            gy0, gy1 = max(0, gy0 - pad_y), min(gh, gy1 + pad_y)
        if gx1 - gx0 < 4 or gy1 - gy0 < 4:
            return None
        pts = cv2.goodFeaturesToTrack(prev_g[gy0:gy1, gx0:gx1], maxCorners=24, qualityLevel=0.03, minDistance=3)
        if pts is None or len(pts) < 3:
            # Deterministic 4x4 interior grid fallback for smooth/blurry/tiny heads.
            xs = np.linspace(gx0 + 1.0, max(gx0 + 1.0, gx1 - 1.0), 4, dtype=np.float32)
            ys = np.linspace(gy0 + 1.0, max(gy0 + 1.0, gy1 - 1.0), 4, dtype=np.float32)
            grid_x, grid_y = np.meshgrid(xs, ys)
            pts = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1).reshape(-1, 1, 2)
        else:
            pts = pts.astype(np.float32) + np.array([[[gx0, gy0]]], dtype=np.float32)

        def _lk_step(g0, g1, p0):
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(15, 15), maxLevel=2)
            if p1 is None or st1 is None:
                return None, None
            good = st1.reshape(-1) == 1
            if int(good.sum()) < 3:
                return None, None
            # Forward-backward consistency rejects background/occluder outliers with >2.5px round-trip error.
            p_back, st_back, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1[good], None, winSize=(15, 15), maxLevel=2)
            if p_back is not None and st_back is not None:
                fb_err = np.linalg.norm(p_back[:, 0, :] - p0[good, 0, :], axis=1)
                fb_ok = (st_back.reshape(-1) == 1) & (fb_err <= 2.5)
                if int(fb_ok.sum()) >= 3:
                    return p0[good][fb_ok], p1[good][fb_ok]
            return p0[good], p1[good]

        cur_cx, cur_cy = out_cx[anchor_i], out_cy[anchor_i]
        path: dict[int, tuple[float, float]] = {}
        for fi in target_indices:
            cur_g = get_gray(fi)
            p_src, p_dst = _lk_step(prev_g, cur_g, pts)
            if p_src is None or p_dst is None:
                break
            delta = np.median(p_dst[:, 0, :] - p_src[:, 0, :], axis=0) * inv_scale
            cur_cx += float(delta[0])
            cur_cy += float(delta[1])
            path[fi] = (cur_cx, cur_cy)
            pts = p_dst
            prev_g = cur_g
        drift = (0.0, 0.0)
        if len(path) == len(target_indices) and end_i is not None and valid[end_i] and boxes[end_i] is not None:
            end_g = get_gray(end_i)
            p_src, p_dst = _lk_step(prev_g, end_g, pts)
            if p_src is not None and p_dst is not None:
                delta = np.median(p_dst[:, 0, :] - p_src[:, 0, :], axis=0) * inv_scale
                drift = (out_cx[end_i] - (cur_cx + float(delta[0])), out_cy[end_i] - (cur_cy + float(delta[1])))
        return path, drift

    for a, b in segs:
        # Backward optical-flow bridge for leading missed frames at the start of a shot.
        first_v = next((k for k in range(a, b) if valid[k] and boxes[k] is not None), None)
        if first_v is not None and 0 < (first_v - a) <= max_gap:
            lead_res = _track_dir(first_v, list(range(first_v - 1, a - 1, -1)), None)
            if lead_res is not None:
                for fi, (lx, ly) in lead_res[0].items():
                    out_cx[fi], out_cy[fi] = lx, ly
        i = a + 1
        while i < b:
            if valid[i] or not valid[i - 1] or boxes[i - 1] is None:
                i += 1
                continue
            gap_start = i
            while i < b and not valid[i]:
                i += 1
            gap_len = i - gap_start
            if gap_len > max_gap:
                continue
            flanked = i < b and valid[i] and boxes[i] is not None
            fwd_res = _track_dir(gap_start - 1, list(range(gap_start, i)), i if flanked else None)
            bwd_res = _track_dir(i, list(range(i - 1, gap_start - 1, -1)), gap_start - 1) if flanked else None
            denom = float(gap_len + 1)
            for step_k, fi in enumerate(range(gap_start, i), 1):
                alpha = step_k / denom
                f_pt = None
                if fwd_res is not None and fi in fwd_res[0]:
                    fx, fy = fwd_res[0][fi]
                    f_pt = (fx + fwd_res[1][0] * alpha, fy + fwd_res[1][1] * alpha)
                b_pt = None
                if bwd_res is not None and fi in bwd_res[0]:
                    bx, by = bwd_res[0][fi]
                    b_alpha = 1.0 - alpha
                    b_pt = (bx + bwd_res[1][0] * b_alpha, by + bwd_res[1][1] * b_alpha)
                if f_pt is not None and b_pt is not None:
                    out_cx[fi] = f_pt[0] * (1.0 - alpha) + b_pt[0] * alpha
                    out_cy[fi] = f_pt[1] * (1.0 - alpha) + b_pt[1] * alpha
                elif f_pt is not None:
                    out_cx[fi], out_cy[fi] = f_pt
                elif b_pt is not None:
                    out_cx[fi], out_cy[fi] = b_pt
            # Evict frames once this gap closes so long clips do not accumulate grayscale copies.
            for old_k in [k for k in gray_cache if k < i - 1]:
                del gray_cache[old_k]
        gray_cache.clear()
    return out_cx, out_cy


def _merge_tracks_by_identity(tracks: list[dict], images: torch.Tensor, app, *, threshold: float = 0.55) -> list[dict]:
    """Merge non-overlapping tracks in the same shot that share the same ArcFace identity."""
    if app is None or len(tracks) < 2:
        return tracks
    embs = []
    for tr in tracks:
        known = [i for i, d in enumerate(tr["detected"]) if d and tr["boxes"][i] is not None]
        if not known:
            embs.append(None)
            continue
        pick = np.linspace(0, len(known) - 1, min(len(known), 3), dtype=int).tolist()
        vecs = []
        for idx in pick:
            fi = known[idx]
            x0, y0, x1, y1 = tr["boxes"][fi]
            h, w = int(images.shape[1]), int(images.shape[2])
            pad = 0.35 * max(x1 - x0, y1 - y0)
            cx0, cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
            cx1, cy1 = min(w, int(x1 + pad)), min(h, int(y1 + pad))
            if cx1 > cx0 and cy1 > cy0:
                emb = _face_embedding(images[fi, cy0:cy1, cx0:cx1], app)
                if emb is not None:
                    vecs.append(emb)
        if not vecs:
            embs.append(None)
        else:
            m = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(m))
            embs.append(m / norm if norm > 1e-6 else None)

    merged_into = list(range(len(tracks)))

    def find(i: int) -> int:
        while merged_into[i] != i:
            merged_into[i] = merged_into[merged_into[i]]
            i = merged_into[i]
        return i

    for i in range(len(tracks)):
        if embs[i] is None:
            continue
        for j in range(i + 1, len(tracks)):
            if embs[j] is None:
                continue
            ri, rj = find(i), find(j)
            if ri == rj or tracks[ri].get("seg", 0) != tracks[rj].get("seg", 0):
                continue
            # Only merge tracks that do not overlap on any detected frame.
            if any(a and b for a, b in zip(tracks[ri]["detected"], tracks[rj]["detected"])):
                continue
            if float(np.dot(embs[i], embs[j])) >= threshold:
                for fi in range(len(tracks[ri]["boxes"])):
                    if not tracks[ri]["detected"][fi] and tracks[rj]["detected"][fi]:
                        tracks[ri]["boxes"][fi] = tracks[rj]["boxes"][fi]
                        tracks[ri]["detected"][fi] = True
                tracks[ri]["det_count"] = sum(tracks[ri]["detected"])
                merged_into[rj] = ri

    out = [tracks[i] for i in range(len(tracks)) if find(i) == i]
    out.sort(key=lambda t: (t.get("mean_area", 0.0), t.get("det_count", 0)), reverse=True)
    return out


def _pick_target_face(faces, h: int, w: int, *, target_rect=None, prefer_center: bool = False):
    """Select the target face from InsightFace detections without letting a larger neighbor hijack the crop."""
    if not faces:
        return None
    if len(faces) == 1 and target_rect is None and not prefer_center:
        return faces[0]
    if target_rect is not None:
        rx, ry, rw, rh = target_rect
        tbox = (rx, ry, rx + rw, ry + rh)
        tcx, tcy = rx + rw * 0.5, ry + rh * 0.5
        tref = max(rw, rh, 1.0)
        best = max(
            faces,
            key=lambda f: (
                _iou(tuple(float(v) for v in f.bbox), tbox)
                - 0.35 * ((((f.bbox[0] + f.bbox[2]) * 0.5 - tcx) ** 2 + ((f.bbox[1] + f.bbox[3]) * 0.5 - tcy) ** 2) ** 0.5) / tref
            ),
        )
        bcx = (float(best.bbox[0]) + float(best.bbox[2])) * 0.5
        bcy = (float(best.bbox[1]) + float(best.bbox[3])) * 0.5
        if (((bcx - tcx) ** 2 + (bcy - tcy) ** 2) ** 0.5) > tref * 0.85 and _iou(tuple(float(v) for v in best.bbox), tbox) < 0.05:
            return None
        return best
    if prefer_center:
        ccx, ccy = w * 0.5, h * 0.5
        best = min(
            faces,
            key=lambda f: (
                (((float(f.bbox[0]) + float(f.bbox[2])) * 0.5 - ccx) ** 2
                 + ((float(f.bbox[1]) + float(f.bbox[3])) * 0.5 - ccy) ** 2) ** 0.5
            ),
        )
        bx0, by0, bx1, by1 = (float(v) for v in best.bbox)
        bcx, bcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
        contains_center = bx0 <= ccx <= bx1 and by0 <= ccy <= by1
        dist = ((bcx - ccx) ** 2 + (bcy - ccy) ** 2) ** 0.5
        if not contains_center and dist > max(min(h, w) * 0.38, 1.0):
            return None
        return best
    return max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def _extract_face_hulls_and_embedding(
    crops: torch.Tensor,
    app,
    face_rects=None,
    *,
    want_hulls: bool = True,
    want_embedding: bool = False,
    max_emb_samples: int = 5,
) -> tuple[list | None, np.ndarray | None]:
    """Single-pass InsightFace extraction of 106-pt convex hulls and/or averaged ArcFace embedding."""
    if app is None or crops.shape[0] == 0 or (not want_hulls and not want_embedding):
        return None, None
    if want_hulls:
        try:
            import cv2
        except Exception:
            want_hulls = False
            if not want_embedding:
                return None, None
    n = int(crops.shape[0])
    ch, cw = int(crops.shape[1]), int(crops.shape[2])
    emb_indices = (
        set(np.linspace(0, n - 1, min(n, max_emb_samples), dtype=int).tolist())
        if want_embedding else set()
    )
    frame_indices = range(n) if want_hulls else sorted(emb_indices)
    hulls = [] if want_hulls else None
    found_hull = False
    embs = []
    for i in frame_indices:
        bgr = _tensor_to_bgr_u8(crops[i])
        faces = app.get(bgr)
        if not faces:
            if want_hulls:
                hulls.append(None)
            continue
        trect = face_rects[i] if (face_rects is not None and i < len(face_rects)) else None
        best = _pick_target_face(faces, ch, cw, target_rect=trect, prefer_center=True)
        if best is None:
            if want_hulls:
                hulls.append(None)
            continue
        if want_hulls:
            pts = getattr(best, "landmark_2d_106", None)
            # Never fall back to 5-point kps (eyes/nose/mouth corners): a 5-point hull clips forehead, cheeks, and chin.
            if pts is None or len(pts) < 20:
                hulls.append(None)
            else:
                hulls.append(cv2.convexHull(np.asarray(pts, dtype=np.float32)).reshape(-1, 2))
                found_hull = True
        if i in emb_indices:
            raw_emb = getattr(best, "embedding", None)
            if raw_emb is not None:
                vec = np.asarray(raw_emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    embs.append(vec / norm)
    mean_emb = None
    if embs:
        m = np.mean(np.stack(embs, axis=0), axis=0)
        mnorm = float(np.linalg.norm(m))
        if mnorm > 1e-6:
            mean_emb = m / mnorm
    return (hulls if found_hull else None), mean_emb


def _extract_face_hulls(crops: torch.Tensor, app, face_rects=None) -> list | None:
    """Extract per-frame convex-hull face polygons in canvas coordinates via InsightFace."""
    hulls, _ = _extract_face_hulls_and_embedding(crops, app, face_rects=face_rects, want_hulls=True, want_embedding=False)
    return hulls


def _hull_region_masks(ch: int, cw: int, hulls, face_rects, dilation: int, feather: int, device) -> torch.Tensor:
    """Rasterize true face-shaped convex-hull masks in canvas space (falls back to ellipse per frame)."""
    import cv2

    masks = []
    for hull, rect in zip(hulls, face_rects):
        canvas = np.zeros((ch, cw), dtype=np.float32)
        if hull is not None and len(hull) >= 3:
            poly = np.round(hull).astype(np.int32)
            cv2.fillConvexPoly(canvas, poly, 1.0)
            if dilation > 0:
                k = max(3, int(dilation) * 2 + 1)
                canvas = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        else:
            fx, fy, fwd, fhd = rect
            ccx, ccy = int(round(fx + fwd * 0.5)), int(round(fy + fhd * 0.5))
            rx, ry = max(1, int(round(fwd * 0.5 + dilation))), max(1, int(round(fhd * 0.5 + dilation)))
            cv2.ellipse(canvas, (ccx, ccy), (rx, ry), 0, 0, 360, 1.0, -1)
        masks.append(canvas)
    t = torch.from_numpy(np.stack(masks, axis=0)).unsqueeze(1).to(device=device, dtype=torch.float32)
    return _gaussian_blur_mask(t, feather).clamp(0, 1)


def _extract_semantic_masks(crops: torch.Tensor, mask_preset: str = "core_face") -> torch.Tensor | None:
    """Optional semantic face-parsing mask via local SegFace weights (no network requests).

    Returns [N, 1, H, W] float tensor in [0, 1], or None when SegFace weights/model are unavailable.
    """
    base = getattr(folder_paths, "models_dir", "models")
    parser_dir = os.path.join(base, "face_fix", "parsers")
    if not os.path.isdir(parser_dir):
        return None
    weights = [f for f in sorted(os.listdir(parser_dir)) if f.endswith(".safetensors")]
    if not weights:
        return None
    model = None
    sd = None
    try:
        from safetensors.torch import load_file
        import sys

        uff_root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ComfyUI-Ultimate-Face-Fix")
        if os.path.isdir(uff_root) and uff_root not in sys.path:
            sys.path.insert(0, uff_root)
        from ultimate_face_fix.vendor.segface_model import SegFaceCeleb

        # Exact SegFaceCeleb (CelebAMask-HQ) class indices:
        # 0:bg, 1:neck, 2:skin, 3:cloth, 4:l_ear, 5:r_ear, 6:l_brow, 7:r_brow, 8:l_eye, 9:r_eye,
        # 10:nose, 11:mouth, 12:l_lip, 13:u_lip, 14:hair, 15:eye_g, 16:hat, 17:ear_r, 18:neck_l.
        # Never include 1 (neck), 3 (cloth/body), or 18 (necklace) in face refinement presets.
        preset_labels = {
            "core_face": (2, 6, 7, 8, 9, 10, 11, 12, 13),
            "portrait_safe": (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15),
            "head": (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17),
        }
        keep = preset_labels.get(str(mask_preset), preset_labels["core_face"])
        dev = model_management.get_torch_device()
        model = SegFaceCeleb(input_resolution=512, model="convnext_base").to(dev).eval()
        sd = load_file(os.path.join(parser_dir, weights[0]))
        model.load_state_dict(sd, strict=False)
        del sd
        sd = None
        n, ch, cw, _ = crops.shape
        out = []
        mean = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=dev).view(1, 3, 1, 1)
        keep_t = torch.tensor(keep, device=dev, dtype=torch.long)
        batch_size = 8
        for i in range(0, n, batch_size):
            x = crops[i : i + batch_size, ..., :3].to(dev, non_blocking=True).movedim(-1, 1).float()
            x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            labels = logits.argmax(dim=1, keepdim=True)
            m = torch.isin(labels, keep_t).float()
            m = F.interpolate(m, size=(ch, cw), mode="bilinear", align_corners=False)
            out.append(m.to(torch.float16).cpu())
            del x, logits, labels, m
        return torch.cat(out, dim=0)
    except Exception as exc:
        logger.debug("[Mie-Tela] Semantic face parser unavailable, falling back to hull/ellipse: %s", exc)
        return None
    finally:
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
            del model
        if sd is not None:
            del sd
        model_management.soft_empty_cache()


def _flow_lock_refined_to_clean(
    clean_rgb: torch.Tensor,
    refined_rgb: torch.Tensor,
    *,
    max_disp_frac: float = 0.035,
) -> torch.Tensor:
    """Lock macro diffusion shift in `refined_rgb` back onto `clean_rgb` using heavily-smoothed DIS optical flow.

    Corrects 2-6px head/jaw/eye drift during rapid zooms or turns (eliminating double-jawline and
    ear-edge ghosting in residual stitching) while preserving 100% of fine newly-generated details.
    """
    if clean_rgb.ndim != 4 or refined_rgb.ndim != 4 or clean_rgb.shape[0] == 0:
        return refined_rgb
    n, ch, cw, _ = clean_rgb.shape
    if min(ch, cw) < 32 or int(refined_rgb.shape[0]) != n or tuple(refined_rgb.shape[1:3]) != (ch, cw):
        return refined_rgb
    try:
        import cv2
    except Exception:
        return refined_rgb

    work_scale = min(1.0, 256.0 / max(ch, cw))
    inv_scale = 1.0 / work_scale
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flows: list[np.ndarray | None] = [None] * n
    need_any = False
    for i in range(n):
        g_clean = _gray_frame(clean_rgb[i], work_scale)
        g_ref = _gray_frame(refined_rgb[i], work_scale)
        fh, fw = g_clean.shape[:2]
        flow = dis.calc(g_clean, g_ref, None)
        sigma = max(8.0, min(fh, fw) * 0.055)
        flow = cv2.GaussianBlur(flow, (0, 0), sigmaX=sigma, sigmaY=sigma)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        if float(np.percentile(mag, 95)) * inv_scale < 0.35:
            continue
        max_disp_w = max(2.0, min(fh, fw) * float(max_disp_frac))
        over = mag > max_disp_w
        if over.any():
            scale_down = max_disp_w / np.maximum(mag[over], 1e-6)
            flow[over, 0] *= scale_down
            flow[over, 1] *= scale_down
        flows[i] = flow
        need_any = True
    if not need_any:
        return refined_rgb

    dev = model_management.get_torch_device()
    out = refined_rgb.clone()
    base_grid = F.affine_grid(torch.eye(2, 3, device=dev, dtype=torch.float32)[None], (1, 3, ch, cw), align_corners=False)
    for i in range(n):
        fl = flows[i]
        if fl is None:
            continue
        fh, fw = fl.shape[:2]
        fl_t = torch.from_numpy(fl).to(dev, dtype=torch.float32).movedim(-1, 0).unsqueeze(0)
        if (fh, fw) != (ch, cw):
            fl_t = F.interpolate(fl_t, size=(ch, cw), mode="bilinear", align_corners=False)
        norm_dx = fl_t[:, 0] * (2.0 / max(float(fw), 1.0))
        norm_dy = fl_t[:, 1] * (2.0 / max(float(fh), 1.0))
        grid = base_grid + torch.stack((norm_dx, norm_dy), dim=-1)
        src = refined_rgb[i : i + 1, ..., :3].to(dev, dtype=torch.float32).movedim(-1, 1)
        warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
        out[i : i + 1, ..., :3] = warped.movedim(1, -1).to(out.device, out.dtype)
    return out


def _get_identity_app(*, need_landmarks: bool = False):
    """Lazy-load InsightFace ArcFace analyser with explicit ONNX Runtime CUDA diagnostics."""
    cache_key = "app_106" if need_landmarks else "app"
    if cache_key in _IDENTITY_CACHE:
        return _IDENTITY_CACHE[cache_key]
    if not need_landmarks and _IDENTITY_CACHE.get("app_106") is not None:
        return _IDENTITY_CACHE["app_106"]
    cuda_ort = False
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        cuda_ort = "CUDAExecutionProvider" in providers
        allow_cpu = os.environ.get("MIE_TELA_ALLOW_CPU_IDENTITY", "") == "1"
        if torch.cuda.is_available() and not cuda_ort and not allow_cpu:
            logger.warning(
                "[Mie-Tela] ONNX Runtime is missing CUDAExecutionProvider (available=%s); "
                "InsightFace identity matching may run slowly on CPU. Reinstall onnxruntime-gpu "
                "or set MIE_TELA_ALLOW_CPU_IDENTITY=1.",
                providers,
            )
        else:
            logger.info("[Mie-Tela] InsightFace ORT providers: %s", providers)
    except Exception:
        pass
    try:
        from insightface.app import FaceAnalysis

        modules = ["detection", "recognition", "landmark_2d_106"] if need_landmarks else ["detection", "recognition"]
        ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_ort else ["CPUExecutionProvider"]
        local_root = os.path.join(getattr(folder_paths, "models_dir", "models"), "insightface")
        fa_kwargs: dict = {"name": "buffalo_l", "allowed_modules": modules, "providers": ort_providers}
        if os.path.isdir(os.path.join(local_root, "models", "buffalo_l")):
            fa_kwargs["root"] = local_root
        app = FaceAnalysis(**fa_kwargs)
        app.prepare(ctx_id=0 if cuda_ort else -1, det_size=(320, 320))
        _IDENTITY_CACHE[cache_key] = app
        return app
    except Exception as exc:
        logger.warning("[Mie-Tela] Face refine identity matching unavailable (InsightFace): %s", exc)
        _IDENTITY_CACHE[cache_key] = None
        return None


def _face_embedding(img_hwc: torch.Tensor, app, *, prefer_center: bool = True):
    """Return L2-normalized ArcFace embedding for the target face in an RGB [H,W,3] tensor."""
    if app is None:
        return None
    bgr = _tensor_to_bgr_u8(img_hwc)
    faces = app.get(bgr)
    if not faces:
        return None
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    best = _pick_target_face(faces, h, w, prefer_center=prefer_center)
    if best is None:
        return None
    emb = np.asarray(best.embedding, dtype=np.float32)
    norm = float(np.linalg.norm(emb))
    return emb / norm if norm > 1e-6 else None


def _track_identity_embedding(crops: torch.Tensor, app, max_samples: int = 5):
    """Average normalized ArcFace embeddings across evenly spaced frames of a track."""
    if app is None or crops.shape[0] == 0:
        return None
    n = int(crops.shape[0])
    indices = np.linspace(0, n - 1, min(n, max_samples), dtype=int).tolist()
    embs = [e for i in indices if (e := _face_embedding(crops[i], app)) is not None]
    if not embs:
        return None
    mean = np.mean(np.stack(embs, axis=0), axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 1e-6 else None


def _match_tracks_to_refmods(track_embs: list, refmod_embs: list, min_similarity: float = 0.25) -> list[int | None]:
    """Optimal 1-to-1 cosine-similarity assignment from face tracks to RefMod entries."""
    n_t = len(track_embs)
    n_r = len(refmod_embs)
    assignments: list[int | None] = [None] * n_t
    if not n_t or not n_r:
        return assignments

    sim = np.full((n_t, n_r), -1.0, dtype=np.float32)
    for ti, te in enumerate(track_embs):
        if te is None:
            continue
        for ri, re in enumerate(refmod_embs):
            if re is None:
                continue
            sim[ti, ri] = float(np.dot(te, re))

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-sim)
        for ti, ri in zip(row_ind, col_ind):
            if sim[ti, ri] >= min_similarity:
                assignments[int(ti)] = int(ri)
    except Exception:
        used_r = set()
        order = sorted(
            ((sim[ti, ri], ti, ri) for ti in range(n_t) for ri in range(n_r) if sim[ti, ri] >= min_similarity),
            reverse=True,
        )
        for _score, ti, ri in order:
            if assignments[ti] is None and ri not in used_r:
                assignments[ti] = ri
                used_r.add(ri)
    return assignments


_SPARK_TUNING_KEYS = (
    "spark-route", "spark-topk", "spark-top-p", "spark-tau",
    "spark-warmup", "spark-min-rows", "spark-reblock-reuse",
)


def _face_host_options(host_options, config: dict, *, strip_spark: bool = False):
    """Apply optional face-refine-only Spectral and Step Cache overrides without mutating caller options.

    When ``strip_spark=True``, removes sparse-attention tuning keys so short face-crop refinements
    run with exact dense attention instead of Spark2/Sol sparse routing.
    """
    spectral = str(config.get("face_spectral", "inherit"))
    step_cache = str(config.get("face_step_cache", "inherit"))
    has_spark_keys = strip_spark and bool(host_options) and any(k in host_options for k in _SPARK_TUNING_KEYS)
    if spectral == "inherit" and step_cache == "inherit" and not has_spark_keys:
        return host_options
    merged = dict(host_options or {})
    if strip_spark:
        for key in _SPARK_TUNING_KEYS:
            merged.pop(key, None)
    if spectral != "inherit":
        merged["spectral"] = spectral
    if step_cache != "inherit":
        merged["step-cache"] = step_cache
    return merged


def _refine_spark_mode(spark, host_options, *, body: bool):
    """Force dense attention during face refinement when Spark/Spark2/Sol is active.

    Face crops are short 3-4 step low-denoise replays where Sol (zero-reblock, row_tiles=0 on
    <=768px square crops) and Spark2 adaptive routing can corrupt crop borders and fine details.
    Spark is not a weight-reload option in Tela, so forcing dense keeps the resident worker warm.
    """
    if body:
        return spark, False
    has_spark_opt = bool(host_options) and any(k in host_options for k in _SPARK_TUNING_KEYS)
    if spark in ("on", "adaptive", "spark2", "sol") or has_spark_opt:
        return "off", True
    return spark, False


def _clone_text_only_positive(cond):
    """Copy text-only H3 conditioning onto CPU in bfloat16 without refs or keyframes."""
    out = []
    for text, meta in cond:
        if isinstance(text, torch.Tensor):
            t = text.detach().to("cpu", dtype=torch.bfloat16 if text.is_floating_point() else text.dtype)
        else:
            t = text
        clean_meta = {
            k: (v.detach().to("cpu") if isinstance(v, torch.Tensor) else v)
            for k, v in (meta or {}).items()
            if k not in ("minimax_refs", "minimax_keyframes")
        }
        out.append([t, clean_meta])
    return out


def clear_text_cond_cache() -> None:
    _TEXT_COND_CACHE.clear()


def clear_identity_emb_cache() -> None:
    _REFMOD_EMB_CACHE.clear()


def _refmod_group_cache_key(group, blocks) -> tuple | None:
    """Return a file-stamp cache key for a Path-backed RefMod group, or None for in-memory entries."""
    from pathlib import Path

    if not group or not blocks:
        return None
    src = getattr(group[0], "source", None)
    if not isinstance(src, Path):
        return None
    try:
        st = src.stat()
    except OSError:
        return None
    lat0 = blocks[0].get("latent")
    shape0 = tuple(lat0.shape) if isinstance(lat0, torch.Tensor) else ()
    return (os.path.normcase(os.path.abspath(str(src))), st.st_size, st.st_mtime_ns, len(blocks), shape0)


def _refmod_group_embedding(group, blocks, vae, identity_app, *, max_try: int = 3):
    """Extract a normalized ArcFace embedding for a RefMod group, trying up to `max_try` visual blocks with caching."""
    if identity_app is None or not blocks:
        return None
    cache_key = _refmod_group_cache_key(group, blocks)
    if cache_key is not None and cache_key in _REFMOD_EMB_CACHE:
        return _REFMOD_EMB_CACHE[cache_key]
    emb = None
    for blk in blocks[:max_try]:
        ref_lat = blk.get("latent")
        if not isinstance(ref_lat, torch.Tensor):
            continue
        if ref_lat.ndim == 5:
            ref_lat = ref_lat[:, :, :1]
        dec = vae.decode(ref_lat.float() if ref_lat.dtype != torch.float32 else ref_lat)
        if dec.ndim == 5:
            dec = dec.flatten(0, 1)
        emb = _face_embedding(dec[0], identity_app)
        del dec
        if emb is not None:
            break
    if cache_key is not None and emb is not None:
        if len(_REFMOD_EMB_CACHE) >= _REFMOD_EMB_CACHE_MAX:
            _REFMOD_EMB_CACHE.pop(next(iter(_REFMOD_EMB_CACHE)))
        _REFMOD_EMB_CACHE[cache_key] = emb
    return emb


import re

_DIALOGUE_TAG_RE = re.compile(r"<d>.*?</d>", flags=re.IGNORECASE | re.DOTALL)
_LYRICS_TAG_RE = re.compile(r"<\|lyrics_start\|>.*?<\|lyrics_end\|>", flags=re.IGNORECASE | re.DOTALL)
_AUDIO_BIND_LINE_RE = re.compile(r"^[^\n]*<Audio\s+\d+>[^\n]*\n?", flags=re.IGNORECASE | re.MULTILINE)
_AUDIO_TAG_PREFIX_RE = re.compile(r"(?:<Audio\s+\d+>\s*:\s*)+", flags=re.IGNORECASE)
_SOUNDSCAPE_SEC_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:overall_soundscape|non_diegetic_music)[ \t]*:.*?(?=\n[ \t]*[a-z_]+[ \t]*:|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)
_DIALOGUE_HINT_RE = re.compile(
    r"<d>|<\s*/\s*d>|<\|lyrics_start\|>|<Audio\s+\d+>|\(S\d+\)|\b("
    r"speaks?|speaking|talks?|talking|says?|saying|shouts?|shouting|"
    r"yells?|yelling|whispers?|whispering|sings?|singing|dialogue"
    r")\b",
    flags=re.IGNORECASE,
)


def _prompt_has_dialogue(prompt: str) -> bool:
    return bool(prompt and _DIALOGUE_HINT_RE.search(str(prompt)))


def _prompt_single_speaker(prompt: str) -> bool:
    if not prompt:
        return False
    low = str(prompt).lower()
    return "(s1)" in low and "(s2)" not in low


def _strip_dialogue_for_silent_face(prompt: str) -> str:
    """Remove spoken dialogue, lyrics, and audio directives so silent faces stay closed-mouth."""
    text = str(prompt or "")
    text = _DIALOGUE_TAG_RE.sub(" ", text)
    text = _LYRICS_TAG_RE.sub(" ", text)
    text = _AUDIO_TAG_PREFIX_RE.sub("", text)
    text = _AUDIO_BIND_LINE_RE.sub("", text)
    text = _SOUNDSCAPE_SEC_RE.sub("", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned = "\n".join(lines).strip()
    cue = "Silent expression, mouth closed, listening, not speaking."
    return f"{cleaned}\n{cue}" if cleaned else cue


def _track_mouth_activity(crops: torch.Tensor, face_rects, detected: list[bool] | None = None) -> dict:
    """Measure mouth-region temporal articulation relative to upper-face rigid motion on normalized crops."""
    n = int(crops.shape[0]) if crops is not None and crops.ndim == 4 else 0
    zero = {"mean_m": 0.0, "mean_u": 0.0, "ratio": 0.0, "excess": 0.0, "p85_ratio": 0.0, "p85_excess": 0.0}
    if n < 2 or not face_rects:
        return zero
    ch, cw = int(crops.shape[1]), int(crops.shape[2])
    rgb = crops[..., :3].detach().to("cpu", dtype=torch.float32)
    luma = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).numpy()
    ms, us = [], []
    for k in range(1, min(n, len(face_rects))):
        if detected is not None and k < len(detected) and not (detected[k] and detected[k - 1]):
            continue
        rx, ry, rw, rh = face_rects[k]
        my0, my1 = max(0, int(ry + rh * 0.62)), min(ch, int(ry + rh * 0.88))
        mx0, mx1 = max(0, int(rx + rw * 0.26)), min(cw, int(rx + rw * 0.74))
        uy0, uy1 = max(0, int(ry + rh * 0.12)), min(ch, int(ry + rh * 0.42))
        ux0, ux1 = max(0, int(rx + rw * 0.25)), min(cw, int(rx + rw * 0.75))
        if my1 > my0 + 2 and mx1 > mx0 + 2 and uy1 > uy0 + 2 and ux1 > ux0 + 2:
            ms.append(float(np.abs(luma[k, my0:my1, mx0:mx1] - luma[k - 1, my0:my1, mx0:mx1]).mean()))
            us.append(float(np.abs(luma[k, uy0:uy1, ux0:ux1] - luma[k - 1, uy0:uy1, ux0:ux1]).mean()))
    if not ms:
        return zero
    ma = np.asarray(ms, dtype=np.float64)
    ua = np.asarray(us, dtype=np.float64)
    win = min(7, len(ma))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    mw = np.convolve(ma, kernel, mode="valid")
    uw = np.convolve(ua, kernel, mode="valid")
    exc_w = np.maximum(0.0, mw - uw)
    rat_w = mw / np.maximum(uw, 1e-6)
    return {
        "mean_m": float(ma.mean()),
        "mean_u": float(ua.mean()),
        "ratio": float(ma.mean() / max(ua.mean(), 1e-6)),
        "excess": float(np.maximum(0.0, ma - ua).mean()),
        "p85_ratio": float(np.percentile(rat_w, 85)),
        "p85_excess": float(np.percentile(exc_w, 85)),
    }


def _classify_speaking_tracks(
    track_mouth_stats: list[dict],
    active_tracks: list[dict],
    prompt: str,
    audio_latent,
) -> list[bool]:
    """Classify which face tracks are actively speaking so silent bystanders never lip-sync."""
    n = len(track_mouth_stats)
    if n == 0:
        return []
    if max(max(st["mean_m"], st["mean_u"]) for st in track_mouth_stats) < 1e-4:
        return [True] * n
    has_speech_audio = (
        audio_latent is not None
        and isinstance(audio_latent, torch.Tensor)
        and audio_latent.numel() > 1
        and float(audio_latent.detach().float().std().item()) >= 1e-4
    )
    has_dialogue = _prompt_has_dialogue(prompt)
    if not has_speech_audio and not has_dialogue:
        return [True] * n

    if n == 1:
        st = track_mouth_stats[0]
        if st["ratio"] < 0.72 and st["excess"] < 0.0012 and st["p85_excess"] < 0.0012:
            return [False]
        return [True]

    single_speaker = _prompt_single_speaker(prompt)
    speaking = []
    scores = []
    for st in track_mouth_stats:
        talk = (
            (st["ratio"] >= 0.90 and st["excess"] >= 0.0018)
            or (st["p85_ratio"] >= 1.12 and st["p85_excess"] >= 0.0030 and st["ratio"] >= 0.85)
        )
        speaking.append(talk)
        scores.append(st["excess"] * max(st["ratio"], 0.1) + 0.5 * st["p85_excess"])

    by_seg: dict[int, list[int]] = {}
    for ti, tr in enumerate(active_tracks):
        by_seg.setdefault(int(tr.get("seg", 0)), []).append(ti)
    for seg_ids in by_seg.values():
        seg_speakers = [ti for ti in seg_ids if speaking[ti]]
        if len(seg_speakers) <= 1:
            continue
        best_ti = max(seg_speakers, key=lambda ti: scores[ti])
        if single_speaker:
            for ti in seg_speakers:
                if ti != best_ti:
                    speaking[ti] = False
        else:
            best_st = track_mouth_stats[best_ti]
            for ti in seg_speakers:
                if ti == best_ti:
                    continue
                st = track_mouth_stats[ti]
                if (best_st["ratio"] >= 1.02
                        and best_st["excess"] >= 1.5 * max(st["excess"], 1e-6)
                        and st["ratio"] < 0.94):
                    speaking[ti] = False
    return speaking


def _swap_positive_base_keeping_refs(track_pos, new_base_pos):
    """Replace text embeddings on `track_pos` with `new_base_pos` while preserving per-track `minimax_refs`."""
    if not track_pos or not new_base_pos:
        return new_base_pos or track_pos
    refs = (track_pos[0][1] or {}).get("minimax_refs") if len(track_pos[0]) > 1 else None
    if refs:
        return [[text, {**meta, "minimax_refs": list(refs)}] for text, meta in new_base_pos]
    return new_base_pos


def apply_face_refine(
    images: torch.Tensor,
    audio_latent,
    *,
    config: dict,
    model_type: str,
    prompt: str,
    checkpoint: str,
    loras,
    sampler: str,
    seed: int,
    vram_budget: str,
    video_shift: float,
    audio_shift: float,
    spark,
    residency_policy: str,
    host_options,
    text_encoder: str,
    video_vae: str,
    audio_vae: str,
    vae_cache: dict,
    encode_conditions_fn,
    load_vae_fn,
    refine_latent_fn,
    condition_video_vae: str,
    pipeline_refmods=(),
    scheduler: str = "default",
    base_positive=None,
    plato_key=None,
    _precomputed_tracks=None,
    _precomputed_cuts=None,
    _precomputed_refmod_assignments=None,
    _out_refmod_assignments=None,
    _keep_vae_cached: bool = False,
    _precomputed_speaking_flags=None,
    _out_speaking_flags=None,
) -> torch.Tensor:
    """Refine every detected face, or person when region is "body", with the base H3 model."""
    if not config or not config.get("enabled"):
        return images
    two_stage = bool(config.get("two_stage")) and config.get("region") != "body"
    if two_stage:
        c_steps = int(config.get("coarse_steps", DEFAULT_FACE_REFINE_V2["coarse_steps"]))
        c_denoise = float(config.get("coarse_denoise", DEFAULT_FACE_REFINE_V2["coarse_denoise"]))
        f_steps = int(config.get("feature_steps", DEFAULT_FACE_REFINE_V2["feature_steps"]))
        f_denoise = float(config.get("feature_denoise", DEFAULT_FACE_REFINE_V2["feature_denoise"]))
        if (c_steps <= 0 or c_denoise <= 0.0) and (f_steps <= 0 or f_denoise <= 0.0):
            return images
    else:
        denoise = float(config.get("denoise", DEFAULT_FACE_REFINE["denoise"]))
        steps = int(config.get("steps", DEFAULT_FACE_REFINE["steps"]))
        if denoise <= 0.0 or steps <= 0:
            return images

    detector = None
    shared_identity_app = None
    identity_app = None
    clip = None
    vae = None
    encode_vae = None
    encode_video_vae = None
    person_detector = None
    encoded_tracks = None
    refined_tracks = None
    delta_list = None
    track_semantics = None
    track_hulls = None
    supplied_base_positive = base_positive
    base_positive = None
    positive = None
    track_positives = None
    refmod_blocks = []
    entry_refmod_blocks = []
    result = images
    body = config.get("region") == "body"
    label = "Body refine" if body else "Face refine"
    try:
        detector_name = resolve_detector(config.get("detector", DEFAULT_FACE_REFINE["detector"]), "person" if body else "face")
        paste_region_cfg = str(config.get("paste_region", DEFAULT_FACE_REFINE["paste_region"]))
        if not body and paste_region_cfg == "full_crop":
            logger.info("[Mie-Tela] Face refine: coercing paste_region='full_crop' to 'face_ellipse' so only the face is refined.")
            paste_region_cfg = "face_ellipse"
        need_hulls = paste_region_cfg in ("face_hull", "face_semantic") and not body
        need_semantic = paste_region_cfg == "face_semantic" and not body
        identity_match_cfg = bool(config.get("identity_match", DEFAULT_FACE_REFINE["identity_match"]))
        max_faces_cfg = int(config.get("max_faces", 0))
        dedicated_refmods = tuple(config.get("refmod_entries") or ())
        use_pipeline_refmods = bool(config.get("use_pipeline_refmods", DEFAULT_FACE_REFINE["use_pipeline_refmods"]))
        raw_active_refmods = dedicated_refmods if dedicated_refmods else (
            tuple(pipeline_refmods or ()) if (use_pipeline_refmods and model_type == "Ref2VA") else ()
        )
        if dedicated_refmods and model_type != "Ref2VA":
            raise ValueError(f"{label} RefMods require a Ref2VA model. FL2VA does not support RefMods.")
        if raw_active_refmods and prompt and str(prompt).strip():
            from .refmod_replay import filter_refmods_by_prompt

            active_refmods = filter_refmods_by_prompt(
                raw_active_refmods, prompt, is_pipeline=not bool(dedicated_refmods),
            )
            if len(active_refmods) != len(raw_active_refmods):
                logger.info(
                    "[Mie-Tela] %s: prompt-filtered RefMods %d -> %d to keep only prompted identities.",
                    label, len(raw_active_refmods), len(active_refmods),
                )
        else:
            active_refmods = raw_active_refmods

        if _precomputed_tracks is not None:
            tracks = list(_precomputed_tracks)
            cuts = list(_precomputed_cuts or ())
            if not tracks:
                return images
        else:
            detection_quality = str(config.get("detection_quality", DEFAULT_FACE_REFINE["detection_quality"]))
            detector = load_detector(detector_name)
            misconfigured_person_det = (not body) and _is_person_detector_model(detector, detector_name)
            detect_progress = utils.ProgressBar(int(images.shape[0]))
            cuts = []
            if misconfigured_person_det:
                logger.warning(
                    "[Mie-Tela] Face refine detector '%s' is a person/body model; refusing to refine bodies "
                    "and routing through face-only fallback extraction instead.",
                    detector_name,
                )
                detector = None
                _release_detector_cache()
                per_frame = [([], []) for _ in range(int(images.shape[0]))]
                detect_progress.update(int(images.shape[0]))
            else:
                det_conf_req = float(config.get("confidence", 0.35))
                detect_kwargs = {
                    "confidence": det_conf_req * 0.4 if body else max(0.12, det_conf_req * 0.40),
                    "progress": detect_progress,
                    "cuts_out": cuts,
                }
                if detection_quality != "balanced":
                    detect_kwargs["detection_quality"] = detection_quality
                if body:
                    # Weak detections only extend people who are also found at the requested confidence.
                    detect_kwargs["classes"] = [0]
                per_frame = detect_faces(images, detector, **detect_kwargs)
                # Release the face detector immediately before loading fallback/identity/VAE models.
                detector = None
                _release_detector_cache()
            has_crowd = any(len(b) > 1 for b, _ in per_frame)
            if has_crowd and identity_match_cfg and not body:
                shared_identity_app = _get_identity_app(need_landmarks=need_hulls)
            tracks = track_all_faces(
                per_frame,
                min_face_frames=int(config.get("min_face_frames", 3)),
                # Defer max_faces truncation until after identity track-merging so occluded fragments merge first.
                max_faces=0 if identity_match_cfg or body else max_faces_cfg,
                cuts=cuts,
                identity_app=shared_identity_app,
                images=images if shared_identity_app is not None else None,
                high_conf=None if body else float(config.get("confidence", 0.35)),
            )
            if body:
                sure = float(config.get("confidence", 0.35))
                strong = [{box for box, conf in zip(*frame) if conf >= sure} for frame in per_frame]
                tracks = [t for t in tracks if any(box in found for box, found in zip(t["boxes"], strong))]
                _follow_bodies(images, tracks, cuts)
            del per_frame

            fallback_name = (
                "none" if body
                else resolve_detector(str(config.get("fallback_detector", DEFAULT_FACE_REFINE["fallback_detector"])), "person")
            )
            if misconfigured_person_det and (not fallback_name or fallback_name == "none"):
                fallback_name = detector_name
            min_face_frames_cfg = int(config.get("min_face_frames", 3))
            det_conf = float(config.get("confidence", 0.35))

            # Discover distant/small people missed by full-frame face YOLO via the person/seg detector.
            # When faces were already found (and no RefMods force a full scan), run a fast 6-frame probe
            # first so shots with no missed people incur ~0 overhead while distant background faces are caught.
            need_fb_discovery = (
                not body and bool(fallback_name) and fallback_name != "none"
                and (
                    not tracks
                    or bool(active_refmods)
                    or _has_unmatched_person_on_probe(images, tracks, fallback_name, confidence=det_conf)
                )
            )
            if need_fb_discovery:
                zoom_det_name = resolve_detector("auto", "face") if misconfigured_person_det else detector_name
                fb_tracks = _discover_fallback_person_tracks(
                    images, tracks, fallback_name,
                    detector_name=zoom_det_name,
                    confidence=det_conf,
                    min_face_frames=min_face_frames_cfg,
                    cuts=cuts,
                )
                if fb_tracks:
                    logger.info(
                        "[Mie-Tela] Face refine: added %d fallback person-head track(s) from %s.",
                        len(fb_tracks), fallback_name,
                    )
                    tracks.extend(fb_tracks)

            if not tracks:
                logger.info("[Mie-Tela] %s: nothing detected across %d frames; keeping original output.", label, images.shape[0])
                return images

            # Merge fragmented tracks of the same person across >15-frame occlusions (when InsightFace is available).
            if len(tracks) >= 2 and identity_match_cfg and not body:
                if shared_identity_app is None:
                    shared_identity_app = _get_identity_app(need_landmarks=need_hulls)
                tracks = _merge_tracks_by_identity(tracks, images, shared_identity_app)
            if max_faces_cfg > 0 and len(tracks) > max_faces_cfg:
                tracks = tracks[:max_faces_cfg]

            # Fill missing-face frames in active tracks with the nearest person's head box (keeps detected=False).
            if not body:
                _apply_person_fallback(
                    images, tracks,
                    fallback_name,
                    confidence=det_conf,
                    cuts=cuts,
                )

        if two_stage:
            shared_identity_app = None
            release_face_refine_vram()
            c_canvas = int(config.get("coarse_canvas", DEFAULT_FACE_REFINE_V2["coarse_canvas"]))
            c_steps = int(config.get("coarse_steps", DEFAULT_FACE_REFINE_V2["coarse_steps"]))
            c_denoise = float(config.get("coarse_denoise", DEFAULT_FACE_REFINE_V2["coarse_denoise"]))
            f_canvas = int(config.get("feature_canvas", DEFAULT_FACE_REFINE_V2["feature_canvas"]))
            f_steps = int(config.get("feature_steps", DEFAULT_FACE_REFINE_V2["feature_steps"]))
            f_denoise = float(config.get("feature_denoise", DEFAULT_FACE_REFINE_V2["feature_denoise"]))
            f_padding = float(config.get("feature_padding", DEFAULT_FACE_REFINE_V2["feature_padding"]))
            f_dil = int(config.get("feature_mask_dilation", DEFAULT_FACE_REFINE_V2["feature_mask_dilation"]))
            f_feather = int(config.get("feature_feather", DEFAULT_FACE_REFINE_V2["feature_feather"]))
            run_s1 = c_steps > 0 and c_denoise > 0.0
            run_s2 = f_steps > 0 and f_denoise > 0.0
            logger.info(
                "[Mie-Tela] Face refine V2 (2-stage): %d track(s) | stage1=%s (%dpx, %d steps, d=%.2f) "
                "| stage2=%s (%dpx, %d steps, d=%.2f, pad=%.2f).",
                len(tracks),
                "on" if run_s1 else "off", c_canvas, c_steps, c_denoise,
                "on" if run_s2 else "off", f_canvas, f_steps, f_denoise, f_padding,
            )
            common_kw = dict(
                model_type=model_type, prompt=prompt, checkpoint=checkpoint, loras=loras,
                sampler=sampler, vram_budget=vram_budget, video_shift=video_shift,
                audio_shift=audio_shift, spark=spark, host_options=host_options,
                text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
                vae_cache=vae_cache, encode_conditions_fn=encode_conditions_fn,
                load_vae_fn=load_vae_fn, refine_latent_fn=refine_latent_fn,
                condition_video_vae=condition_video_vae, pipeline_refmods=pipeline_refmods,
                scheduler=scheduler, base_positive=supplied_base_positive, plato_key=plato_key,
                _precomputed_cuts=cuts,
            )
            s1_assignments: list = []
            s1_speaking_flags: list = []
            if run_s1:
                s1_cfg = {
                    **config, "two_stage": False,
                    "canvas_size": c_canvas, "steps": c_steps, "denoise": c_denoise,
                }
                result = apply_face_refine(
                    result, audio_latent, config=s1_cfg, seed=int(seed) % (1 << 64),
                    residency_policy=AUTOMATIC if run_s2 else residency_policy,
                    _precomputed_tracks=tracks,
                    _out_refmod_assignments=s1_assignments if run_s2 else None,
                    _out_speaking_flags=s1_speaking_flags if run_s2 else None,
                    _keep_vae_cached=run_s2,
                    **common_kw,
                )
            if run_s2:
                feature_tracks = [_core_feature_track(tr) for tr in tracks]
                tracks = None
                if run_s1:
                    # Drop the original pre-stage-1 frame buffer so Stage 2 does not keep two full clips in RAM.
                    images = None
                    import gc
                    gc.collect()
                    model_management.soft_empty_cache()
                s2_cfg = {
                    **config, "two_stage": False,
                    "canvas_size": f_canvas, "steps": f_steps, "denoise": f_denoise,
                    "padding": f_padding, "mask_dilation": f_dil, "feather": f_feather,
                    "paste_region": "face_ellipse",
                }
                result = apply_face_refine(
                    result, audio_latent, config=s2_cfg, seed=(int(seed) + 1000) % (1 << 64),
                    residency_policy=residency_policy,
                    _precomputed_tracks=feature_tracks,
                    _precomputed_refmod_assignments=s1_assignments if (run_s1 and s1_assignments) else None,
                    _precomputed_speaking_flags=s1_speaking_flags if (run_s1 and s1_speaking_flags) else None,
                    **common_kw,
                )
                feature_tracks = None
            s1_assignments.clear()
            s1_speaking_flags.clear()
            return result

        canvas_size = int(config.get("canvas_size", DEFAULT_FACE_REFINE["canvas_size"]))
        body_canvas = (canvas_size // 32) * 32
        canvas_size = max(256, (canvas_size // 32) * 32)
        n_frames, src_h, src_w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        auto_denoise = bool(config.get("auto_denoise", DEFAULT_FACE_REFINE["auto_denoise"]))
        refine_sampler = "euler" if sampler == "pika_6" else sampler
        refine_sampler, sigmas = sampling_profile(
            refine_sampler, steps, denoise, video_shift, scheduler=scheduler,
        )

        max_refmod_blocks = int(config.get("refmod_max_blocks", DEFAULT_FACE_REFINE["refmod_max_blocks"]))
        refmod_scale = float(config.get("refmod_scale", DEFAULT_FACE_REFINE["refmod_scale"]))
        refmod_max_tokens = int(config.get("refmod_max_tokens", DEFAULT_FACE_REFINE["refmod_max_tokens"]))
        identity_match = bool(config.get("identity_match", DEFAULT_FACE_REFINE["identity_match"]))

        grouped_refmod_entries = []
        visual_group_count = 0
        if active_refmods:
            from pathlib import Path as _Path
            from .refmod_replay import _kind as _rm_kind, format_refmod_hints, group_entries_by_source

            grouped_refmod_entries = group_entries_by_source(active_refmods)
            for grp in grouped_refmod_entries:
                has_vis = False
                for ent in grp:
                    comp = getattr(ent, "components", "all")
                    v_str = float(getattr(ent, "visual_strength", 1.0))
                    if comp not in ("all", "visual") or v_str <= 0:
                        continue
                    src = getattr(ent, "source", None)
                    if isinstance(src, _Path):
                        has_vis = True
                        break
                    if src is not None and hasattr(src, "latent"):
                        meta = src.metadata() if callable(getattr(src, "metadata", None)) else {}
                        if _rm_kind(meta if isinstance(meta, dict) else {}, src.latent.shape) != "audio":
                            has_vis = True
                            break
                if has_vis:
                    visual_group_count += 1
            hints = format_refmod_hints(active_refmods)
            if hints:
                logger.info("[Mie-Tela] Face refine RefMod hints:\n%s", hints)
        # Enable ArcFace identity matching whenever multiple tracks OR multiple visual RefMod identities exist,
        # so a single face never blends two RefMods and multi-face shots never swap identities.
        use_identity_match = identity_match and visual_group_count > 0 and (
            len(tracks) > 1 or visual_group_count > 1
        )
        logger.info(
            "[Mie-Tela] %s: %d track(s), canvas %s, %d steps, denoise=%.2f, %s.",
            label, len(tracks), "per person" if body else f"{canvas_size}x{canvas_size}", steps, denoise,
            f"{len(active_refmods)} RefMod(s)" if active_refmods else "base model, no refs",
        )

        progress = utils.ProgressBar(1 + 3 * len(tracks))
        # Resolve text conditioning BEFORE loading the Video VAE so a cache-miss Qwen3-VL load
        # does not immediately evict the freshly loaded Video VAE back out of VRAM.
        cond_key = (model_type, str(text_encoder), str(plato_key or ""), prompt, id(encode_conditions_fn))
        if supplied_base_positive is not None:
            base_positive = _clone_text_only_positive(supplied_base_positive)
            supplied_base_positive = None
            if len(_TEXT_COND_CACHE) >= _TEXT_COND_CACHE_MAX:
                _TEXT_COND_CACHE.pop(next(iter(_TEXT_COND_CACHE)))
            _TEXT_COND_CACHE[cond_key] = _clone_text_only_positive(base_positive)
        else:
            cached_cond = _TEXT_COND_CACHE.get(cond_key)
            if cached_cond is not None:
                base_positive = _clone_text_only_positive(cached_cond)
            else:
                encode_video_vae = condition_video_vae if "crispvae" in str(video_vae or "").lower() else video_vae
                encode_kwargs = dict(
                    text_encoder=text_encoder,
                    video_vae=encode_video_vae,
                    audio_vae=audio_vae,
                    vae_cache=vae_cache,
                )
                if plato_key not in (None, "none"):
                    encode_kwargs["plato_key"] = plato_key
                base_positive, clip = encode_conditions_fn(
                    model_type,
                    (canvas_size, canvas_size, n_frames),
                    prompt,
                    None,
                    None,
                    [],
                    None,
                    None,
                    **encode_kwargs,
                )
                if len(_TEXT_COND_CACHE) >= _TEXT_COND_CACHE_MAX:
                    _TEXT_COND_CACHE.pop(next(iter(_TEXT_COND_CACHE)))
                _TEXT_COND_CACHE[cond_key] = _clone_text_only_positive(base_positive)
                # Unload Qwen3-VL from ComfyUI model_management BEFORE dropping the Python reference
                # so LoadedModel weakrefs remain live during DynamicVRAM/VBAR eviction.
                _unload_comfy_object(clip)
                if hasattr(model_management, "unload_all_models"):
                    model_management.unload_all_models()
                release_comfy_dynamic_vram(model_management)
                clip = None
                import gc
                gc.collect()
                model_management.soft_empty_cache()
        progress.update(1)

        vae = load_vae_fn(video_vae, condition_video_vae, cache=vae_cache)
        # CrispVAE is decode-only; fall back to an encode-capable H3 video VAE for encoding crops and conditions.
        is_decode_only = type(vae).__name__ == "CrispVAEWrapper" or "crispvae" in str(video_vae or "").lower()
        if is_decode_only:
            try:
                encode_video_vae = condition_video_vae
                encode_vae = load_vae_fn(encode_video_vae, encode_video_vae, cache=vae_cache)
            except FileNotFoundError:
                encode_video_vae = VIDEO_VAE
                encode_vae = load_vae_fn(encode_video_vae, encode_video_vae, cache=vae_cache)
            logger.info("[Mie-Tela] Face refine: using %s for encoding and CrispVAE for decoding.", encode_video_vae)
        else:
            encode_vae = vae
            encode_video_vae = video_vae

        cancel_roundtrip = bool(config.get("vae_roundtrip_cancel", True))
        padding = float(config.get("padding", DEFAULT_FACE_REFINE["padding"]))
        smooth_window = int(config.get("smooth_window", DEFAULT_FACE_REFINE["smooth_window"]))
        paste_region = paste_region_cfg
        mask_preset = str(config.get("mask_preset", DEFAULT_FACE_REFINE["mask_preset"]))
        mask_dilation = int(config.get("mask_dilation", DEFAULT_FACE_REFINE["mask_dilation"]))
        mask_grow_percent = float(config.get("mask_grow_percent", DEFAULT_FACE_REFINE["mask_grow_percent"]))
        feather = int(config.get("feather", DEFAULT_FACE_REFINE["feather"]))
        feather_percent = float(config.get("feather_percent", DEFAULT_FACE_REFINE["feather_percent"]))
        colour_match = float(config.get("colour_match", DEFAULT_FACE_REFINE["colour_match"]))
        blend_mode = str(config.get("blend_mode", DEFAULT_FACE_REFINE["blend_mode"]))
        blend = float(config.get("blend", DEFAULT_FACE_REFINE["blend"]))

        # Run every VAE encode, then every Tela refine, then every decode. Interleaving them per track
        # would park and reload the resident Tela worker around each ComfyUI VAE call.
        refine_spark, strip_spark = _refine_spark_mode(spark, host_options, body=body)
        refine_host_options = _face_host_options(host_options, config, strip_spark=strip_spark)
        transforms, encoded_tracks, active_tracks, track_embs, track_hulls, track_semantics = [], [], [], [], [], []
        track_pose_sigs = []
        track_mouth_stats = []
        identity_app = (shared_identity_app if shared_identity_app is not None
                        else (_get_identity_app(need_landmarks=need_hulls) if (use_identity_match or need_hulls) else None))
        person_detector = load_detector(detector_name) if body else None
        # Pre-compute scene-relative canvas sizes across active (non-closeup-skipped) face tracks so
        # the largest refined face always uses the exact configured canvas_size and smaller faces
        # scale proportionally to their face size ratio.
        face_canvases: list[int] = []
        if not body:
            eligible_indices = []
            for idx, track in enumerate(tracks):
                boxes_seen = [b for b, seen in zip(track["boxes"], track["detected"]) if seen and b is not None]
                if not boxes_seen:
                    continue
                fh_scale = float(track.get("box_height_scale", 1.0))
                min_frac = min(((b[3] - b[1]) * fh_scale) / max(float(src_h), 1.0) for b in boxes_seen)
                if min_frac < 0.60:
                    eligible_indices.append(idx)
            eligible_canvases = _scene_face_canvases(
                [tracks[i] for i in eligible_indices], canvas_size, min_canvas=min(320, canvas_size),
            )
            canvas_by_idx = dict(zip(eligible_indices, eligible_canvases))
            face_canvases = [canvas_by_idx.get(i, canvas_size) for i in range(len(tracks))]

        body_canvases = _scene_body_canvases(tracks, src_w, src_h, padding, body_canvas) if body else []
        for idx, track in enumerate(tracks):
            if body:
                canvas = body_canvases[idx]
            else:
                eff_canvas = face_canvases[idx]
                canvas = (eff_canvas, eff_canvas)
            transform = build_track_transform(
                track, src_w, src_h, *canvas,
                padding=padding, smooth_window=smooth_window, cuts=cuts,
                images=images if any(b is None for b in track["boxes"]) else None,
                **({"taper_closeups": False} if body else {}),
            )
            if max(transform["weights"], default=0.0) <= 0.0:
                progress.update(3)
                continue
            s0, s1 = _active_frame_span(transform["weights"], n_frames)
            transform["frame_span"] = (s0, s1)
            if (s0, s1) != (0, n_frames):
                transform["boxes"] = transform["boxes"][s0:s1]
                transform["face_rect"] = transform["face_rect"][s0:s1]
                transform["detected"] = transform["detected"][s0:s1]
                transform["weights"] = transform["weights"][s0:s1]
                crops = crop_track_frames(images[s0:s1], transform)
            else:
                crops = crop_track_frames(images, transform)
            if active_refmods and crops.shape[0] > 0:
                from .refmod_replay import compute_pose_signature
                sample_ids = sorted({0, crops.shape[0] // 2, crops.shape[0] - 1})
                sigs = [compute_pose_signature(crops[fi]) for fi in sample_ids]
                avg_sig = [sum(s[k] for s in sigs) / len(sigs) for k in range(len(sigs[0]))]
                snorm = math.sqrt(sum(v * v for v in avg_sig))
                track_pose_sigs.append([v / snorm for v in avg_sig] if snorm > 1e-6 else None)
            else:
                track_pose_sigs.append(None)
            if body:
                span_cuts = [c - s0 for c in cuts if s0 < c < s1] if cuts else None
                sem = _person_masks(crops, person_detector, transform["face_rect"], mask_dilation, cuts=span_cuts)
            elif track.get("is_fallback"):
                # Keep person-fallback tracks strictly bounded to the tight face ellipse.
                sem = None
            else:
                sem = _extract_semantic_masks(crops, mask_preset) if need_semantic else None
            track_semantics.append(sem)
            want_track_emb = use_identity_match and _precomputed_refmod_assignments is None
            want_track_hulls = need_hulls and sem is None
            if want_track_hulls and want_track_emb:
                # Single InsightFace pass extracts both 106-pt hulls and ArcFace track embedding.
                t_hulls, t_emb = _extract_face_hulls_and_embedding(
                    crops, identity_app, face_rects=transform["face_rect"],
                    want_hulls=True, want_embedding=True,
                )
                track_hulls.append(t_hulls)
                track_embs.append(t_emb)
            else:
                if want_track_emb:
                    track_embs.append(_track_identity_embedding(crops, identity_app))
                track_hulls.append(
                    _extract_face_hulls(crops, identity_app, face_rects=transform["face_rect"])
                    if want_track_hulls else None
                )
            encoded = encode_vae.encode(crops)
            if encoded.ndim != 5 or encoded.shape[0] != 1:
                raise ValueError(f"Expected H3 video latent [1, 24, T, H, W] for face refine, got {tuple(encoded.shape)}.")
            video_geometry(encoded)
            if not body and _precomputed_speaking_flags is None:
                track_mouth_stats.append(
                    _track_mouth_activity(crops, transform["face_rect"], transform["detected"])
                )
            active_tracks.append(track)
            transforms.append(transform)
            encoded_tracks.append(encoded.detach().to("cpu"))
            del crops, encoded
            progress.update(1)
        if person_detector is not None:
            person_detector = None
            _release_detector_cache()

        # Drop the separate encode VAE BEFORE decoding RefMod thumbnails or launching Tela so two
        # Video VAEs never coexist in VRAM and DynamicVRAM VBAR pages are freed before dropping refs.
        if is_decode_only and encode_vae is not vae:
            _unload_comfy_object(encode_vae)
            if hasattr(model_management, "unload_all_models"):
                model_management.unload_all_models()
            release_comfy_dynamic_vram(model_management)
            if isinstance(vae_cache, dict):
                for cache_key in [k for k, val in vae_cache.items() if val is encode_vae]:
                    del vae_cache[cache_key]
            encode_vae = None
            import gc
            gc.collect()
            model_management.soft_empty_cache()
        else:
            encode_vae = None

        # Load refine's own RefMods only now, after detection, text and VAE encoding released their memory.
        refmod_prefer = "body" if body else "face"
        visual_refmod_groups = []
        if active_refmods:
            from .refmod_replay import replay_blocks

            # Audio is held fixed during face/body refine; skip loading audio RefMod tensors from disk,
            # and cap/downscale visual RefMod blocks + total tokens to avoid quadratic attention OOM.
            if use_identity_match:
                for group in grouped_refmod_entries:
                    eb = replay_blocks(
                        group, include_audio=False, max_blocks=max_refmod_blocks,
                        latent_scale=refmod_scale, max_total_tokens=refmod_max_tokens,
                        compact_dtype=True, prefer="face", prompt=prompt,
                    )
                    if eb:
                        entry_refmod_blocks.append(eb)
                        visual_refmod_groups.append(group)
                # Fast path: 1 track + 1 visual RefMod group (e.g. 1 visual + 1 audio entry) needs no ArcFace decode.
                if len(active_tracks) == 1 and len(entry_refmod_blocks) == 1:
                    sig0 = track_pose_sigs[0] if track_pose_sigs else None
                    refmod_blocks = replay_blocks(
                        visual_refmod_groups[0], include_audio=False, max_blocks=max_refmod_blocks,
                        latent_scale=refmod_scale, max_total_tokens=refmod_max_tokens,
                        compact_dtype=True, prefer=refmod_prefer, target_pose_sig=sig0, prompt=prompt,
                    ) or entry_refmod_blocks[0]
                    use_identity_match = False
            elif len(active_tracks) <= 1:
                sig0 = track_pose_sigs[0] if track_pose_sigs else None
                refmod_blocks = replay_blocks(
                    active_refmods, include_audio=False, max_blocks=max_refmod_blocks,
                    latent_scale=refmod_scale, max_total_tokens=refmod_max_tokens,
                    compact_dtype=True, prefer=refmod_prefer, target_pose_sig=sig0, prompt=prompt,
                )
        use_identity_match = use_identity_match and bool(entry_refmod_blocks)
        positive = (
            [[text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *refmod_blocks]}]
             for text, meta in base_positive]
            if refmod_blocks else base_positive
        )

        # Match each track to its own RefMod entry (and pose-matched blocks when body refine or multi-track).
        if active_refmods and not use_identity_match and len(active_tracks) > 1:
            track_positives = []
            for ti in range(len(active_tracks)):
                sig_t = track_pose_sigs[ti] if ti < len(track_pose_sigs) else None
                tb = replay_blocks(
                    active_refmods, include_audio=False, max_blocks=max_refmod_blocks,
                    latent_scale=refmod_scale, max_total_tokens=refmod_max_tokens,
                    compact_dtype=True, prefer=refmod_prefer, target_pose_sig=sig_t, prompt=prompt,
                )
                track_positives.append(
                    [[text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *tb]}]
                     for text, meta in base_positive]
                    if tb else base_positive
                )
        else:
            track_positives = [positive] * len(active_tracks)
        if use_identity_match and len(active_tracks) > 0:
            from pathlib import Path as _Path

            def _matched_blocks_for_track(ri, ti):
                if ri < len(visual_refmod_groups):
                    grp = visual_refmod_groups[ri]
                    sig_t = track_pose_sigs[ti] if ti < len(track_pose_sigs) else None
                    # Re-rank views by pose/angle for body refine or multi-view face bundles.
                    is_multiview = len(grp) > 1 or isinstance(getattr(grp[0], "source", None), _Path)
                    if body or (sig_t is not None and is_multiview):
                        tb = replay_blocks(
                            grp, include_audio=False, max_blocks=max_refmod_blocks,
                            latent_scale=refmod_scale, max_total_tokens=refmod_max_tokens,
                            compact_dtype=True, prefer=refmod_prefer, target_pose_sig=sig_t, prompt=prompt,
                        )
                        if tb:
                            return tb
                return entry_refmod_blocks[ri]

            if _precomputed_refmod_assignments is not None and len(_precomputed_refmod_assignments) == len(active_tracks):
                assignments = list(_precomputed_refmod_assignments)
                for ti, ri in enumerate(assignments):
                    if ri is not None and 0 <= ri < len(entry_refmod_blocks):
                        matched = _matched_blocks_for_track(ri, ti)
                        track_positives[ti] = [
                            [text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *matched]}]
                            for text, meta in base_positive
                        ]
            elif identity_app is not None:
                refmod_embs = [
                    _refmod_group_embedding(visual_refmod_groups[ri], eb, vae, identity_app)
                    for ri, eb in enumerate(entry_refmod_blocks)
                ]
                assignments = _match_tracks_to_refmods(track_embs, refmod_embs)
                if _out_refmod_assignments is not None:
                    _out_refmod_assignments.clear()
                    _out_refmod_assignments.extend(assignments)
                for ti, ri in enumerate(assignments):
                    if ri is not None:
                        matched = _matched_blocks_for_track(ri, ti)
                        track_positives[ti] = [
                            [text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *matched]}]
                            for text, meta in base_positive
                        ]
                    logger.info("[Mie-Tela] Face refine identity match: track %d -> %s",
                                ti, f"refmod {ri}" if ri is not None else "base (no matching refmod)")
            elif len(entry_refmod_blocks) == 1:
                logger.warning(
                    "[Mie-Tela] Face refine: InsightFace unavailable; applying single RefMod to all %d track(s).",
                    len(active_tracks),
                )
                only = entry_refmod_blocks[0]
                only_pos = [
                    [text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *only]}]
                    for text, meta in base_positive
                ]
                track_positives = [only_pos] * len(active_tracks)
            else:
                logger.warning(
                    "[Mie-Tela] Face refine: InsightFace unavailable; skipping multi-RefMod identity matching "
                    "across %d RefMod(s) to avoid mixing identities.",
                    len(entry_refmod_blocks),
                )

        # Determine which face tracks are actively speaking so silent bystanders receive neither
        # speech audio nor spoken-dialogue prompt conditioning (preventing wrong-face lip-sync).
        if body or not active_tracks:
            speaking_flags = [True] * len(active_tracks)
        elif _precomputed_speaking_flags is not None and len(_precomputed_speaking_flags) == len(active_tracks):
            speaking_flags = [bool(v) for v in _precomputed_speaking_flags]
        else:
            speaking_flags = _classify_speaking_tracks(track_mouth_stats, active_tracks, prompt, audio_latent)
            if _out_speaking_flags is not None:
                _out_speaking_flags.clear()
                _out_speaking_flags.extend(speaking_flags)
        any_silent_track = (not body) and any(not s for s in speaking_flags)
        if any_silent_track:
            for ti, is_spk in enumerate(speaking_flags):
                if not is_spk:
                    st = track_mouth_stats[ti] if ti < len(track_mouth_stats) else {}
                    logger.info(
                        "[Mie-Tela] Face refine: muting speech audio/dialogue on non-speaking track %d "
                        "(mouth_ratio=%.2f, excess=%.4f).",
                        ti, float(st.get("ratio", 0.0)), float(st.get("excess", 0.0)),
                    )

        # Release temporary RefMod containers, file cache, YOLO, InsightFace, and ComfyUI VAEs
        # BEFORE launching Tela refine so 8 GB GPUs do not OOM in Tela's preflight VRAM check.
        # Unload ComfyUI models BEFORE dropping Python refs so DynamicVRAM VBAR weakrefs stay live.
        base_positive = None
        positive = None
        refmod_blocks.clear()
        entry_refmod_blocks.clear()
        if active_refmods:
            from .refmod_replay import clear_cache as clear_refmod_cache
            clear_refmod_cache()
        shared_identity_app = None
        identity_app = None
        track_embs.clear()
        if isinstance(vae_cache, dict):
            for val in list(vae_cache.values()):
                _unload_comfy_object(val)
        if vae is not None:
            _unload_comfy_object(vae)
        if hasattr(model_management, "unload_all_models"):
            model_management.unload_all_models()
        release_face_refine_vram()
        if vae is not None:
            if isinstance(vae_cache, dict):
                for cache_key in [k for k, val in vae_cache.items() if val is vae]:
                    del vae_cache[cache_key]
            vae = None
        import gc
        gc.collect()
        model_management.soft_empty_cache()

        # If non-speaking tracks exist and the prompt contains spoken dialogue/speech directives,
        # encode a dialogue-stripped visual conditioning (cached across stages & runs) after VAEs are offloaded.
        if any_silent_track and _prompt_has_dialogue(prompt):
            silent_prompt = _strip_dialogue_for_silent_face(prompt)
            silent_cond_key = (model_type, str(text_encoder), str(plato_key or ""), silent_prompt, id(encode_conditions_fn))
            cached_silent = _TEXT_COND_CACHE.get(silent_cond_key)
            if cached_silent is not None:
                silent_positive = _clone_text_only_positive(cached_silent)
            else:
                encode_video_vae = condition_video_vae if "crispvae" in str(video_vae or "").lower() else video_vae
                silent_enc_kw = dict(
                    text_encoder=text_encoder,
                    video_vae=encode_video_vae,
                    audio_vae=audio_vae,
                    vae_cache=vae_cache,
                )
                if plato_key not in (None, "none"):
                    silent_enc_kw["plato_key"] = plato_key
                silent_raw, clip = encode_conditions_fn(
                    model_type,
                    (canvas_size, canvas_size, n_frames),
                    silent_prompt,
                    None,
                    None,
                    [],
                    None,
                    None,
                    **silent_enc_kw,
                )
                silent_positive = _clone_text_only_positive(silent_raw)
                del silent_raw
                if len(_TEXT_COND_CACHE) >= _TEXT_COND_CACHE_MAX:
                    _TEXT_COND_CACHE.pop(next(iter(_TEXT_COND_CACHE)))
                _TEXT_COND_CACHE[silent_cond_key] = _clone_text_only_positive(silent_positive)
                _unload_comfy_object(clip)
                if hasattr(model_management, "unload_all_models"):
                    model_management.unload_all_models()
                release_comfy_dynamic_vram(model_management)
                clip = None
                gc.collect()
                model_management.soft_empty_cache()
            for ti, is_spk in enumerate(speaking_flags):
                if not is_spk:
                    track_positives[ti] = _swap_positive_base_keeping_refs(track_positives[ti], silent_positive)
            silent_positive = None

        use_spectral = bool(refine_host_options and str(refine_host_options.get("spectral", "")).strip() not in ("", "off"))
        refined_tracks = []
        for idx, (track, transform, encoded) in enumerate(zip(active_tracks, transforms, encoded_tracks)):
            s0, s1 = transform.get("frame_span", (0, n_frames))
            mask = _temporal_face_mask(transform["detected"], encoded.shape[2], transform["weights"])
            if not speaking_flags[idx]:
                # Mute speech audio on non-speaking faces so H3 never lip-syncs silent bystanders.
                track_audio = None
            elif audio_latent is not None and (s0, s1) != (0, n_frames):
                a0 = (s0 * 5) // 3
                a_len = h3_audio_steps(s1 - s0)
                track_audio = align_audio_latent(audio_latent[..., a0 : a0 + a_len], s1 - s0)
            else:
                track_audio = audio_latent
            if auto_denoise:
                area_frac = float(track.get("mean_area", 0.0)) / max(float(src_h * src_w), 1.0)
                t_denoise = denoise_for_face_area(area_frac, denoise)
                track_sigmas = (
                    sampling_profile(refine_sampler, steps, t_denoise, video_shift, scheduler=scheduler)[1]
                    if t_denoise > 0.0 else sigmas
                )
            else:
                track_sigmas = sigmas
            # Tela disables Spectral on partial-noise starts (sigma[0] < 1.0), so only defer video_mask
            # when Spectral can actually run (full-noise start).
            track_use_spectral = use_spectral and track_sigmas.numel() > 0 and float(track_sigmas[0].item()) >= 1.0 - 1e-6
            all_ones = track_use_spectral and bool(torch.all(mask == 1.0))
            refined = refine_latent_fn(
                encoded,
                track_audio,
                track_positives[idx],
                checkpoint,
                loras,
                refine_sampler,
                track_sigmas,
                (int(seed) + idx) % (1 << 64),
                vram_budget,
                video_shift,
                spark=refine_spark,
                audio_shift=audio_shift,
                # Keep the worker warm between tracks; apply the chosen policy after the last one.
                residency_policy=residency_policy if idx == len(encoded_tracks) - 1 else AUTOMATIC,
                host_options=refine_host_options,
                video_mask=None if track_use_spectral else mask,
            )["samples"]
            if track_use_spectral and not all_ones:
                # Tela rejects Spectral with a video mask; apply the temporal mask after sampling.
                m = mask.to(device=refined.device, dtype=refined.dtype)
                refined = encoded.to(device=refined.device, dtype=refined.dtype).lerp(refined, m)
            refined_tracks.append(refined.detach().to("cpu"))
            del refined
            if not cancel_roundtrip:
                encoded_tracks[idx] = None
            track_positives[idx] = None
            progress.update(1)

        # Free conditioning, RefMod blocks, and the weakref-tracked CLIP before heavy VAE decode & stitching.
        clip = None
        base_positive = None
        positive = None
        track_positives = None
        refmod_blocks.clear()
        entry_refmod_blocks.clear()
        gc.collect()
        if vae is None and active_tracks:
            vae = load_vae_fn(video_vae, condition_video_vae, cache=vae_cache)

        if cancel_roundtrip:
            # Decode clean and refined sequentially (batch=1) to halve peak Video VAE VRAM,
            # compute residual deltas in float32 chunks stored as float16 (halving host RAM and PCIe upload),
            # and release each track's latents immediately after decoding.
            use_flow_lock = bool(config.get("flow_lock", True))
            delta_list = []
            for idx in range(len(active_tracks)):
                encoded = encoded_tracks[idx]
                refined = refined_tracks[idx]
                clean_dec = vae.decode(encoded)
                if clean_dec.ndim == 5:
                    clean_dec = clean_dec.flatten(0, 1)
                clean_f16 = clean_dec[..., :3].to("cpu", dtype=torch.float16).contiguous()
                del clean_dec
                encoded_tracks[idx] = None
                refined_dec = vae.decode(refined)
                if refined_dec.ndim == 5:
                    refined_dec = refined_dec.flatten(0, 1)
                refined_rgb = refined_dec[..., :3]
                if use_flow_lock:
                    refined_rgb = _flow_lock_refined_to_clean(clean_f16, refined_rgb)
                if not (refined_rgb.device.type == "cpu" and refined_rgb.is_contiguous()
                        and native_accel.residual_inplace_f16(clean_f16, refined_rgb)):
                    n_dec = clean_f16.shape[0]
                    for c0 in range(0, n_dec, 16):
                        c1 = min(c0 + 16, n_dec)
                        chunk_f16 = refined_rgb[c0:c1].to("cpu", dtype=torch.float16).contiguous()
                        if not native_accel.residual_inplace_f16(clean_f16[c0:c1], chunk_f16):
                            diff = chunk_f16.float() - clean_f16[c0:c1].float()
                            clean_f16[c0:c1] = diff.to(torch.float16)
                        del chunk_f16
                del refined_rgb, refined_dec
                refined_tracks[idx] = None
                delta_list.append(clean_f16)
                del clean_f16
                progress.update(1)
            encoded_tracks.clear()
            refined_tracks.clear()
            _unload_comfy_object(vae)
            if not _keep_vae_cached and isinstance(vae_cache, dict):
                for cache_key in [k for k, val in vae_cache.items() if val is vae]:
                    del vae_cache[cache_key]
            vae = None
            release_comfy_dynamic_vram(model_management)
            gc.collect()
            model_management.soft_empty_cache()
            result = stitch_residual_tracks(
                result,
                delta_list,
                transforms,
                paste_region=paste_region,
                mask_dilation=mask_dilation,
                mask_grow_percent=mask_grow_percent,
                feather=feather,
                feather_percent=feather_percent,
                colour_match=colour_match,
                blend_mode=blend_mode,
                blend=blend,
                hulls_list=track_hulls,
                semantic_list=track_semantics,
                constrain_semantic_to_face=not body,
            )
            delta_list.clear()
        else:
            encoded_tracks.clear()
            for idx, transform in enumerate(transforms):
                refined = refined_tracks[idx]
                decoded = vae.decode(refined)
                if decoded.ndim == 5:
                    decoded = decoded.flatten(0, 1)
                refined_crops = decoded[..., :3]
                refined_tracks[idx] = None
                nbr_boxes = None
                if len(transforms) >= 2:
                    s0_i, _ = transform.get("frame_span", (0, n_frames))
                    n_loc = len(transform["boxes"])
                    nbr_boxes = []
                    for loc_k in range(n_loc):
                        abs_f = s0_i + loc_k
                        frame_nbrs = []
                        for oj, otr in enumerate(transforms):
                            if oj == idx:
                                continue
                            os0, _ = otr.get("frame_span", (0, n_frames))
                            oloc = abs_f - os0
                            if 0 <= oloc < len(otr["boxes"]):
                                ow = otr.get("weights")
                                if ow is None or float(ow[oloc]) > 0.0:
                                    frame_nbrs.append(_source_face_box(otr, oloc))
                        nbr_boxes.append(frame_nbrs)
                result = stitch_track_frames(
                    result,
                    refined_crops,
                    transform,
                    paste_region=paste_region,
                    mask_dilation=mask_dilation,
                    mask_grow_percent=mask_grow_percent,
                    feather=feather,
                    feather_percent=feather_percent,
                    colour_match=colour_match,
                    blend_mode=blend_mode,
                    blend=blend,
                    hulls=track_hulls[idx],
                    semantic_masks=track_semantics[idx],
                    neighbor_face_boxes=nbr_boxes,
                    in_place=idx > 0,
                    constrain_semantic_to_face=not body,
                )
                del decoded, refined_crops
                progress.update(1)
            refined_tracks.clear()
    finally:
        for val in (encoded_tracks, refined_tracks, delta_list, track_semantics, track_hulls,
                    refmod_blocks, entry_refmod_blocks):
            if val is not None:
                val.clear()
        detector = None
        person_detector = None
        shared_identity_app = None
        identity_app = None
        _unload_comfy_object(clip)
        _unload_comfy_object(vae)
        _unload_comfy_object(encode_vae)
        clip = None
        vae = None
        encode_vae = None
        base_positive = None
        positive = None
        track_positives = None
        release_face_refine_vram()
        import gc
        gc.collect()
        model_management.soft_empty_cache()

    return result
