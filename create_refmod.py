"""Create native Tela RefMods and hand them to Ref2VA without a model-list refresh."""
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
from comfy_api.latest import io, ui

from . import face_refine, native_accel
from .backend import (allocate_comfy_task_directory, find_executable, prepare_vram_for_subprocess,
                      run_output_process, tela_subprocess_env, temporary_inputs)
from .cli_media import pictures_input, upright_video_source, write_pictures
from .nodes import AUDIO_VAE, VIDEO_VAE, TelaRuntimeNode, ordered_reference_pictures, save_audio_reference
from .refmod_options import RefMod
from .refmod_replay import BODY_DETAIL_TAG, BODY_POSE_TAG, CLOSE_UP_TAG, compute_pose_signature
from .sampler_node import SELECT_VAE
from .sampler_v2 import CATEGORY, TelaOptions
from .tagged_images import (
    TAGGED_IMAGES_TYPE,
    TaggedImage,
    combine_role_and_tags,
    flatten_tagged_images,
    load_image_alpha as _load_image_alpha,
    normalize_tag_list,
    parse_image_tags_field,
    premultiply_alpha as _premultiply_alpha,
    premultiply_rgba_tensor,
)

CONCEPT_TYPES = (
    "generic",
    "identity",
    "identity_voice",
    "pose_motion",
    "clothing",
    "background",
    "style",
    "voice",
    "singing",
    "music_style",
    "sound_fx",
    "ambience",
)
CURVE_OPTIONS = ("none", "fade_in", "fade_out", "bump", "dip")
CURVE_DIRECTIONS = ("inherit", "constant", "concept_at_start", "concept_at_middle", "concept_at_end", "concept_at_ends")
CURVE_SHAPES = ("linear", "ease", "sigmoid", "tanh", "quadratic", "cubic", "exponential", "stair", "elastic", "bump", "dip")
PRESET_OPTIONS = ("identity_hq", "identity_compact", "style_compact", "motion_sequence", "manual")
_LEGACY_PRESET_ALIASES = {"auto": "identity_hq"}
MULTI_REF_MODES = ("separate", "stack", "merge", "consolidate")
DTYPE_OPTIONS = ("f16", "bf16", "f32")
_TORCH_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
_RESERVED_SUBDIRS = {"graph_presets", ".git", "__pycache__"}
_GPU_NUMEL_THRESHOLD = 262_144
# RefMod tokens ride through every sampling step. One visual token covers 32x32 pixels (2x2 latent cells).
# Direct H3 Video VAE encoding stays 100% on-manifold: 32x32 latent (512px, 256 tok, 48 KB) keeps ~0.976 ArcFace,
# 40x40 latent (640px, 400 tok, 75 KB) keeps ~0.989 ArcFace, whereas spatial latent pooling/averaging destroys faces.
AUTO_IMAGE_TOKENS = 10240
AUTO_VIDEO_TOKENS = 16384
COMPACT_VIDEO_TOKENS = 8192
AUTO_MAX_VIEWS = 250  # A v5 bundle holds 256 members, including video and audio.
IDENTITY_PROFILES = {
    "identity_hq": {
        "budget": 0,                 # 0 = keep EVERY user image at full crisp on-manifold resolution (never cut out)
        "keep_all": True,
        "preserve_pixels": True,     # Faithful Lanczos 32px fit only (no artificial unsharp/contrast drift vs raw refs)
        "max_views": AUTO_MAX_VIEWS,
        "max_close_ups": 6,
        "max_suppl_crops": 2,        # Only add supplementary face crops when user provided ZERO portrait shots
        "max_body_views": AUTO_MAX_VIEWS,
        "max_detail_views": AUTO_MAX_VIEWS,
        "face_side_tokens": 20,      # 640x640px (40x40 latent, 400 tok, ~0.989 ArcFace)
        "face_min_tokens": 16,       # 512x512px floor unless source crop is smaller
        "view_min_tokens": 512,      # Never starve any reference image into a blurry thumbnail
        "view_max_tokens": 1024,     # Up to 1.0 MP per image (~144-192 KB FP16), matching raw full references
        "portrait_target_tokens": 1024,
        "portrait_area_frac": 0.25,  # Treat well-framed medium/close portraits as native face anchors
        "max_face_upscale": 1.5,
        "face_dedup_l1": 0.055,
        "face_pad_scale": 1.85,
    },
    "identity_compact": {
        "budget": 0,                 # Keep EVERY user image at compact crisp 0.5 MP (~85-96 KB/img FP16, 98%+ of raw)
        "keep_all": True,
        "preserve_pixels": True,
        "max_views": AUTO_MAX_VIEWS,
        "max_close_ups": 5,
        "max_suppl_crops": 2,
        "max_body_views": AUTO_MAX_VIEWS,
        "max_detail_views": AUTO_MAX_VIEWS,
        "face_side_tokens": 16,      # 512x512px (32x32 latent, 256 tok, 48 KB)
        "face_min_tokens": 12,       # 384x384px
        "view_min_tokens": 384,
        "view_max_tokens": 529,      # 0.5 MP (matches tela native 0.5mp = 736x736 = 46x46 latent, 98.1%+ of raw)
        "portrait_target_tokens": 529,
        "portrait_area_frac": 0.25,
        "max_face_upscale": 1.5,
        "face_dedup_l1": 0.065,
        "face_pad_scale": 1.85,
    },
}
NO_FACE_CONCEPTS = ("pose_motion", "clothing", "background", "style")


def _is_reserved_name(name):
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(name)
    return Path(name).is_reserved()


def file_stem(filename):
    name = filename.strip()
    if name.lower().endswith(".safetensors"):
        name = name[:-len(".safetensors")].strip()
    if (not name or name.startswith(".") or name.endswith(".")
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or (os.name == "nt" and _is_reserved_name(name))):
        raise ValueError("Enter a RefMod filename without folders or reserved characters.")
    return name


def clean_subfolder(subfolder):
    raw = (subfolder or "").strip().replace("\\", "/")
    if not raw:
        return ""
    if os.path.splitdrive(raw)[0] or raw.startswith("/"):
        raise ValueError("RefMod subfolder must be a relative path inside models/refmods.")
    parts = [p for p in raw.split("/") if p]
    for part in parts:
        if (part in (".", "..") or part in _RESERVED_SUBDIRS
                or part.startswith(".") or part.endswith(".")
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in part)
                or (os.name == "nt" and _is_reserved_name(part))):
            raise ValueError(f"Invalid RefMod subfolder segment: {part!r}.")
    return "/".join(parts)


def refmod_root(subfolder=""):
    base = Path(folder_paths.models_dir).resolve() / "refmods"
    sub = clean_subfolder(subfolder)
    target = (base / sub).resolve() if sub else base.resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError("RefMod subfolder escapes models/refmods.") from exc
    return target


def publish_refmod(source, stem, subfolder=""):
    # Stage on the destination volume even when ComfyUI temp is on a different drive.
    root = refmod_root(subfolder)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".creating-") as staging:
        ready = Path(staging) / "ready.tmp"
        try:
            os.link(source, ready)
        except OSError:
            shutil.copyfile(source, ready)
        index = 0
        while True:
            suffix = f"_{index:03d}" if index else ""
            target = root / f"{stem}{suffix}.safetensors"
            try:
                # Neither operation replaces an existing file, even across concurrent jobs.
                if os.name == "nt":
                    ready.rename(target)
                else:
                    os.link(ready, target)
                return target.resolve()
            except FileExistsError:
                index += 1


def _auto_vae_selection(default_name):
    try:
        available = folder_paths.get_filename_list("vae")
    except Exception:
        return None
    target = default_name.casefold()
    match = next((name for name in available if Path(name).name.casefold() == target), None)
    if match is None and target.endswith(".safetensors"):
        amaf_target = target[:-len(".safetensors")] + ".amaf"
        match = next((name for name in available if Path(name).name.casefold() == amaf_target), None)
    return match


def vae_path(selection, label):
    if not selection or selection == SELECT_VAE:
        fallback = _auto_vae_selection(VIDEO_VAE if label == "Video" else AUDIO_VAE)
        if fallback:
            selection = fallback
        else:
            raise ValueError(f"Select the H3 {label} VAE for the connected reference.")
    from .amafloat_checkpoint import materialize_checkpoint
    return str(materialize_checkpoint(Path(folder_paths.get_full_path_or_raise("vae", selection)).resolve()))


def _optional_audio_vae_path(selection):
    try:
        return vae_path(selection, "Audio")
    except (ValueError, FileNotFoundError):
        return None


def extract_video_audio(video_path, out_wav, max_seconds=30.0, sample_rate=32000):
    """Extract a non-silent audio track from a video file without decoding video frames."""
    import wave
    import av
    import numpy as np

    try:
        container = av.open(str(video_path))
    except Exception:
        return None
    with container:
        audio_stream = next((s for s in container.streams.audio if s.codec_context is not None), None)
        if audio_stream is None:
            return None
        in_channels = getattr(audio_stream.codec_context, "channels", 0) or 1
        out_channels = 2 if in_channels >= 2 else 1
        layout = "stereo" if out_channels == 2 else "mono"
        resampler = av.AudioResampler(format="s16", layout=layout, rate=int(sample_rate))
        max_samples = max(1, int(round(float(max_seconds) * sample_rate)))
        chunks = []
        total_samples = 0
        sum_sq = 0.0
        for packet in container.demux(audio_stream):
            model_management.throw_exception_if_processing_interrupted()
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                continue
            for frame in frames:
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    # Packed s16 returns [1, N * channels] interleaved int16.
                    pcm = arr.reshape(-1, out_channels)
                    remaining = max_samples - total_samples
                    if pcm.shape[0] > remaining:
                        pcm = pcm[:remaining]
                    if pcm.shape[0] <= 0:
                        continue
                    f_pcm = pcm.astype(np.float32) / 32768.0
                    sum_sq += float(np.sum(f_pcm * f_pcm))
                    chunks.append(np.ascontiguousarray(pcm, dtype="<i2").tobytes())
                    total_samples += pcm.shape[0]
                    if total_samples >= max_samples:
                        break
                if total_samples >= max_samples:
                    break
            if total_samples >= max_samples:
                break
        if total_samples < max(1, int(sample_rate * 0.05)):
            return None
        rms = math.sqrt(sum_sq / float(total_samples * out_channels))
        if rms < 1e-4:
            return None
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(out_channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            for chunk in chunks:
                wf.writeframes(chunk)
        return Path(out_wav)


def snap_causal_frames(n_frames):
    """Snap down to H3's 17k+5 causal video grid (5, 22, 39, ...) or 1 for still."""
    if n_frames < 1:
        return 0
    if n_frames < 5:
        return 1
    return ((n_frames - 5) // 17) * 17 + 5


def aspect_grid(pool_size, h, w):
    """Compute even (gh, gw) latent dims matching h/w aspect ratio with long edge = pool_size."""
    long_edge = max(2, int(round(pool_size / 2) * 2))
    aspect = h / max(1, w)
    if aspect >= 1.0:
        gh, gw = long_edge, long_edge / aspect
    else:
        gw, gh = long_edge, long_edge * aspect
    gh = max(2, int(round(gh / 2) * 2))
    gw = max(2, int(round(gw / 2) * 2))
    return min(gh, h if h % 2 == 0 else max(2, h - 1)), min(gw, w if w % 2 == 0 else max(2, w - 1))


def _blur_visual_latent(z, factor=8):
    """On-manifold blurred copy of visual latent [1, 24, T, H, W]."""
    _, _, t, h, w = z.shape
    flat = z.float().flatten(1, 2)
    small = F.adaptive_avg_pool2d(flat, (max(1, h // factor), max(1, w // factor)))
    blurred = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return blurred.reshape_as(z)


def apply_latent_mask(z, mask, background_retention=0.0):
    """Blend outside-mask regions toward an on-manifold blurred latent copy."""
    if background_retention >= 1.0:
        return z
    if mask.ndim == 2:
        m = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        m = mask.unsqueeze(1)
    else:
        m = mask
    m = m.float().clamp(0.0, 1.0)
    _, _, t, h, w = z.shape
    if m.shape[0] == 1 and t > 1:
        m = m.expand(t, -1, -1, -1)
    elif m.shape[0] != t:
        idx = torch.linspace(0, m.shape[0] - 1, t, device=m.device).round().long()
        m = m[idx]
    # Area-averaging downscale prevents aliasing thin foreground masks on 2x2-patched latents.
    if m.shape[-2] >= h and m.shape[-1] >= w:
        m_resized = F.adaptive_avg_pool2d(m, (h, w))
    else:
        m_resized = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    weights = (background_retention + (1.0 - background_retention) * m_resized).permute(1, 0, 2, 3).unsqueeze(0)
    weights = weights.to(device=z.device, dtype=torch.float32)
    zf = z.float()
    blurred = _blur_visual_latent(zf)
    return (weights * zf + (1.0 - weights) * blurred).to(z.dtype)


def _spatial_edge_loss(pred, target):
    """Finite-difference L1 loss on H/W to preserve sharp edges during compression refinement."""
    dh = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :],
                   target[..., 1:, :] - target[..., :-1, :]) if pred.shape[-2] > 1 else 0.0
    dw = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1],
                   target[..., :, 1:] - target[..., :, :-1]) if pred.shape[-1] > 1 else 0.0
    return dh + dw


def _upsample_latent(param, target_shape):
    """Fast 4D bilinear for T=1 images, 5D trilinear for multi-frame videos."""
    t, h, w = target_shape
    if param.shape[2] == 1 and t == 1:
        return F.interpolate(param[:, :, 0], size=(h, w), mode="bilinear", align_corners=False).unsqueeze(2)
    return F.interpolate(param, size=(t, h, w), mode="trilinear", align_corners=False)


def _channel_stat_loss(param, target_mean, target_std):
    """Keep compressed latent channel moments on the H3 VAE manifold (prevents ringing/hue drift)."""
    dims = tuple(range(2, param.ndim))
    p_mean = param.mean(dim=dims)
    p_std = (param.var(dim=dims, unbiased=False) + 1e-8).sqrt()
    return F.mse_loss(p_mean, target_mean) + F.mse_loss(p_std, target_std)


def _latent_detail_score(z):
    """Spatial gradient energy of a [1, C, T, H, W] latent; higher means sharper eyes/features."""
    if z.device.type == "cpu" and z.dtype == torch.float32 and z.is_contiguous():
        native = native_accel.latent_detail_score(z)
        if native is not None:
            return native
    zf = z.float()
    dh = (zf[..., 1:, :] - zf[..., :-1, :]).abs().mean() if zf.shape[-2] > 1 else 0.0
    dw = (zf[..., :, 1:] - zf[..., :, :-1]).abs().mean() if zf.shape[-1] > 1 else 0.0
    return float(dh + dw)


def _shift_2d(z, dy, dx):
    """Shift a [1, C, 1, H, W] latent by (dy, dx) cells using replicate border padding."""
    if dy == 0 and dx == 0:
        return z
    _, _, _, h, w = z.shape
    pad_l, pad_r = max(0, dx), max(0, -dx)
    pad_t, pad_b = max(0, dy), max(0, -dy)
    padded = F.pad(z[:, :, 0], (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    y0 = max(0, -dy)
    x0 = max(0, -dx)
    return padded[:, :, y0:y0 + h, x0:x0 + w].unsqueeze(2)


def _pearson_corr(a, b):
    if (a.device.type == "cpu" and b.device.type == "cpu"
            and a.dtype == torch.float32 and b.dtype == torch.float32
            and a.is_contiguous() and b.is_contiguous()):
        native = native_accel.pearson_corr(a, b)
        if native is not None:
            return native
    af = a.reshape(-1)
    bf = b.reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(af.norm() * bf.norm())
    if denom < 1e-8:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float((af * bf).sum() / denom)


def _shift_align_2d(candidate, anchor, max_shift=2):
    """Align candidate [1, C, 1, H, W] to anchor via small integer-cell shift maximizing correlation."""
    _, _, _, ah, aw = anchor.shape
    cand = candidate
    if cand.shape[-2:] != (ah, aw):
        cand = F.interpolate(cand[:, :, 0], size=(ah, aw), mode="bilinear", align_corners=False).unsqueeze(2)
    best_corr = _pearson_corr(cand, anchor)
    best_shift = (0, 0)
    limit = min(max_shift, max(0, min(ah, aw) // 4))
    for dy in range(-limit, limit + 1):
        for dx in range(-limit, limit + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = _shift_2d(cand, dy, dx)
            corr = _pearson_corr(shifted, anchor)
            if corr > best_corr + 1e-4:
                best_corr = corr
                best_shift = (dy, dx)
    aligned = _shift_2d(cand, *best_shift) if best_shift != (0, 0) else cand
    return aligned, best_corr


def _view_similarity(z_a, z_b, grid=16):
    """Aspect-guarded, shift-tolerant Pearson correlation on a pooled comparison grid."""
    _, _, _, ha, wa = z_a.shape
    _, _, _, hb, wb = z_b.shape
    asp_a = float(wa) / float(max(1, ha))
    asp_b = float(wb) / float(max(1, hb))
    if max(asp_a / asp_b, asp_b / asp_a) > 1.5:
        return -1.0
    gh = min(grid, ha, hb)
    gw = min(grid, wa, wb)
    pa = F.adaptive_avg_pool2d(z_a[:, :, 0], (gh, gw)).unsqueeze(2)
    pb = F.adaptive_avg_pool2d(z_b[:, :, 0], (gh, gw)).unsqueeze(2)
    _, corr = _shift_align_2d(pb, pa, max_shift=1)
    return corr


def refine_compressed_latent(z_small, z_full, steps=300, lr=0.025, edge_weight=0.1,
                             stat_weight=0.05, min_delta=1e-5, patience=35, device=None,
                             check_every=10):
    """Model-free refinement with CosineAnnealingLR, MSE + edge + manifold-stat loss, and best snapshot."""
    if steps <= 0:
        return z_small
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        model_management.free_memory(1 << 30, device)
    target = param = opt = sched = best_param = None
    try:
        with torch.inference_mode(False), torch.set_grad_enabled(True):
            target = z_full.detach().to(device=device, dtype=torch.float32).clone()
            param = torch.nn.Parameter(z_small.detach().to(device=device, dtype=torch.float32).clone())
            dims = tuple(range(2, target.ndim))
            tgt_mean = target.mean(dim=dims).detach()
            tgt_std = (target.var(dim=dims, unbiased=False) + 1e-8).sqrt().detach()
            opt = torch.optim.Adam([param], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
            size = tuple(target.shape[2:])
            best_loss = float("inf")
            best_param = param.detach().clone()
            stale = 0
            stride = max(1, int(check_every))
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                up = _upsample_latent(param, size)
                loss = F.mse_loss(up, target)
                if edge_weight > 0:
                    loss = loss + edge_weight * _spatial_edge_loss(up, target)
                if stat_weight > 0:
                    loss = loss + stat_weight * _channel_stat_loss(param, tgt_mean, tgt_std)
                loss.backward()
                opt.step()
                sched.step()
                if (step + 1) % stride == 0 or step == steps - 1:
                    val = float(loss.detach())
                    if not math.isfinite(best_loss) or best_loss - val > min_delta * max(1.0, best_loss):
                        best_loss = val
                        best_param = param.detach().clone()
                        stale = 0
                    else:
                        stale += stride
                        if stale >= patience:
                            break
            return best_param.to(device="cpu", dtype=z_small.dtype)
    finally:
        del target, param, opt, sched, best_param
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def refine_compressed_latent_multi(z_small, targets, steps=300, lr=0.025, edge_weight=0.1,
                                   stat_weight=0.05, weights=None, min_delta=1e-5, patience=35,
                                   device=None, check_every=10):
    """Multi-target refinement with weighted shape-grouped pre-averaging and manifold-stat preservation."""
    if steps <= 0 or not targets:
        return z_small
    if len(targets) == 1:
        return refine_compressed_latent(z_small, targets[0], steps=steps, lr=lr, edge_weight=edge_weight,
                                        stat_weight=stat_weight, min_delta=min_delta, patience=patience,
                                        device=device, check_every=check_every)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        model_management.free_memory(1 << 30, device)
    raw_w = [1.0] * len(targets) if weights is None else [max(1e-4, float(w)) for w in weights]
    total_w = sum(raw_w)
    norm_w = [w / total_w for w in raw_w]
    grouped_targets = param = opt = sched = best_param = None
    try:
        # Pre-average identical-shape targets with their weights to cut backward passes per step.
        groups = {}
        for tgt, w in zip(targets, norm_w):
            key = tuple(tgt.shape[2:])
            tf = tgt.detach().to(device="cpu", dtype=torch.float32)
            if key not in groups:
                groups[key] = [tf * w, w]
            else:
                groups[key][0] = groups[key][0] + tf * w
                groups[key][1] += w
        grouped_targets = [
            (shape, (sum_t / w_sum).to(device=device), w_sum)
            for shape, (sum_t, w_sum) in groups.items()
        ]
        groups.clear()
        with torch.inference_mode(False), torch.set_grad_enabled(True):
            param = torch.nn.Parameter(z_small.detach().to(device=device, dtype=torch.float32).clone())
            dims = tuple(range(2, param.ndim))
            tgt_mean = sum(tgt.mean(dim=dims) * w for _, tgt, w in grouped_targets).detach()
            tgt_std = sum((tgt.var(dim=dims, unbiased=False) + 1e-8).sqrt() * w for _, tgt, w in grouped_targets).detach()
            opt = torch.optim.Adam([param], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
            best_loss = float("inf")
            best_param = param.detach().clone()
            stale = 0
            stride = max(1, int(check_every))
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = None
                for size, tgt, weight in grouped_targets:
                    up = _upsample_latent(param, size)
                    term = F.mse_loss(up, tgt)
                    if edge_weight > 0:
                        term = term + edge_weight * _spatial_edge_loss(up, tgt)
                    term = term * weight
                    loss = term if loss is None else (loss + term)
                if stat_weight > 0:
                    loss = loss + stat_weight * _channel_stat_loss(param, tgt_mean, tgt_std)
                loss.backward()
                opt.step()
                sched.step()
                if (step + 1) % stride == 0 or step == steps - 1:
                    val = float(loss.detach())
                    if not math.isfinite(best_loss) or best_loss - val > min_delta * max(1.0, best_loss):
                        best_loss = val
                        best_param = param.detach().clone()
                        stale = 0
                    else:
                        stale += stride
                        if stale >= patience:
                            break
            return best_param.to(device="cpu", dtype=z_small.dtype)
    finally:
        del grouped_targets, param, opt, sched, best_param
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _consolidate_image_cluster(cluster_items, *, mode, pool_size, refinement_steps,
                               edge_weight, device):
    """Select or compress a cluster of similar still-image latents without ghosting misaligned faces."""
    anchor_meta, anchor_z, anchor_detail = cluster_items[0]
    out_meta = dict(anchor_meta)
    tags = list(out_meta.get("tags") or [])
    _, _, _, h0, w0 = anchor_z.shape

    if len(cluster_items) == 1:
        if mode == "compressed":
            gh, gw = aspect_grid(pool_size, h0, w0)
            if (gh, gw) != (h0, w0):
                pooled = F.adaptive_avg_pool3d(anchor_z, (1, gh, gw))
                if refinement_steps > 0:
                    pooled = refine_compressed_latent(
                        pooled, anchor_z, steps=refinement_steps, edge_weight=edge_weight, device=device,
                    )
                out_meta["mode"] = "training"
                out_meta["pool"] = f"1x{gh}x{gw}"
                out_meta["optimize_steps"] = int(refinement_steps)
                tags.append(f"compressed 1x{gh}x{gw}")
                out_meta["tags"] = tags
                return out_meta, pooled, True
        out_meta["tags"] = tags
        return out_meta, anchor_z, False

    # Only blend candidates that are tightly aligned (corr >= 0.96); averaging distinct angles in
    # H3 VAE latent space produces ghosted/double facial features and collapses identity similarity.
    aligned_targets = [anchor_z]
    weights = [max(0.1, anchor_detail) * 1.25]
    for _, cand_z, cand_detail in cluster_items[1:]:
        aligned, corr = _shift_align_2d(cand_z, anchor_z, max_shift=2)
        if mode == "compressed" or corr >= 0.96:
            aligned_targets.append(aligned)
            weights.append(max(0.05, cand_detail) * max(0.25, corr))

    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]
    if mode == "compressed":
        gh, gw = aspect_grid(pool_size, h0, w0)
        if (gh, gw) == (h0, w0):
            fused = anchor_z if len(aligned_targets) == 1 else sum(t * w for t, w in zip(aligned_targets, norm_w))
            tags.append(f"consolidated {len(cluster_items)}->1x{h0}x{w0}")
        else:
            init = sum(F.adaptive_avg_pool3d(t, (1, gh, gw)) * w for t, w in zip(aligned_targets, norm_w))
            if refinement_steps > 0:
                fused = refine_compressed_latent_multi(
                    init, aligned_targets, steps=refinement_steps, edge_weight=edge_weight,
                    weights=norm_w, device=device,
                )
            else:
                fused = init
            out_meta["mode"] = "training"
            out_meta["pool"] = f"1x{gh}x{gw}"
            out_meta["optimize_steps"] = int(refinement_steps)
            tags.append(f"consolidated {len(cluster_items)}->1x{gh}x{gw}")
    else:
        fused = anchor_z if len(aligned_targets) == 1 else sum(t * w for t, w in zip(aligned_targets, norm_w))
        tags.append(f"consolidated {len(cluster_items)}->1x{h0}x{w0}")
    out_meta["kind"] = "image"
    out_meta["tags"] = tags
    return out_meta, fused, True


def _motion_only_latent(z):
    """Extract normalized temporal motion deltas from a multi-frame visual latent."""
    if z.shape[2] <= 1:
        return z
    zf = z.float()
    diff = zf[:, :, 1:] - zf[:, :, :-1]
    orig_std = float(zf.std())
    diff_std = float(diff.std())
    if diff_std > 1e-6 and orig_std > 1e-6:
        diff = diff * (orig_std / diff_std)
    return diff.to(z.dtype).contiguous()


def _resolve_curve_spec(curve, curve_direction, curve_shape, curve_value):
    if curve_direction and curve_direction != "inherit":
        return [curve_direction, curve_shape, float(curve_value)]
    if curve and curve != "none":
        return curve
    return None


def dedup_frame_indices(z, threshold=0.02):
    """Greedy temporal dedup: drop frames whose normalized mean-abs diff is below threshold."""
    t = z.shape[2]
    if t <= 1 or threshold <= 0.0:
        return list(range(t))
    native = native_accel.dedup_frames(z, threshold=threshold)
    if native is not None:
        return native
    flat = z[0].float()
    kept = [0]
    prev = flat[:, 0]
    for i in range(1, t):
        cur = flat[:, i]
        denom = (cur.abs().mean() + prev.abs().mean()) * 0.5 + 1e-6
        if float((cur - prev).abs().mean() / denom) >= threshold:
            kept.append(i)
            prev = cur
    return kept


def member_tokens(shape, is_audio):
    if is_audio:
        return 2 * shape[-1]
    return shape[2] * (shape[3] // 2) * (shape[4] // 2)


def _normalize_masks(mask, visual_count):
    if mask is None:
        return None
    if mask.ndim == 2:
        batch = mask.unsqueeze(0)
    elif mask.ndim == 3:
        batch = mask
    else:
        raise ValueError("Mask must have shape [H,W] or [B,H,W].")
    if batch.shape[0] == 1:
        return [batch[0] for _ in range(visual_count)]
    if batch.shape[0] != visual_count:
        raise ValueError(
            f"Mask batch has {batch.shape[0]} entries, but there are {visual_count} visual references. "
            "Supply 1 mask (broadcasts) or 1 mask per visual reference."
        )
    return [batch[i] for i in range(visual_count)]


def _read_bundle(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = dict(f.metadata() or {})
        raw = header.get("refmod_meta", header.get("audio_refmod_meta"))
        if raw is None:
            raise ValueError("RefMod output is missing metadata.")
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError("RefMod metadata must be a JSON object.")
        if meta.get("kind") == "bundle":
            members = list(meta.get("members") or [])
            tensors = [f.get_tensor(f"ref_{i}").clone() for i in range(len(members))]
            return header, meta, members, tensors, True
        return header, meta, [meta], [f.get_tensor("latent").clone()], False


def inspect_refmod_summary(path):
    """Header-only inspection of a saved RefMod for UI preview and logging."""
    from safetensors import safe_open
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        raw = header.get("refmod_meta", header.get("audio_refmod_meta"))
        meta = json.loads(raw) if raw else {}
        if meta.get("kind") == "bundle":
            items = [(m, f.get_slice(f"ref_{i}")) for i, m in enumerate(meta.get("members") or [])]
        else:
            items = [(meta, f.get_slice("latent"))]
        total_tokens = 0
        counts = {"image": 0, "video": 0, "audio": 0}
        dtypes = set()
        concepts = []
        triggers = []
        descriptions = []
        for m, sl in items:
            shape = sl.get_shape()
            is_audio = m.get("kind") == "audio" or len(shape) == 4
            kind = "audio" if is_audio else ("image" if shape[2] == 1 else "video")
            counts[kind] += 1
            total_tokens += member_tokens(shape, is_audio)
            dtypes.add(sl.get_dtype())
            c = m.get("concept_type")
            if isinstance(c, str) and c and c != "generic" and c not in concepts:
                concepts.append(c)
            t = m.get("trigger_phrase") or m.get("trigger")
            if isinstance(t, str) and t.strip() and t.strip() not in triggers:
                triggers.append(t.strip())
            d = m.get("description")
            if isinstance(d, str) and d.strip() and d.strip() not in descriptions:
                descriptions.append(d.strip())
    return {
        "file": Path(path).name,
        "size_mb": round(size_mb, 2),
        "tokens": total_tokens,
        "counts": counts,
        "dtypes": sorted(dtypes),
        "concept_type": ", ".join(concepts),
        "trigger_phrase": ", ".join(triggers),
        "description": "; ".join(descriptions),
    }


def _apply_member_annotations(members, *, close_ups=(), member_annotations=None):
    """Stamp role tags, user pose/anatomy tags, and pose signatures onto RefMod members."""
    for i in close_ups:
        if 0 <= i < len(members):
            tags = list(members[i].get("tags") or [])
            if CLOSE_UP_TAG not in tags:
                tags.append(CLOSE_UP_TAG)
            members[i]["tags"] = tags
    if not member_annotations:
        return
    for i, ann in enumerate(member_annotations):
        if i >= len(members) or not ann:
            continue
        tags = list(members[i].get("tags") or [])
        seen = {t.casefold() for t in tags if isinstance(t, str)}
        for tag in ann.get("tags") or ():
            if isinstance(tag, str) and tag.strip() and tag.casefold() not in seen:
                seen.add(tag.casefold())
                tags.append(tag.strip())
        user_tags = [t.strip() for t in (ann.get("user_tags") or ()) if isinstance(t, str) and t.strip()]
        for tag in user_tags:
            if tag.casefold() not in seen:
                seen.add(tag.casefold())
                tags.append(tag)
        if tags:
            members[i]["tags"] = tags
        if user_tags:
            members[i]["user_tags"] = user_tags
        if ann.get("pose_sig"):
            members[i]["pose_sig"] = ann["pose_sig"]


def _effective_member_concept(concept_type, is_audio):
    """Never mislabel an audio member as visual-only identity; keep voice metadata automatic."""
    if not concept_type or concept_type == "generic":
        return "voice" if is_audio else None
    if is_audio and concept_type in ("identity", "pose_motion", "clothing", "background", "style"):
        return "voice"
    return concept_type


def _stamp_bundle_metadata(path, *, concept_type="generic", trigger_phrase="", close_ups=(),
                           visual_dtype=None, member_annotations=None):
    """Stamp metadata/tags/pose signatures and ensure audio latents stay lossless FP32."""
    need_dtype = visual_dtype is not None and visual_dtype in _TORCH_DTYPES
    if (not concept_type or concept_type == "generic") and not trigger_phrase and not close_ups and not need_dtype and not member_annotations:
        return
    from safetensors import SafetensorError
    from safetensors.torch import save_file
    try:
        header, meta, members, tensors, is_bundle = _read_bundle(path)
    except (OSError, ValueError, SafetensorError):
        return
    _apply_member_annotations(members, close_ups=close_ups, member_annotations=member_annotations)
    target_v_dtype = _TORCH_DTYPES[visual_dtype] if need_dtype else None
    has_visual = any(not (m.get("kind") == "audio" or t.ndim == 4) for m, t in zip(members, tensors))
    has_audio = any((m.get("kind") == "audio" or t.ndim == 4) for m, t in zip(members, tensors))
    for idx, m in enumerate(members):
        is_audio = m.get("kind") == "audio" or tensors[idx].ndim == 4
        eff_c = _effective_member_concept(concept_type, is_audio)
        if eff_c:
            m["concept_type"] = eff_c
        if trigger_phrase:
            m["trigger_phrase"] = trigger_phrase
            m["description"] = trigger_phrase
        if target_v_dtype is not None:
            if is_audio:
                if tensors[idx].dtype != torch.float32:
                    tensors[idx] = tensors[idx].to(torch.float32).contiguous()
            elif tensors[idx].dtype != target_v_dtype:
                tensors[idx] = tensors[idx].to(target_v_dtype).contiguous()
    header.pop("audio_refmod_meta", None)
    if is_bundle:
        bundle_concept = "identity_voice" if (concept_type == "identity" and has_visual and has_audio) else concept_type
        if bundle_concept and bundle_concept != "generic":
            meta["concept_type"] = bundle_concept
        if trigger_phrase:
            meta["trigger_phrase"] = trigger_phrase
            meta["description"] = trigger_phrase
        meta["members"] = members
        out_tensors = {f"ref_{i}": t for i, t in enumerate(tensors)}
        header["refmod_meta"] = json.dumps(meta)
    else:
        out_tensors = {"latent": tensors[0]}
        header["refmod_meta"] = json.dumps(members[0])
    save_file(out_tensors, str(path), metadata=header)


def _luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _sharpness_score(luma):
    """Mean absolute 3x3 Laplacian magnitude on [H, W] float32 luminance, ignoring cutout black borders."""
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 1.0
    lap = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1] + luma[2:, 1:-1]
        + luma[1:-1, :-2] + luma[1:-1, 2:]
    ).abs()
    # Ignore sharp synthetic edges along pure-black premultiplied alpha cutout boundaries.
    valid = (
        (luma[1:-1, 1:-1] > 0.02)
        & (luma[:-2, 1:-1] > 0.02)
        & (luma[2:, 1:-1] > 0.02)
        & (luma[1:-1, :-2] > 0.02)
        & (luma[1:-1, 2:] > 0.02)
    )
    if int(valid.sum()) >= max(16, lap.numel() // 10):
        return float(lap[valid].mean())
    return float(lap.mean())


def _safe_luma_contrast_rescue(rgb, luma, strength=0.20):
    """Gently rescue severely flat/hazy images via luminance only, never clipping channels or shifting skin hue."""
    flat = luma.reshape(-1)
    if flat.numel() > 262_144:
        stride = max(1, flat.numel() // 131_072)
        flat = flat[::stride]
    p_low = float(torch.quantile(flat, 0.005))
    p_high = float(torch.quantile(flat, 0.995))
    span = p_high - p_low
    if span >= 0.55 or span < 0.05:
        return rgb, False
    target = ((luma - p_low) / span).clamp(0.0, 1.0) * 0.96 + 0.02
    new_luma = (1.0 - strength) * luma + strength * target
    # Bound gain to prevent dark-shadow noise blowup and cap per-pixel by channel headroom to prevent hue shift.
    ratio = (new_luma / luma.clamp_min(1e-3)).clamp(0.80, 1.25)
    max_safe_ratio = 1.0 / rgb.amax(dim=-1).clamp_min(1e-3)
    ratio = torch.minimum(ratio, max_safe_ratio)
    # Keep near-black pixels unmodified so shadows stay clean.
    shadow_fade = (luma / 0.03).clamp(0.0, 1.0)
    ratio = 1.0 + (ratio - 1.0) * shadow_fade
    return (rgb * ratio.unsqueeze(-1)).clamp(0.0, 1.0), True


def _edge_safe_unsharp(rgb, luma, *, downscaled=False, noise_floor=0.015, max_delta=0.045):
    """Identity-first, soft-cored luminance unsharp mask that keeps skin natural while preserving eyes and tattoo lines."""
    if rgb.shape[0] < 5 or rgb.shape[1] < 5:
        return rgb, False
    score = _sharpness_score(luma)
    if downscaled:
        amount = min(0.14, max(0.0, (0.08 - score) / 0.08 * 0.14))
    else:
        if score >= 0.045:
            return rgb, False
        amount = min(0.22, max(0.0, (0.045 - score) / 0.045 * 0.22))
    if amount <= 0.015:
        return rgb, False
    x = luma.unsqueeze(0).unsqueeze(0)
    blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    blurred = F.avg_pool2d(F.pad(blurred, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    detail = (x - blurred).squeeze(0).squeeze(0)
    # Smooth soft-coring ramp avoids stair-stepping on smooth facial skin while preserving crisp edges.
    soft_gain = ((detail.abs() - noise_floor) / noise_floor).clamp(0.0, 1.0)
    # Fade detail near black/white so highlights and shadows never clip or shift skin hue.
    headroom = (rgb.amin(dim=-1) * 4.0).clamp(0.0, 1.0) * ((1.0 - rgb.amax(dim=-1)) * 4.0).clamp(0.0, 1.0)
    delta = (detail * amount * soft_gain * headroom).clamp(-max_delta, max_delta)
    if float(delta.abs().amax()) < 1e-4:
        return rgb, False
    return (rgb + delta.unsqueeze(-1)).clamp(0.0, 1.0), True


def _lanczos_target_size(h, w, target_megapixels):
    """Compute H3-aligned (32px) (new_h, new_w) <= target_megapixels minimizing facial aspect-ratio distortion."""
    if target_megapixels is None or not math.isfinite(target_megapixels) or target_megapixels <= 0:
        return None
    target_px = float(target_megapixels) * 1_000_000.0
    if h * w <= target_px * 1.05:
        return None
    scale = math.sqrt(target_px / float(h * w))
    step = 32 if (h >= 32 and w >= 32 and target_px >= 32 * 32) else 2
    h_ideal = h * scale
    w_ideal = w * scale
    h_base = max(step, int(h_ideal // step) * step)
    w_base = max(step, int(w_ideal // step) * step)
    aspect = float(w) / float(max(1, h))
    best = None
    best_cost = float("inf")
    for dh in (-step, 0, step):
        ch = h_base + dh
        if ch < step or ch > h:
            continue
        for dw in (-step, 0, step):
            cw = w_base + dw
            if cw < step or cw > w:
                continue
            area = ch * cw
            if area > target_px or (ch >= h and cw >= w):
                continue
            aspect_err = abs(math.log((float(cw) / float(ch)) / aspect))
            area_pen = 0.05 * (1.0 - float(area) / target_px)
            cost = aspect_err + area_pen
            if cost < best_cost:
                best_cost = cost
                best = (ch, cw)
    if best is not None:
        return best
    new_h = max(2, int(round(h_ideal / 2.0) * 2))
    new_w = max(2, int(round(w_ideal / 2.0) * 2))
    if new_h >= h and new_w >= w:
        return None
    return new_h, new_w


def _linked_image_tags(prompt, link) -> tuple[str, ...]:
    """Read pose/anatomy tags from upstream MieTelaLoadTaggedImage / MieTelaTagImage nodes wired to IMAGE sockets."""
    found = []
    cur = link
    for _ in range(4):
        if not (isinstance(cur, list) and len(cur) >= 2 and cur[1] == 0):
            break
        source = prompt.get(str(cur[0]), {})
        ctype = source.get("class_type")
        if ctype in ("MieTelaLoadTaggedImage", "MieTelaTagImage"):
            inputs = source.get("inputs", {})
            role = inputs.get("role", "auto")
            tags = inputs.get("tags", "")
            found.extend(combine_role_and_tags(role if isinstance(role, str) else "auto",
                                               tags if isinstance(tags, str) else ""))
            if ctype == "MieTelaTagImage":
                cur = inputs.get("images.image_0") or inputs.get("image")
                continue
        break
    return normalize_tag_list(found)


def _rgb_image(frame):
    """Return a finite [H, W, 3] float image in 0..1 on the CPU, premultiplying alpha if RGBA."""
    img = torch.nan_to_num(frame.detach().cpu().float(), nan=0.0, posinf=1.0, neginf=0.0)
    if img.ndim == 2:
        img = img.unsqueeze(-1).repeat(1, 1, 3)
    elif img.ndim != 3:
        raise ValueError(f"Reference image must be 2D or 3D [H, W, C], got shape {tuple(img.shape)}.")
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("Reference image has zero width or height.")
    if img.shape[-1] == 1:
        img = img.repeat(1, 1, 3)
    elif img.shape[-1] == 2:
        img = img[..., :1].repeat(1, 1, 3)
    elif img.shape[-1] == 4:
        img = img[..., :3].clamp(0.0, 1.0) * img[..., 3:4].clamp(0.0, 1.0)
    elif img.shape[-1] >= 3:
        img = img[..., :3]
    else:
        raise ValueError(f"Reference image has invalid channel count: {img.shape[-1]}.")
    return img.clamp_(0.0, 1.0)


def optimize_reference_image(frame, target_megapixels=None, size=None, box=None, *, preserve_pixels=False):
    """Optimize a [H, W, C] float image with identity fidelity first and fine-detail preservation second.

    When preserve_pixels=True (used by identity_hq / identity_compact), performs only clean 32px-aligned
    Lanczos downscaling without artificial contrast or unsharp shifts so identity matches raw refs 1:1.
    """
    from PIL import Image

    img = _rgb_image(frame)
    stats = {"resized": False, "contrast": False, "sharpened": False}
    if box is not None:
        if not preserve_pixels:
            # Judge contrast on the whole picture so a close-up keeps the same skin tone as its full view.
            luma = _luma(img)
            if float(luma.std()) > 0.01:
                img, stats["contrast"] = _safe_luma_contrast_rescue(img, luma)
        y0, y1, x0, x1 = box
        img = img[y0:y1, x0:x1]
    h, w, _ = img.shape
    enlarged = size is not None and size[0] * size[1] > h * w
    new_size = size or _lanczos_target_size(h, w, target_megapixels)
    if new_size is not None and new_size != (h, w):
        new_h, new_w = new_size
        pil = Image.fromarray(img.mul(255.0).round_().byte().numpy())
        del img  # A large source must not stay in float while Lanczos runs.
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        img = torch.frombuffer(bytearray(pil.tobytes()), dtype=torch.uint8).reshape(new_h, new_w, 3).float() / 255.0
        stats["resized"] = True

    if not preserve_pixels:
        luma = _luma(img)
        if float(luma.std()) > 0.01:
            if box is None:
                img, did_contrast = _safe_luma_contrast_rescue(img, luma)
                stats["contrast"] = did_contrast
                if did_contrast:
                    luma = _luma(img)
            if not enlarged:
                img, did_sharp = _edge_safe_unsharp(img, luma, downscaled=stats["resized"])
                stats["sharpened"] = did_sharp

    return img.contiguous(), stats


def _token_size(h, w, tokens, enlarge=False):
    """32px-aligned size within a token budget. Small images only snap to the grid unless enlarge is set."""
    scale = math.sqrt(tokens * 1024 / (h * w))
    if not enlarge:
        scale = min(1.0, scale)
    rows, cols = max(1, round(h * scale / 32)), max(1, round(w * scale / 32))
    if rows * cols > tokens or scale < 1.0:
        # Prefer the true aspect ratio over the last few tokens so faces are not stretched.
        sizes = [(r, c) for r in range(max(1, rows - 1), rows + 2) for c in range(max(1, cols - 1), cols + 2) if r * c <= tokens]
        rows, cols = min(sizes, key=lambda s: abs(math.log(s[1] * h / (s[0] * w))) + 0.25 * (1 - s[0] * s[1] / tokens),
                         default=(1, 1))
    return rows * 32, cols * 32


def _share_tokens(wanted, budget):
    """Split a budget evenly and hand what small images leave unused to the larger ones."""
    shares = [0] * len(wanted)
    order = sorted(range(len(wanted)), key=wanted.__getitem__)
    for position, i in enumerate(order):
        shares[i] = min(wanted[i], budget // (len(order) - position))
        budget -= shares[i]
    return shares


def find_reference_faces(frames, masks=None, pad_scale=1.85):
    """Square head-and-hairline boxes (y0, y1, x0, x1) per picture, largest first. Empty without a detector."""
    faces = [[] for _ in frames]
    try:
        detector = face_refine.load_detector(face_refine.resolve_detector("auto", "face"))
    except (ImportError, FileNotFoundError):
        logging.info("[Mie-Tela] No face detector in models/ultralytics. RefMod faces get no close-ups.")
        return faces
    device = model_management.get_torch_device()
    model_management.free_memory(1 << 30, device)
    try:
        for i, frame in enumerate(frames):
            model_management.throw_exception_if_processing_interrupted()
            img = _rgb_image(frame)
            h, w, _ = img.shape
            bgr = img.mul_(255).round_().byte().flip(-1).contiguous().numpy()
            result = detector.predict(bgr, conf=0.5, imgsz=960, device=str(device), verbose=False)[0]
            found = sorted(((max(x1 - x0, y1 - y0), (x0 + x1) / 2, (y0 + y1) / 2)
                            for x0, y0, x1, y1 in result.boxes.xyxy.cpu().tolist()), reverse=True)
            min_face = 48 if min(h, w) >= 512 else 32
            for length, cx, cy in found[:3]:
                # Skip tiny distant faces (too blurry to help) and bystanders behind the subject.
                if length < min_face or length < 0.45 * found[0][0]:
                    continue
                side = min(h, w, round(length * pad_scale))
                y0 = min(max(0, round(cy - length * 0.06 - side / 2)), h - side)
                x0 = min(max(0, round(cx - side / 2)), w - side)
                box = (y0, y0 + side, x0, x0 + side)
                if masks is None or float(_crop_mask(masks[i], box, h, w).mean()) > 0.3:
                    faces[i].append(box)
    finally:
        detector = None
        face_refine.release_face_refine_vram()
    return faces


def extract_face_3d_info(frames, faces):
    """Offline InsightFace 3D pose (pitch, yaw, roll) + ArcFace embeddings for multi-angle selection.

    Only runs when local models/insightface/models/buffalo_l exists on disk (never downloads).
    Returns dict[(frame_idx, box_idx)] -> {"pose": (pitch, yaw, roll) | None, "embedding": np.ndarray | None}.
    """
    info = {}
    candidates = [(i, bi, box) for i, boxes in enumerate(faces or ()) for bi, box in enumerate(boxes)]
    if len(candidates) < 2:
        return info
    insight_root = Path(folder_paths.models_dir) / "insightface"
    if not (insight_root / "models" / "buffalo_l").is_dir():
        return info
    app = None
    try:
        import numpy as np
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_l",
            root=str(insight_root),
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
        )
        ctx = 0 if torch.cuda.is_available() else -1
        app.prepare(ctx_id=ctx, det_size=(320, 320))
        for i, bi, (y0, y1, x0, x1) in candidates:
            model_management.throw_exception_if_processing_interrupted()
            crop = _rgb_image(frames[i])[y0:y1, x0:x1]
            if crop.shape[0] < 32 or crop.shape[1] < 32:
                continue
            if max(crop.shape[0], crop.shape[1]) > 640:
                scale = 640.0 / float(max(crop.shape[0], crop.shape[1]))
                nh, nw = max(32, round(crop.shape[0] * scale)), max(32, round(crop.shape[1] * scale))
                crop = F.interpolate(crop.permute(2, 0, 1).unsqueeze(0), size=(nh, nw),
                                     mode="bilinear", align_corners=False, antialias=True)[0].permute(1, 2, 0)
            bgr = crop.mul(255.0).round_().byte().flip(-1).contiguous().numpy()
            detected = app.get(bgr)
            if not detected:
                continue
            best = max(detected, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
            pose_raw = getattr(best, "pose", None)
            pose = tuple(float(v) for v in pose_raw[:3]) if pose_raw is not None and len(pose_raw) >= 3 else None
            emb_raw = getattr(best, "embedding", None)
            emb = None
            if emb_raw is not None:
                arr = np.asarray(emb_raw, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-6:
                    emb = arr / norm
            info[(i, bi)] = {"pose": pose, "embedding": emb}
    except Exception as exc:
        logging.debug("[Mie-Tela] Offline 3D face pose unavailable, using perceptual diversity: %s", exc)
    finally:
        if app is not None:
            models = getattr(app, "models", None)
            if isinstance(models, dict):
                models.clear()
            app = None
        face_refine.release_face_refine_vram()
    return info


def _crop_mask(mask, box, h, w):
    """The part of a mask under a picture box, resized back to the size of the mask."""
    mh, mw = mask.shape
    y0, y1, x0, x1 = box
    top, left = min(mh - 1, y0 * mh // h), min(mw - 1, x0 * mw // w)
    part = mask[top:max(top + 1, math.ceil(y1 * mh / h)), left:max(left + 1, math.ceil(x1 * mw / w))]
    return F.interpolate(part[None, None].float(), size=(mh, mw), mode="bilinear", align_corners=False)[0, 0]


def _face_pose_bin(pose):
    """Map InsightFace 3D (pitch, yaw, roll) degrees into a turnaround angle bin."""
    if pose is None:
        return None
    pitch, yaw, _roll = pose
    if yaw < -42.0:
        return "left_profile"
    if yaw > 42.0:
        return "right_profile"
    if yaw <= -14.0:
        return "left_34"
    if yaw >= 14.0:
        return "right_34"
    if abs(pitch) >= 16.0:
        return "tilt"
    return "front"


def _face_asymmetry(thumb_chw):
    """Signed left-right and top-bottom facial asymmetry proxy when 3D pose landmarks are absent."""
    # thumb_chw: [1, 3, 32, 32]
    gray = 0.2126 * thumb_chw[0, 0] + 0.7152 * thumb_chw[0, 1] + 0.0722 * thumb_chw[0, 2]
    lr = float((gray[:, :16] - gray[:, 16:].flip(-1)).mean())
    tb = float((gray[:16, :] - gray[16:, :].flip(0)).mean())
    return (lr, tb)


def _select_diverse_faces(candidates, max_count, dedup_l1):
    """Pick up to max_count sharpest, maximally 3D-angle-diverse face views (frontal anchor first).

    Each candidate dict has keys: key, score, area, thumb (flattened [3072]), asym (lr, tb),
    pose ((pitch, yaw, roll) | None), embedding (np.ndarray | None).
    """
    if not candidates or max_count <= 0:
        return []
    # Filter obvious wrong-person outliers when >= 3 faces have ArcFace embeddings.
    embs = [c["embedding"] for c in candidates if c.get("embedding") is not None]
    subject_emb = None
    if len(embs) >= 3:
        import numpy as np
        mean_e = np.mean(np.stack(embs, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_e))
        if norm > 1e-6:
            subject_emb = mean_e / norm
    pool = []
    for c in candidates:
        sim = 1.0
        if subject_emb is not None and c.get("embedding") is not None:
            sim = float((c["embedding"] * subject_emb).sum())
            if sim < 0.20:
                continue
        item = dict(c)
        item["subject_sim"] = sim
        pool.append(item)
    if not pool:
        pool = [dict(c, subject_sim=1.0) for c in candidates]

    def _quality(c):
        return (round(c["score"], 3), c["area"], round(c["subject_sim"], 2))

    def _same_face_angle(a, b):
        if float((a["thumb"] - b["thumb"]).abs().mean()) < dedup_l1:
            return True
        pa, pb = a.get("pose"), b.get("pose")
        if pa is not None and pb is not None:
            if abs(pa[1] - pb[1]) < 8.0 and abs(pa[0] - pb[0]) < 8.0 and abs(pa[2] - pb[2]) < 10.0:
                ea, eb = a.get("embedding"), b.get("embedding")
                if ea is not None and eb is not None and float((ea * eb).sum()) >= 0.85:
                    return True
                ia = a["thumb"].view(3, 32, 32)[:, 6:26, 6:26]
                ib = b["thumb"].view(3, 32, 32)[:, 6:26, 6:26]
                if float((ia - ib).abs().mean()) < dedup_l1 * 1.6:
                    return True
        return False

    # Drop near-duplicate face crops and redundant same-angle crops (sharpest/largest portrait wins).
    unique = []
    for c in sorted(pool, key=_quality, reverse=True):
        if not any(_same_face_angle(c, u) for u in unique):
            unique.append(c)
    if len(unique) <= max_count:
        # Still place the sharpest frontal face first so H3 & face_refine anchor on it.
        has_pose = any(c.get("pose") is not None for c in unique)
        if has_pose:
            unique.sort(key=lambda c: (0 if _face_pose_bin(c.get("pose")) == "front" else 1, -c["score"], -c["area"]))
        else:
            unique.sort(key=lambda c: (abs(c["asym"][0]) > 0.08, -c["score"], -c["area"]))
        return unique

    chosen = []
    used_keys = set()
    has_pose = sum(c.get("pose") is not None for c in unique) >= 2
    if has_pose:
        # 3D turnaround priority: sharpest frontal anchor first, then each distinct 3D angle bin.
        for target_bin in ("front", "left_34", "right_34", "left_profile", "right_profile", "tilt"):
            if len(chosen) >= max_count:
                break
            in_bin = [c for c in unique if c["key"] not in used_keys and _face_pose_bin(c.get("pose")) == target_bin]
            if in_bin:
                best = max(in_bin, key=_quality)
                chosen.append(best)
                used_keys.add(best["key"])

    if not chosen:
        # Without 3D pose, anchor on the sharpest frontal-leaning face.
        frontal = [c for c in unique if abs(c["asym"][0]) <= 0.08] or unique
        anchor = max(frontal, key=_quality)
        chosen.append(anchor)
        used_keys.add(anchor["key"])

    def _face_dist(a, b):
        d = float((a["thumb"] - b["thumb"]).abs().mean())
        if a.get("pose") is not None and b.get("pose") is not None:
            pa, pb = a["pose"], b["pose"]
            pose_d = (abs(pa[1] - pb[1]) / 60.0) + 0.5 * (abs(pa[0] - pb[0]) / 40.0)
            d += 0.35 * pose_d
        else:
            d += 0.5 * (abs(a["asym"][0] - b["asym"][0]) + abs(a["asym"][1] - b["asym"][1]))
        return d

    # Fill any remaining slots via greedy farthest-point diversity in 3D pose + appearance space.
    while len(chosen) < max_count:
        remaining = [c for c in unique if c["key"] not in used_keys]
        if not remaining:
            break
        nxt = max(remaining, key=lambda c: min(_face_dist(c, ch) for ch in chosen))
        chosen.append(nxt)
        used_keys.add(nxt["key"])
    return chosen


def _closeup_side_tokens(box_side, target_tokens, min_tokens, max_upscale):
    """Compute crisp close-up side in 32px tokens without over-upscaling small blurry crops."""
    max_side_px = max(128.0, float(box_side) * float(max_upscale))
    capped_tokens = max(4, int(round(min(max_side_px, float(target_tokens * 32)) / 32.0)))
    floor_tokens = min(min_tokens, max(4, int(round(max_side_px / 32.0))))
    return min(target_tokens, max(floor_tokens, capped_tokens))


def _select_pose_diverse_indices(indices, cap, scores, shapes, thumbs, pose_vecs):
    """Select up to cap views maximizing pose/silhouette diversity + appearance diversity (sharpest anchor first)."""
    if cap <= 0 or not indices:
        return []
    if len(indices) <= cap:
        return sorted(indices)
    ordered = sorted(indices, key=lambda i: (round(scores[i], 3), shapes[i][0] * shapes[i][1]), reverse=True)
    chosen = [ordered[0]]
    rest = ordered[1:]

    def _dist(a, b):
        rgb_d = float((thumbs[a] - thumbs[b]).abs().mean())
        pose_d = 1.0 - float((pose_vecs[a] * pose_vecs[b]).sum().clamp(-1.0, 1.0))
        return 0.65 * pose_d + 0.35 * rgb_d

    min_d = {i: _dist(i, ordered[0]) for i in rest}
    while rest and len(chosen) < cap:
        nxt = max(rest, key=lambda i: min_d[i])
        rest.remove(nxt)
        chosen.append(nxt)
        for i in rest:
            d = _dist(i, nxt)
            if d < min_d[i]:
                min_d[i] = d
    chosen.sort()
    return chosen


def plan_identity_views(frames, *, profile="identity_hq", faces=None, face_3d=None,
                        target_megapixels=None, budget=None, user_tags=None, return_roles=False):
    """Order and size crisp, 100% on-manifold pose- and anatomy-aware views for identity_hq / identity_compact.

    - Preserves EVERY unique user image (zero images cut out in identity_hq and identity_compact!).
    - Only collapses exact pixel duplicates when they do not carry distinct user tags.
    - Orders sharpest frontal face portrait FIRST, followed by 3D-diverse portraits, then all body pose
      and anatomy/detail views so H3 attention, Face Refine, and Body Refine anchor cleanly.
    - Only adds up to 2 supplementary face crops when the user supplied ZERO portrait shots, while
      still keeping 100% of every original input photo intact.
    Returns ([(frame_idx, (height, width), box_or_None, is_closeup), ...], copies_removed)
    (or with role tags as a 5th tuple element when return_roles=True).
    """
    cfg = IDENTITY_PROFILES[profile]
    explicit_budget = int(budget) if (budget is not None and int(budget) > 0) else int(cfg.get("budget", 0))
    keep_all = bool(cfg.get("keep_all", False)) and explicit_budget <= 0
    if target_megapixels is not None and math.isfinite(target_megapixels) and target_megapixels > 0:
        user_max_tok = max(cfg["view_min_tokens"], int(round(float(target_megapixels) * 1024.0)))
    else:
        user_max_tok = cfg["view_max_tokens"]
    view_max_tok = user_max_tok if profile == "identity_hq" else min(cfg["view_max_tokens"], user_max_tok)
    view_min_tok = min(cfg["view_min_tokens"], view_max_tok)
    portrait_target_tok = (
        max(cfg["portrait_target_tokens"], user_max_tok) if profile == "identity_hq" else cfg["portrait_target_tokens"]
    )
    face_3d = face_3d or {}
    frame_user_tags = [
        normalize_tag_list(user_tags[i]) if (user_tags and i < len(user_tags)) else ()
        for i in range(len(frames))
    ]

    thumbs, scores, shapes, pose_vecs = [], [], [], []
    face_thumbs, face_asyms = [], []
    for i, frame in enumerate(frames):
        model_management.throw_exception_if_processing_interrupted()
        img = _rgb_image(frame)
        h, w, _ = img.shape
        chw = img.permute(2, 0, 1).unsqueeze(0)
        f_th, f_as = [], []
        for y0, y1, x0, x1 in (faces[i] if faces else ()):
            ft = F.adaptive_avg_pool2d(chw[..., y0:y1, x0:x1], (32, 32))
            f_th.append(ft.flatten())
            f_as.append(_face_asymmetry(ft))
        face_thumbs.append(f_th)
        face_asyms.append(f_as)
        thumbs.append(F.adaptive_avg_pool2d(chw, (32, 32)).flatten())
        pose_vecs.append(torch.tensor(compute_pose_signature(img), dtype=torch.float32))
        scale = 512 / max(h, w)
        small = F.interpolate(chw, size=(max(1, round(h * scale)), max(1, round(w * scale))), mode="bilinear",
                              align_corners=False, antialias=True)
        scores.append(_sharpness_score(_luma(small[0].permute(1, 2, 0))))
        shapes.append((h, w))
    thumbs = torch.stack(thumbs)

    # Step 1: Collapse exact/near-exact duplicate copies (never drop an image that has distinct user tags).
    kept = []
    for i in sorted(range(len(shapes)), key=lambda i: (bool(frame_user_tags[i]), round(scores[i], 3), shapes[i][0] * shapes[i][1]), reverse=True):
        aspect = shapes[i][1] / shapes[i][0]
        delta = (thumbs[kept] - thumbs[i]).abs() if kept else ()
        is_copy = any(
            abs(math.log(shapes[k][1] / shapes[k][0] / aspect)) < 0.03
            and float(d.mean()) < 0.02 and float(d.amax()) < 0.08
            and (not frame_user_tags[i] or set(t.casefold() for t in frame_user_tags[i]).issubset(
                set(t.casefold() for t in frame_user_tags[k])
            ))
            for k, d in zip(kept, delta)
        )
        if not is_copy:
            kept.append(i)
    copies = len(shapes) - len(kept)

    # Step 2: Classify kept frames into portraits, body poses, face close-ups, and anatomy/body detail close-ups.
    portrait_candidates = []
    closeup_candidates = []
    body_pose_indices = []
    body_detail_indices = []
    faces_checked = faces is not None
    for i in kept:
        h, w = shapes[i]
        boxes = faces[i] if faces and faces[i] else []
        utags_low = {t.casefold() for t in frame_user_tags[i]}
        if not boxes:
            # Explicit user tags or aspect ratio classify non-face images into detail close-ups vs full-body poses.
            if (BODY_DETAIL_TAG in utags_low
                    or (faces_checked and BODY_POSE_TAG not in utags_low and (float(h) / float(max(1, w))) < 1.25)):
                body_detail_indices.append(i)
            else:
                body_pose_indices.append(i)
            continue
        primary = boxes[0]
        primary_area = float((primary[1] - primary[0]) * (primary[3] - primary[2]))
        aspect_ratio = max(float(h) / float(max(1, w)), float(w) / float(max(1, h)))
        is_portrait = (
            CLOSE_UP_TAG in utags_low
            or (aspect_ratio <= 1.85 and primary_area / float(max(1, h * w)) >= cfg["portrait_area_frac"])
        )
        if is_portrait:
            finfo = face_3d.get((i, 0), {})
            portrait_candidates.append({
                "key": ("portrait", i),
                "frame_idx": i,
                "box": None,
                "score": scores[i],
                "area": h * w,
                "thumb": face_thumbs[i][0],
                "asym": face_asyms[i][0],
                "pose": finfo.get("pose"),
                "embedding": finfo.get("embedding"),
            })
        else:
            body_pose_indices.append(i)
            for bi, box in enumerate(boxes):
                finfo = face_3d.get((i, bi), {})
                bside = box[1] - box[0]
                closeup_candidates.append({
                    "key": ("closeup", i, bi),
                    "frame_idx": i,
                    "box": box,
                    "score": scores[i],
                    "area": bside * bside,
                    "thumb": face_thumbs[i][bi],
                    "asym": face_asyms[i][bi],
                    "pose": finfo.get("pose"),
                    "embedding": finfo.get("embedding"),
                })

    scene_indices = body_pose_indices + body_detail_indices
    has_faces = bool(portrait_candidates or closeup_candidates)

    if keep_all:
        # Keep 100% of every unique user image (up to v5 bundle limit), ordered for best identity grounding:
        # 1) All portraits (sharpest frontal first, then 3D-diverse angles, then remaining portraits).
        # 2) Only if the user provided ZERO portraits, add up to max_suppl_crops crisp face close-ups.
        # 3) ALL remaining body poses & body/anatomy detail views in original input order.
        ordered_portraits = []
        if portrait_candidates:
            # Lead with 1 sharpest representative per 3D pose bin (front -> left_34 -> right_34 -> profiles -> tilt),
            # then keep ALL remaining portraits so zero images are ever dropped while top slots span 3D angles.
            lead = _select_diverse_faces(portrait_candidates, min(6, len(portrait_candidates)), cfg["face_dedup_l1"])
            seen_p = {c["frame_idx"] for c in lead}
            ordered_portraits = list(lead)
            for c in sorted(portrait_candidates, key=lambda x: (round(x["score"], 3), x["area"]), reverse=True):
                if c["frame_idx"] not in seen_p:
                    ordered_portraits.append(c)
                    seen_p.add(c["frame_idx"])

        suppl_crops = []
        if not ordered_portraits and closeup_candidates:
            max_suppl = min(cfg.get("max_suppl_crops", 2), max(0, AUTO_MAX_VIEWS - len(kept)))
            if max_suppl > 0:
                suppl_crops = _select_diverse_faces(closeup_candidates, max_suppl, cfg["face_dedup_l1"])

        face_plans = []
        for c in [*ordered_portraits, *suppl_crops]:
            i = c["frame_idx"]
            box = c["box"]
            pbin = _face_pose_bin(c.get("pose"))
            ftags = (CLOSE_UP_TAG, f"pose:{pbin}") if pbin else (CLOSE_UP_TAG,)
            if box is not None:
                side = _closeup_side_tokens(
                    box[1] - box[0], cfg["face_side_tokens"], cfg["face_min_tokens"], cfg["max_face_upscale"],
                )
                face_plans.append((i, (side * 32, side * 32), box, True, ftags))
            else:
                h, w = shapes[i]
                native_tok = math.ceil(h / 32) * math.ceil(w / 32)
                enlarge = native_tok < 64  # Only gently enlarge tiny <256px portraits
                target_tok = min(portrait_target_tok, max(native_tok, 64) if enlarge else native_tok)
                sz = _token_size(h, w, max(16, target_tok), enlarge=enlarge)
                face_plans.append((i, sz, None, True, ftags))

        portrait_ids = {c["frame_idx"] for c in ordered_portraits}
        detail_set = set(body_detail_indices)
        scene_ordered = sorted(i for i in kept if i not in portrait_ids)
        room = max(0, AUTO_MAX_VIEWS - len(face_plans))
        scene_ordered = scene_ordered[:room]
        scene_plans = []
        for i in scene_ordered:
            h, w = shapes[i]
            native_tok = math.ceil(h / 32) * math.ceil(w / 32)
            tok = min(view_max_tok, native_tok)
            sz = _token_size(h, w, max(1, tok), enlarge=False)
            role_tags = (BODY_DETAIL_TAG,) if i in detail_set else ((BODY_POSE_TAG,) if faces_checked else ())
            scene_plans.append((i, sz, None, False, role_tags))

        full_plans = face_plans + scene_plans
        if return_roles:
            return full_plans, copies
        return [(i, sz, box, is_cu) for i, sz, box, is_cu, _ in full_plans], copies

    # Budget-constrained mode (explicit budget passed, e.g. plan_reference_views compatibility).
    total_budget = explicit_budget
    if has_faces:
        if portrait_candidates and not scene_indices:
            face_cap = min(cfg["max_views"], max(1, total_budget // max(1, cfg["face_min_tokens"] ** 2)))
            selected_faces = _select_diverse_faces(portrait_candidates, face_cap, cfg["face_dedup_l1"])
        else:
            combined_faces = [*portrait_candidates, *closeup_candidates]
            selected_faces = _select_diverse_faces(combined_faces, cfg["max_close_ups"], cfg["face_dedup_l1"])
    else:
        selected_faces = []

    selected_portrait_ids = {c["frame_idx"] for c in selected_faces if c["box"] is None}

    face_plans = []
    face_tokens_used = 0
    for c in selected_faces:
        i = c["frame_idx"]
        box = c["box"]
        pbin = _face_pose_bin(c.get("pose"))
        ftags = (CLOSE_UP_TAG, f"pose:{pbin}") if pbin else (CLOSE_UP_TAG,)
        if box is not None:
            side = _closeup_side_tokens(
                box[1] - box[0], cfg["face_side_tokens"], cfg["face_min_tokens"], cfg["max_face_upscale"],
            )
            face_plans.append((i, (side * 32, side * 32), box, True, ftags))
            face_tokens_used += side * side
        else:
            h, w = shapes[i]
            native_tok = math.ceil(h / 32) * math.ceil(w / 32)
            max_enlarged = math.ceil(h * cfg["max_face_upscale"] / 32) * math.ceil(w * cfg["max_face_upscale"] / 32)
            wanted_tok = min(portrait_target_tok, max(native_tok, min(cfg["face_side_tokens"] ** 2, max_enlarged)))
            face_plans.append((i, (wanted_tok, h, w), None, True, ftags))

    portrait_slots = [idx for idx, item in enumerate(face_plans) if item[2] is None]
    if portrait_slots:
        reserve_for_scenes = 0
        if scene_indices:
            min_scenes = min(len(scene_indices), 2 if profile == "identity_compact" else 4)
            reserve_for_scenes = min_scenes * view_min_tok
        portrait_budget = max(
            sum(min(face_plans[idx][1][0], cfg["face_min_tokens"] ** 2) for idx in portrait_slots),
            total_budget - face_tokens_used - reserve_for_scenes,
        )
        wanted_list = [face_plans[idx][1][0] for idx in portrait_slots]
        shares = _share_tokens(wanted_list, portrait_budget)
        for idx, tok in zip(portrait_slots, shares):
            i, (_, h, w), _, _, ftags = face_plans[idx]
            enlarge = tok > math.ceil(h / 32) * math.ceil(w / 32)
            sz = _token_size(h, w, max(16, tok), enlarge=enlarge)
            face_plans[idx] = (i, sz, None, True, ftags)
            face_tokens_used += (sz[0] // 32) * (sz[1] // 32)

    remaining_budget = max(0, total_budget - face_tokens_used)
    pose_cands = [i for i in body_pose_indices if i not in selected_portrait_ids]
    detail_cands = [i for i in body_detail_indices if i not in selected_portrait_ids]
    all_scene_cands = pose_cands + detail_cands
    native_scene_tokens = {
        i: min(view_max_tok, math.ceil(shapes[i][0] / 32) * math.ceil(shapes[i][1] / 32)) for i in all_scene_cands
    }

    if (not has_faces and len(all_scene_cands) <= AUTO_MAX_VIEWS
            and sum(native_scene_tokens.values()) <= remaining_budget):
        chosen_poses = sorted(pose_cands)
        chosen_details = sorted(detail_cands)
    else:
        max_total_scenes = max(1, remaining_budget // max(1, view_min_tok)) if remaining_budget >= view_min_tok else (
            1 if (not face_plans and all_scene_cands) else 0
        )
        max_total_scenes = min(max_total_scenes, max(0, AUTO_MAX_VIEWS - len(face_plans)))
        if has_faces:
            profile_scene_cap = cfg["max_body_views"] + cfg["max_detail_views"]
        else:
            profile_scene_cap = cfg["max_views"]
        max_total_scenes = min(max_total_scenes, profile_scene_cap)

        if detail_cands and pose_cands and max_total_scenes >= 2:
            detail_cap = min(len(detail_cands), cfg["max_detail_views"], max(1, max_total_scenes // 2))
            pose_cap = min(len(pose_cands), cfg["max_body_views"] if has_faces else cfg["max_views"],
                           max_total_scenes - detail_cap)
            leftover = max_total_scenes - detail_cap - pose_cap
            if leftover > 0:
                extra_d = min(leftover, len(detail_cands) - detail_cap)
                detail_cap += extra_d
                leftover -= extra_d
                pose_cap += min(leftover, len(pose_cands) - pose_cap)
        elif detail_cands:
            detail_cap = min(len(detail_cands), max_total_scenes)
            pose_cap = 0
        else:
            pose_cap = min(len(pose_cands), max_total_scenes)
            detail_cap = 0

        chosen_poses = _select_pose_diverse_indices(pose_cands, pose_cap, scores, shapes, thumbs, pose_vecs)
        chosen_details = _select_pose_diverse_indices(detail_cands, detail_cap, scores, shapes, thumbs, pose_vecs)

    detail_set = set(chosen_details)
    chosen_scenes = sorted(chosen_poses + chosen_details)
    scene_plans = []
    if chosen_scenes:
        scene_wanted = [native_scene_tokens[i] for i in chosen_scenes]
        scene_budget = max(sum(min(w, view_min_tok) for w in scene_wanted), remaining_budget)
        scene_shares = _share_tokens(scene_wanted, scene_budget)
        for i, tok in zip(chosen_scenes, scene_shares):
            sz = _token_size(*shapes[i], max(1, tok), enlarge=False)
            role_tags = (BODY_DETAIL_TAG,) if i in detail_set else ((BODY_POSE_TAG,) if faces_checked else ())
            scene_plans.append((i, sz, None, False, role_tags))

    full_plans = face_plans + scene_plans
    if return_roles:
        return full_plans, copies
    return [(i, sz, box, is_cu) for i, sz, box, is_cu, _ in full_plans], copies


def plan_reference_views(frames, budget=AUTO_IMAGE_TOKENS, faces=None):
    """Compatibility wrapper returning [(index, (height, width), box or None)] and copies removed."""
    plans, copies = plan_identity_views(frames, profile="identity_hq", faces=faces, budget=budget)
    return [(i, size, box) for i, size, box, _ in plans], copies


def auto_video_megapixels(video, max_frames, token_budget=AUTO_VIDEO_TOKENS, max_mp=1.0):
    """Full 1 MP for short clips, scaled down for long clips so video references stay fast and affordable."""
    if isinstance(video, torch.Tensor):
        frames = len(video)
    else:
        get_dur = getattr(video, "get_duration", None)
        if not callable(get_dur):
            return float(max_mp)
        try:
            dur = float(get_dur())
        except Exception:
            return float(max_mp)
        if not math.isfinite(dur) or dur <= 0:
            return float(max_mp)
        frames = round(dur * 24)
    if max_frames:
        frames = min(frames, max_frames)
    latents = max(1, frames * 5 / 17)
    return min(float(max_mp), max(0.4, float(token_budget) / latents * 1024 / 1_000_000))


def write_optimized_pictures(references, work, target_megapixels=None, auto=False, find_faces=False,
                             masks=None, plan_profile=None, user_tags=None):
    """Save reference pictures after identity-, pose-, and detail-preserving optimization."""
    from PIL import Image

    if plan_profile is None and auto:
        plan_profile = "identity_hq"
    paths = []
    stats = {"count": 0, "resized": 0, "contrast": 0, "sharpened": 0,
             "close_up_indices": (), "member_annotations": [], "tagged": 0}
    frames = []
    for batch in ordered_reference_pictures(references):
        if not len(batch):
            raise ValueError("A reference IMAGE batch is empty.")
        frames.extend(batch)
    frame_user_tags = [
        normalize_tag_list(user_tags[i]) if (user_tags and i < len(user_tags)) else ()
        for i in range(len(frames))
    ]
    views = [(i, None, None, False, ()) for i in range(len(frames))]
    preserve_pixels = False
    if plan_profile is not None:
        cfg = IDENTITY_PROFILES[plan_profile]
        preserve_pixels = bool(cfg.get("preserve_pixels", False))
        faces = find_reference_faces(frames, masks, pad_scale=cfg["face_pad_scale"]) if find_faces else None
        face_3d = extract_face_3d_info(frames, faces) if (faces and any(faces)) else {}
        views, stats["copies"] = plan_identity_views(
            frames, profile=plan_profile, faces=faces, face_3d=face_3d,
            target_megapixels=target_megapixels, user_tags=frame_user_tags, return_roles=True,
        )
        stats["close_up_indices"] = tuple(idx for idx, (*_, is_cu, _) in enumerate(views) if is_cu)
        stats["close_ups"] = len(stats["close_up_indices"])
        stats["body_poses"] = sum(BODY_POSE_TAG in tags for *_, tags in views)
        stats["body_details"] = sum(BODY_DETAIL_TAG in tags for *_, tags in views)
        stats["pose_3d"] = bool(face_3d)
        unique_kept = len({i for i, *_ in views})
        stats["skipped"] = max(0, len(frames) - unique_kept - stats["copies"])
        if masks is not None:
            stats["masks"] = [masks[i] if box is None else _crop_mask(masks[i], box, *frames[i].shape[:2])
                              for i, _, box, _, _ in views]
    for i, size, box, _, role_tags in views:
        model_management.throw_exception_if_processing_interrupted()
        opt, st = optimize_reference_image(
            frames[i], target_megapixels=target_megapixels, size=size, box=box,
            preserve_pixels=preserve_pixels,
        )
        utags = () if box is not None else frame_user_tags[i]
        if utags:
            stats["tagged"] += 1
        stats["member_annotations"].append({
            "tags": list(role_tags),
            "user_tags": list(utags),
            "pose_sig": compute_pose_signature(opt),
        })
        pixels = (opt.clamp(0.0, 1.0) * 255.0).round().byte().numpy()
        out_path = work / f"ref-{len(paths)}.png"
        Image.fromarray(pixels).save(out_path, compress_level=0)
        paths.append(out_path)
        stats["count"] += 1
        for key in ("resized", "contrast", "sharpened"):
            if st[key]:
                stats[key] += 1
    return paths, stats


def postprocess_refmod_bundle(path, *, mode="encode", pool_size=16, refinement_steps=300,
                              dtype="f16", mask=None, background_retention=0.0,
                              dedup_threshold=0.02, multiplier=1, max_tokens=0,
                              budget_policy="truncate", curve="none",
                              curve_direction="inherit", curve_shape="linear", curve_value=1.0,
                              multi_ref_mode="separate", motion_only=False,
                              concept_type="generic", description="", device=None,
                              edge_weight=0.1, close_ups=(), member_annotations=None):
    """Apply quality/speed optimizations to a Tela-generated RefMod safetensors file."""
    from safetensors.torch import save_file

    header, meta, members, tensors, is_bundle = _read_bundle(path)
    _apply_member_annotations(members, close_ups=close_ups, member_annotations=member_annotations)
    target_dtype = _TORCH_DTYPES[dtype]
    curve_spec = _resolve_curve_spec(curve, curve_direction, curve_shape, curve_value)
    visual_indices = [i for i, (m, t) in enumerate(zip(members, tensors))
                      if not (m.get("kind") == "audio" or t.ndim == 4)]
    masks = _normalize_masks(mask, len(visual_indices)) if mask is not None else None
    mask_map = dict(zip(visual_indices, masks)) if masks is not None else {}

    dropped_frames = 0
    # Prepare masked / motion-filtered float32 visual latents first so stack/merge can operate cleanly.
    visual_full = {}
    for i in visual_indices:
        zf = tensors[i].detach().to(torch.float32)
        tags = list(members[i].get("tags") or [])
        if i in mask_map and background_retention < 1.0:
            zf = apply_latent_mask(zf, mask_map[i], background_retention)
            tags.append(f"masked (bg_retention={background_retention:g})")
        if motion_only and zf.shape[2] > 1:
            zf = _motion_only_latent(zf)
            tags.append("motion_only")
        members[i]["tags"] = tags
        visual_full[i] = zf

    # Multi-ref combine modes: consolidate (cluster similar views -> crisp multi-angle), merge, or stack.
    compressed_indices = set()
    consolidated_refs = 0
    if len(visual_indices) > 1 and multi_ref_mode == "consolidate":
        image_items = []
        video_pairs = []
        for i in visual_indices:
            zf = visual_full[i]
            if zf.shape[2] == 1:
                image_items.append((members[i], zf, _latent_detail_score(zf)))
            else:
                video_pairs.append((members[i], zf))
        if len(image_items) > 1:
            # Anchor each view cluster on the sharpest image so fine eye/skin/tattoo detail leads.
            image_items.sort(key=lambda item: item[2], reverse=True)
            clusters = []
            for item in image_items:
                _, cand_z, _ = item
                best_cluster = None
                best_sim = 0.78
                for cluster in clusters:
                    sim = _view_similarity(cand_z, cluster[0][1])
                    if sim >= best_sim:
                        best_sim = sim
                        best_cluster = cluster
                if best_cluster is not None:
                    best_cluster.append(item)
                else:
                    clusters.append([item])
            consolidated_refs = len(image_items) - len(clusters)
            new_vis_members = []
            new_vis_tensors = []
            for cluster in clusters:
                cm, cz, was_compressed = _consolidate_image_cluster(
                    cluster,
                    mode=mode,
                    pool_size=pool_size,
                    refinement_steps=refinement_steps,
                    edge_weight=edge_weight,
                    device=device,
                )
                if was_compressed:
                    compressed_indices.add(len(new_vis_members))
                new_vis_members.append(cm)
                new_vis_tensors.append(cz)
            for vm, vz in video_pairs:
                new_vis_members.append(vm)
                new_vis_tensors.append(vz)
            audio_pairs = [(members[i], tensors[i]) for i in range(len(members)) if i not in visual_full]
            members = [*new_vis_members, *[m for m, _ in audio_pairs]]
            tensors = [*new_vis_tensors, *[t for _, t in audio_pairs]]
            visual_full = {idx: new_vis_tensors[idx] for idx in range(len(new_vis_tensors))}
            is_bundle = len(members) > 1 or is_bundle
    elif len(visual_indices) > 1 and multi_ref_mode in ("stack", "merge"):
        first_idx = visual_indices[0]
        first_meta = dict(members[first_idx])
        first_tags = list(first_meta.get("tags") or [])
        vis_list = [visual_full[i] for i in visual_indices]
        _, _, _, h0, w0 = vis_list[0].shape

        if multi_ref_mode == "merge":
            all_stills = all(z.shape[2] == 1 for z in vis_list)
            if all_stills:
                scored = sorted(
                    [(members[i], visual_full[i], _latent_detail_score(visual_full[i])) for i in visual_indices],
                    key=lambda item: item[2],
                    reverse=True,
                )
                first_meta, combined, _ = _consolidate_image_cluster(
                    scored,
                    mode="compressed",
                    pool_size=pool_size,
                    refinement_steps=refinement_steps,
                    edge_weight=edge_weight,
                    device=device,
                )
                first_tags = list(first_meta.get("tags") or [])
            else:
                gh, gw = aspect_grid(pool_size, h0, w0)
                common_t = max(z.shape[2] for z in vis_list)
                pooled_list = [F.adaptive_avg_pool3d(z, (common_t, gh, gw)) for z in vis_list]
                merged = torch.stack(pooled_list, dim=0).mean(dim=0)
                del pooled_list
                if refinement_steps > 0:
                    merged = refine_compressed_latent_multi(
                        merged, vis_list, steps=refinement_steps, edge_weight=edge_weight, device=device,
                    )
                first_meta["mode"] = "training"
                first_meta["pool"] = f"{common_t}x{gh}x{gw}"
                first_meta["optimize_steps"] = int(refinement_steps)
                first_tags.append(f"merged {len(vis_list)}->{common_t}x{gh}x{gw}")
                combined = merged
            compressed_indices.add(0)
        else:
            aligned = []
            for z in vis_list:
                if z.shape[-2:] != (h0, w0):
                    flat = z.flatten(1, 2)
                    resized = F.interpolate(flat, size=(h0, w0), mode="bilinear", align_corners=False)
                    z = resized.reshape(1, z.shape[1], z.shape[2], h0, w0)
                aligned.append(z)
            combined = torch.cat(aligned, dim=2).contiguous()
            del aligned
            first_tags.append(f"stacked {len(vis_list)} refs")

        del vis_list
        first_meta["kind"] = "image" if combined.shape[2] == 1 else "video"
        first_meta["tags"] = first_tags
        # Replace all visual members with the single combined visual member, preserving audio members.
        audio_pairs = [(members[i], tensors[i]) for i in range(len(members)) if i not in visual_full]
        members = [first_meta, *[m for m, _ in audio_pairs]]
        tensors = [combined, *[t for _, t in audio_pairs]]
        visual_full = {0: combined}
        is_bundle = len(members) > 1 or is_bundle

    for i, (m, z) in enumerate(zip(members, tensors)):
        is_audio = m.get("kind") == "audio" or z.ndim == 4
        tags = list(m.get("tags") or [])
        eff_c = _effective_member_concept(concept_type, is_audio)
        if eff_c:
            m["concept_type"] = eff_c
        if description:
            m["trigger_phrase"] = description
            m["description"] = description

        if is_audio:
            tensors[i] = z.detach().to(torch.float32).contiguous()
            m["latent_t"] = int(tensors[i].shape[-1])
        else:
            zf = visual_full.pop(i, None)
            if zf is None:
                zf = z.detach().to(torch.float32)
            if mode == "compressed" and i not in compressed_indices:
                _, _, t, h, w = zf.shape
                gh, gw = aspect_grid(pool_size, h, w)
                if (gh, gw) != (h, w):
                    pooled = F.adaptive_avg_pool3d(zf, (t, gh, gw))
                    if refinement_steps > 0:
                        pooled = refine_compressed_latent(pooled, zf, steps=refinement_steps,
                                                          edge_weight=edge_weight, device=device)
                    zf = pooled
                    m["mode"] = "training"
                    m["pool"] = f"{t}x{gh}x{gw}"
                    m["optimize_steps"] = int(refinement_steps)
                    tags.append(f"compressed {t}x{gh}x{gw}")
            if dedup_threshold > 0.0 and zf.shape[2] > 1:
                orig_t = zf.shape[2]
                kept = dedup_frame_indices(zf, dedup_threshold)
                if len(kept) < orig_t:
                    dropped_frames += orig_t - len(kept)
                    zf = zf[:, :, kept].contiguous()
                    tags.append(f"dedup {len(kept)}/{orig_t}")
            if multiplier > 1 and zf.shape[2] > 1:
                zf = zf.repeat(1, 1, multiplier, 1, 1).contiguous()
                tags.append(f"x{multiplier} repeat")

            tensors[i] = zf.to(target_dtype).contiguous()
            m["latent_t"], m["latent_h"], m["latent_w"] = (int(x) for x in tensors[i].shape[2:])
            m["kind"] = "image" if tensors[i].shape[2] == 1 else "video"

        if curve_spec is not None:
            raw_cfg = m.get("refmod_config")
            try:
                cfg = json.loads(raw_cfg) if isinstance(raw_cfg, str) else (dict(raw_cfg) if isinstance(raw_cfg, dict) else {})
            except ValueError:
                cfg = {}
            cfg["curve"] = curve_spec
            m["refmod_config"] = json.dumps(cfg)

        if tags:
            m["tags"] = tags

    # Token budget enforcement across the bundle.
    if max_tokens > 0:
        total = sum(member_tokens(t.shape, m.get("kind") == "audio" or t.ndim == 4)
                    for m, t in zip(members, tensors))
        if total > max_tokens:
            if budget_policy == "error":
                raise ValueError(
                    f"RefMod requires {total} tokens, above max_tokens={max_tokens}. "
                    "Lower megapixels/pool_size/max_frames or choose truncate."
                )
            # Pass 1: dedup any video member not already deduplicated.
            if dedup_threshold <= 0.0:
                for i, (m, z) in enumerate(zip(members, tensors)):
                    is_audio = m.get("kind") == "audio" or z.ndim == 4
                    if not is_audio and z.shape[2] > 1:
                        kept = dedup_frame_indices(z, 0.02)
                        if len(kept) < z.shape[2]:
                            dropped_frames += z.shape[2] - len(kept)
                            tensors[i] = z[:, :, kept].contiguous()
                            m["latent_t"] = int(tensors[i].shape[2])
            # Pass 2: uniformly resample video members down until within budget.
            total = sum(member_tokens(t.shape, m.get("kind") == "audio" or t.ndim == 4)
                        for m, t in zip(members, tensors))
            video_indices = [i for i, (m, z) in enumerate(zip(members, tensors))
                             if not (m.get("kind") == "audio" or z.ndim == 4) and z.shape[2] > 1]
            while total > max_tokens and video_indices:
                widest = max(video_indices, key=lambda idx: tensors[idx].shape[2])
                z = tensors[widest]
                per_frame = (z.shape[3] // 2) * (z.shape[4] // 2)
                excess = total - max_tokens
                drop = max(1, math.ceil(excess / max(1, per_frame)))
                new_t = max(1, z.shape[2] - drop)
                idx = torch.linspace(0, z.shape[2] - 1, new_t).round().long()
                dropped_frames += z.shape[2] - new_t
                tensors[widest] = z[:, :, idx].contiguous()
                members[widest]["latent_t"] = int(new_t)
                total = sum(member_tokens(t.shape, m.get("kind") == "audio" or t.ndim == 4)
                            for m, t in zip(members, tensors))
                if new_t == 1:
                    video_indices.remove(widest)
            # Pass 3: trim audio members (2 tokens per audio frame) if still over budget.
            audio_indices = [i for i, (m, z) in enumerate(zip(members, tensors))
                             if (m.get("kind") == "audio" or z.ndim == 4) and z.shape[-1] > 1]
            while total > max_tokens and audio_indices:
                longest = max(audio_indices, key=lambda idx: tensors[idx].shape[-1])
                z = tensors[longest]
                excess = total - max_tokens
                drop = max(1, math.ceil(excess / 2))
                new_t = max(1, z.shape[-1] - drop)
                dropped_frames += z.shape[-1] - new_t
                tensors[longest] = z[:, :, :, :new_t].contiguous()
                members[longest]["latent_t"] = int(new_t)
                total = sum(member_tokens(t.shape, m.get("kind") == "audio" or t.ndim == 4)
                            for m, t in zip(members, tensors))
                if new_t == 1:
                    audio_indices.remove(longest)
            # Pass 4: shrink the largest visual grids, keeping every reference.
            while total > max_tokens:
                largest = max((i for i, t in enumerate(tensors) if t.ndim == 5),
                              key=lambda i: tensors[i].shape[3] * tensors[i].shape[4], default=None)
                if largest is None or tensors[largest].shape[3:] == (2, 2):
                    break
                z = tensors[largest]
                gh, gw = (max(2, int(side * 0.9) // 2 * 2) for side in z.shape[3:])
                shrunk = F.interpolate(z.float().flatten(1, 2), size=(gh, gw), mode="bilinear",
                                       align_corners=False, antialias=True)
                tensors[largest] = shrunk.reshape(*z.shape[:3], gh, gw).to(z.dtype).contiguous()
                members[largest]["latent_h"], members[largest]["latent_w"] = gh, gw
                total = sum(member_tokens(t.shape, m.get("kind") == "audio" or t.ndim == 4)
                            for m, t in zip(members, tensors))
            if total > max_tokens:
                raise ValueError(
                    f"RefMod still requires {total} tokens after resampling (max_tokens={max_tokens}). "
                    "Lower megapixels, pool_size, or max_seconds."
                )

    header.pop("audio_refmod_meta", None)
    if is_bundle:
        meta["kind"] = "bundle"
        meta["_format_version"] = 5
        has_vis_m = any(not (m.get("kind") == "audio" or t.ndim == 4) for m, t in zip(members, tensors))
        has_aud_m = any((m.get("kind") == "audio" or t.ndim == 4) for m, t in zip(members, tensors))
        bundle_concept = "identity_voice" if (concept_type == "identity" and has_vis_m and has_aud_m) else concept_type
        if bundle_concept and bundle_concept != "generic":
            meta["concept_type"] = bundle_concept
        if description:
            meta["trigger_phrase"] = description
            meta["description"] = description
        meta["members"] = members
        out_tensors = {f"ref_{i}": t for i, t in enumerate(tensors)}
        header["refmod_meta"] = json.dumps(meta)
    else:
        out_tensors = {"latent": tensors[0]}
        header["refmod_meta"] = json.dumps(members[0])

    save_file(out_tensors, str(path), metadata=header)
    summary = inspect_refmod_summary(path)
    summary["dropped_frames"] = dropped_frames
    summary["consolidated_refs"] = consolidated_refs
    summary["mode"] = mode
    return summary


def _format_summary(saved_rel, summary, image_opt_stats=None, *, audio_from_video=False):
    c = summary["counts"]
    aud_label = f"aud={c['audio']} (from video)" if (audio_from_video and c["audio"]) else f"aud={c['audio']}"
    parts = [f"Saved models/refmods/{saved_rel}",
             f"{summary['tokens']} tokens",
             f"{summary['size_mb']:.2f} MB",
             f"dtypes={','.join(summary['dtypes'])}",
             f"img={c['image']} vid={c['video']} {aud_label}"]
    if image_opt_stats and any(image_opt_stats.get(k) for k in ("resized", "contrast", "sharpened")):
        detail = ", ".join(f"{k}={image_opt_stats[k]}" for k in ("resized", "contrast", "sharpened")
                           if image_opt_stats.get(k))
        parts.append(f"opt({detail})")
    if image_opt_stats and image_opt_stats.get("copies"):
        parts.append(f"copies removed={image_opt_stats['copies']}")
    if image_opt_stats and image_opt_stats.get("skipped"):
        parts.append(f"similar views skipped={image_opt_stats['skipped']}")
    if image_opt_stats and image_opt_stats.get("close_ups"):
        pose_tag = " 3D-angled" if image_opt_stats.get("pose_3d") else ""
        parts.append(f"face close-ups={image_opt_stats['close_ups']}{pose_tag} (first)")
    if image_opt_stats and image_opt_stats.get("body_poses"):
        parts.append(f"body poses={image_opt_stats['body_poses']}")
    if image_opt_stats and image_opt_stats.get("body_details"):
        parts.append(f"body/anatomy details={image_opt_stats['body_details']}")
    if image_opt_stats and image_opt_stats.get("tagged"):
        parts.append(f"tagged={image_opt_stats['tagged']}")
    if summary.get("consolidated_refs"):
        parts.append(f"consolidated={summary['consolidated_refs']}")
    if summary.get("dropped_frames"):
        parts.append(f"dedup/trimmed={summary['dropped_frames']}f")
    if summary.get("concept_type"):
        parts.append(f"concept={summary['concept_type']}")
    if summary.get("trigger_phrase"):
        parts.append(f"trigger={summary['trigger_phrase']}")
    if summary.get("description") and summary.get("description") != summary.get("trigger_phrase"):
        parts.append(f"desc={summary['description']}")
    return " · ".join(parts)


class TelaCreateRefMod(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        vaes = [SELECT_VAE, *folder_paths.get_filename_list("vae")]
        video_default, audio_default = (next((v for v in vaes if Path(v).name.casefold() == name), SELECT_VAE)
                                        for name in (VIDEO_VAE, AUDIO_VAE))
        return io.Schema(
            node_id="MieTelaCreateRefMod", display_name="Tela Create RefMod 🐑", category=CATEGORY,
            description="Save an H3 reference in models/refmods and optionally connect options to Ref2VA.",
            is_output_node=True,
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[
                pictures_input(),
                io.MultiType.Input("reference_video", types=[io.Video, io.Image], optional=True,
                                   tooltip="Video reference (VIDEO or 24 fps IMAGE batch). Audio tracks in connected videos are automatically detected and included unless Reference Audio is connected."),
                io.Audio.Input("reference_audio", optional=True, tooltip="Voice or sound reference. Overrides any audio track inside Reference Video."),
                TelaOptions.Input("options", optional=True, tooltip="Append this reference to existing Tela options."),
                io.Combo.Input("video_vae", options=vaes, default=video_default, display_name="Video VAE",
                               tooltip="Required for images and video."),
                io.Combo.Input("audio_vae", options=vaes, default=audio_default, display_name="Audio VAE",
                               tooltip="Required for audio (auto-used when Reference Audio or a video with sound is connected)."),
                io.Float.Input("retention", default=1.0, min=0., max=1., step=.01,
                               tooltip="Stored reference detail. 1 preserves full detail. 0 disables this reference."),
                io.String.Input("filename", default="my-refmod", dynamic_prompts=False,
                                tooltip="Saved under models/refmods. Existing names get a numbered suffix."),
                io.Float.Input("megapixels", default=1., min=.01, max=64., step=.01,
                               tooltip="Target megapixels per image or video frame, keeping the source aspect ratio."),
                io.Float.Input("max_seconds", display_name="Max Audio Seconds", default=30., min=.01,
                               max=3600., step=.1),
                io.Int.Input("max_frames", display_name="Max Video Frames", default=0, min=0,
                             tooltip="0 uses Tela's default video length."),
                # Appended optional inputs preserve positional widget compatibility with saved workflows.
                io.Combo.Input("concept_type", options=list(CONCEPT_TYPES), default="generic", optional=True,
                               tooltip="Stored metadata describing what this RefMod represents. Audio is added automatically as voice whenever Reference Audio or a video with sound is connected—you do not need to pick identity_voice."),
                io.String.Input("description", display_name="Trigger Phrase", default="", multiline=True,
                                optional=True, dynamic_prompts=False,
                                tooltip="Optional trigger phrase stored in RefMod metadata for both visual identity and voice/audio members."),
                io.String.Input("subfolder", default="", optional=True, advanced=True, dynamic_prompts=False,
                                tooltip="Optional relative subfolder inside models/refmods."),
                io.Combo.Input("dtype", options=list(DTYPE_OPTIONS), default="f16", optional=True,
                               tooltip="Storage precision for visual latents (f16 halves size vs f32). Audio latents always stay lossless f32."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Optional subject mask [H,W] or batch matching visual references. Blurs background on-manifold."),
                io.Float.Input("background_retention", default=0.0, min=0.0, max=1.0, step=0.05,
                               optional=True,
                               tooltip="Mask floor weight outside subject (0 = full blur, 1 = mask off)."),
                io.Combo.Input("mode", options=["encode", "compressed"], default="encode",
                               optional=True,
                               tooltip="encode keeps full on-manifold latents (best identity). compressed pools to an aspect-correct grid (best for style/motion)."),
                io.Int.Input("pool_size", default=16, min=2, max=64, step=2, optional=True,
                             tooltip="Long-edge latent grid for compressed mode (aspect ratio preserved)."),
                io.Int.Input("refinement_steps", default=300, min=0, max=2000, step=50, optional=True,
                             tooltip="Compressed mode refinement steps (Adam + cosine LR + edge loss + early stop). 0 = pure pooling."),
                io.Int.Input("max_tokens", default=0, min=0, max=1048576, step=512, optional=True,
                             tooltip="Hard cap on total injected tokens (0 = no cap). Deduplicates then resamples video frames."),
                io.Combo.Input("budget_policy", options=["truncate", "error"], default="truncate",
                               optional=True,
                               tooltip="Behavior when max_tokens is exceeded."),
                io.Float.Input("dedup_threshold", default=0.02, min=0.0, max=0.2, step=0.005,
                               optional=True,
                               tooltip="Drop near-duplicate video frames below this normalized difference (0 = off)."),
                io.Int.Input("multiplier", default=1, min=1, max=10, step=1, optional=True,
                             tooltip="Repeat video latent frames N times so short clips aren't drowned out."),
                io.Combo.Input("curve", options=list(CURVE_OPTIONS), default="none", optional=True,
                               tooltip="Optional per-frame strength curve baked into RefMod metadata."),
                io.Boolean.Input("align_causal_frames", default=True, optional=True,
                                 tooltip="Snap non-zero Max Video Frames down to H3's 17k+5 causal grid to avoid wasted tokens."),
                io.Combo.Input("preset", options=list(PRESET_OPTIONS), default="identity_hq", optional=True,
                               tooltip="identity_hq (recommended): keeps EVERY user image at full crisp 1.0 MP on-manifold quality (98.9%+ of raw reference fidelity, zero images cut out), orders 3D-diverse portraits first, tags poses/anatomy, and adds lossless f32 audio automatically. identity_compact: keeps EVERY user image at compact crisp 0.5 MP (~90 KB/img FP16, 98.1% of raw fidelity, 35% faster DiT, zero images cut out, automatic lossless f32 audio). style_compact / motion_sequence: compact style or motion defaults. manual: full control over every setting."),
                io.Combo.Input("multi_ref_mode", options=list(MULTI_REF_MODES), default="separate", optional=True,
                               tooltip="separate keeps each visual ref independent (recommended for identity); consolidate collapses near-duplicate angles to the sharpest view; stack concatenates along time; merge fuses all visual refs into one latent."),
                io.Boolean.Input("motion_only", default=False, optional=True,
                                 tooltip="Extract normalized temporal motion deltas from video references, stripping static appearance."),
                io.Combo.Input("curve_direction", options=list(CURVE_DIRECTIONS), default="inherit", optional=True,
                               tooltip="3-part curve direction (overrides legacy curve when not inherit)."),
                io.Combo.Input("curve_shape", options=list(CURVE_SHAPES), default="linear", optional=True,
                               tooltip="3-part curve easing shape when curve_direction is set."),
                io.Float.Input("curve_value", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="3-part curve peak weight when curve_direction is set."),
                io.Boolean.Input("auto_optimize_images", default=True, optional=True,
                                 tooltip="Automatic aspect-locked 32px-aligned Lanczos sizing and pose/role tagging (identity presets preserve untouched raw skin tone and facial geometry)."),
                io.Autogrow.Input(
                    "tagged_images",
                    optional=True,
                    display_name="Tagged Images",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Custom(TAGGED_IMAGES_TYPE).Input("tagged"),
                        prefix="tagged_",
                        min=0,
                        max=50,
                    ),
                    tooltip="Connect one or more Tela Load Tagged Image / Tela Tag Image outputs. Connecting one reveals the next empty slot automatically. Carries both image pixels and tags—no need to also connect those images to Reference Pictures.",
                ),
                io.String.Input(
                    "image_tags", display_name="Image Tags (per line)", default="", multiline=True,
                    optional=True, dynamic_prompts=False,
                    tooltip="Optional per-image pose/anatomy tags: one line per image in order, or numbered like '1: front face' / '2: turned around, back side' / '3: feet'. Combined with any Tela Load Tagged Image nodes.",
                ),
            ],
            outputs=[TelaOptions.Output("options"), io.String.Output("filename")],
        )

    @classmethod
    def execute(cls, filename, video_vae=SELECT_VAE, audio_vae=SELECT_VAE, retention=1., megapixels=1.,
                max_seconds=30., max_frames=0, reference_images=None, reference_video=None,
                reference_audio=None, options=None, concept_type="generic", description="",
                subfolder="", dtype="f16", mask=None, background_retention=0.0, mode="encode",
                pool_size=16, refinement_steps=300, max_tokens=0, budget_policy="truncate",
                dedup_threshold=0.02, multiplier=1, curve="none", align_causal_frames=True,
                preset="manual", multi_ref_mode="separate", motion_only=False,
                curve_direction="inherit", curve_shape="linear", curve_value=1.0,
                auto_optimize_images=True, tagged_images=None, image_tags=""):
        stem = file_stem(filename)
        sub = clean_subfolder(subfolder)
        if preset in _LEGACY_PRESET_ALIASES:
            logging.info("[Mie-Tela] RefMod preset %r migrated to %r.", preset, _LEGACY_PRESET_ALIASES[preset])
            preset = _LEGACY_PRESET_ALIASES[preset]
        if preset not in PRESET_OPTIONS:
            raise ValueError(f"Unsupported RefMod preset: {preset!r}.")
        plan_profile = None
        if preset == "identity_hq":
            # Every setting the compact identity layout hides is fixed here, so stale manual values never apply.
            plan_profile = "identity_hq"
            dtype, megapixels, mode, multi_ref_mode, motion_only = "f16", 1.0, "encode", "separate", False
            retention = 1.0
            max_tokens, dedup_threshold, multiplier = 0, 0.02, 1
            curve, curve_direction, align_causal_frames, auto_optimize_images = "none", "inherit", True, True
        elif preset == "identity_compact":
            plan_profile = "identity_compact"
            dtype, megapixels, mode, multi_ref_mode, motion_only = "f16", 1.0, "encode", "separate", False
            retention = 1.0
            max_tokens, dedup_threshold, multiplier = 0, 0.02, 1
            curve, curve_direction, align_causal_frames, auto_optimize_images = "none", "inherit", True, True
        elif preset == "style_compact":
            mode, pool_size, refinement_steps = "compressed", 8, 150
        elif preset == "motion_sequence":
            mode, pool_size, refinement_steps, dedup_threshold, align_causal_frames = "compressed", 16, 300, 0.0, True
        if dtype not in _TORCH_DTYPES:
            raise ValueError(f"Unsupported RefMod dtype: {dtype!r}.")
        if mode not in ("encode", "compressed"):
            raise ValueError(f"Unsupported RefMod mode: {mode!r}.")
        if multi_ref_mode not in MULTI_REF_MODES:
            raise ValueError(f"Unsupported multi_ref_mode: {multi_ref_mode!r}.")
        if budget_policy not in ("truncate", "error"):
            raise ValueError(f"Unsupported RefMod budget policy: {budget_policy!r}.")
        if curve not in CURVE_OPTIONS:
            raise ValueError(f"Unsupported RefMod curve: {curve!r}.")
        if curve_direction not in CURVE_DIRECTIONS:
            raise ValueError(f"Unsupported curve_direction: {curve_direction!r}.")
        if curve_shape not in CURVE_SHAPES:
            raise ValueError(f"Unsupported curve_shape: {curve_shape!r}.")
        if not 0 <= curve_value <= 1:
            raise ValueError("curve_value must be between 0 and 1.")
        if not 0 <= background_retention <= 1:
            raise ValueError("background_retention must be between 0 and 1.")
        if type(multiplier) is not int or not 1 <= multiplier <= 10:
            raise ValueError("multiplier must be an integer from 1 to 10.")
        if not math.isfinite(dedup_threshold) or dedup_threshold < 0:
            raise ValueError("dedup_threshold must be non-negative.")

        # Before anything resizes or saves them, which would drop alpha and keep the hidden background.
        hidden = getattr(cls, "hidden", None)
        prompt = (getattr(hidden, "prompt", None) if hidden is not None else None) or {}
        unique_id = getattr(hidden, "unique_id", None) if hidden is not None else None
        links = prompt.get(unique_id, {}).get("inputs", {}) if unique_id is not None else {}

        def _ref_key_order(k):
            suffix = k.rsplit("_", 1)[-1]
            return (0, int(suffix), k) if suffix.isdigit() else (1, 0, k)

        merged_images = {}
        frame_tags: list[tuple[str, ...]] = []
        raw_items = [(k, v) for k, v in (reference_images or {}).items() if v is not None]
        raw_items.sort(key=lambda kv: _ref_key_order(kv[0]))
        for key, batch in raw_items:
            link = links.get(f"reference_images.{key}") or links.get(key)
            clean = _premultiply_alpha(batch, prompt, link)
            merged_images[key] = clean
            upstream_tags = _linked_image_tags(prompt, link)
            frame_tags.extend(upstream_tags for _ in range(len(clean)))

        flat_tagged = flatten_tagged_images(tagged_images)
        if flat_tagged:
            next_num = max(
                (int(k.rsplit("_", 1)[-1]) for k in merged_images if k.rsplit("_", 1)[-1].isdigit()),
                default=0,
            ) + 1
            for item in flat_tagged:
                batch = item.image.unsqueeze(0) if item.image.ndim == 3 else item.image
                if batch.shape[-1] == 4:
                    batch = premultiply_rgba_tensor(batch)
                merged_images[f"ref_image_{next_num}"] = batch
                next_num += 1
                t_norm = normalize_tag_list(item.tags)
                frame_tags.extend(t_norm for _ in range(len(batch)))

        if image_tags and str(image_tags).strip() and frame_tags:
            parsed_field = parse_image_tags_field(image_tags, len(frame_tags))
            frame_tags = [
                normalize_tag_list([*existing, *extra_t])
                for existing, extra_t in zip(frame_tags, parsed_field)
            ]

        reference_images = merged_images
        if isinstance(reference_video, torch.Tensor):
            reference_video = _premultiply_alpha(reference_video, prompt, links.get("reference_video"))
        visual = bool(ordered_reference_pictures(reference_images)) or reference_video is not None
        if not visual and reference_audio is None:
            raise ValueError("Connect at least one image, video or audio to Tela Create RefMod.")
        if not 0 <= retention <= 1:
            raise ValueError("RefMod retention must be between 0 and 1.")
        if visual and (not math.isfinite(megapixels) or megapixels <= 0):
            raise ValueError("RefMod megapixels must be positive.")
        if reference_video is not None and (type(max_frames) is not int or max_frames < 0):
            raise ValueError("Max Video Frames must be a non-negative integer.")
        if (reference_audio is not None or reference_video is not None) and (not math.isfinite(max_seconds) or max_seconds <= 0):
            raise ValueError("Max Audio Seconds must be positive.")

        video_vae_file = vae_path(video_vae, "Video") if visual else None
        if reference_audio is not None:
            explicit_audio_vae_file = _optional_audio_vae_path(audio_vae) or vae_path(audio_vae, "Audio")
        else:
            explicit_audio_vae_file = None
        desc = (description or "").strip()

        pixel_motion_applied = False
        needs_postprocess = (
            mode == "compressed"
            or mask is not None
            or multi_ref_mode != "separate"
            or (reference_video is not None and (dedup_threshold > 0.0 or multiplier > 1 or motion_only))
            or max_tokens > 0
            or curve != "none"
            or curve_direction != "inherit"
        )

        exe = find_executable()
        task = allocate_comfy_task_directory("mie-tela-refmod-")
        audio_from_video = False
        with temporary_inputs("inputs-", parent=task) as work:
            image_opt_stats = None
            pictures = sum(len(batch) for batch in ordered_reference_pictures(reference_images))
            masks = _normalize_masks(mask, pictures + (reference_video is not None)) if plan_profile and pictures else None
            if auto_optimize_images and reference_images:
                images, image_opt_stats = write_optimized_pictures(
                    reference_images, work, target_megapixels=megapixels,
                    find_faces=bool(plan_profile and concept_type not in NO_FACE_CONCEPTS),
                    masks=masks, plan_profile=plan_profile, user_tags=frame_tags,
                )
            else:
                images = write_pictures(reference_images, work)
                if reference_images and any(frame_tags):
                    manual_frames = [f for b in ordered_reference_pictures(reference_images) for f in b]
                    image_opt_stats = {
                        "count": len(manual_frames),
                        "close_up_indices": (),
                        "tagged": sum(bool(t) for t in frame_tags),
                        "member_annotations": [
                            {
                                "tags": list(t),
                                "user_tags": list(t),
                                "pose_sig": compute_pose_signature(_rgb_image(f)),
                            }
                            for f, t in zip(manual_frames, frame_tags)
                        ],
                    }
            close_ups = image_opt_stats["close_up_indices"] if (plan_profile and image_opt_stats) else ()
            if masks is not None:
                mask = torch.stack([*image_opt_stats["masks"], *masks[pictures:]])

            video_path = None
            video_mp = megapixels
            extracted_audio_path = None
            if reference_video is not None:
                if plan_profile == "identity_compact":
                    video_mp = auto_video_megapixels(reference_video, max_frames, token_budget=COMPACT_VIDEO_TOKENS, max_mp=0.65)
                elif plan_profile == "identity_hq":
                    video_mp = auto_video_megapixels(reference_video, max_frames)
                if isinstance(reference_video, torch.Tensor):
                    from .cli_media import _components_to_file
                    vid_frames = reference_video
                    if motion_only and vid_frames.ndim == 4 and vid_frames.shape[0] > 1:
                        diff = (vid_frames[1:].float() - vid_frames[:-1].float()).abs()
                        scale = float(diff.amax())
                        vid_frames = (diff / scale) if scale > 1e-6 else diff
                        pixel_motion_applied = True
                    video_path = work / "video.mkv"
                    _components_to_file(SimpleNamespace(images=vid_frames, frame_rate=24, audio=None), video_path)
                else:
                    video_path = upright_video_source(reference_video, work)
                    if reference_audio is None and not motion_only:
                        extracted_audio_path = extract_video_audio(
                            video_path, work / "video_audio.wav", max_seconds=max_seconds,
                        )
                        if extracted_audio_path is not None:
                            audio_vae_file = _optional_audio_vae_path(audio_vae)
                            if audio_vae_file is not None:
                                explicit_audio_vae_file = audio_vae_file
                                audio_from_video = True
                            else:
                                logging.warning(
                                    "[Mie-Tela] Detected audio in Reference Video, but no H3 Audio VAE is "
                                    "selected or installed in models/vae; saving visual-only RefMod."
                                )
                                extracted_audio_path = None

            audio_ref_path = None
            if reference_audio is not None:
                audio_ref_path = save_audio_reference(reference_audio, work / "audio.wav")
            elif extracted_audio_path is not None:
                audio_ref_path = extracted_audio_path

            has_audio = audio_ref_path is not None
            # Keep audio latents lossless FP32 even when visual latents are stored in FP16/BF16.
            cli_dtype = "f32" if (has_audio and dtype != "f32") else dtype
            args = ["refmod", "--name", stem, "--retention", str(retention), "--dtype", cli_dtype]
            if concept_type and concept_type != "generic":
                args.extend(["--concept", concept_type])
            if desc:
                args.extend(["--description", desc])
            if video_vae_file is not None:
                args.extend(["--video-vae", video_vae_file])
            if reference_video is not None:
                frames = snap_causal_frames(max_frames) if (align_causal_frames and max_frames > 0) else max_frames
                args.extend(["--frames", str(frames)])
            if has_audio:
                args.extend(["--audio-vae", explicit_audio_vae_file, "--max-seconds", str(max_seconds)])
            for image in images:
                args.extend(["--ref", f"{image}:max" if plan_profile else f"{image}:{megapixels:g}mp"])
            if video_path is not None:
                args.extend(["--ref", f"{video_path}:{video_mp:g}mp"])
            if audio_ref_path is not None:
                args.extend(["--ref", str(audio_ref_path)])

            # Inputs are now staged on disk; release raw ComfyUI tensors before spawning Tela to cut host RAM peak.
            reference_images = None
            reference_video = None
            reference_audio = None

            member_annotations = image_opt_stats.get("member_annotations") if image_opt_stats else None
            output = task / "result.safetensors"
            try:
                prepare_vram_for_subprocess(model_management)
                run_output_process([str(exe), *args, "-o", str(output)], output,
                                   model_management.throw_exception_if_processing_interrupted,
                                   "RefMod", cwd=task, env=tela_subprocess_env(exe))
                model_management.throw_exception_if_processing_interrupted()
                summary = None
                if needs_postprocess:
                    summary = postprocess_refmod_bundle(
                        output,
                        mode=mode,
                        pool_size=pool_size,
                        refinement_steps=refinement_steps,
                        dtype=dtype,
                        mask=mask,
                        background_retention=background_retention,
                        dedup_threshold=dedup_threshold,
                        multiplier=multiplier,
                        max_tokens=max_tokens,
                        budget_policy=budget_policy,
                        curve=curve,
                        curve_direction=curve_direction,
                        curve_shape=curve_shape,
                        curve_value=curve_value,
                        multi_ref_mode=multi_ref_mode,
                        motion_only=bool(motion_only and not pixel_motion_applied),
                        concept_type=concept_type,
                        description=desc,
                        edge_weight=0.15 if auto_optimize_images else 0.1,
                        close_ups=close_ups,
                        member_annotations=member_annotations,
                    )
                else:
                    _stamp_bundle_metadata(
                        output,
                        concept_type=concept_type,
                        trigger_phrase=desc,
                        close_ups=close_ups,
                        visual_dtype=dtype if cli_dtype != dtype else None,
                        member_annotations=member_annotations,
                    )
                    try:
                        summary = inspect_refmod_summary(output)
                    except Exception:
                        summary = None
                saved = publish_refmod(output, stem, subfolder=sub)
            finally:
                if output.exists():
                    output.unlink(missing_ok=True)
        rel = f"{sub}/{saved.name}" if sub else saved.name
        settings = dict(options or {})
        settings["refmod_entries"] = (*settings.get("refmod_entries", ()), RefMod(saved, 1., 1))
        preview = _format_summary(rel, summary, image_opt_stats, audio_from_video=audio_from_video) if summary else f"Saved models/refmods/{rel}"
        logging.info("[Mie-Tela] %s", preview)
        return io.NodeOutput(settings, saved.name, ui=ui.PreviewText(preview))
