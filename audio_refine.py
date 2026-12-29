"""Audio-only refinement pass for Mie-Tela MiniMax H3 generations.

Freezes the video stream (mask_video = 0.0, or optional partial video_denoise)
and runs extra denoising steps on the audio stream using Tela's native C++/CUDA
DiT replay engine. Inspired by ComfyUI-H3-AudioRefine, improved for Tela:
- Direct native float32 audio latent handoff (zero intermediate Audio VAE roundtrip).
- Automatic Turbo/Pika LoRA stripping while keeping Tela's resident base model warm.
- Audio-only reference conditioning (keeps voice clips & audio RefMods, drops redundant
  visual ref tokens because the frozen video already provides full visual context).
- Optional temporal window masking (refine only a [start_s, end_s] span in 40 Hz steps).
- Gain-preserving H3 Audio VAE decode with optional DC removal & loudness matching.
"""

from dataclasses import replace as dc_replace
import logging
import math
from pathlib import Path
import re

import torch

from .latent_node import decode_guide, guide_soundtrack
from .nodes import AUDIO_VAE
from .refine_request import (
    AUDIO_SHIFT, H3_AUDIO_LATENT_HZ, H3_FPS, align_audio_latent, fit_audio_to_frames,
    h3_audio_steps, matches_audio_grid, sampling_profile, video_geometry,
)
from .refmod_replay import (
    bind_refmod_audio_to_prompt, clear_cache as clear_refmod_cache, file_info, replay_blocks,
)

logger = logging.getLogger(__name__)

AUDIO_REFINE_LORA_MODES = ("none", "drop_accel", "keep", "custom")
AUDIO_REFINE_REF_MODES = ("audio_only", "all", "none")
AUDIO_REFINE_STEP_CACHES = ("inherit", "off", "tea", "taylor", "liteca", "reuse")
AUDIO_REFINE_ATTENTION = ("inherit", "default", "dense", "spark", "spark2", "sol")
AUDIO_REFINE_SAMPLERS = (
    "euler", "res_multistep", "dpmpp_2m", "res_2s", "er_sde",
    "lcm", "piflow", "euler_ancestral", "dpmpp_2m_sde", "dpmpp_3m_sde",
)

DEFAULT_AUDIO_REFINE = {
    "enabled": True,
    "steps": 6,
    "audio_denoise": 0.5,
    "video_denoise": 0.0,
    "sampler": "euler",
    "scheduler": "default",
    "lora_mode": "none",
    "ref_mode": "audio_only",
    "seed_offset": 0,
    "audio_start_s": 0.0,
    "audio_end_s": 0.0,
    "checkpoint": "inherit",
    "audio_attention": "inherit",
    "audio_step_cache": "inherit",
    "dc_remove": False,
    "match_loudness": False,
    "prompt_override": "",
}

_ACCEL_LORA_RE = re.compile(
    r"(?:^|[-_.\s/\\])(?:pika|turbo|fast|lcm|distill|dmd|lightning|hyper|4step|6step|8step|step4|step6|step8)(?:$|[-_.\s0-9/\\])",
    re.IGNORECASE,
)


def _is_accel_lora(lora) -> bool:
    path = getattr(lora, "path", lora)
    name = Path(str(path)).stem
    return bool(_ACCEL_LORA_RE.search(name))


def filter_audio_refine_loras(pipeline_loras, lora_mode: str, custom_loras=None) -> tuple:
    """Select the LoRA stack for the audio-refine pass."""
    if lora_mode not in AUDIO_REFINE_LORA_MODES:
        raise ValueError(f"Audio refine lora_mode must be one of {', '.join(AUDIO_REFINE_LORA_MODES)}, got {lora_mode!r}.")
    if lora_mode == "none":
        return ()
    if lora_mode == "drop_accel":
        return tuple(lora for lora in (pipeline_loras or ()) if not _is_accel_lora(lora))
    if lora_mode == "keep":
        return tuple(pipeline_loras or ())
    return tuple(custom_loras or ())


def build_video_freeze_mask(video_t: int, video_denoise: float = 0.0) -> torch.Tensor:
    """Uniform per-frame video mask [1, 1, T, 1, 1]. 0.0 freezes video bit-identically."""
    if not (0.0 <= float(video_denoise) <= 1.0):
        raise ValueError("Audio refine video_denoise must be between 0.0 and 1.0.")
    return torch.full((1, 1, int(video_t), 1, 1), float(video_denoise), dtype=torch.float32)


def build_audio_time_mask(audio_steps: int, frames: int, start_s: float = 0.0, end_s: float = 0.0) -> torch.Tensor:
    """Per-40Hz-step audio mask [1, 1, 1, T_a]. 0/0 refines the full clip."""
    steps = int(audio_steps)
    if steps <= 0:
        raise ValueError("Audio refine requires a positive audio latent step count.")
    start_s = float(start_s)
    end_s = float(end_s)
    if not (math.isfinite(start_s) and math.isfinite(end_s)) or start_s < 0.0 or end_s < 0.0:
        raise ValueError("Audio refine start_s and end_s must be non-negative finite numbers.")
    if end_s > 0.0 and end_s <= start_s:
        raise ValueError(f"Audio refine end_s ({end_s:g}) must be greater than start_s ({start_s:g}).")
    if start_s == 0.0 and end_s == 0.0:
        return torch.ones((1, 1, 1, steps), dtype=torch.float32)
    s0 = max(0, min(steps, round(start_s * H3_AUDIO_LATENT_HZ)))
    s1 = steps if end_s <= 0.0 else max(0, min(steps, round(end_s * H3_AUDIO_LATENT_HZ)))
    if s1 <= s0:
        duration_s = frames / H3_FPS
        raise ValueError(
            f"Audio refine window [{start_s:g}s, {end_s or duration_s:g}s] covers 0 audio steps "
            f"(clip duration is {duration_s:.2f}s)."
        )
    mask = torch.zeros((1, 1, 1, steps), dtype=torch.float32)
    mask[..., s0:s1] = 1.0
    return mask


def audio_only_refmod_entries(refmod_entries) -> tuple:
    """Filter RefMod entries down to audio-only components so zero visual tokens are packed."""
    kept = []
    for entry in refmod_entries or ():
        if getattr(entry, "components", "all") == "visual":
            continue
        if float(getattr(entry, "audio_strength", 1.0)) <= 0.0:
            continue
        source = getattr(entry, "source", None)
        if isinstance(source, Path):
            try:
                if file_info(source).get("audio", 0) <= 0:
                    continue
            except Exception:
                continue
        elif hasattr(source, "latent"):
            if len(source.latent.shape) != 4:
                continue
        kept.append(dc_replace(entry, components="audio") if hasattr(entry, "components") else entry)
    return tuple(kept)


def decode_h3_audio_latent(
    audio_latent: torch.Tensor,
    audio_vae,
    frames: int,
    *,
    vae_cache=None,
    load_vae_fn,
    trim_fn,
    reference_audio=None,
    dc_remove: bool = False,
    match_loudness: bool = False,
) -> dict:
    """Decode an H3 audio latent preserving exact native gain, with optional DC removal & loudness match."""
    decoder = load_vae_fn(audio_vae, AUDIO_VAE, cache=vae_cache)
    wave = decoder.decode(audio_latent).movedim(-1, 1)
    rate = int(getattr(decoder, "audio_sample_rate_output", getattr(decoder, "audio_sample_rate", 32000)))
    out = trim_fn({"waveform": wave.contiguous(), "sample_rate": rate}, frames)
    w = out["waveform"].to(dtype=torch.float32)
    if not torch.isfinite(w).all():
        w = torch.nan_to_num(w, nan=0.0, posinf=1.0, neginf=-1.0)
    if dc_remove and w.shape[-1] > 0:
        w = w - w.mean(dim=-1, keepdim=True)
    if match_loudness and isinstance(reference_audio, dict):
        ref_w = reference_audio.get("waveform")
        if isinstance(ref_w, torch.Tensor) and ref_w.numel() > 0 and w.numel() > 0:
            ref_rms = float(ref_w.to(dtype=torch.float32).pow(2).mean().sqrt().item())
            cur_rms = float(w.pow(2).mean().sqrt().item())
            if ref_rms > 1e-5 and cur_rms > 1e-5:
                gain = max(0.5, min(2.0, ref_rms / cur_rms))
                w = w * gain
                peak = float(w.abs().max().item())
                if peak > 0.99:
                    w = w * (0.99 / peak)
    return {"waveform": w.contiguous(), "sample_rate": rate}


def _extract_guide_soundtracks(guides, frames: int) -> list:
    tracks = []
    for clip in guides or ():
        if isinstance(clip, torch.Tensor):
            continue
        sound = guide_soundtrack(clip)
        if sound is None:
            comp = decode_guide(clip, frames, sound=True, whole_sound=True)
            sound = comp.audio
        if sound is not None:
            tracks.append(sound)
    return tracks


def apply_audio_refine(
    video: torch.Tensor,
    audio_latent: torch.Tensor | None,
    *,
    config: dict,
    model_type: str,
    prompt: str,
    checkpoint: str,
    loras,
    seed: int,
    vram_budget: str,
    video_shift: float,
    audio_shift: float = AUDIO_SHIFT,
    spark=None,
    residency_policy: str = "Automatic",
    host_options: dict | None = None,
    text_encoder=None,
    video_vae=None,
    audio_vae=None,
    vae_cache: dict | None = None,
    encode_conditions_fn,
    load_vae_fn,
    refine_latent_fn,
    trim_fn,
    attention_modes: dict | None = None,
    keep_comfy_models: bool = False,
    source_audio=None,
    first=None,
    last=None,
    pictures=(),
    guides=(),
    audio_references=(),
    include_guide_audio: bool = False,
    video_megapixels: float = 0.0,
    prompt_refs=(),
    frame_locks=None,
    add_frame_guides_fn=None,
    refmod_entries=(),
    refmod_max_tokens: int = 0,
    refmod_budget_policy: str = "truncate",
    refmod_scramble_seed: int = -1,
    refmod_scramble_keep: int = 0,
    plato_key=None,
    base_positive=None,
    custom_sigmas=None,
    sampler_override=None,
    explicit_video_mask=None,
    explicit_audio_mask=None,
) -> tuple[torch.Tensor, torch.Tensor, dict, bool]:
    """Run an H3 audio-only refinement pass via Tela's native replay engine.

    Returns (out_video, refined_audio_latent, decoded_audio, video_changed).
    """
    cfg = {**DEFAULT_AUDIO_REFINE, **(config or {})}
    steps = int(cfg["steps"])
    audio_denoise = float(cfg["audio_denoise"])
    video_denoise = float(cfg["video_denoise"])
    lora_mode = cfg["lora_mode"]
    ref_mode = cfg["ref_mode"]
    if steps < 1 or steps > 100:
        raise ValueError("Audio refine steps must be between 1 and 100.")
    if not (0.0 < audio_denoise <= 1.0):
        raise ValueError("Audio refine audio_denoise must be in (0.0, 1.0].")
    if not (0.0 <= video_denoise <= 1.0):
        raise ValueError("Audio refine video_denoise must be in [0.0, 1.0].")
    if lora_mode not in AUDIO_REFINE_LORA_MODES:
        raise ValueError(f"Audio refine lora_mode must be one of {', '.join(AUDIO_REFINE_LORA_MODES)}.")
    if ref_mode not in AUDIO_REFINE_REF_MODES:
        raise ValueError(f"Audio refine ref_mode must be one of {', '.join(AUDIO_REFINE_REF_MODES)}.")

    width, height, frames = video_geometry(video)
    target_audio_steps = h3_audio_steps(frames)

    if audio_latent is None or audio_latent.shape[-1] == 0:
        has_pcm = (
            isinstance(source_audio, dict)
            and isinstance(source_audio.get("waveform"), torch.Tensor)
            and source_audio["waveform"].numel() > 0
            and torch.count_nonzero(source_audio["waveform"]) > 0
        )
        if has_pcm and audio_denoise < 1.0:
            from comfy_extras.nodes_audio import VAEEncodeAudio

            vae = load_vae_fn(audio_vae, AUDIO_VAE, cache=vae_cache)
            audio_latent = VAEEncodeAudio.execute(vae, fit_audio_to_frames(source_audio, frames)).args[0]["samples"]
            audio_latent = align_audio_latent(audio_latent, frames)
        else:
            logger.info("[Mie-Tela] Audio refine: no pass-1 audio latent; generating fresh audio against frozen video.")
            audio_latent = torch.zeros((1, 32, 2, target_audio_steps), dtype=torch.float32)
            audio_denoise = 1.0
    elif not matches_audio_grid(audio_latent, frames):
        audio_latent = align_audio_latent(audio_latent, frames)

    eff_checkpoint = cfg.get("checkpoint")
    if not eff_checkpoint or eff_checkpoint == "inherit":
        eff_checkpoint = checkpoint
    eff_loras = filter_audio_refine_loras(loras, lora_mode, cfg.get("custom_loras"))
    eff_seed = (int(seed) + int(cfg.get("seed_offset", 0))) % (1 << 64)

    eff_sampler = sampler_override if sampler_override else cfg.get("sampler", "euler")
    eff_scheduler = cfg.get("scheduler", "default")
    eff_sampler, sigmas = sampling_profile(
        eff_sampler, steps, audio_denoise, video_shift,
        custom_sigmas=custom_sigmas, scheduler=eff_scheduler,
    )

    eff_spark = spark
    attn_override = cfg.get("audio_attention", "inherit")
    if attn_override and attn_override != "inherit" and attention_modes is not None:
        if attn_override not in attention_modes:
            raise ValueError(f"Unknown audio_attention mode {attn_override!r}.")
        eff_spark = attention_modes[attn_override]

    eff_host_options = dict(host_options or {})
    sc_override = cfg.get("audio_step_cache", "inherit")
    if sc_override and sc_override != "inherit":
        eff_host_options["step-cache"] = sc_override

    v_mask = (
        explicit_video_mask
        if explicit_video_mask is not None
        else build_video_freeze_mask(video.shape[2], video_denoise)
    )
    a_mask = (
        explicit_audio_mask
        if explicit_audio_mask is not None
        else build_audio_time_mask(
            audio_latent.shape[-1], frames,
            cfg.get("audio_start_s", 0.0), cfg.get("audio_end_s", 0.0),
        )
    )

    prompt_override = (cfg.get("prompt_override") or "").strip()
    eff_prompt = prompt_override or prompt
    active_refmods = tuple(cfg.get("refmod_entries") or ()) or tuple(refmod_entries or ())
    geometry = (width, height, frames)
    clip = None

    if ref_mode == "none":
        if base_positive is not None and not prompt_override:
            positive = base_positive
        else:
            positive, clip = encode_conditions_fn(
                model_type, geometry, eff_prompt, None, None, (), None, None,
                text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
                vae_cache=vae_cache, plato_key=plato_key,
            )
    elif ref_mode == "audio_only":
        guide_tracks = _extract_guide_soundtracks(guides, frames) if include_guide_audio else []
        all_audio_refs = (*guide_tracks, *tuple(audio_references or ()))
        aud_refmods = audio_only_refmod_entries(active_refmods) if model_type == "Ref2VA" else ()
        replay_prompt = eff_prompt
        blocks = []
        if aud_refmods:
            aud_refmods, replay_prompt, _ = bind_refmod_audio_to_prompt(
                aud_refmods, eff_prompt, existing_audio_count=len(all_audio_refs),
            )
            blocks = replay_blocks(
                aud_refmods,
                max_total_tokens=refmod_max_tokens,
                budget_policy=refmod_budget_policy,
                scramble_seed=refmod_scramble_seed,
                scramble_keep=refmod_scramble_keep,
                compact_dtype=True,
                prompt=eff_prompt,
            )
            clear_refmod_cache()
        positive, clip = encode_conditions_fn(
            model_type, geometry, replay_prompt, None, None, (), None, None,
            text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
            vae_cache=vae_cache, audio_references=all_audio_refs,
            include_guide_audio=False, plato_key=plato_key,
        )
        if blocks:
            positive = [
                [text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *blocks]}]
                for text, meta in positive
            ]
    else:  # ref_mode == "all"
        replay_prompt = eff_prompt
        blocks = []
        if active_refmods and model_type == "Ref2VA":
            existing_audio = len(audio_references or ()) + (len(guides or ()) if include_guide_audio else 0)
            active_refmods, replay_prompt, _ = bind_refmod_audio_to_prompt(
                active_refmods, eff_prompt, existing_audio_count=existing_audio,
            )
            blocks = replay_blocks(
                active_refmods,
                max_total_tokens=refmod_max_tokens,
                budget_policy=refmod_budget_policy,
                scramble_seed=refmod_scramble_seed,
                scramble_keep=refmod_scramble_keep,
                compact_dtype=True,
                prompt=eff_prompt,
            )
            clear_refmod_cache()
        ref_video = guides[0] if guides else None
        more_guides = tuple(guides[1:]) if len(guides or ()) > 1 else ()
        ref_audio = audio_references[0] if len(audio_references or ()) == 1 else None
        positive, clip = encode_conditions_fn(
            model_type, geometry, replay_prompt, first, last, pictures, ref_video, ref_audio,
            text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
            vae_cache=vae_cache, audio_references=tuple(audio_references or ()),
            more_guides=more_guides, video_megapixels=video_megapixels,
            include_guide_audio=include_guide_audio, plato_key=plato_key,
        )
        if prompt_refs:
            positive = [
                [text, {**meta, "minimax_refs": [
                    block for idx, block in enumerate(meta.get("minimax_refs") or ())
                    if idx not in prompt_refs
                ]}]
                for text, meta in positive
            ]
        lock_first, lock_last = frame_locks or (None, None)
        if model_type == "Ref2VA" and (lock_first is not None or lock_last is not None) and add_frame_guides_fn is not None:
            positive = add_frame_guides_fn(positive, geometry, lock_first, lock_last,
                                           video_vae=video_vae, vae_cache=vae_cache)
        if blocks:
            positive = [
                [text, {**meta, "minimax_refs": [*(meta.get("minimax_refs") or ()), *blocks]}]
                for text, meta in positive
            ]

    logger.info(
        "[Mie-Tela] Audio refine: steps=%d audio_denoise=%.2f video_denoise=%.2f sampler=%s "
        "lora_mode=%s(%d) ref_mode=%s frames=%d audio_steps=%d",
        steps, audio_denoise, video_denoise, eff_sampler, lora_mode, len(eff_loras),
        ref_mode, frames, audio_latent.shape[-1],
    )
    refined = refine_latent_fn(
        video, audio_latent, positive, eff_checkpoint, eff_loras, eff_sampler, sigmas,
        eff_seed, vram_budget, video_shift, spark=eff_spark, audio_shift=audio_shift,
        residency_policy=residency_policy, video_mask=v_mask, audio_mask=a_mask,
        host_options=eff_host_options, keep_comfy_models=bool(keep_comfy_models),
    )
    del clip, positive

    refined_audio_latent = refined.pop("generated_audio")
    video_changed = bool(torch.count_nonzero(v_mask))
    out_video = refined["samples"] if video_changed else video
    out_audio = decode_h3_audio_latent(
        refined_audio_latent, audio_vae, frames,
        vae_cache=vae_cache, load_vae_fn=load_vae_fn, trim_fn=trim_fn,
        reference_audio=source_audio,
        dc_remove=bool(cfg.get("dc_remove", False)),
        match_loudness=bool(cfg.get("match_loudness", False)),
    )
    return out_video, refined_audio_latent, out_audio, video_changed
