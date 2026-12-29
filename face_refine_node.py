"""Standalone video face (and optional body) refinement node using Mie-Tela H3."""

from fractions import Fraction
import logging

import torch
from comfy_api.latest import InputImpl, Types, io

from .face_refine import DEFAULT_FACE_REFINE_V2
from .nodes import TelaRuntimeNode
from .refine_node import refine_latent
from .refine_request import AUDIO_SHIFT, H3_FPS, silent_audio
from .residency import AUTOMATIC, normalize_residency
from .runtime_tuning import REFERENCE_KEYS, TUNING_KEYS, reference_token_options, tuning_options
from .sampler_node import (
    ATTENTION_MODES, CONDITION_VIDEO_VAE, effective_vram_budget, encode_conditions,
    host_memory_options, load_vae, parse_gpu_limit, run_refine_passes,
)
from .sampler_v2 import CATEGORY, MORE_SAMPLERS, TelaModel, TelaOptions

logger = logging.getLogger(__name__)


def _extract_video_frames(video, fps: float):
    """Return (rgb_frames[N,H,W,3], frame_rate, source_audio) from a VIDEO or IMAGE batch."""
    if isinstance(video, torch.Tensor):
        images = video
        frame_rate = Fraction(float(fps)).limit_denominator(10000)
        source_audio = None
    else:
        components = video.get_components()
        images = components.images
        frame_rate = getattr(components, "frame_rate", None) or Fraction(H3_FPS)
        source_audio = getattr(components, "audio", None)
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] not in (3, 4) or images.shape[0] < 1:
        raise ValueError("Tela Face Refine Video needs a VIDEO or IMAGE batch with at least 1 RGB/RGBA frame.")
    if images.shape[-1] == 4:
        images = images[..., :3]
    return images, frame_rate, source_audio


def _pad_to_h3_grid(images: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad trailing frames by repeating the last frame to reach H3's 5 + 17k temporal grid."""
    n_frames = int(images.shape[0])
    padded = 5 + max(0, (n_frames - 5 + 16) // 17) * 17
    if padded == n_frames:
        return images, n_frames
    tail = images[-1:].expand(padded - n_frames, -1, -1, -1)
    return torch.cat((images, tail), dim=0), n_frames


def _build_host_options(opts: dict) -> dict:
    host_options = host_memory_options(
        opts.get("preload_codecs", "default"),
        opts.get("ram_budget", "auto"),
        opts.get("strict_fastpath", "default"),
        opts.get("one_shot", "default"),
    )
    if opts.get("step_cache") is not None:
        host_options["step-cache"] = opts["step_cache"]
    if opts.get("spectral") is not None:
        host_options["spectral"] = opts["spectral"]
    limit = parse_gpu_limit(opts.get("gpu_limit", ""))
    if limit is not None:
        host_options["gpu-limit"] = str(limit)
    host_options.update(tuning_options(**{k: opts[k] for k in TUNING_KEYS if k in opts}))
    host_options.update(reference_token_options(None, opts.get("ref_cache", "default")))
    return host_options


def _resolve_refine_passes(opts: dict, direct_refmods) -> tuple[list[dict], tuple]:
    """Build ordered refine pass configs and optional pipeline RefMod entries."""
    has_explicit = "body_refine" in opts or "face_refine" in opts
    if has_explicit:
        raw_passes = [c for c in (opts.get("body_refine"), opts.get("face_refine")) if c and c.get("enabled")]
        passes = [dict(c) for c in raw_passes]
    else:
        passes = [{**DEFAULT_FACE_REFINE_V2, "enabled": True, "two_stage": True, "region": "face"}]

    pipeline_refmods = ()
    if direct_refmods is not None:
        from .refmod_options import loader_entries

        direct_entries = tuple(loader_entries(direct_refmods))
        if direct_entries:
            for cfg in passes:
                if not cfg.get("refmod_entries"):
                    cfg["refmod_entries"] = direct_entries
    return passes, pipeline_refmods


class TelaFaceRefineVideo(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        from comfy import samplers

        return io.Schema(
            node_id="MieTelaFaceRefineVideo",
            display_name="Tela Face Refine Video 🐑",
            category=CATEGORY,
            description=(
                "Refine faces (and optionally bodies) on an existing VIDEO or IMAGE batch using Mie-Tela H3. "
                "Chain Tela Face Refine Settings, Tela Face Refine V2 Settings, Tela Body Refine Settings, "
                "and/or Tela Runtime Settings into options. If no refine settings node is connected, runs "
                "Face Refine V2 with auto defaults."
            ),
            inputs=[
                TelaModel.Input("model"),
                io.MultiType.Input(
                    "video",
                    types=[io.Video, io.Image],
                    tooltip="Existing VIDEO or IMAGE frame batch to refine faces on.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Optional scene or subject description for H3 conditioning. Leave blank for generic face refinement.",
                ),
                io.Int.Input(
                    "seed",
                    default=66,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    optional=True,
                ),
                TelaOptions.Input(
                    "options",
                    optional=True,
                    tooltip="Chain Tela Face Refine (V1/V2) Settings, Tela Body Refine Settings, and/or Tela Runtime Settings.",
                ),
                io.Custom("H3_REF_MODS").Input(
                    "refmods",
                    optional=True,
                    tooltip="Optional Ref2VA H3_REF_MODS to preserve face identity during refinement.",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional audio track to keep on the output video (overrides any soundtrack from a VIDEO input).",
                ),
                io.Combo.Input(
                    "model_type",
                    display_name="Model Type",
                    options=["Ref2VA", "FL2VA"],
                    default="Ref2VA",
                    optional=True,
                    socketless=True,
                    advanced=True,
                    tooltip="Match the connected H3 checkpoint (Ref2VA or FL2VA).",
                ),
                io.Combo.Input(
                    "sampler",
                    options=["euler", "lcm", "piflow", *MORE_SAMPLERS],
                    default="euler",
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Combo.Input(
                    "scheduler",
                    options=["default", *samplers.SCHEDULER_NAMES],
                    default="default",
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Float.Input(
                    "video_shift",
                    display_name="Video Shift",
                    default=12.0,
                    min=1.0,
                    max=24.0,
                    step=0.1,
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Float.Input(
                    "fps",
                    display_name="FPS (IMAGE Input)",
                    default=float(H3_FPS),
                    min=1.0,
                    max=120.0,
                    step=0.01,
                    optional=True,
                    socketless=True,
                    advanced=True,
                    tooltip="Output video frame rate when input is an IMAGE batch. VIDEO inputs keep their own frame rate.",
                ),
            ],
            outputs=[
                io.Video.Output("video"),
                io.Image.Output("images"),
                io.Audio.Output("audio"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        video,
        prompt="",
        seed=66,
        options=None,
        refmods=None,
        audio=None,
        model_type="Ref2VA",
        sampler="euler",
        scheduler="default",
        video_shift=12.0,
        fps=float(H3_FPS),
    ):
        opts = dict(options or {})
        if "media" in opts:
            raise ValueError("Connect Runtime Settings before any media-specific options branch.")
        if model_type not in ("Ref2VA", "FL2VA"):
            raise ValueError("Model Type must be Ref2VA or FL2VA.")

        images, frame_rate, source_audio = _extract_video_frames(video, fps)
        out_audio = audio if audio is not None else source_audio
        refine_passes, pipeline_refmods = _resolve_refine_passes(opts, refmods)

        if not refine_passes:
            audio_port = out_audio if out_audio is not None else silent_audio(int(images.shape[0]))
            out_video = InputImpl.VideoFromComponents(
                Types.VideoComponents(images=images, frame_rate=frame_rate, audio=out_audio)
            )
            return io.NodeOutput(out_video, images, audio_port)

        work_images, orig_frames = _pad_to_h3_grid(images)
        if work_images.shape[0] != orig_frames:
            logger.info(
                "[Mie-Tela] Face Refine Video: padded %d frames -> %d (H3 5+17k grid); will trim back after refine.",
                orig_frames, int(work_images.shape[0]),
            )

        vram_budget = effective_vram_budget(opts.get("vram_budget", "auto"), opts.get("custom_vram_budget", ""))
        host_options = _build_host_options(opts)
        spark = ATTENTION_MODES[opts.get("attention_mode", "default")]
        residency_policy = normalize_residency(opts.get("residency_policy", AUTOMATIC))
        vae_cache = {}
        try:
            refined = run_refine_passes(
                work_images,
                None,
                refine_passes,
                model_type=model_type,
                prompt=prompt or "",
                checkpoint=model["checkpoint"],
                loras=model.get("lora_stack") or (),
                sampler=sampler,
                seed=int(seed),
                vram_budget=vram_budget,
                video_shift=float(video_shift),
                audio_shift=AUDIO_SHIFT,
                spark=spark,
                residency_policy=residency_policy,
                host_options=host_options,
                text_encoder=model["text_encoder"],
                video_vae=model["video_vae"],
                audio_vae=model["audio_vae"],
                vae_cache=vae_cache,
                encode_conditions_fn=encode_conditions,
                load_vae_fn=load_vae,
                refine_latent_fn=refine_latent,
                condition_video_vae=CONDITION_VIDEO_VAE,
                pipeline_refmods=pipeline_refmods,
                scheduler=scheduler,
                plato_key=model.get("plato_key"),
            )
        finally:
            vae_cache.clear()

        if int(refined.shape[0]) > orig_frames:
            refined = refined[:orig_frames].contiguous()

        audio_port = out_audio if out_audio is not None else silent_audio(orig_frames)
        out_video = InputImpl.VideoFromComponents(
            Types.VideoComponents(images=refined, frame_rate=frame_rate, audio=out_audio)
        )
        return io.NodeOutput(out_video, refined, audio_port)
