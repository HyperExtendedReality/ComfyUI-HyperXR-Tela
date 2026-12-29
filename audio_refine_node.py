"""Audio refinement settings node (TelaOptions pipeline) and standalone Tela Audio Refine node."""

from fractions import Fraction
import logging

import torch
from comfy_api.latest import InputImpl, Types, io

from .audio_refine import (
    AUDIO_REFINE_ATTENTION, AUDIO_REFINE_LORA_MODES, AUDIO_REFINE_REF_MODES,
    AUDIO_REFINE_SAMPLERS, AUDIO_REFINE_STEP_CACHES, DEFAULT_AUDIO_REFINE,
    apply_audio_refine, decode_h3_audio_latent,
)
from .face_refine_node import _build_host_options
from .nodes import (
    AUDIO_VAE, MISSING_CHECKPOINT, TelaLoRAStack, TelaRuntimeNode,
    checkpoint_names, ordered_reference_pictures,
)
from .refine_node import refine_latent
from .refine_request import (
    AUDIO_SHIFT, H3_FPS, VIDEO_SHIFT, align_audio_latent, extract_noise_masks,
    matches_audio_grid, silent_audio, split_latents, video_geometry,
)
from .residency import AUTOMATIC, normalize_residency
from .sampler_node import (
    ATTENTION_MODES, add_frame_guides, effective_vram_budget, encode_conditions,
    load_vae, make_av_latent, ordered_reference_audio, reference_picture_options,
    tela_sampler_name, trim_decoded_audio,
)
from .sampler_v2 import (
    CATEGORY, FL2VAReferences, Ref2VAReferences, TelaModel, TelaOptions,
    refine_settings_output, settings_schema,
)

logger = logging.getLogger(__name__)


def _validate_audio_refine_config(config: dict) -> None:
    if not config.get("enabled"):
        return
    steps = config.get("steps", 0)
    if type(steps) is not int or not (1 <= steps <= 100):
        raise ValueError("Audio refine steps must be an integer between 1 and 100.")
    audio_denoise = config.get("audio_denoise", 0.0)
    if not (0.0 < float(audio_denoise) <= 1.0):
        raise ValueError("Audio refine audio_denoise must be between 0.01 and 1.0.")
    video_denoise = config.get("video_denoise", 0.0)
    if not (0.0 <= float(video_denoise) <= 1.0):
        raise ValueError("Audio refine video_denoise must be between 0.0 and 1.0.")
    if config.get("lora_mode") not in AUDIO_REFINE_LORA_MODES:
        raise ValueError(f"Audio refine lora_mode must be one of {', '.join(AUDIO_REFINE_LORA_MODES)}.")
    if config.get("ref_mode") not in AUDIO_REFINE_REF_MODES:
        raise ValueError(f"Audio refine ref_mode must be one of {', '.join(AUDIO_REFINE_REF_MODES)}.")
    start_s = float(config.get("audio_start_s", 0.0))
    end_s = float(config.get("audio_end_s", 0.0))
    if start_s < 0.0 or end_s < 0.0 or (end_s > 0.0 and end_s <= start_s):
        raise ValueError("Audio refine time window requires 0 <= start_s < end_s (or 0 for full clip).")


class TelaAudioRefineSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy import samplers

        d = DEFAULT_AUDIO_REFINE
        return settings_schema(
            "MieTelaAudioRefineSettings",
            "Tela Audio Refine Settings",
            description=(
                "Run an audio-only H3 refinement pass after generation with the video stream frozen. "
                "Strips Turbo/Pika LoRAs by default so undistilled base weights recover audio fidelity "
                "without reloading the resident model. Connect options to an H3 V2 sampler, Segment Sampler, "
                "Continuum Director, or standalone Tela Audio Refine."
            ),
            inputs=[
                io.Boolean.Input(
                    "enabled",
                    display_name="Enable Audio Refine",
                    default=d["enabled"],
                    tooltip="Run an audio-only refinement pass with video frozen after first-pass sampling.",
                ),
                io.Int.Input(
                    "steps",
                    display_name="Refine Steps",
                    default=d["steps"],
                    min=1,
                    max=100,
                    tooltip="Audio refinement steps (4-8 typical). Runs at audio_denoise depth.",
                ),
                io.Float.Input(
                    "audio_denoise",
                    display_name="Audio Denoise",
                    default=d["audio_denoise"],
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    tooltip="0.3-0.6 cleans pass-1 audio while keeping speech and timing; 1.0 regenerates audio from scratch against the frozen video.",
                ),
                io.Combo.Input(
                    "lora_mode",
                    display_name="LoRA Mode",
                    options=list(AUDIO_REFINE_LORA_MODES),
                    default=d["lora_mode"],
                    tooltip="none: clean base weights (recommended after Turbo/Pika). drop_accel: strip Turbo/Pika LoRAs but keep voice/style LoRAs. keep: reuse pass-1 LoRAs. custom: use connected lora_stack.",
                ),
                io.Combo.Input(
                    "ref_mode",
                    display_name="Reference Mode",
                    options=list(AUDIO_REFINE_REF_MODES),
                    default=d["ref_mode"],
                    tooltip="audio_only: keep voice clips & audio RefMods while dropping redundant visual refs (faster, frozen video already provides visual context). all: keep all refs. none: text + frozen video only.",
                ),
                io.DynamicCombo.Input(
                    "tuning",
                    display_name="Tuning",
                    options=[
                        io.DynamicCombo.Option("auto", []),
                        io.DynamicCombo.Option("custom", [
                            io.Combo.Input(
                                "sampler",
                                display_name="Sampler",
                                options=list(AUDIO_REFINE_SAMPLERS),
                                default=d["sampler"],
                            ),
                            io.Combo.Input(
                                "scheduler",
                                display_name="Scheduler",
                                options=["default", *samplers.SCHEDULER_NAMES],
                                default=d["scheduler"],
                            ),
                            io.Float.Input(
                                "video_denoise",
                                display_name="Video Denoise",
                                default=d["video_denoise"],
                                min=0.0,
                                max=1.0,
                                step=0.01,
                                tooltip="0.0 freezes video bit-identically and skips re-decoding. Values > 0 partially reopen video.",
                            ),
                            io.Int.Input(
                                "seed_offset",
                                display_name="Seed Offset",
                                default=d["seed_offset"],
                                min=-0x7FFFFFFF,
                                max=0x7FFFFFFF,
                                tooltip="Added to the sampler seed so you can re-roll refined audio without changing pass-1 video.",
                            ),
                            io.Float.Input(
                                "audio_start_s",
                                display_name="Refine Start (s)",
                                default=d["audio_start_s"],
                                min=0.0,
                                max=600.0,
                                step=0.05,
                                tooltip="Start of the audio span to refine (0 = beginning). Audio outside [Start, End] stays bit-identical.",
                            ),
                            io.Float.Input(
                                "audio_end_s",
                                display_name="Refine End (s)",
                                default=d["audio_end_s"],
                                min=0.0,
                                max=600.0,
                                step=0.05,
                                tooltip="End of the audio span to refine (0 = end of clip).",
                            ),
                            io.Combo.Input(
                                "checkpoint",
                                display_name="Checkpoint Override",
                                options=["inherit", *checkpoint_names()],
                                default=d["checkpoint"],
                                tooltip="inherit reuses the pipeline checkpoint. Pick another H3 checkpoint to refine audio with undistilled base weights.",
                            ),
                            io.Combo.Input(
                                "audio_attention",
                                display_name="Attention Override",
                                options=list(AUDIO_REFINE_ATTENTION),
                                default=d["audio_attention"],
                            ),
                            io.Combo.Input(
                                "audio_step_cache",
                                display_name="Step Cache Override",
                                options=list(AUDIO_REFINE_STEP_CACHES),
                                default=d["audio_step_cache"],
                                tooltip="Tela's tea, taylor, and liteca step caches natively run audio-only when video is frozen.",
                            ),
                            io.Boolean.Input(
                                "dc_remove",
                                display_name="Remove DC Offset",
                                default=d["dc_remove"],
                                tooltip="Subtract per-channel DC mean from the decoded refined waveform.",
                            ),
                            io.Boolean.Input(
                                "match_loudness",
                                display_name="Match Pass-1 Loudness",
                                default=d["match_loudness"],
                                tooltip="Match refined RMS loudness to pass-1 audio (clamped to +/-6 dB, peak-safe).",
                            ),
                            io.String.Input(
                                "prompt_override",
                                display_name="Prompt Override",
                                default=d["prompt_override"],
                                multiline=True,
                                tooltip="Optional audio-focused prompt override. Leave blank to inherit the main prompt.",
                            ),
                        ]),
                    ],
                ),
            ],
            extra_inputs=[
                TelaLoRAStack.Input(
                    "lora_stack",
                    optional=True,
                    tooltip="Custom LoRA stack used when LoRA Mode is custom.",
                ),
                io.Custom("H3_REF_MODS").Input(
                    "refmods",
                    optional=True,
                    tooltip="Optional Ref2VA H3_REF_MODS for audio refinement (overrides pipeline RefMods).",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        enabled=True,
        steps=DEFAULT_AUDIO_REFINE["steps"],
        audio_denoise=DEFAULT_AUDIO_REFINE["audio_denoise"],
        lora_mode=DEFAULT_AUDIO_REFINE["lora_mode"],
        ref_mode=DEFAULT_AUDIO_REFINE["ref_mode"],
        tuning=None,
        options=None,
        lora_stack=None,
        refmods=None,
    ):
        custom = dict(tuning or {"tuning": "auto"})
        mode = custom.pop("tuning", "auto")
        if mode not in ("auto", "custom"):
            raise ValueError("Audio refine tuning must be auto or custom.")
        config = {
            **DEFAULT_AUDIO_REFINE,
            **(custom if mode == "custom" else {}),
            "enabled": bool(enabled),
            "steps": int(steps),
            "audio_denoise": float(audio_denoise),
            "lora_mode": lora_mode,
            "ref_mode": ref_mode,
        }
        if lora_stack is not None:
            config["custom_loras"] = tuple(lora_stack)
        _validate_audio_refine_config(config)
        return refine_settings_output("audio_refine", config, options, refmods)


class TelaAudioRefine(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        from comfy import samplers

        d = DEFAULT_AUDIO_REFINE
        return io.Schema(
            node_id="MieTelaAudioRefine",
            display_name="Tela Audio Refine 🐑",
            category=CATEGORY,
            description=(
                "Refine the audio stream of an existing MiniMax H3 AV latent (from Tela or ComfyUI, including "
                "H3AudioRefineMask-masked latents) while holding the video stream frozen. Optionally chain "
                "Tela Audio Refine Settings, Tela Runtime Settings, or Tela Tuning Settings into options."
            ),
            inputs=[
                TelaModel.Input("model"),
                io.Latent.Input(
                    "samples",
                    display_name="H3 AV Latent",
                    tooltip="Sampled MiniMax H3 AV latent (NestedTensor) or video-only latent paired with audio input.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Scene and dialogue description for H3 audio conditioning.",
                ),
                io.Int.Input(
                    "seed",
                    default=66,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                ),
                io.Int.Input("steps", default=d["steps"], min=1, max=100, optional=True),
                io.Float.Input(
                    "audio_denoise",
                    display_name="Audio Denoise",
                    default=d["audio_denoise"],
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    optional=True,
                ),
                io.Float.Input(
                    "video_denoise",
                    display_name="Video Denoise",
                    default=d["video_denoise"],
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                ),
                io.Combo.Input(
                    "lora_mode",
                    display_name="LoRA Mode",
                    options=list(AUDIO_REFINE_LORA_MODES),
                    default=d["lora_mode"],
                    optional=True,
                ),
                io.Combo.Input(
                    "ref_mode",
                    display_name="Reference Mode",
                    options=list(AUDIO_REFINE_REF_MODES),
                    default=d["ref_mode"],
                    optional=True,
                ),
                io.MultiType.Input(
                    "references",
                    types=[FL2VAReferences, Ref2VAReferences],
                    optional=True,
                    tooltip="Optional FL2VA or Ref2VA references (voice clips, guide videos, pictures).",
                ),
                TelaOptions.Input(
                    "options",
                    optional=True,
                    tooltip="Chain Tela Audio Refine Settings, Tela Runtime Settings, Tela Tuning Settings, or Tela RefMod Options.",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional PCM audio fallback when samples has no audio latent or for loudness matching.",
                ),
                io.Sigmas.Input("sigmas", display_name="Sigmas", optional=True),
                io.Sampler.Input("sampler_override", display_name="Sampler Override", optional=True),
                TelaLoRAStack.Input("lora_stack", optional=True, tooltip="Custom LoRA stack when LoRA Mode is custom."),
                io.Combo.Input(
                    "model_type",
                    display_name="Model Type",
                    options=["Ref2VA", "FL2VA"],
                    default="Ref2VA",
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Combo.Input(
                    "sampler",
                    options=list(AUDIO_REFINE_SAMPLERS),
                    default=d["sampler"],
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Combo.Input(
                    "scheduler",
                    options=["default", *samplers.SCHEDULER_NAMES],
                    default=d["scheduler"],
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Float.Input(
                    "video_shift",
                    display_name="Video Shift",
                    default=VIDEO_SHIFT,
                    min=1.0,
                    max=24.0,
                    step=0.1,
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
                io.Float.Input(
                    "audio_shift",
                    display_name="Audio Shift",
                    default=AUDIO_SHIFT,
                    min=0.1,
                    max=24.0,
                    step=0.1,
                    optional=True,
                    socketless=True,
                    advanced=True,
                ),
            ],
            outputs=[
                io.Audio.Output("audio"),
                io.Latent.Output("av_latent", display_name="AV Latent"),
                io.Latent.Output("video_latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        samples,
        prompt="",
        seed=66,
        steps=DEFAULT_AUDIO_REFINE["steps"],
        audio_denoise=DEFAULT_AUDIO_REFINE["audio_denoise"],
        video_denoise=DEFAULT_AUDIO_REFINE["video_denoise"],
        lora_mode=DEFAULT_AUDIO_REFINE["lora_mode"],
        ref_mode=DEFAULT_AUDIO_REFINE["ref_mode"],
        references=None,
        options=None,
        audio=None,
        sigmas=None,
        sampler_override=None,
        lora_stack=None,
        model_type="Ref2VA",
        sampler=DEFAULT_AUDIO_REFINE["sampler"],
        scheduler=DEFAULT_AUDIO_REFINE["scheduler"],
        video_shift=VIDEO_SHIFT,
        audio_shift=AUDIO_SHIFT,
    ):
        opts = dict(options or {})
        if "media" in opts:
            raise ValueError("Connect Runtime Settings before any media-specific options branch.")
        if model_type not in ("Ref2VA", "FL2VA"):
            raise ValueError("Model Type must be Ref2VA or FL2VA.")

        video, audio_latent = split_latents(samples)
        v_mask, a_mask = extract_noise_masks(samples, video, audio_latent)
        _, _, frames = video_geometry(video)

        chained = opts.get("audio_refine")
        vae_cache = {}
        try:
            if chained is not None and not chained.get("enabled", True):
                if audio is not None:
                    out_audio = audio
                elif audio_latent is not None and audio_latent.shape[-1] > 0:
                    aligned = align_audio_latent(audio_latent, frames) if not matches_audio_grid(audio_latent, frames) else audio_latent
                    out_audio = decode_h3_audio_latent(
                        aligned, model["audio_vae"], frames,
                        vae_cache=vae_cache, load_vae_fn=load_vae, trim_fn=trim_decoded_audio,
                    )
                else:
                    out_audio = silent_audio(frames)
                av_latent = make_av_latent({"samples": video}, out_audio, model["audio_vae"], audio_latent, vae_cache)
                return io.NodeOutput(out_audio, av_latent, {"samples": video})

            inline_cfg = {
                **DEFAULT_AUDIO_REFINE,
                "enabled": True,
                "steps": int(steps),
                "audio_denoise": float(audio_denoise),
                "video_denoise": float(video_denoise),
                "lora_mode": lora_mode,
                "ref_mode": ref_mode,
                "sampler": sampler,
                "scheduler": scheduler,
            }
            if lora_stack is not None:
                inline_cfg["custom_loras"] = tuple(lora_stack)
            cfg = {**inline_cfg, **chained} if chained is not None else inline_cfg
            _validate_audio_refine_config(cfg)

            if model.get("checkpoint") == MISSING_CHECKPOINT and cfg.get("checkpoint", "inherit") == "inherit":
                raise ValueError("Select a MiniMax H3 checkpoint on Tela H3 Models.")
            eff_prompt = (cfg.get("prompt_override") or "").strip() or (prompt or "").strip()
            if not eff_prompt:
                raise ValueError("Enter a prompt for Tela Audio Refine.")

            refs = dict(references or {})
            first = refs.get("reference_image") if model_type == "FL2VA" else None
            last = refs.get("last_frame") if model_type == "FL2VA" else None
            extra_pics = ordered_reference_pictures(refs.get("reference_images"))
            pictures = [
                img for img in (refs.get("reference_image"), *extra_pics) if img is not None
            ] if model_type == "Ref2VA" else []
            _, prompt_refs = reference_picture_options(
                refs.get("picture_settings") or {},
                refs.get("reference_images"),
                extra_pics,
                offset=int(refs.get("reference_image") is not None),
            )
            raw_guides = [
                clip for clip in (refs.get("reference_video"), *ordered_reference_pictures(refs.get("additional_reference_videos")))
                if clip is not None
            ]
            include_guide_audio = bool(refs.get("include_guide_audio", False))
            if raw_guides and all(isinstance(clip, torch.Tensor) for clip in raw_guides):
                include_guide_audio = False
            guides = [
                InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, frame_rate=Fraction(H3_FPS)))
                if isinstance(clip, torch.Tensor) else clip
                for clip in raw_guides
            ]
            audio_references = ordered_reference_audio(refs.get("reference_audio"), refs.get("additional_reference_audio"))

            vram_budget = effective_vram_budget(opts.get("vram_budget", "auto"), opts.get("custom_vram_budget", ""))
            host_options = _build_host_options(opts)
            spark = ATTENTION_MODES[opts.get("attention_mode", "default")]
            residency_policy = normalize_residency(opts.get("residency_policy", AUTOMATIC))
            override_name = tela_sampler_name(sampler_override) if sampler_override is not None else None

            out_video, refined_audio_latent, out_audio, _ = apply_audio_refine(
                video,
                audio_latent,
                config=cfg,
                model_type=model_type,
                prompt=eff_prompt,
                checkpoint=model["checkpoint"],
                loras=model.get("lora_stack") or (),
                seed=int(seed),
                vram_budget=vram_budget,
                video_shift=float(video_shift),
                audio_shift=float(audio_shift),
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
                trim_fn=trim_decoded_audio,
                attention_modes=ATTENTION_MODES,
                keep_comfy_models=bool(opts.get("keep_comfy_models", False)),
                source_audio=audio,
                first=first,
                last=last,
                pictures=pictures,
                guides=guides,
                audio_references=audio_references,
                include_guide_audio=include_guide_audio,
                video_megapixels=float(refs.get("video_megapixels", 0.0)),
                prompt_refs=prompt_refs,
                frame_locks=refs.get("frame_locks"),
                add_frame_guides_fn=add_frame_guides,
                refmod_entries=opts.get("refmod_entries") or (),
                refmod_max_tokens=int(opts.get("refmod_max_tokens", 0)),
                refmod_budget_policy=opts.get("refmod_budget_policy", "truncate"),
                refmod_scramble_seed=int(opts.get("refmod_scramble_seed", -1)),
                refmod_scramble_keep=int(opts.get("refmod_scramble_keep", 0)),
                plato_key=model.get("plato_key"),
                custom_sigmas=sigmas,
                sampler_override=override_name,
                explicit_video_mask=v_mask,
                explicit_audio_mask=a_mask,
            )
            av_latent = make_av_latent(
                {"samples": out_video}, out_audio, model["audio_vae"], refined_audio_latent, vae_cache,
            )
            return io.NodeOutput(out_audio, av_latent, {"samples": out_video})
        finally:
            vae_cache.clear()
