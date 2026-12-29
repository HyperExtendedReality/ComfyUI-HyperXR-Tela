"""Run a separate Tela refinement pass from an upscaled H3 latent."""

from pathlib import Path
from functools import lru_cache
import json
import logging
import subprocess
import sys
from time import sleep

import folder_paths
import torch
from comfy import model_management
from comfy_api.latest import io
from safetensors.torch import load_file, save_file

from .backend import (
    LoRA, allocate_comfy_task_directory, find_executable, find_h3_library, fit_vram_budget_for_preflight,
    make_comfy_progress_callback, manual_runtime_identity, prepare_vram_for_subprocess, run_output_process,
    spectral_wire_options, tela_subprocess_env,
)
from .install import runtime_features
from .latent_worker import UPGRADE_TELA_HINT, option_items
from .lora_modes import lora_arguments
from .nodes import MISSING_CHECKPOINT, TelaRuntimeNode, checkpoint_names, lora_names, lora_strength_input, resolve_checkpoint
from .refine_request import AUDIO_SHIFT, VIDEO_SHIFT, build_request, simple_refine_sigmas, split_latents, temporal_noise_mask
from .residency import AUTOMATIC, try_resident_task


logger = logging.getLogger(__name__)


class TelaRefineLatent(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaRefineLatent",
            display_name="Tela Refine Latent 🐑",
            category="Mie/Tela",
            is_deprecated=True,
            description="Run Tela Euler refinement from an upscaled H3 latent with MiniMax H3 positive conditioning. An attached audio latent is held fixed.",
            inputs=[
                io.Latent.Input("samples", display_name="Starting Latent"),
                io.Conditioning.Input("positive"),
                io.Combo.Input("checkpoint", options=checkpoint_names()),
                io.Combo.Input("lora", options=lora_names()),
                lora_strength_input("lora_strength", default=0.75, step=0.01),
                io.Int.Input("steps", default=3, min=1, max=100),
                io.Float.Input("denoise", default=0.2, min=0.0, max=1.0, step=0.01),
                io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("vram_budget", options=["auto", "6gb", "8gb", "12gb", "16gb"]),
            ],
            outputs=[io.Latent.Output("video_latent")],
        )

    @classmethod
    def execute(cls, samples, positive, checkpoint, lora, lora_strength, steps, denoise, seed, vram_budget):
        video, audio = split_latents(samples)
        mask = temporal_noise_mask(samples, video)
        if denoise == 0:
            return io.NodeOutput({"samples": video})
        if checkpoint == MISSING_CHECKPOINT:
            raise ValueError("Select a MiniMax H3 checkpoint for Tela refinement.")
        loras = ()
        if lora != "none" and lora_strength:
            lora_path = Path(folder_paths.get_full_path_or_raise("loras", lora)).resolve()
            loras = (LoRA(lora_path, lora_strength),)
        sigmas = simple_refine_sigmas(steps, denoise)
        return io.NodeOutput(refine_latent(video, audio, positive, checkpoint, loras, "euler", sigmas, seed, vram_budget,
                                          video_mask=mask))


@lru_cache(maxsize=8)
def _has_audio_replay(executable, library, mtime_ns, size):
    worker = Path(__file__).with_name("latent_worker.py")
    result = subprocess.run(
        [sys.executable, str(worker), "--audio-replay", str(library)],
        env=tela_subprocess_env(executable, library=library), capture_output=True, timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError("Tela audio replay probe failed: " + result.stderr.decode(errors="replace")[-350:])
    return result.stdout.strip() == b"1"


def audio_continuation_path():
    executable = find_executable()
    info = executable.stat()
    # v0.5.19 can lock PCM in a normal render, but a captured request returns video only.
    features = runtime_features(*manual_runtime_identity(executable, info.st_mtime_ns, info.st_size))
    if "window_audio" in features:
        return "window"
    if "replay_audio" not in features:
        raise ValueError("This Tela runtime does not support audio history. Select video_only or update Tela.")
    library = find_h3_library(executable)
    stat = library.stat()
    if _has_audio_replay(executable, library, stat.st_mtime_ns, stat.st_size):
        return "replay"
    raise ValueError("Audio continuation needs Tela v0.5.19 or a supported replay audio runtime. "
                     "Select video_only or update Tela.")


def _modulate_positive_refs(positive, weight_fn):
    """Return a shallow copy of positive with ref blocks weakened by weight_fn(step_curve) -> float."""
    from .refmod_replay import weaken_tensor

    text, meta = positive[0]
    refs = meta.get("minimax_refs") or ()
    new_refs = []
    changed = False
    for ref in refs:
        sc = ref.get("step_curve")
        if sc is None:
            new_refs.append(ref)
            continue
        w = float(weight_fn(sc))
        if w >= 1.0 - 1e-6:
            new_refs.append(ref)
            continue
        changed = True
        updated = dict(ref)
        if ref.get("kind") == "audio":
            lat = ref["audio_latent"].detach().to("cpu", torch.float32)
            updated["audio_latent"] = weaken_tensor(lat, max(0.0, w), audio=True)
        elif ref.get("latent") is not None:
            src = ref["latent"]
            lat = src.detach().to("cpu", torch.float32)
            mixed = weaken_tensor(lat, max(0.0, w), audio=False)
            updated["latent"] = mixed.to(src.dtype) if src.dtype in (torch.float16, torch.bfloat16) else mixed
        new_refs.append(updated)
    if not changed:
        return positive
    return [[text, {**meta, "minimax_refs": new_refs}]]


def _has_step_curves(positive):
    if not positive or len(positive) != 1 or not isinstance(positive[0][1], dict):
        return False, False
    from .refmod_replay import is_dynamic_step_curve

    refs = positive[0][1].get("minimax_refs") or ()
    any_sc = any(ref.get("step_curve") is not None for ref in refs)
    any_dyn = any(is_dynamic_step_curve(ref.get("step_curve")) for ref in refs)
    return any_sc, any_dyn


def refine_latent(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                  video_shift=VIDEO_SHIFT, *, spark=None, audio_shift=AUDIO_SHIFT, residency_policy=AUTOMATIC,
                  video_mask=None, audio_history_steps=0, audio_mask=None, drift_steps=0, host_options=None,
                  keep_comfy_models=False, prefix_noise_aug=0.):
    has_audio_mask = audio_mask is not None and bool(torch.count_nonzero(audio_mask))
    return_audio = bool(audio_history_steps) or has_audio_mask
    if drift_steps and (sampler != "euler" or video_mask is None or return_audio):
        raise ValueError("Dynamic history requires masked Euler replay with fixed audio.")

    any_sc, any_dyn = _has_step_curves(positive)
    if any_sc and any_dyn and sampler == "euler" and not drift_steps and not return_audio and len(sigmas) > 2:
        return _dynamic_step_curve(
            video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
            video_shift, spark=spark, audio_shift=audio_shift, residency_policy=residency_policy,
            video_mask=video_mask, host_options=host_options, keep_comfy_models=keep_comfy_models,
        )
    if any_sc:
        from .refmod_replay import effective_step_curve_weight
        positive = _modulate_positive_refs(positive, lambda sc: effective_step_curve_weight(sc, sigmas))

    request = build_request(video, audio, positive, sigmas, seed, sampler, video_shift, audio_shift=audio_shift,
                            video_mask=video_mask, audio_history_steps=audio_history_steps, audio_mask=audio_mask,
                            prefix_noise_aug=prefix_noise_aug)

    report = make_comfy_progress_callback()
    calls = len(sigmas) - 1 if drift_steps else 1
    finished = 0

    def run(data, *, release_request=False):
        nonlocal finished
        # Dynamic history replays one step per call. All calls share one progress bar.
        done, finished = finished, finished + 1
        on_progress = report and (lambda value, total: report(done * total + value, calls * total))
        return _replay_request(data, video, audio, checkpoint, loras, sampler, vram_budget,
                               spark, residency_policy, audio_history_steps, return_audio=return_audio,
                               host_options=host_options, keep_comfy_models=keep_comfy_models,
                               on_progress=on_progress, release_request=release_request)

    return _dynamic_euler(request, drift_steps, run) if drift_steps else run(request, release_request=True)


def _dynamic_step_curve(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                        video_shift, *, spark, audio_shift, residency_policy, video_mask,
                        host_options, keep_comfy_models):
    """Evaluate RefMod step_curves dynamically at each Euler step along the active sigma schedule."""
    from .refmod_replay import schedule_step_weights

    n_steps = len(sigmas) - 1
    current = None
    for j in range(n_steps):
        model_management.throw_exception_if_processing_interrupted()
        step_pos = _modulate_positive_refs(positive, lambda sc, idx=j: schedule_step_weights(sc, sigmas)[idx])
        step_sigmas = sigmas[j:j + 2].clone()
        step_req = build_request(
            video, audio, step_pos, step_sigmas, seed, sampler, video_shift,
            audio_shift=audio_shift, video_mask=video_mask, audio_history_steps=0,
        )
        if current is not None:
            step_req["video"] = current
        step_residency = residency_policy if j == n_steps - 1 else AUTOMATIC
        result = _replay_request(
            step_req, video, audio, checkpoint, loras, sampler, vram_budget,
            spark, step_residency, 0, host_options=host_options,
            keep_comfy_models=keep_comfy_models, release_request=True,
        )
        current = result["samples"][0].contiguous()
        del step_pos, step_req
    return {"samples": current.unsqueeze(0)}


def _dynamic_euler(request, history, run):
    """Advance just the video state. Keep fixed AV conditioning and the original noise field."""
    sigmas = request["sigmas"]
    clean = request["clean_video"]
    if not 0 < history < clean.shape[1] or len(sigmas) < 3:
        raise ValueError("Dynamic history needs a prefix, new frames and at least two Euler steps.")
    # The final carried slice stays clean. Use the same mask for native input,
    # per-row timestep conditioning, velocity and output blending.
    taper = min(4, history)
    weights = clean.new_ones((1, history, 1, 1))
    for j in range(taper):
        weights[:, -1-j] = j / taper
    current = request["video"]
    for j in range(len(sigmas) - 1):
        model_management.throw_exception_if_processing_interrupted()
        mask = request["mask_video"].clone()
        mask[:, :history] = weights * (sigmas[j + 1] / sigmas[j])
        step = dict(request, video=current, mask_video=mask, sigmas=sigmas[j:j+2].clone())
        result = run(step)
        current = result["samples"][0].contiguous()
    # Never publish a perturbed copy of the history, even after a nonzero intermediate mask.
    current = current.clone()
    current[:, :history] = clean[:, :history]
    return {"samples": current.unsqueeze(0)}


def _replay_request(request, video, audio, checkpoint, loras, sampler, vram_budget,
                    spark, residency_policy, audio_history_steps, *, return_audio=False, host_options=None,
                    keep_comfy_models=False, on_progress=None, release_request=False):
    wants_audio = bool(audio_history_steps or return_audio)
    executable = find_executable()
    try:
        library = find_h3_library(executable)
    except FileNotFoundError:
        library = None
    native_replay = False
    if library is not None or sampler in ("res_multistep", "er_sde"):
        stat = executable.stat()
        version, abi = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
        if sampler in ("res_multistep", "er_sde") and abi < 5:
            raise ValueError(f"{sampler} requires Tela v0.5.8 (H3 ABI 5). {UPGRADE_TELA_HINT}")
        native_replay = library is not None and "native_replay" in runtime_features(version, abi)
    if wants_audio:
        if audio is None or audio.shape[-1] <= 0:
            raise ValueError("Audio replay requires an H3 audio latent.")
        if audio_continuation_path() != "replay":
            raise ValueError("This Tela runtime cannot return a replay audio latent. Update Tela to v0.5.20 or newer.")
        native_replay = True
    checkpoint_path = resolve_checkpoint(checkpoint)
    work = allocate_comfy_task_directory("mie-tela-refine-")
    request_path = work / "request.safetensors"
    output = work / "refined.safetensors"
    config = work / "replay.json"
    progress_file = work / "progress.json"
    # Keep repeated LoRA keys in order. Both backends must reset the previous stack first.
    options = [
        ("checkpoint", str(checkpoint_path)), ("audio", "generate" if wants_audio else "none"),
        ("preview", "off"), ("vram-budget", vram_budget), ("lora", "none"),
    ]
    # Replay consumes packed conditions and returns latents. Opening Tela codecs
    # here can require a tokenizer even before the request is read. Explicit off
    # also overrides TELA_PRELOAD_CODECS on both CLI and native workers.
    replay_options = {**spectral_wire_options(host_options, executable), "preload-codecs": "off"}
    mask_video = request.get("mask_video")
    sigmas = request.get("sigmas")
    partial_noise = sigmas is not None and sigmas.numel() and float(sigmas[0].item()) < 1.0 - 1e-6
    has_mask = mask_video is not None and mask_video.numel()
    if (has_mask or partial_noise) and replay_options.pop("spectral", None) is not None:
        reason = "video mask" if has_mask else f"partial-noise start (sigma={float(sigmas[0].item()):.6f})"
        # Tela's runtime rejects Spectral tracing on masked replays and partial-noise starts.
        logger.info("Disabling Spectral for Tela replay (incompatible with %s).", reason)
    spark_route_override = replay_options.pop("spark-route", None)
    # A list repeats its option, e.g. quant=attn=fp8 and quant=text=int8 from Tela Tuning Settings.
    options.extend(option_items(replay_options))
    if spark is not None:
        options.append(("spark", spark))
    if spark_route_override is not None:
        options.append(("spark-route", spark_route_override))
    options.extend(("lora", spec) for spec in lora_arguments(checkpoint_path, loras))

    try:
        save_file(request, request_path)
        if release_request:
            # Drop large request tensors from host RAM before Tela loads weights and runs.
            request.clear()
        if native_replay:
            if wants_audio:
                # The getter needs audio enabled. Decode the returned latent in ComfyUI.
                options.append(("decode", "off"))
            config.write_text(json.dumps({
                "library": str(library), "request": request_path.name,
                "return_audio_steps": audio.shape[-1] if wants_audio else 0,
                "latent_shape": list(video.shape[1:]), "options": [f"{key}={value}" for key, value in options],
                "progress_file": str(progress_file),
            }), encoding="utf-8")
            worker = Path(__file__).with_name("latent_worker.py")
            command = [sys.executable, str(worker), str(config), str(output)]
        else:
            command = [str(executable), "render", "--request", request_path.name, "-o", output.name]
            for key, value in options:
                command.extend((f"--{key}", value))
        description = "a refined H3 latent"
        handoff = dict(vram_budget=vram_budget, keep_comfy_models=keep_comfy_models)
        progress = dict(progress_file=progress_file, on_progress=on_progress)
        if not native_replay or not try_resident_task(executable, library, config, output, model_management,
                                                       description, residency_policy=residency_policy, **handoff,
                                                       **progress):
            prepare_vram_for_subprocess(model_management, **handoff)
            clamped = fit_vram_budget_for_preflight(vram_budget, model_management)
            if clamped:
                if native_replay:
                    payload = json.loads(config.read_text(encoding="utf-8"))
                    payload["options"] = [
                        f"vram-budget={clamped}" if opt.startswith("vram-budget=") else opt
                        for opt in payload.get("options", ())
                    ]
                    config.write_text(json.dumps(payload), encoding="utf-8")
                else:
                    if "--vram-budget" in command:
                        command[command.index("--vram-budget") + 1] = clamped
                    else:
                        command.extend(("--vram-budget", clamped))
            run_output_process(command, output, model_management.throw_exception_if_processing_interrupted,
                               description, env=tela_subprocess_env(executable), cwd=work, **progress)
        tensors = load_file(output)
        refined = tensors.pop("video").unsqueeze(0)
        if refined.shape != video.shape:
            shape = tuple(refined.shape)
            del refined
            raise RuntimeError(f"Tela returned latent shape {shape}, expected {tuple(video.shape)}.")
        if sys.platform == "win32":
            # Release any file-backed storage before Windows tries to remove the result file.
            refined = refined.clone()
        result = {"samples": refined}
        if wants_audio:
            generated = tensors.pop("audio").unsqueeze(0)
            if generated.shape != audio.shape:
                raise RuntimeError("Tela returned an unexpected audio latent shape.")
            result["generated_audio"] = generated.clone()
            del generated
        return result
    finally:
        # Keep refined.log and retry briefly if another Windows handle still holds a tensor file.
        for path in (request_path, output, config, progress_file):
            for delay in (0.05, 0.1, 0.2, None):
                try:
                    path.unlink(missing_ok=True)
                    break
                except OSError as error:
                    if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                        logger.warning("Could not remove Tela refinement file %s: %s", path, error)
                        break
                    sleep(delay)
