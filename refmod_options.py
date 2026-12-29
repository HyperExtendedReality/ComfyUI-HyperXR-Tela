"""Ref2VA reference files and optional MiniMaxH3Mod loader output."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import folder_paths
from comfy_api.latest import io, ui

from .sampler_v2 import settings_schema

COMPONENT_OPTIONS = ("all", "visual", "audio")
CURVE_DIRECTIONS = ("inherit", "constant", "concept_at_start", "concept_at_middle", "concept_at_end", "concept_at_ends")
CURVE_SHAPES = ("linear", "ease", "sigmoid", "tanh", "quadratic", "cubic", "exponential", "stair", "elastic", "bump", "dip")
BUDGET_POLICIES = ("truncate", "error")
TUNING_OPTIONS = ("auto", "custom")
AUTO_TOKENS = -1  # The sampler resolves this against the video it generates.


def register_refmods():
    folder_paths.add_model_folder_path("refmods", str(Path(folder_paths.models_dir) / "refmods"))


def filenames():
    return [name for name in folder_paths.get_filename_list("refmods") if name.lower().endswith(".safetensors")]


@dataclass(frozen=True)
class RefMod:
    source: object
    strength: float
    copies: int
    components: str = "all"
    visual_strength: float = 1.0
    audio_strength: float = 1.0
    curve: object = None
    step_curve: object = None
    override_saved_config: bool = False
    latent_scale: float = 1.0
    max_tokens: int = 0
    prompt: str = field(default="", compare=False)

    def _has_transforms(self):
        return (
            self.components != "all"
            or self.visual_strength != 1.0
            or self.audio_strength != 1.0
            or self.curve is not None
            or self.step_curve is not None
            or self.override_saved_config
            or self.latent_scale < 1.0
            or self.max_tokens > 0
        )

    def _needs_materialization(self):
        return not isinstance(self.source, Path) or self._has_transforms()

    def argument(self, work, index):
        path = self.source
        if not isinstance(path, Path):
            # Load H3 RefMods expands bundles and copies. Do not reopen its source
            # file: a slot can select just one member, or have no file at all.
            if self._has_transforms():
                from .refmod_replay import materialize_entry
                out = materialize_entry(self, work / f"refmod-{index}.safetensors", prompt=self.prompt)
                return f"{out}:1.0:{self.copies}" if out is not None else None
            from safetensors.torch import save_file
            mod = self.source
            path = work / f"refmod-{index}.safetensors"
            save_file({"latent": mod.latent.detach().cpu().contiguous()}, str(path),
                      metadata={"refmod_meta": json.dumps(mod.metadata())})
            return f"{path}:{self.strength}:{self.copies}"
        prompt_reorder = False
        if self.prompt and not self._has_transforms():
            from .refmod_replay import has_prompt_tag_match
            prompt_reorder = has_prompt_tag_match(path, self.prompt)
        if self._has_transforms() or prompt_reorder:
            from .refmod_replay import materialize_entry
            out = materialize_entry(self, work / f"refmod-{index}.safetensors", prompt=self.prompt)
            return f"{out}:1.0:{self.copies}" if out is not None else None
        return f"{path}:{self.strength}:{self.copies}"


def check_values(strength, copies, label):
    if type(strength) not in (float, int) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError(f"{label}: strength must be between 0 and 1.")
    if type(copies) is not int or not 1 <= copies <= 10:
        raise ValueError(f"{label}: copies must be an integer from 1 to 10.")


def _check_apply_options(components, visual_strength, audio_strength, retention,
                         curve_direction, curve_shape, curve_value, latent_scale,
                         max_total_tokens, budget_policy, scramble_seed, scramble_keep,
                         step_curve_direction="inherit", step_curve_shape="linear", step_curve_value=1.0):
    if components not in COMPONENT_OPTIONS:
        raise ValueError(f"components must be one of {COMPONENT_OPTIONS}.")
    for name, val in (("visual_strength", visual_strength), ("audio_strength", audio_strength),
                      ("retention", retention), ("curve_value", curve_value),
                      ("step_curve_value", step_curve_value)):
        if type(val) not in (float, int) or not math.isfinite(val) or not 0 <= val <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if curve_direction not in CURVE_DIRECTIONS:
        raise ValueError(f"curve_direction must be one of {CURVE_DIRECTIONS}.")
    if curve_shape not in CURVE_SHAPES:
        raise ValueError(f"curve_shape must be one of {CURVE_SHAPES}.")
    if step_curve_direction not in CURVE_DIRECTIONS:
        raise ValueError(f"step_curve_direction must be one of {CURVE_DIRECTIONS}.")
    if step_curve_shape not in CURVE_SHAPES:
        raise ValueError(f"step_curve_shape must be one of {CURVE_SHAPES}.")
    if type(latent_scale) not in (float, int) or not math.isfinite(latent_scale) or not 0.25 <= latent_scale <= 1.0:
        raise ValueError("latent_scale must be between 0.25 and 1.0.")
    if type(max_total_tokens) is not int or max_total_tokens < 0:
        raise ValueError("max_total_tokens must be a non-negative integer.")
    if budget_policy not in BUDGET_POLICIES:
        raise ValueError(f"budget_policy must be one of {BUDGET_POLICIES}.")
    if type(scramble_seed) is not int or scramble_seed < -1:
        raise ValueError("scramble_seed must be -1 or a non-negative integer.")
    if type(scramble_keep) is not int or scramble_keep < 0:
        raise ValueError("scramble_keep must be a non-negative integer.")


def loader_entries(refmods, *, components="all", visual_strength=1.0, audio_strength=1.0,
                   retention=1.0, curve=None, step_curve=None, override_saved_config=False, latent_scale=1.0):
    if refmods is None:
        return
    if not isinstance(refmods, (list, tuple)):
        raise ValueError("Connect the H3_REF_MODS output of Load H3 RefMods or Load H3 RefMod Axis.")
    for i, entry in enumerate(refmods, 1):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"H3_REF_MODS item {i}: expected a (mod, strength) pair.")
        mod, strength = entry
        check_values(strength, 1, f"H3_REF_MODS item {i}")
        eff = float(strength) * float(retention)
        if not eff:
            continue
        if not callable(getattr(mod, "metadata", None)) or not hasattr(mod, "latent"):
            raise ValueError(f"H3_REF_MODS item {i}: expected a MiniMaxH3Mod latent with metadata.")
        yield RefMod(
            mod, eff, 1,
            components=components,
            visual_strength=float(visual_strength),
            audio_strength=float(audio_strength),
            curve=curve,
            step_curve=step_curve,
            override_saved_config=bool(override_saved_config),
            latent_scale=float(latent_scale),
        )


def file_entries(refmod, strength, copies, extra_refmods, *, components="all", visual_strength=1.0,
                 audio_strength=1.0, retention=1.0, curve=None, step_curve=None, override_saved_config=False,
                 latent_scale=1.0):
    try:
        rows = json.loads(extra_refmods or "[]")
    except (TypeError, ValueError) as exc:
        raise ValueError("extra_refmods must be a JSON list of RefMod rows.") from exc
    if not isinstance(rows, list):
        raise ValueError("extra_refmods must be a JSON list of RefMod rows.")
    names = None
    for i, row in enumerate([dict(refmod=refmod, strength=strength, copies=copies), *rows], 1):
        if not isinstance(row, dict) or not isinstance(row.get("refmod"), str):
            raise ValueError(f"RefMod {i}: select a RefMod file.")
        name = row["refmod"]
        weight, count = row.get("strength", 1.0), row.get("copies", 1)
        check_values(weight, count, f"RefMod {i}")
        row_comp = row.get("components", components)
        row_vstr = row.get("visual_strength", visual_strength)
        row_astr = row.get("audio_strength", audio_strength)
        if row_comp not in COMPONENT_OPTIONS:
            raise ValueError(f"RefMod {i}: components must be one of {COMPONENT_OPTIONS}.")
        for field_name, field_val in (("visual_strength", row_vstr), ("audio_strength", row_astr)):
            if type(field_val) not in (float, int) or not math.isfinite(field_val) or not 0 <= field_val <= 1:
                raise ValueError(f"RefMod {i}: {field_name} must be between 0 and 1.")
        eff = float(weight) * float(retention)
        if name == "none" or not eff:
            continue
        if names is None:
            names = {n.replace(chr(92), "/"): n for n in filenames()}
        file = names.get(name.replace(chr(92), "/"))
        if not file:
            raise ValueError(f"RefMod {i}: {name} is missing. Select a file from models/refmods.")
        path = Path(folder_paths.get_full_path_or_raise("refmods", file)).resolve()
        yield RefMod(
            path, eff, count,
            components=row_comp,
            visual_strength=float(row_vstr),
            audio_strength=float(row_astr),
            curve=curve,
            step_curve=step_curve,
            override_saved_config=bool(override_saved_config),
            latent_scale=float(latent_scale),
        )


class TelaRefModOptions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaRefModOptions", "Tela RefMod Options", description=(
            "Select RefMod files and set a strength and copy count for each. "
            "Connect options to Tela Ref2VA Sampler V2, or to Tela Segment Sampler in Ref2VA mode."
        ), inputs=[
            io.Combo.Input("refmod", options=["none", *filenames()], default="none",
                           tooltip="Ref2VA generation, refinement or continuation. Select a file in models/refmods to add a row. Choose none to remove it."),
            io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01,
                           tooltip="0 skips this file. 1 applies full strength."),
            io.Int.Input("copies", default=1, min=1, max=10, step=1,
                         tooltip="Repeat the reference tokens. More copies use more context."),
            io.String.Input("extra_refmods", default="[]", optional=True, socketless=True, dynamic_prompts=False),
            io.Combo.Input("components", options=list(COMPONENT_OPTIONS), default="all", optional=True,
                           tooltip="Filter bundle members: all loads visual+audio, visual skips audio tensors, audio skips visual tensors."),
            io.Float.Input("visual_strength", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                           tooltip="Multiplier for image/video members inside selected RefMods (0 skips visual tensors)."),
            io.Float.Input("audio_strength", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                           tooltip="Multiplier for audio members inside selected RefMods (0 skips audio tensors)."),
            io.Float.Input("retention", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                           tooltip="Master strength multiplier applied across all RefMods on this node."),
            io.Boolean.Input("override_saved_config", default=False, optional=True,
                             tooltip="Ignore saved refmod_config retention/curve metadata inside the RefMod file."),
            io.Combo.Input("curve_direction", options=list(CURVE_DIRECTIONS), default="inherit", optional=True,
                           tooltip="Override per-frame strength curve direction. inherit keeps the curve saved in the RefMod."),
            io.Combo.Input("curve_shape", options=list(CURVE_SHAPES), default="linear", optional=True,
                           tooltip="Per-frame strength curve shape when curve_direction is not inherit."),
            io.Float.Input("curve_value", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                           tooltip="Peak curve strength when curve_direction is not inherit."),
            io.Float.Input("latent_scale", default=1.0, min=0.25, max=1.0, step=0.05, optional=True,
                           tooltip="Downscale visual RefMod latents to cut attention tokens and speed up generation (0.75 cuts ~44% tokens)."),
            io.Int.Input("max_total_tokens", default=0, min=0, max=1048576, step=512, optional=True,
                         tooltip="Total RefMod token cap across all active entries (0 = unlimited)."),
            io.Combo.Input("budget_policy", options=list(BUDGET_POLICIES), default="truncate", optional=True,
                           tooltip="When max_total_tokens is exceeded: truncate trims frames/blocks, error fails fast."),
            io.Int.Input("scramble_seed", default=-1, min=-1, max=2147483647, step=1, optional=True,
                         tooltip="-1 keeps original order. >= 0 deterministically shuffles RefMod blocks to reduce order bias."),
            io.Int.Input("scramble_keep", default=0, min=0, max=256, step=1, optional=True,
                         tooltip="When scramble_seed >= 0, keep only this many shuffled blocks (0 = keep all)."),
            io.Combo.Input("step_curve_direction", options=list(CURVE_DIRECTIONS), default="inherit", optional=True,
                           tooltip="Override per-denoising-step strength curve direction evaluated along the active sampler/scheduler sigma schedule. inherit keeps the step_curve saved in the RefMod."),
            io.Combo.Input("step_curve_shape", options=list(CURVE_SHAPES), default="linear", optional=True,
                           tooltip="Per-step strength curve shape when step_curve_direction is not inherit."),
            io.Float.Input("step_curve_value", default=1.0, min=0.0, max=1.0, step=0.05, optional=True,
                           tooltip="Peak per-step curve strength when step_curve_direction is not inherit."),
            io.Combo.Input("tuning", options=list(TUNING_OPTIONS), default="auto", optional=True,
                           tooltip="auto applies each RefMod as saved and keeps all references within the size of the video itself. custom shows every setting."),
        ], extra_inputs=[io.Custom("H3_REF_MODS").Input("refmods", optional=True,
                         tooltip="Optional Load H3 RefMods or Axis output. Applied before this node's file rows.")])

    @classmethod
    def execute(cls, refmod="none", strength=1.0, copies=1, extra_refmods="[]", options=None, refmods=None,
                components="all", visual_strength=1.0, audio_strength=1.0, retention=1.0,
                override_saved_config=False, curve_direction="inherit", curve_shape="linear",
                curve_value=1.0, latent_scale=1.0, max_total_tokens=0, budget_policy="truncate",
                scramble_seed=-1, scramble_keep=0, step_curve_direction="inherit",
                step_curve_shape="linear", step_curve_value=1.0, tuning="custom"):
        if tuning not in TUNING_OPTIONS:
            raise ValueError(f"tuning must be one of {TUNING_OPTIONS}.")
        if tuning == "auto":
            components, visual_strength, audio_strength, retention = "all", 1.0, 1.0, 1.0
            override_saved_config, curve_direction, step_curve_direction = False, "inherit", "inherit"
            latent_scale, max_total_tokens, scramble_seed = 1.0, 0, -1
        _check_apply_options(
            components, visual_strength, audio_strength, retention,
            curve_direction, curve_shape, curve_value, latent_scale,
            max_total_tokens, budget_policy, scramble_seed, scramble_keep,
            step_curve_direction, step_curve_shape, step_curve_value,
        )
        curve = (curve_direction, curve_shape, float(curve_value)) if curve_direction != "inherit" else None
        step_curve = (
            (step_curve_direction, step_curve_shape, float(step_curve_value))
            if step_curve_direction != "inherit" else None
        )
        common = dict(
            components=components,
            visual_strength=visual_strength,
            audio_strength=audio_strength,
            retention=retention,
            curve=curve,
            step_curve=step_curve,
            override_saved_config=override_saved_config,
            latent_scale=latent_scale,
        )
        settings = dict(options or {})
        entries = (
            *loader_entries(refmods, **common),
            *file_entries(refmod, strength, copies, extra_refmods, **common),
        )
        if entries:
            settings["refmod_entries"] = (*settings.get("refmod_entries", ()), *entries)
        if max_total_tokens > 0:
            settings["refmod_max_tokens"] = int(max_total_tokens)
            settings["refmod_budget_policy"] = budget_policy
        elif entries and tuning == "auto" and not settings.get("refmod_max_tokens"):
            settings["refmod_max_tokens"] = AUTO_TOKENS
        if scramble_seed >= 0:
            settings["refmod_scramble_seed"] = int(scramble_seed)
            settings["refmod_scramble_keep"] = int(scramble_keep)
        if entries:
            from .refmod_replay import format_refmod_hints

            hints = format_refmod_hints(entries)
            if hints:
                return io.NodeOutput(settings, ui=ui.PreviewText(hints))
        return io.NodeOutput(settings)


class LoadedRefMod:
    """In-memory RefMod member matching the MiniMaxH3Mod contract for H3_REF_MODS links."""

    def __init__(self, latent, meta, *, path=None, bundle_index=0, name=""):
        self.latent = latent
        self._meta = dict(meta or {})
        self.path = str(path) if path is not None else None
        self.bundle_index = int(bundle_index)
        self.name = str(name or "")

    def metadata(self):
        return dict(self._meta)


class TelaLoadRefMods(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaLoadRefMods",
            display_name="Tela Load RefMods",
            category="MiniMax H3/Tela",
            description=(
                "Load RefMod files from models/refmods and output an H3_REF_MODS link "
                "for Face Refine, Body Refine, Tela RefMod Options, or any H3_REF_MODS input."
            ),
            inputs=[
                io.Combo.Input(
                    "refmod", options=["none", *filenames()], default="none",
                    tooltip="Select a RefMod file in models/refmods to add a row. Choose none to remove it.",
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip="0 skips this file. 1 applies full strength.",
                ),
                io.Int.Input(
                    "copies", default=1, min=1, max=10, step=1,
                    tooltip="Repeat the loaded reference entries. More copies use more context.",
                ),
                io.String.Input("extra_refmods", default="[]", optional=True, socketless=True, dynamic_prompts=False),
                io.Combo.Input(
                    "components", options=list(COMPONENT_OPTIONS), default="all", optional=True,
                    tooltip="Filter bundle members: all loads visual+audio, visual skips audio, audio skips visual.",
                ),
                io.Float.Input(
                    "visual_strength", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                    tooltip="Multiplier for image/video members inside selected RefMods (0 skips visual tensors).",
                ),
                io.Float.Input(
                    "audio_strength", default=1.0, min=0.0, max=1.0, step=0.01, optional=True,
                    tooltip="Multiplier for audio members inside selected RefMods (0 skips audio tensors).",
                ),
                io.Custom("H3_REF_MODS").Input(
                    "refmods", optional=True,
                    tooltip="Optional upstream H3_REF_MODS link to chain before this node's files.",
                ),
            ],
            outputs=[
                io.Custom("H3_REF_MODS").Output(
                    "refmods",
                    tooltip="Loaded H3_REF_MODS (mod, strength) pairs ready for Face/Body Refine or RefMod Options.",
                ),
            ],
        )

    @classmethod
    def execute(cls, refmod="none", strength=1.0, copies=1, extra_refmods="[]",
                components="all", visual_strength=1.0, audio_strength=1.0, refmods=None):
        _check_apply_options(
            components, visual_strength, audio_strength, 1.0,
            "inherit", "linear", 1.0, 1.0, 0, "truncate", -1, 0,
        )
        items = []
        if refmods is not None:
            if not isinstance(refmods, (list, tuple)):
                raise ValueError("Connect the H3_REF_MODS output of Load H3 RefMods or Tela Load RefMods.")
            for i, pair in enumerate(refmods, 1):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"H3_REF_MODS item {i}: expected a (mod, strength) pair.")
                mod, pair_strength = pair
                check_values(pair_strength, 1, f"H3_REF_MODS item {i}")
                if not callable(getattr(mod, "metadata", None)) or not hasattr(mod, "latent"):
                    raise ValueError(f"H3_REF_MODS item {i}: expected a MiniMaxH3Mod latent with metadata.")
                if pair_strength > 0:
                    items.append((mod, float(pair_strength)))

        from contextlib import closing
        from .refmod_replay import _kind, _members, format_refmod_hints

        entries = list(file_entries(
            refmod, strength, copies, extra_refmods,
            components=components, visual_strength=visual_strength, audio_strength=audio_strength,
        ))
        for entry_idx, entry in enumerate(entries, 1):
            include_visual = entry.components in ("all", "visual") and entry.visual_strength > 0
            include_audio = entry.components in ("all", "audio") and entry.audio_strength > 0
            if not include_visual and not include_audio:
                continue
            try:
                with closing(_members(entry.source, include_visual=include_visual, include_audio=include_audio)) as members:
                    loaded_members = list(members)
            except Exception as exc:
                raise ValueError(f"RefMod {entry_idx} ({entry.source.name}): {exc}") from exc
            for copy_idx in range(entry.copies):
                for mem_idx, (meta, tensor) in enumerate(loaded_members):
                    audio = _kind(meta, tensor.shape) == "audio"
                    eff = float(entry.strength) * (entry.audio_strength if audio else entry.visual_strength)
                    if eff <= 0:
                        continue
                    mod = LoadedRefMod(
                        tensor,
                        meta,
                        path=f"{entry.source}#copy{copy_idx}" if entry.copies > 1 else str(entry.source),
                        bundle_index=mem_idx,
                        name=entry.source.name,
                    )
                    items.append((mod, eff))

        if entries:
            hints = format_refmod_hints(entries)
            if hints:
                return io.NodeOutput(items, ui=ui.PreviewText(hints))
        return io.NodeOutput(items)
