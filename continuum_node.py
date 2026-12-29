"""Long-video directing node for Mie-Tela: multi-chunk continuation, cache/retake, Driving Audio & seam guard."""

from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import pickle
import re
import time
from urllib.parse import quote

import folder_paths
import torch
import torch.nn.functional as F
from comfy_api.latest import io

from .audio_refine import apply_audio_refine
from .backend import H3_FPS
from .nodes import AUDIO_VAE, TelaRuntimeNode
from .refine_request import (
    DEFAULT_AUDIO_RATE, h3_audio_steps, matches_audio_grid, silent_audio, split_latents, video_geometry,
)
from .sampler_node import (
    ATTENTION_MODES, CONDITION_VIDEO_VAE, encode_conditions, load_vae, refine_latent, release_pipeline_refmods,
    run_refine_passes, trim_decoded_audio,
)
from .sampler_v2 import (
    CATEGORY, TelaModel, TelaOptions,
)
from .segment_node import (
    CONTINUATION_MODES, DRIFT_MODES, SEGMENT_SAMPLERS,
    advanced_sampling_inputs, reference_input, sample_segment,
)

logger = logging.getLogger(__name__)

CACHE_MODES = ["keep_existing", "reuse", "retake_single", "retake_cascade", "force_all", "assemble_only"]
DECODE_MODES = ["stitched_video", "per_chunk_blend", "latent_only"]
VIDEO_SEAM_MODES = ["auto_tone", "auto_blend", "off"]
AUDIO_SEAM_MODES = ["auto", "off"]

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HEADER_RE = re.compile(r"^\s*\[(?:chunk|shot)\s*\d*([^\]]*)\]\s*$", re.IGNORECASE)
_KV_RE = re.compile(r"([a-z_]+)\s*=\s*([^\s,\]]+)", re.IGNORECASE)
_SEP_RE = re.compile(r"^\s*---+\s*$")


@dataclass
class ChunkSpec:
    index: int  # 1-based
    prompt: str
    cut: bool = False
    continuation_mode: str | None = None
    seed: int | None = None
    history_frames: int | None = None
    steps: int | None = None
    denoise: float | None = None
    frames: int | None = None
    anchor_reset: bool = False
    first_frame: str | None = None
    last_frame: str | None = None
    clip: str | None = None
    clip_role: str = "cut"
    chunk_id: str = ""
    take_id: str | None = None
    locked: bool = False
    directives: dict = field(default_factory=dict)
    body: str = ""


def snap_h3_frames(seconds: float, fps: int = H3_FPS) -> int:
    raw = max(5, round(float(seconds) * fps))
    return raw + (5 - (raw % 17)) % 17


def _validate_token_id(value: str, label: str = "id") -> str:
    clean = (value or "").strip()
    if not clean or not _RUN_ID_RE.match(clean) or clean in (".", "..") or ".." in clean:
        raise ValueError(f"{label} must be a simple name using letters, digits, '.', '_' or '-'.")
    return clean


def _validate_run_id(run_id: str) -> str:
    return _validate_token_id(run_id, "run_id")


def _cache_dir(run_id: str) -> Path:
    safe_id = _validate_run_id(run_id)
    root = Path(folder_paths.get_output_directory()).resolve()
    target = (root / "tela_continuum" / safe_id).resolve()
    if root not in target.parents:
        raise ValueError("Resolved continuum cache directory escaped ComfyUI output.")
    target.mkdir(parents=True, exist_ok=True)
    return target


_AMBIENT_CONCEPTS = frozenset({"ambience", "sound_fx"})
_SPEECH_HINT_RE = re.compile(
    r'["\u201c\u201d]|\b(says|said|asks|asked|replies|replied|whispers|whispered|shouts|shouted|speaks|speaking|talks|talking|dialogue|singing|sings)\b',
    re.IGNORECASE,
)


def _split_directive_names(raw: str) -> tuple[str, ...]:
    return tuple(part.strip().lower() for part in re.split(r"[|+]", raw) if part.strip())


def _parse_directives(text: str) -> dict:
    parsed = {}
    low = text.lower()
    if re.search(r"\bcut\b", low) and "cut=" not in low:
        parsed["cut"] = True
    if re.search(r"\bsilent\b", low) and "silent=" not in low:
        parsed["dialogue"] = "none"
    if re.search(r"\block\b", low) and "lock=" not in low:
        parsed["locked"] = True
    for key, val in _KV_RE.findall(text):
        k = key.lower()
        v = val.strip().lower()
        if k in ("cut", "anchor_reset"):
            parsed[k] = v in ("1", "true", "yes", "on")
        elif k in ("lock", "locked"):
            parsed["locked"] = v in ("1", "true", "yes", "on")
        elif k == "id":
            parsed["chunk_id"] = _validate_token_id(val.strip(), "chunk_id")
        elif k == "take":
            parsed["take_id"] = _validate_token_id(val.strip(), "take_id")
        elif k in ("mode", "continuation_mode"):
            if v not in CONTINUATION_MODES:
                raise ValueError(f"Unsupported continuation mode directive {val!r}.")
            parsed["continuation_mode"] = v
        elif k in ("seed", "history", "history_frames", "steps", "frames"):
            target_key = "history_frames" if k == "history" else k
            parsed[target_key] = int(val)
        elif k == "denoise":
            parsed["denoise"] = float(val)
        elif k == "seconds":
            parsed["frames"] = snap_h3_frames(float(val))
        elif k in ("voice", "speaker", "speakers"):
            names = _split_directive_names(val)
            parsed["speakers"] = () if (not names or names == ("none",)) else names
        elif k == "mute_audio":
            parsed["mute_audio"] = _split_directive_names(val)
        elif k == "dialogue":
            if v in ("none", "off", "false", "no", "silent"):
                parsed["dialogue"] = "none"
            elif v in ("auto", "on", "true", "yes"):
                parsed["dialogue"] = v
            else:
                raise ValueError(f"Unsupported dialogue directive {val!r}.")
        elif k == "silent":
            if v in ("1", "true", "yes", "on"):
                parsed["dialogue"] = "none"
        elif k in ("first_frame", "last_frame", "clip"):
            parsed[k] = val.strip()
        elif k == "clip_role":
            if v not in ("cut", "continue"):
                raise ValueError(f"Unsupported clip_role directive {val!r}.")
            parsed["clip_role"] = v
    if "history_frames" in parsed:
        h = parsed["history_frames"]
        if h < 5 or (h - 5) % 17:
            raise ValueError(f"Directive history={h} must be on the H3 grid (5, 22, 39, 56, ...).")
    if "frames" in parsed:
        f = parsed["frames"]
        if f < 22 or (f - 5) % 17:
            parsed["frames"] = max(22, f + (5 - (f % 17)) % 17)
    return parsed


def _refmod_entry_meta(entry, meta_cache: dict | None = None) -> dict:
    """Header-only metadata for matching speaker/concept gating without loading tensors."""
    source = getattr(entry, "source", None)
    if source is None:
        return {"name": "", "concepts": set(), "text": "", "has_visual": True, "has_audio": False}
    if isinstance(source, Path):
        if meta_cache is not None and source in meta_cache:
            return meta_cache[source]
        stem = source.stem.lower()
        try:
            from .refmod_replay import file_info
            info = file_info(source)
        except Exception:
            info = {}
        raw_concepts = str(info.get("concept_type") or "")
        concepts = {c.strip().lower() for c in raw_concepts.split(",") if c.strip()}
        desc = str(info.get("description") or "")
        trigger = str(info.get("trigger_phrase") or "")
        if info:
            has_visual = (int(info.get("image", 0)) + int(info.get("video", 0))) > 0
            has_audio = int(info.get("audio", 0)) > 0
        else:
            has_visual = True
            has_audio = True
        result = {
            "name": stem,
            "concepts": concepts,
            "text": f"{source.name} {trigger} {desc}".lower(),
            "has_visual": has_visual,
            "has_audio": has_audio,
        }
        if meta_cache is not None:
            meta_cache[source] = result
        return result
    meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
    if not isinstance(meta, dict):
        meta = {}
    name = str(getattr(source, "name", None) or meta.get("name") or "").lower()
    concept = str(meta.get("concept_type") or getattr(source, "concept_type", "") or "").lower()
    concepts = {concept} if concept and concept != "generic" else set()
    desc = str(meta.get("description") or getattr(source, "description", "") or "")
    trigger = str(meta.get("trigger_phrase") or meta.get("trigger") or "")
    shape = getattr(getattr(source, "latent", None), "shape", ())
    is_audio = str(meta.get("kind") or "").lower() == "audio" or len(shape) == 4
    return {
        "name": name,
        "concepts": concepts,
        "text": f"{name} {trigger} {desc}".lower(),
        "has_visual": not is_audio,
        "has_audio": is_audio,
    }


def _entry_matches_any(meta: dict, tokens: tuple[str, ...]) -> bool:
    haystack = f"{meta['name']} {meta['text']}"
    return any(
        tok and re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", haystack) is not None
        for tok in tokens
    )


def _filter_chunk_refmods(entries, spec: ChunkSpec, meta_cache: dict | None = None) -> tuple[tuple, int]:
    """Gate RefMod audio per chunk to prevent voice bleed and non-dialogue speech hallucinations.

    Ambience and sound_fx RefMods stay active even on silent chunks or when speakers= is set.
    """
    if not entries:
        return (), 0
    directives = spec.directives or {}
    has_speakers = "speakers" in directives
    speakers = directives.get("speakers", ())
    mute_audio = directives.get("mute_audio", ())
    dialogue_mode = directives.get("dialogue")

    speech_text = spec.body if spec.body else (spec.prompt or "")
    no_dialogue = dialogue_mode == "none" or (
        dialogue_mode == "auto" and not _SPEECH_HINT_RE.search(speech_text)
    )
    if not has_speakers and not mute_audio and not no_dialogue:
        return tuple(entries), 0

    kept = []
    muted_count = 0
    for entry in entries:
        meta = _refmod_entry_meta(entry, meta_cache=meta_cache)
        concepts = meta["concepts"]
        is_ambient_only = bool(concepts) and concepts.issubset(_AMBIENT_CONCEPTS)

        should_mute = False
        if not is_ambient_only:
            if no_dialogue:
                should_mute = True
            elif has_speakers:
                should_mute = not (speakers and _entry_matches_any(meta, speakers))
            if not should_mute and mute_audio and _entry_matches_any(meta, mute_audio):
                should_mute = True

        if not should_mute:
            kept.append(entry)
            continue

        comp = getattr(entry, "components", "all")
        cur_audio_str = float(getattr(entry, "audio_strength", 1.0))
        if not meta["has_audio"] or comp == "visual" or cur_audio_str <= 0.0:
            # Visual-only or already audio-muted: keep untouched to avoid redundant materialization.
            kept.append(entry)
            continue

        muted_count += 1
        if comp == "audio" or not meta["has_visual"]:
            continue
        kept.append(replace(entry, audio_strength=0.0))
    return tuple(kept), muted_count


def parse_sequence_prompts(
    sequence_prompt: str,
    *,
    shared_prompt: str = "",
    chunk_count: int = 0,
) -> list[ChunkSpec]:
    """Parse multi-chunk prompts separated by '---' or '[Chunk N ...]' headers."""
    lines = (sequence_prompt or "").splitlines()
    blocks: list[tuple[dict, list[str]]] = []
    cur_directives: dict = {}
    cur_lines: list[str] = []

    def flush():
        body = "\n".join(cur_lines).strip()
        if body or cur_directives:
            blocks.append((dict(cur_directives), [body] if body else []))

    for line in lines:
        if _SEP_RE.match(line):
            flush()
            cur_directives = {}
            cur_lines = []
            continue
        header = _HEADER_RE.match(line)
        if header:
            flush()
            cur_directives = _parse_directives(header.group(1) or "")
            cur_lines = []
            continue
        stripped = line.strip()
        if stripped.startswith("[CUT]") or stripped.startswith("[cut]"):
            cur_directives["cut"] = True
            rest = stripped[5:].strip()
            if rest:
                cur_lines.append(rest)
            continue
        cur_lines.append(line)
    flush()

    if not blocks:
        raise ValueError("Provide at least one prompt in sequence_prompt.")

    if chunk_count > 0:
        if len(blocks) == 1:
            blocks = [(dict(blocks[0][0]), list(blocks[0][1])) for _ in range(chunk_count)]
        elif len(blocks) < chunk_count:
            last = blocks[-1]
            blocks = list(blocks) + [(dict(last[0]), list(last[1])) for _ in range(chunk_count - len(blocks))]
        elif len(blocks) > chunk_count:
            blocks = blocks[:chunk_count]

    prefix = (shared_prompt or "").strip()
    specs = []
    for idx, (directives, body_parts) in enumerate(blocks, start=1):
        body = "\n".join(p for p in body_parts if p).strip()
        full_prompt = f"{prefix}\n{body}".strip() if (prefix and body) else (body or prefix)
        specs.append(ChunkSpec(
            index=idx,
            prompt=full_prompt,
            cut=bool(directives.get("cut", False)),
            continuation_mode=directives.get("continuation_mode"),
            seed=directives.get("seed"),
            history_frames=directives.get("history_frames"),
            steps=directives.get("steps"),
            denoise=directives.get("denoise"),
            frames=directives.get("frames"),
            anchor_reset=bool(directives.get("anchor_reset", False)),
            first_frame=directives.get("first_frame"),
            last_frame=directives.get("last_frame"),
            clip=directives.get("clip"),
            clip_role=directives.get("clip_role", "cut"),
            chunk_id=directives.get("chunk_id") or f"chunk_{idx:03d}",
            take_id=directives.get("take_id"),
            locked=bool(directives.get("locked", False)),
            directives=directives,
            body=body,
        ))
    return specs


def _contract_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _tensor_fingerprint(tensor: torch.Tensor) -> tuple:
    t = tensor.detach().to("cpu").contiguous()
    h = hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
    return (tuple(t.shape), str(t.dtype), h)


def _fingerprint_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return _tensor_fingerprint(value)
    if isinstance(value, dict):
        return sorted((str(k), _fingerprint_value(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(v) for v in value]
    if hasattr(value, "source") and hasattr(value, "strength") and hasattr(value, "copies"):
        src = value.source
        if isinstance(src, Path):
            src_fp = str(src)
        else:
            meta = src.metadata() if callable(getattr(src, "metadata", None)) else {}
            lat = getattr(src, "latent", None)
            lat_fp = _tensor_fingerprint(lat) if isinstance(lat, torch.Tensor) else None
            src_fp = (
                str(getattr(src, "name", "")),
                _fingerprint_value(meta) if isinstance(meta, dict) else str(meta),
                lat_fp,
            )
        return (
            "RefMod",
            src_fp,
            float(value.strength),
            int(value.copies),
            str(getattr(value, "components", "all")),
            float(getattr(value, "visual_strength", 1.0)),
            float(getattr(value, "audio_strength", 1.0)),
            _fingerprint_value(getattr(value, "curve", None)),
            _fingerprint_value(getattr(value, "step_curve", None)),
            bool(getattr(value, "override_saved_config", False)),
            float(getattr(value, "latent_scale", 1.0)),
            int(getattr(value, "max_tokens", 0)),
        )
    if hasattr(value, "sampler_function"):
        fn = getattr(value, "sampler_function", None)
        return (
            type(value).__qualname__,
            getattr(fn, "__qualname__", str(fn)),
            _fingerprint_value(getattr(value, "extra_options", None)),
        )
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _fingerprint_audio(audio: dict | None):
    if not isinstance(audio, dict):
        return None
    wave = audio.get("waveform")
    rate = int(audio.get("sample_rate", 0))
    if not isinstance(wave, torch.Tensor):
        return (rate, None)
    return (rate, _tensor_fingerprint(wave))


def _save_chunk_cache(path: Path, video: torch.Tensor, audio_latent: torch.Tensor,
                      audio: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    data = {
        "video": video.detach().to("cpu").contiguous(),
        "audio_latent": audio_latent.detach().to("cpu").contiguous(),
        "waveform": audio["waveform"].detach().to("cpu").contiguous(),
        "sample_rate": int(audio["sample_rate"]),
        "meta": meta,
    }
    torch.save(data, tmp)
    os.replace(tmp, path)


def _load_chunk_cache(path: Path):
    if not path.is_file():
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as exc:
        logger.warning("Ignoring unreadable continuum cache %s: %s", path, exc)
        return None
    if (not isinstance(data, dict) or "video" not in data or "audio_latent" not in data
            or "waveform" not in data or "sample_rate" not in data):
        return None
    return data


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(tmp, path)


def _chunk_takes_dir(cache_root: Path, chunk_id: str) -> Path:
    safe_cid = _validate_token_id(chunk_id, "chunk_id")
    target = (cache_root / "chunks" / safe_cid).resolve()
    if cache_root.resolve() not in target.parents:
        raise ValueError("Resolved continuum chunk directory escaped run cache.")
    return target


def _take_pt_path(cache_root: Path, chunk_id: str, take_id: str) -> Path:
    safe_tid = _validate_token_id(take_id, "take_id")
    cdir = _chunk_takes_dir(cache_root, chunk_id)
    target = (cdir / f"{safe_tid}.pt").resolve()
    if cdir not in target.parents:
        raise ValueError("Resolved continuum take path escaped chunk directory.")
    return target


def _take_meta_path(cache_root: Path, chunk_id: str, take_id: str) -> Path:
    return _take_pt_path(cache_root, chunk_id, take_id).with_suffix(".json")


def _allocate_take_id(cache_root: Path, chunk_id: str, contract: str) -> tuple[str, int]:
    cdir = _chunk_takes_dir(cache_root, chunk_id)
    cdir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for p in cdir.glob("take_*.pt"):
        m = re.match(r"^take_(\d+)", p.stem)
        if m:
            max_num = max(max_num, int(m.group(1)))
    next_num = max_num + 1
    short = re.sub(r"[^A-Za-z0-9]", "", str(contract or ""))[:8] or "take"
    return f"take_{next_num:04d}_{short}", next_num


def load_manifest(run_id: str) -> dict:
    """Load or reconstruct manifest.json for a continuum run."""
    safe_run = _validate_run_id(run_id)
    cache_root = _cache_dir(safe_run)
    manifest_path = cache_root / "manifest.json"
    manifest = {"version": 1, "run_id": safe_run, "chunks": {}}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("chunks"), dict):
                manifest = loaded
                manifest.setdefault("version", 1)
                manifest["run_id"] = safe_run
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable continuum manifest %s: %s", manifest_path, exc)

    # Reconcile with on-disk take files under chunks/<cid>/*.json so external edits stay visible.
    chunks_root = cache_root / "chunks"
    if chunks_root.is_dir():
        for cdir in sorted(p for p in chunks_root.iterdir() if p.is_dir()):
            cid = cdir.name
            try:
                _validate_token_id(cid, "chunk_id")
            except ValueError:
                continue
            entry = manifest["chunks"].setdefault(cid, {"active_take": None, "takes": []})
            takes_by_id = {}
            for meta_file in sorted(cdir.glob("take_*.json")):
                tid = meta_file.stem
                if not (cdir / f"{tid}.pt").is_file():
                    continue
                try:
                    tmeta = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(tmeta, dict):
                    tmeta["take_id"] = tid
                    tmeta["chunk_id"] = cid
                    if tmeta.get("preview_mp4") and not (cdir / tmeta["preview_mp4"]).is_file():
                        tmeta["preview_mp4"] = None
                    if tmeta.get("filmstrip_jpg") and not (cdir / tmeta["filmstrip_jpg"]).is_file():
                        tmeta["filmstrip_jpg"] = None
                    takes_by_id[tid] = tmeta
            sorted_takes = sorted(
                takes_by_id.values(),
                key=lambda t: (int(t.get("take_number") or 0), float(t.get("created_at") or 0.0), str(t.get("take_id") or "")),
            )
            entry["takes"] = sorted_takes
            if entry.get("active_take") not in takes_by_id:
                entry["active_take"] = sorted_takes[-1]["take_id"] if sorted_takes else None
    return manifest


def _save_manifest(run_id: str, manifest: dict) -> None:
    cache_root = _cache_dir(run_id)
    _write_json_atomic(cache_root / "manifest.json", manifest)


def _record_take_in_manifest(run_id: str, chunk_id: str, take_meta: dict, *, set_active: bool = True) -> dict:
    manifest = load_manifest(run_id)
    entry = manifest["chunks"].setdefault(chunk_id, {"active_take": None, "takes": []})
    tid = take_meta["take_id"]
    takes = [t for t in entry.get("takes", []) if t.get("take_id") != tid]
    takes.append(take_meta)
    takes.sort(key=lambda t: (int(t.get("take_number") or 0), float(t.get("created_at") or 0.0), str(t.get("take_id") or "")))
    entry["takes"] = takes
    if set_active:
        entry["active_take"] = tid
    _save_manifest(run_id, manifest)
    return manifest


def build_timeline_payload(run_id: str) -> dict:
    """Return a JSON-ready manifest with browser asset URLs for previews and filmstrips."""
    safe_run = _validate_run_id(run_id)
    manifest = load_manifest(safe_run)
    out_chunks = {}
    for cid, entry in manifest.get("chunks", {}).items():
        out_takes = []
        for t in entry.get("takes", []):
            item = dict(t)
            mp4 = item.get("preview_mp4")
            strip = item.get("filmstrip_jpg")
            item["preview_url"] = (
                f"/mie/tela/continuum-asset?run_id={quote(safe_run)}&chunk_id={quote(cid)}&file={quote(mp4)}"
                if mp4 else None
            )
            item["filmstrip_url"] = (
                f"/mie/tela/continuum-asset?run_id={quote(safe_run)}&chunk_id={quote(cid)}&file={quote(strip)}"
                if strip else None
            )
            out_takes.append(item)
        out_chunks[cid] = {
            "active_take": entry.get("active_take"),
            "takes": out_takes,
        }
    return {"version": 1, "run_id": safe_run, "chunks": out_chunks}


def select_chunk_take(run_id: str, chunk_id: str, take_id: str) -> dict:
    safe_run = _validate_run_id(run_id)
    safe_cid = _validate_token_id(chunk_id, "chunk_id")
    safe_tid = _validate_token_id(take_id, "take_id")
    cache_root = _cache_dir(safe_run)
    pt_path = _take_pt_path(cache_root, safe_cid, safe_tid)
    if not pt_path.is_file():
        raise FileNotFoundError(f"Take {safe_tid!r} not found for chunk {safe_cid!r}.")
    manifest = load_manifest(safe_run)
    entry = manifest["chunks"].setdefault(safe_cid, {"active_take": None, "takes": []})
    entry["active_take"] = safe_tid
    _save_manifest(safe_run, manifest)
    return build_timeline_payload(safe_run)


def delete_chunk_take(run_id: str, chunk_id: str, take_id: str) -> dict:
    safe_run = _validate_run_id(run_id)
    safe_cid = _validate_token_id(chunk_id, "chunk_id")
    safe_tid = _validate_token_id(take_id, "take_id")
    cache_root = _cache_dir(safe_run)
    cdir = _chunk_takes_dir(cache_root, safe_cid)
    for name in (f"{safe_tid}.pt", f"{safe_tid}.json", f"{safe_tid}.mp4", f"{safe_tid}_strip.jpg"):
        p = (cdir / name).resolve()
        if cdir in p.parents and p.is_file():
            p.unlink(missing_ok=True)
    manifest = load_manifest(safe_run)
    entry = manifest["chunks"].get(safe_cid)
    if entry is not None:
        entry["takes"] = [t for t in entry.get("takes", []) if t.get("take_id") != safe_tid]
        if entry.get("active_take") == safe_tid:
            entry["active_take"] = entry["takes"][-1]["take_id"] if entry["takes"] else None
    _save_manifest(safe_run, manifest)
    return build_timeline_payload(safe_run)


def clear_chunk_active_take(run_id: str, chunk_id: str) -> dict:
    safe_run = _validate_run_id(run_id)
    safe_cid = _validate_token_id(chunk_id, "chunk_id")
    manifest = load_manifest(safe_run)
    entry = manifest["chunks"].setdefault(safe_cid, {"active_take": None, "takes": []})
    entry["active_take"] = None
    _save_manifest(safe_run, manifest)
    return build_timeline_payload(safe_run)


def _write_take_previews(
    take_dir: Path,
    take_id: str,
    frames_rgb: torch.Tensor,
    audio_out: dict | None,
    fps: int = H3_FPS,
) -> tuple[str | None, str | None]:
    """Best-effort filmstrip JPEG + browser-playable MP4 preview for a saved take."""
    import subprocess
    import tempfile
    import wave
    import numpy as np
    from PIL import Image

    if frames_rgb is None or frames_rgb.ndim != 4 or frames_rgb.shape[0] < 1:
        return None, None
    take_dir.mkdir(parents=True, exist_ok=True)
    n_frames, h, w, _ = frames_rgb.shape
    strip_name = f"{take_id}_strip.jpg"
    mp4_name = f"{take_id}.mp4"
    strip_out: str | None = None
    mp4_out: str | None = None

    # 1. Multi-frame filmstrip JPEG (fast PIL, always available).
    try:
        tile_count = min(6, n_frames)
        indices = [round(i * (n_frames - 1) / max(1, tile_count - 1)) for i in range(tile_count)] if tile_count > 1 else [0]
        tile_h = 72
        tile_w = max(24, round(tile_h * w / max(1, h)))
        canvas = Image.new("RGB", (tile_w * tile_count, tile_h))
        for pos, fidx in enumerate(indices):
            arr = (
                frames_rgb[fidx, ..., :3]
                .detach()
                .to("cpu", dtype=torch.float32)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .byte()
                .numpy()
            )
            tile = Image.fromarray(arr, mode="RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(tile, (pos * tile_w, 0))
        tmp_jpg = take_dir / f".{strip_name}.tmp"
        canvas.save(tmp_jpg, format="JPEG", quality=80)
        os.replace(tmp_jpg, take_dir / strip_name)
        strip_out = strip_name
    except Exception as exc:
        logger.warning("Failed to write continuum filmstrip for %s: %s", take_id, exc)

    # 2. Browser-playable H.264/AAC MP4 preview (+faststart for instant Range scrubbing).
    try:
        ffmpeg = _find_ffmpeg()
        raw_bytes = (
            frames_rgb[..., :3]
            .detach()
            .to("cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .byte()
            .contiguous()
            .numpy()
            .tobytes()
        )
        tmp_mp4 = take_dir / f".{mp4_name}.tmp.mp4"
        wav_tmp = None
        try:
            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            ]
            if isinstance(audio_out, dict) and isinstance(audio_out.get("waveform"), torch.Tensor) and audio_out["waveform"].shape[-1] > 0:
                sr = int(audio_out.get("sample_rate", DEFAULT_AUDIO_RATE))
                wave_t = audio_out["waveform"][0].detach().to("cpu", dtype=torch.float32).clamp(-1.0, 1.0)
                pcm = (wave_t.T.contiguous().numpy() * 32767.0).round().astype("<i2")
                with tempfile.NamedTemporaryFile(dir=take_dir, suffix=".wav", delete=False) as wf_tmp:
                    wav_tmp = Path(wf_tmp.name)
                with wave.open(str(wav_tmp), "wb") as wf:
                    wf.setnchannels(int(wave_t.shape[0]))
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
                cmd.extend(["-i", str(wav_tmp)])
            cmd.extend([
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
            ])
            if wav_tmp is not None:
                cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
            cmd.extend(["-movflags", "+faststart", str(tmp_mp4)])
            res = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
            if res.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                os.replace(tmp_mp4, take_dir / mp4_name)
                mp4_out = mp4_name
            else:
                tmp_mp4.unlink(missing_ok=True)
        finally:
            if wav_tmp is not None:
                wav_tmp.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("Failed to write continuum MP4 preview for %s: %s", take_id, exc)

    return mp4_out, strip_out


def _slice_audio_window(audio: dict, start_frame: int, num_frames: int) -> dict:
    rate = int(audio["sample_rate"])
    wave = audio["waveform"]
    start = max(0, round(start_frame * rate / H3_FPS))
    count = max(1, round(num_frames * rate / H3_FPS))
    end = start + count
    if start >= wave.shape[-1]:
        return {"waveform": torch.zeros((wave.shape[0], wave.shape[1], count), dtype=wave.dtype),
                "sample_rate": rate}
    sliced = wave[..., start:min(end, wave.shape[-1])]
    if sliced.shape[-1] < count:
        sliced = F.pad(sliced, (0, count - sliced.shape[-1]))
    return {"waveform": sliced.contiguous(), "sample_rate": rate}


def _match_audio_format(a: dict, b: dict):
    rate_a, rate_b = int(a["sample_rate"]), int(b["sample_rate"])
    wa, wb = a["waveform"].detach().to("cpu", dtype=torch.float32), b["waveform"].detach().to("cpu", dtype=torch.float32)
    if rate_a != rate_b:
        from comfy_extras.nodes_audio import match_audio_sample_rates

        wa, wb, rate_a = match_audio_sample_rates(wa, rate_a, wb, rate_b)
    if wa.shape[1] != wb.shape[1]:
        if min(wa.shape[1], wb.shape[1]) != 1:
            raise ValueError("Audio channel mismatch: one stream must be mono to combine.")
        ch = max(wa.shape[1], wb.shape[1])
        wa, wb = wa.expand(-1, ch, -1), wb.expand(-1, ch, -1)
    return wa, wb, rate_a


def stitch_audio_segments(
    segments: list[dict],
    frame_counts: list[int],
    overlaps: list[int],
    *,
    cuts: list[bool],
    audio_seam: str = "auto",
) -> dict:
    """Concatenate segment audio on the exact 24 fps clock with optional cosine seam smoothing."""
    if not segments:
        return silent_audio(5, DEFAULT_AUDIO_RATE)
    rate = int(segments[0]["sample_rate"])
    out_wave = segments[0]["waveform"].detach().to("cpu", dtype=torch.float32)
    total_frames = frame_counts[0]
    fade_samples = max(1, round(rate * 0.020))  # 20 ms cosine crossfade

    for idx in range(1, len(segments)):
        prev_len = round(total_frames * rate / H3_FPS)
        cur_frames = frame_counts[idx]
        ov = overlaps[idx]
        is_cut = cuts[idx]
        wa, wb, rate = _match_audio_format(
            {"waveform": out_wave, "sample_rate": rate},
            segments[idx],
        )
        # Ensure previous matches exact clock up to prev_len.
        if wa.shape[-1] > prev_len:
            wa = wa[..., :prev_len]
        elif wa.shape[-1] < prev_len:
            wa = F.pad(wa, (0, prev_len - wa.shape[-1]))

        skip = round(ov * rate / H3_FPS)
        new_frames = cur_frames - ov
        need = round((total_frames + new_frames) * rate / H3_FPS) - prev_len
        b_keep = wb[..., skip:skip + need]
        if b_keep.shape[-1] < need:
            b_keep = F.pad(b_keep, (0, need - b_keep.shape[-1]))

        if audio_seam == "auto" and not is_cut and ov > 0:
            # Conservative RMS match clamped to [0.85, 1.15] over a short boundary window.
            gain = 1.0
            win = min(round(rate * 0.080), wa.shape[-1], b_keep.shape[-1])
            if win >= 32:
                rms_a = float(wa[..., -win:].square().mean().sqrt().item())
                rms_b = float(b_keep[..., :win].square().mean().sqrt().item())
                if rms_a > 1e-4 and rms_b > 1e-4:
                    gain = max(0.85, min(1.15, rms_a / rms_b))
                    ramp_len = min(round(rate * 0.250), b_keep.shape[-1])
                    ramp = torch.linspace(gain, 1.0, ramp_len, dtype=b_keep.dtype).view(1, 1, -1)
                    b_keep = b_keep.clone()
                    b_keep[..., :ramp_len] = (b_keep[..., :ramp_len] * ramp).clamp(-1.0, 1.0)
            xfade = min(fade_samples, wa.shape[-1], skip, b_keep.shape[-1])
            if xfade >= 8 and skip >= xfade:
                pre_b = (wb[..., skip - xfade:skip] * gain).clamp(-1.0, 1.0)
                t = torch.linspace(0.0, 1.0, xfade, dtype=wa.dtype)
                alpha = (0.5 - 0.5 * torch.cos(math.pi * t)).view(1, 1, -1)
                wa = wa.clone()
                wa[..., -xfade:] = wa[..., -xfade:] * (1.0 - alpha) + pre_b * alpha

        out_wave = torch.cat((wa, b_keep), dim=-1)
        total_frames += new_frames
    return {"waveform": out_wave.contiguous(), "sample_rate": rate}


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb * rgb.new_tensor((0.2126, 0.7152, 0.0722))).sum(dim=-1)


def _tone_guard_boundary(prev_tail: torch.Tensor, cur_images: torch.Tensor, *,
                         ramp_frames: int = 12) -> tuple[torch.Tensor, str]:
    """Conservative progressive luma/chroma match over the first N frames after a join."""
    if prev_tail.shape[0] < 2 or cur_images.shape[0] < 2:
        return cur_images, "skip(short)"
    count = min(ramp_frames, cur_images.shape[0])
    p = prev_tail[-2:, ..., :3].detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0)
    c = cur_images[:2, ..., :3].detach().to("cpu", dtype=torch.float32).clamp(0.0, 1.0)
    if not (bool(torch.isfinite(p).all()) and bool(torch.isfinite(c).all())):
        return cur_images, "skip(nan)"
    before_mae = float((p[-1] - c[0]).abs().mean().item())
    py = _luma(p)
    cy = _luma(c)
    p_luma = float(py.mean().item())
    c_luma = float(cy.mean().item())
    req_gain = p_luma / max(c_luma, 1e-6)
    if not (0.85 <= req_gain <= 1.15):
        return cur_images, f"skip(gain={req_gain:.3f})"
    gain = max(0.92, min(1.08, req_gain))
    req_bias = (p - py.unsqueeze(-1)).mean(dim=(0, 1, 2)) - (c - cy.unsqueeze(-1)).mean(dim=(0, 1, 2))
    if float(req_bias.abs().max().item()) > 0.08:
        return cur_images, "skip(chroma)"
    bias = req_bias.clamp(-0.025, 0.025)
    out = cur_images.clone()
    luma_w = out.new_tensor((0.2126, 0.7152, 0.0722))
    bias_t = bias.to(device=out.device, dtype=out.dtype).view(1, 1, 1, 3)
    w = (0.5 + 0.5 * torch.cos(torch.arange(count, device=out.device, dtype=out.dtype) * (math.pi / count))).view(count, 1, 1, 1)
    rgb = out[:count, ..., :3]
    y = (rgb * luma_w).sum(dim=-1, keepdim=True)
    chroma = rgb - y
    out[:count, ..., :3] = (y * (1.0 + (gain - 1.0) * w) + chroma + bias_t * w).clamp(0.0, 1.0)
    after_mae = float((p[-1] - out[0, ..., :3].detach().to("cpu", dtype=torch.float32)).abs().mean().item())
    if after_mae > before_mae * 1.01:
        return cur_images, f"reverted(mae {before_mae:.4f}->{after_mae:.4f})"
    return out, f"tone(gain={gain:.3f}, mae {before_mae:.4f}->{after_mae:.4f})"


def _blend_overlap(prev_tail: torch.Tensor, next_overlap: torch.Tensor, blend_frames: int = 2) -> torch.Tensor:
    k = min(blend_frames, prev_tail.shape[0], next_overlap.shape[0])
    if k <= 0:
        return prev_tail
    out = prev_tail.clone()
    for i in range(k):
        alpha = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / (k + 1))
        out[-k + i] = out[-k + i] * (1.0 - alpha) + next_overlap[-k + i].to(out.dtype) * alpha
    return out


def _resolve_input_media(rel_path: str) -> Path:
    raw = (rel_path or "").strip()
    if not raw or raw.startswith(("/", "\\")) or ".." in Path(raw).parts:
        raise ValueError(f"Invalid continuum media path: {rel_path!r}.")
    root = Path(folder_paths.get_input_directory()).resolve()
    target = (root / raw).resolve()
    if root not in target.parents:
        raise ValueError(f"Continuum media path escaped ComfyUI input directory: {rel_path!r}.")
    if not target.is_file():
        raise FileNotFoundError(f"Continuum media file not found: {target}")
    return target


def _media_file_sig(rel_path: str | None):
    if not rel_path:
        return None
    try:
        path = _resolve_input_media(rel_path)
        st = path.stat()
        return (rel_path, st.st_mtime_ns, st.st_size)
    except (OSError, ValueError):
        return (rel_path, None, None)


def _load_image_tensor(rel_path: str) -> torch.Tensor:
    import numpy as np
    from PIL import Image, ImageOps

    path = _resolve_input_media(rel_path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _find_ffmpeg() -> str:
    import shutil
    from .media_tools import media_status

    try:
        status = media_status(Path(__file__).resolve().parent, None)
        ff = status.get("paths", {}).get("ffmpeg")
        if ff and Path(ff).is_file():
            return ff
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg is required to decode dropped video clips. Install it via Tela Check Runtime.")
    return found


def _snap_clip_frames(count: int, min_frames: int = 22) -> int:
    n = max(min_frames, int(count))
    rem = (n - 5) % 17
    return n if rem == 0 else n + (17 - rem)


def _load_video_clip(
    rel_path: str,
    width: int,
    height: int,
    *,
    min_frames: int = 22,
    max_frames: int | None = None,
    tail_only: bool = False,
) -> tuple[torch.Tensor, dict, int]:
    import subprocess
    import numpy as np

    path = _resolve_input_media(rel_path)
    ffmpeg = _find_ffmpeg()
    vf = f"fps={H3_FPS},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    vid_cmd = [
        ffmpeg, "-v", "error", "-i", str(path),
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    vid_res = subprocess.run(vid_cmd, capture_output=True, check=False)
    if vid_res.returncode != 0 or not vid_res.stdout:
        err = vid_res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to decode video clip {rel_path!r}: {err or 'no frames'}")

    frame_bytes = width * height * 3
    n_decoded = len(vid_res.stdout) // frame_bytes
    if n_decoded < 1:
        raise RuntimeError(f"Video clip {rel_path!r} produced 0 frames.")

    raw_frames = np.frombuffer(vid_res.stdout[: n_decoded * frame_bytes], dtype=np.uint8)
    frames_t = torch.from_numpy(raw_frames.reshape(n_decoded, height, width, 3).copy()).to(torch.float32).div_(255.0)

    if tail_only and max_frames is not None and frames_t.shape[0] > max_frames:
        frames_t = frames_t[-max_frames:].contiguous()
    elif max_frames is not None and frames_t.shape[0] > max_frames:
        frames_t = frames_t[:max_frames].contiguous()

    target_frames = _snap_clip_frames(frames_t.shape[0], min_frames=min_frames)
    if frames_t.shape[0] < target_frames:
        pad = frames_t[-1:].expand(target_frames - frames_t.shape[0], -1, -1, -1).clone()
        frames_t = torch.cat((frames_t, pad), dim=0)

    target_samples = round(target_frames * DEFAULT_AUDIO_RATE / H3_FPS)
    aud_cmd = [
        ffmpeg, "-v", "error", "-i", str(path),
        "-vn", "-ar", str(DEFAULT_AUDIO_RATE), "-ac", "2", "-f", "f32le", "pipe:1",
    ]
    aud_res = subprocess.run(aud_cmd, capture_output=True, check=False)
    if aud_res.returncode == 0 and aud_res.stdout:
        n_aud = len(aud_res.stdout) // 8  # stereo float32 = 8 bytes/sample
        if n_aud > 0:
            aud_np = np.frombuffer(aud_res.stdout[: n_aud * 8], dtype=np.float32).reshape(n_aud, 2).copy()
            wave = torch.from_numpy(aud_np.T).unsqueeze(0).contiguous()  # [1, 2, S]
            if tail_only and wave.shape[-1] > target_samples:
                wave = wave[..., -target_samples:].contiguous()
            elif wave.shape[-1] > target_samples:
                wave = wave[..., :target_samples].contiguous()
            elif wave.shape[-1] < target_samples:
                wave = F.pad(wave, (0, target_samples - wave.shape[-1]))
            audio_out = {"sample_rate": DEFAULT_AUDIO_RATE, "waveform": wave}
        else:
            audio_out = silent_audio(target_frames)
    else:
        audio_out = silent_audio(target_frames)

    return frames_t, audio_out, target_frames


def _encode_clip_to_av(frames_t: torch.Tensor, audio_out: dict, model: dict, vae_cache: dict):
    from comfy.nested_tensor import NestedTensor
    from comfy_extras.nodes_audio import VAEEncodeAudio

    video_vae = load_vae(model["video_vae"], CONDITION_VIDEO_VAE, cache=vae_cache)
    video_t = video_vae.encode(frames_t)
    audio_vae = load_vae(model["audio_vae"], AUDIO_VAE, cache=vae_cache)
    audio_lat_t = VAEEncodeAudio.execute(audio_vae, audio_out).args[0]["samples"]
    av_out = {"samples": NestedTensor((video_t, audio_lat_t)), "_mie_tela_pcm": audio_out,
              "_mie_tela_pcm_latent": audio_lat_t.detach().clone()}
    return video_t, audio_lat_t, audio_out, av_out


def _empty_h3_av_latent(width: int, height: int, frames: int):
    from comfy.nested_tensor import NestedTensor

    if width % 16 or height % 16:
        raise ValueError("Width and height must be multiples of 16 (32 recommended for H3).")
    t_video = 2 + 5 * ((frames - 5) // 17)
    t_audio = h3_audio_steps(frames)
    video = torch.zeros((1, 24, t_video, height // 16, width // 16), dtype=torch.float32)
    audio = torch.zeros((1, 32, 2, t_audio), dtype=torch.float32)
    return {"samples": NestedTensor((video, audio))}


def _build_report(rows: list[str], total_frames: int, total_calls: int, cache_hits: int,
                  seam_notes: list[str]) -> str:
    header = (
        f"Tela Continuum Director | chunks={len(rows)} | total_frames={total_frames} "
        f"({total_frames / H3_FPS:.2f}s @ {H3_FPS}fps) | render_calls={total_calls} | cache_hits={cache_hits}"
    )
    parts = [header, *rows]
    if seam_notes:
        parts.append("Seams: " + "; ".join(seam_notes))
    return "\n".join(parts)


class TelaContinuumDirector(TelaRuntimeNode):
    """Multi-chunk H3 video director using Mie-Tela's native segment engine + Continuum features."""

    @classmethod
    def fingerprint_inputs(cls, **inputs):
        cache_mode = inputs.get("cache_mode")
        if cache_mode in ("retake_single", "retake_cascade", "force_all"):
            return float("nan")
        base_key = super().fingerprint_inputs(**inputs)
        run_id = inputs.get("run_id")
        cache_sig = ()
        if isinstance(run_id, str) and run_id.strip():
            try:
                safe_id = _validate_run_id(run_id)
                root = Path(folder_paths.get_output_directory()).resolve()
                target = (root / "tela_continuum" / safe_id).resolve()
                if root in target.parents and target.is_dir():
                    sig_items = []
                    mpath = target / "manifest.json"
                    if mpath.is_file():
                        st = mpath.stat()
                        sig_items.append(("manifest.json", st.st_mtime_ns, st.st_size))
                    chunks_root = target / "chunks"
                    if chunks_root.is_dir():
                        for p in sorted(chunks_root.glob("*/*.pt")):
                            st = p.stat()
                            sig_items.append((str(p.relative_to(target)), st.st_mtime_ns, st.st_size))
                    for p in sorted(target.glob("chunk_*.pt")):
                        st = p.stat()
                        sig_items.append((p.name, st.st_mtime_ns, st.st_size))
                    cache_sig = tuple(sig_items)
            except (OSError, ValueError):
                cache_sig = ()
        return (base_key, cache_sig)

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaContinuumDirector",
            display_name="Tela Continuum Director 🐑",
            category=CATEGORY,
            description=(
                "Direct long H3 videos with per-chunk prompts, hard cuts, RefMods, "
                "disk-cached resume/selective retake, Driving Audio lock, and seam correction."
            ),
            inputs=[
                TelaModel.Input("model"),
                io.Combo.Input("mode", options=["Ref2VA", "FL2VA"], default="Ref2VA"),
                io.String.Input("sequence_prompt", multiline=True,
                                default="[Chunk 1]\nDescribe shot 1.\n---\n[Chunk 2]\nDescribe shot 2.",
                                tooltip="Separate chunks with '---' or '[Chunk N ...]'. Optional directives: "
                                        "cut, silent, mode=video_only|audio_video|audio_only, seed=123, history=39, "
                                        "steps=8, denoise=1.0, seconds=5, frames=124, anchor_reset=true, "
                                        "speaker=alice|bob|none, mute_audio=bob, dialogue=none|auto."),
                io.Int.Input("width", default=544, min=64, max=4096, step=32),
                io.Int.Input("height", default=960, min=64, max=4096, step=32),
                io.Float.Input("chunk_seconds", default=5.0, min=1.0, max=30.0, step=0.25,
                               tooltip="Default duration per chunk, snapped up to H3's 5 + 17k grid."),
                io.Int.Input("chunk_count", default=0, min=0, max=64,
                             tooltip="0 = auto from sequence_prompt blocks. >0 repeats or truncates to N chunks."),
                io.Int.Input("history_frames", default=39, min=5, max=4096, step=17,
                             tooltip="Overlap frames for continued chunks (39 = exact 65 audio ticks)."),
                io.Combo.Input("continuation_mode", options=CONTINUATION_MODES, default="audio_video",
                               tooltip="audio_video continues both picture & sound in one Tela render (v0.5.20+)."),
                io.Combo.Input("sampler", options=SEGMENT_SAMPLERS, default="euler"),
                io.Int.Input("steps", default=8, min=1, max=100),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Int.Input("base_seed", default=42, min=0, max=2**64 - 1,
                             control_after_generate=io.ControlAfterGenerate.fixed),
                io.Combo.Input("drift_control", options=DRIFT_MODES, default="anchor",
                               tooltip="anchor matches new chunk channel stats to the shot's opening latent."),
                io.Float.Input("anchor_strength", default=0.25, min=0.0, max=1.0, step=0.05),
                io.String.Input("run_id", default="refmod_continuum",
                                tooltip="Cache subfolder inside output/tela_continuum/<run_id> for resume & retake."),
                io.Combo.Input("cache_mode", options=CACHE_MODES, default="keep_existing",
                               tooltip="keep_existing preserves every already-rendered clip and only renders missing clips; "
                                       "reuse matches exact contracts; retake_single/cascade save new separate take files."),
                io.Int.Input("retake_chunk", default=1, min=1, max=64,
                             tooltip="1-based chunk index used by retake_single and retake_cascade."),
                io.Combo.Input("decode_mode", options=DECODE_MODES, default="stitched_video",
                               tooltip="stitched_video decodes once; per_chunk_blend enables pixel overlap blending; "
                                       "latent_only skips Video VAE decode."),
                io.Combo.Input("video_seam", options=VIDEO_SEAM_MODES, default="auto_tone"),
                io.Combo.Input("audio_seam", options=AUDIO_SEAM_MODES, default="auto"),
                reference_input(),
                TelaOptions.Input("options", optional=True),
                io.Audio.Input("driving_audio", optional=True,
                               tooltip="Optional master audio track. Slices per chunk and preserves original audio untouched."),
                io.String.Input("shared_prompt", multiline=True, default="", optional=True,
                                tooltip="Optional prefix added cleanly to every chunk prompt."),
                *advanced_sampling_inputs(),
            ],
            outputs=[
                io.Image.Output("images"),
                io.Audio.Output("audio"),
                io.Latent.Output("av_latent"),
                io.Latent.Output("video_latent"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode,
        sequence_prompt,
        width,
        height,
        chunk_seconds,
        chunk_count,
        history_frames,
        continuation_mode,
        sampler,
        steps,
        denoise,
        base_seed,
        drift_control,
        anchor_strength,
        run_id,
        cache_mode,
        retake_chunk,
        decode_mode,
        video_seam,
        audio_seam,
        references=None,
        options=None,
        driving_audio=None,
        shared_prompt="",
        **sampling,
    ):
        from comfy.nested_tensor import NestedTensor

        specs = parse_sequence_prompts(sequence_prompt, shared_prompt=shared_prompt, chunk_count=chunk_count)
        if history_frames < 5 or (history_frames - 5) % 17:
            raise ValueError("history_frames must use the H3 grid (5, 22, 39, 56, ...).")
        if cache_mode not in CACHE_MODES or decode_mode not in DECODE_MODES:
            raise ValueError("Invalid cache_mode or decode_mode.")
        if cache_mode in ("retake_single", "retake_cascade") and not (1 <= retake_chunk <= len(specs)):
            raise ValueError(f"retake_chunk ({retake_chunk}) is out of range for {len(specs)} chunks.")

        default_frames = snap_h3_frames(chunk_seconds)
        cache_root = _cache_dir(run_id)
        manifest = load_manifest(run_id)
        opts = options or {}
        has_driving = driving_audio is not None

        # Base fingerprint fields covering model & global options (excluding per-chunk overrides).
        model_fp = {k: _fingerprint_value(v) for k, v in sorted(model.items())}
        lora_fp = _fingerprint_value(opts.get("lora_stack") or ())
        base_refmods = opts.get("refmod_entries")
        fallback_refmod_fp = _fingerprint_value(opts.get("refmods") or opts.get("extra_refmods") or "")
        sampling_fp = {k: _fingerprint_value(v) for k, v in sorted(sampling.items())}
        ref_fp = sorted(
            (k, tuple(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__)
            for k, v in (references or {}).items()
        )

        chunks_data = []
        frame_counts = []
        overlaps = []
        cuts = []
        rows = []
        seam_notes = []
        pending_previews = []
        total_calls = 0
        cache_hits = 0
        global_start_frame = 0
        prev_av = None
        prev_contract = None
        anchor_av = None
        vae_cache = {}
        refmod_meta_cache = {}

        for spec in specs:
            idx = spec.index
            cid = spec.chunk_id or f"chunk_{idx:03d}"
            has_clip = bool(spec.clip)
            clip_role = spec.clip_role if has_clip else None
            is_clip_cut = has_clip and clip_role == "cut"
            is_clip_cont = has_clip and clip_role == "continue"
            chunk_model_mode = "FL2VA" if (spec.first_frame or spec.last_frame) else mode

            frames = spec.frames or default_frames
            is_cut = True if is_clip_cut else (False if is_clip_cont else ((idx == 1) or spec.cut))
            ov = 0 if is_cut else (spec.history_frames or history_frames)
            if not is_cut and ov >= frames:
                raise ValueError(f"Chunk {idx}: history_frames ({ov}) must be smaller than frames ({frames}).")
            chunk_mode = spec.continuation_mode or continuation_mode
            if is_cut or has_driving:
                # Cut chunks have no previous latent; Driving Audio locks source audio.
                # sample_segment requires video_only in both cases.
                chunk_mode = "video_only"
            chunk_seed = spec.seed if spec.seed is not None else ((base_seed + (idx - 1)) % (2**64))
            chunk_steps = spec.steps if spec.steps is not None else steps
            chunk_denoise = spec.denoise if spec.denoise is not None else denoise
            chunk_drift = "off" if (is_cut or is_clip_cont or chunk_mode == "audio_only") else drift_control
            if is_cut or is_clip_cont or spec.anchor_reset:
                anchor_av = None
            anchor_for_call = anchor_av if chunk_drift in ("anchor", "dynamic_anchor") else None
            if anchor_for_call is not None and not is_cut:
                anc_vid, _ = split_latents(anchor_for_call)
                anc_hist = 2 + 5 * ((ov - 5) // 17)
                if anc_vid.shape[2] <= anc_hist or tuple(anc_vid.shape[-2:]) != (height // 16, width // 16):
                    anchor_for_call = None
            if chunk_drift in ("anchor", "dynamic_anchor") and anchor_for_call is None:
                chunk_drift = "dynamic" if chunk_drift == "dynamic_anchor" else "off"

            if is_cut or is_clip_cont:
                start_frame = global_start_frame
            else:
                start_frame = global_start_frame - ov

            chunk_refmods, muted_audio_count = _filter_chunk_refmods(
                base_refmods, spec, meta_cache=refmod_meta_cache
            )
            chunk_refmod_fp = _fingerprint_value(chunk_refmods) if base_refmods is not None else fallback_refmod_fp
            driving_chunk_fp = (
                _fingerprint_audio(_slice_audio_window(driving_audio, start_frame, frames))
                if has_driving else None
            )

            contract = _contract_hash({
                "prompt": spec.prompt,
                "seed": chunk_seed,
                "width": width,
                "height": height,
                "frames": frames,
                "history_frames": ov,
                "continuation_mode": chunk_mode,
                "cut": is_cut,
                "mode": chunk_model_mode,
                "sampler": sampler,
                "steps": chunk_steps,
                "denoise": chunk_denoise,
                "drift_control": chunk_drift,
                "anchor_strength": anchor_strength if chunk_drift in ("anchor", "dynamic_anchor") else 0.0,
                "model": model_fp,
                "lora": lora_fp,
                "refmod": chunk_refmod_fp,
                "sampling": sampling_fp,
                "references": ref_fp,
                "prev_contract": None if (is_cut or is_clip_cont) else prev_contract,
                "driving_audio": driving_chunk_fp,
                "first_frame": _media_file_sig(spec.first_frame),
                "last_frame": _media_file_sig(spec.last_frame),
                "clip": _media_file_sig(spec.clip),
                "clip_role": clip_role,
            })

            legacy_path = cache_root / f"chunk_{idx:03d}.pt"
            chunk_manifest = manifest.get("chunks", {}).get(cid) or {}
            active_take_id = spec.take_id or chunk_manifest.get("active_take")
            active_pt_path = _take_pt_path(cache_root, cid, active_take_id) if active_take_id else None

            must_run = (
                cache_mode == "force_all"
                or (cache_mode == "retake_single" and idx == retake_chunk)
                or (cache_mode == "retake_cascade" and idx >= retake_chunk)
            )
            cached = None
            loaded_take_id = None
            pinned_hit = False
            if not must_run:
                if spec.take_id:
                    pinned_path = _take_pt_path(cache_root, cid, spec.take_id)
                    cached = _load_chunk_cache(pinned_path)
                    if cached is None:
                        raise FileNotFoundError(
                            f"Chunk {idx} ({cid}): pinned take {spec.take_id!r} not found at {pinned_path}."
                        )
                    loaded_take_id = spec.take_id
                    pinned_hit = True
                elif active_pt_path is not None and active_pt_path.is_file():
                    cached = _load_chunk_cache(active_pt_path)
                    if cached is not None:
                        loaded_take_id = active_take_id
                if cached is None and not spec.take_id and legacy_path.is_file():
                    cached = _load_chunk_cache(legacy_path)

            cached_spatial_ok = (
                cached is not None
                and isinstance(cached.get("video"), torch.Tensor)
                and cached["video"].ndim == 5
                and tuple(cached["video"].shape[-2:]) == (height // 16, width // 16)
            )
            if pinned_hit and not cached_spatial_ok:
                ch_h = int(cached["video"].shape[-2]) * 16
                ch_w = int(cached["video"].shape[-1]) * 16
                raise ValueError(
                    f"Chunk {idx} ({cid}): pinned take {spec.take_id!r} has resolution {ch_w}x{ch_h}, "
                    f"which does not match current {width}x{height}."
                )
            cache_valid = cached is not None and (
                pinned_hit
                or cache_mode == "assemble_only"
                or (cache_mode == "keep_existing" and cached_spatial_ok)
                or (spec.locked and cached_spatial_ok)
                or (cache_mode == "retake_single" and idx != retake_chunk and cached_spatial_ok)
                or (cache_mode == "retake_cascade" and idx < retake_chunk and cached_spatial_ok)
                or (cache_mode == "reuse" and cached_spatial_ok and cached.get("meta", {}).get("contract") == contract)
            )

            if cache_valid:
                video_t = cached["video"]
                audio_lat_t = cached["audio_latent"]
                audio_out = {"waveform": cached["waveform"], "sample_rate": int(cached["sample_rate"])}
                av_out = {"samples": NestedTensor((video_t, audio_lat_t)), "_mie_tela_pcm": audio_out,
                          "_mie_tela_pcm_latent": audio_lat_t.detach().clone()}
                cached_meta = cached.get("meta") if isinstance(cached.get("meta"), dict) else {}
                actual_frames = video_geometry(video_t)[2]
                actual_is_cut = bool(cached_meta.get("cut", is_cut)) if idx > 1 else True
                actual_ov = 0 if actual_is_cut else int(cached_meta.get("history_frames", ov))
                if not actual_is_cut and actual_ov >= actual_frames:
                    actual_ov = 0
                    actual_is_cut = True
                used_contract = cached_meta.get("contract") or contract
                used_seed = cached_meta.get("seed", chunk_seed)
                used_mode = cached_meta.get("continuation_mode", chunk_mode)
                cache_hits += 1
                tag = "TAKE" if pinned_hit else "CACHE"
                take_note = f" take={loaded_take_id}" if loaded_take_id else ""
                rows.append(
                    f"Chunk {idx:02d} [{tag}] frames={actual_frames} ov={actual_ov} "
                    f"cut={actual_is_cut} mode={used_mode} seed={used_seed}{take_note}"
                )
                if loaded_take_id:
                    cdir = _chunk_takes_dir(cache_root, cid)
                    if not ((cdir / f"{loaded_take_id}.mp4").is_file() and (cdir / f"{loaded_take_id}_strip.jpg").is_file()):
                        net_len = actual_frames if actual_is_cut else (actual_frames - actual_ov)
                        pending_previews.append((cid, loaded_take_id, global_start_frame, global_start_frame + net_len, audio_out, actual_ov if not actual_is_cut else 0))
            elif cache_mode == "assemble_only":
                raise FileNotFoundError(
                    f"assemble_only requested, but cached chunk {idx} ({cid}) is missing in {cache_root}."
                )
            elif is_clip_cut:
                clip_frames_t, clip_audio_out, clip_n = _load_video_clip(
                    spec.clip, width, height, min_frames=22, max_frames=spec.frames,
                )
                video_t, audio_lat_t, audio_out, av_out = _encode_clip_to_av(
                    clip_frames_t, clip_audio_out, model, vae_cache,
                )
                actual_frames = clip_n
                actual_ov = 0
                actual_is_cut = True
                used_contract = contract
                take_id, take_num = _allocate_take_id(cache_root, cid, contract)
                meta = {
                    "index": idx,
                    "chunk_id": cid,
                    "take_id": take_id,
                    "take_number": take_num,
                    "created_at": time.time(),
                    "contract": contract,
                    "prompt": spec.prompt,
                    "body": spec.body,
                    "seed": chunk_seed,
                    "frames": clip_n,
                    "net_frames": clip_n,
                    "history_frames": 0,
                    "cut": True,
                    "continuation_mode": "clip_cut",
                    "width": width,
                    "height": height,
                    "clip": spec.clip,
                    "clip_role": "cut",
                    "preview_mp4": None,
                    "filmstrip_jpg": None,
                }
                _save_chunk_cache(_take_pt_path(cache_root, cid, take_id), video_t, audio_lat_t, audio_out, meta)
                _write_json_atomic(_take_meta_path(cache_root, cid, take_id), meta)
                manifest = _record_take_in_manifest(run_id, cid, meta, set_active=True)
                pending_previews.append((cid, take_id, global_start_frame, global_start_frame + clip_n, audio_out, 0))
                rows.append(
                    f"Chunk {idx:02d} [CLIP CUT] frames={clip_n} ov=0 cut=True clip={spec.clip} take={take_id}"
                )
            else:
                chunk_refs = dict(references or {})
                if spec.first_frame:
                    chunk_refs["reference_image"] = _load_image_tensor(spec.first_frame)
                if spec.last_frame:
                    chunk_refs["last_frame"] = _load_image_tensor(spec.last_frame)
                if has_driving:
                    chunk_refs["source_audio"] = _slice_audio_window(driving_audio, start_frame, frames)
                chunk_opts = dict(opts)
                if base_refmods is not None:
                    if chunk_refmods:
                        chunk_opts["refmod_entries"] = chunk_refmods
                    else:
                        chunk_opts.pop("refmod_entries", None)
                canvas = _empty_h3_av_latent(width, height, frames)
                if is_clip_cont:
                    clip_frames_t, clip_audio_out, _ = _load_video_clip(
                        spec.clip, width, height, min_frames=ov, max_frames=ov, tail_only=True,
                    )
                    _, _, _, prev_for_call = _encode_clip_to_av(
                        clip_frames_t, clip_audio_out, model, vae_cache,
                    )
                else:
                    prev_for_call = None if is_cut else prev_av

                vid_res, audio_out, av_out, calls = sample_segment(
                    model=model,
                    mode=chunk_model_mode,
                    prompt=spec.prompt,
                    samples=canvas,
                    start_from="empty latent",
                    sampler=sampler,
                    steps=chunk_steps,
                    denoise=chunk_denoise,
                    seed=chunk_seed,
                    references=chunk_refs,
                    options=chunk_opts,
                    previous=prev_for_call,
                    history_frames=ov,
                    continuation_mode=chunk_mode,
                    drift_control=chunk_drift,
                    anchor_latent=anchor_for_call,
                    anchor_strength=anchor_strength,
                    **sampling,
                )
                video_t, audio_lat_t = split_latents(av_out)
                total_calls += calls
                actual_frames = frames
                actual_ov = 0 if is_clip_cont else ov
                actual_is_cut = True if is_clip_cont else is_cut
                net_len = actual_frames if actual_is_cut else (actual_frames - actual_ov)
                used_contract = contract
                take_id, take_num = _allocate_take_id(cache_root, cid, contract)
                meta = {
                    "index": idx,
                    "chunk_id": cid,
                    "take_id": take_id,
                    "take_number": take_num,
                    "created_at": time.time(),
                    "contract": contract,
                    "prompt": spec.prompt,
                    "body": spec.body,
                    "seed": chunk_seed,
                    "frames": frames,
                    "net_frames": net_len,
                    "history_frames": actual_ov,
                    "cut": actual_is_cut,
                    "continuation_mode": chunk_mode,
                    "width": width,
                    "height": height,
                    "first_frame": spec.first_frame,
                    "last_frame": spec.last_frame,
                    "clip": spec.clip,
                    "clip_role": clip_role,
                    "preview_mp4": None,
                    "filmstrip_jpg": None,
                }
                _save_chunk_cache(_take_pt_path(cache_root, cid, take_id), video_t, audio_lat_t, audio_out, meta)
                _write_json_atomic(_take_meta_path(cache_root, cid, take_id), meta)
                manifest = _record_take_in_manifest(run_id, cid, meta, set_active=True)
                pending_previews.append((cid, take_id, global_start_frame, global_start_frame + net_len, audio_out, actual_ov if not actual_is_cut else 0))
                muted_note = f" muted_audio={muted_audio_count}" if muted_audio_count else ""
                media_note = f" clip_cont={spec.clip}" if is_clip_cont else ""
                rows.append(
                    f"Chunk {idx:02d} [RENDER x{calls}] frames={frames} ov={ov} cut={actual_is_cut} "
                    f"mode={chunk_mode} seed={chunk_seed} take={take_id}{muted_note}{media_note}"
                )

            chunks_data.append((video_t, audio_lat_t, audio_out))
            frame_counts.append(actual_frames)
            overlaps.append(actual_ov)
            cuts.append(actual_is_cut)
            prev_av = av_out
            prev_contract = used_contract
            if anchor_av is None:
                anchor_av = av_out
            global_start_frame = (
                global_start_frame + actual_frames
                if actual_is_cut
                else global_start_frame + (actual_frames - actual_ov)
            )

        # Group chunks into continuous shots split at hard cuts so every shot's stitched latent
        # stays on H3's exact 2+5k temporal grid (5+17k pixel frames) for Video VAE & face refine.
        stitched_v_parts = []
        stitched_a_parts = []
        shots = []
        running_frames = 0
        for i, (vt, at, _) in enumerate(chunks_data):
            if i == 0 or cuts[i] or overlaps[i] == 0:
                stitched_v_parts.append(vt)
                stitched_a_parts.append(at)
                shots.append({
                    "v_parts": [vt],
                    "a_parts": [at],
                    "frames": frame_counts[i],
                    "joins": [],
                    "prompt": specs[i].prompt,
                    "seed": specs[i].seed if specs[i].seed is not None else ((base_seed + i) % (2**64)),
                })
                running_frames += frame_counts[i]
            else:
                ov = overlaps[i]
                v_skip = 2 + 5 * ((ov - 5) // 17)
                a_skip = h3_audio_steps(ov)
                vt_new = vt[:, :, v_skip:]
                at_new = at[..., a_skip:]
                stitched_v_parts.append(vt_new)
                stitched_a_parts.append(at_new)
                shot = shots[-1]
                shot["joins"].append((shot["frames"], i + 1))
                shot["v_parts"].append(vt_new)
                shot["a_parts"].append(at_new)
                shot["frames"] += frame_counts[i] - ov
                running_frames += frame_counts[i] - ov

        for shot in shots:
            shot["video_latent"] = torch.cat(shot["v_parts"], dim=2)
            shot["audio_latent"] = torch.cat(shot["a_parts"], dim=-1)
            shot["v_parts"].clear()
            shot["a_parts"].clear()
        stitched_video = shots[0]["video_latent"] if len(shots) == 1 else torch.cat(stitched_v_parts, dim=2)
        stitched_audio_lat = shots[0]["audio_latent"] if len(shots) == 1 else torch.cat(stitched_a_parts, dim=-1)
        stitched_v_parts.clear()
        stitched_a_parts.clear()
        prev_av = None
        anchor_av = None
        video_latent_out = {"samples": stitched_video}
        av_latent_out = {"samples": NestedTensor((stitched_video, stitched_audio_lat))}

        # Audio assembly: preserve Driving Audio untouched, or stitch generated audio with optional seam guard.
        if has_driving:
            final_audio = _slice_audio_window(driving_audio, 0, running_frames)
            seam_notes.append("audio=driving_locked")
        else:
            final_audio = stitch_audio_segments(
                [c[2] for c in chunks_data], frame_counts, overlaps,
                cuts=cuts, audio_seam=audio_seam,
            )
            final_audio = trim_decoded_audio(final_audio, running_frames)

        # Release per-chunk latents/audio early when single-pass shot decoding doesn't need them.
        if decode_mode != "per_chunk_blend":
            chunks_data.clear()

        # Video decode + optional seam guard.
        try:
            if decode_mode == "latent_only":
                images_out = torch.zeros((1, height, width, 3), dtype=torch.float32)
                seam_notes.append("video=latent_only")
            elif decode_mode == "per_chunk_blend":
                vae = load_vae(model["video_vae"], CONDITION_VIDEO_VAE, cache=vae_cache)
                frame_parts = []
                for i in range(len(chunks_data)):
                    vt = chunks_data[i][0]
                    chunks_data[i] = None
                    decoded = vae.decode(vt)
                    del vt
                    if decoded.ndim == 5:
                        decoded = decoded.flatten(0, 1)
                    if i == 0:
                        frame_parts.append(decoded)
                    elif cuts[i] or overlaps[i] == 0:
                        frame_parts.append(decoded)
                        seam_notes.append(f"c{i+1}:cut")
                    else:
                        ov = overlaps[i]
                        new_part = decoded[ov:]
                        if video_seam in ("auto_tone", "auto_blend"):
                            new_part, note = _tone_guard_boundary(frame_parts[-1], new_part)
                            seam_notes.append(f"c{i+1}:{note}")
                        if video_seam == "auto_blend":
                            frame_parts[-1] = _blend_overlap(frame_parts[-1], decoded[:ov], blend_frames=2)
                        frame_parts.append(new_part.clone())
                        del decoded
                chunks_data.clear()
                images_out = frame_parts[0] if len(frame_parts) == 1 else torch.cat(frame_parts, dim=0)
                frame_parts.clear()
            else:
                vae = load_vae(model["video_vae"], CONDITION_VIDEO_VAE, cache=vae_cache)
                decoded_shots = []
                for s_idx, shot in enumerate(shots):
                    shot_imgs = vae.decode(shot["video_latent"])
                    if shot_imgs.ndim == 5:
                        shot_imgs = shot_imgs.flatten(0, 1)
                    if video_seam in ("auto_tone", "auto_blend"):
                        for boundary, c_num in shot["joins"]:
                            if boundary <= 2 or boundary >= shot_imgs.shape[0] - 2:
                                continue
                            patched, note = _tone_guard_boundary(shot_imgs[:boundary], shot_imgs[boundary:])
                            if note.startswith("tone("):
                                shot_imgs = torch.cat((shot_imgs[:boundary], patched), dim=0)
                            seam_notes.append(f"c{c_num}:{note}")
                    if s_idx > 0:
                        seam_notes.append(f"shot{s_idx+1}:cut")
                    decoded_shots.append(shot_imgs)
                images_out = decoded_shots[0] if len(decoded_shots) == 1 else torch.cat(decoded_shots, dim=0)
                decoded_shots.clear()

            # Optional final-pass audio refinement per continuous shot (before body/face refine so face refine sees clean audio).
            audio_cfg = opts.get("audio_refine")
            if audio_cfg and audio_cfg.get("enabled"):
                if has_driving:
                    logger.info("[Mie-Tela] Continuum: skipping audio_refine because Driving Audio is active.")
                else:
                    refined_shot_audios = []
                    any_video_changed = False
                    for shot in shots:
                        s_vid, s_aud_lat, s_aud, s_vchg = apply_audio_refine(
                            shot["video_latent"], shot["audio_latent"],
                            config=audio_cfg, model_type=mode, prompt=shot["prompt"],
                            checkpoint=model["checkpoint"], loras=opts.get("lora_stack") or (),
                            seed=shot["seed"], vram_budget=opts.get("vram_budget", "auto"),
                            video_shift=float(sampling.get("video_shift", 12.0)),
                            audio_shift=float(sampling.get("audio_shift", 3.0)),
                            spark=ATTENTION_MODES.get(opts.get("attention_mode", "default")),
                            residency_policy=opts.get("residency_policy", "Automatic"),
                            host_options=opts.get("host_options"),
                            text_encoder=model["text_encoder"],
                            video_vae=model["video_vae"],
                            audio_vae=model["audio_vae"],
                            vae_cache=vae_cache,
                            encode_conditions_fn=encode_conditions,
                            load_vae_fn=load_vae,
                            refine_latent_fn=refine_latent,
                            trim_fn=trim_decoded_audio,
                            attention_modes=ATTENTION_MODES,
                            refmod_entries=opts.get("refmod_entries") or opts.get("refmods") or (),
                            plato_key=model.get("plato_key"),
                        )
                        shot["audio_latent"] = s_aud_lat
                        if s_vchg:
                            shot["video_latent"] = s_vid
                            any_video_changed = True
                        refined_shot_audios.append(s_aud)
                    rate = refined_shot_audios[0]["sample_rate"]
                    cat_wave = (
                        refined_shot_audios[0]["waveform"]
                        if len(refined_shot_audios) == 1
                        else torch.cat([a["waveform"] for a in refined_shot_audios], dim=-1)
                    )
                    final_audio = trim_decoded_audio({"waveform": cat_wave.contiguous(), "sample_rate": rate}, running_frames)
                    stitched_audio_lat = (
                        shots[0]["audio_latent"]
                        if len(shots) == 1
                        else torch.cat([s["audio_latent"] for s in shots], dim=-1)
                    )
                    if any_video_changed:
                        stitched_video = (
                            shots[0]["video_latent"]
                            if len(shots) == 1
                            else torch.cat([s["video_latent"] for s in shots], dim=2)
                        )
                        video_latent_out = {"samples": stitched_video}
                        if decode_mode != "latent_only":
                            vae = load_vae(model["video_vae"], CONDITION_VIDEO_VAE, cache=vae_cache)
                            dec = []
                            for s in shots:
                                d = vae.decode(s["video_latent"])
                                dec.append(d.flatten(0, 1) if d.ndim == 5 else d)
                            images_out = dec[0] if len(dec) == 1 else torch.cat(dec, dim=0)
                    av_latent_out = {"samples": NestedTensor((stitched_video, stitched_audio_lat))}
                    seam_notes.append("audio_refine=on")

            # Optional final-pass body and face refine from the settings chain.
            # Refine per continuous shot so every shot stays on H3's 5+17k grid and uses its own prompt & audio latent.
            refine_passes = [c for c in (opts.get("body_refine"), opts.get("face_refine")) if c and c.get("enabled")]
            if refine_passes and decode_mode != "latent_only":
                pipeline_refmods = release_pipeline_refmods(
                    refine_passes, opts.get("refmod_entries") or opts.get("refmods") or ())
                shot_slices = []
                offset = 0
                for shot in shots:
                    s_len = shot["frames"]
                    shot_slices.append(images_out[offset:offset + s_len].clone() if len(shots) > 1 else images_out)
                    offset += s_len
                del images_out
                refined_shots = []
                for shot, s_imgs in zip(shots, shot_slices):
                    s_imgs = run_refine_passes(
                        s_imgs, shot["audio_latent"], refine_passes,
                        model_type=mode, prompt=shot["prompt"],
                        checkpoint=model["checkpoint"], loras=opts.get("lora_stack") or (),
                        sampler=sampler, seed=shot["seed"],
                        vram_budget=opts.get("vram_budget", "auto"),
                        video_shift=float(sampling.get("video_shift", 12.0)),
                        audio_shift=float(sampling.get("audio_shift", 3.0)),
                        spark=ATTENTION_MODES.get(opts.get("attention_mode", "default")),
                        residency_policy=opts.get("residency_policy", "Automatic"),
                        host_options=opts.get("host_options"),
                        text_encoder=model["text_encoder"],
                        video_vae=model["video_vae"],
                        audio_vae=model["audio_vae"],
                        vae_cache=vae_cache,
                        encode_conditions_fn=encode_conditions,
                        load_vae_fn=load_vae,
                        refine_latent_fn=refine_latent,
                        condition_video_vae=CONDITION_VIDEO_VAE,
                        pipeline_refmods=pipeline_refmods,
                        plato_key=model.get("plato_key"),
                    )
                    refined_shots.append(s_imgs)
                shot_slices.clear()
                images_out = refined_shots[0] if len(refined_shots) == 1 else torch.cat(refined_shots, dim=0)
                refined_shots.clear()
                seam_notes.append("+".join("body" if c.get("region") == "body" else "face" for c in refine_passes) + "_refine=on")
            # Generate best-effort per-take filmstrip JPEG + playable MP4 preview for the NLE timeline UI.
            if decode_mode != "latent_only" and pending_previews and images_out.ndim == 4:
                for p_cid, p_tid, p_start, p_end, p_audio, p_ov in pending_previews:
                    if p_start >= images_out.shape[0]:
                        continue
                    slice_imgs = images_out[p_start:min(p_end, images_out.shape[0])]
                    net_count = int(slice_imgs.shape[0])
                    if net_count < 1:
                        continue
                    if has_driving:
                        aud_slice = _slice_audio_window(driving_audio, p_start, net_count)
                    elif isinstance(p_audio, dict) and isinstance(p_audio.get("waveform"), torch.Tensor):
                        aud_slice = _slice_audio_window(p_audio, p_ov, net_count)
                    else:
                        aud_slice = None
                    cdir = _chunk_takes_dir(cache_root, p_cid)
                    mp4_name, strip_name = _write_take_previews(cdir, p_tid, slice_imgs, aud_slice)
                    if mp4_name or strip_name:
                        mpath = _take_meta_path(cache_root, p_cid, p_tid)
                        if mpath.is_file():
                            try:
                                tmeta = json.loads(mpath.read_text(encoding="utf-8"))
                            except (OSError, ValueError):
                                tmeta = {"chunk_id": p_cid, "take_id": p_tid}
                            if mp4_name:
                                tmeta["preview_mp4"] = mp4_name
                            if strip_name:
                                tmeta["filmstrip_jpg"] = strip_name
                            _write_json_atomic(mpath, tmeta)
                            _record_take_in_manifest(run_id, p_cid, tmeta, set_active=False)
        finally:
            vae_cache.clear()
            chunks_data.clear()

        report = _build_report(rows, running_frames, total_calls, cache_hits, seam_notes)
        logger.info("%s", report)
        return io.NodeOutput(
            images_out, final_audio, av_latent_out, video_latent_out, report,
            ui={"continuum": [build_timeline_payload(run_id)]},
        )
