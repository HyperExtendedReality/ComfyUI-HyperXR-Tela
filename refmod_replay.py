"""Build H3 reference blocks for replay, where Tela reads an already packed request."""

from collections import OrderedDict
from contextlib import closing
import json
import math
import os
from pathlib import Path
import random
import threading

import torch
import torch.nn.functional as F

from . import native_accel

_RETENTION = {"fully_preserved": 1., "partially_preserved": .7, "attribute_transfer": .4, "weak_reference": .15}
_LEGACY = {"flat": ("constant", "linear", 1), "fade_in": ("concept_at_end", "linear", 1),
           "fade_out": ("concept_at_start", "linear", 1), "bump": ("concept_at_end", "bump", 1),
           "dip": ("constant", "dip", 1)}
_GPU_NUMEL_THRESHOLD = 262_144
_CACHE_MAX_ENTRIES = 12
_CACHE_MAX_BYTES = 96 * 1024 * 1024
_CACHE_LOCK = threading.Lock()
_FILE_CACHE: "OrderedDict[tuple, tuple[int, list[tuple[dict, torch.Tensor]]]]" = OrderedDict()
_FILE_CACHE_BYTES = 0


def _file_stamp(path: Path):
    st = path.stat()
    sidecar = path.with_suffix(".json")
    try:
        sc = sidecar.stat()
        sc_stamp = (sc.st_size, sc.st_mtime_ns)
    except OSError:
        sc_stamp = None
    return (os.path.normcase(os.path.abspath(str(path))), st.st_size, st.st_mtime_ns, sc_stamp)


def clear_cache():
    global _FILE_CACHE_BYTES
    with _CACHE_LOCK:
        _FILE_CACHE.clear()
        _FILE_CACHE_BYTES = 0


def _cache_get(key):
    with _CACHE_LOCK:
        item = _FILE_CACHE.get(key)
        if item is not None:
            _FILE_CACHE.move_to_end(key)
            return item[1]
    return None


def _cache_put(key, members):
    global _FILE_CACHE_BYTES
    nbytes = sum(t.element_size() * t.nelement() for _, t in members)
    if nbytes > _CACHE_MAX_BYTES:
        return
    with _CACHE_LOCK:
        old = _FILE_CACHE.pop(key, None)
        if old is not None:
            _FILE_CACHE_BYTES -= old[0]
        while _FILE_CACHE and (len(_FILE_CACHE) >= _CACHE_MAX_ENTRIES or _FILE_CACHE_BYTES + nbytes > _CACHE_MAX_BYTES):
            _, (evicted_bytes, _) = _FILE_CACHE.popitem(last=False)
            _FILE_CACHE_BYTES -= evicted_bytes
        _FILE_CACHE[key] = (nbytes, members)
        _FILE_CACHE_BYTES += nbytes


def _member_keys(source, f):
    header = f.metadata() or {}
    raw = header.get("refmod_meta", header.get("audio_refmod_meta"))
    if raw is None:
        sidecar = source.with_suffix(".json")
        if not sidecar.is_file():
            raise ValueError("missing RefMod metadata")
        raw = sidecar.read_text("utf8")
    meta = json.loads(raw)
    if not isinstance(meta, dict):
        raise ValueError("invalid RefMod metadata")
    if meta.get("kind") == "bundle":
        members = meta.get("members")
        if meta.get("_format_version") != 5 or not isinstance(members, list) or not 1 <= len(members) <= 256:
            raise ValueError("expected a v5 RefMod bundle with 1..256 members")
        for i, member in enumerate(members):
            yield member, f"ref_{i}"
    else:
        yield meta, "latent"


def _kind(meta, shape):
    kind = meta.get("kind")
    if kind not in ("image", "video", "audio"):
        kind = "audio" if len(shape) == 4 else "image" if len(shape) == 5 and shape[2] == 1 else "video"
    return kind


def _member_tokens(shape, kind):
    if kind == "audio":
        return 2 * int(shape[-1])
    return int(shape[2]) * (int(shape[3]) // 2) * (int(shape[4]) // 2)


def member_tokens(shape):
    return _member_tokens(shape, "audio" if len(shape) == 4 else "visual")


def file_info(source):
    """Inspect only the header. Returns counts, token estimate, size, and metadata without loading tensors."""
    from safetensors import safe_open
    path = Path(source)
    counts = dict(image=0, audio=0, video=0)
    visual_tokens = 0
    audio_tokens = 0
    concepts = []
    descriptions = []
    triggers = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for meta, key in _member_keys(path, f):
            if not isinstance(meta, dict):
                raise ValueError("invalid RefMod member")
            shape = f.get_slice(key).get_shape()
            if len(shape) not in (4, 5):
                raise ValueError("invalid RefMod shape")
            kind = _kind(meta, shape)
            counts[kind] += 1
            tok = _member_tokens(shape, kind)
            if kind == "audio":
                audio_tokens += tok
            else:
                visual_tokens += tok
            c = meta.get("concept_type")
            if isinstance(c, str) and c and c != "generic" and c not in concepts:
                concepts.append(c)
            d = meta.get("description")
            if isinstance(d, str) and d.strip() and d.strip() not in descriptions:
                descriptions.append(d.strip())
            t = meta.get("trigger_phrase") or meta.get("trigger")
            if isinstance(t, str) and t.strip() and t.strip() not in triggers:
                triggers.append(t.strip())
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    return {
        **counts,
        "tokens": visual_tokens + audio_tokens,
        "visual_tokens": visual_tokens,
        "audio_tokens": audio_tokens,
        "size_mb": size_mb,
        "concept_type": ", ".join(concepts),
        "description": "; ".join(descriptions),
        "trigger_phrase": ", ".join(triggers),
    }


def format_refmod_hints(entries) -> str:
    """Format each RefMod entry's name, concept type, and description/trigger phrase for prompt reference."""
    lines = []
    for index, entry in enumerate(entries or (), 1):
        source = getattr(entry, "source", None)
        if source is None:
            continue
        if isinstance(source, Path):
            name = source.name
            try:
                info = file_info(source)
            except Exception:
                info = {}
            concept = str(info.get("concept_type") or "").strip()
            desc = str(info.get("description") or "").strip()
            trigger = str(info.get("trigger_phrase") or "").strip()
        else:
            meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
            if not isinstance(meta, dict):
                meta = {}
            name = str(getattr(source, "name", None) or meta.get("name") or f"RefMod {index}").strip()
            concept = str(meta.get("concept_type") or getattr(source, "concept_type", "") or "").strip()
            if concept == "generic":
                concept = ""
            desc = str(meta.get("description") or getattr(source, "description", "") or "").strip()
            trigger = str(meta.get("trigger_phrase") or meta.get("trigger") or "").strip()
        details = []
        if concept:
            details.append(f"concept={concept}")
        if isinstance(source, Path) and info.get("audio", 0) > 0:
            comp = getattr(entry, "components", "all")
            a_str = float(getattr(entry, "audio_strength", 1.0))
            if comp == "visual" or a_str <= 0:
                details.append("audio=OFF (components=visual)")
            else:
                details.append(f"audio=ON ({info['audio_tokens']} tok)")
        if trigger:
            details.append(f"trigger: {trigger}")
        if desc and desc != trigger:
            details.append(desc)
        lines.append(f"{name}: {' | '.join(details)}" if details else f"{name}: (no trigger phrase / description)")
    return "\n".join(lines)


def file_counts(source):
    """Inspect only the header. Do not materialize or transform any reference tensors."""
    info = file_info(source)
    return {k: info[k] for k in ("image", "audio", "video")}


CLOSE_UP_TAG = "face close-up"
BODY_POSE_TAG = "body pose"
BODY_DETAIL_TAG = "body detail"

# Pose and anatomy synonym groups so natural prompts match user tags like "turned around, back side" or "feet".
_TAG_SYNONYM_GROUPS = (
    frozenset(("back", "behind", "rear", "backside", "back side", "turned around", "turn around",
               "turns around", "turning around", "facing away", "facing back", "from behind",
               "walks away", "walking away", "over shoulder", "over her shoulder", "over his shoulder",
               "spine", "lower back", "butt", "buttocks", "glutes", "ass", "bent over", "doggy", "back view")),
    frozenset(("feet", "foot", "barefoot", "bare feet", "toe", "toes", "sole", "soles",
               "heel", "heels", "ankle", "ankles", "pedicure", "footjob")),
    frozenset(("hand", "hands", "finger", "fingers", "palm", "palms", "nail", "nails",
               "fingernail", "fingernails", "wrist", "wrists", "forearm", "holding")),
    frozenset(("leg", "legs", "thigh", "thighs", "knee", "knees", "calf", "calves", "lower body")),
    frozenset(("profile", "side", "side view", "sideways", "left side", "right side",
               "left profile", "right profile", "three quarter", "3/4")),
    frozenset(("front", "facing camera", "looking at camera", "portrait", "headshot",
               "face", "eyes", "lips", "mouth", "smile", "smiling", "laughing", "close-up", "closeup")),
    frozenset(("sitting", "seated", "kneeling", "crouching", "squatting", "all fours", "on knees")),
    frozenset(("lying", "lying down", "laying", "reclining", "on bed", "on back", "on stomach")),
    frozenset(("standing", "full body", "upright")),
    frozenset(("chest", "breast", "breasts", "cleavage", "nipple", "nipples", "torso", "stomach", "belly", "waist", "hips")),
    frozenset(("pussy", "vulva", "vagina", "crotch", "pelvis", "anus", "anal", "anatomy", "detail")),
    frozenset(("tattoo", "tattoos", "scar", "piercing", "freckles", "mole", "birthmark")),
    frozenset(("hair", "braid", "ponytail", "wet hair", "hairstyle")),
)
_TAG_STOPWORDS = frozenset((
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "around",
    "is", "are", "her", "his", "she", "he", "woman", "man", "person", "image", "photo",
    "view", "shot", "pose", "body", "auto", "generic",
))
_AUTO_ONLY_TAGS = frozenset((CLOSE_UP_TAG, BODY_POSE_TAG, BODY_DETAIL_TAG))
_SYSTEM_TAG_PREFIXES = ("masked (", "pose:", "compressed ", "separate ref ", "merged ")


def _norm_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    cleaned = "".join(ch.lower() if (ch.isalnum() or ch in (" ", "-", "/")) else " " for ch in text)
    return " ".join(cleaned.replace("-", " ").split())


def _text_groups(norm_text: str, words: set[str]) -> set[int]:
    matched = set()
    padded = f" {norm_text} "
    for gi, group in enumerate(_TAG_SYNONYM_GROUPS):
        for term in group:
            if " " in term:
                if f" {term} " in padded:
                    matched.add(gi)
                    break
            elif term in words:
                matched.add(gi)
                break
    return matched


def _semantic_tags(meta) -> list[tuple[str, bool]]:
    """Return non-system, non-auto semantic tags as (tag, is_user) pairs."""
    if not isinstance(meta, dict):
        return []
    raw_user = meta.get("user_tags") or ()
    raw_all = meta.get("tags") or ()
    user_set = {str(t).strip().casefold() for t in raw_user if isinstance(t, str) and t.strip()}
    scored_tags = []
    seen = set()
    for t in (*raw_user, *raw_all):
        if not isinstance(t, str):
            continue
        clean = t.strip()
        low = clean.casefold()
        if not clean or low in seen or low == "motion_only" or any(low.startswith(p) for p in _SYSTEM_TAG_PREFIXES):
            continue
        if low in _AUTO_ONLY_TAGS:
            continue
        seen.add(low)
        scored_tags.append((clean, low in user_set or not raw_user))
    return scored_tags


def has_conditional_tags(meta) -> bool:
    """True if a visual RefMod member has explicit pose/anatomy tags that gate inclusion on prompt match."""
    if not isinstance(meta, dict) or meta.get("kind") == "audio":
        return False
    return bool(_semantic_tags(meta))


def prompt_tag_score(meta, prompt: str) -> float:
    """Score how strongly a RefMod member's user/auto tags match a generation prompt (0.0 = no match)."""
    if not prompt or not isinstance(meta, dict):
        return 0.0
    p_norm = _norm_text(prompt)
    if not p_norm:
        return 0.0
    p_padded = f" {p_norm} "
    p_words = {w for w in p_norm.split() if len(w) >= 2 and w not in _TAG_STOPWORDS}
    p_groups = _text_groups(p_norm, p_words)

    scored_tags = _semantic_tags(meta)
    if not scored_tags:
        return 0.0

    score = 0.0
    matched_groups = set()
    for tag, is_user in scored_tags:
        t_norm = _norm_text(tag)
        if not t_norm:
            continue
        weight = 1.5 if is_user else 1.0
        if f" {t_norm} " in p_padded:
            score += 6.0 * weight
            continue
        t_words = {w for w in t_norm.split() if len(w) >= 2 and w not in _TAG_STOPWORDS}
        overlap = t_words & p_words
        if overlap:
            score += 2.5 * len(overlap) * weight
        t_groups = _text_groups(t_norm, t_words)
        g_hit = (t_groups & p_groups) - matched_groups
        if g_hit:
            matched_groups.update(g_hit)
            score += 2.0 * len(g_hit) * weight
    return score


def has_prompt_tag_match(source, prompt: str) -> bool:
    """Header-only check: True if a multi-member RefMod file has tagged views that match or can be pruned for prompt."""
    if not prompt or not isinstance(source, Path):
        return False
    from safetensors import safe_open
    try:
        with safe_open(str(source), framework="pt", device="cpu") as f:
            metas = [m for m, _ in _member_keys(source, f)]
    except Exception:
        return False
    if len(metas) <= 1:
        return False
    return any(has_conditional_tags(m) or prompt_tag_score(m, prompt) > 0.0 for m in metas)


def _filter_members_by_prompt(members, prompt: str):
    """Drop conditionally-tagged visual members whose tags do not match `prompt` to save tokens.

    Untagged members, auto-role anchors (e.g. face close-up), and audio members are always kept.
    If every visual member is conditionally tagged and none match, keep one fallback visual anchor.
    """
    items = list(members)
    if not prompt or len(items) <= 1:
        return items
    has_any_conditional = any(has_conditional_tags(m[0]) for m in items)
    if not has_any_conditional:
        return items

    kept = []
    visual_total = 0
    visual_kept = 0
    face_kept = False
    first_visual = None
    first_face = None
    for item in items:
        meta = item[0]
        is_audio = isinstance(meta, dict) and meta.get("kind") == "audio"
        if is_audio:
            kept.append(item)
            continue
        visual_total += 1
        is_face = _member_role(meta) == "face"
        if first_visual is None:
            first_visual = item
        if first_face is None and is_face:
            first_face = item
        if not has_conditional_tags(meta) or prompt_tag_score(meta, prompt) > 0.0:
            kept.append(item)
            visual_kept += 1
            if is_face:
                face_kept = True

    if first_face is not None and not face_kept:
        kept.insert(0, first_face)
        visual_kept += 1
    elif visual_total > 0 and visual_kept == 0 and first_visual is not None:
        kept.insert(0, first_visual)
    return kept


def compute_pose_signature(img_hwc: torch.Tensor) -> list[float]:
    """Compute a compact 36-float L2-normalized pose/silhouette/orientation signature from RGB [H,W,3] in 0..1.

    Uses foreground gradient occupancy (4x4), quadrant 4-orientation Sobel histograms (2x2x4), and
    aspect/spatial balance ratios (4) so matching poses, limbs, and anatomy close-ups align regardless
    of background color or lighting.
    """
    if img_hwc.ndim == 4:
        img = img_hwc[0]
    else:
        img = img_hwc
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < 4 or w < 4:
        return [0.0] * 36
    rgb = img[..., :3].detach().to("cpu", dtype=torch.float32)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Resize to a fixed 64x64 analysis grid so descriptors compare cleanly across aspect ratios.
    g = F.interpolate(luma.unsqueeze(0).unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
    # Sobel horizontal/vertical gradients capture silhouette & limb orientation without background hue bias.
    gx = (
        (g[:-2, 2:] + 2.0 * g[1:-1, 2:] + g[2:, 2:])
        - (g[:-2, :-2] + 2.0 * g[1:-1, :-2] + g[2:, :-2])
    )
    gy = (
        (g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:])
        - (g[:-2, :-2] + 2.0 * g[:-2, 1:-1] + g[:-2, 2:])
    )
    mag = (gx * gx + gy * gy + 1e-8).sqrt()
    mag_mean = float(mag.mean()) + 1e-6
    norm_mag = mag / mag_mean

    # 1) 4x4 spatial silhouette/edge occupancy (16 floats).
    occ = F.adaptive_avg_pool2d(norm_mag.unsqueeze(0).unsqueeze(0), (4, 4)).flatten()

    # 2) 2x2 quadrants x 4 edge orientations (0 deg, 45 deg, 90 deg, 135 deg) = 16 floats.
    ang = torch.atan2(gy, gx) % math.pi  # [0, pi)
    b0 = ((ang < math.pi / 8) | (ang >= 7 * math.pi / 8)).float() * norm_mag
    b1 = ((ang >= math.pi / 8) & (ang < 3 * math.pi / 8)).float() * norm_mag
    b2 = ((ang >= 3 * math.pi / 8) & (ang < 5 * math.pi / 8)).float() * norm_mag
    b3 = ((ang >= 5 * math.pi / 8) & (ang < 7 * math.pi / 8)).float() * norm_mag
    ori = F.adaptive_avg_pool2d(torch.stack([b0, b1, b2, b3], dim=0).unsqueeze(0), (2, 2)).flatten()

    # 3) Geometry & spatial mass distribution (4 floats).
    aspect_feat = max(-1.5, min(1.5, math.log(float(h) / float(max(1, w)))))
    top_mass = float(norm_mag[:31, :].mean() - norm_mag[31:, :].mean())
    lr_mass = float(norm_mag[:, :31].mean() - norm_mag[:, 31:].mean())
    center_mass = float(norm_mag[15:47, 15:47].mean() - norm_mag.mean())
    geom = torch.tensor([aspect_feat, top_mass, lr_mass, center_mass], dtype=torch.float32)

    vec = torch.cat([occ, ori, geom], dim=0)
    norm = float(vec.norm())
    if norm > 1e-6:
        vec = vec / norm
    return [round(float(v), 4) for v in vec.tolist()]


def pose_similarity(sig_a, sig_b) -> float:
    """Cosine similarity in [-1, 1] between two 36-float pose signatures, or 0.0 if missing."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(sig_a, sig_b))
    na = math.sqrt(sum(float(a) * float(a) for a in sig_a))
    nb = math.sqrt(sum(float(b) * float(b) for b in sig_b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _member_role(meta) -> str:
    tags = meta.get("tags") or () if isinstance(meta, dict) else ()
    if CLOSE_UP_TAG in tags:
        return "face"
    if BODY_DETAIL_TAG in tags:
        return "body_detail"
    if BODY_POSE_TAG in tags:
        return "body_pose"
    return "general"


def _order_members(members, *, prefer: str = "face", target_pose_sig=None, prompt: str = "", max_members: int = 0):
    """Order RefMod members by prompt-tag match, target region (face vs body), and pose/anatomy similarity."""
    items = list(members)
    if len(items) <= 1:
        return items
    scores = [prompt_tag_score(m[0], prompt) for m in items] if prompt else [0.0] * len(items)
    any_tag_match = any(s > 0.0 for s in scores)

    if prefer == "body":
        # Prioritize prompt-matched + pose-matching body poses & body/anatomy close-ups, reserving 1 face anchor.
        indexed = list(enumerate(items))
        faces = [(i, m) for i, m in indexed if _member_role(m[0]) == "face"]
        non_faces = [(i, m) for i, m in indexed if _member_role(m[0]) != "face"]
        if non_faces:
            def _body_key(pair):
                idx, member = pair
                meta = member[0]
                role = _member_role(meta)
                tag_s = scores[idx]
                role_pri = 0 if (tag_s > 0.0 or role in ("body_pose", "body_detail")) else 1
                sim = pose_similarity(meta.get("pose_sig"), target_pose_sig) if target_pose_sig else 0.0
                return (role_pri, -tag_s, -sim)
            non_faces.sort(key=_body_key)
            faces.sort(key=lambda pair: (-scores[pair[0]], -(pose_similarity(pair[1][0].get("pose_sig"), target_pose_sig) if target_pose_sig else 0.0)))
            nf_items = [m for _, m in non_faces]
            f_items = [m for _, m in faces]
            if f_items and (max_members == 0 or max_members >= 3):
                keep_body = max_members - 1 if max_members >= 3 else len(nf_items)
                return nf_items[:keep_body] + f_items[:1] + nf_items[keep_body:] + f_items[1:]
            return nf_items + f_items

    if any_tag_match:
        # Keep primary face anchor first (if any), then prompt-tag matched views, then remaining face/body views.
        indexed = list(enumerate(items))
        faces = [(i, m) for i, m in indexed if _member_role(m[0]) == "face"]
        matched = [(i, m) for i, m in indexed if scores[i] > 0.0]
        matched.sort(key=lambda pair: (-scores[pair[0]], pair[0]))
        chosen = []
        used = set()
        # Keep the top frontal face anchor #1 unless max_members == 1 and a non-face tag matched strongly.
        if faces and max_members != 1:
            top_face = max(faces, key=lambda pair: (scores[pair[0]], -pair[0]))
            chosen.append(top_face[1])
            used.add(top_face[0])
        for i, m in matched:
            if i not in used:
                chosen.append(m)
                used.add(i)
        for i, m in faces:
            if i not in used:
                chosen.append(m)
                used.add(i)
        for i, m in indexed:
            if i not in used:
                chosen.append(m)
                used.add(i)
        return chosen

    # Default ("face"): face close-ups first, optionally ranked by pose/angle match.
    def _face_key(member):
        meta = member[0]
        is_cu = _member_role(meta) == "face"
        sim = pose_similarity(meta.get("pose_sig"), target_pose_sig) if target_pose_sig else 0.0
        return (0 if is_cu else 1, -sim)
    return sorted(items, key=_face_key)


def _close_ups_first(members):
    """Under a member limit, face close-ups carry more identity than full views."""
    return _order_members(members, prefer="face")


def _entry_is_closeup(entry) -> bool:
    source = getattr(entry, "source", None)
    if source is None or isinstance(source, Path):
        return False
    meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
    return isinstance(meta, dict) and "face close-up" in (meta.get("tags") or ())


def group_entries_by_source(entries) -> list[list]:
    """Group expanded H3_REF_MODS bundle members back into one logical person/bundle per source file.

    File-backed Path entries and standalone in-memory entries without a shared bundle path stay
    separate. Within each multi-member group, face close-ups are placed first so block limits
    preserve identity detail and identity matching decodes only one thumbnail per person.
    """
    groups: list[list] = []
    by_bundle: dict[str, list] = {}
    for entry in entries or ():
        source = getattr(entry, "source", None)
        if isinstance(source, Path):
            groups.append([entry])
            continue
        bundle_path = getattr(source, "path", None)
        bundle_idx = getattr(source, "bundle_index", None)
        if isinstance(bundle_path, str) and bundle_path.strip() and bundle_idx is not None:
            key = os.path.normcase(os.path.abspath(bundle_path))
            bucket = by_bundle.get(key)
            if bucket is None:
                bucket = []
                by_bundle[key] = bucket
                groups.append(bucket)
            bucket.append(entry)
        else:
            groups.append([entry])
    return [
        sorted(group, key=lambda e: not _entry_is_closeup(e)) if len(group) > 1 else group
        for group in groups
    ]


def _members(source, *, include_visual=True, include_audio=True, cache=True, max_members: int = 0,
             prefer: str = "face", target_pose_sig=None, prompt: str = ""):
    if not isinstance(source, Path):
        # The external loader has already selected members and expanded copies.
        meta = source.metadata()
        kind = _kind(meta, source.latent.shape)
        if kind == "audio" and not include_audio:
            return
        if kind != "audio" and not include_visual:
            return
        yield meta, source.latent
        return

    should_order = bool(max_members) or prefer != "face" or target_pose_sig is not None or bool(prompt)
    cache_key = _file_stamp(source) if cache else None
    cached = _cache_get(cache_key) if cache_key is not None else None
    if cached is not None:
        yielded = 0
        filtered = _filter_members_by_prompt(cached, prompt) if prompt else cached
        ordered = (
            _order_members(filtered, prefer=prefer, target_pose_sig=target_pose_sig, prompt=prompt, max_members=max_members)
            if should_order else filtered
        )
        for meta, tensor in ordered:
            kind = _kind(meta, tensor.shape)
            if kind == "audio" and not include_audio:
                continue
            if kind != "audio" and not include_visual:
                continue
            yield meta, tensor
            yielded += 1
            if max_members and yielded >= max_members:
                break
        return

    from safetensors import safe_open
    cache_full = cache and include_visual and include_audio and not should_order
    if cache_full:
        loaded = []
        with safe_open(str(source), framework="pt", device="cpu") as f:
            for meta, key in _member_keys(source, f):
                # Clone so safetensors mmap closes immediately (allows in-place Windows overwrites).
                loaded.append((meta, f.get_tensor(key).clone()))
        _cache_put(cache_key, loaded)
        for meta, tensor in loaded:
            yield meta, tensor
        return

    # Stream one member at a time to minimize peak system RAM on large bundles.
    # Callers wrap iteration in contextlib.closing() so the Windows mmap closes deterministically on early break.
    yielded = 0
    with safe_open(str(source), framework="pt", device="cpu") as f:
        keys = list(_member_keys(source, f))
        filtered_keys = _filter_members_by_prompt(keys, prompt) if prompt else keys
        ordered_keys = (
            _order_members(filtered_keys, prefer=prefer, target_pose_sig=target_pose_sig, prompt=prompt, max_members=max_members)
            if should_order else filtered_keys
        )
        for meta, key in ordered_keys:
            kind = _kind(meta, f.get_slice(key).get_shape())
            if kind == "audio" and not include_audio:
                continue
            if kind != "audio" and not include_visual:
                continue
            yield meta, f.get_tensor(key).clone()
            yielded += 1
            if max_members and yielded >= max_members:
                break


def _curve(spec):
    if isinstance(spec, str):
        return _LEGACY.get(spec.lower())
    if not isinstance(spec, (list, tuple)) or len(spec) != 3:
        return None
    direction, shape, value = spec
    if not isinstance(direction, str) or not isinstance(shape, str) or type(value) not in (int, float) or not math.isfinite(value):
        return None
    direction = {"increase": "concept_at_end", "decrease": "concept_at_start"}.get(direction.lower(), direction.lower())
    if direction not in ("constant", "concept_at_start", "concept_at_middle", "concept_at_end", "concept_at_ends"):
        return None
    if shape.lower() not in ("linear", "ease", "sigmoid", "tanh", "quadratic", "cubic", "exponential",
                              "stair", "elastic", "bump", "dip"):
        return None
    return direction, shape.lower(), max(0., min(1., value))


def _frame_weights(curve, t):
    direction, shape, amount = curve
    x = torch.linspace(0., 1., t, dtype=torch.float64)
    if shape == "linear":
        y = torch.ones_like(x) if direction == "constant" else x
    elif shape == "ease":
        y = x.square() * (3 - 2*x)
    elif shape == "sigmoid":
        y = torch.sigmoid(12 * (x - .5))
    elif shape == "tanh":
        y = (torch.tanh(8 * (x - .5)) + 1) / 2
    elif shape == "quadratic":
        y = x.square()
    elif shape == "cubic":
        y = x.pow(3)
    elif shape == "exponential":
        y = x.exp2() - 1
    elif shape == "stair":
        y = (x * 4).floor().clamp_max(3) / 3
    elif shape == "elastic":
        y = (-10*x).exp2() * torch.sin((10*x - .75) * (2*math.pi/3)) + 1
        y[0], y[-1] = 0., 1.
    elif shape == "bump":
        y = 1 - (2*x - 1).abs()
    else:
        y = (2*x - 1).abs()
    if direction == "concept_at_start":
        y = 1 - y
    elif direction == "concept_at_middle":
        y = 1 - (2*y - 1).abs()
    elif direction == "concept_at_ends":
        y = (2*y - 1).abs()
    return (amount * y).clamp(0, 1).float()


def _parse_config(config):
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            return {}
    return config if isinstance(config, dict) else {}


def _resolve_step_curve(config, *, step_curve_override=None, override_saved_config=False):
    if step_curve_override is not None:
        return _curve(step_curve_override)
    if override_saved_config:
        return None
    return _curve(_parse_config(config).get("step_curve"))


def _ease_scalar(shape: str, x: float) -> float:
    if shape == "linear":
        return x
    if shape == "ease":
        return x * x * (3.0 - 2.0 * x)
    if shape == "sigmoid":
        return 1.0 / (1.0 + math.exp(-12.0 * (x - 0.5)))
    if shape == "tanh":
        return 0.5 * (math.tanh(8.0 * (x - 0.5)) + 1.0)
    if shape == "quadratic":
        return x * x
    if shape == "cubic":
        return x * x * x
    if shape == "exponential":
        return (2.0 ** x) - 1.0
    if shape == "stair":
        return min(1.0, math.floor(x * 4.0) / 3.0)
    if shape == "elastic":
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        return (2.0 ** (-10.0 * x)) * math.sin((10.0 * x - 0.75) * (2.0 * math.pi / 3.0)) + 1.0
    if shape == "bump":
        return 1.0 - abs(2.0 * x - 1.0)
    return abs(2.0 * x - 1.0)


def curve_value_at(curve, x: float) -> float:
    """Evaluate a normalized curve tuple at progress x in [0, 1]."""
    resolved = _curve(curve)
    if resolved is None:
        return 1.0
    direction, shape, amount = resolved
    x = max(0.0, min(1.0, float(x)))
    if direction == "constant":
        if shape == "linear":
            return amount
        return max(0.0, min(1.0, amount * _ease_scalar(shape, x)))
    y = _ease_scalar(shape, x)
    if direction == "concept_at_start":
        y = 1.0 - y
    elif direction == "concept_at_middle":
        y = 1.0 - abs(2.0 * y - 1.0)
    elif direction == "concept_at_ends":
        y = abs(2.0 * y - 1.0)
    return max(0.0, min(1.0, amount * y))


def is_dynamic_step_curve(curve) -> bool:
    """True when a step_curve varies across denoising steps."""
    resolved = _curve(curve)
    return resolved is not None and not (resolved[0] == "constant" and resolved[1] == "linear")


def schedule_step_weights(curve, sigmas) -> list[float]:
    """Evaluate a step_curve at each denoising step along the active sampler/scheduler sigma schedule."""
    resolved = _curve(curve)
    n_steps = max(0, int(sigmas.numel()) - 1) if isinstance(sigmas, torch.Tensor) else max(0, len(sigmas) - 1)
    if n_steps == 0:
        return []
    if resolved is None:
        return [1.0] * n_steps
    vals = sigmas.detach().to("cpu", dtype=torch.float64).tolist() if isinstance(sigmas, torch.Tensor) else [float(s) for s in sigmas]
    start = max(vals[0], 1e-8)
    return [curve_value_at(resolved, 1.0 - max(0.0, min(1.0, vals[j] / start))) for j in range(n_steps)]


def effective_step_curve_weight(curve, sigmas) -> float:
    """Sigma-interval-weighted mean of a step_curve over the active sampler/scheduler schedule."""
    resolved = _curve(curve)
    if resolved is None:
        return 1.0
    vals = sigmas.detach().to("cpu", dtype=torch.float64).tolist() if isinstance(sigmas, torch.Tensor) else [float(s) for s in sigmas]
    if len(vals) < 2:
        return curve_value_at(resolved, 0.0)
    start = max(vals[0], 1e-8)
    weights = schedule_step_weights(resolved, vals)
    num = 0.0
    denom = 0.0
    for j, w in enumerate(weights):
        ds = max(0.0, vals[j] - vals[j + 1])
        num += ds * w
        denom += ds
    return max(0.0, min(1.0, num / denom)) if denom > 1e-12 else weights[0]


def weaken_tensor(latent: torch.Tensor, strength, audio: bool) -> torch.Tensor:
    """Blend a float32 CPU latent toward its on-manifold downsampled copy with minimal peak allocations."""
    if isinstance(strength, (int, float)) and strength >= 1.0:
        return latent
    t = latent.shape[-1 if audio else 2]
    if audio:
        small = F.adaptive_avg_pool1d(latent.flatten(1, 2), max(1, t // 8))
        blurred = F.interpolate(small, size=t, mode="linear", align_corners=False)
    else:
        h, w = latent.shape[-2:]
        flat = latent.flatten(1, 2)
        small = F.adaptive_avg_pool2d(flat, (max(1, h // 8), max(1, w // 8)))
        blurred = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    blurred_r = blurred.reshape_as(latent)
    if isinstance(strength, (int, float)):
        native = native_accel.weaken_blend(latent.contiguous(), blurred_r.contiguous(), float(strength))
        if native is not None:
            return native
        return blurred_r.lerp_(latent, float(strength))
    return blurred_r.lerp_(latent, strength)


def _weaken(latent, strength, config, audio, *, curve_override=None, override_saved_config=False):
    # Match Tela refmod::weaken: retention and frame curves blend toward a
    # downsampled reference, not toward black. Each copy is augmented later.
    config = _parse_config(config)
    if not override_saved_config:
        retention = config.get("retention")
        if isinstance(retention, str):
            retention = _RETENTION.get(retention.lower())
        if type(retention) in (int, float) and math.isfinite(retention):
            strength *= max(0., min(1., retention))
    curve = _curve(curve_override) if curve_override is not None else (
        None if override_saved_config else _curve(config.get("curve"))
    )
    t = latent.shape[-1 if audio else 2]
    if curve and t == 1:
        strength = strength * curve[2] if curve[0] == "constant" else min(strength, curve[2])
    if strength <= 0:
        return None
    if curve and t > 1:
        strength = strength * _frame_weights(curve, t).view((1, 1, 1, t) if audio else (1, 1, t, 1, 1))
    elif strength >= 1:
        return latent
    return weaken_tensor(latent, strength, audio)


def _downscale_visual(latent: torch.Tensor, scale: float) -> torch.Tensor:
    """Downscale a visual RefMod latent [1, 24, T, H, W] to even H/W to cut attention tokens."""
    if scale >= 1.0:
        return latent
    t, h, w = latent.shape[2:]
    nh = max(2, int(round(h * scale / 2.0)) * 2)
    nw = max(2, int(round(w * scale / 2.0)) * 2)
    if nh >= h and nw >= w:
        return latent
    flat = latent.flatten(1, 2)
    resized = F.interpolate(flat, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    return resized.reshape(1, latent.shape[1], t, nh, nw)


def _needs_weaken(strength, config, audio, t, *, curve_override=None, override_saved_config=False):
    cfg = _parse_config(config)
    eff = strength
    if not override_saved_config:
        retention = cfg.get("retention")
        if isinstance(retention, str):
            retention = _RETENTION.get(retention.lower())
        if type(retention) in (int, float) and math.isfinite(retention):
            eff *= max(0., min(1., retention))
    curve = _curve(curve_override) if curve_override is not None else (
        None if override_saved_config else _curve(cfg.get("curve"))
    )
    if curve and t == 1:
        eff = eff * curve[2] if curve[0] == "constant" else min(eff, curve[2])
    return eff <= 0 or eff < 1.0 or (curve is not None and t > 1)


def _block(meta, data, strength, *, latent_scale: float = 1.0, curve_override=None,
           step_curve_override=None, override_saved_config: bool = False, compact_dtype: bool = False):
    if not isinstance(meta, dict) or not isinstance(data, torch.Tensor) or not data.is_floating_point():
        raise ValueError("expected RefMod metadata and a floating point latent")
    kind = _kind(meta, data.shape)
    audio = kind == "audio"
    if audio:
        if data.ndim != 4 or data.shape[:3] != (1, 32, 2) or data.shape[-1] < 1:
            raise ValueError("expected audio [1,32,2,T]")
        t = data.shape[-1]
    else:
        if data.ndim != 5 or data.shape[:2] != (1, 24) or min(data.shape) < 1 or any(n % 2 for n in data.shape[-2:]):
            raise ValueError("expected visual [1,24,T,H,W] with positive dimensions and even H/W")
        t, h, w = data.shape[2:]
        if kind == "image" and t != 1:
            raise ValueError("image RefMod requires T=1")
    step_curve = _resolve_step_curve(
        meta.get("refmod_config"),
        step_curve_override=step_curve_override,
        override_saved_config=override_saved_config,
    )
    will_weaken = _needs_weaken(
        strength, meta.get("refmod_config"), audio, t,
        curve_override=curve_override, override_saved_config=override_saved_config,
    )
    will_scale = (not audio) and latent_scale < 1.0
    if not will_weaken and not will_scale and compact_dtype and not audio and data.dtype in (torch.float16, torch.bfloat16):
        # Fast path: avoid doubling host RAM with an unnecessary float32 round-trip.
        latent = data.detach().to("cpu")
    else:
        tensor = data.detach()
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
            tensor = tensor.to("cpu", torch.float32)
        latent = _weaken(tensor, strength, meta.get("refmod_config"), audio,
                         curve_override=curve_override, override_saved_config=override_saved_config)
        del tensor
        if latent is None:
            return None
        if will_scale:
            latent = _downscale_visual(latent, latent_scale)
            h, w = latent.shape[-2:]
        if compact_dtype and not audio and data.dtype in (torch.float16, torch.bfloat16) and latent.dtype != data.dtype:
            latent = latent.to(data.dtype)
    if latent is data:
        # Never expose a cached tensor directly to downstream callers that might mutate it in place.
        latent = latent.clone()
    if audio:
        block = dict(kind=kind, ref_audio_t=latent.shape[-1], audio_latent=latent)
    else:
        block = dict(kind=kind, latent_h=h, latent_w=w, latent=latent)
        if kind == "video":
            block.update(latent_t=t, ref_audio_t=0, audio_latent=None)
    if step_curve is not None:
        block["step_curve"] = step_curve
    return block


def _block_tokens(block):
    if block["kind"] == "audio":
        return 2 * int(block["ref_audio_t"])
    t = int(block.get("latent_t", 1))
    return t * (int(block["latent_h"]) // 2) * (int(block["latent_w"]) // 2)


def _legacy_trigger_from_description(desc: str) -> str:
    """Only treat legacy `description` as a trigger if it looks like a token (`<Name>`) or 1-2 word name."""
    d = (desc or "").strip()
    if not d or "\n" in d:
        return ""
    if d.startswith("<") and d.endswith(">") and len(d) <= 48:
        return d
    words = d.split()
    if 1 <= len(words) <= 2 and len(d) <= 32 and not any(ch in d for ch in ".,;:!?"):
        return d
    return ""


def _entry_audio_info(entry) -> tuple[bool, str]:
    """Return (has_active_audio, trigger_phrase) for a RefMod entry without reading tensor data."""
    comp = getattr(entry, "components", "all")
    a_str = float(getattr(entry, "audio_strength", 1.0))
    strength = float(getattr(entry, "strength", 1.0))
    if comp not in ("all", "audio") or a_str <= 0 or strength <= 0:
        return False, ""
    source = getattr(entry, "source", None)
    if isinstance(source, Path):
        if not source.is_file():
            return False, ""
        try:
            info = file_info(source)
        except Exception:
            return False, ""
        has_aud = info.get("audio", 0) > 0
        trig = str(info.get("trigger_phrase") or "").strip()
        if not trig:
            trig = _legacy_trigger_from_description(str(info.get("description") or ""))
        return has_aud, trig
    if source is not None and hasattr(source, "latent"):
        meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
        if not isinstance(meta, dict):
            meta = {}
        has_aud = _kind(meta, source.latent.shape) == "audio"
        trig = str(meta.get("trigger_phrase") or meta.get("trigger") or "").strip()
        if not trig:
            trig = _legacy_trigger_from_description(str(meta.get("description") or ""))
        return has_aud, trig
    return False, ""


def _trigger_in_prompt(trigger: str, prompt: str) -> bool:
    """Case-insensitive trigger match: verbatim for bracketed tokens like '<Kelsey>', word-bounded for plain names."""
    trig = (trigger or "").strip()
    if not trig or not prompt:
        return False
    import re
    if trig[0].isalnum() and trig[-1].isalnum():
        return re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", prompt, flags=re.IGNORECASE) is not None
    return trig.casefold() in prompt.casefold()


def entries_have_audio(entries) -> bool:
    """Return True if any active RefMod entry carries audio that will not be filtered out."""
    return any(_entry_audio_info(entry)[0] for entry in (entries or ()))


def entry_visual_trigger(entry) -> str:
    """Return a RefMod entry's trigger phrase (header-only for files, metadata for in-memory entries)."""
    source = getattr(entry, "source", None)
    if isinstance(source, Path):
        if not source.is_file():
            return ""
        try:
            info = file_info(source)
        except Exception:
            return ""
        trig = str(info.get("trigger_phrase") or "").strip()
        if not trig:
            trig = _legacy_trigger_from_description(str(info.get("description") or ""))
        return trig
    if source is not None:
        meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
        if not isinstance(meta, dict):
            meta = {}
        trig = str(meta.get("trigger_phrase") or meta.get("trigger") or "").strip()
        if not trig:
            trig = _legacy_trigger_from_description(str(meta.get("description") or ""))
        return trig
    return ""


def filter_refmods_by_prompt(entries, prompt: str, *, is_pipeline: bool = False) -> tuple:
    """Filter RefMod entries by trigger phrase against `prompt` so only prompted identities apply.

    - Empty prompts keep all entries untouched.
    - Untriggered entries (no trigger_phrase) are always kept.
    - For `is_pipeline=True`: any triggered entry whose trigger does NOT appear in `prompt` is dropped.
    - For dedicated entries (`is_pipeline=False`): if at least one triggered entry matches `prompt`,
      drop other triggered entries that do NOT appear in `prompt`; if none match (e.g. a user wired
      a single RefMod explicitly with a generic prompt), keep all entries and let ArcFace verify.
    """
    items = tuple(entries or ())
    if not items or not prompt or not str(prompt).strip():
        return items
    triggers = [entry_visual_trigger(e) for e in items]
    if not any(triggers):
        return items
    matched = [bool(t) and _trigger_in_prompt(t, prompt) for t in triggers]
    if is_pipeline or any(matched):
        return tuple(e for e, trig, ok in zip(items, triggers, matched) if (not trig) or ok)
    return items


def bind_refmod_audio_to_prompt(entries, prompt: str, *, existing_audio_count: int = 0):
    """Trigger RefMod voice audio only when its trigger_phrase appears in prompt, scoping <Audio N> to that speaker.

    - If a voiced RefMod has a trigger_phrase (e.g. '<Kelsey>') that is NOT in `prompt`, its audio is
      muted (switched to visual-only, or dropped if audio-only) so it never affects other characters.
    - If its trigger_phrase IS in `prompt`, its audio stays active and `<Audio N>` is explicitly bound
      exclusively to that character so other speakers in the scene keep their own distinct voices.
    - Voiced RefMods with no trigger_phrase remain active as a global voice fallback.
    Returns (filtered_entries_tuple, updated_prompt, bindings_list).
    """
    from dataclasses import replace as _dc_replace
    import re

    out_entries = []
    bindings: list[tuple[int, str]] = []
    skipped_triggers: list[str] = []
    next_audio_idx = int(existing_audio_count) + 1

    for entry in (entries or ()):
        has_aud, trigger = _entry_audio_info(entry)
        if not has_aud:
            out_entries.append(entry)
            continue
        if trigger:
            if not _trigger_in_prompt(trigger, prompt):
                skipped_triggers.append(trigger)
                comp = getattr(entry, "components", "all")
                if comp == "audio" or not isinstance(getattr(entry, "source", None), Path):
                    continue
                if hasattr(entry, "components"):
                    out_entries.append(_dc_replace(entry, components="visual"))
                else:
                    out_entries.append(entry)
                continue
            bindings.append((next_audio_idx, trigger))
            next_audio_idx += 1
            out_entries.append(entry)
        else:
            bindings.append((next_audio_idx, ""))
            next_audio_idx += 1
            out_entries.append(entry)

    if not bindings:
        return tuple(out_entries), prompt, []

    updated = prompt
    # Only inject <Audio N> tags that are not already written manually in the prompt.
    new_tags = [f"<Audio {idx}>" for idx, _ in bindings if f"<Audio {idx}>" not in updated]
    scoped = [(idx, trig) for idx, trig in bindings if trig and f"<Audio {idx}>" not in updated]
    if scoped:
        if len(scoped) == 1:
            idx, trig = scoped[0]
            binding_line = (
                f"{trig}'s voice comes exclusively from <Audio {idx}>; "
                f"other characters and speakers do not use <Audio {idx}> and keep their own distinct voices."
            )
        else:
            parts = [f"{trig}'s voice comes exclusively from <Audio {idx}>" for idx, trig in scoped]
            binding_line = ". ".join(parts) + ". Any other speakers keep their own distinct voices."
        # Insert cleanly under subject_definitions: if present, otherwise prepend before the prompt.
        sd_match = re.search(r"(^|\n)([ \t]*subject_definitions:[ \t]*\r?\n)", updated, flags=re.IGNORECASE)
        if sd_match:
            pos = sd_match.end()
            updated = updated[:pos] + binding_line + "\n" + updated[pos:]
        else:
            updated = f"{binding_line}\n{updated}"

    header = "".join(f"{tag}: " for tag in new_tags)
    if header and not updated.lstrip().startswith("<Audio "):
        updated = f"{header}{updated}"

    return tuple(out_entries), updated, bindings


def _select_full_quality_blocks(blocks, max_total_tokens, prompt=""):
    """Select the highest-relevance 100% untouched on-manifold blocks fitting max_total_tokens.

    Spatial interpolation in H3 Video VAE latent space destroys facial identity. When a multi-member
    RefMod exceeds the runtime token budget, keep lossless voice audio plus the top prompt-matched,
    face-anchored, and pose-diverse visual blocks at their full original resolution instead of
    downscaling latents or cutting audio down to a single 25 ms frame.
    """
    audio_blocks = [b.copy() for b in blocks if b["kind"] == "audio"]
    vis_blocks = [b for b in blocks if b["kind"] != "audio"]
    if not vis_blocks:
        return blocks

    aud_tok = sum(_block_tokens(b) for b in audio_blocks)
    # If a long (e.g. 18-30s) voice clip would consume >40% of a tight token budget, cap audio cleanly
    # to a healthy multi-second speech reference (>= 4s = 160 steps = 320 tokens) so BOTH voice cloning
    # and sharp visual identity fit without crushing audio to 1 frame (25 ms).
    max_aud_budget = max(320, int(max_total_tokens * 0.40))
    if audio_blocks and aud_tok > max_aud_budget and max_total_tokens >= 640:
        min_steps = min(160, max(40, max_aud_budget // (2 * len(audio_blocks))))
        per_block_steps = max(min_steps, max_aud_budget // (2 * len(audio_blocks)))
        for ab in audio_blocks:
            if ab["ref_audio_t"] > per_block_steps:
                ab["audio_latent"] = ab["audio_latent"][:, :, :, :per_block_steps].contiguous()
                ab["ref_audio_t"] = int(per_block_steps)
        aud_tok = sum(_block_tokens(b) for b in audio_blocks)

    vis_budget = max(0, max_total_tokens - aud_tok)
    if vis_budget <= 0:
        return None

    # Score visual blocks: prompt-tag matches first, then face anchors, then pose-diverse fill.
    tag_scores = [prompt_tag_score(b.get("_meta"), prompt) for b in vis_blocks] if prompt else [0.0] * len(vis_blocks)
    roles = [_member_role(b.get("_meta")) for b in vis_blocks]
    sigs = [(b.get("_meta") or {}).get("pose_sig") for b in vis_blocks]

    chosen_idx = []
    used = set()
    used_tok = 0

    def _try_add(idx):
        nonlocal used_tok
        if idx in used:
            return False
        tok = _block_tokens(vis_blocks[idx])
        if used_tok + tok <= vis_budget:
            chosen_idx.append(idx)
            used.add(idx)
            used_tok += tok
            return True
        return False

    # 1) Keep primary face anchor first so identity stays locked even on back/feet prompts.
    face_indices = [i for i, r in enumerate(roles) if r == "face"]
    if face_indices:
        primary_face = max(face_indices, key=lambda i: (tag_scores[i], -i))
        _try_add(primary_face)

    # 2) Keep every prompt-tag matched view (highest score first).
    matched_indices = sorted((i for i, s in enumerate(tag_scores) if s > 0.0), key=lambda i: (-tag_scores[i], i))
    for i in matched_indices:
        _try_add(i)

    # 3) Keep up to 5 diverse face close-ups for 3D facial consistency (or up to 3 when body tags matched).
    has_nonface_tag_match = any(tag_scores[i] > 0.0 and roles[i] != "face" for i in matched_indices)
    max_face_anchors = 3 if has_nonface_tag_match else 5
    face_added = sum(1 for i in chosen_idx if roles[i] == "face")
    for i in face_indices:
        if face_added >= max_face_anchors:
            break
        if _try_add(i):
            face_added += 1

    # 4) Fill remaining visual budget with maximally pose-diverse remaining views (using pose_sig if available).
    remaining = [i for i in range(len(vis_blocks)) if i not in used]
    while remaining:
        fitting = [i for i in remaining if used_tok + _block_tokens(vis_blocks[i]) <= vis_budget]
        if not fitting:
            break
        if chosen_idx and any(sigs[i] for i in fitting) and any(sigs[j] for j in chosen_idx):
            def _div_score(cand):
                s_c = sigs[cand]
                if not s_c:
                    return -0.5
                sims = [pose_similarity(s_c, sigs[j]) for j in chosen_idx if sigs[j]]
                return (1.0 - max(sims)) if sims else 0.0
            nxt = max(fitting, key=lambda i: (_div_score(i), -i))
        else:
            nxt = fitting[0]
        _try_add(nxt)
        remaining.remove(nxt)

    if not chosen_idx:
        return None
    return [vis_blocks[i] for i in chosen_idx] + audio_blocks


def _enforce_token_budget(blocks, max_total_tokens, budget_policy="truncate", prompt=""):
    if not max_total_tokens or max_total_tokens <= 0:
        return blocks
    total = sum(_block_tokens(b) for b in blocks)
    if total <= max_total_tokens:
        return blocks
    if budget_policy == "error":
        raise ValueError(
            f"RefMods require {total} tokens, above max_total_tokens={max_total_tokens}. "
            "Reduce copies, lower latent_scale, or choose truncate."
        )
    # Trim multi-frame video blocks first, copying mutated tensors so cached ones stay untouched.
    blocks = [b.copy() for b in blocks]
    video_idxs = [i for i, b in enumerate(blocks) if b["kind"] == "video" and b.get("latent_t", 1) > 1]
    while total > max_total_tokens and video_idxs:
        widest = max(video_idxs, key=lambda idx: blocks[idx]["latent_t"])
        b = blocks[widest]
        per_frame = (b["latent_h"] // 2) * (b["latent_w"] // 2)
        drop = max(1, math.ceil((total - max_total_tokens) / max(1, per_frame)))
        new_t = max(1, b["latent_t"] - drop)
        idx = torch.linspace(0, b["latent_t"] - 1, new_t).round().long()
        b["latent"] = b["latent"][:, :, idx].contiguous()
        b["latent_t"] = int(new_t)
        total = sum(_block_tokens(x) for x in blocks)
        if new_t == 1:
            video_idxs.remove(widest)
    if total <= max_total_tokens:
        return blocks

    # Multi-image RefMods: select full-quality untouched on-manifold members instead of bilinearly smearing latents!
    visual_blocks = [b for b in blocks if b["kind"] != "audio"]
    if len(visual_blocks) > 1:
        selected = _select_full_quality_blocks(blocks, max_total_tokens, prompt=prompt)
        if selected is not None:
            return selected

    audio_idxs = [i for i, b in enumerate(blocks) if b["kind"] == "audio" and b["ref_audio_t"] > 1]
    while total > max_total_tokens and audio_idxs:
        longest = max(audio_idxs, key=lambda idx: blocks[idx]["ref_audio_t"])
        b = blocks[longest]
        drop = max(1, math.ceil((total - max_total_tokens) / 2))
        new_t = max(1, b["ref_audio_t"] - drop)
        b["audio_latent"] = b["audio_latent"][:, :, :, :new_t].contiguous()
        b["ref_audio_t"] = int(new_t)
        total = sum(_block_tokens(x) for x in blocks)
        if new_t == 1:
            audio_idxs.remove(longest)
    if total <= max_total_tokens:
        return blocks
    if len(visual_blocks) > 1:
        selected = _select_full_quality_blocks(blocks, max_total_tokens, prompt=prompt)
        if selected is not None:
            return selected

    # Absolute fallback for a single visual block that by itself exceeds max_total_tokens:
    # downscale that single block rather than dropping the entire RefMod to [].
    first = blocks[0].copy()
    tok = _block_tokens(first)
    if first["kind"] != "audio" and tok > max_total_tokens:
        scale = max(0.25, min(0.99, math.sqrt(max_total_tokens / max(tok, 1))))
        lat = first["latent"]
        src_dtype = lat.dtype
        scaled = _downscale_visual(lat.float(), scale)
        first["latent"] = scaled.to(src_dtype).contiguous() if src_dtype in (torch.float16, torch.bfloat16) else scaled.contiguous()
        first["latent_h"], first["latent_w"] = int(scaled.shape[-2]), int(scaled.shape[-1])
    return [first]


def materialize_entry(entry, target_path, *, prompt: str = ""):
    """Write a filtered/transformed RefMod entry as a v5 safetensors bundle for native Tela execution."""
    from safetensors.torch import save_file
    components = getattr(entry, "components", "all")
    v_str = float(getattr(entry, "visual_strength", 1.0))
    a_str = float(getattr(entry, "audio_strength", 1.0))
    curve_override = getattr(entry, "curve", None)
    step_curve_override = getattr(entry, "step_curve", None)
    override_saved = bool(getattr(entry, "override_saved_config", False))
    l_scale = float(getattr(entry, "latent_scale", 1.0))
    max_tokens = int(getattr(entry, "max_tokens", 0) or 0)
    eff_prompt = prompt or str(getattr(entry, "prompt", "") or "")
    include_visual = components in ("all", "visual") and v_str > 0
    include_audio = components in ("all", "audio") and a_str > 0

    staged = []
    with closing(_members(entry.source, include_visual=include_visual, include_audio=include_audio,
                          cache=False, prompt=eff_prompt)) as members:
        for meta, data in members:
            kind = _kind(meta, data.shape)
            audio = kind == "audio"
            eff_strength = float(entry.strength) * (a_str if audio else v_str)
            if eff_strength <= 0:
                continue
            src_dtype = data.dtype
            t_dim = data.shape[-1 if audio else 2]
            will_weaken = _needs_weaken(
                eff_strength, meta.get("refmod_config"), audio, t_dim,
                curve_override=curve_override, override_saved_config=override_saved,
            )
            will_scale = (not audio) and l_scale < 1.0
            if not will_weaken and not will_scale and not audio and src_dtype in (torch.float16, torch.bfloat16):
                # Fast path: keep compact dtype on CPU without doubling RAM via a float32 round-trip.
                stored = data.detach().to("cpu").contiguous()
                latent = None
            else:
                tensor = data.detach()
                if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                    tensor = tensor.to("cpu", torch.float32)
                latent = _weaken(tensor, eff_strength, meta.get("refmod_config"), audio,
                                 curve_override=curve_override, override_saved_config=override_saved)
                del tensor
                if latent is None:
                    continue
                if will_scale:
                    latent = _downscale_visual(latent, l_scale)
                stored = None
            m = dict(meta)
            # Retention and per-frame curve are already baked into the materialized latent;
            # preserve (or inject) step_curve so Tela evaluates it dynamically across denoising steps.
            step_curve = _resolve_step_curve(
                meta.get("refmod_config"),
                step_curve_override=step_curve_override,
                override_saved_config=override_saved,
            )
            if step_curve is not None:
                m["refmod_config"] = json.dumps({"step_curve": [step_curve[0], step_curve[1], float(step_curve[2])]})
            else:
                m.pop("refmod_config", None)
            m["kind"] = kind
            if audio:
                block = dict(kind=kind, ref_audio_t=int(latent.shape[-1]), audio_latent=latent.contiguous(), _meta=m)
            else:
                if stored is None:
                    store_dtype = src_dtype if src_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
                    stored = latent.to(store_dtype).contiguous()
                block = dict(
                    kind=kind, latent_t=int(stored.shape[2]), latent_h=int(stored.shape[3]),
                    latent_w=int(stored.shape[4]), latent=stored, _meta=m,
                )
            del latent, stored
            staged.append(block)

    if not staged:
        return None
    if max_tokens > 0:
        staged = _enforce_token_budget(staged, max_tokens, budget_policy="truncate", prompt=eff_prompt)
    out_members = []
    out_tensors = {}
    for block in staged:
        m = block["_meta"]
        if block["kind"] == "audio":
            t = block["audio_latent"].contiguous()
            m["latent_t"] = int(t.shape[-1])
            out_tensors[f"ref_{len(out_members)}"] = t
        else:
            t = block["latent"].contiguous()
            m["latent_t"], m["latent_h"], m["latent_w"] = (int(x) for x in t.shape[2:])
            out_tensors[f"ref_{len(out_members)}"] = t
        out_members.append(m)
    staged.clear()
    bundle_meta = {"_format_version": 5, "kind": "bundle", "members": out_members}
    save_file(out_tensors, str(target_path), metadata={"refmod_meta": json.dumps(bundle_meta)})
    out_tensors.clear()
    return target_path


def _entry_meta(entry) -> dict:
    source = getattr(entry, "source", None)
    if source is None or isinstance(source, Path):
        return {}
    meta = source.metadata() if callable(getattr(source, "metadata", None)) else {}
    return meta if isinstance(meta, dict) else {}


def replay_blocks(entries, *, include_audio=True, max_blocks: int = 0, latent_scale: float = 1.0,
                  max_total_tokens: int = 0, budget_policy: str = "truncate",
                  scramble_seed: int = -1, scramble_keep: int = 0, compact_dtype: bool = False,
                  prefer: str = "face", target_pose_sig=None, prompt: str = ""):
    from safetensors import SafetensorError
    blocks = []
    limit = int(max_blocks) if max_blocks and int(max_blocks) > 0 else 0
    if len(entries) > 1 and (limit or prefer != "face" or target_pose_sig is not None or bool(prompt)):
        in_mem = [(_entry_meta(e), e) for e in entries]
        if any(m for m, _ in in_mem):
            filtered_mem = _filter_members_by_prompt(in_mem, prompt) if prompt else in_mem
            ordered_entries = [
                e for _, e in _order_members(
                    filtered_mem, prefer=prefer, target_pose_sig=target_pose_sig, prompt=prompt, max_members=limit,
                )
            ]
        else:
            ordered_entries = entries
    else:
        ordered_entries = entries
    for index, entry in enumerate(ordered_entries, 1):
        if limit and len(blocks) >= limit:
            break
        components = getattr(entry, "components", "all")
        v_str = float(getattr(entry, "visual_strength", 1.0))
        a_str = float(getattr(entry, "audio_strength", 1.0))
        curve_override = getattr(entry, "curve", None)
        step_curve_override = getattr(entry, "step_curve", None)
        override_saved = bool(getattr(entry, "override_saved_config", False))
        entry_scale = min(float(latent_scale), float(getattr(entry, "latent_scale", 1.0)))
        eff_prompt = prompt or str(getattr(entry, "prompt", "") or "")
        want_visual = components in ("all", "visual") and v_str > 0
        want_audio = bool(include_audio) and components in ("all", "audio") and a_str > 0
        if not want_visual and not want_audio:
            continue
        try:
            rem = max(0, limit - len(blocks)) if limit else 0
            with closing(_members(
                entry.source, include_visual=want_visual, include_audio=want_audio,
                max_members=rem, prefer=prefer, target_pose_sig=target_pose_sig, prompt=eff_prompt,
            )) as members:
                for meta, data in members:
                    kind = _kind(meta, data.shape)
                    eff_strength = float(entry.strength) * (a_str if kind == "audio" else v_str)
                    if eff_strength <= 0:
                        continue
                    block = _block(meta, data, eff_strength, latent_scale=entry_scale,
                                   curve_override=curve_override, step_curve_override=step_curve_override,
                                   override_saved_config=override_saved, compact_dtype=compact_dtype)
                    if block is not None:
                        block["_meta"] = meta
                        for _ in range(entry.copies):
                            blocks.append(block.copy())
                            if limit and len(blocks) >= limit:
                                break
                    if limit and len(blocks) >= limit:
                        break
        except (OSError, ValueError, SafetensorError) as exc:
            name = entry.source.name if isinstance(entry.source, Path) else "H3_REF_MODS"
            raise ValueError(f"RefMod {index} ({name}): {exc}") from exc

    if scramble_seed is not None and int(scramble_seed) >= 0 and len(blocks) > 1:
        rng = random.Random(int(scramble_seed))
        rng.shuffle(blocks)
        if scramble_keep and int(scramble_keep) > 0:
            blocks = blocks[:int(scramble_keep)]

    blocks = _enforce_token_budget(blocks, max_total_tokens, budget_policy=budget_policy, prompt=prompt)
    for b in blocks:
        b.pop("_meta", None)
    return blocks
