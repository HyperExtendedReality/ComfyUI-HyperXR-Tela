"""Tagged reference image loader and tagger nodes for pose/anatomy-aware RefMods."""
from dataclasses import dataclass
import os
from pathlib import Path
import re

import folder_paths
from PIL import Image, ImageOps, ImageSequence
import torch
import torch.nn.functional as F
from comfy_api.latest import io

from .sampler_v2 import CATEGORY

TAGGED_IMAGES_TYPE = "TELA_TAGGED_IMAGES"

ROLE_PRESETS = (
    "auto",
    "face close-up",
    "front body",
    "back / turned around",
    "side profile",
    "feet / lower body",
    "hands / arms",
    "anatomy / detail",
    "full body pose",
)

# Expand friendly role presets into concise searchable tag lists stored in RefMod metadata.
_ROLE_TO_TAGS = {
    "auto": (),
    "face close-up": ("face close-up",),
    "front body": ("body pose", "front body"),
    "back / turned around": ("body pose", "turned around", "back side"),
    "side profile": ("body pose", "side profile"),
    "feet / lower body": ("body detail", "feet", "lower body"),
    "hands / arms": ("body detail", "hands", "arms"),
    "anatomy / detail": ("body detail", "anatomy detail"),
    "full body pose": ("body pose", "full body"),
}

_INDEXED_LINE_RE = re.compile(r"^\s*(?:ref_image_|image_|#)?(\d+)\s*[:=\-]\s*(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class TaggedImage:
    """Single reference image tensor [1, H, W, C] with user pose/anatomy tags."""

    image: torch.Tensor
    tags: tuple[str, ...] = ()
    mask: object = None
    name: str = ""


def normalize_tag_list(tags) -> tuple[str, ...]:
    """Normalize a string or iterable of tag strings into a deduplicated tuple."""
    if not tags:
        return ()
    raw = [tags] if isinstance(tags, str) else list(tags)
    out = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        for part in re.split(r"[,;\n]+", item):
            clean = " ".join(part.strip().split())
            if not clean:
                continue
            key = clean.casefold()
            if key not in seen:
                seen.add(key)
                out.append(clean)
    return tuple(out)


def combine_role_and_tags(role: str, tags_text: str) -> tuple[str, ...]:
    """Merge an optional role preset with free-text pose/anatomy tags."""
    role_tags = _ROLE_TO_TAGS.get(str(role or "auto").strip().casefold(), ())
    return normalize_tag_list([*role_tags, str(tags_text or "")])


def parse_image_tags_field(text: str, count: int) -> list[tuple[str, ...]]:
    """Parse multiline per-image tags (either line-by-line or '1: tag1, tag2' / 'ref_image_2: ...')."""
    result: list[list[str]] = [[] for _ in range(max(0, int(count)))]
    if not text or not str(text).strip() or count <= 0:
        return [() for _ in range(max(0, int(count)))]
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    seq_idx = 0
    for line in lines:
        match = _INDEXED_LINE_RE.match(line)
        if match:
            idx = int(match.group(1)) - 1
            body = match.group(2).strip()
            if 0 <= idx < count and body:
                result[idx].append(body)
        else:
            if seq_idx < count:
                result[seq_idx].append(line)
            seq_idx += 1
    return [normalize_tag_list(items) for items in result]


def _input_image_files() -> list[str]:
    input_dir = folder_paths.get_input_directory()
    if not input_dir or not os.path.isdir(input_dir):
        return []
    files = [
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
    ]
    filter_fn = getattr(folder_paths, "filter_files_content_types", None)
    if callable(filter_fn):
        files = filter_fn(files, ["image"])
    return sorted(files)


_PREMULTIPLIED_NODES = frozenset({"MieTelaLoadTaggedImage", "MieTelaTagImage"})
_IMAGE_LOADER_NODES = frozenset({"LoadImage", "LoadImageOutput"})
_PASSTHROUGH_NODES = frozenset({"Reroute", "Reroute (rgthree)", "ReroutePrimitive|pysssss"})
_SCALE_NODES = frozenset({"ImageScale", "ImageScaleBy", "ImageScaleToTotalPixels"})


def premultiply_rgba_tensor(images: torch.Tensor) -> torch.Tensor:
    """Premultiply a 4-channel RGBA tensor onto black and drop the alpha channel."""
    if images.shape[-1] != 4:
        return images
    alpha = torch.nan_to_num(images[..., 3:4].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
    rgb = torch.nan_to_num(images[..., :3].float(), nan=0.0, posinf=1.0, neginf=0.0)
    return (rgb * alpha).to(images.dtype)


def _has_transparency(picture: Image.Image) -> bool:
    return bool(
        getattr(picture, "has_transparency_data", False)
        or ("A" in picture.getbands())
        or ("transparency" in getattr(picture, "info", {}))
    )


def load_image_alpha(prompt, link, target_hw=None):
    """Read alpha [frames, H, W, 1] from an upstream LoadImage / LoadImageOutput link.

    Stops immediately at MieTelaLoadTaggedImage / MieTelaTagImage because those nodes
    already premultiply their own outputs (preventing double-premultiplication on edges).
    """
    cur = link
    scaled = False
    name = None
    for _ in range(8):
        if not (isinstance(cur, list) and len(cur) >= 2 and cur[1] == 0):
            return None
        source = (prompt or {}).get(str(cur[0]), {})
        if not isinstance(source, dict):
            return None
        ctype = source.get("class_type")
        if ctype in _PREMULTIPLIED_NODES:
            return None
        inputs = source.get("inputs") or {}
        if ctype in _IMAGE_LOADER_NODES:
            name = inputs.get("image")
            break
        if ctype in _PASSTHROUGH_NODES:
            nxt = inputs.get("")
            if nxt is None:
                links_found = [v for v in inputs.values() if isinstance(v, list) and len(v) >= 2]
                nxt = links_found[0] if len(links_found) == 1 else None
            cur = nxt
            continue
        if ctype in _SCALE_NODES:
            crop = inputs.get("crop", "disabled")
            if crop not in (None, "", "disabled"):
                return None
            cur = inputs.get("image")
            scaled = True
            continue
        return None
    if not isinstance(name, str) or not folder_paths.exists_annotated_filepath(name):
        return None
    with Image.open(folder_paths.get_annotated_filepath(name)) as picture:
        if not _has_transparency(picture):
            return None
        planes = [
            ImageOps.exif_transpose(frame).convert("RGBA").getchannel("A")
            for frame in ImageSequence.Iterator(picture)
        ]
    alpha = torch.stack([
        torch.frombuffer(bytearray(a.tobytes()), dtype=torch.uint8).reshape(a.height, a.width, 1)
        for a in planes
    ]).float() / 255.0
    if scaled and target_hw is not None and tuple(alpha.shape[1:3]) != tuple(target_hw):
        a_nchw = alpha.permute(0, 3, 1, 2)
        a_resized = F.interpolate(a_nchw, size=tuple(target_hw), mode="bilinear", align_corners=False)
        alpha = a_resized.permute(0, 2, 3, 1).clamp_(0.0, 1.0)
    return alpha


def premultiply_alpha(images, prompt=None, link=None):
    """Composite transparency onto black so hidden background RGB never reaches the VAE."""
    if images is None:
        return images
    if images.shape[-1] == 4:
        return premultiply_rgba_tensor(images)
    target_hw = tuple(images.shape[1:3]) if images.ndim == 4 else None
    alpha = load_image_alpha(prompt or {}, link, target_hw=target_hw)
    if alpha is None or alpha.shape[:3] != images.shape[:3]:
        return images
    return (images[..., :3] * alpha.to(images)).to(images.dtype)


def _load_image_and_mask(annotated_name: str):
    if not annotated_name or not folder_paths.exists_annotated_filepath(annotated_name):
        raise ValueError(f"Image file not found in ComfyUI input folder: {annotated_name!r}.")
    image_path = Path(folder_paths.get_annotated_filepath(annotated_name)).resolve()
    if not image_path.is_file():
        raise ValueError(f"Image file does not exist: {image_path}")
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode == "I":
            img = img.point(lambda i: i * (1 / 255))
        has_alpha = _has_transparency(img)
        if has_alpha:
            rgba = img.convert("RGBA")
            w, h = rgba.size
            rgb_t = (
                torch.frombuffer(bytearray(rgba.convert("RGB").tobytes()), dtype=torch.uint8)
                .reshape(1, h, w, 3)
                .float()
                .div_(255.0)
            )
            alpha = (
                torch.frombuffer(bytearray(rgba.getchannel("A").tobytes()), dtype=torch.uint8)
                .reshape(1, h, w)
                .float()
                .div_(255.0)
            )
            # ComfyUI LoadImage convention: mask = 1 - alpha (1 = transparent/masked out).
            mask_t = 1.0 - alpha
        else:
            rgb = img.convert("RGB")
            w, h = rgb.size
            rgb_t = (
                torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
                .reshape(1, h, w, 3)
                .float()
                .div_(255.0)
            )
            mask_t = torch.zeros((1, h, w), dtype=torch.float32)
    return rgb_t, mask_t, image_path.name


def _slot_order(key: str):
    suffix = str(key).rsplit("_", 1)[-1]
    return (0, int(suffix), str(key)) if suffix.isdigit() else (1, 0, str(key))


def _validate_chain(tagged_images) -> list[TaggedImage]:
    if tagged_images is None:
        return []
    if not isinstance(tagged_images, (list, tuple)):
        raise ValueError("Connect a TELA_TAGGED_IMAGES output from Tela Load Tagged Image or Tela Tag Image.")
    items = []
    for idx, item in enumerate(tagged_images, 1):
        if not isinstance(item, TaggedImage):
            raise ValueError(f"Tagged image {idx}: expected a TaggedImage entry.")
        items.append(item)
    return items


def flatten_tagged_images(tagged_images) -> list[TaggedImage]:
    """Accept either an Autogrow dict of TELA_TAGGED_IMAGES slots or a single list/tuple chain."""
    if tagged_images is None:
        return []
    if isinstance(tagged_images, dict):
        items: list[TaggedImage] = []
        slots = [(k, v) for k, v in tagged_images.items() if v is not None]
        slots.sort(key=lambda kv: _slot_order(kv[0]))
        for _, val in slots:
            items.extend(_validate_chain(val))
        return items
    return _validate_chain(tagged_images)


class TelaLoadTaggedImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = _input_image_files()
        return io.Schema(
            node_id="MieTelaLoadTaggedImage",
            display_name="Tela Load Tagged Image 🐑",
            category=CATEGORY,
            description=(
                "Load a reference image with pose or anatomy tags (for example: 'turned around, back side' "
                "or 'feet') for pose-aware RefMod creation. Connect tagged_images in a chain or wire image "
                "directly into Tela Create RefMod."
            ),
            inputs=[
                io.Combo.Input(
                    "image",
                    options=files,
                    default=files[0] if files else "",
                    upload=io.UploadType.image,
                    tooltip="Reference image from ComfyUI's input folder.",
                ),
                io.Combo.Input(
                    "role",
                    options=list(ROLE_PRESETS),
                    default="auto",
                    tooltip="Optional quick pose/anatomy role tag combined with your custom tags.",
                ),
                io.String.Input(
                    "tags",
                    default="",
                    multiline=False,
                    dynamic_prompts=False,
                    tooltip="Comma-separated pose or anatomy tags (e.g. 'turned around, back side', 'feet, ankle tattoo', 'left profile').",
                ),
                io.Custom(TAGGED_IMAGES_TYPE).Input(
                    "tagged_images",
                    optional=True,
                    tooltip="Optional upstream Tela Load Tagged Image / Tela Tag Image chain to append onto.",
                ),
            ],
            outputs=[
                io.Image.Output("image", tooltip="Loaded RGB image (also auto-carries tags when wired to Tela Create RefMod)."),
                io.Mask.Output("mask", tooltip="Alpha mask (ComfyUI convention: 1 = transparent)."),
                io.Custom(TAGGED_IMAGES_TYPE).Output(
                    "tagged_images",
                    tooltip="Chainable tagged reference image list for Tela Create RefMod.",
                ),
            ],
        )

    @classmethod
    def execute(cls, image="", role="auto", tags="", tagged_images=None):
        chain = _validate_chain(tagged_images)
        rgb, mask, name = _load_image_and_mask(image)
        combined_tags = combine_role_and_tags(role, tags)
        alpha = (1.0 - mask).unsqueeze(-1)
        clean_rgb = rgb * alpha if float(mask.amax()) > 0.0 else rgb
        entry = TaggedImage(image=clean_rgb, tags=combined_tags, mask=None, name=name)
        return io.NodeOutput(clean_rgb, mask, (*chain, entry))


class TelaTagImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaTagImage",
            display_name="Tela Tag Image 🐑",
            category=CATEGORY,
            description=(
                "Attach shared pose or anatomy tags (for example: 'turned around, back side' or 'feet') "
                "to one or more IMAGE inputs for RefMod creation. Connect additional images to share the same tags."
            ),
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
            inputs=[
                io.Autogrow.Input(
                    "images",
                    display_name="Images",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("image"),
                        prefix="image_",
                        min=1,
                        max=50,
                    ),
                    tooltip="Connect one or more images (or batches) that share these pose/anatomy tags. Connecting one reveals the next slot.",
                ),
                io.Combo.Input(
                    "role",
                    options=list(ROLE_PRESETS),
                    default="auto",
                    tooltip="Optional quick pose/anatomy role tag combined with your custom tags.",
                ),
                io.String.Input(
                    "tags",
                    default="",
                    multiline=False,
                    dynamic_prompts=False,
                    tooltip="Comma-separated pose or anatomy tags shared by all connected images (e.g. 'turned around, back side', 'feet', 'hands').",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional subject mask [H, W] or [B, H, W] matching the connected image(s).",
                ),
                io.Custom(TAGGED_IMAGES_TYPE).Input(
                    "tagged_images",
                    optional=True,
                    tooltip="Optional upstream tagged image chain to append onto.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "image",
                    tooltip="Image passthrough (concatenated when sizes match, otherwise first image; tagged_images carries every image at full resolution).",
                ),
                io.Custom(TAGGED_IMAGES_TYPE).Output(
                    "tagged_images",
                    tooltip="Tagged reference images for Tela Create RefMod (carries image pixels + tags directly; no need to also connect Reference Pictures).",
                ),
            ],
        )

    @classmethod
    def execute(cls, images=None, role="auto", tags="", mask=None, tagged_images=None, image=None):
        chain = _validate_chain(tagged_images)
        hidden = getattr(cls, "hidden", None)
        prompt = (getattr(hidden, "prompt", None) if hidden is not None else None) or {}
        unique_id = getattr(hidden, "unique_id", None) if hidden is not None else None
        links = prompt.get(unique_id, {}).get("inputs", {}) if unique_id is not None else {}

        batches: list[torch.Tensor] = []
        if isinstance(images, dict):
            slots = [(k, v) for k, v in images.items() if v is not None]
            slots.sort(key=lambda kv: _slot_order(kv[0]))
            for key, tensor in slots:
                if not isinstance(tensor, torch.Tensor) or tensor.ndim not in (3, 4):
                    raise ValueError("Each image must be a ComfyUI IMAGE tensor [B, H, W, C].")
                batch = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
                link = links.get(f"images.{key}") or links.get(key)
                batches.append(premultiply_alpha(batch, prompt, link))
        elif isinstance(images, torch.Tensor):
            if images.ndim not in (3, 4):
                raise ValueError("image must be a ComfyUI IMAGE tensor [B, H, W, C].")
            batch = images.unsqueeze(0) if images.ndim == 3 else images
            batches.append(premultiply_alpha(batch, prompt, links.get("images") or links.get("image")))
        if image is not None:
            if not isinstance(image, torch.Tensor) or image.ndim not in (3, 4):
                raise ValueError("image must be a ComfyUI IMAGE tensor [B, H, W, C].")
            batch = image.unsqueeze(0) if image.ndim == 3 else image
            batches.append(premultiply_alpha(batch, prompt, links.get("image")))
        if not batches:
            raise ValueError("Connect at least one image to Tela Tag Image.")

        combined_tags = combine_role_and_tags(role, tags)
        entries = []
        frame_idx = 0
        for batch in batches:
            for idx in range(int(batch.shape[0])):
                frame = batch[idx : idx + 1]
                m_slice = None
                if isinstance(mask, torch.Tensor):
                    cand = mask if mask.ndim == 2 else (mask[min(frame_idx, mask.shape[0] - 1)] if mask.ndim == 3 else None)
                    if cand is not None and tuple(cand.shape[-2:]) == tuple(frame.shape[1:3]):
                        m_slice = cand
                entries.append(TaggedImage(image=frame, tags=combined_tags, mask=m_slice))
                frame_idx += 1

        first_hwc = tuple(batches[0].shape[1:])
        if len(batches) > 1 and all(tuple(b.shape[1:]) == first_hwc for b in batches):
            out_image = torch.cat(batches, dim=0)
        else:
            out_image = batches[0]
        return io.NodeOutput(out_image, (*chain, *entries))
