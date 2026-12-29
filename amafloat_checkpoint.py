"""Transparent on-demand materialization of AmaFloat checkpoints for the native Tela runtime.

Tela opens standard safetensors files directly in C++/CUDA and cannot read Huffman-coded
``amaf::`` blobs or ``.amaf`` containers. When a ComfyUI-Mie-Tela node selects an AmaFloat
checkpoint (``*.amaf.safetensors`` or ``*.amaf``), this module streams the decoded tensors
one at a time into a deterministic cached ``.safetensors`` file keyed by source path, size,
and mtime so Tela can mmap it directly and keep its resident worker warm across runs.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import struct
from threading import Lock
import time

import folder_paths


logger = logging.getLogger(__name__)
AMAF_SUFFIX = ".amaf"
_META_KEY = "amafloat"
_BLOB_PREFIX = "amaf::"
_EXC_IDX_PREFIX = "amaf_exc_idx::"
_EXC_VAL_PREFIX = "amaf_exc_val::"
_OUR_PREFIXES = (_BLOB_PREFIX, _EXC_IDX_PREFIX, _EXC_VAL_PREFIX)
_SRC_ST_DTYPE = {
    "i8": "I8",
    "bf16": "BF16",
    "f16": "F16",
    "f32_bf16": "F32",
    "f32_f16": "F32",
}
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
_LOCKS_GUARD = Lock()
_CACHE_LOCKS: dict[Path, Lock] = {}


def _lock_for(target: Path) -> Lock:
    with _LOCKS_GUARD:
        lock = _CACHE_LOCKS.get(target)
        if lock is None:
            lock = Lock()
            _CACHE_LOCKS[target] = lock
        return lock


def _read_safetensors_header(path: Path) -> dict | None:
    try:
        size = path.stat().st_size
        if size < 10:
            return None
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(size - 8, 64 * 1024 * 1024):
                return None
            header = json.loads(stream.read(length))
        return header if isinstance(header, dict) else None
    except (OSError, ValueError):
        return None


def is_amafloat_checkpoint(path: Path) -> bool:
    """Return True if ``path`` is an AmaFloat ``.amaf`` or ``.amaf.safetensors`` file."""
    lower = path.name.lower()
    if lower.endswith(AMAF_SUFFIX):
        return True
    if not lower.endswith(".safetensors"):
        return False
    header = _read_safetensors_header(path)
    meta = header.get("__metadata__") if header else None
    return isinstance(meta, dict) and _META_KEY in meta


def list_amaf_checkpoints() -> list[str]:
    """Discover ``.amaf`` files under ComfyUI's ``diffusion_models`` folders."""
    found = []
    for root in folder_paths.get_folder_paths("diffusion_models"):
        if os.path.isdir(root):
            files, _ = folder_paths.recursive_search(root)
            found.extend(f for f in files if f.lower().endswith(AMAF_SUFFIX))
    return sorted(set(found))


def _resolve_amaf_path(selection: str) -> Path:
    rel = Path(selection)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid diffusion_models selection: {selection}")
    for root in folder_paths.get_folder_paths("diffusion_models"):
        base = Path(root).resolve()
        candidate = (base / rel).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Checkpoint not found in diffusion_models: {selection}")


def _cache_path(source: Path, cache_dir: Path | None) -> Path:
    stat = source.stat()
    digest = hashlib.sha256(f"{source}\0{stat.st_size}\0{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:12]
    stem = source.name
    for suffix in (".amaf.safetensors", ".amaf", ".safetensors"):
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    root = cache_dir if cache_dir is not None else Path(folder_paths.get_temp_directory()) / "mie-tela-amafloat"
    return root / f"{stem}-{digest}.safetensors"


def _tensor_raw_bytes(tensor) -> memoryview:
    import torch

    if tensor.numel() == 0:
        return memoryview(b"")
    return memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def _decode_amaf_safetensors(source: Path, dest: Path) -> None:
    import torch
    from safetensors import safe_open
    try:
        from amafloat import _amafloat as _C
        from amafloat._model import BYTE_BLOCK, FORMATS, SRC_DTYPE
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot load AmaFloat checkpoint {source.name} in Mie-Tela: amafloat-torch is not installed."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Decoding AmaFloat checkpoint {source.name} for Mie-Tela requires a CUDA GPU."
        )

    device = torch.device("cuda")
    torch.cuda.init()
    stream = torch.cuda.current_stream(device)

    with safe_open(str(source), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        amaf_meta = json.loads(raw_meta[_META_KEY])
        keys = list(f.keys())
        key_set = set(keys)
        passthrough_keys = [k for k in keys if not k.startswith(_OUR_PREFIXES)]

        # Plan output safetensors header (uncompressed tensors + decoded weights).
        out_header = {}
        out_meta = {k: v for k, v in raw_meta.items() if k != _META_KEY}
        if out_meta:
            out_header["__metadata__"] = out_meta

        offset = 0
        plan = []  # ("raw", key) | ("amaf", name, md, [out_key, ...])

        for k in passthrough_keys:
            sl = f.get_slice(k)
            dtype_str = sl.get_dtype()
            shape = list(sl.get_shape())
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = numel * _DTYPE_BYTES[dtype_str]
            out_header[k] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
            plan.append(("raw", k))

        max_padded_bytes = 0
        for name, md in amaf_meta.items():
            src = md.get("src", "bf16")
            dtype_str = _SRC_ST_DTYPE[src]
            shape = list(md["shape"])
            nbytes = md["n"] * _DTYPE_BYTES[dtype_str]
            max_padded_bytes = max(max_padded_bytes, md["rows"] * _C.K * _DTYPE_BYTES[dtype_str])
            out_keys = [(n + "." if n else "") + "weight" for n in [name] + md.get("tied", [])]
            for ok in out_keys:
                out_header[ok] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, offset + nbytes]}
                offset += nbytes
            plan.append(("amaf", name, md, out_keys))

        header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
        scratch = torch.empty(max_padded_bytes, dtype=torch.uint8, device=device) if max_padded_bytes else None

        try:
            with dest.open("wb") as out_file:
                out_file.write(struct.pack("<Q", len(header_bytes)))
                out_file.write(header_bytes)

                for item in plan:
                    if item[0] == "raw":
                        out_file.write(_tensor_raw_bytes(f.get_tensor(item[1])))
                        continue

                    _, name, md, out_keys = item
                    src = md.get("src", "bf16")
                    dtype = SRC_DTYPE[src]
                    padded = md["rows"] * _C.K
                    out_buf = scratch[: padded * dtype.itemsize].view(dtype)
                    blob_gpu = f.get_tensor(_BLOB_PREFIX + name).to(device)
                    grid = md.get("grid")
                    if grid is not None:
                        base = blob_gpu.data_ptr()
                        parts = tuple(
                            base + o if o is not None else 0
                            for o in (grid["o_sym"], grid["o_scale"], grid["o_offset"], grid["o_table"])
                        )
                        gfmt = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}[dtype]
                        _C.grid_launch(
                            *parts, out_buf.data_ptr(), md["n"], tuple(grid["geom"]),
                            grid["code_min"], grid["neg_zero"], grid["bits"], gfmt, stream.cuda_stream,
                        )
                    else:
                        fmt = FORMATS[(src, dtype)]
                        if src == "i8":
                            lut, off, stream_off = md["offsets"]
                            desc = _C.desc(blob_gpu.data_ptr(), (lut, off, stream_off, 0),
                                           out_buf.data_ptr(), md["slices"], md["rows"], 0, fmt)
                            blocks = (md["slices"] * 32 + BYTE_BLOCK - 1) // BYTE_BLOCK
                            block = BYTE_BLOCK
                            is_byte = True
                        else:
                            desc = _C.desc(blob_gpu.data_ptr(), tuple(md["offsets"]),
                                           out_buf.data_ptr(), md["slices"], md["rows"] // _C.HR, 0, fmt)
                            blocks = (md["slices"] * 32 * _C.HR + 64 - 1) // 64
                            block = 64
                            is_byte = False
                        d_gpu = torch.frombuffer(bytearray(desc), dtype=torch.uint8).to(device)
                        _C.launch(d_gpu.data_ptr(), 1, blocks, block, 0, stream.cuda_stream, is_byte)

                    exc_idx_key = _EXC_IDX_PREFIX + name
                    if exc_idx_key in key_set:
                        idx = f.get_tensor(exc_idx_key).to(device)
                        val = f.get_tensor(_EXC_VAL_PREFIX + name).to(device)
                        out_buf.view(torch.int32 if dtype == torch.float32 else torch.int16).index_copy_(0, idx, val)

                    stream.synchronize()
                    shape = tuple(md["shape"])
                    stride = tuple(md.get("stride") or torch.empty(shape, device="meta").stride())
                    decoded = out_buf[: md["n"]].as_strided(shape, stride).contiguous().cpu()
                    raw = _tensor_raw_bytes(decoded)
                    for _ in out_keys:
                        out_file.write(raw)
        finally:
            del scratch
            torch.cuda.empty_cache()


def _decode_amaf_container(source: Path, dest: Path) -> None:
    try:
        import amafloat
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot load AmaFloat checkpoint {source.name} in Mie-Tela: amafloat-torch is not installed."
        ) from exc

    af = amafloat.AmafFile(source)
    out_header = {}
    if af.metadata:
        out_header["__metadata__"] = af.metadata
    keys = af.keys()
    offset = 0
    for k in keys:
        dtype_str, shape = af._info[k]
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * _DTYPE_BYTES[dtype_str]
        out_header[k] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    with dest.open("wb") as out_file:
        out_file.write(struct.pack("<Q", len(header_bytes)))
        out_file.write(header_bytes)
        for k in keys:
            out_file.write(_tensor_raw_bytes(af.tensor(k)))


_AMAF_MIN_FREE_BYTES = 24 * 1024**3
_AMAF_MAX_CACHE_BYTES = 40 * 1024**3
_AMAF_CRITICAL_FREE_BYTES = 4 * 1024**3
_AMAF_RECENT_PROTECT_SECONDS = 120.0
_LAST_USED: dict[Path, float] = {}
_TELA_PACKED_SUBDIRS = ("text-nvfp4-comfy", "text-w4a16")
_TELA_PACKED_KEY_RE = re.compile(r"^(.*?)(?:-[0-9a-f]{12})?_(?:nvfp4_v\d+|w4g\d+_v\d+)_.*$")


def _default_amaf_cache_dir() -> Path:
    return Path(folder_paths.get_temp_directory()) / "mie-tela-amafloat"


def _default_tela_cache_dir() -> Path:
    configured = os.environ.get("TELA_CACHE", "").strip()
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "tela"


def _touch_lru(target: Path, *, preserve_mtime_ns: int | None = None) -> None:
    _LAST_USED[target] = time.monotonic()
    if preserve_mtime_ns is not None:
        try:
            os.utime(target, ns=(time.time_ns(), preserve_mtime_ns))
        except OSError:
            pass


def _packed_cache_group(path: Path) -> str:
    match = _TELA_PACKED_KEY_RE.match(path.stem)
    return match.group(1) if match else path.stem


def prune_tela_packed_caches(*, cache_root: Path | None = None, keep_per_model: int = 1) -> int:
    """Remove stale or duplicate Tela packed text-encoder caches (text-nvfp4-comfy / text-w4a16)."""
    root = cache_root if cache_root is not None else _default_tela_cache_dir()
    removed = 0
    reclaimed = 0
    for subdir in _TELA_PACKED_SUBDIRS:
        folder = root / subdir
        if not folder.is_dir():
            continue
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        groups: dict[str, list[Path]] = {}
        for entry in entries:
            if not entry.is_file():
                continue
            name = entry.name
            if ".tmp." in name or name.endswith(".tmp"):
                try:
                    size = entry.stat().st_size
                    entry.unlink()
                    removed += 1
                    reclaimed += size
                except OSError:
                    pass
                continue
            if entry.suffix.lower() == ".bin":
                groups.setdefault(_packed_cache_group(entry), []).append(entry)
        for files in groups.values():
            if len(files) <= keep_per_model:
                continue
            try:
                ordered = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
            except OSError:
                continue
            for stale in ordered[max(0, keep_per_model):]:
                try:
                    size = stale.stat().st_size
                    stale.unlink()
                    removed += 1
                    reclaimed += size
                except OSError:
                    continue
    if removed:
        logger.info(
            "[Mie-Tela] Pruned %d stale Tela packed cache file(s) (%.2f GiB).",
            removed, reclaimed / 2**30,
        )
    return removed


def cleanup_disk_caches(
    *,
    amaf_cache_dir: Path | None = None,
    tela_cache_root: Path | None = None,
    remove_tela_packed: bool = True,
) -> int:
    """Delete materialized AmaFloat checkpoints and Tela packed disk caches on shutdown."""
    removed = 0
    reclaimed = 0
    amaf_dir = amaf_cache_dir if amaf_cache_dir is not None else _default_amaf_cache_dir()
    if amaf_dir.is_dir():
        try:
            for entry in list(amaf_dir.iterdir()):
                if not entry.is_file():
                    continue
                if entry.suffix.lower() in (".safetensors", ".tmp") or ".tmp" in entry.name:
                    try:
                        size = entry.stat().st_size
                        entry.unlink()
                        _LAST_USED.pop(entry, None)
                        removed += 1
                        reclaimed += size
                    except OSError as exc:
                        logger.debug("[Mie-Tela] Could not remove %s on shutdown: %s", entry, exc)
            try:
                if not any(amaf_dir.iterdir()):
                    amaf_dir.rmdir()
            except OSError:
                pass
        except OSError:
            pass

    if remove_tela_packed:
        root = tela_cache_root if tela_cache_root is not None else _default_tela_cache_dir()
        for subdir in (*_TELA_PACKED_SUBDIRS, "spill"):
            folder = root / subdir
            if not folder.is_dir():
                continue
            try:
                for entry in list(folder.iterdir()):
                    if not entry.is_file():
                        continue
                    try:
                        size = entry.stat().st_size
                        entry.unlink()
                        removed += 1
                        reclaimed += size
                    except OSError as exc:
                        logger.debug("[Mie-Tela] Could not remove %s on shutdown: %s", entry, exc)
            except OSError:
                continue

    if removed:
        logger.info(
            "[Mie-Tela] Cleaned %d disk cache file(s) on shutdown (%.2f GiB reclaimed).",
            removed, reclaimed / 2**30,
        )
    return removed


def _prune_stale_cache(
    cache_dir: Path,
    *,
    keep: Path,
    min_free_bytes: int = _AMAF_MIN_FREE_BYTES,
    max_cache_bytes: int = _AMAF_MAX_CACHE_BYTES,
) -> None:
    """Remove older materialized AmaFloat checkpoints when disk space is tight or cache exceeds cap."""
    try:
        if not cache_dir.is_dir():
            return
        for orphan in cache_dir.glob("*.tmp"):
            try:
                orphan.unlink()
            except OSError:
                pass
        all_files = [p for p in cache_dir.glob("*.safetensors") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in all_files)
        free_bytes = shutil.disk_usage(cache_dir).free
        if free_bytes >= min_free_bytes and total_bytes <= max_cache_bytes:
            return
        now = time.monotonic()
        entries = sorted(
            (p for p in all_files if p != keep),
            key=lambda p: _LAST_USED.get(p, p.stat().st_atime),
        )
        for stale in entries:
            free_bytes = shutil.disk_usage(cache_dir).free
            if free_bytes >= min_free_bytes and total_bytes <= max_cache_bytes:
                break
            last_used = _LAST_USED.get(stale)
            if (
                last_used is not None
                and (now - last_used) < _AMAF_RECENT_PROTECT_SECONDS
                and free_bytes >= _AMAF_CRITICAL_FREE_BYTES
            ):
                continue
            try:
                size = stale.stat().st_size
                stale.unlink()
                _LAST_USED.pop(stale, None)
                total_bytes = max(0, total_bytes - size)
                logger.info(
                    "[Mie-Tela] Pruned stale AmaFloat cache %s (%.2f GiB) to free disk space.",
                    stale.name, size / 2**30,
                )
            except OSError:
                continue
    except OSError:
        return


def materialize_checkpoint(path: Path, *, cache_dir: Path | None = None) -> Path:
    """Return a standard ``.safetensors`` path for ``path``, decoding AmaFloat files on demand."""
    resolved = Path(path).resolve()
    if not is_amafloat_checkpoint(resolved):
        return resolved

    source_stat = resolved.stat()
    target = _cache_path(resolved, cache_dir)
    with _lock_for(target):
        if target.is_file():
            _touch_lru(target, preserve_mtime_ns=source_stat.st_mtime_ns)
            prune_tela_packed_caches(keep_per_model=1)
            logger.info("[Mie-Tela] Using cached decoded AmaFloat checkpoint: %s", target)
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        _prune_stale_cache(target.parent, keep=target)
        prune_tela_packed_caches(keep_per_model=1)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        t0 = time.monotonic()
        logger.info("[Mie-Tela] Decoding AmaFloat checkpoint %s for Tela...", resolved.name)
        try:
            if resolved.name.lower().endswith(AMAF_SUFFIX):
                _decode_amaf_container(resolved, tmp)
            else:
                _decode_amaf_safetensors(resolved, tmp)
            os.replace(tmp, target)
            _touch_lru(target, preserve_mtime_ns=source_stat.st_mtime_ns)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        logger.info(
            "[Mie-Tela] Decoded %s -> %s (%.2f GiB) in %.1fs",
            resolved.name, target.name, target.stat().st_size / 2**30, time.monotonic() - t0,
        )
        return target


def resolve_checkpoint(selection: str) -> Path:
    """Resolve a ``diffusion_models`` checkpoint selection, materializing AmaFloat files for Tela."""
    if selection.lower().endswith(AMAF_SUFFIX):
        path = _resolve_amaf_path(selection)
    else:
        path = Path(folder_paths.get_full_path_or_raise("diffusion_models", selection)).resolve()
    return materialize_checkpoint(path)
