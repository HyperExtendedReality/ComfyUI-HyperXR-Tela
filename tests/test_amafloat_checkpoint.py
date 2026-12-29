import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from _comfy_stubs import load_plugin_module


amafloat_checkpoint = load_plugin_module("amafloat_checkpoint")
lora_modes = load_plugin_module("lora_modes")


def _write_fake_safetensors(path: Path, header: dict, body: bytes = b"") -> None:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + body)


class AmaFloatCheckpointTest(unittest.TestCase):
    def test_is_amafloat_checkpoint_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain = root / "plain.safetensors"
            _write_fake_safetensors(plain, {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}, b"\0" * 8)
            self.assertFalse(amafloat_checkpoint.is_amafloat_checkpoint(plain))

            amaf_st = root / "model.amaf.safetensors"
            _write_fake_safetensors(
                amaf_st,
                {"__metadata__": {"amafloat": "{}"}, "amaf::w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
                b"\0" * 4,
            )
            self.assertTrue(amafloat_checkpoint.is_amafloat_checkpoint(amaf_st))

            amaf_raw = root / "model.amaf"
            amaf_raw.write_bytes(b"AMAF")
            self.assertTrue(amafloat_checkpoint.is_amafloat_checkpoint(amaf_raw))

    def test_lora_modes_recognizes_amafloat_int8_header(self):
        amaf_meta = {}
        header = {}
        for block in range(50):
            for proj in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                stem = f"blocks.{block}.{proj}"
                amaf_meta[stem] = {"src": "i8", "shape": [5376, 5376]}
                header[f"{stem}.weight_scale"] = {"dtype": "F32", "shape": [5376, 1]}
                header[f"{stem}.comfy_quant"] = {"dtype": "U8", "shape": [72]}
        header["__metadata__"] = {"amafloat": json.dumps(amaf_meta)}
        self.assertEqual(lora_modes._dit_format(header), "INT8")

    def test_materialize_passthrough_for_standard_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "plain.safetensors"
            _write_fake_safetensors(plain, {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}, b"\0" * 8)
            self.assertEqual(amafloat_checkpoint.materialize_checkpoint(plain), plain.resolve())

    def test_materialize_preserves_source_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "qwen3vl.amaf"
            src.write_bytes(b"AMAF")
            fixed_ns = 1_700_000_000_000_000_000
            os.utime(src, ns=(fixed_ns, fixed_ns))
            cache_dir = root / "cache"

            def fake_decode(_src: Path, dest: Path) -> None:
                dest.write_bytes(b"decoded")

            with patch.object(amafloat_checkpoint, "_decode_amaf_container", side_effect=fake_decode), \
                 patch.object(amafloat_checkpoint, "prune_tela_packed_caches", return_value=0):
                out = amafloat_checkpoint.materialize_checkpoint(src, cache_dir=cache_dir)
                self.assertEqual(out.stat().st_mtime_ns, fixed_ns)

    def test_prune_tela_packed_caches_removes_duplicates_and_temps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nvfp4 = root / "text-nvfp4-comfy"
            nvfp4.mkdir()
            old_bin = nvfp4 / "qwen3vl_32b_nvfp4_v1_100_111_vis_pre.bin"
            new_bin = nvfp4 / "qwen3vl_32b-00612d70fea4_nvfp4_v1_100_222_vis_pre.bin"
            tmp_bin = nvfp4 / "qwen3vl_32b_nvfp4_v1_100_333_vis_pre.bin.tmp.1234"
            other_bin = nvfp4 / "other_model_nvfp4_v1_50_111_vis_pre.bin"
            old_bin.write_bytes(b"a" * 16)
            new_bin.write_bytes(b"b" * 16)
            tmp_bin.write_bytes(b"c" * 16)
            other_bin.write_bytes(b"d" * 16)
            os.utime(old_bin, (1000, 1000))
            os.utime(new_bin, (2000, 2000))

            removed = amafloat_checkpoint.prune_tela_packed_caches(cache_root=root, keep_per_model=1)
            self.assertEqual(removed, 2)
            self.assertFalse(old_bin.exists())
            self.assertFalse(tmp_bin.exists())
            self.assertTrue(new_bin.exists())
            self.assertTrue(other_bin.exists())

    def test_prune_stale_cache_enforces_cap_and_protects_recent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            old_file = cache / "old.safetensors"
            recent_file = cache / "recent.safetensors"
            keep_file = cache / "keep.safetensors"
            old_file.write_bytes(b"x" * 100)
            recent_file.write_bytes(b"y" * 100)
            amafloat_checkpoint._LAST_USED[old_file] = time.monotonic() - 600.0
            amafloat_checkpoint._LAST_USED[recent_file] = time.monotonic()
            try:
                amafloat_checkpoint._prune_stale_cache(
                    cache, keep=keep_file, min_free_bytes=0, max_cache_bytes=120,
                )
                self.assertFalse(old_file.exists())
                self.assertTrue(recent_file.exists())
            finally:
                amafloat_checkpoint._LAST_USED.pop(old_file, None)
                amafloat_checkpoint._LAST_USED.pop(recent_file, None)

    def test_cleanup_disk_caches_deletes_amaf_and_tela_packed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            amaf_dir = root / "mie-tela-amafloat"
            amaf_dir.mkdir()
            (amaf_dir / "ckpt-1234567890ab.safetensors").write_bytes(b"ckpt")
            (amaf_dir / "orphan.tmp").write_bytes(b"tmp")

            tela_cache = root / "tela-cache"
            nvfp4 = tela_cache / "text-nvfp4-comfy"
            nvfp4.mkdir(parents=True)
            (nvfp4 / "qwen3vl_nvfp4_v1_1_2_vis_pre.bin").write_bytes(b"packed")

            removed = amafloat_checkpoint.cleanup_disk_caches(
                amaf_cache_dir=amaf_dir, tela_cache_root=tela_cache,
            )
            self.assertEqual(removed, 3)
            self.assertFalse(amaf_dir.exists())
            self.assertEqual(list(nvfp4.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
