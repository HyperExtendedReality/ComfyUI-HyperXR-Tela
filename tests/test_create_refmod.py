from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from _comfy_stubs import load_plugin_module

create = load_plugin_module("create_refmod")
node = create.TelaCreateRefMod


class TestCreateRefMod(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(create.folder_paths, "models_dir", self.root, create=True))
        self.enterContext(patch.object(create, "find_executable", return_value=self.root / "tela"))
        self.enterContext(patch.object(create, "tela_subprocess_env", return_value={}))
        self.enterContext(patch.object(create, "prepare_vram_for_subprocess"))
        self.run_cli = self.enterContext(patch.object(create, "run_output_process", side_effect=self.produce))
        self.image = torch.ones(1, 8, 8, 3)
        self.audio = {"sample_rate": 24000, "waveform": torch.ones(1, 1, 2400)}

    def produce(self, argv, output, *_args, cwd, env):
        self.assertEqual(argv[1], "refmod")
        self.assertEqual(cwd / argv[-1], output)
        self.refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
        output.write_bytes(b"baked")

    def test_auto_ignores_retention_and_prefills_vaes(self):
        names = ["other.safetensors", f"H3/{create.VIDEO_VAE}", create.AUDIO_VAE]
        with patch.object(create.folder_paths, "get_filename_list", return_value=names, create=True):
            defaults = {i.id: i.get("default") for i in node.define_schema().inputs}
        self.assertEqual((defaults["video_vae"], defaults["audio_vae"]), (names[1], names[2]))
        with patch.object(create, "run_output_process", side_effect=self.produce) as run:
            node.execute(filename="a", audio_vae="audio", reference_audio=self.audio, preset="auto", retention=.3)
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("--retention") + 1], "1.0")

    def test_transparent_background_never_reaches_the_encoder(self):
        rgba = torch.zeros(1, 64, 64, 4)
        rgba[..., 0] = 1.0  # Red hidden under full transparency.
        rgba[:, 16:48, 16:48] = 1.0
        for preset, optimize in (("auto", True), ("manual", True), ("manual", False)):
            seen = []

            def produce(argv, output, *args, cwd, env):
                seen.extend(Image.open(argv[i + 1].rsplit(":", 1)[0]).convert("RGB").getpixel((0, 0))
                            for i, flag in enumerate(argv) if flag == "--ref")
                output.write_bytes(b"baked")

            with patch.object(create, "run_output_process", side_effect=produce), \
                    patch.object(create, "find_reference_faces", return_value=[[]]):
                node.execute(filename="a", video_vae="video", reference_images={"ref_image_1": rgba},
                             preset=preset, auto_optimize_images=optimize)
            self.assertEqual(seen, [(0, 0, 0)], (preset, optimize))

    def test_load_image_transparency_is_read_from_the_asset(self):
        import numpy as np
        asset = self.root / "rgba_edge.png"
        arr = np.full((64, 64, 4), 220, dtype=np.uint8)
        arr[:16, :, 3] = 0
        arr[16:32, :, 3] = 128
        arr[32:, :, 3] = 255
        Image.fromarray(arr, mode="RGBA").save(asset)
        with Image.open(asset) as picture:
            rgb = torch.frombuffer(bytearray(picture.convert("RGB").tobytes()), dtype=torch.uint8)
            alpha = torch.frombuffer(bytearray(picture.getchannel("A").tobytes()), dtype=torch.uint8)
            size = (1, picture.height, picture.width)
        image, alpha = rgb.reshape(*size, 3).float() / 255, alpha.reshape(*size, 1).float() / 255
        prompt = {"1": {"class_type": "LoadImage", "inputs": {"image": asset.name}},
                  "2": {"class_type": "MieTelaCreateRefMod",
                        "inputs": {"reference_images.ref_image_1": ["1", 0]}}}
        hidden = SimpleNamespace(prompt=prompt, unique_id="2")
        with patch.object(node, "hidden", hidden, create=True), \
                patch.object(create.folder_paths, "exists_annotated_filepath", return_value=True, create=True), \
                patch.object(create.folder_paths, "get_annotated_filepath", return_value=str(asset), create=True), \
                patch.object(create, "write_pictures", side_effect=ValueError("seen")) as write:
            with self.assertRaisesRegex(ValueError, "seen"):
                node.execute(filename="a", video_vae="video", reference_images={"ref_image_1": image},
                             auto_optimize_images=False)
        sent = write.call_args.args[0]["ref_image_1"]
        clear = alpha[..., 0] == 0
        self.assertTrue(clear.any())
        self.assertEqual(float(sent[clear].max()), 0)
        soft = (alpha[..., 0] > 0) & (alpha[..., 0] < 1)
        self.assertLess(float(sent[soft].mean()), float(image[soft].mean()))  # The light edge halo is gone.
        torch.testing.assert_close(sent, image * alpha)

    def test_standalone_and_direct_options(self):
        schema = node.define_schema()
        self.assertTrue(schema.is_output_node)
        self.assertEqual([o["id"] for o in schema.outputs], ["options", "filename"])
        other = object()
        before = {"refmod_entries": (other,), "vram_budget": "auto"}
        batch = self.image.repeat(2, 1, 1, 1)
        result = node.execute(filename="白猫.safetensors", video_vae="video", audio_vae="audio",
                              reference_images={"ref_image_3": self.image, "ref_image_1": batch},
                              reference_audio=self.audio, options=before, retention=.7, megapixels=.75)
        opts, saved = result.args
        self.assertEqual(saved, "白猫.safetensors")
        self.assertEqual(before["refmod_entries"], (other,))
        self.assertIs(opts["refmod_entries"][0], other)
        entry = opts["refmod_entries"][1]
        self.assertEqual(entry.source, self.root / "refmods" / saved)
        self.assertEqual(entry.source.read_bytes(), b"baked")
        self.assertEqual((entry.strength, entry.copies), (1., 1))
        self.assertEqual([Path(s).name for s in self.refs],
                         ["ref-0.png:0.75mp", "ref-1.png:0.75mp", "ref-2.png:0.75mp", "audio.wav"])
        self.assertFalse(Path(self.refs[-1]).parent.exists())
        cmd, output = self.run_cli.call_args.args[:2]
        self.assertEqual(cmd[cmd.index("--retention") + 1], "0.7")
        self.assertNotIn("--frames", cmd)
        self.assertFalse(output.exists())

    def test_voice_only_and_no_overwrite(self):
        root = self.root / "refmods"
        root.mkdir()
        (root / "voice.safetensors").write_bytes(b"original")
        result = node.execute(filename="voice", audio_vae="audio", reference_audio=self.audio, max_seconds=5)
        self.assertEqual(result.args[1], "voice_001.safetensors")
        self.assertEqual((root / "voice.safetensors").read_bytes(), b"original")
        cmd = self.run_cli.call_args.args[0]
        self.assertNotIn("--video-vae", cmd)
        self.assertEqual(cmd[cmd.index("--max-seconds") + 1], "5")

    def test_video_only_and_batch_video(self):
        for source in (object(), self.image):
            with patch.object(create, "upright_video_source", return_value=self.root / "film.mp4"), \
                    patch.object(load_plugin_module("cli_media"), "_components_to_file") as export:
                node.execute(filename="motion", reference_video=source, video_vae="video", max_frames=22,
                             dedup_threshold=0.0)
                cmd = self.run_cli.call_args.args[0]
                self.assertNotIn("--audio-vae", cmd)
                self.assertEqual(cmd[cmd.index("--frames") + 1], "22")
                self.assertEqual(len(self.refs), 1)
                if isinstance(source, torch.Tensor):
                    self.assertEqual(export.call_args.args[0].frame_rate, 24)
                    self.assertTrue(self.refs[0].endswith("video.mkv:1mp"))

    def test_no_escape_and_missing_inputs(self):
        for name in ("", "../escape", "a/b", "a\\b", "C:voice", ".safetensors", "a\x00b"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "filename"):
                node.execute(filename=name, reference_audio=self.audio, audio_vae="audio")
        for kwargs, message in [({}, "Connect"), ({"reference_audio": self.audio}, "Audio VAE"),
                                ({"reference_images": {"ref_image_0": self.image}}, "Video VAE"),
                                ({"reference_video": self.image, "retention": 2}, "retention")]:
            with self.assertRaisesRegex(ValueError, message):
                node.execute(filename="a", **kwargs)
        self.run_cli.assert_not_called()

    def test_failure_never_publishes_partial_file(self):
        def fail(*args, **kwargs):
            self.produce(*args, **kwargs)
            raise RuntimeError("upstream error")
        self.run_cli.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "upstream error"):
            node.execute(filename="bad", reference_images={"ref_image_0": self.image}, video_vae="video")
        self.assertFalse(self.run_cli.call_args.args[1].exists())
        self.assertFalse((self.root / "refmods").exists())

    def test_subfolder_and_cli_flags(self):
        result = node.execute(
            filename="hero",
            subfolder="celebs/action",
            reference_images={"ref_image_0": self.image},
            video_vae="video",
            concept_type="identity",
            description="lead actor",
            dtype="f16",
        )
        saved = result.args[1]
        self.assertEqual(saved, "hero.safetensors")
        self.assertTrue((self.root / "refmods" / "celebs" / "action" / saved).is_file())
        cmd = self.run_cli.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--concept") + 1], "identity")
        self.assertEqual(cmd[cmd.index("--description") + 1], "lead actor")
        self.assertEqual(cmd[cmd.index("--dtype") + 1], "f16")

    def test_subfolder_rejects_escape(self):
        for bad in ("../escape", "/abs", "a/../b", "graph_presets", "C:/win", ".hidden"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                node.execute(filename="a", subfolder=bad, reference_audio=self.audio, audio_vae="audio")

    def test_causal_frame_alignment_and_aspect_grid(self):
        self.assertEqual(create.snap_causal_frames(0), 0)
        self.assertEqual(create.snap_causal_frames(3), 1)
        self.assertEqual(create.snap_causal_frames(5), 5)
        self.assertEqual(create.snap_causal_frames(16), 5)
        self.assertEqual(create.snap_causal_frames(25), 22)
        self.assertEqual(create.snap_causal_frames(39), 39)
        self.assertEqual(create.aspect_grid(16, 64, 32), (16, 8))
        self.assertEqual(create.aspect_grid(16, 32, 64), (8, 16))
        self.assertEqual(create.aspect_grid(16, 64, 64), (16, 16))

    def test_postprocess_compress_refine_and_dtype_savings(self):
        import json
        from safetensors.torch import save_file
        torch.manual_seed(0)
        z_img = torch.randn(1, 24, 1, 16, 12)
        z_aud = torch.randn(1, 32, 2, 40)
        p_f32 = self.root / "f32.safetensors"
        p_opt = self.root / "opt.safetensors"
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [{"kind": "image"}, {"kind": "audio"}],
        }
        save_file({"ref_0": z_img, "ref_1": z_aud}, str(p_f32), metadata={"refmod_meta": json.dumps(meta)})
        save_file({"ref_0": z_img, "ref_1": z_aud}, str(p_opt), metadata={"refmod_meta": json.dumps(meta)})
        pooled_only = torch.nn.functional.adaptive_avg_pool3d(z_img, (1, 8, 6))
        up_base = torch.nn.functional.interpolate(pooled_only, size=(1, 16, 12), mode="trilinear", align_corners=False)
        mse_base = float(torch.nn.functional.mse_loss(up_base, z_img))

        summary = create.postprocess_refmod_bundle(
            p_opt, mode="compressed", pool_size=8, refinement_steps=60,
            dtype="f16", curve="fade_in", concept_type="identity", description="test",
            device=torch.device("cpu"),
        )
        self.assertEqual(summary["counts"], {"image": 1, "video": 0, "audio": 1})
        self.assertLess(p_opt.stat().st_size, p_f32.stat().st_size)
        _, out_meta, members, tensors, _ = create._read_bundle(p_opt)
        self.assertEqual(tensors[0].dtype, torch.float16)
        self.assertEqual(tensors[1].dtype, torch.float32)
        self.assertEqual(tuple(tensors[0].shape), (1, 24, 1, 8, 6))
        up_opt = torch.nn.functional.interpolate(tensors[0].float(), size=(1, 16, 12), mode="trilinear", align_corners=False)
        mse_opt = float(torch.nn.functional.mse_loss(up_opt, z_img))
        self.assertLess(mse_opt, mse_base)
        self.assertEqual(members[0]["concept_type"], "identity")
        self.assertEqual(json.loads(members[0]["refmod_config"])["curve"], "fade_in")

    def test_postprocess_mask_dedup_multiplier_and_budget(self):
        import json
        from safetensors.torch import save_file
        # Create a 5-frame video where frames 1 and 2 are duplicates of frame 0.
        f0 = torch.randn(1, 24, 1, 8, 8)
        f3 = f0 + 2.0
        f4 = f0 - 2.0
        z_vid = torch.cat([f0, f0.clone(), f0.clone(), f3, f4], dim=2)
        p = self.root / "vid.safetensors"
        meta = {"kind": "video", "latent_t": 5, "latent_h": 8, "latent_w": 8}
        save_file({"latent": z_vid}, str(p), metadata={"refmod_meta": json.dumps(meta)})

        # Mask keeps top-left corner, blurs rest on-manifold (not zero).
        mask = torch.zeros(1, 8, 8)
        mask[:, :4, :4] = 1.0
        summary = create.postprocess_refmod_bundle(
            p, dtype="f16", mask=mask, background_retention=0.0,
            dedup_threshold=0.02, multiplier=2, max_tokens=0,
        )
        # 5 frames -> 3 unique after dedup -> 6 after multiplier x2.
        self.assertEqual(summary["dropped_frames"], 2)
        _, _, _, tensors, _ = create._read_bundle(p)
        self.assertEqual(tuple(tensors[0].shape), (1, 24, 6, 8, 8))
        # Token budget error policy.
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            create.postprocess_refmod_bundle(p, dtype="f16", max_tokens=16, budget_policy="error")
        # Token budget truncate policy (16 tokens/frame -> max_tokens=32 keeps 2 frames).
        summary2 = create.postprocess_refmod_bundle(p, dtype="f16", dedup_threshold=0.0, max_tokens=32, budget_policy="truncate")
        self.assertLessEqual(summary2["tokens"], 32)

    def test_postprocess_merge_stack_motion_only_audio_budget_and_3part_curve(self):
        import json
        from safetensors.torch import save_file
        torch.manual_seed(1)
        z1 = torch.randn(1, 24, 1, 8, 8)
        z2 = torch.randn(1, 24, 1, 8, 8)
        z_aud = torch.randn(1, 32, 2, 20)  # 40 audio tokens
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [{"kind": "image"}, {"kind": "image"}, {"kind": "audio"}],
        }
        # Merge mode: combines 2 images into 1 compressed latent + preserves audio, applies 3-part curve & audio budget.
        p_merge = self.root / "merge.safetensors"
        save_file({"ref_0": z1, "ref_1": z2, "ref_2": z_aud}, str(p_merge), metadata={"refmod_meta": json.dumps(meta)})
        summary = create.postprocess_refmod_bundle(
            p_merge, mode="compressed", pool_size=4, refinement_steps=40,
            multi_ref_mode="merge", curve_direction="concept_at_middle", curve_shape="sigmoid", curve_value=0.8,
            max_tokens=20, budget_policy="truncate", dtype="f16", device=torch.device("cpu"),
        )
        self.assertLessEqual(summary["tokens"], 20)
        self.assertEqual(summary["counts"], {"image": 1, "video": 0, "audio": 1})
        _, _, members, tensors, _ = create._read_bundle(p_merge)
        self.assertEqual(tuple(tensors[0].shape), (1, 24, 1, 4, 4))
        self.assertEqual(json.loads(members[0]["refmod_config"])["curve"], ["concept_at_middle", "sigmoid", 0.8])
        # Audio was trimmed to fit remaining budget (20 - 4 visual = 16 -> 8 audio frames).
        self.assertLessEqual(tensors[1].shape[-1], 8)

        # Stack mode: concatenates 2 images along time into a 2-frame video + preserves audio.
        p_stack = self.root / "stack.safetensors"
        save_file({"ref_0": z1, "ref_1": z2, "ref_2": z_aud}, str(p_stack), metadata={"refmod_meta": json.dumps(meta)})
        summary_s = create.postprocess_refmod_bundle(
            p_stack, multi_ref_mode="stack", dedup_threshold=0.0, dtype="f16",
        )
        self.assertEqual(summary_s["counts"], {"image": 0, "video": 1, "audio": 1})
        _, _, _, s_tensors, _ = create._read_bundle(p_stack)
        self.assertEqual(tuple(s_tensors[0].shape), (1, 24, 2, 8, 8))

        # Motion-only mode on multi-frame latent strips static frames to T-1 temporal deltas.
        p_mot = self.root / "mot.safetensors"
        z_vid = torch.randn(1, 24, 4, 8, 8)
        save_file({"latent": z_vid}, str(p_mot), metadata={"refmod_meta": json.dumps({"kind": "video"})})
        create.postprocess_refmod_bundle(p_mot, motion_only=True, dedup_threshold=0.0, dtype="f16")
        _, _, _, m_tensors, _ = create._read_bundle(p_mot)
        self.assertEqual(tuple(m_tensors[0].shape), (1, 24, 3, 8, 8))

    def test_preset_and_pixel_motion_only_execute(self):
        vid = torch.rand(4, 8, 8, 3)
        with patch.object(load_plugin_module("cli_media"), "_components_to_file") as export:
            # Mock postprocess since CLI mock writes dummy bytes.
            with patch.object(create, "postprocess_refmod_bundle", return_value={"counts": {"image": 0, "video": 1, "audio": 0}, "tokens": 64, "size_mb": 0.1, "dtypes": ["F16"]}) as pp:
                node.execute(filename="mov", reference_video=vid, video_vae="video",
                             preset="style_compact", motion_only=True)
                self.assertEqual(export.call_args.args[0].images.shape[0], 3)
                self.assertEqual(pp.call_args.kwargs["mode"], "compressed")
                self.assertEqual(pp.call_args.kwargs["pool_size"], 8)
                self.assertEqual(pp.call_args.kwargs["refinement_steps"], 150)
                self.assertFalse(pp.call_args.kwargs["motion_only"])
                self.assertEqual(pp.call_args.kwargs["edge_weight"], 0.15)

    def test_optimize_reference_image_constant_untouched(self):
        solid = torch.full((32, 32, 3), 0.5)
        opt, stats = create.optimize_reference_image(solid, target_megapixels=1.0)
        self.assertEqual(stats, {"resized": False, "contrast": False, "sharpened": False})
        self.assertTrue(torch.allclose(opt, solid))

    def test_optimize_reference_image_lanczos_32px_aspect_and_sharpening(self):
        # 1920x1080 (2.07 MP) with fine dark detail line down the center.
        img = torch.full((1080, 1920, 3), 0.6)
        img[400:680, 956:964, :] = 0.25
        opt, stats = create.optimize_reference_image(img, target_megapixels=1.0)
        self.assertTrue(stats["resized"])
        self.assertTrue(stats["sharpened"])
        h, w, c = opt.shape
        self.assertEqual(c, 3)
        # H3 requires 32px alignment and area <= target_mp so Tela never double-resizes.
        self.assertEqual((h % 32, w % 32), (0, 0))
        self.assertLessEqual(h * w, 1_000_000)
        # Aspect ratio preserved within 1% so facial proportions never distort.
        self.assertAlmostEqual(w / h, 1920 / 1080, delta=0.02)

    def test_optimize_reference_image_contrast_hue_and_well_exposed_guard(self):
        # Severely flat warm skin-tone portrait (span ~0.22 < 0.55): gentle rescue without clipping or hue shift.
        grad = torch.linspace(0.38, 0.60, 64).view(1, 64, 1).expand(64, 64, 1)
        flat_skin = torch.cat([grad * 1.2, grad * 0.9, grad * 0.7], dim=-1).clamp(0, 1)
        opt, stats = create.optimize_reference_image(flat_skin, target_megapixels=1.0)
        self.assertTrue(stats["contrast"])
        self.assertGreater(float(create._luma(opt).std()), float(create._luma(flat_skin).std()))
        # Exact skin-tone RGB ratio preserved.
        ratio_before = flat_skin[32, 32, 0] / flat_skin[32, 32, 2]
        ratio_after = opt[32, 32, 0] / opt[32, 32, 2]
        self.assertAlmostEqual(float(ratio_after), float(ratio_before), delta=0.005)
        self.assertLessEqual(float(opt.amax()), 1.0)

        # Well-exposed portrait (span ~0.85 >= 0.55): contrast rescue MUST NOT trigger.
        wide = torch.linspace(0.08, 0.92, 64).view(1, 64, 1).expand(64, 64, 3)
        _, stats_wide = create.optimize_reference_image(wide, target_megapixels=1.0)
        self.assertFalse(stats_wide["contrast"])

    def test_optimize_reference_image_edge_cases_and_sanitization(self):
        # NaN/Inf sanitization, grayscale 2D, 1-channel, 2-channel, and 4-channel RGBA.
        noisy = torch.full((32, 32, 3), 0.5)
        noisy[0, 0, 0] = float("nan")
        noisy[0, 1, 1] = float("inf")
        noisy[0, 2, 2] = float("-inf")
        opt, _ = create.optimize_reference_image(noisy, target_megapixels=1.0)
        self.assertTrue(torch.isfinite(opt).all())
        self.assertEqual(tuple(opt.shape), (32, 32, 3))

        for shape in ((16, 16), (16, 16, 1), (16, 16, 2), (16, 16, 4)):
            out, _ = create.optimize_reference_image(torch.full(shape, 0.4), target_megapixels=1.0)
            self.assertEqual(tuple(out.shape), (16, 16, 3))

        # Dark shadow pixels must not blow up during contrast rescue.
        flat_dark = torch.full((32, 32, 3), 0.4)
        flat_dark[:16, :, :] = 0.25
        flat_dark[0, 0, :] = 0.002
        opt_dark, _ = create.optimize_reference_image(flat_dark, target_megapixels=1.0)
        self.assertLess(float(opt_dark[0, 0].amax()), 0.01)

    def test_auto_optimize_images_flag_toggle(self):
        with patch.object(create, "write_optimized_pictures", wraps=create.write_optimized_pictures) as opt_fn:
            node.execute(filename="opt_on", video_vae="video",
                         reference_images={"ref_image_0": self.image})
            opt_fn.assert_called_once()
            opt_fn.reset_mock()
            node.execute(filename="opt_off", video_vae="video",
                         reference_images={"ref_image_0": self.image},
                         auto_optimize_images=False)
            opt_fn.assert_not_called()

    def test_identity_voice_concept_and_trigger_phrase_on_visual_and_audio(self):
        import json
        from safetensors.torch import save_file
        replay = load_plugin_module("refmod_replay")

        schema = node.define_schema()
        inputs_by_id = {inp["id"]: inp for inp in schema.inputs}
        self.assertIn("identity_voice", inputs_by_id["concept_type"]["options"])
        self.assertEqual(inputs_by_id["description"]["display_name"], "Trigger Phrase")
        self.assertIn("identity_compact", inputs_by_id["preset"]["options"])
        self.assertIn("consolidate", inputs_by_id["multi_ref_mode"]["options"])

        # Fast-path stamping (no postprocess) must stamp trigger_phrase & concept_type on both visual and audio.
        p_direct = self.root / "direct.safetensors"
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [{"kind": "image"}, {"kind": "audio"}],
        }
        save_file(
            {"ref_0": torch.randn(1, 24, 1, 8, 8), "ref_1": torch.randn(1, 32, 2, 20)},
            str(p_direct),
            metadata={"refmod_meta": json.dumps(meta)},
        )
        create._stamp_bundle_metadata(p_direct, concept_type="identity_voice", trigger_phrase="Alice Vance")
        _, out_meta, members, _, _ = create._read_bundle(p_direct)
        self.assertEqual(out_meta["concept_type"], "identity_voice")
        self.assertEqual(out_meta["trigger_phrase"], "Alice Vance")
        for m in members:
            self.assertEqual(m["concept_type"], "identity_voice")
            self.assertEqual(m["trigger_phrase"], "Alice Vance")
            self.assertEqual(m["description"], "Alice Vance")
        summary = create.inspect_refmod_summary(p_direct)
        self.assertEqual(summary["concept_type"], "identity_voice")
        self.assertEqual(summary["trigger_phrase"], "Alice Vance")
        hints = replay.format_refmod_hints([create.RefMod(p_direct, 1.0, 1)])
        self.assertIn("concept=identity_voice", hints)
        self.assertIn("trigger: Alice Vance", hints)
        self.assertEqual(hints.count("Alice Vance"), 1)

    def test_identity_compact_preset_and_consolidate_multiview_fusion(self):
        import json
        from safetensors.torch import save_file

        # identity_compact uses 100% direct on-manifold encode (no destructive latent pooling/Adam)
        # and preserves lossless FP32 audio alongside F16 visual latents.
        def produce_bundle(argv, output, *_args, cwd, env):
            refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            members, tensors = [], {}
            for idx, ref in enumerate(refs):
                if ref.endswith(".wav"):
                    members.append({"kind": "audio"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 32, 2, 24, dtype=torch.float32)
                else:
                    members.append({"kind": "image"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 24, 1, 32, 32, dtype=torch.float32)
            save_file(tensors, str(output), metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "members": members,
            })})

        with patch.object(create, "run_output_process", side_effect=produce_bundle) as run, \
                patch.object(create, "find_reference_faces", return_value=[[]]):
            result = node.execute(
                filename="alice_persona",
                reference_images={"ref_image_0": self.image},
                reference_audio=self.audio,
                video_vae="video",
                audio_vae="audio",
                concept_type="identity_voice",
                description="Alice Vance",
                preset="identity_compact",
            )
        argv = run.call_args.args[0]
        # CLI receives f32 when audio is present so audio stays lossless f32 while visuals convert to f16.
        self.assertEqual(argv[argv.index("--dtype") + 1], "f32")
        saved = result.args[0]["refmod_entries"][-1].source
        _, _, members, tensors, _ = create._read_bundle(saved)
        self.assertEqual(tensors[0].dtype, torch.float16)
        self.assertEqual(tensors[1].dtype, torch.float32)
        for m in members:
            self.assertEqual(m["concept_type"], "identity_voice")
            self.assertEqual(m["trigger_phrase"], "Alice Vance")

        # Manual consolidate mode: 4 similar front-face latents + 1 distinct angle + 1 audio.
        torch.manual_seed(7)
        front_base = torch.randn(1, 24, 1, 16, 16)
        front_1 = front_base + 0.08 * torch.randn_like(front_base)
        front_2 = create._shift_2d(front_base, 1, -1) + 0.08 * torch.randn_like(front_base)
        front_3 = front_base * 0.98 + 0.10 * torch.randn_like(front_base)
        side_profile = torch.randn(1, 24, 1, 16, 16)
        voice = torch.randn(1, 32, 2, 24)

        p_raw = self.root / "raw_5img.safetensors"
        p_cons = self.root / "cons_5img.safetensors"
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [{"kind": "image"} for _ in range(5)] + [{"kind": "audio"}],
        }
        raw_tensors = {
            "ref_0": front_base,
            "ref_1": front_1,
            "ref_2": front_2,
            "ref_3": front_3,
            "ref_4": side_profile,
            "ref_5": voice,
        }
        save_file(raw_tensors, str(p_raw), metadata={"refmod_meta": json.dumps(meta)})
        save_file(raw_tensors, str(p_cons), metadata={"refmod_meta": json.dumps(meta)})

        summary = create.postprocess_refmod_bundle(
            p_cons,
            mode="compressed",
            pool_size=8,
            refinement_steps=50,
            multi_ref_mode="consolidate",
            dtype="f16",
            concept_type="identity_voice",
            description="Alice Vance",
            device=torch.device("cpu"),
        )
        # 4 similar front views consolidated into 1 + 1 distinct side profile = 2 image views + 1 audio.
        self.assertEqual(summary["counts"], {"image": 2, "video": 0, "audio": 1})
        self.assertEqual(summary["consolidated_refs"], 3)
        self.assertLess(p_cons.stat().st_size, p_raw.stat().st_size * 0.35)
        _, _, members, tensors, _ = create._read_bundle(p_cons)
        self.assertEqual(len(members), 3)
        self.assertEqual(tensors[0].dtype, torch.float16)
        self.assertEqual(tensors[1].dtype, torch.float16)
        self.assertEqual(tensors[2].dtype, torch.float32)
        for m in members:
            self.assertEqual(m["concept_type"], "identity_voice")
            self.assertEqual(m["trigger_phrase"], "Alice Vance")
            self.assertEqual(m["description"], "Alice Vance")

    def test_refine_constant_zero_variance_latent_stays_finite(self):
        z_const = torch.full((1, 24, 1, 8, 8), 0.5)
        z_small = torch.full((1, 24, 1, 4, 4), 0.5)
        out = create.refine_compressed_latent(z_small, z_const, steps=20, device=torch.device("cpu"))
        self.assertTrue(torch.isfinite(out).all())
        out_m = create.refine_compressed_latent_multi(
            z_small, [z_const, z_const.clone()], steps=20, device=torch.device("cpu"),
        )
        self.assertTrue(torch.isfinite(out_m).all())

    def test_auto_views_remove_copies_and_fit_any_count(self):
        torch.manual_seed(3)
        def view(size=1024):
            coarse = torch.rand(1, 3, 8, 8)
            return torch.nn.functional.interpolate(coarse, size=(size, size), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)

        photo = view()
        smaller = torch.nn.functional.interpolate(photo.movedim(-1, 0)[None], size=(512, 512), mode="area")[0].movedim(0, -1)
        views, copies = create.plan_reference_views([photo, smaller, photo.clone(), view(256)])
        self.assertEqual(copies, 2)
        self.assertEqual(len(views), 2)
        # The original wins over a smaller copy with crisp pixels.
        crisp = (torch.rand(1024, 1024, 3) * 0.2 + photo * 0.8)
        crisp_small = torch.nn.functional.interpolate(crisp.movedim(-1, 0)[None], size=(256, 256), mode="bicubic", antialias=True)[0].movedim(0, -1)
        self.assertEqual([i for i, *_ in create.plan_reference_views([crisp_small, crisp])[0]], [1])
        # Small images are never enlarged, whatever budget is left.
        self.assertEqual(views[-1], (3, (256, 256), None))

        for count in (1, 5, 12, 40):
            views, copies = create.plan_reference_views([view(640) for _ in range(count)])
            tokens = sum(h * w // 1024 for _, (h, w), _ in views)
            self.assertEqual(copies, 0)
            self.assertLessEqual(tokens, create.AUTO_IMAGE_TOKENS)
            # Never starves views into blurry thumbnails: every view keeps crisp resolution.
            self.assertTrue(all(h * w // 1024 >= 384 for _, (h, w), _ in views))
            self.assertEqual([i for i, *_ in views], sorted(i for i, *_ in views))
        views, _ = create.plan_reference_views([view(64) for _ in range(60)])
        self.assertEqual(len(views), 60)  # Small images fit the budget, so none is skipped.
        self.assertEqual(create._token_size(1080, 1920, 1000), (736, 1312))

    def test_identity_views_put_crisp_3d_faces_first_and_never_starve(self):
        torch.manual_seed(5)
        def view(size=1024):
            return torch.nn.functional.interpolate(torch.rand(1, 3, 8, 8), size=(size, size), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)

        small_face, portrait = (100, 340, 400, 640), (100, 900, 100, 900)
        # When a portrait is already present alongside full-body shots, ALL 3 originals are kept (no redundant crop)
        # and the portrait is placed FIRST.
        plans, _ = create.plan_identity_views(
            [view(), view(), view()], profile="identity_hq", faces=[[small_face], [], [portrait]],
        )
        self.assertEqual([p[0] for p in plans], [2, 0, 1])
        self.assertTrue(plans[0][3])
        self.assertTrue(all(p[2] is None for p in plans))

        # When ZERO portraits are supplied (only full-body shots with small faces), up to 2 crisp supplementary
        # face crops are added first (capped <= 1.5x upscale) while STILL keeping 100% of all 25 full-body photos!
        many = [view(1024) for _ in range(25)]
        for profile in ("identity_hq", "identity_compact"):
            plans, _ = create.plan_identity_views(many, profile=profile, faces=[[small_face]] * 25)
            cu = [p for p in plans if p[3]]
            body = [p for p in plans if not p[3]]
            self.assertGreaterEqual(len(cu), 1)
            self.assertLessEqual(len(cu), create.IDENTITY_PROFILES[profile]["max_suppl_crops"])
            # Supplementary crop of 240px face is capped <= 1.5x (360px -> 384px max), never over-upscaled.
            self.assertLessEqual(cu[0][1][0], 384)
            # ZERO user images cut out: all 25 original full-body shots preserved at crisp on-manifold resolution!
            self.assertEqual(len(body), 25)
            self.assertEqual(sorted(p[0] for p in body), list(range(25)))
            self.assertTrue(all(h * w // 1024 >= create.IDENTITY_PROFILES[profile]["view_min_tokens"] for _, (h, w), _, _ in body))

        # 3D pose-binned ordering places frontal anchor #0 FIRST, then distinct 3D angles, keeping ALL 10 portraits!
        ten_portraits = [view(1024) for _ in range(10)]
        poses = {
            (0, 0): {"pose": (0.0, -30.0, 0.0), "embedding": None},   # left_34
            (1, 0): {"pose": (0.0, -28.0, 0.0), "embedding": None},   # extra left_34
            (2, 0): {"pose": (0.0, 2.0, 0.0), "embedding": None},     # front
            (3, 0): {"pose": (0.0, 32.0, 0.0), "embedding": None},    # right_34
            (4, 0): {"pose": (0.0, -55.0, 0.0), "embedding": None},   # left_profile
            (5, 0): {"pose": (0.0, 58.0, 0.0), "embedding": None},    # right_profile
            (6, 0): {"pose": (22.0, 1.0, 0.0), "embedding": None},    # tilt
            (7, 0): {"pose": (0.0, 4.0, 0.0), "embedding": None},     # extra front
            (8, 0): {"pose": (0.0, 30.0, 0.0), "embedding": None},    # extra right_34
            (9, 0): {"pose": (0.0, -3.0, 0.0), "embedding": None},    # extra front
        }
        plans_3d, _ = create.plan_identity_views(
            ten_portraits, profile="identity_compact", faces=[[portrait]] * 10, face_3d=poses,
        )
        self.assertEqual(len(plans_3d), 10)  # All 10 portraits kept, zero cut out!
        self.assertIn(plans_3d[0][0], (2, 7, 9))  # Frontal bin anchor must be member #0!
        lead_bins = {create._face_pose_bin(poses[(p[0], 0)]["pose"]) for p in plans_3d[:6]}
        self.assertTrue({"front", "left_34", "right_34", "left_profile", "right_profile"}.issubset(lead_bins))

        # A tiny portrait is gently enlarged to 256px so the H3 VAE preserves eyes.
        tiny = torch.rand(128, 128, 3)
        plans_tiny, _ = create.plan_identity_views([tiny], profile="identity_hq", faces=[[(0, 128, 0, 128)]])
        self.assertEqual(len(plans_tiny), 1)
        self.assertEqual(plans_tiny[0][1], (256, 256))

    def test_close_ups_follow_their_mask_and_are_read_first_by_face_refine(self):
        import json
        from safetensors.torch import save_file
        replay = load_plugin_module("refmod_replay")
        picture = torch.rand(1, 512, 512, 3)
        mask = torch.zeros(1, 64, 64)
        mask[:, :, 32:] = 1
        box = (100, 260, 256, 416)

        def produce(argv, output, *_args, cwd, env):
            refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            save_file({f"ref_{i}": torch.randn(1, 24, 1, 10 - 2 * i, 10 - 2 * i) for i in range(len(refs))}, str(output),
                      metadata={"refmod_meta": json.dumps({"kind": "bundle", "_format_version": 5,
                                                           "members": [{"kind": "image"} for _ in refs]})})

        post = create.postprocess_refmod_bundle
        for given in (None, mask):
            with patch.object(create, "find_reference_faces", return_value=[[box]]), \
                    patch.object(create, "run_output_process", side_effect=produce), \
                    patch.object(create, "postprocess_refmod_bundle", side_effect=post) as run:
                result = node.execute(filename="face", video_vae="video", preset="identity_hq", mask=given,
                                      reference_images={"ref_image_0": picture})
            path = result.args[0]["refmod_entries"][-1].source
            _, _, members, _, _ = create._read_bundle(path)
            # Close-up is member 0 (FIRST!) and tagged face close-up; full view is member 1.
            self.assertEqual([create.CLOSE_UP_TAG in (m.get("tags") or []) for m in members], [True, False])
            first = next(iter(replay._members(path, cache=False, max_members=1)))
            self.assertEqual(first[1].shape[-1], 10)
        masks = run.call_args.kwargs["mask"]
        self.assertGreater(float(masks[0].mean()), .99)
        self.assertAlmostEqual(float(masks[1].mean()), .5, places=5)

        with patch.object(create, "find_reference_faces") as find:
            node.execute(filename="style", video_vae="video", preset="identity_hq", concept_type="style",
                         reference_images={"ref_image_0": picture})
            find.assert_not_called()

    def test_identity_presets_ignore_hidden_values_and_migrate_legacy_auto(self):
        pictures = torch.stack([torch.zeros(64, 64, 3), torch.zeros(64, 64, 3), torch.ones(64, 64, 3)])
        masks = torch.stack([torch.full((8, 8), v) for v in (.1, .2, .3)])
        summary = {"counts": {"image": 2, "video": 0, "audio": 0}, "tokens": 8, "size_mb": .1, "dtypes": ["F16"]}
        for preset in ("identity_hq", "identity_compact", "auto"):
            with patch.object(create, "postprocess_refmod_bundle", return_value=summary) as post, \
                    patch.object(create, "find_reference_faces", return_value=[[], [], []]):
                node.execute(filename="id", reference_images={"ref_image_0": pictures}, video_vae="video", mask=masks,
                             preset=preset, megapixels=.01, mode="compressed", max_tokens=4, curve="fade_in", dtype="f32")
            self.assertEqual(len(self.refs), 2)
            self.assertTrue(all(ref.endswith(":max") for ref in self.refs))
            settings = post.call_args.kwargs
            self.assertEqual((settings["mode"], settings["max_tokens"], settings["curve"], settings["dtype"]), ("encode", 0, "none", "f16"))
            self.assertEqual(settings["mask"].shape[0], 2)
            self.assertAlmostEqual(float(settings["mask"][1, 0, 0]), .3, places=5)

        inputs = {i["id"]: i for i in node.define_schema().inputs}
        self.assertNotIn("auto", inputs["preset"]["options"])
        self.assertEqual(inputs["preset"]["default"], "identity_hq")
        # Requests saved before presets existed omit preset and default to manual settings.
        node.execute(filename="old", reference_images={"ref_image_0": pictures}, video_vae="video", megapixels=.5)
        self.assertEqual(len(self.refs), 3)
        self.assertTrue(self.refs[0].endswith(":0.5mp"))

    def test_auto_detects_and_extracts_audio_from_reference_video(self):
        from fractions import Fraction
        import av
        import numpy as np

        def make_video(path, *, tone_amp=0.25, with_audio=True):
            with av.open(str(path), "w", format="matroska") as container:
                v = container.add_stream("ffv1", rate=24)
                v.width, v.height, v.pix_fmt = 32, 32, "bgr0"
                a = None
                if with_audio:
                    a = container.add_stream("pcm_f32le", rate=32000)
                    a.layout = "stereo"
                for idx in range(6):
                    vf = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 120, dtype=np.uint8), format="rgb24")
                    vf.pts, vf.time_base = idx, Fraction(1, 24)
                    container.mux(v.encode(vf))
                if a is not None:
                    t = np.arange(8000, dtype=np.float32) / 32000.0
                    wave_data = (tone_amp * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
                    stereo = np.stack([wave_data, wave_data], axis=0)
                    af = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
                    af.sample_rate, af.pts, af.time_base = 32000, 0, Fraction(1, 32000)
                    container.mux(a.encode(af))
                    container.mux(a.encode())
                container.mux(v.encode())

        vid_with_sound = self.root / "talking.mkv"
        vid_silent = self.root / "silent.mkv"
        vid_no_audio = self.root / "visual_only.mkv"
        make_video(vid_with_sound, tone_amp=0.3, with_audio=True)
        make_video(vid_silent, tone_amp=0.0, with_audio=True)
        make_video(vid_no_audio, with_audio=False)
        fake_video = SimpleNamespace(get_duration=lambda: 0.25)

        import json
        from safetensors.torch import save_file

        def produce_video_bundle(argv, output, *_args, cwd, env):
            self.refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            members, tensors = [], {}
            for idx, ref in enumerate(self.refs):
                if ref.endswith(".wav"):
                    members.append({"kind": "audio"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 32, 2, 10, dtype=torch.float32)
                else:
                    members.append({"kind": "video"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 24, 2, 8, 8, dtype=torch.float32)
            meta = {"_format_version": 5, "kind": "bundle", "members": members} if len(members) > 1 else members[0]
            out_t = tensors if len(members) > 1 else {"latent": tensors["ref_0"]}
            save_file(out_t, str(output), metadata={"refmod_meta": json.dumps(meta)})

        # Video with audible track automatically adds lossless FP32 audio alongside F16 video.
        with patch.object(create, "upright_video_source", return_value=vid_with_sound), \
                patch.object(create, "run_output_process", side_effect=produce_video_bundle) as run:
            res = node.execute(filename="talk", reference_video=fake_video, video_vae="video", audio_vae="audio",
                               preset="identity_hq")
        cmd = run.call_args.args[0]
        self.assertIn("--audio-vae", cmd)
        self.assertEqual(cmd[cmd.index("--dtype") + 1], "f32")
        self.assertEqual(len(self.refs), 2)
        self.assertTrue(self.refs[1].endswith("video_audio.wav"))
        saved_path = res.args[0]["refmod_entries"][-1].source
        _, _, members, tensors, _ = create._read_bundle(saved_path)
        self.assertEqual([m["kind"] for m in members], ["video", "audio"])
        self.assertEqual(tensors[0].dtype, torch.float16)
        self.assertEqual(tensors[1].dtype, torch.float32)

        # Silent audio track is ignored so no wasted audio tokens are added.
        with patch.object(create, "upright_video_source", return_value=vid_silent), \
                patch.object(create, "run_output_process", side_effect=produce_video_bundle) as run:
            node.execute(filename="quiet", reference_video=fake_video, video_vae="video", audio_vae="audio",
                         preset="identity_hq")
        cmd = run.call_args.args[0]
        self.assertNotIn("--audio-vae", cmd)
        self.assertEqual(len(self.refs), 1)

        # Missing Audio VAE falls back gracefully to visual-only rather than failing video-only users.
        with patch.object(create, "upright_video_source", return_value=vid_with_sound), \
                patch.object(create, "run_output_process", side_effect=produce_video_bundle) as run, \
                patch.object(create.folder_paths, "get_filename_list", return_value=[], create=True):
            node.execute(filename="no_avae", reference_video=object(), video_vae="video",
                         preset="identity_hq")
        cmd = run.call_args.args[0]
        self.assertNotIn("--audio-vae", cmd)
        self.assertEqual(len(self.refs), 1)

        # Explicit reference_audio overrides video soundtrack without duplicating audio.
        with patch.object(create, "upright_video_source", return_value=vid_with_sound), \
                patch.object(create, "run_output_process", side_effect=produce_video_bundle):
            node.execute(filename="override", reference_video=fake_video, reference_audio=self.audio,
                         video_vae="video", audio_vae="audio", preset="identity_hq")
        self.assertEqual(len(self.refs), 2)
        self.assertTrue(self.refs[1].endswith("audio.wav"))

        # Video without an audio stream stays visual-only.
        with patch.object(create, "upright_video_source", return_value=vid_no_audio), \
                patch.object(create, "run_output_process", side_effect=produce_video_bundle):
            node.execute(filename="no_aud", reference_video=fake_video, video_vae="video", audio_vae="audio",
                         preset="identity_hq")
        self.assertEqual(len(self.refs), 1)

    def test_image_budget_shrinks_every_reference_instead_of_failing(self):
        import json
        from safetensors.torch import save_file
        path = self.root / "images.safetensors"
        save_file({f"ref_{i}": torch.randn(1, 24, 1, 32, 32) for i in range(3)}, str(path), metadata={
            "refmod_meta": json.dumps({"kind": "bundle", "_format_version": 5, "members": [{"kind": "image"}] * 3})})
        summary = create.postprocess_refmod_bundle(path, max_tokens=300)
        self.assertEqual(summary["counts"]["image"], 3)
        self.assertLessEqual(summary["tokens"], 300)

    def test_auto_voice_included_without_selecting_identity_voice(self):
        import json
        from safetensors.torch import save_file

        def produce_bundle(argv, output, *_args, cwd, env):
            refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            members, tensors = [], {}
            for idx, ref in enumerate(refs):
                if ref.endswith(".wav"):
                    members.append({"kind": "audio"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 32, 2, 16, dtype=torch.float32)
                else:
                    members.append({"kind": "image"})
                    tensors[f"ref_{idx}"] = torch.randn(1, 24, 1, 16, 16, dtype=torch.float32)
            save_file(tensors, str(output), metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "members": members,
            })})

        for preset, concept, expected_bundle_concept, expected_aud_concept in (
            ("identity_compact", "generic", None, "voice"),
            ("identity_hq", "identity", "identity_voice", "voice"),
            ("identity_compact", "identity", "identity_voice", "voice"),
            ("identity_hq", "generic", None, "voice"),
        ):
            with self.subTest(preset=preset, concept=concept), \
                    patch.object(create, "run_output_process", side_effect=produce_bundle) as run, \
                    patch.object(create, "find_reference_faces", return_value=[[]]):
                res = node.execute(
                    filename=f"auto_aud_{preset}_{concept}",
                    reference_images={"ref_image_0": self.image},
                    reference_audio=self.audio,
                    video_vae="video",
                    audio_vae="audio",
                    concept_type=concept,
                    preset=preset,
                )
            argv = run.call_args.args[0]
            self.assertEqual(argv[argv.index("--dtype") + 1], "f32")
            saved = res.args[0]["refmod_entries"][-1].source
            _, out_meta, members, tensors, _ = create._read_bundle(saved)
            self.assertEqual([m["kind"] for m in members], ["image", "audio"])
            self.assertEqual(tensors[0].dtype, torch.float16)
            self.assertEqual(tensors[1].dtype, torch.float32)
            self.assertEqual(members[1].get("concept_type"), expected_aud_concept)
            self.assertEqual(out_meta.get("concept_type"), expected_bundle_concept)

    def test_pose_aware_body_detail_reservation_and_pose_sig_stamping(self):
        import json
        from safetensors.torch import save_file

        # Build distinct silhouettes: 1 portrait, 6 full-body shots (small face), and 2 non-face detail close-ups (feet/hands).
        def make_pattern(kind, seed):
            g = torch.Generator().manual_seed(seed)
            img = torch.full((512, 512, 3), 0.15)
            if kind == "portrait":
                img[60:440, 120:392, :] = 0.75 + 0.1 * torch.rand(380, 272, 3, generator=g)
            elif kind == "standing":
                x0 = 180 + (seed % 5) * 15
                img[40:480, x0:x0 + 120, :] = 0.65 + 0.1 * torch.rand(440, 120, 3, generator=g)
            elif kind == "feet_closeup":
                # Distinct low-horizontal anatomy silhouette.
                img[300:460, 40:472, :] = 0.8 + 0.1 * torch.rand(160, 432, 3, generator=g)
            elif kind == "hand_closeup":
                # Diagonal detail silhouette.
                for d in range(80, 420):
                    img[d, max(0, d - 60):min(512, d + 60), :] = 0.85
            return img.clamp(0, 1)

        imgs = [
            make_pattern("portrait", 1),
            *[make_pattern("standing", 10 + i) for i in range(6)],
            make_pattern("feet_closeup", 90),
            make_pattern("hand_closeup", 91),
        ]
        portrait_box = (80, 430, 110, 400)
        small_face = (45, 130, 210, 295)
        faces = [[portrait_box]] + [[small_face] for _ in range(6)] + [[], []]

        for profile in ("identity_hq", "identity_compact"):
            plans, _ = create.plan_identity_views(imgs, profile=profile, faces=faces, return_roles=True)
            role_tags = [set(p[4]) for p in plans]
            # Face close-ups first, and both non-face body detail shots (idx 7, 8) reserved!
            self.assertIn(create.CLOSE_UP_TAG, role_tags[0])
            detail_indices = {p[0] for p in plans if create.BODY_DETAIL_TAG in p[4]}
            pose_indices = {p[0] for p in plans if create.BODY_POSE_TAG in p[4]}
            self.assertEqual(detail_indices, {7, 8})
            self.assertGreaterEqual(len(pose_indices), 1)

        # End-to-end execute stamps tags + 36-float normalized pose_sig on every visual member.
        def produce_bundle(argv, output, *_args, cwd, env):
            refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            members = [{"kind": "image"} for _ in refs]
            tensors = {f"ref_{i}": torch.randn(1, 24, 1, 16, 16, dtype=torch.float32) for i in range(len(refs))}
            save_file(tensors, str(output), metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "members": members,
            })})

        batch = torch.stack(imgs, dim=0)
        with patch.object(create, "find_reference_faces", return_value=faces), \
                patch.object(create, "extract_face_3d_info", return_value={}), \
                patch.object(create, "run_output_process", side_effect=produce_bundle):
            res = node.execute(
                filename="pose_test",
                reference_images={"ref_image_0": batch},
                video_vae="video",
                preset="identity_compact",
            )
        saved = res.args[0]["refmod_entries"][-1].source
        _, _, members, _, _ = create._read_bundle(saved)
        all_tags = [set(m.get("tags") or []) for m in members]
        self.assertIn(create.CLOSE_UP_TAG, all_tags[0])
        self.assertTrue(any(create.BODY_POSE_TAG in t for t in all_tags))
        self.assertTrue(any(create.BODY_DETAIL_TAG in t for t in all_tags))
        for m in members:
            sig = m.get("pose_sig")
            self.assertIsInstance(sig, list)
            self.assertEqual(len(sig), 36)
            norm = sum(v * v for v in sig) ** 0.5
            self.assertAlmostEqual(norm, 1.0, delta=0.05)

    def test_tagged_image_loader_tagger_and_per_image_tags_in_create_refmod(self):
        import json
        import numpy as np
        from safetensors.torch import save_file

        tagged_mod = load_plugin_module("tagged_images")
        # Create an RGBA PNG on disk to test TelaLoadTaggedImage alpha handling and chaining.
        png_path = self.root / "back_pose.png"
        arr = np.full((64, 64, 4), 200, dtype=np.uint8)
        arr[:16, :, 3] = 0
        arr[16:, :, 3] = 255
        Image.fromarray(arr, mode="RGBA").save(png_path)

        with patch.object(tagged_mod.folder_paths, "exists_annotated_filepath", return_value=True, create=True), \
                patch.object(tagged_mod.folder_paths, "get_annotated_filepath", return_value=str(png_path), create=True):
            rgb, mask, chain1 = tagged_mod.TelaLoadTaggedImage.execute(
                image=png_path.name, role="back / turned around", tags="lower back tattoo",
            ).args
        self.assertEqual(tuple(rgb.shape), (1, 64, 64, 3))
        self.assertEqual(float(mask[0, 0, 0]), 1.0)
        self.assertEqual(float(mask[0, 32, 32]), 0.0)
        # Transparent band is premultiplied to black inside TaggedImage.image.
        self.assertEqual(float(chain1[0].image[0, 0, 0].amax()), 0.0)
        self.assertIn("turned around", chain1[0].tags)
        self.assertIn("back side", chain1[0].tags)
        self.assertIn("lower back tattoo", chain1[0].tags)

        # Multi-image TelaTagImage: attach shared tags to 2 images of DIFFERENT resolutions in one node!
        feet_img1 = torch.full((1, 64, 64, 3), 0.35)
        feet_img2 = torch.full((1, 48, 80, 3), 0.55)
        out_img, feet_group = tagged_mod.TelaTagImage.execute(
            images={"image_0": feet_img1, "image_1": feet_img2},
            role="feet / lower body",
            tags="barefoot, ankle tattoo",
        ).args
        self.assertEqual(tuple(out_img.shape), (1, 64, 64, 3))
        self.assertEqual(len(feet_group), 2)
        self.assertEqual(tuple(feet_group[0].image.shape), (1, 64, 64, 3))
        self.assertEqual(tuple(feet_group[1].image.shape), (1, 48, 80, 3))
        self.assertEqual(feet_group[0].tags, feet_group[1].tags)
        self.assertIn("barefoot", feet_group[0].tags)

        def produce_bundle(argv, output, *_args, cwd, env):
            refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
            members = [{"kind": "image"} for _ in refs]
            tensors = {f"ref_{i}": torch.randn(1, 24, 1, 16, 16, dtype=torch.float32) for i in range(len(refs))}
            save_file(tensors, str(output), metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "members": members,
            })})

        # Combine 1 regular reference_image + Autogrow tagged_images dict (2 separate tagged inputs)!
        front_img = torch.full((1, 64, 64, 3), 0.75)
        with patch.object(create, "find_reference_faces", return_value=[[(8, 56, 8, 56)], [], [], []]), \
                patch.object(create, "extract_face_3d_info", return_value={}), \
                patch.object(create, "run_output_process", side_effect=produce_bundle):
            res = node.execute(
                filename="tagged_bundle",
                reference_images={"ref_image_1": front_img},
                tagged_images={"tagged_0": chain1, "tagged_1": feet_group},
                image_tags="1: front face, smiling\n3: close-up soles",
                video_vae="video",
                preset="identity_compact",
            )
        saved = res.args[0]["refmod_entries"][-1].source
        _, _, members, _, _ = create._read_bundle(saved)
        self.assertEqual(len(members), 4)
        all_user_tags = [set(m.get("user_tags") or []) for m in members]
        self.assertTrue(any("front face" in u and "smiling" in u for u in all_user_tags))
        self.assertTrue(any("turned around" in u and "back side" in u for u in all_user_tags))
        self.assertTrue(any("feet" in u and "close-up soles" in u for u in all_user_tags))
        self.assertEqual(sum(1 for u in all_user_tags if "barefoot" in u), 2)

        # Also works when ONLY tagged_images is connected (no Reference Pictures needed!).
        with patch.object(create, "find_reference_faces", return_value=[[], []]), \
                patch.object(create, "extract_face_3d_info", return_value={}), \
                patch.object(create, "run_output_process", side_effect=produce_bundle):
            res_only = node.execute(
                filename="tagged_only_bundle",
                tagged_images={"tagged_0": feet_group},
                video_vae="video",
                preset="identity_compact",
            )
        saved_only = res_only.args[0]["refmod_entries"][-1].source
        _, _, only_members, _, _ = create._read_bundle(saved_only)
        self.assertEqual(len(only_members), 2)

    def test_explicit_reference_audio_auto_discovers_installed_audio_vae(self):
        with patch.object(create.folder_paths, "get_filename_list",
                          return_value=[create.AUDIO_VAE], create=True):
            node.execute(
                filename="auto_avae_voice",
                reference_audio=self.audio,
                audio_vae=create.SELECT_VAE,
                preset="identity_compact",
            )
        cmd = self.run_cli.call_args.args[0]
        self.assertIn("--audio-vae", cmd)
        self.assertTrue(any(r.endswith("audio.wav") for r in self.refs))

    def test_premultiply_alpha_across_tag_image_load_tagged_reroute_and_no_double_premultiply(self):
        import numpy as np

        tagged_mod = load_plugin_module("tagged_images")
        # RGBA PNG with red hidden under alpha=0, white at alpha=128 (~0.502), white at alpha=255.
        asset = self.root / "cutout.png"
        arr = np.zeros((32, 32, 4), dtype=np.uint8)
        arr[:10, :, 0] = 255  # Red background under alpha=0
        arr[:10, :, 3] = 0
        arr[10:20, :, :3] = 200
        arr[10:20, :, 3] = 128
        arr[20:, :, :3] = 200
        arr[20:, :, 3] = 255
        Image.fromarray(arr, mode="RGBA").save(asset)

        with Image.open(asset) as pic:
            raw_rgb = torch.frombuffer(bytearray(pic.convert("RGB").tobytes()), dtype=torch.uint8).reshape(1, 32, 32, 3).float() / 255.0
            raw_alpha = torch.frombuffer(bytearray(pic.getchannel("A").tobytes()), dtype=torch.uint8).reshape(1, 32, 32, 1).float() / 255.0

        # 1) TelaLoadTaggedImage returns premultiplied RGB on BOTH image output and TaggedImage,
        #    and wiring it into TelaCreateRefMod does NOT double-premultiply semi-transparent edges.
        with patch.object(tagged_mod.folder_paths, "exists_annotated_filepath", return_value=True, create=True), \
                patch.object(tagged_mod.folder_paths, "get_annotated_filepath", return_value=str(asset), create=True):
            out_rgb, out_mask, chain = tagged_mod.TelaLoadTaggedImage.execute(image=asset.name).args
        torch.testing.assert_close(out_rgb, raw_rgb * raw_alpha)
        torch.testing.assert_close(chain[0].image, raw_rgb * raw_alpha)

        prompt_loaded = {
            "1": {"class_type": "MieTelaLoadTaggedImage", "inputs": {"image": asset.name}},
            "2": {"class_type": "MieTelaCreateRefMod", "inputs": {"reference_images.ref_image_1": ["1", 0]}},
        }
        with patch.object(node, "hidden", SimpleNamespace(prompt=prompt_loaded, unique_id="2"), create=True), \
                patch.object(tagged_mod.folder_paths, "exists_annotated_filepath", return_value=True, create=True), \
                patch.object(tagged_mod.folder_paths, "get_annotated_filepath", return_value=str(asset), create=True), \
                patch.object(create, "write_pictures", side_effect=ValueError("captured")) as write:
            with self.assertRaisesRegex(ValueError, "captured"):
                node.execute(filename="a", video_vae="video", reference_images={"ref_image_1": out_rgb}, auto_optimize_images=False)
        # Must remain single-premultiplied (not raw_rgb * raw_alpha^2)!
        torch.testing.assert_close(write.call_args.args[0]["ref_image_1"], raw_rgb * raw_alpha)

        # 2) LoadImage -> TelaTagImage (multi-slot) premultiplies every slot once.
        prompt_tag = {
            "1": {"class_type": "LoadImage", "inputs": {"image": asset.name}},
            "2": {"class_type": "Reroute", "inputs": {"": ["1", 0]}},
            "3": {"class_type": "MieTelaTagImage", "inputs": {"images.image_0": ["1", 0], "images.image_1": ["2", 0]}},
        }
        with patch.object(tagged_mod.TelaTagImage, "hidden", SimpleNamespace(prompt=prompt_tag, unique_id="3"), create=True), \
                patch.object(tagged_mod.folder_paths, "exists_annotated_filepath", return_value=True, create=True), \
                patch.object(tagged_mod.folder_paths, "get_annotated_filepath", return_value=str(asset), create=True):
            tagged_rgb, tagged_entries = tagged_mod.TelaTagImage.execute(
                images={"image_0": raw_rgb, "image_1": raw_rgb}, role="front body",
            ).args
        self.assertEqual(len(tagged_entries), 2)
        torch.testing.assert_close(tagged_entries[0].image, raw_rgb * raw_alpha)
        torch.testing.assert_close(tagged_entries[1].image, raw_rgb * raw_alpha)
        torch.testing.assert_close(tagged_rgb[0:1], raw_rgb * raw_alpha)

        # 3) _rgb_image premultiplies 4-channel RGBA directly.
        rgba = torch.zeros((8, 8, 4), dtype=torch.float32)
        rgba[..., 0] = 1.0  # Red under alpha=0
        rgba[4:, :, 3] = 0.5
        clean = create._rgb_image(rgba)
        self.assertEqual(float(clean[:4].amax()), 0.0)
        self.assertAlmostEqual(float(clean[4, 0, 0]), 0.5, places=5)
