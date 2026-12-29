import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

face_refine = load_plugin_module("face_refine")
sampler_v2 = load_plugin_module("sampler_v2")
sampler_node = load_plugin_module("sampler_node")
face_refine.model_management.free_memory = lambda *args, **kwargs: None


class FaceRefineTest(unittest.TestCase):
    def test_settings_node_chaining_and_validation(self):
        schema = sampler_v2.TelaFaceRefineSettings.define_schema()
        self.assertEqual(schema.node_id, "MieTelaFaceRefineSettings")
        prior = {"vram_budget": "auto"}
        out_off = sampler_v2.TelaFaceRefineSettings.execute(options=prior, enabled=False).args[0]
        self.assertFalse(out_off["face_refine"]["enabled"])
        self.assertEqual(out_off["vram_budget"], "auto")
        self.assertNotIn("face_refine", prior)

        out_on = sampler_v2.TelaFaceRefineSettings.execute(
            options=prior, enabled=True, canvas_size=512, steps=4, denoise=0.25
        ).args[0]
        self.assertTrue(out_on["face_refine"]["enabled"])
        self.assertEqual(out_on["face_refine"]["canvas_size"], 512)

        tuned = sampler_v2.TelaFaceRefineSettings.execute(enabled=True, padding=3.2, smooth_window=3).args[0]
        self.assertEqual(tuned["face_refine"]["padding"], 3.2)
        self.assertEqual(tuned["face_refine"]["smooth_window"], 3)

        with self.assertRaises(ValueError):
            sampler_v2.TelaFaceRefineSettings.execute(enabled=True, canvas_size=500)
        with self.assertRaises(ValueError):
            sampler_v2.TelaFaceRefineSettings.execute(enabled=True, denoise=1.5)
        with self.assertRaises(ValueError):
            sampler_v2.TelaFaceRefineSettings.execute(enabled=True, steps=0)

    def test_track_all_faces_groups_multiple_people_and_filters(self):
        # Two steady faces plus a single-frame false positive.
        per_frame = [
            ([(10, 10, 50, 50), (100, 100, 160, 160), (200, 200, 210, 210)], [0.9, 0.8, 0.4]),
            ([(12, 11, 52, 51), (101, 101, 161, 161)], [0.9, 0.8]),
            ([(11, 12, 51, 52)], [0.9]),  # Face 2 briefly missing
            ([(10, 10, 50, 50), (100, 99, 160, 159)], [0.9, 0.8]),
        ]
        tracks = face_refine.track_all_faces(per_frame, min_face_frames=3, max_faces=0)
        self.assertEqual(len(tracks), 2)
        # Largest face sorted first.
        self.assertGreater(tracks[0]["mean_area"], tracks[1]["mean_area"])
        self.assertEqual(tracks[0]["detected"], [True, True, False, True])
        self.assertEqual(tracks[1]["detected"], [True, True, True, True])

        limited = face_refine.track_all_faces(per_frame, min_face_frames=3, max_faces=1)
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["det_count"], 3)

    def test_crop_and_stitch_preserve_shape_and_unmasked_pixels(self):
        images = torch.zeros((5, 128, 128, 3), dtype=torch.float32)
        images[:, :, :, 2] = 0.25
        track = {
            "boxes": [(40.0, 40.0, 80.0, 80.0)] * 5,
            "detected": [True] * 5,
        }
        transform = face_refine.build_track_transform(track, 128, 128, 64, 64, padding=1.8, smooth_window=3)
        crops = face_refine.crop_track_frames(images, transform)
        self.assertEqual(tuple(crops.shape), (5, 64, 64, 3))

        # Brighten the refined crop slightly and stitch back.
        refined = torch.full_like(crops, 0.9)
        stitched = face_refine.stitch_track_frames(
            images, refined, transform, paste_region="face_ellipse", mask_dilation=4, feather=4,
            colour_match=0.0, blend=1.0,
        )
        self.assertEqual(stitched.shape, images.shape)
        # Corner outside face mask remains untouched.
        self.assertAlmostEqual(float(stitched[0, 0, 0, 2]), 0.25, places=4)
        # Center of face moved toward refined value.
        self.assertGreater(float(stitched[0, 60, 60, 0]), 0.5)

    def test_temporal_mask_follows_h3_frame_packing(self):
        # 22 frames <-> 7 latents: [0], [1-4], [5-8], [9-12], [13-16], [17], [18-21].
        detected = [False] * 22
        detected[5] = True
        self.assertEqual(face_refine._temporal_face_mask(detected, 7).flatten().tolist(), [0, 0, 1, 0, 0, 0, 0])
        detected = [False] * 22
        detected[16] = True
        self.assertEqual(face_refine._temporal_face_mask(detected, 7).flatten().tolist(), [0, 0, 0, 0, 1, 0, 0])

    def test_apply_face_refine_sends_h3_packed_mask_to_tela(self):
        images = torch.full((22, 128, 128, 3), 0.4)
        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 7, 8, 8)),
            decode=lambda z: torch.full((22 * z.shape[0], 256, 256, 3), 0.4),
        )
        refine_fn = Mock(side_effect=lambda *a, **kw: {"samples": torch.zeros((1, 24, 7, 8, 8))})
        per_frame = [([(40, 40, 80, 80)], [0.9]) if 5 <= i <= 8 else ([], []) for i in range(22)]
        transform = Mock(wraps=face_refine.build_track_transform)
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame),
              patch.object(face_refine, "build_track_transform", transform)):
            face_refine.apply_face_refine(
                images, None, config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                                      "fallback_detector": "none",
                                      "padding": 3.2, "smooth_window": 3},
                model_type="Ref2VA", prompt="p", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=Mock(return_value=([], object())), load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=refine_fn, condition_video_vae="vvae",
            )
        # Frames 5-8 are exactly latent 2; an even frame spread would also flag latent 1.
        mask = refine_fn.call_args.kwargs["video_mask"]
        self.assertEqual(tuple(mask.shape), (1, 1, 7, 1, 1))
        self.assertEqual(mask.flatten().tolist(), [0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(transform.call_args.kwargs, {"padding": 3.2, "smooth_window": 3, "cuts": [], "images": images})

    def test_apply_face_refine_no_faces_and_disabled(self):
        images = torch.rand((5, 64, 64, 3))
        refine_fn = Mock()
        encode_fn = Mock()

        out_off = face_refine.apply_face_refine(
            images, None, config={"enabled": False}, model_type="Ref2VA", prompt="test",
            checkpoint="base", loras=(), sampler="euler", seed=1, vram_budget="auto",
            video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
            host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae",
            vae_cache={}, encode_conditions_fn=encode_fn, load_vae_fn=Mock(),
            refine_latent_fn=refine_fn, condition_video_vae="vvae",
        )
        self.assertIs(out_off, images)
        encode_fn.assert_not_called()
        refine_fn.assert_not_called()

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=[([], [])] * 5)):
            out_none = face_refine.apply_face_refine(
                images, None, config={"enabled": True, "detector": "face_yolov8m.pt"},
                model_type="Ref2VA", prompt="test", checkpoint="base", loras=(), sampler="euler",
                seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                residency_policy="auto", host_options=None, text_encoder="enc", video_vae="vvae",
                audio_vae="avae", vae_cache={}, encode_conditions_fn=encode_fn, load_vae_fn=Mock(),
                refine_latent_fn=refine_fn, condition_video_vae="vvae",
            )
        self.assertIs(out_none, images)
        encode_fn.assert_not_called()
        refine_fn.assert_not_called()

    def test_apply_face_refine_all_faces_base_model_no_refs(self):
        # 5 frames -> valid H3 latent T=2 ((2-2)%5 == 0)
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        audio_latent = torch.zeros((1, 32, 2, 8))

        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.cat((
                torch.full((5, 256, 256, 3), 0.4),
                torch.full((5, 256, 256, 3), 0.55),
            ), dim=0) if z.shape[0] == 2 else torch.full((5, 256, 256, 3), 0.55),
        )
        encode_fn = Mock(return_value=([["pos", {}]], object()))
        refine_fn = Mock(side_effect=lambda *a, **kw: {"samples": torch.ones((1, 24, 2, 8, 8))})

        per_frame = [([(10, 10, 40, 40), (70, 70, 105, 105)], [0.9, 0.85]) for _ in range(5)]
        cfg = {
            "enabled": True, "detector": "face_yolov8m.pt", "confidence": 0.35,
            "canvas_size": 256, "steps": 3, "denoise": 0.3, "min_face_frames": 3,
            "max_faces": 0, "vae_roundtrip_cancel": True, "colour_match": 0.0, "blend": 1.0,
        }
        bars = []

        def make_bar(total):
            bar = SimpleNamespace(total=total, count=0)
            bar.update = lambda n: setattr(bar, "count", bar.count + n)
            bars.append(bar)
            return bar

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame),
              patch.object(face_refine.utils, "ProgressBar", side_effect=make_bar)):
            out = face_refine.apply_face_refine(
                images, audio_latent, config=cfg, model_type="Ref2VA", prompt="portrait",
                checkpoint="base_h3.safetensors", loras=(), sampler="pika_6", seed=42,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                residency_policy="auto", host_options=None, text_encoder="enc", video_vae="vvae",
                audio_vae="avae", vae_cache={}, encode_conditions_fn=encode_fn,
                load_vae_fn=lambda *a, **kw: fake_vae, refine_latent_fn=refine_fn,
                condition_video_vae="vvae",
            )
        # Detection bar (5 frames) + refine bar (1 conditioning + 3 * 2 tracks = 7 ticks).
        self.assertEqual([b.total for b in bars], [5, 7])
        self.assertEqual(bars[1].count, 7)
        # Encodes conditions once with NO image, video, or audio references.
        encode_fn.assert_called_once()
        args = encode_fn.call_args.args
        self.assertEqual(args[0], "Ref2VA")
        self.assertEqual(args[1], (256, 256, 5))
        self.assertEqual(args[2], "portrait")
        self.assertEqual(args[3:8], (None, None, [], None, None))

        # Refines BOTH face tracks, passing base checkpoint, audio_latent, and euler (fallback for pika_6).
        self.assertEqual(refine_fn.call_count, 2)
        for call in refine_fn.call_args_list:
            self.assertIs(call.args[1], audio_latent)
            self.assertEqual(call.args[3], "base_h3.safetensors")
            self.assertEqual(call.args[5], "euler")
        self.assertEqual(out.shape, images.shape)
        self.assertGreater(float(out[0, 25, 25, 0]), 0.4)
        self.assertGreater(float(out[0, 88, 88, 0]), 0.4)

    def test_sample_h3_invokes_face_refine_only_when_enabled(self):
        fake_images = torch.zeros((5, 32, 64, 3))
        args = dict(
            samples={"samples": torch.zeros((1, 24, 2, 2, 4))}, start_from="empty latent",
            model_type="FL2VA", checkpoint="base", prompt="hello", sampler="euler", steps=4,
            denoise=1.0, seed=7, text_encoder="enc", video_vae="vvae", audio_vae="avae",
        )
        with (patch.object(sampler_node, "generate_latent", return_value=({}, {}, fake_images)),
              patch.object(sampler_node, "sampler_outputs", return_value=fake_images),
              patch.object(sampler_node, "apply_face_refine", return_value=fake_images) as hook):
            sampler_node.sample_h3(**args, face_refine={"enabled": False})
            hook.assert_not_called()

            sampler_node.sample_h3(**args, face_refine={"enabled": True, "steps": 2, "denoise": 0.2})
            hook.assert_called_once()

    def test_refmods_attach_visual_blocks_only_and_reject_fl2va(self):
        fake_mod = SimpleNamespace(
            latent=torch.zeros((1, 24, 1, 4, 4)),
            metadata=lambda: {"kind": "image"},
        )
        fake_audio_mod = SimpleNamespace(
            latent=torch.zeros((1, 32, 2, 4)),
            metadata=lambda: {"kind": "audio"},
        )
        opts = sampler_v2.TelaFaceRefineSettings.execute(
            enabled=True, canvas_size=256, steps=2, denoise=0.3,
            refmods=[(fake_mod, 0.8), (fake_audio_mod, 1.0)],
        ).args[0]["face_refine"]
        self.assertEqual(len(opts["refmod_entries"]), 2)

        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.full((5 * z.shape[0], 256, 256, 3), 0.45),
        )
        per_frame = [([(10, 10, 40, 40)], [0.9]) for _ in range(5)]
        captured = {}

        def fake_refine(*a, **kw):
            captured["positive"] = a[2]
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            face_refine.apply_face_refine(
                images, None, config=opts, model_type="Ref2VA", prompt="portrait",
                checkpoint="base.safetensors", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )
            refs = captured["positive"][0][1]["minimax_refs"]
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs[0]["kind"], "image")

            with self.assertRaisesRegex(ValueError, "Ref2VA"):
                face_refine.apply_face_refine(
                    images, None, config=opts, model_type="FL2VA", prompt="portrait",
                    checkpoint="base.safetensors", loras=(), sampler="euler", seed=1,
                    vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                    residency_policy="auto", host_options=None, text_encoder="enc",
                    video_vae="vvae", audio_vae="avae", vae_cache={},
                    encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                    load_vae_fn=lambda *a, **kw: fake_vae,
                    refine_latent_fn=fake_refine,
                    condition_video_vae="vvae",
                )

    def test_one_euro_tracking_and_raw_paste_mask_alignment(self):
        # Simulate a fast horizontal pan (35 px/frame) with a sharp jump at frame 4.
        raw_boxes = [
            (100.0 + i * 35.0, 120.0, 160.0 + i * 35.0, 180.0) if i != 4
            else (300.0, 120.0, 360.0, 180.0)
            for i in range(10)
        ]
        track = {"boxes": raw_boxes, "detected": [True] * 10}
        xform = face_refine.build_track_transform(track, 1024, 512, 256, 256, padding=2.5, smooth_window=9)

        # Verify non-spike frames project back to exact raw bbox (zero mask lag).
        # The 1-frame spike at frame 4 (300.0 between 205.0 and 275.0) is despiked by median-3:
        # frame 4 -> 275.0, and frame 5's window [300, 275, 310] -> 300.0.
        for i, (rx0, ry0, rx1, ry1) in enumerate(raw_boxes):
            bx, by, bw, bh = xform["boxes"][i]
            mx, my, mw, mh = xform["face_rect"][i]
            src_mx0 = bx + mx * (bw / 256.0)
            src_my0 = by + my * (bh / 256.0)
            src_mx1 = src_mx0 + mw * (bw / 256.0)
            src_my1 = src_my0 + mh * (bh / 256.0)
            expected_x0 = 275.0 if i == 4 else (300.0 if i == 5 else rx0)
            expected_x1 = expected_x0 + 60.0
            self.assertAlmostEqual(src_mx0, expected_x0, places=3)
            self.assertAlmostEqual(src_my0, ry0, places=3)
            self.assertAlmostEqual(src_mx1, expected_x1, places=3)
            self.assertAlmostEqual(src_my1, ry1, places=3)

        # Verify crop center stays close to the fast-moving face even with smooth_window=9.
        for i in (1, 2, 6, 7, 8):
            bx, _by, bw, _bh = xform["boxes"][i]
            crop_cx = bx + bw * 0.5
            raw_cx = (raw_boxes[i][0] + raw_boxes[i][2]) * 0.5
            self.assertLess(abs(crop_cx - raw_cx), 10.0)

        # Verify crop width/height stays stable (no breathing/zoom wobble) during steady-size jitter.
        jitter_boxes = [(200.0, 200.0, 260.0 + (8.0 if i % 2 else 0.0), 260.0) for i in range(12)]
        jx = face_refine.build_track_transform(
            {"boxes": jitter_boxes, "detected": [True] * 12}, 1024, 512, 256, 256, padding=2.5, smooth_window=9
        )
        widths = [b[2] for b in jx["boxes"]]
        self.assertLess(max(widths[2:-2]) - min(widths[2:-2]), 8.0)

    def test_edge_tracking_has_no_clamp_and_closeup_tapers_to_zero(self):
        # Face sitting right at the left edge: crop center must stay on face center (bx < 0 allowed).
        edge_boxes = [(5.0, 200.0, 65.0, 260.0) for _ in range(5)]
        ex = face_refine.build_track_transform(
            {"boxes": edge_boxes, "detected": [True] * 5}, 1024, 512, 256, 256, padding=2.5, smooth_window=3
        )
        bx, _by, bw, _bh = ex["boxes"][2]
        self.assertLess(bx, 0.0)
        self.assertAlmostEqual(bx + bw * 0.5, 35.0, places=2)

        # Close-up face filling 70% of frame height tapers composite weight to 0.0.
        close_boxes = [(300.0, 50.0, 650.0, 408.0) for _ in range(5)]
        cx = face_refine.build_track_transform(
            {"boxes": close_boxes, "detected": [True] * 5}, 1024, 512, 256, 256, padding=2.5, smooth_window=3
        )
        self.assertTrue(all(w == 0.0 for w in cx["weights"]))

        # Mid-size face filling 47.5% of frame height tapers smoothly (~0.5).
        mid_boxes = [(300.0, 100.0, 540.0, 343.2) for _ in range(5)]
        mx = face_refine.build_track_transform(
            {"boxes": mid_boxes, "detected": [True] * 5}, 1024, 512, 256, 256, padding=2.5, smooth_window=3
        )
        self.assertTrue(0.4 < mx["weights"][2] < 0.6)

    def test_refmod_max_blocks_and_latent_scale(self):
        refmod_replay = load_plugin_module("refmod_replay")
        mod = SimpleNamespace(
            latent=torch.zeros((1, 24, 1, 64, 56)),
            metadata=lambda: {"kind": "image"},
        )
        entries = [SimpleNamespace(source=mod, strength=1.0, copies=5)]
        blocks = refmod_replay.replay_blocks(entries, include_audio=False, max_blocks=2, latent_scale=0.75)
        self.assertEqual(len(blocks), 2)
        self.assertEqual((blocks[0]["latent_h"], blocks[0]["latent_w"]), (48, 42))
        self.assertEqual(tuple(blocks[0]["latent"].shape), (1, 24, 1, 48, 42))

    def test_pipeline_refmods_off_by_default_and_identity_matching(self):
        self.assertFalse(face_refine.DEFAULT_FACE_REFINE["use_pipeline_refmods"])

        # Optimal 1-to-1 assignment: track 0 matches refmod 1, track 1 matches refmod 0, extra track 2 gets None.
        import numpy as np

        t0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        t1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        r0 = np.array([0.99, 0.1, 0.0], dtype=np.float32)
        r1 = np.array([0.05, 0.99, 0.0], dtype=np.float32)
        self.assertEqual(face_refine._match_tracks_to_refmods([t0, t1, t2], [r0, r1]), [1, 0, None])

        # Verify pipeline RefMods are NOT attached when use_pipeline_refmods is left at default False.
        pipe_mod = SimpleNamespace(latent=torch.zeros((1, 24, 1, 4, 4)), metadata=lambda: {"kind": "image"})
        pipe_entry = SimpleNamespace(source=pipe_mod, strength=1.0, copies=1)
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.full((5 * z.shape[0], 256, 256, 3), 0.45),
        )
        captured = {}

        def fake_refine(*a, **kw):
            captured["positive"] = a[2]
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=[([(10, 10, 40, 40)], [0.9])] * 5)):
            face_refine.apply_face_refine(
                images, None, config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3},
                model_type="Ref2VA", prompt="two people", checkpoint="base.safetensors", loras=(),
                sampler="euler", seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0,
                spark=None, residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
                pipeline_refmods=(pipe_entry,),
            )
        self.assertNotIn("minimax_refs", captured["positive"][0][1])

    def test_crowd_reach_gate_and_cut_isolation(self):
        # Crowd shot: person A vanishes at frame 2 while person B sits 2.5x face height away.
        # Tight crowd reach (_REACH=0.75..1.0) must refuse to jump A onto B.
        per_frame = [
            ([(100, 100, 140, 140), (220, 100, 260, 140)], [0.9, 0.9]),
            ([(101, 100, 141, 140), (220, 100, 260, 140)], [0.9, 0.9]),
            ([(220, 100, 260, 140)], [0.9]),
            ([(102, 100, 142, 140), (220, 100, 260, 140)], [0.9, 0.9]),
        ]
        tracks = face_refine.track_all_faces(per_frame, min_face_frames=3)
        self.assertEqual(len(tracks), 2)
        left_track = next(t for t in tracks if t["boxes"][0][0] < 150)
        self.assertEqual(left_track["detected"], [True, True, False, True])

        # Hard cut at frame 2 splits the track cleanly into two shots instead of merging across the cut.
        cut_frames = [([(100, 100, 140, 140)], [0.9])] * 4
        split_tracks = face_refine.track_all_faces(cut_frames, min_face_frames=2, cuts=[2])
        self.assertEqual(len(split_tracks), 2)

    def test_head_box_merge_reid_and_hull_mask(self):
        import numpy as np

        hx0, hy0, hx1, hy1 = face_refine._head_box_from_person((100.0, 50.0, 200.0, 450.0))
        self.assertAlmostEqual((hx0 + hx1) * 0.5, 150.0)
        self.assertEqual(hy0, 50.0)
        self.assertLess(hy1, 150.0)

        # Two non-overlapping tracks in the same shot with identical embeddings merge into one track.
        t_a = {"boxes": [(10, 10, 50, 50), None, None], "detected": [True, False, False], "seg": 0, "det_count": 1, "mean_area": 1600.0}
        t_b = {"boxes": [None, None, (12, 12, 52, 52)], "detected": [False, False, True], "seg": 0, "det_count": 1, "mean_area": 1600.0}
        imgs = torch.zeros((3, 128, 128, 3))
        with patch.object(face_refine, "_face_embedding", return_value=np.array([1.0, 0.0], dtype=np.float32)):
            merged = face_refine._merge_tracks_by_identity([t_a, t_b], imgs, object())
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["detected"], [True, False, True])

        # Convex-hull mask rasterizes inside the polygon and stays in [0, 1].
        hull = np.array([[20.0, 20.0], [44.0, 20.0], [44.0, 44.0], [20.0, 44.0]], dtype=np.float32)
        mask = face_refine._hull_region_masks(64, 64, [hull], [(20, 20, 24, 24)], dilation=0, feather=2, device=torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (1, 1, 64, 64))
        self.assertGreater(float(mask[0, 0, 32, 32]), 0.9)
        self.assertLess(float(mask[0, 0, 0, 0]), 0.05)

    def test_residual_stitch_noop_and_dc_bias_removal(self):
        base = torch.rand((2, 96, 96, 3), dtype=torch.float32)
        track = {"boxes": [(28.0, 28.0, 68.0, 68.0)] * 2, "detected": [True, True]}
        xform = face_refine.build_track_transform(track, 96, 96, 64, 64, padding=1.8, smooth_window=1)
        zero_delta = torch.zeros((2, 64, 64, 3), dtype=torch.float32)
        out = face_refine.stitch_track_frames(
            base, zero_delta, xform, delta_crops=zero_delta, colour_match=1.0, blend=1.0,
        )
        self.assertTrue(torch.allclose(out, base, atol=1e-5))

        # Uniform DC offset delta is cancelled completely when colour_match=1.0.
        dc_delta = torch.full((2, 64, 64, 3), 0.15, dtype=torch.float32)
        out_dc = face_refine.stitch_track_frames(
            base, dc_delta, xform, delta_crops=dc_delta, colour_match=1.0, blend=1.0,
        )
        self.assertTrue(torch.allclose(out_dc, base, atol=1e-4))

    def test_symmetric_overlap_accumulation_and_multiband_blend(self):
        base = torch.full((2, 96, 96, 3), 0.5, dtype=torch.float32)
        t0 = face_refine.build_track_transform(
            {"boxes": [(30.0, 30.0, 62.0, 62.0)] * 2, "detected": [True, True]}, 96, 96, 64, 64, padding=1.6, smooth_window=1
        )
        t1 = face_refine.build_track_transform(
            {"boxes": [(34.0, 30.0, 66.0, 62.0)] * 2, "detected": [True, True]}, 96, 96, 64, 64, padding=1.6, smooth_window=1
        )
        d0 = torch.full((2, 64, 64, 3), 0.2, dtype=torch.float32)
        d1 = torch.full((2, 64, 64, 3), -0.2, dtype=torch.float32)
        out_ab = face_refine.stitch_residual_tracks(base, [d0, d1], [t0, t1], colour_match=0.0, blend_mode="alpha")
        out_ba = face_refine.stitch_residual_tracks(base, [d1, d0], [t1, t0], colour_match=0.0, blend_mode="alpha")
        self.assertTrue(torch.allclose(out_ab, out_ba, atol=1e-5))

        out_mb = face_refine.stitch_residual_tracks(base, [d0, d1], [t0, t1], colour_match=0.0, blend_mode="multiband")
        self.assertEqual(out_mb.shape, base.shape)
        self.assertTrue(torch.isfinite(out_mb).all())

        # Empty transform list returns base untouched without cloning.
        self.assertIs(face_refine.stitch_residual_tracks(base, [], []), base)

        # Overlapping tracks with blend=0.5 must NOT double opacity to 1.0.
        same_d = torch.full((2, 64, 64, 3), 0.4, dtype=torch.float32)
        out_half = face_refine.stitch_residual_tracks(base, [same_d, same_d], [t0, t0], colour_match=0.0, blend=0.5)
        self.assertAlmostEqual(float(out_half[0, 46, 46, 0]), 0.7, places=3)

    def test_lab_color_match_roundtrip_and_causal_fade(self):
        rgb = torch.rand((2, 3, 48, 48), dtype=torch.float32)
        back = face_refine._lab_to_rgb(face_refine._rgb_to_lab(rgb))
        self.assertTrue(torch.allclose(rgb, back, atol=1e-3))

        # Causal fade: valid frame before dropout stays at 1.0; fade-in happens only after dropout.
        w = face_refine._detection_weights([True, True, False, True, True, True], fade=3, causal=True)
        self.assertEqual(w[0], 1.0)
        self.assertEqual(w[1], 1.0)
        self.assertEqual(w[2], 0.0)
        self.assertLess(w[3], w[4])
        self.assertAlmostEqual(w[5], 1.0)

    def test_fractional_masks_and_relative_percent_sizing(self):
        m_rect = face_refine._face_region_masks(
            64, 64, [(10.3, 12.7, 20.4, 24.2)], dilation=0, feather=0, shape="rect",
            device=torch.device("cpu"), grow_percent=10.0,
        )
        m_ell = face_refine._face_region_masks(
            64, 64, [(10.3, 12.7, 20.4, 24.2)], dilation=0, feather=0, shape="ellipse",
            device=torch.device("cpu"),
        )
        # Fractional edge pixels should exist strictly between 0 and 1.
        self.assertTrue(((m_rect > 0.0) & (m_rect < 1.0)).any())
        self.assertTrue(((m_ell > 0.0) & (m_ell < 1.0)).any())

    def test_bound_center_lag_and_auto_denoise(self):
        import numpy as np

        resp = np.array([100.0, 200.0], dtype=np.float64)
        smooth = np.array([100.0, 100.0], dtype=np.float64)
        fh = np.array([50.0, 50.0], dtype=np.float64)
        cx, _ = face_refine._bound_center_lag(resp, resp, smooth, smooth, fh, max_lag_frac=0.12)
        self.assertAlmostEqual(float(abs(resp[1] - cx[1])), 6.0 * (2.0 ** -0.5), places=3)

        small_d = face_refine.denoise_for_face_area(0.004, 0.4)
        large_d = face_refine.denoise_for_face_area(0.05, 0.4)
        self.assertAlmostEqual(small_d, 0.4, places=4)
        self.assertLess(large_d, small_d)

    def test_nms_boxes_and_semantic_fallback(self):
        boxes = [(10, 10, 50, 50), (11, 11, 51, 51), (100, 100, 140, 140)]
        confs = [0.9, 0.8, 0.7]
        kb, kc = face_refine._nms_boxes(boxes, confs, iou_threshold=0.5)
        self.assertEqual(len(kb), 2)
        self.assertEqual(kc, [0.9, 0.7])

        # Semantic mask helper degrades cleanly to None when local SegFace weights are missing.
        with patch.object(face_refine.os.path, "isdir", return_value=False):
            self.assertIsNone(face_refine._extract_semantic_masks(torch.zeros((2, 64, 64, 3))))

    def test_inline_crowd_identity_rejects_switch(self):
        import numpy as np

        # Two people on frame 0; person A disappears on frame 1 and person B's embedding sits near A's box.
        per_frame = [
            ([(10, 10, 50, 50), (200, 10, 240, 50)], [0.9, 0.9]),
            ([(12, 10, 52, 50)], [0.9]),
            ([(10, 10, 50, 50), (200, 10, 240, 50)], [0.9, 0.9]),
        ]
        # Mark identity in red channel of each face region: 1.0 = A, 0.0 = B.
        imgs = torch.zeros((3, 128, 256, 3))
        imgs[0, :, :100, 0] = 1.0   # f0 left = A, right = B
        imgs[1, :, :100, 0] = 0.0   # f1 lone box near A's pos is actually B -> must be rejected!
        imgs[2, :, :100, 0] = 1.0   # f2 left = A, right = B

        def _fake_emb(crop, _app):
            is_a = float(crop[..., 0].mean().item()) > 0.5
            return np.array([1.0, 0.0] if is_a else [0.0, 1.0], dtype=np.float32)

        with patch.object(face_refine, "_face_embedding", side_effect=_fake_emb):
            tracks = face_refine.track_all_faces(per_frame, min_face_frames=2, identity_app=object(), images=imgs)
        a_track = next(t for t in tracks if t["boxes"][0][0] < 100)
        self.assertEqual(a_track["detected"], [True, False, True])

    def test_single_refmod_multiple_faces_only_attaches_to_matched_track(self):
        import numpy as np

        ref_mod = SimpleNamespace(
            name="hero_face",
            latent=torch.full((1, 24, 1, 4, 4), 0.7),
            metadata=lambda: {"kind": "image", "name": "hero_face", "concept_type": "identity", "description": "hero woman"},
        )
        ref_entry = SimpleNamespace(source=ref_mod, strength=1.0, copies=1)
        images = torch.zeros((5, 128, 256, 3), dtype=torch.float32)
        images[:, :, :128, 0] = 1.0           # Left half = hero (matches RefMod)
        images[:, :, 128:, 0] = 0.0           # Right half = bystander (unmatched)

        def _fake_decode(z):
            val = float(z.mean().item())
            return torch.full((5 * z.shape[0] if z.shape[2] > 1 else 1, 256, 256, 3), val)

        def _fake_emb(crop, _app):
            v = float(crop[..., 0].mean().item())
            return np.array([1.0, 0.0] if v > 0.5 else [0.0, 1.0], dtype=np.float32)

        fake_vae = SimpleNamespace(encode=lambda x: torch.zeros((1, 24, 2, 8, 8)), decode=_fake_decode)
        positives_seen = []

        def fake_refine(*a, **kw):
            positives_seen.append(a[2])
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces",
                           return_value=[([(10, 10, 60, 60), (180, 20, 210, 50)], [0.95, 0.9])] * 5),
              patch.object(face_refine, "_get_identity_app", return_value=object()),
              patch.object(face_refine, "_face_embedding", side_effect=_fake_emb)):
            face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "identity_match": True, "refmod_entries": (ref_entry,)},
                model_type="Ref2VA", prompt="two people", checkpoint="base.safetensors", loras=(),
                sampler="euler", seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0,
                spark=None, residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )

        # Both faces are refined; only the matched hero track gets minimax_refs.
        self.assertEqual(len(positives_seen), 2)
        self.assertIn("minimax_refs", positives_seen[0][0][1])
        self.assertNotIn("minimax_refs", positives_seen[1][0][1])

    def test_format_refmod_hints_surfaces_trigger_and_description(self):
        refmod_replay = load_plugin_module("refmod_replay")

        mod_a = SimpleNamespace(
            name="alice_face",
            metadata=lambda: {"concept_type": "identity", "trigger_phrase": "alice_tok", "description": "red hair"},
        )
        mod_b = SimpleNamespace(name="bob_voice", metadata=lambda: {"concept_type": "generic", "description": ""})
        hints = refmod_replay.format_refmod_hints([SimpleNamespace(source=mod_a), SimpleNamespace(source=mod_b)])
        self.assertIn("alice_face: concept=identity | trigger: alice_tok | red hair", hints)
        self.assertIn("bob_voice: (no trigger phrase / description)", hints)

    def test_extract_face_hulls_rejects_5pt_kps_and_accepts_106pt(self):
        import numpy as np

        crops = torch.zeros((2, 64, 64, 3), dtype=torch.float32)
        # 5-point kps only (no landmark_2d_106) must degrade to None (ellipse fallback).
        app_5pt = SimpleNamespace(
            get=lambda _bgr: [SimpleNamespace(bbox=[10, 10, 50, 50], kps=np.zeros((5, 2), dtype=np.float32))]
        )
        self.assertIsNone(face_refine._extract_face_hulls(crops, app_5pt))

        # 106-point landmarks produce valid convex hulls.
        angles = np.linspace(0, 2 * np.pi, 106, endpoint=False)
        pts106 = np.stack([32.0 + 16.0 * np.cos(angles), 32.0 + 20.0 * np.sin(angles)], axis=1).astype(np.float32)
        app_106 = SimpleNamespace(
            get=lambda _bgr: [SimpleNamespace(bbox=[10, 10, 54, 54], landmark_2d_106=pts106)]
        )
        hulls = face_refine._extract_face_hulls(crops, app_106)
        self.assertIsNotNone(hulls)
        self.assertEqual(len(hulls), 2)

    def test_memory_leak_cleanup_on_zero_faces_and_onnx_teardown(self):
        fake_det = SimpleNamespace(predictor=object())
        fake_sub = SimpleNamespace(session=object())
        fake_app = SimpleNamespace(models={"det": fake_sub}, det_model=fake_sub)
        face_refine._DETECTOR_CACHE["face.pt"] = fake_det
        face_refine._IDENTITY_CACHE["app"] = fake_app
        images = torch.zeros((5, 64, 64, 3), dtype=torch.float32)

        with (patch.object(face_refine, "load_detector", return_value=fake_det),
              patch.object(face_refine, "detect_faces", return_value=[([], [])] * 5)):
            out = face_refine.apply_face_refine(
                images, None, config={"enabled": True, "detector": "face.pt"},
                model_type="Ref2VA", prompt="test", checkpoint="base", loras=(),
                sampler="euler", seed=1, vram_budget="auto", video_shift=12.0,
                audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae",
                audio_vae="avae", vae_cache={}, encode_conditions_fn=Mock(),
                load_vae_fn=Mock(), refine_latent_fn=Mock(), condition_video_vae="vvae",
            )
        self.assertIs(out, images)
        self.assertEqual(face_refine._DETECTOR_CACHE, {})
        self.assertEqual(face_refine._IDENTITY_CACHE, {})
        self.assertIsNone(fake_det.predictor)
        self.assertIsNone(fake_sub.session)
        self.assertIsNone(fake_app.det_model)
        self.assertEqual(fake_app.models, {})

    def test_cancel_roundtrip_stores_fp16_delta_and_evicts_vaes(self):
        images = torch.full((5, 64, 64, 3), 0.4, dtype=torch.float32)
        decode_vae = SimpleNamespace(
            decode=lambda z: torch.full((5, 256, 256, 3), 0.4 + 0.1 * float(z.mean().item())),
        )
        encode_vae = SimpleNamespace(encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)))
        vae_cache = {"dec": decode_vae, "enc": encode_vae}
        seen_deltas = []
        orig_stitch = face_refine.stitch_residual_tracks

        def capture_stitch(base, deltas, transforms, **kwargs):
            seen_deltas.extend(deltas)
            # Both decode and encode VAEs must already be evicted before stitching.
            self.assertEqual(vae_cache, {})
            return orig_stitch(base, deltas, transforms, **kwargs)

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=[([(10, 10, 40, 40)], [0.9])] * 5),
              patch.object(face_refine, "stitch_residual_tracks", side_effect=capture_stitch)):
            out = face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "vae_roundtrip_cancel": True, "colour_match": 0.0, "blend": 1.0,
                        "fallback_detector": "none"},
                model_type="FL2VA", prompt="portrait", checkpoint="base.safetensors", loras=(),
                sampler="euler", seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0,
                spark=None, residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="minimax_h3_crispvae_int8_convrot.safetensors", audio_vae="avae",
                vae_cache=vae_cache,
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda name, *a, **kw: decode_vae if "crispvae" in name else encode_vae,
                refine_latent_fn=lambda *a, **kw: (self.assertEqual(vae_cache, {}), {"samples": torch.ones((1, 24, 2, 8, 8))})[1],
                condition_video_vae="enc_vae.safetensors",
            )
        self.assertEqual(len(seen_deltas), 1)
        self.assertEqual(seen_deltas[0].dtype, torch.float16)
        self.assertGreater(float(out[0, 25, 25, 0]), 0.45)

    def test_head_box_from_seg_polygon_and_fallback_track_discovery(self):
        import numpy as np

        # Person bbox spans x=[100, 220], y=[50, 450], but top seg polygon leans left around x=118.
        poly = np.array([[106, 52], [130, 52], [126, 95], [110, 95], [210, 440], [100, 440]], dtype=np.float32)
        hx0, hy0, hx1, hy1 = face_refine._head_box_from_person((100.0, 50.0, 220.0, 450.0), mask_pts=poly)
        self.assertAlmostEqual((hx0 + hx1) * 0.5, 118.0, delta=2.0)
        self.assertEqual(hy0, 50.0)
        self.assertLess(hy1, 120.0)

        # Existing face sits in the middle of person 1's bbox (e.g. medium shot): must NOT duplicate.
        # Person 2 is top-cropped (y0=0, torso only): must be rejected without zoomed face confirmation.
        # Person 3 is genuinely distant, upright, and uncropped: becomes a fallback track.
        existing = [{"boxes": [(20.0, 60.0, 50.0, 90.0)] * 4, "detected": [True] * 4}]
        person_heads = {
            fi: [
                ((20.0, 10.0, 50.0, 35.0), (10.0, 10.0, 60.0, 200.0), 0.9),    # already tracked
                ((90.0, 0.0, 115.0, 25.0), (80.0, 0.0, 130.0, 180.0), 0.85),   # top-cropped torso
                ((190.0, 40.0, 208.0, 62.0), (175.0, 40.0, 225.0, 180.0), 0.7), # distant upright
            ]
            for fi in range(4)
        }
        imgs = torch.zeros((4, 300, 256, 3), dtype=torch.float32)
        with patch.object(face_refine, "_detect_person_heads", return_value=person_heads):
            fb = face_refine._discover_fallback_person_tracks(
                imgs, existing, "yolo26s-seg.pt", confidence=0.35, min_face_frames=3,
            )
        self.assertEqual(len(fb), 1)
        self.assertTrue(fb[0]["is_fallback"])
        self.assertEqual(fb[0]["detected"], [True, True, True, True])
        self.assertGreater(fb[0]["boxes"][0][0], 185.0)

    def test_apply_face_refine_falls_back_to_person_seg_when_no_faces(self):
        images = torch.full((5, 300, 300, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.full((5, 256, 256, 3), 0.4 + 0.1 * float(z.mean().item())),
        )
        # Distant upright person at y=[40, 180] -> tight head box height = 21px <= 36px.
        person_heads = {fi: [((140.0, 40.0, 158.0, 61.0), (125.0, 40.0, 175.0, 180.0), 0.8)] for fi in range(5)}
        calls = []

        def fake_refine(*a, **kw):
            calls.append(kw.get("video_mask"))
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=[([], [])] * 5),
              patch.object(face_refine, "_detect_person_heads", return_value=person_heads)):
            out = face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "vae_roundtrip_cancel": True, "colour_match": 0.0, "blend": 1.0,
                        "fallback_detector": "yolo26s-seg.pt"},
                model_type="FL2VA", prompt="distant character", checkpoint="base.safetensors", loras=(),
                sampler="euler", seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0,
                spark=None, residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="vae.safetensors", audio_vae="avae",
                vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vae.safetensors",
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].flatten().tolist(), [1.0, 1.0])
        self.assertGreater(float(out[0, 50, 149, 0]), 0.45)
        # Body area below the head must remain untouched.
        self.assertAlmostEqual(float(out[0, 140, 149, 0]), 0.4, places=4)

    def test_crop_border_taper_prefilter_and_bf16_refmod_storage(self):
        # Even when a face rect covers the whole canvas, _build_paste_masks must taper to 0 at crop borders.
        dev = torch.device("cpu")
        mask = face_refine._build_paste_masks(
            128, 128, [(0.0, 0.0, 128.0, 128.0)], "face_ellipse", 16, 6, dev, None,
        )
        self.assertAlmostEqual(float(mask[0, 0, 0, 64]), 0.0, places=5)
        self.assertAlmostEqual(float(mask[0, 0, 64, 0]), 0.0, places=5)
        self.assertGreater(float(mask[0, 0, 64, 64]), 0.9)

        # High downscale ratio (far face: 768px canvas -> 40px box) triggers area prefiltering to ~80px.
        big = torch.ones((1, 3, 768, 768), dtype=torch.float32)
        small = face_refine._prefilter_for_warp(big, [(10.0, 10.0, 40.0, 40.0)])
        self.assertEqual(tuple(small.shape[-2:]), (80, 80))

        # 16-bit visual RefMod tensors stay 16-bit after replay_blocks to halve host RAM.
        refmod_replay = load_plugin_module("refmod_replay")
        mod = SimpleNamespace(
            latent=torch.ones((1, 24, 1, 8, 8), dtype=torch.bfloat16),
            metadata=lambda: {"kind": "image"},
        )
        entry = SimpleNamespace(source=mod, strength=0.8, copies=1, components="all",
                                visual_strength=1.0, audio_strength=1.0, latent_scale=0.75)
        blocks = refmod_replay.replay_blocks(
            [entry], include_audio=False, max_blocks=1, latent_scale=0.75, compact_dtype=True,
        )
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["latent"].dtype, torch.bfloat16)

    def test_face_refine_respects_piflow_and_scheduler_sigmas(self):
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda _z: torch.full((5, 256, 256, 3), 0.4),
        )
        captured_sigmas = []

        def fake_refine(*a, **kw):
            captured_sigmas.append((a[5], a[6].clone()))
            return {"samples": torch.zeros((1, 24, 2, 8, 8))}

        per_frame = [([(20, 20, 60, 60)], [0.95])] * 5
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 4, "denoise": 0.4,
                        "fallback_detector": "none"},
                model_type="FL2VA", prompt="p", checkpoint="base", loras=(), sampler="piflow", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
                scheduler="default",
            )
        self.assertEqual(len(captured_sigmas), 1)
        self.assertEqual(captured_sigmas[0][0], "piflow")
        expected_piflow = load_plugin_module("refine_request").sampling_profile("piflow", 4, 0.4, 12.0)[1]
        torch.testing.assert_close(captured_sigmas[0][1], expected_piflow)

    def test_pipeline_refmods_are_released_before_refine(self):
        entry = object()
        face, body = {"enabled": True}, {"enabled": True, "region": "body"}
        with patch.object(sampler_node, "clear_refmod_cache") as clear:
            self.assertEqual(sampler_node.release_pipeline_refmods([body, face], (entry,)), ())
            face["use_pipeline_refmods"] = True
            self.assertEqual(sampler_node.release_pipeline_refmods([body, face], (entry,)), (entry,))
            self.assertEqual(clear.call_count, 2)
        with patch.object(sampler_node, "apply_face_refine", side_effect=lambda images, *_, **__: images + 1) as run:
            self.assertEqual(sampler_node.run_refine_passes(0, None, [body, face], residency_policy="Release After Run"), 2)
        self.assertEqual([c.kwargs["config"] for c in run.call_args_list], [body, face])
        self.assertEqual([c.kwargs["residency_policy"] for c in run.call_args_list],
                         [sampler_node.AUTOMATIC, "Release After Run"])

    def test_body_settings_auto_custom_and_validation(self):
        node = sampler_v2.TelaBodyRefineSettings
        self.assertEqual(node.define_schema().node_id, "MieTelaBodyRefineSettings")
        prior = {"face_refine": {"enabled": True}}
        auto = node.execute(options=prior, tuning={"tuning": "auto", "steps": 40}).args[0]
        self.assertEqual(auto["face_refine"], prior["face_refine"])
        self.assertNotIn("body_refine", prior)
        self.assertEqual((auto["body_refine"]["steps"], auto["body_refine"]["region"]), (4, "body"))
        custom = node.execute(tuning={"tuning": "custom", "steps": 8, "canvas_size": 640}).args[0]["body_refine"]
        self.assertEqual((custom["steps"], custom["canvas_size"]), (8, 640))
        for bad in ({"canvas_size": 100}, {"steps": 0}):
            with self.assertRaises(ValueError):
                node.execute(tuning={"tuning": "custom", **bad})
        with self.assertRaises(ValueError):
            node.execute(tuning={"tuning": "best"})
        face = sampler_v2.TelaFaceRefineSettings.execute(enabled=True, tuning="auto", denoise=.2, padding=4.0).args[0]["face_refine"]
        self.assertEqual((face["denoise"], face["padding"], face["refmod_scale"]), (.2, 2.5, 1.0))

    def test_body_canvas_mask_and_closeup_weight(self):
        track = {"boxes": [(400, 100, 700, 700)] * 5, "detected": [True] * 5}
        cw, ch = face_refine._body_canvas(track, 1344, 768, 1.15, 0)
        self.assertEqual((cw % 32, ch % 32), (0, 0))
        self.assertAlmostEqual(cw / ch, .5, delta=.05)
        self.assertLessEqual(cw * ch, 1.05 * 1024 * 1024)
        body = face_refine.build_track_transform(track, 1344, 768, cw, ch, padding=1.15, taper_closeups=False)
        self.assertEqual(max(body["weights"]), 1.0)
        self.assertEqual(max(face_refine.build_track_transform(track, 1344, 768, cw, ch, padding=1.15)["weights"]), 0.0)

        class Boxes:
            xyxy = torch.tensor([[0., 0., 10., 10.], [16., 8., 48., 60.]])
            def __len__(self):
                return 2
        found = Mock(boxes=Boxes())
        found.masks.data = torch.stack([torch.zeros(64, 64), torch.ones(64, 64)])
        lost = Mock(masks=None)
        detector = Mock()
        detector.predict.return_value = [lost, found, lost]
        masks = face_refine._person_masks(torch.zeros(3, 64, 64, 3), detector, [(16, 8, 32, 52)] * 3, 0)
        self.assertEqual(tuple(masks.shape), (3, 1, 64, 64))
        self.assertEqual(float(masks.min()), 1.0)
        detector.predict.return_value = [lost] * 3
        self.assertIsNone(face_refine._person_masks(torch.zeros(3, 64, 64, 3), detector, [(16, 8, 32, 52)] * 3, 0))

    def test_body_follow_tracks_motion_and_stops_at_cuts(self):
        torch.manual_seed(5)
        texture = torch.nn.functional.interpolate(torch.rand(1, 3, 20, 12), size=(120, 72), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)
        images = torch.full((12, 180, 320, 3), 0.4)
        for i in range(12):
            images[i, 30:150, 60 + 4 * i:132 + 4 * i] = texture
        boxes = [(60 + 4 * i, 30, 132 + 4 * i, 150) if i < 3 else None for i in range(12)]
        track = {"boxes": boxes, "detected": [i < 3 for i in range(12)]}
        face_refine._follow_bodies(images, [track], [9])
        self.assertEqual(track["detected"], [True] * 9 + [False] * 3)
        self.assertAlmostEqual(track["boxes"][8][0], 92, delta=4)
        limited = {"boxes": [*boxes], "detected": [i < 3 for i in range(12)]}
        limited["boxes"][3:] = [None] * 9
        face_refine._follow_bodies(images, [limited], [], limit=2)
        self.assertEqual(sum(limited["detected"]), 5)

    def test_text_cond_cache_and_supplied_base_positive(self):
        face_refine.clear_text_cond_cache()
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda _z: torch.full((5, 256, 256, 3), 0.45),
        )
        encode_fn = Mock(return_value=([[torch.ones((1, 4, 5120), dtype=torch.bfloat16), {"minimax_token_tags": torch.ones(4)}]], object()))
        per_frame = [([(10, 10, 40, 40)], [0.9])] * 5
        common = dict(
            config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3, "fallback_detector": "none"},
            model_type="Ref2VA", prompt="cached prompt", checkpoint="base", loras=(), sampler="euler", seed=1,
            vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
            host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
            encode_conditions_fn=encode_fn, load_vae_fn=lambda *a, **kw: fake_vae,
            refine_latent_fn=lambda *a, **kw: {"samples": torch.zeros((1, 24, 2, 8, 8))},
            condition_video_vae="vvae", plato_key="plato.safetensors",
        )
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            face_refine.apply_face_refine(images, None, **common)
            face_refine.apply_face_refine(images, None, **common)
            # Second call hits CPU text-conditioning cache; plato_key was forwarded on the first.
            self.assertEqual(encode_fn.call_count, 1)
            self.assertEqual(encode_fn.call_args.kwargs.get("plato_key"), "plato.safetensors")

            # Passing base_positive directly skips encode_conditions_fn completely.
            encode_fn2 = Mock()
            supplied = [[torch.ones((1, 4, 5120)), {"minimax_refs": [{"kind": "image"}], "minimax_token_tags": torch.ones(4)}]]
            captured = {}
            face_refine.apply_face_refine(
                images, None,
                **{**common, "encode_conditions_fn": encode_fn2,
                   "refine_latent_fn": lambda *a, **kw: (captured.setdefault("pos", a[2]), {"samples": torch.zeros((1, 24, 2, 8, 8))})[1],
                   "base_positive": supplied},
            )
            encode_fn2.assert_not_called()
            self.assertNotIn("minimax_refs", captured["pos"][0][1])

    def test_crowd_inline_id_skips_steady_unambiguous_frames(self):
        import numpy as np

        # Two well-separated people steady for 10 frames: ArcFace should run only on frame 0 (init),
        # NOT on every frame 1..9 (checkpoint is 12).
        per_frame = [([(10, 10, 50, 50), (200, 10, 240, 50)], [0.9, 0.9])] * 10
        imgs = torch.zeros((10, 128, 256, 3))
        emb_mock = Mock(return_value=np.array([1.0, 0.0], dtype=np.float32))
        with patch.object(face_refine, "_face_embedding", emb_mock):
            tracks = face_refine.track_all_faces(per_frame, min_face_frames=3, identity_app=object(), images=imgs)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(emb_mock.call_count, 2)

    def test_active_frame_span_trimming_and_audio_slicing(self):
        # 39-frame clip where face is only active on frames 13..16 -> trims to [12, 17) (5 frames, T=2).
        weights = [0.0] * 39
        for i in range(13, 17):
            weights[i] = 1.0
        self.assertEqual(face_refine._active_frame_span(weights, 39), (12, 17))

        images = torch.full((39, 128, 128, 3), 0.4, dtype=torch.float32)
        audio_latent = torch.arange(65, dtype=torch.float32).view(1, 1, 1, 65).expand(1, 32, 2, 65).contiguous()
        seen_encode_frames = []
        seen_audio_shapes = []

        def fake_encode(x):
            seen_encode_frames.append(int(x.shape[0]))
            return torch.zeros((1, 24, 2, 8, 8))

        def fake_decode(z):
            return torch.full((5, 256, 256, 3), 0.4 + 0.2 * float(z.mean().item()))

        def fake_refine(*a, **kw):
            seen_audio_shapes.append((tuple(a[1].shape), float(a[1][0, 0, 0, 0].item())))
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        fake_vae = SimpleNamespace(encode=fake_encode, decode=fake_decode)
        per_frame = [([(20, 20, 60, 60)], [0.95]) if 13 <= i <= 16 else ([], []) for i in range(39)]
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            out = face_refine.apply_face_refine(
                images, audio_latent,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "fallback_detector": "none", "colour_match": 0.0, "blend": 1.0},
                model_type="Ref2VA", prompt="trim test", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae, refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )
        self.assertEqual(seen_encode_frames, [5])
        # s0=12 -> audio offset a0 = 12 * 5 // 3 = 20, len = h3_audio_steps(5) = 8.
        self.assertEqual(seen_audio_shapes, [((1, 32, 2, 8), 20.0)])
        # Active frame 14 modified inside face; inactive frame 0 untouched.
        self.assertGreater(float(out[14, 40, 40, 0]), 0.5)
        self.assertTrue(torch.equal(out[0], images[0]))

    def test_adaptive_face_canvas_and_short_gap_skips_person_fallback(self):
        small_track = {"boxes": [(100.0, 100.0, 180.0, 180.0)] * 5, "detected": [True] * 5}   # 80px
        med_track = {"boxes": [(200.0, 100.0, 320.0, 220.0)] * 5, "detected": [True] * 5}     # 120px
        large_track = {"boxes": [(400.0, 100.0, 560.0, 260.0)] * 5, "detected": [True] * 5}   # 160px
        tiny_track = {"boxes": [(10.0, 10.0, 30.0, 30.0)] * 5, "detected": [True] * 5}        # 20px

        # Single face always gets exact configured canvas_size.
        self.assertEqual(face_refine._scene_face_canvases([small_track], 512), [512])
        self.assertEqual(face_refine._scene_face_canvases([small_track], 768), [768])
        self.assertEqual(face_refine._scene_face_canvases([small_track], 256), [256])

        # Multi-face scene: largest face gets exact canvas_size, smaller faces scale proportionally.
        self.assertEqual(
            face_refine._scene_face_canvases([large_track, med_track, small_track, tiny_track], 512),
            [512, 384, 256, 256],
        )
        self.assertEqual(
            face_refine._scene_face_canvases([large_track, med_track, small_track, tiny_track], 768),
            [768, 576, 384, 256],
        )

        # 2-frame interior gap is handled by optical flow without loading fallback person YOLO.
        tr_short = {"boxes": [(10, 10, 50, 50), None, None, (12, 10, 52, 50)],
                    "detected": [True, False, False, True], "seg": 0}
        with patch.object(face_refine, "_detect_person_heads") as det_heads:
            face_refine._apply_person_fallback(torch.zeros((4, 128, 128, 3)), [tr_short], "person_yolov8m-seg.pt")
            det_heads.assert_not_called()

        # 3-frame interior gap still triggers fallback person YOLO.
        tr_long = {"boxes": [(10, 10, 50, 50), None, None, None, (12, 10, 52, 50)],
                   "detected": [True, False, False, False, True], "seg": 0}
        with patch.object(face_refine, "_detect_person_heads", return_value={}) as det_heads:
            face_refine._apply_person_fallback(torch.zeros((5, 128, 128, 3)), [tr_long], "person_yolov8m-seg.pt")
            det_heads.assert_called_once()

    def test_temporal_face_mask_is_strictly_binary_for_fractional_weights(self):
        # Fractional weights from close-up tapering or causal fade-in MUST NOT leak into Tela's
        # latent mask_video (which would leave un-denoised Gaussian noise in the latent).
        detected = [True] * 22
        weights = [0.25, 0.5, 0.75, 0.4, 0.6] + [0.0] * 4 + [0.35] * 13
        mask = face_refine._temporal_face_mask(detected, 7, weights).flatten().tolist()
        # Slots: [0]=0.25->1, [1-4]=0.5..0.6->1, [5-8]=0.0->0, [9-12..18-21]=0.35->1
        self.assertEqual(mask, [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])

    def test_close_faces_voronoi_prevents_cross_bleed_and_preserves_symmetry(self):
        base = torch.full((2, 128, 160, 3), 0.5, dtype=torch.float32)
        # Two faces right next to each other (cheeks nearly touching: x=[30,70] and x=[74,114]).
        t_left = face_refine.build_track_transform(
            {"boxes": [(30.0, 44.0, 70.0, 84.0)] * 2, "detected": [True, True]},
            160, 128, 128, 128, padding=2.5, smooth_window=1,
        )
        t_right = face_refine.build_track_transform(
            {"boxes": [(74.0, 44.0, 114.0, 84.0)] * 2, "detected": [True, True]},
            160, 128, 128, 128, padding=2.5, smooth_window=1,
        )
        d_left = torch.full((2, 128, 128, 3), 0.25, dtype=torch.float32)
        d_right = torch.full((2, 128, 128, 3), -0.25, dtype=torch.float32)

        out_lr = face_refine.stitch_residual_tracks(
            base, [d_left, d_right], [t_left, t_right],
            mask_dilation=20, feather=10, colour_match=0.0, blend=1.0,
        )
        out_rl = face_refine.stitch_residual_tracks(
            base, [d_right, d_left], [t_right, t_left],
            mask_dilation=20, feather=10, colour_match=0.0, blend=1.0,
        )
        self.assertTrue(torch.allclose(out_lr, out_rl, atol=1e-5))
        # Center of left face (x=50, y=64) must receive ONLY left delta (+0.25 -> 0.75), zero right bleed.
        self.assertAlmostEqual(float(out_lr[0, 64, 50, 0]), 0.75, places=3)
        # Center of right face (x=94, y=64) must receive ONLY right delta (-0.25 -> 0.25), zero left bleed.
        self.assertAlmostEqual(float(out_lr[0, 64, 94, 0]), 0.25, places=3)

    def test_center_targeted_face_selection_ignores_larger_neighbor_in_crop(self):
        import numpy as np

        angles = np.linspace(0, 2 * np.pi, 106, endpoint=False)
        center_pts = np.stack([64.0 + 12.0 * np.cos(angles), 64.0 + 12.0 * np.sin(angles)], axis=1).astype(np.float32)
        neighbor_pts = np.stack([18.0 + 18.0 * np.cos(angles), 64.0 + 18.0 * np.sin(angles)], axis=1).astype(np.float32)
        center_face = SimpleNamespace(
            bbox=[52, 52, 76, 76], landmark_2d_106=center_pts,
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        larger_neighbor = SimpleNamespace(
            bbox=[0, 44, 38, 84], landmark_2d_106=neighbor_pts,
            embedding=np.array([0.0, 1.0], dtype=np.float32),
        )
        app = SimpleNamespace(get=lambda _bgr: [larger_neighbor, center_face])
        crops = torch.zeros((2, 128, 128, 3), dtype=torch.float32)

        hulls = face_refine._extract_face_hulls(crops, app, face_rects=[(52.0, 52.0, 24.0, 24.0)] * 2)
        self.assertIsNotNone(hulls)
        # Hull centroid must be around x=64 (centered target), not x=18 (larger neighbor).
        self.assertAlmostEqual(float(hulls[0][:, 0].mean()), 64.0, delta=3.0)

        emb = face_refine._face_embedding(crops[0], app, prefer_center=True)
        self.assertAlmostEqual(float(emb[0]), 1.0, places=5)

    def test_crowd_safe_person_fallback_does_not_steal_neighbor_head(self):
        # Track A misses frames 1..3 while Track B is active right next to it at x=[80, 120].
        # Only Track B's head is returned by the person detector; Track A must NOT steal Track B's box.
        tr_a = {"boxes": [(20.0, 40.0, 60.0, 80.0), None, None, None, (22.0, 40.0, 62.0, 80.0)],
                "detected": [True, False, False, False, True], "seg": 0}
        tr_b = {"boxes": [(80.0, 40.0, 120.0, 80.0)] * 5,
                "detected": [True] * 5, "seg": 0}
        person_heads = {fi: [((80.0, 40.0, 120.0, 80.0), (65.0, 40.0, 135.0, 200.0), 0.9)] for fi in (1, 2, 3)}
        with patch.object(face_refine, "_detect_person_heads", return_value=person_heads):
            face_refine._apply_person_fallback(torch.zeros((5, 220, 200, 3)), [tr_a, tr_b], "person_yolov8m-seg.pt")
        self.assertIsNone(tr_a["boxes"][1])
        self.assertIsNone(tr_a["boxes"][2])
        self.assertIsNone(tr_a["boxes"][3])

    def test_close_face_transient_glitch_guards(self):
        import numpy as np

        # 1. Short <=3-frame flanked dropout stays active (no pop-off glitch); 5-frame gap still drops.
        short_gap = {
            "boxes": [(40.0, 40.0, 80.0, 80.0), None, None, (42.0, 40.0, 82.0, 80.0)],
            "detected": [True, False, False, True],
        }
        xf_short = face_refine.build_track_transform(short_gap, 256, 256, 128, 128, smooth_window=3)
        self.assertTrue(all(w == 1.0 for w in xf_short["weights"]))

        long_gap = {
            "boxes": [(40.0, 40.0, 80.0, 80.0), None, None, None, None, None, (42.0, 40.0, 82.0, 80.0)],
            "detected": [True, False, False, False, False, False, True],
        }
        xf_long = face_refine.build_track_transform(long_gap, 256, 256, 128, 128, smooth_window=3)
        self.assertEqual(xf_long["weights"][3], 0.0)

        # 2. Signed-pixel Voronoi never wraps a large face around the far side of a small neighbor.
        # Large face: x=[20, 180] (r=80), small face: x=[190, 220] (r=15). Far right of small face x=230 belongs to small.
        vw_large, vw_small = face_refine._voronoi_track_weights(
            [[(20.0, 20.0, 180.0, 180.0)], [(190.0, 85.0, 220.0, 115.0)]],
            0, 0, 256, 200, torch.device("cpu"),
        )
        self.assertGreater(float(vw_small[0, 0, 100, 230]), 0.99)
        self.assertLess(float(vw_large[0, 0, 100, 230]), 0.01)

        # 3. Heavy overlap in _suppress_neighbor_faces_in_mask falls back instead of leaving a tiny sliver.
        mask = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        mask[0, 0, 20:44, 20:44] = 1.0
        kept = face_refine._suppress_neighbor_faces_in_mask(
            mask, [(0.0, 0.0, 64.0, 64.0)], 64, 64, [[(18.0, 18.0, 46.0, 46.0)]], torch.device("cpu"),
        )
        self.assertTrue(torch.equal(kept, mask))

        # 4. Off-center lone neighbor in crop returns None when prefer_center=True (no false ID mismatch).
        edge_only = SimpleNamespace(bbox=[0, 40, 24, 64], embedding=np.array([0.0, 1.0], dtype=np.float32))
        app = SimpleNamespace(get=lambda _bgr: [edge_only])
        self.assertIsNone(face_refine._face_embedding(torch.zeros((128, 128, 3)), app, prefer_center=True))

        # 5. Crowd reach rejects a sudden 2.5x merged-two-face scale jump on a 1-frame step.
        self.assertFalse(face_refine._within_reach((40.0, 20.0, 140.0, 120.0), (50.0, 50.0, 90.0, 90.0), 1, 40.0, crowd=True))

    def test_face_refine_v2_settings_and_two_stage_execution(self):
        node = sampler_v2.TelaFaceRefineV2Settings
        self.assertEqual(node.define_schema().node_id, "MieTelaFaceRefineV2Settings")
        cfg = node.execute(
            coarse_canvas=384, coarse_steps=2, coarse_denoise=0.25,
            feature_canvas=256, feature_steps=2, feature_denoise=0.28,
            tuning={"tuning": "custom", "fallback_detector": "none", "colour_match": 0.0},
        ).args[0]["face_refine"]
        self.assertTrue(cfg["two_stage"])
        self.assertEqual((cfg["coarse_canvas"], cfg["feature_canvas"]), (384, 256))

        for bad in ({"coarse_canvas": 300}, {"feature_canvas": 128}, {"coarse_denoise": 1.2}, {"feature_steps": -1}):
            with self.assertRaises(ValueError):
                node.execute(**bad)

        # Core feature box tightens to inner eyes + nose + mouth region and preserves close-up taper.
        tr = {"boxes": [(100.0, 100.0, 200.0, 200.0)], "detected": [True], "mean_area": 10000.0}
        core = face_refine._core_feature_track(tr)
        self.assertEqual(core["boxes"][0], (110.0, 114.0, 190.0, 188.0))
        closeup = {"boxes": [(100.0, 50.0, 400.0, 380.0)] * 5, "detected": [True] * 5, "mean_area": 99000.0}
        core_cu = face_refine._core_feature_track(closeup)
        xf_cu = face_refine.build_track_transform(core_cu, 512, 512, 256, 256, padding=1.35, smooth_window=1)
        self.assertTrue(all(w == 0.0 for w in xf_cu["weights"]))

        # Two-stage execution: 1 detection, 1 text cond encode, 2 refine stages (Stage 1 keeps worker warm).
        face_refine.clear_text_cond_cache()
        images = torch.full((5, 256, 256, 3), 0.4, dtype=torch.float32)
        seen_canvases = []
        seen_policies = []
        seen_seeds = []

        def fake_encode(x):
            seen_canvases.append((int(x.shape[1]), int(x.shape[2])))
            h_lat, w_lat = int(x.shape[1]) // 16, int(x.shape[2]) // 16
            return torch.zeros((1, 24, 2, h_lat, w_lat))

        def fake_decode(z):
            h_px, w_px = int(z.shape[-2]) * 16, int(z.shape[-1]) * 16
            return torch.full((5, h_px, w_px, 3), 0.4 + 0.1 * float(z.mean().item()))

        def fake_refine(*a, **kw):
            seen_policies.append(kw.get("residency_policy"))
            seen_seeds.append(a[7])
            return {"samples": torch.ones_like(a[0])}

        fake_vae = SimpleNamespace(encode=fake_encode, decode=fake_decode)
        encode_cond_fn = Mock(return_value=([["pos", {}]], object()))
        det_mock = Mock(return_value=[([(80, 80, 160, 160)], [0.95])] * 5)

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", det_mock)):
            out = face_refine.apply_face_refine(
                images, None, config=cfg, model_type="Ref2VA", prompt="portrait v2",
                checkpoint="base", loras=(), sampler="euler", seed=42, vram_budget="auto",
                video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="Release After Run",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae",
                vae_cache={}, encode_conditions_fn=encode_cond_fn,
                load_vae_fn=lambda *a, **kw: fake_vae, refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )
        det_mock.assert_called_once()
        encode_cond_fn.assert_called_once()
        self.assertEqual(seen_canvases, [(384, 384), (256, 256)])
        self.assertEqual(seen_policies, [face_refine.AUTOMATIC, "Release After Run"])
        self.assertEqual(seen_seeds, [42, 1042])
        # Center of inner face got refined by both stages (+0.1 + 0.1 = 0.6).
        self.assertGreater(float(out[0, 120, 120, 0]), 0.55)

    def test_body_refine_scene_canvas_backward_follow_and_neighbor_exclusion(self):
        # 1. Scene-relative body canvases when custom size > 0.
        big_p = {"boxes": [(100.0, 50.0, 400.0, 650.0)] * 4, "detected": [True] * 4}     # 300x600
        small_p = {"boxes": [(600.0, 200.0, 750.0, 500.0)] * 4, "detected": [True] * 4}  # 150x300 (half size)
        c_big, c_small = face_refine._scene_body_canvases([big_p, small_p], 1280, 720, 1.15, 768)
        self.assertGreater(c_big[0] * c_big[1], c_small[0] * c_small[1])
        self.assertEqual((c_big[0] % 32, c_big[1] % 32, c_small[0] % 32, c_small[1] % 32), (0, 0, 0, 0))

        # 2. Backward optical-flow body tracking fills leading missed frames before first detection.
        torch.manual_seed(9)
        texture = torch.nn.functional.interpolate(torch.rand(1, 3, 20, 12), size=(120, 72), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)
        images = torch.full((8, 180, 320, 3), 0.4)
        for i in range(8):
            images[i, 30:150, 60 + 4 * i:132 + 4 * i] = texture
        # Only detected on frames 4..7; frames 0..3 should be tracked backwards.
        boxes = [None, None, None, None] + [(60 + 4 * i, 30, 132 + 4 * i, 150) for i in range(4, 8)]
        track = {"boxes": boxes, "detected": [False] * 4 + [True] * 4}
        face_refine._follow_bodies(images, [track], [])
        self.assertEqual(track["detected"], [True] * 8)
        self.assertAlmostEqual(track["boxes"][0][0], 60.0, delta=6.0)

        # 3. _person_masks subtracts a distinct neighboring person's silhouette from the tracked person.
        class TwoBoxes:
            xyxy = torch.tensor([[0.0, 8.0, 24.0, 60.0], [28.0, 8.0, 56.0, 60.0]])
            def __len__(self):
                return 2
        m_other = torch.zeros(64, 64)
        m_other[:, :28] = 1.0
        m_target = torch.zeros(64, 64)
        m_target[:, 20:56] = 1.0  # overlaps neighbor in cols 20..28
        res = Mock(boxes=TwoBoxes())
        res.masks.data = torch.stack([m_other, m_target])
        det = Mock()
        det.predict.return_value = [res]
        masks = face_refine._person_masks(torch.zeros(1, 64, 64, 3), det, [(28.0, 8.0, 28.0, 52.0)], dilation=0)
        # Neighbor region (col 22) suppressed; target interior (col 40) preserved.
        self.assertLess(float(masks[0, 0, 32, 22]), 0.1)
        self.assertGreater(float(masks[0, 0, 32, 40]), 0.9)

    def test_apply_face_refine_flushes_dynamic_vram_cast_buffers_before_tela_refine(self):
        events = []
        images = torch.full((5, 128, 128, 3), 0.4)
        fake_vae = SimpleNamespace(
            encode=lambda x: (events.append("vae_encode"), torch.zeros((1, 24, 2, 8, 8)))[1],
            decode=lambda z: torch.full((5, 256, 256, 3), 0.4),
        )
        encode_fn = Mock(side_effect=lambda *a, **kw: (events.append("text_encode"), ([["pos", {}]], object()))[1])
        refine_fn = Mock(side_effect=lambda *a, **kw: (events.append("tela_refine"), {"samples": torch.zeros((1, 24, 2, 8, 8))})[1])
        per_frame = [([(40, 40, 80, 80)], [0.9]) for _ in range(5)]
        reset_cast = Mock(side_effect=lambda: events.append("reset_cast_buffers"))
        face_refine.clear_text_cond_cache()
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame),
              patch.object(face_refine.model_management, "reset_cast_buffers", reset_cast, create=True)):
            face_refine.apply_face_refine(
                images, None, config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                                      "fallback_detector": "none"},
                model_type="Ref2VA", prompt="cast_buf_test", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=encode_fn, load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=refine_fn, condition_video_vae="vvae",
            )
        t_idx = events.index("text_encode")
        v_idx = events.index("vae_encode")
        r_idx = events.index("tela_refine")
        resets = [i for i, e in enumerate(events) if e == "reset_cast_buffers"]
        # Flushed after Qwen3-VL text encoding (before Video VAE) and after Video VAE (before Tela refine).
        self.assertTrue(any(t_idx < i < v_idx for i in resets), events)
        self.assertTrue(any(v_idx < i < r_idx for i in resets), events)

    def test_expanded_bundle_refmods_group_into_one_identity_and_unload_vbars(self):
        import numpy as np

        refmod_options = load_plugin_module("refmod_options")
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        decode_calls = []
        vbar_mock = Mock()
        fake_patcher = SimpleNamespace(
            load_device="cuda:0",
            partially_unload=Mock(),
            model=SimpleNamespace(dynamic_vbars={"cuda:0": vbar_mock}),
        )
        fake_vae = SimpleNamespace(
            patcher=fake_patcher,
            encode=lambda x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: (decode_calls.append(tuple(z.shape)), torch.full((5 if z.shape[2] > 1 else 1, 256, 256, 3), 0.5))[1],
        )
        bundle_path = "/models/refmods/kelsey"
        mods = [
            (SimpleNamespace(latent=torch.full((1, 24, 1, 4, 4), float(i), dtype=torch.float16),
                             path=bundle_path, bundle_index=i,
                             metadata=lambda idx=i: {"kind": "image", "tags": ["face close-up"] if idx == 3 else []}), 1.0)
            for i in range(4)
        ]
        entries = tuple(refmod_options.loader_entries(mods))
        # Two face tracks: track 0 matches kelsey, track 1 is a different person.
        per_frame = [([(10, 10, 40, 40), (80, 10, 110, 40)], [0.9, 0.9])] * 5
        captured_refs = []

        def fake_refine(*a, **kw):
            captured_refs.append(a[2][0][1].get("minimax_refs"))
            return {"samples": torch.zeros((1, 24, 2, 8, 8))}

        emb_t0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        emb_t1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        emb_ref = np.array([0.99, 0.05, 0.0], dtype=np.float32)
        face_refine.clear_text_cond_cache()
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame),
              patch.object(face_refine, "_get_identity_app", return_value=object()),
              patch.object(face_refine, "_track_identity_embedding", side_effect=[emb_t0, emb_t1]),
              patch.object(face_refine, "_face_embedding", return_value=emb_ref)):
            face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "fallback_detector": "none", "refmod_entries": entries,
                        "refmod_max_blocks": 2, "identity_match": True, "vae_roundtrip_cancel": False},
                model_type="Ref2VA", prompt="bundle_id_test", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([[torch.ones((1, 2, 5120)), {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine, condition_video_vae="vvae",
            )
        # 1 RefMod thumbnail decode (not 4) + 2 track decodes = 3 total.
        self.assertEqual(len([s for s in decode_calls if s[2] == 1]), 1)
        # Track 0 got 2 blocks starting with the close-up (value 3.0); track 1 got no RefMods.
        self.assertEqual(len(captured_refs[0]), 2)
        self.assertAlmostEqual(float(captured_refs[0][0]["latent"].mean()), 3.0, places=3)
        self.assertIsNone(captured_refs[1])
        # DynamicVRAM VBAR was explicitly released before Tela refine ran.
        fake_patcher.partially_unload.assert_called()
        vbar_mock.free_memory.assert_called()
        vbar_mock.close.assert_called()

    def test_tracking_scale_velocity_bidirectional_flow_and_adaptive_head(self):
        import numpy as np

        # 1. Single-subject impossible 1-frame scale jump is rejected (3x bogus box).
        self.assertFalse(face_refine._within_reach((0.0, 0.0, 120.0, 120.0), (40.0, 40.0, 80.0, 80.0), 1, 40.0, crowd=False))
        # Normal rapid 1.4x zoom on a single subject is accepted.
        self.assertTrue(face_refine._within_reach((32.0, 32.0, 88.0, 88.0), (40.0, 40.0, 80.0, 80.0), 1, 40.0, crowd=False))

        # 2. Scale velocity prediction expands predicted box during an approaching zoom.
        tr = {"last_box": (100.0, 100.0, 160.0, 160.0), "last_frame": 5, "vel": (4.0, 0.0), "vel_h": 6.0}
        px0, py0, px1, py1 = face_refine._predict_box(tr, 7)
        self.assertGreater(py1 - py0, 65.0)
        self.assertGreater((px0 + px1) * 0.5, 134.0)

        # 3. Single-subject track bridges a 20-frame occlusion gap.
        pf = [([(100.0, 100.0, 150.0, 150.0)], [0.95]) if (i < 3 or i >= 23) else ([], []) for i in range(26)]
        tracks = face_refine.track_all_faces(pf, min_face_frames=3)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["det_count"], 6)

        # 4. Bidirectional Lucas-Kanade optical flow bridges a 10-frame curved/moving gap accurately.
        torch.manual_seed(11)
        patch = torch.nn.functional.interpolate(torch.rand(1, 3, 12, 12), size=(48, 48), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)
        imgs = torch.full((14, 180, 320, 3), 0.35, dtype=torch.float32)
        gt_cx = []
        for i in range(14):
            x0 = 40 + 6 * i
            y0 = 60 + int(round(12.0 * np.sin(i * np.pi / 13.0)))
            imgs[i, y0 : y0 + 48, x0 : x0 + 48] = patch
            gt_cx.append((x0 + 24.0, y0 + 24.0))
        boxes = [(40.0 + 6 * i, 60.0, 88.0 + 6 * i, 108.0) if (i in (0, 1, 12, 13)) else None for i in range(14)]
        valid = np.array([b is not None for b in boxes], dtype=bool)
        bridged = face_refine._flow_bridge_center(imgs, boxes, valid, [(0, 14)], max_gap=12)
        self.assertIsNotNone(bridged)
        # Mid-gap frame 6 tracks the vertical arc much closer than linear y=84 interpolation.
        self.assertAlmostEqual(float(bridged[0][6]), gt_cx[6][0], delta=4.0)
        self.assertAlmostEqual(float(bridged[1][6]), gt_cx[6][1], delta=4.0)

        # 5. Adaptive _head_box_from_person scales head height for bust/waist-up vs full-body framing.
        _, fy0, _, fy1 = face_refine._head_box_from_person((100.0, 20.0, 200.0, 420.0))  # full body ar=4.0
        _, by0, _, by1 = face_refine._head_box_from_person((100.0, 20.0, 300.0, 220.0))  # bust/waist-up ar=1.0
        self.assertAlmostEqual((fy1 - fy0) / 400.0, 0.15, places=3)
        self.assertGreater((by1 - by0) / 200.0, 0.24)

    def test_cut_aware_person_masks_prefilter_and_v2_multiband_defaults(self):
        # 1. _person_masks closes small interior holes and never propagates across hard cuts.
        class OneBox:
            xyxy = torch.tensor([[16.0, 8.0, 48.0, 60.0]])
            def __len__(self):
                return 1
        holed = torch.zeros(64, 64)
        holed[10:58, 18:46] = 1.0
        holed[30:33, 30:33] = 0.0  # 3x3 interior hole inside torso
        res_a = Mock(boxes=OneBox())
        res_a.masks.data = holed[None]
        res_b = Mock(boxes=OneBox())
        res_b.masks.data = torch.ones(1, 64, 64)
        lost = Mock(masks=None)
        det = Mock()
        # Frames: [0:holed, 1:lost | cut at 2 | 2:lost, 3:all-ones]
        det.predict.return_value = [res_a, lost, lost, res_b]
        masks = face_refine._person_masks(
            torch.zeros(4, 64, 64, 3), det, [(16.0, 8.0, 32.0, 52.0)] * 4, dilation=0, cuts=[2],
        )
        # Interior 3x3 hole on frame 0 is closed.
        self.assertGreater(float(masks[0, 0, 31, 31]), 0.9)
        # Frame 2 (after cut) warps backward from frame 3 (all-ones), NOT forward from frame 1 (holed shape).
        self.assertGreater(float(masks[2, 0, 2, 2]), 0.9)
        # Frame 1 (before cut) warps forward from frame 0 (background outside box stays 0).
        self.assertLess(float(masks[1, 0, 2, 2]), 0.1)

        # 2. _prefilter_for_warp anti-aliases moderate 1.5x-2.25x downscales as well as >2.25x.
        med = torch.ones((1, 3, 384, 384), dtype=torch.float32)
        pref = face_refine._prefilter_for_warp(med, [(0.0, 0.0, 200.0, 200.0)])
        self.assertEqual(tuple(pref.shape[-2:]), (270, 270))

        # 3. Face Refiner V2 defaults use multiband blending and 3+3 coarse-to-fine steps.
        self.assertEqual(face_refine.DEFAULT_FACE_REFINE_V2["blend_mode"], "multiband")
        self.assertEqual(face_refine.DEFAULT_FACE_REFINE_V2["coarse_steps"], 3)
        self.assertEqual(face_refine.DEFAULT_FACE_REFINE_V2["feature_steps"], 3)

    def test_body_refine_passes_prefer_body_and_track_pose_sig_to_replay(self):
        import json
        import tempfile
        from safetensors.torch import save_file

        replay = load_plugin_module("refmod_replay")
        replay.clear_cache()

        # Build a crouching target video where the person silhouette sits in the lower half.
        images = torch.zeros((5, 128, 128, 3), dtype=torch.float32)
        images[:, 72:120, 24:104, :] = 0.85
        stand_img = torch.zeros((64, 64, 3), dtype=torch.float32)
        stand_img[4:60, 26:38, :] = 0.85
        crouch_img = torch.zeros((64, 64, 3), dtype=torch.float32)
        crouch_img[36:60, 12:52, :] = 0.85

        with tempfile.TemporaryDirectory() as td:
            bundle = pathlib.Path(td) / "pose_id.safetensors"
            meta = {
                "_format_version": 5,
                "kind": "bundle",
                "members": [
                    {"kind": "image", "tags": ["face close-up"], "pose_sig": replay.compute_pose_signature(stand_img)},
                    {"kind": "image", "tags": ["body pose"], "pose_sig": replay.compute_pose_signature(stand_img)},
                    {"kind": "image", "tags": ["body detail"], "pose_sig": replay.compute_pose_signature(crouch_img)},
                ],
            }
            save_file(
                {
                    "ref_0": torch.full((1, 24, 1, 8, 8), 1.0, dtype=torch.float16),
                    "ref_1": torch.full((1, 24, 1, 8, 8), 2.0, dtype=torch.float16),
                    "ref_2": torch.full((1, 24, 1, 8, 8), 3.0, dtype=torch.float16),
                },
                str(bundle),
                metadata={"refmod_meta": json.dumps(meta)},
            )
            entry = SimpleNamespace(source=bundle, strength=1.0, copies=1)
            fake_vae = SimpleNamespace(
                encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
                decode=lambda z: torch.full((5 * z.shape[0], 256, 256, 3), 0.5),
            )
            captured_refs = []
            seen_replay_kwargs = []
            orig_replay = replay.replay_blocks

            def spy_replay(*a, **kw):
                seen_replay_kwargs.append(kw)
                return orig_replay(*a, **kw)

            def fake_refine(*a, **kw):
                captured_refs.append(a[2][0][1].get("minimax_refs"))
                return {"samples": torch.ones((1, 24, 2, 8, 8))}

            person_boxes = [([(16.0, 16.0, 112.0, 120.0)], [0.95])] * 5
            with (patch.object(face_refine, "load_detector", return_value=object()),
                  patch.object(face_refine, "detect_faces", return_value=person_boxes),
                  patch.object(face_refine, "_person_masks", return_value=torch.ones((5, 1, 256, 256))),
                  patch.object(replay, "replay_blocks", side_effect=spy_replay)):
                face_refine.apply_face_refine(
                    images, None,
                    config={
                        "enabled": True, "region": "body", "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "fallback_detector": "none", "refmod_entries": (entry,),
                        "refmod_max_blocks": 2, "identity_match": False, "vae_roundtrip_cancel": False,
                    },
                    model_type="Ref2VA", prompt="crouching pose", checkpoint="base", loras=(), sampler="euler",
                    seed=1, vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                    residency_policy="auto", host_options=None, text_encoder="enc", video_vae="vvae",
                    audio_vae="avae", vae_cache={},
                    encode_conditions_fn=lambda *a, **kw: ([[torch.ones((1, 2, 5120)), {}]], object()),
                    load_vae_fn=lambda *a, **kw: fake_vae,
                    refine_latent_fn=fake_refine, condition_video_vae="vvae",
                )
            self.assertEqual(len(seen_replay_kwargs), 1)
            self.assertEqual(seen_replay_kwargs[0]["prefer"], "body")
            self.assertEqual(len(seen_replay_kwargs[0]["target_pose_sig"]), 36)
            # The matching crouching body detail (value 3.0) wins over standing (2.0) and face (1.0).
            self.assertEqual(round(float(captured_refs[0][0]["latent"].mean())), 3)

    def test_face_refine_never_refines_body_even_with_person_fallback_or_legacy_full_crop(self):
        # 1. Both Face Refine nodes enforce region="face" and omit "full_crop".
        v1_schema = sampler_v2.TelaFaceRefineSettings.define_schema()
        v1_paste = next(i for i in v1_schema.inputs if i["id"] == "paste_region")
        self.assertNotIn("full_crop", v1_paste["options"])
        v1_cfg = sampler_v2.TelaFaceRefineSettings.execute(enabled=True, tuning="custom", region="body").args[0]["face_refine"]
        self.assertEqual(v1_cfg["region"], "face")

        v2_schema = sampler_v2.TelaFaceRefineV2Settings.define_schema()
        v2_tuning = next(i for i in v2_schema.inputs if i["id"] == "tuning")
        v2_custom = next(opt for opt in v2_tuning["options"] if opt["name"] == "custom")
        v2_paste = next(i for i in v2_custom["inputs"] if i["id"] == "paste_region")
        self.assertNotIn("full_crop", v2_paste["options"])
        v2_cfg = sampler_v2.TelaFaceRefineV2Settings.execute(enabled=True, tuning={"tuning": "custom", "region": "body"}).args[0]["face_refine"]
        self.assertEqual(v2_cfg["region"], "face")

        # 2. detector_list hides person/seg models when face models exist.
        with patch.object(
            face_refine.folder_paths, "get_filename_list",
            side_effect=lambda k: ["faceyolo26s.pt", "yolo26n-seg.pt", "yolo26s-seg.pt"] if k == "ultralytics" else [],
        ):
            self.assertEqual(face_refine.detector_list(), ["faceyolo26s.pt"])

        # 3. Legacy paste_region="full_crop" in face refine is coerced to face_ellipse (body stays untouched).
        images = torch.full((5, 300, 300, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.full((5, 256, 256, 3), 0.4 + 0.3 * float(z.mean().item())),
        )
        per_frame = [([(130.0, 60.0, 170.0, 100.0)], [0.95])] * 5
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            out = face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3,
                        "paste_region": "full_crop", "fallback_detector": "none",
                        "colour_match": 0.0, "blend": 1.0, "padding": 3.0},
                model_type="FL2VA", prompt="portrait", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=lambda *a, **kw: {"samples": torch.ones((1, 24, 2, 8, 8))},
                condition_video_vae="vvae",
            )
        # Inside face modified; chest/body inside the 3.0x crop (y=155, x=150) remains untouched!
        self.assertGreater(float(out[0, 80, 150, 0]), 0.6)
        self.assertAlmostEqual(float(out[0, 155, 150, 0]), 0.4, places=4)

        # 4. Person fallback rejects crouching/square torsos and medium turned-away bodies without face confirmation.
        person_heads = {
            fi: [
                ((100.0, 40.0, 132.0, 76.0), (80.0, 40.0, 152.0, 220.0), 0.9),   # medium person (hh=36 > 24), no face -> reject
                ((200.0, 80.0, 218.0, 100.0), (180.0, 80.0, 240.0, 145.0), 0.9), # square torso (ar=1.08 < 1.5) -> reject
            ]
            for fi in range(4)
        }
        with patch.object(face_refine, "_detect_person_heads", return_value=person_heads):
            fb = face_refine._discover_fallback_person_tracks(
                torch.zeros((4, 300, 300, 3)), [], "yolo26s-seg.pt", confidence=0.35, min_face_frames=3,
            )
        self.assertEqual(fb, [])

        # 5. _apply_person_fallback skips top-cropped bodies and clamps box size to tracked face size.
        tr = {"boxes": [(100.0, 50.0, 130.0, 80.0), None, None, None, (100.0, 50.0, 130.0, 80.0)],
              "detected": [True, False, False, False, True], "seg": 0}
        gap_heads = {
            1: [((95.0, 0.0, 135.0, 40.0), (70.0, 0.0, 160.0, 240.0), 0.9)],     # top-cropped -> skip
            2: [((90.0, 40.0, 150.0, 120.0), (60.0, 40.0, 180.0, 280.0), 0.9)],  # 80px > 1.65*30 -> skip
            3: [((96.0, 46.0, 138.0, 90.0), (75.0, 46.0, 160.0, 260.0), 0.9)],   # valid near head -> clamped to <=1.15x face
        }
        with patch.object(face_refine, "_detect_person_heads", return_value=gap_heads):
            face_refine._apply_person_fallback(torch.zeros((5, 300, 300, 3)), [tr], "yolo26s-seg.pt")
        self.assertIsNone(tr["boxes"][1])
        self.assertIsNone(tr["boxes"][2])
        self.assertIsNotNone(tr["boxes"][3])
        bx0, by0, bx1, by1 = tr["boxes"][3]
        self.assertLessEqual(bx1 - bx0, 30.0 * 1.15 + 1e-4)
        self.assertLessEqual(by1 - by0, 30.0 * 1.15 + 1e-4)

        # 6. Misconfigured person/COCO detector passed into face refine refuses to refine body boxes.
        person_det = SimpleNamespace(names={0: "person", 1: "bicycle"})
        self.assertTrue(face_refine._is_person_detector_model(person_det, "custom.pt"))
        self.assertFalse(face_refine._is_person_detector_model(SimpleNamespace(names={0: "face"}), "face.pt"))
        det_spy = Mock()
        with (patch.object(face_refine, "load_detector", return_value=person_det),
              patch.object(face_refine, "detect_faces", det_spy),
              patch.object(face_refine, "_discover_fallback_person_tracks", return_value=[])):
            out_p = face_refine.apply_face_refine(
                images, None,
                config={"enabled": True, "detector": "yolo26s-seg.pt", "fallback_detector": "none",
                        "canvas_size": 256, "steps": 2, "denoise": 0.3},
                model_type="FL2VA", prompt="portrait", checkpoint="base", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=Mock(), load_vae_fn=Mock(), refine_latent_fn=Mock(),
                condition_video_vae="vvae",
            )
        det_spy.assert_not_called()
        self.assertIs(out_p, images)

    def test_semantic_face_gate_and_multiband_isolate_surround_artifacts_with_spark2_and_sol(self):
        # 1. Semantic face mask gate blocks body/clothing/other-face pixels outside the target face rect.
        sem_full = torch.ones((1, 1, 128, 128), dtype=torch.float32)
        gated = face_refine._build_paste_masks(
            128, 128, [(48.0, 24.0, 32.0, 32.0)], "face_semantic", 4, 2,
            torch.device("cpu"), None, semantic_masks=sem_full, constrain_semantic_to_face=True,
        )
        self.assertGreater(float(gated[0, 0, 40, 64]), 0.9)
        self.assertLess(float(gated[0, 0, 105, 64]), 0.01)

        # 2. Severe surround artifacts outside the face in delta_crops do NOT bleed into the video under multiband.
        base = torch.full((2, 160, 160, 3), 0.4, dtype=torch.float32)
        xform = face_refine.build_track_transform(
            {"boxes": [(64.0, 40.0, 96.0, 72.0)] * 2, "detected": [True, True]},
            160, 160, 128, 128, padding=3.0, smooth_window=1,
        )
        # Put a huge +0.6 artifact in the entire crop surround (body/background) and 0 inside the face center.
        bad_delta = torch.full((2, 128, 128, 3), 0.6, dtype=torch.float32)
        bad_delta[:, 40:88, 40:88, :] = 0.0
        stitched = face_refine.stitch_track_frames(
            base, bad_delta, xform, delta_crops=bad_delta,
            paste_region="face_ellipse", mask_dilation=4, feather=4,
            colour_match=0.0, blend_mode="multiband", blend=1.0,
        )
        # Body/background area below the face (y=115, x=80) inside the 3.0x crop must remain untouched!
        self.assertAlmostEqual(float(stitched[0, 115, 80, 0]), 0.4, places=4)
        self.assertAlmostEqual(float(stitched[0, 10, 10, 0]), 0.4, places=4)

        # 3. Face Refine forces dense attention (spark="off") and strips spark-* options when Spark 2 or Sol is active,
        # while Body Refine keeps caller's spark setting intact.
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda _x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda _z: torch.full((5, 256, 256, 3), 0.4),
        )
        caller_host = {
            "spark-route": "sol", "spark-topk": "0.2", "spark-top-p": "0.9",
            "spark-tau": "1.0", "spark-warmup": "0.0", "spark-min-rows": "0",
            "cuda-graph": "on",
        }
        seen_calls = []

        def capture_refine(*a, **kw):
            seen_calls.append((kw.get("spark"), dict(kw.get("host_options") or {})))
            return {"samples": torch.zeros((1, 24, 2, 8, 8))}

        for spark_mode in ("adaptive", "sol"):
            with (patch.object(face_refine, "load_detector", return_value=object()),
                  patch.object(face_refine, "detect_faces", return_value=[([(40, 40, 80, 80)], [0.95])] * 5)):
                face_refine.apply_face_refine(
                    images, None,
                    config={"enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.3, "fallback_detector": "none"},
                    model_type="FL2VA", prompt="spark test", checkpoint="base", loras=(), sampler="euler", seed=1,
                    vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=spark_mode,
                    residency_policy="auto", host_options=caller_host, text_encoder="enc",
                    video_vae="vvae", audio_vae="avae", vae_cache={},
                    encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                    load_vae_fn=lambda *a, **kw: fake_vae, refine_latent_fn=capture_refine,
                    condition_video_vae="vvae",
                )
        self.assertEqual(seen_calls, [("off", {"cuda-graph": "on"}), ("off", {"cuda-graph": "on"})])
        # Caller host_options dict must not be mutated.
        self.assertEqual(caller_host["spark-route"], "sol")

    def test_yolo_precision_kwargs_uses_quantize_on_new_ultralytics_and_half_on_legacy(self):
        pt_det = SimpleNamespace(ckpt_path="face_yolov8m.pt")
        onnx_det = SimpleNamespace(ckpt_path="face_yolov8m.onnx")
        with patch.object(face_refine, "_ultralytics_uses_quantize", return_value=True):
            self.assertEqual(face_refine._yolo_precision_kwargs(pt_det, "cuda:0"), {"quantize": 16})
            self.assertEqual(face_refine._yolo_precision_kwargs(onnx_det, "cuda:0"), {"quantize": None})
            self.assertEqual(face_refine._yolo_precision_kwargs(pt_det, "cpu"), {"quantize": None})
        with patch.object(face_refine, "_ultralytics_uses_quantize", return_value=False):
            self.assertEqual(face_refine._yolo_precision_kwargs(pt_det, "cuda:0"), {"half": True})
            self.assertEqual(face_refine._yolo_precision_kwargs(onnx_det, "cuda:0"), {"half": False})

    def test_standalone_face_refine_video_node_pads_trims_and_preserves_media(self):
        from fractions import Fraction

        face_refine_node = load_plugin_module("face_refine_node")
        schema = face_refine_node.TelaFaceRefineVideo.define_schema()
        self.assertEqual(schema.node_id, "MieTelaFaceRefineVideo")
        self.assertEqual([out["id"] for out in schema.outputs], ["video", "images", "audio"])

        model = {
            "checkpoint": "h3.safetensors",
            "text_encoder": "qwen.safetensors",
            "video_vae": "vvae.safetensors",
            "audio_vae": "avae.safetensors",
            "lora_stack": (),
        }
        seen = {}

        def fake_run_refine(images, audio_latent, passes, **kwargs):
            seen["shape"] = tuple(images.shape)
            seen["audio_latent"] = audio_latent
            seen["passes"] = passes
            seen["kwargs"] = kwargs
            return images + 0.25

        # 1. Non-5+17k VIDEO input (10 frames -> padded to 22 -> trimmed back to 10), preserving fps and audio.
        src_frames = torch.zeros((10, 64, 64, 3), dtype=torch.float32)
        src_audio = {"waveform": torch.zeros((1, 2, 16000)), "sample_rate": 32000}
        fake_video = SimpleNamespace(
            get_components=lambda: SimpleNamespace(images=src_frames, frame_rate=Fraction(30), audio=src_audio)
        )
        with patch.object(face_refine_node, "run_refine_passes", side_effect=fake_run_refine):
            out = face_refine_node.TelaFaceRefineVideo.execute(model=model, video=fake_video, prompt="portrait", seed=7)
        out_video, out_images, out_audio = out.args
        self.assertEqual(seen["shape"], (22, 64, 64, 3))
        self.assertIsNone(seen["audio_latent"])
        self.assertEqual(len(seen["passes"]), 1)
        self.assertTrue(seen["passes"][0]["two_stage"])
        self.assertEqual(tuple(out_images.shape), (10, 64, 64, 3))
        self.assertTrue(torch.allclose(out_images, torch.full_like(src_frames, 0.25)))
        self.assertEqual(out_video.frame_rate, Fraction(30))
        self.assertIs(out_video.audio, src_audio)
        self.assertIs(out_audio, src_audio)

        # 2. Explicit disabled face_refine settings pass through without calling run_refine_passes.
        disabled_opts = {"face_refine": {"enabled": False}}
        with patch.object(face_refine_node, "run_refine_passes", side_effect=AssertionError("should not run")):
            out_pass = face_refine_node.TelaFaceRefineVideo.execute(
                model=model, video=src_frames, options=disabled_opts, fps=25.0,
            )
        pass_video, pass_images, pass_audio = out_pass.args
        self.assertEqual(tuple(pass_images.shape), (10, 64, 64, 3))
        self.assertEqual(pass_video.frame_rate, Fraction(25))
        self.assertIsNone(pass_video.audio)
        self.assertIn("waveform", pass_audio)

    def test_zero_size_jitter_zoom_tracking_and_flow_bridge_lag_preservation(self):
        # 1. Multi-frame (2-3 frame) +/-7% YOLO box chatter on a steady face produces near-zero crop size jitter.
        pattern = [0.0, 0.0, 4.2, 4.2, -3.8, -3.8, 0.0, 4.0, 4.0, 4.0, -3.5, -3.5, 0.0, 0.0, 0.0, 0.0]
        boxes = [(200.0, 150.0, 260.0 + d, 210.0 + d) for d in pattern]
        xf = face_refine.build_track_transform(
            {"boxes": boxes, "detected": [True] * len(boxes)}, 1024, 512, 384, 384, padding=2.5, smooth_window=9
        )
        widths = [b[2] for b in xf["boxes"]]
        self.assertLess(max(widths) - min(widths), 1.5)

        # 2. Genuine rapid zoom-in (60px -> 140px) tracks scale smoothly without clipping the face.
        zoom_boxes = [(200.0, 100.0, 200.0 + (60.0 + i * 8.0), 100.0 + (60.0 + i * 8.0)) for i in range(11)]
        zxf = face_refine.build_track_transform(
            {"boxes": zoom_boxes, "detected": [True] * 11}, 1024, 512, 384, 384, padding=2.0, smooth_window=9
        )
        self.assertGreater(zxf["boxes"][-1][2], zxf["boxes"][0][2] * 1.8)
        for i, (x0, y0, x1, y1) in enumerate(zoom_boxes):
            bx, by, bw, bh = zxf["boxes"][i]
            self.assertLessEqual(bx, x0)
            self.assertGreaterEqual(bx + bw, x1)

        # 3. Optical-flow center during a missed-detection gap is NOT overwritten by linear-interp _bound_center_lag.
        import numpy as np

        gap_boxes = [(100.0, 100.0, 160.0, 160.0), None, None, None, (220.0, 100.0, 280.0, 160.0)]
        # Non-linear curved optical-flow path peaking +45px downward in Y at frame 2.
        fake_flow = (
            np.array([130.0, 160.0, 190.0, 220.0, 250.0], dtype=np.float64),
            np.array([130.0, 155.0, 175.0, 155.0, 130.0], dtype=np.float64),
        )
        with patch.object(face_refine, "_flow_bridge_center", return_value=fake_flow):
            gxf = face_refine.build_track_transform(
                {"boxes": gap_boxes, "detected": [True, False, False, False, True]},
                512, 512, 256, 256, padding=2.5, smooth_window=3, images=torch.zeros((5, 512, 512, 3)),
            )
        bx2, by2, bw2, bh2 = gxf["boxes"][2]
        crop_cy2 = by2 + bh2 * 0.5
        self.assertGreater(crop_cy2, 160.0)
        # Paste mask on gap frame 2 also rides on the optical-flow center.
        _mx2, my2, _mw2, mh2 = gxf["face_rect"][2]
        mask_cy2 = by2 + (my2 + mh2 * 0.5) * (bh2 / 256.0)
        self.assertAlmostEqual(mask_cy2, 175.0, places=2)

    def test_prompt_driven_refmod_identity_filtering_and_single_track_multi_refmod(self):
        import numpy as np

        refmod_replay = load_plugin_module("refmod_replay")
        alice_mod = SimpleNamespace(
            latent=torch.full((1, 24, 1, 4, 4), 1.0),
            metadata=lambda: {"kind": "image", "trigger_phrase": "<Alice>"},
        )
        bob_mod = SimpleNamespace(
            latent=torch.full((1, 24, 1, 4, 4), 2.0),
            metadata=lambda: {"kind": "image", "trigger_phrase": "<Bob>"},
        )
        alice_entry = SimpleNamespace(source=alice_mod, strength=1.0, copies=1)
        bob_entry = SimpleNamespace(source=bob_mod, strength=1.0, copies=1)

        # 1. Pipeline RefMods drop any triggered identity not mentioned in prompt.
        filtered_pipe = refmod_replay.filter_refmods_by_prompt(
            (alice_entry, bob_entry), "<Alice> smiles warmly at the camera", is_pipeline=True,
        )
        self.assertEqual(filtered_pipe, (alice_entry,))
        self.assertEqual(
            refmod_replay.filter_refmods_by_prompt((alice_entry,), "a bearded man walks by", is_pipeline=True),
            (),
        )
        # Empty prompt keeps all RefMods untouched.
        self.assertEqual(
            refmod_replay.filter_refmods_by_prompt((alice_entry, bob_entry), "", is_pipeline=True),
            (alice_entry, bob_entry),
        )

        # 2. Dedicated multi-RefMods keep only prompted trigger when one matches; when BOTH match on a
        # single-face clip, ArcFace identity matching attaches ONLY the matching RefMod (never merges both).
        images = torch.full((5, 128, 128, 3), 0.4, dtype=torch.float32)
        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 2, 8, 8)),
            decode=lambda z: torch.full((5, 256, 256, 3), float(z.mean().item()) * 0.2),
        )
        per_frame = [([(20, 20, 60, 60)], [0.95]) for _ in range(5)]
        captured_refs = []

        def fake_refine(*a, **kw):
            captured_refs.append(a[2][0][1].get("minimax_refs", []))
            return {"samples": torch.ones((1, 24, 2, 8, 8))}

        emb_alice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        emb_bob = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        def fake_face_emb(img_hwc, app, **kw):
            val = float(img_hwc.mean().item())
            # Track crop has mean ~0.4 (matches Bob), Alice decoded latent has mean ~0.2, Bob has mean ~0.4.
            return emb_bob if val > 0.3 else emb_alice

        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame),
              patch.object(face_refine, "_get_identity_app", return_value=object()),
              patch.object(face_refine, "_face_embedding", side_effect=fake_face_emb)):
            face_refine.apply_face_refine(
                images, None,
                config={
                    "enabled": True, "canvas_size": 256, "steps": 2, "denoise": 0.25,
                    "fallback_detector": "none", "refmod_entries": (alice_entry, bob_entry),
                },
                model_type="Ref2VA", prompt="<Alice> and <Bob> in a cafe",
                checkpoint="base.safetensors", loras=(), sampler="euler", seed=1,
                vram_budget="auto", video_shift=12.0, audio_shift=3.0, spark=None,
                residency_policy="auto", host_options=None, text_encoder="enc",
                video_vae="vvae", audio_vae="avae", vae_cache={},
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=lambda *a, **kw: fake_vae,
                refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )
        self.assertEqual(len(captured_refs), 1)
        self.assertEqual(len(captured_refs[0]), 1)
        self.assertAlmostEqual(float(captured_refs[0][0]["latent"].mean().item()), 2.0, places=3)

    def test_refmod_group_embedding_fallback_and_v2_vae_cache_reuse(self):
        import numpy as np

        # 1. _refmod_group_embedding skips a non-face first block and finds the face in block 2.
        fake_vae = SimpleNamespace(
            decode=lambda z: torch.full((1, 32, 32, 3), float(z.mean().item())),
        )
        blocks = [
            {"latent": torch.full((1, 24, 1, 4, 4), 0.1)},
            {"latent": torch.full((1, 24, 1, 4, 4), 0.9)},
        ]
        emb_hit = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        with patch.object(face_refine, "_face_embedding", side_effect=[None, emb_hit]):
            got = face_refine._refmod_group_embedding([SimpleNamespace(source=None)], blocks, fake_vae, object())
        self.assertIsNotNone(got)
        self.assertTrue(np.allclose(got, emb_hit))

        # 2. V2 Stage 1 keeps CPU-offloaded VAE in vae_cache for Stage 2, then Stage 2 evicts it cleanly.
        face_refine.clear_text_cond_cache()
        images = torch.full((5, 256, 256, 3), 0.4, dtype=torch.float32)
        vae_loads = []

        class CountingVAE:
            def encode(self, x):
                return torch.zeros((1, 24, 2, int(x.shape[1]) // 16, int(x.shape[2]) // 16))
            def decode(self, z):
                return torch.full((5, int(z.shape[-2]) * 16, int(z.shape[-1]) * 16, 3), 0.45)

        def fake_load_vae(name, cond_name, cache=None):
            if cache is not None and name in cache:
                return cache[name]
            vae_loads.append(name)
            v = CountingVAE()
            if cache is not None:
                cache[name] = v
            return v

        vae_cache = {}
        cfg = {
            **face_refine.DEFAULT_FACE_REFINE_V2,
            "enabled": True, "two_stage": True, "fallback_detector": "none",
            "coarse_canvas": 256, "coarse_steps": 2, "coarse_denoise": 0.2,
            "feature_canvas": 256, "feature_steps": 2, "feature_denoise": 0.2,
        }
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=[([(80, 80, 160, 160)], [0.95])] * 5)):
            face_refine.apply_face_refine(
                images, None, config=cfg, model_type="Ref2VA", prompt="v2 cache test",
                checkpoint="base", loras=(), sampler="euler", seed=7, vram_budget="auto",
                video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae",
                vae_cache=vae_cache,
                encode_conditions_fn=lambda *a, **kw: ([["pos", {}]], object()),
                load_vae_fn=fake_load_vae,
                refine_latent_fn=lambda *a, **kw: {"samples": torch.ones_like(a[0])},
                condition_video_vae="vvae",
            )
        # Stage 1 loads for encode + decode (2), Stage 2 reuses Stage 1's cached VAE for encode + reloads once for decode (3 total vs 4 before).
        self.assertEqual(len(vae_loads), 3)
        self.assertEqual(vae_cache, {})

    def test_small_face_imgsz_reach_batched_zoom_probe_and_leading_flow(self):
        import numpy as np

        # 1. Adaptive YOLO imgsz boosts resolution on >=960px PyTorch models and leaves ONNX/small frames untouched.
        pt_det = SimpleNamespace(ckpt_path="face_yolov8m.pt")
        onnx_det = SimpleNamespace(ckpt_path="face_yolov8m.onnx")
        self.assertEqual(face_refine._yolo_imgsz_kwargs(pt_det, 1080, 1920), {"imgsz": 960})
        self.assertEqual(face_refine._yolo_imgsz_kwargs(pt_det, 1080, 1920, maximum=True), {"imgsz": 1280})
        self.assertEqual(face_refine._yolo_imgsz_kwargs(onnx_det, 1080, 1920, maximum=True), {})
        self.assertEqual(face_refine._yolo_imgsz_kwargs(pt_det, 512, 512), {})

        # 2. Tiny 14px face moving 15px/frame stays continuously tracked instead of fragmenting.
        tiny_pan = [([(100.0 + i * 15.0, 200.0, 114.0 + i * 15.0, 214.0)], [0.85]) for i in range(6)]
        tiny_tracks = face_refine.track_all_faces(tiny_pan, min_face_frames=3)
        self.assertEqual(len(tiny_tracks), 1)
        self.assertEqual(tiny_tracks[0]["det_count"], 6)

        # 3. Leading missed frames on a tiny moving head are bridged backward by optical flow (grid fallback + FB check).
        torch.manual_seed(11)
        patch_tex = torch.nn.functional.interpolate(torch.rand(1, 3, 6, 6), size=(16, 16), mode="bicubic").clamp(0, 1)[0].movedim(0, -1)
        clip = torch.full((6, 128, 256, 3), 0.35, dtype=torch.float32)
        for fi in range(6):
            x0 = 40 + fi * 6
            clip[fi, 40:56, x0:x0 + 16] = patch_tex
        lead_boxes = [None, None, (52.0, 40.0, 68.0, 56.0), (58.0, 40.0, 74.0, 56.0), (64.0, 40.0, 80.0, 56.0), (70.0, 40.0, 86.0, 56.0)]
        valid = np.array([b is not None for b in lead_boxes], dtype=bool)
        fcx, _fcy = face_refine._flow_bridge_center(clip, lead_boxes, valid, [(0, 6)])
        # Frame 0 true center is 48.0 (static clamp would leave it stuck at 60.0).
        self.assertLess(abs(float(fcx[0]) - 48.0), 4.5)

        # 4. Keyframe probe detects unmatched distant person and batched zoom discovery uses a single batched predict().
        existing = [{"boxes": [(20.0, 20.0, 80.0, 80.0)] * 5, "detected": [True] * 5}]
        distant_pbox = (300.0, 100.0, 340.0, 220.0)
        distant_head = (310.0, 100.0, 330.0, 122.0)
        probed_both = {fi: [((20.0, 20.0, 80.0, 80.0), (10.0, 15.0, 95.0, 260.0), 0.9), (distant_head, distant_pbox, 0.85)] for fi in range(5)}
        with patch.object(face_refine, "_detect_person_heads", return_value=probed_both):
            self.assertTrue(face_refine._has_unmatched_person_on_probe(torch.zeros((5, 256, 400, 3)), existing, "person_yolov8m-seg.pt"))

        probed_covered = {fi: [((20.0, 20.0, 80.0, 80.0), (10.0, 15.0, 95.0, 260.0), 0.9)] for fi in range(5)}
        with patch.object(face_refine, "_detect_person_heads", return_value=probed_covered):
            self.assertFalse(face_refine._has_unmatched_person_on_probe(torch.zeros((5, 256, 400, 3)), existing, "person_yolov8m-seg.pt"))

        class FakeZoomBoxes:
            xyxy = torch.tensor([[60.0, 10.0, 160.0, 110.0]])
            conf = torch.tensor([0.92])
            def __len__(self):
                return 1

        zoom_det = Mock()
        zoom_det.predict.side_effect = lambda batch, **kw: [SimpleNamespace(boxes=FakeZoomBoxes()) for _ in batch]
        with (patch.object(face_refine, "_detect_person_heads", return_value=probed_both),
              patch.object(face_refine, "load_detector", return_value=zoom_det)):
            fb = face_refine._discover_fallback_person_tracks(
                torch.zeros((5, 256, 400, 3)), existing, "person_yolov8m-seg.pt",
                detector_name="face_yolov8m.pt", min_face_frames=3,
            )
        self.assertEqual(len(fb), 1)
        self.assertEqual(fb[0]["det_count"], 5)
        # All 5 frames batched into ONE face_det.predict call instead of 5 separate calls.
        self.assertEqual(zoom_det.predict.call_count, 1)

    def test_nms_containment_bytetrack_hysteresis_flow_lock_and_profile_inset(self):
        # 1. _nms_boxes suppresses overlapping double hits (IoU >= 0.50) and nested contained boxes.
        boxes = [
            (100.0, 100.0, 140.0, 150.0),  # strong main box (40x50)
            (103.0, 102.0, 139.0, 149.0),  # overlapping double hit (IoU ~0.82)
            (108.0, 108.0, 130.0, 138.0),  # nested inner box (containment = 1.0, IoU ~0.33)
            (250.0, 100.0, 290.0, 150.0),  # distinct second face
        ]
        confs = [0.85, 0.55, 0.45, 0.80]
        kb, kc = face_refine._nms_boxes(boxes, confs, iou_threshold=0.50)
        self.assertEqual(len(kb), 2)
        self.assertEqual(kc, [0.85, 0.80])

        # 2. BYTETrack two-threshold hysteresis: forward weak-box gap recovery + backward leading-frame extension,
        # while weak-only background noise never spawns a track.
        per_frame = [
            ([(100, 100, 130, 136), (400, 200, 430, 236)], [0.24, 0.20]),  # f0: weak leading + weak noise
            ([(102, 100, 132, 136), (400, 200, 430, 236)], [0.28, 0.22]),  # f1: weak leading + weak noise
            ([(104, 100, 134, 136), (400, 200, 430, 236)], [0.55, 0.21]),  # f2: first strong hit
            ([(106, 100, 136, 136), (400, 200, 430, 236)], [0.22, 0.19]),  # f3: interior dip < 0.35
            ([(108, 100, 138, 136), (400, 200, 430, 236)], [0.65, 0.20]),  # f4: strong recovery
        ]
        tracks = face_refine.track_all_faces(per_frame, min_face_frames=3, high_conf=0.35)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["detected"], [True, True, True, True, True])
        self.assertEqual(tracks[0]["det_count"], 5)

        # 3. _flow_lock_refined_to_clean: uniform crops are exact no-op; shifted textured crop aligns back to clean.
        uniform = torch.full((2, 128, 128, 3), 0.5, dtype=torch.float32)
        self.assertIs(face_refine._flow_lock_refined_to_clean(uniform, uniform), uniform)

        torch.manual_seed(42)
        tex = torch.nn.functional.interpolate(
            torch.rand(1, 3, 24, 24), size=(192, 192), mode="bicubic", align_corners=False,
        ).clamp(0.0, 1.0)[0].movedim(0, -1)
        clean = tex.unsqueeze(0)
        # Shift refined by (+4, -3) pixels relative to clean.
        refined_shifted = torch.roll(clean, shifts=(-3, 4), dims=(1, 2))
        locked = face_refine._flow_lock_refined_to_clean(clean, refined_shifted)
        # Measure interior L1 error (excluding border roll wrap-around).
        err_before = float((refined_shifted[:, 16:-16, 16:-16] - clean[:, 16:-16, 16:-16]).abs().mean())
        err_after = float((locked[:, 16:-16, 16:-16] - clean[:, 16:-16, 16:-16]).abs().mean())
        self.assertLess(err_after, err_before * 0.40)

        # 4. _core_feature_track uses narrower 0.05 horizontal inset on profile boxes (fw/fh < 0.70)
        # while keeping exact 0.10 on square/frontal boxes.
        prof = face_refine._core_feature_track({"boxes": [(100.0, 100.0, 160.0, 200.0)], "detected": [True]})
        self.assertEqual(prof["boxes"][0], (103.0, 114.0, 157.0, 188.0))

    def test_active_speaker_detection_mutes_silent_faces_and_strips_dialogue(self):
        # 1. _strip_dialogue_for_silent_face removes <d>...</d>, <Audio N>, and soundscape sections.
        raw_prompt = (
            "<Audio 1>: <Michael>'s voice comes exclusively from <Audio 1>.\n"
            "subject_definitions:\nMichael in a grey suit.\n"
            'detailed_description:\n<d>[English] (S1) "Hey everyone!" </d>\n'
            "overall_soundscape:\nOffice chatter and speech.\n"
        )
        stripped = face_refine._strip_dialogue_for_silent_face(raw_prompt)
        self.assertNotIn("<d>", stripped)
        self.assertNotIn("Hey everyone", stripped)
        self.assertNotIn("<Audio 1>", stripped)
        self.assertNotIn("overall_soundscape", stripped)
        self.assertIn("Michael in a grey suit", stripped)
        self.assertIn("mouth closed", stripped.lower())

        # 2. End-to-end 2-face clip: Face 0 (left) moves mouth; Face 1 (right) has static mouth.
        face_refine.clear_text_cond_cache()
        images = torch.full((5, 256, 512, 3), 0.45, dtype=torch.float32)
        for fi in range(5):
            # Face 0 (x=40..120, y=60..140): alternating open/closed mouth band (y=112..130, x=62..98)
            images[fi, 112:130, 62:98, :] = 0.05 if (fi % 2 == 0) else 0.75
            # Face 1 (x=340..420, y=60..140): slight upper-face lighting/rigid drift, completely closed mouth
            images[fi, 70:94, 360:400, :] = 0.45 + 0.02 * (fi % 2)
            images[fi, 112:130, 362:398, :] = 0.40

        audio_latent = torch.randn((1, 32, 2, 8), generator=torch.Generator().manual_seed(7))
        per_frame = [([(40.0, 60.0, 120.0, 140.0), (340.0, 60.0, 420.0, 140.0)], [0.95, 0.92]) for _ in range(5)]
        encoded_prompts = []

        def fake_encode_cond(mode, geom, prm, *a, **kw):
            encoded_prompts.append(prm)
            tag = "SILENT" if "mouth closed" in prm.lower() else "SPEAKING"
            return [[tag, {}]], object()

        seen_calls = []

        def fake_refine(*a, **kw):
            seen_calls.append((a[1], a[2][0][0]))
            return {"samples": torch.ones_like(a[0])}

        fake_vae = SimpleNamespace(
            encode=lambda x: torch.zeros((1, 24, 2, int(x.shape[1]) // 16, int(x.shape[2]) // 16)),
            decode=lambda z: torch.full((5, int(z.shape[-2]) * 16, int(z.shape[-1]) * 16, 3), 0.45),
        )
        cfg = {
            **face_refine.DEFAULT_FACE_REFINE_V2,
            "enabled": True, "two_stage": True, "fallback_detector": "none",
            "coarse_canvas": 256, "coarse_steps": 2, "coarse_denoise": 0.2,
            "feature_canvas": 256, "feature_steps": 2, "feature_denoise": 0.2,
        }
        with (patch.object(face_refine, "load_detector", return_value=object()),
              patch.object(face_refine, "detect_faces", return_value=per_frame)):
            face_refine.apply_face_refine(
                images, audio_latent, config=cfg, model_type="Ref2VA",
                prompt='Office scene. <d>[English] (S1) "Hello everyone!" </d>',
                checkpoint="base", loras=(), sampler="euler", seed=1, vram_budget="auto",
                video_shift=12.0, audio_shift=3.0, spark=None, residency_policy="auto",
                host_options=None, text_encoder="enc", video_vae="vvae", audio_vae="avae",
                vae_cache={}, encode_conditions_fn=fake_encode_cond,
                load_vae_fn=lambda *a, **kw: fake_vae, refine_latent_fn=fake_refine,
                condition_video_vae="vvae",
            )
        # 2 tracks x 2 V2 stages = 4 refine calls: Track 0 gets audio + SPEAKING, Track 1 gets None + SILENT.
        self.assertEqual(len(seen_calls), 4)
        for stage_off in (0, 2):
            self.assertIsNotNone(seen_calls[stage_off][0])
            self.assertEqual(seen_calls[stage_off][1], "SPEAKING")
            self.assertIsNone(seen_calls[stage_off + 1][0])
            self.assertEqual(seen_calls[stage_off + 1][1], "SILENT")
        # Both prompts encoded ONCE total (Stage 2 hits _TEXT_COND_CACHE for both).
        self.assertEqual(len(encoded_prompts), 2)


if __name__ == "__main__":
    unittest.main()
