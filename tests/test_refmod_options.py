import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from _comfy_stubs import load_plugin_module

ref = load_plugin_module("refmod_options")
replay = load_plugin_module("refmod_replay")
sampler = load_plugin_module("sampler_node")
v2 = load_plugin_module("sampler_v2")


class RefModTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(ref.folder_paths, "get_filename_list",
                                       return_value=["a.safetensors", "dir/b.safetensors", "skip.pt"]))
        self.enterContext(patch.object(ref.folder_paths, "get_full_path_or_raise",
                                       side_effect=lambda _, name: str(self.work / name)))

    def options(self, **kwargs):
        return ref.TelaRefModOptions.execute(**kwargs).args[0]

    def test_optional_inputs_and_empty_passthrough(self):
        schema = ref.TelaRefModOptions.define_schema()
        self.assertEqual(schema.inputs[0]["options"], ["none", "a.safetensors", "dir/b.safetensors"])
        self.assertEqual([p.id for p in schema.inputs[-2:]], ["options", "refmods"])
        self.assertEqual([p["id"] for p in schema.outputs], ["options"])
        self.assertEqual(self.options(options={"cfg": 2}, strength=0, refmod="a.safetensors"), {"cfg": 2})

    def test_summary_reads_only_header_and_matches_bundle_members(self):
        path = self.work / "a.safetensors"
        shapes = [(1, 24, 1, 8, 8), (1, 32, 2, 40), (1, 24, 7, 8, 8), (1, 24, 1, 8, 8)]
        meta = {"_format_version": 5, "kind": "bundle",
                "members": [{"kind": kind} for kind in ("image", "audio", "video", "image")]}
        save_file({f"ref_{i}": torch.zeros(shape) for i, shape in enumerate(shapes)}, str(path),
                  metadata={"refmod_meta": json.dumps(meta)})
        with patch.object(replay, "_members", side_effect=AssertionError("must not read tensors")):
            self.assertEqual(replay.file_counts(path), dict(image=2, audio=1, video=1))
        path.unlink()

    def test_summary_accepts_legacy_audio_and_sidecar(self):
        path = self.work / "a.safetensors"
        save_file({"latent": torch.zeros(1, 32, 2, 40)}, str(path), metadata={"audio_refmod_meta": "{}"})
        self.assertEqual(replay.file_counts(path), dict(image=0, audio=1, video=0))
        save_file({"latent": torch.zeros(1, 24, 7, 8, 8)}, str(path))
        with self.assertRaisesRegex(ValueError, "missing RefMod metadata"):
            replay.file_counts(path)
        path.with_suffix(".json").write_text('{"kind":"video"}', encoding="utf8")
        self.assertEqual(replay.file_counts(path), dict(image=0, audio=0, video=1))

    def test_mixed_chain_preserves_members_weights_and_copies(self):
        video = torch.ones(1, 24, 3, 8, 8)
        member = SimpleNamespace(metadata=lambda: {"kind": "video", "latent_t": 3}, latent=video)
        previous = self.options(options={"cfg": 2}, refmod="a.safetensors", strength=0.5)
        out = self.options(options=previous, refmods=[(member, 0.75), (member, 0.75), (member, 0)],
                           refmod="a.safetensors", copies=2,
                           extra_refmods=json.dumps([dict(refmod=r"dir\b.safetensors", strength=0.4, copies=3)]))
        self.assertEqual(len(previous["refmod_entries"]), 1)
        self.assertEqual(out["cfg"], 2)
        with patch("safetensors.torch.save_file") as save:
            args = [entry.argument(self.work, i) for i, entry in enumerate(out["refmod_entries"])]
        self.assertEqual(args, [f"{self.work / 'a.safetensors'}:0.5:1",
                                f"{self.work / 'refmod-1.safetensors'}:0.75:1",
                                f"{self.work / 'refmod-2.safetensors'}:0.75:1",
                                f"{self.work / 'a.safetensors'}:1.0:2",
                                f"{self.work / 'dir/b.safetensors'}:0.4:3"])
        self.assertEqual(save.call_count, 2)
        self.assertTrue(torch.equal(save.call_args.args[0]["latent"], video))
        self.assertEqual(json.loads(save.call_args.kwargs["metadata"]["refmod_meta"]), member.metadata())

    def test_invalid_settings(self):
        for kwargs in [dict(strength=True), dict(strength=1.01), dict(strength=-0.1), dict(copies=0),
                       dict(copies=11), dict(copies=1.5), dict(extra_refmods='{}'), dict(extra_refmods='['),
                       dict(refmod="../test.safetensors"), dict(refmods=[(object(), 1)])]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.options(**kwargs)

    def test_ref2va_without_pins_forwards_options_and_keeps_sampler_inputs(self):
        opts = self.options(refmod="a.safetensors")
        keywords = dict(samples={"samples": torch.zeros(1, 24, 7, 12, 20)},
                        model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
                        prompt="test", options=opts)
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            v2.TelaRef2VASamplerV2.execute(**keywords)
            self.assertEqual(generate.call_args.kwargs["pins"], ())
            self.assertEqual(generate.call_args.kwargs["refmods"], opts["refmod_entries"])
            for start in ("empty latent", "input latent"):
                with self.assertRaisesRegex(ValueError, "Ref2VA"):
                    v2.TelaFL2VASamplerV2.execute(**keywords, start_from=start)
            generate.assert_called_once()

    def test_replay_appends_loader_and_bundle_without_mutating_conditioning(self):
        video = torch.arange(24*3*2*4).reshape(1, 24, 3, 2, 4).half()
        audio = torch.arange(32*2*4).reshape(1, 32, 2, 4).float()
        meta = dict(kind="bundle", _format_version=5, members=[dict(kind="video"), dict(kind="audio")])
        save_file({"ref_0": video, "ref_1": audio}, self.work / "a.safetensors",
                  metadata={"refmod_meta": json.dumps(meta)})
        member = SimpleNamespace(latent=video[:, :, :1], metadata=lambda: dict(kind="image"))
        opts = self.options(refmods=[(member, 1)], refmod="a.safetensors", strength=.5, copies=2)
        original = {"kind": "image"}
        metadata = dict(minimax_refs=[original], minimax_keyframes=[{"frame": 0}])
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent") as generate,
              patch.object(sampler, "encode_conditions", return_value=([[None, metadata]], None)),
              patch.object(sampler, "refine_latent") as refine):
            v2.TelaRef2VASamplerV2.execute(
                samples={"samples": torch.ones(1, 24, 7, 12, 20)}, prompt="test", options=opts,
                model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
                start_from="input latent", sampler="euler", steps=3, denoise=.2)
        generate.assert_not_called()
        refine.assert_called_once()
        updated = refine.call_args.args[2][0][1]
        self.assertEqual(metadata["minimax_refs"], [original])
        self.assertEqual(updated["minimax_keyframes"], metadata["minimax_keyframes"])
        blocks = updated["minimax_refs"]
        self.assertEqual([b["kind"] for b in blocks], ["image", "image", "video", "video", "audio", "audio"])
        self.assertEqual(blocks[2]["latent_t"], 3)
        self.assertEqual(blocks[4]["ref_audio_t"], 4)
        torch.testing.assert_close(blocks[1]["latent"].float(), member.latent.float())
        torch.testing.assert_close(blocks[2]["latent"].float(), .5 * (video.float() + video.float().mean((-2, -1), True)), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(blocks[4]["audio_latent"], .5 * (audio + audio.mean(-1, True)))

    def test_replay_metadata_curve_and_retention(self):
        path = self.work / "a.safetensors"
        x = torch.arange(32*2*3).reshape(1, 32, 2, 3).float()
        save_file({"latent": x}, path)
        path.with_suffix(".json").write_text(json.dumps(dict(
            refmod_config=json.dumps(dict(retention="attribute_transfer", curve="fade_in")))))
        entries = self.options(refmod=path.name)["refmod_entries"]
        block, = replay.replay_blocks(entries)
        weights = torch.tensor([0., .2, .4])
        torch.testing.assert_close(block["audio_latent"], x * weights + x.mean(-1, True) * (1-weights))
        save_file({"latent": x}, path, metadata={"audio_refmod_meta": '{"refmod_config":{"retention":0}}'})
        self.assertEqual(replay.replay_blocks(entries), [])

    def test_replay_malformed_file_fails_before_encoding(self):
        path = self.work / "a.safetensors"
        for meta in ("{", '{"kind":"bundle"}', '{"kind":"image"}'):
            save_file({"latent": torch.zeros(1, 24, 1, 3, 4)}, path, metadata={"refmod_meta": meta})
            with (patch.object(sampler, "encode_conditions") as encode,
                  self.assertRaisesRegex(ValueError, "RefMod 1 .*a.safetensors")):
                v2.TelaRef2VASamplerV2.execute(
                    samples={"samples": torch.ones(1, 24, 7, 12, 20)}, prompt="test",
                    options=self.options(refmod=path.name), start_from="input latent",
                    model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"))
            encode.assert_not_called()

    def test_modality_filtering_override_curve_scale_budget_scramble_and_cache(self):
        replay.clear_cache()
        path = self.work / "a.safetensors"
        img = torch.randn(1, 24, 1, 8, 8).half()
        vid = torch.randn(1, 24, 4, 8, 8).half()
        aud = torch.randn(1, 32, 2, 10).float()
        meta = dict(
            kind="bundle", _format_version=5,
            members=[
                dict(kind="image", concept_type="identity", description="alice"),
                dict(kind="video", refmod_config=json.dumps({"retention": 0.2})),
                dict(kind="audio"),
            ],
        )
        save_file({"ref_0": img, "ref_1": vid, "ref_2": aud}, path, metadata={"refmod_meta": json.dumps(meta)})

        # Header-only file_info returns counts + tokens + metadata.
        info = replay.file_info(path)
        self.assertEqual((info["image"], info["video"], info["audio"]), (1, 1, 1))
        self.assertEqual(info["tokens"], 16 + 64 + 20)
        self.assertEqual(info["concept_type"], "identity")
        self.assertEqual(info["description"], "alice")

        # Visual-only skips audio; latent_scale=0.5 halves H/W (cuts visual tokens 4x).
        opts_vis = self.options(
            refmod="a.safetensors", components="visual", latent_scale=0.5,
            override_saved_config=True, curve_direction="concept_at_end", curve_shape="ease", curve_value=0.9,
        )
        blocks_vis = replay.replay_blocks(opts_vis["refmod_entries"])
        self.assertEqual([b["kind"] for b in blocks_vis], ["image", "video"])
        self.assertEqual((blocks_vis[0]["latent_h"], blocks_vis[0]["latent_w"]), (4, 4))

        # Native argument() materializes filtered bundle when overrides are active.
        arg = opts_vis["refmod_entries"][0].argument(self.work, 0)
        self.assertTrue(arg.endswith(":1.0:1"))
        mat_path = Path(arg.rsplit(":", 2)[0])
        self.assertEqual(replay.file_counts(mat_path), dict(image=1, audio=0, video=1))

        # Audio-only skips visual.
        opts_aud = self.options(refmod="a.safetensors", components="audio", audio_strength=0.5)
        blocks_aud = replay.replay_blocks(opts_aud["refmod_entries"])
        self.assertEqual([b["kind"] for b in blocks_aud], ["audio"])

        # Token budget truncate & error + deterministic scramble_keep.
        opts_all = self.options(refmod="a.safetensors", max_total_tokens=40, budget_policy="truncate")
        blocks_trunc = replay.replay_blocks(opts_all["refmod_entries"], max_total_tokens=40, budget_policy="truncate")
        total_tok = sum(replay._block_tokens(b) for b in blocks_trunc)
        self.assertLessEqual(total_tok, 40)
        with self.assertRaisesRegex(ValueError, "max_total_tokens"):
            replay.replay_blocks(opts_all["refmod_entries"], max_total_tokens=40, budget_policy="error")

        blocks_s1 = replay.replay_blocks(opts_all["refmod_entries"], scramble_seed=42, scramble_keep=2)
        blocks_s2 = replay.replay_blocks(opts_all["refmod_entries"], scramble_seed=42, scramble_keep=2)
        self.assertEqual(len(blocks_s1), 2)
        self.assertEqual([b["kind"] for b in blocks_s1], [b["kind"] for b in blocks_s2])

        # Second full read hits CPU cache without re-opening safetensors.
        with patch("safetensors.safe_open", side_effect=AssertionError("expected cache hit")):
            blocks_cached = replay.replay_blocks(opts_all["refmod_entries"])
        self.assertEqual(len(blocks_cached), 3)

    def test_max_tokens_never_drops_single_large_refmod(self):
        replay.clear_cache()
        path = self.work / "a.safetensors"
        # Single video RefMod with 4 frames * (8/2)*(8/2) = 64 tokens.
        vid = torch.randn(1, 24, 4, 8, 8).half()
        img_big = torch.randn(1, 24, 1, 16, 16).half()  # 64 tokens in 1 frame
        meta = dict(kind="bundle", _format_version=5, members=[dict(kind="video"), dict(kind="image")])
        save_file({"ref_0": vid, "ref_1": img_big}, path, metadata={"refmod_meta": json.dumps(meta)})

        # Native empty-latent path: max_total_tokens=20 is smaller than the whole RefMod (128 tokens),
        # so it must materialize a trimmed/downscaled RefMod instead of dropping it to empty.
        opts = self.options(refmod="a.safetensors", max_total_tokens=20, budget_policy="truncate")
        keywords = dict(
            samples={"samples": torch.zeros(1, 24, 7, 12, 20)},
            model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
            prompt="test", options=opts,
        )
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            v2.TelaRef2VASamplerV2.execute(**keywords)
            forwarded = generate.call_args.kwargs["refmods"]
            self.assertEqual(len(forwarded), 1)
            self.assertEqual(forwarded[0].max_tokens, 20)
            arg = forwarded[0].argument(self.work, 0)
            self.assertIsNotNone(arg)
            mat_path = Path(arg.rsplit(":", 2)[0])
            info = replay.file_info(mat_path)
            self.assertGreater(info["tokens"], 0)
            self.assertLessEqual(info["tokens"], 20)

        # Even a single 1-frame image exceeding max_total_tokens must downscale instead of returning [].
        single_path = self.work / "dir/b.safetensors"
        single_path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"latent": img_big}, single_path, metadata={"refmod_meta": json.dumps({"kind": "image"})})
        opts_single = self.options(refmod="dir/b.safetensors", max_total_tokens=16, budget_policy="truncate")
        blocks = replay.replay_blocks(opts_single["refmod_entries"], max_total_tokens=16, budget_policy="truncate")
        self.assertEqual(len(blocks), 1)
        self.assertLessEqual(replay._block_tokens(blocks[0]), 16)

    def test_step_curve_preserved_in_materialize_and_dynamic_per_sampler_scheduler(self):
        from safetensors import safe_open

        replay.clear_cache()
        path = self.work / "a.safetensors"
        img = torch.randn(1, 24, 1, 8, 8).half()
        saved_cfg = {"retention": 0.8, "step_curve": ["concept_at_start", "ease", 0.9]}
        save_file({"latent": img}, path, metadata={"refmod_meta": json.dumps({"kind": "image", "refmod_config": saved_cfg})})

        # Materializing (e.g. via latent_scale) must preserve saved step_curve for native Tela.
        opts = self.options(refmod="a.safetensors", latent_scale=0.5)
        arg = opts["refmod_entries"][0].argument(self.work, 0)
        mat_path = Path(arg.rsplit(":", 2)[0])
        with safe_open(str(mat_path), framework="pt", device="cpu") as f:
            bundle = json.loads(f.metadata()["refmod_meta"])
        member_cfg = json.loads(bundle["members"][0]["refmod_config"])
        self.assertEqual(member_cfg["step_curve"], ["concept_at_start", "ease", 0.9])

        # Explicit step_curve override replaces saved step_curve.
        opts_ovr = self.options(
            refmod="a.safetensors", step_curve_direction="concept_at_end",
            step_curve_shape="quadratic", step_curve_value=0.75,
        )
        arg_ovr = opts_ovr["refmod_entries"][0].argument(self.work, 1)
        mat_ovr = Path(arg_ovr.rsplit(":", 2)[0])
        with safe_open(str(mat_ovr), framework="pt", device="cpu") as f:
            bundle_ovr = json.loads(f.metadata()["refmod_meta"])
        self.assertEqual(json.loads(bundle_ovr["members"][0]["refmod_config"])["step_curve"],
                         ["concept_at_end", "quadratic", 0.75])

        # Schedule-dependent step weights differ between a flow-shifted schedule and a linear schedule.
        sigmas_shifted = torch.tensor([1.0, 0.96, 0.88, 0.65, 0.0])
        sigmas_linear = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.0])
        w_shifted = replay.effective_step_curve_weight(("concept_at_start", "linear", 1.0), sigmas_shifted)
        w_linear = replay.effective_step_curve_weight(("concept_at_start", "linear", 1.0), sigmas_linear)
        self.assertGreater(w_shifted, w_linear)

        # Constant curve on single-frame image (t == 1) must apply curve_value.
        opts_const = self.options(
            refmod="a.safetensors", override_saved_config=True,
            curve_direction="constant", curve_shape="linear", curve_value=0.5,
        )
        blk, = replay.replay_blocks(opts_const["refmod_entries"])
        expected = replay.weaken_tensor(img.float(), 0.5, audio=False)
        torch.testing.assert_close(blk["latent"], expected)

        # refine_latent runs dynamic per-step Euler modulation when step_curve is dynamic,
        # and single-pass sigma-weighted modulation for multistep samplers (res_multistep).
        refine_mod = load_plugin_module("refine_node")
        blocks = replay.replay_blocks(opts["refmod_entries"], compact_dtype=True)
        self.assertEqual(blocks[0]["step_curve"], ("concept_at_start", "ease", 0.9))
        pos = [[torch.zeros(1, 2, 5120), {"minimax_refs": blocks}]]
        video = torch.zeros(1, 24, 2, 4, 4)
        sigmas = torch.tensor([1.0, 0.7, 0.35, 0.0])

        seen_euler_sigmas = []
        with (patch.object(refine_mod, "build_request", side_effect=lambda *a, **kw: {"sigmas": a[3], "video": video[0]}),
              patch.object(refine_mod, "_replay_request",
                           side_effect=lambda req, *a, **kw: (seen_euler_sigmas.append(req["sigmas"].tolist()), {"samples": video})[1])):
            refine_mod.refine_latent(video, None, pos, "ckpt", (), "euler", sigmas, 1, "auto")
        self.assertEqual(len(seen_euler_sigmas), 3)

        seen_multi = []
        with (patch.object(refine_mod, "build_request", side_effect=lambda *a, **kw: {"sigmas": a[3], "video": video[0]}),
              patch.object(refine_mod, "_replay_request",
                           side_effect=lambda req, *a, **kw: (seen_multi.append(req["sigmas"].tolist()), {"samples": video})[1])):
            refine_mod.refine_latent(video, None, pos, "ckpt", (), "res_multistep", sigmas, 1, "auto")
        self.assertEqual(len(seen_multi), 1)

    def test_auto_tuning_caps_to_the_video_and_keeps_every_refmod(self):
        for name in ("a.safetensors", "dir/b.safetensors"):
            path = self.work / name
            path.parent.mkdir(exist_ok=True)
            save_file({"latent": torch.randn(1, 24, 1, 64, 64)}, path, metadata={"refmod_meta": json.dumps({"kind": "image"})})
        extra = json.dumps([dict(refmod="dir/b.safetensors", strength=1, copies=10)])
        opts = self.options(refmod="a.safetensors", copies=10, extra_refmods=extra, tuning="auto", latent_scale=.25, retention=0)
        self.assertEqual(opts["refmod_max_tokens"], ref.AUTO_TOKENS)
        self.assertEqual([(e.latent_scale, e.strength) for e in opts["refmod_entries"]], [(1.0, 1.0)] * 2)
        self.assertNotIn("refmod_max_tokens", self.options(refmod="a.safetensors"))
        keywords = dict(samples={"samples": torch.zeros(1, 24, 7, 12, 20)}, prompt="test", options=opts,
                        model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"))
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            v2.TelaRef2VASamplerV2.execute(**keywords)
            sent = generate.call_args.kwargs["refmods"]
            self.assertEqual(len(sent), 2)
            self.assertEqual(sum(e.copies for e in sent), 16)
            keywords["options"] = {**opts, "refmod_max_tokens": 1000}
            v2.TelaRef2VASamplerV2.execute(**keywords)
            sent = generate.call_args.kwargs["refmods"]
        self.assertEqual([(e.copies, e.max_tokens) for e in sent], [(1, 500), (1, 500)])
        for i, entry in enumerate(sent):
            made = Path(entry.argument(self.work, i).rsplit(":", 2)[0])
            self.assertLessEqual(replay.file_info(made)["tokens"], 500)

    def test_group_entries_by_source_and_closeups_first_under_max_blocks(self):
        bundle_path = str(self.work / "kelsey")
        full = SimpleNamespace(
            latent=torch.zeros((1, 24, 1, 8, 8), dtype=torch.float16),
            path=bundle_path, bundle_index=0,
            metadata=lambda: {"kind": "image", "tags": []},
        )
        closeup = SimpleNamespace(
            latent=torch.ones((1, 24, 1, 8, 8), dtype=torch.float16),
            path=bundle_path, bundle_index=1,
            metadata=lambda: {"kind": "image", "tags": ["face close-up"]},
        )
        other = SimpleNamespace(
            latent=torch.full((1, 24, 1, 8, 8), 2.0, dtype=torch.float16),
            path=str(self.work / "bob"), bundle_index=0,
            metadata=lambda: {"kind": "image", "tags": []},
        )
        entries = list(ref.loader_entries([(full, 1.0), (closeup, 1.0), (other, 1.0)]))
        groups = replay.group_entries_by_source(entries)
        self.assertEqual([len(g) for g in groups], [2, 1])
        self.assertIs(groups[0][0].source, closeup)

        # Under max_blocks=1 on the first bundle, the face close-up wins over the earlier full view.
        blocks = replay.replay_blocks(groups[0], include_audio=False, max_blocks=1, compact_dtype=True)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["latent"].dtype, torch.float16)
        torch.testing.assert_close(blocks[0]["latent"], closeup.latent)

    def test_pose_aware_body_and_face_replay_ordering(self):
        replay.clear_cache()
        # Create 4 distinct silhouette images to derive real 36-float pose signatures.
        face_img = torch.zeros(64, 64, 3)
        face_img[12:52, 16:48, :] = 0.9

        stand_img = torch.zeros(64, 64, 3)
        stand_img[4:60, 26:38, :] = 0.9  # Tall vertical standing silhouette

        crouch_img = torch.zeros(64, 64, 3)
        crouch_img[34:60, 12:52, :] = 0.9  # Low compact crouching silhouette

        feet_img = torch.zeros(64, 64, 3)
        feet_img[48:62, 4:60, :] = 0.9  # Bottom horizontal feet close-up silhouette
        feet_img[48:62, 28:36, :] = 0.1  # Gap between two feet

        sig_face = replay.compute_pose_signature(face_img)
        sig_stand = replay.compute_pose_signature(stand_img)
        sig_crouch = replay.compute_pose_signature(crouch_img)
        sig_feet = replay.compute_pose_signature(feet_img)
        self.assertEqual(len(sig_feet), 36)
        self.assertGreater(replay.pose_similarity(sig_feet, sig_feet), 0.99)
        self.assertLess(replay.pose_similarity(sig_feet, sig_stand), 0.85)

        path = self.work / "pose_bundle.safetensors"
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [
                {"kind": "image", "tags": ["face close-up"], "pose_sig": sig_face},
                {"kind": "image", "tags": ["body pose"], "pose_sig": sig_stand},
                {"kind": "image", "tags": ["body pose"], "pose_sig": sig_crouch},
                {"kind": "image", "tags": ["body detail"], "pose_sig": sig_feet},
            ],
        }
        tensors = {
            "ref_0": torch.full((1, 24, 1, 8, 8), 1.0, dtype=torch.float16),  # face
            "ref_1": torch.full((1, 24, 1, 8, 8), 2.0, dtype=torch.float16),  # stand
            "ref_2": torch.full((1, 24, 1, 8, 8), 3.0, dtype=torch.float16),  # crouch
            "ref_3": torch.full((1, 24, 1, 8, 8), 4.0, dtype=torch.float16),  # feet detail
        }
        save_file(tensors, str(path), metadata={"refmod_meta": json.dumps(meta)})
        entries = [SimpleNamespace(source=path, strength=1.0, copies=1)]

        # Body mode targeting feet close-up puts feet detail FIRST.
        blocks_feet = replay.replay_blocks(
            entries, include_audio=False, max_blocks=2, prefer="body", target_pose_sig=sig_feet,
        )
        self.assertEqual([round(float(b["latent"].mean())) for b in blocks_feet][0], 4)

        # Body mode targeting crouching pose with max_blocks=3 puts crouch FIRST and reserves 1 face anchor!
        blocks_crouch = replay.replay_blocks(
            entries, include_audio=False, max_blocks=3, prefer="body", target_pose_sig=sig_crouch,
        )
        vals_crouch = [round(float(b["latent"].mean())) for b in blocks_crouch]
        self.assertEqual(vals_crouch[0], 3)
        self.assertIn(1, vals_crouch)

        # Face mode always prioritizes face close-up FIRST even if target_pose_sig looks like feet.
        blocks_face = replay.replay_blocks(
            entries, include_audio=False, max_blocks=1, prefer="face", target_pose_sig=sig_feet,
        )
        self.assertEqual(round(float(blocks_face[0]["latent"].mean())), 1)

    def test_tela_load_refmods_outputs_h3_ref_mods_and_chains_cleanly(self):
        replay.clear_cache()
        path_a = self.work / "a.safetensors"
        path_b = self.work / "dir/b.safetensors"
        path_b.parent.mkdir(parents=True, exist_ok=True)
        meta_a = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [
                {"kind": "image", "tags": ["face close-up"], "concept_type": "identity", "pose_sig": [0.5] * 36},
                {"kind": "image", "tags": ["body detail"], "concept_type": "identity"},
                {"kind": "audio", "concept_type": "voice"},
            ],
        }
        save_file(
            {
                "ref_0": torch.full((1, 24, 1, 8, 8), 1.0, dtype=torch.float16),
                "ref_1": torch.full((1, 24, 1, 8, 8), 2.0, dtype=torch.float16),
                "ref_2": torch.full((1, 32, 2, 10), 0.5, dtype=torch.float32),
            },
            str(path_a),
            metadata={"refmod_meta": json.dumps(meta_a)},
        )
        save_file(
            {"latent": torch.full((1, 24, 1, 8, 8), 3.0, dtype=torch.float16)},
            str(path_b),
            metadata={"refmod_meta": json.dumps({"kind": "image", "tags": ["face close-up"]})},
        )

        schema = ref.TelaLoadRefMods.define_schema()
        self.assertEqual(schema.node_id, "MieTelaLoadRefMods")
        self.assertEqual([o["id"] for o in schema.outputs], ["refmods"])
        self.assertEqual(schema.outputs[0].io_type, "H3_REF_MODS")

        # Empty selection returns empty list cleanly.
        self.assertEqual(ref.TelaLoadRefMods.execute(refmod="none").args[0], [])

        # Load bundle a with visual_strength=0.8, audio_strength=0.4, then chain into second loader for b.
        loaded_a = ref.TelaLoadRefMods.execute(
            refmod="a.safetensors", strength=0.5, visual_strength=0.8, audio_strength=0.4,
        ).args[0]
        self.assertEqual(len(loaded_a), 3)
        self.assertAlmostEqual(loaded_a[0][1], 0.4, places=5)
        self.assertAlmostEqual(loaded_a[1][1], 0.4, places=5)
        self.assertAlmostEqual(loaded_a[2][1], 0.2, places=5)
        self.assertEqual(loaded_a[0][0].metadata()["tags"], ["face close-up"])
        self.assertEqual(len(loaded_a[0][0].metadata()["pose_sig"]), 36)
        self.assertEqual(loaded_a[2][0].metadata()["kind"], "audio")

        # Visual-only filter skips audio.
        vis_only = ref.TelaLoadRefMods.execute(refmod="a.safetensors", components="visual").args[0]
        self.assertEqual([m.metadata()["kind"] for m, _ in vis_only], ["image", "image"])

        # Chain loader output for b after a, and pass directly into TelaRefModOptions(refmods=...).
        chained = ref.TelaLoadRefMods.execute(refmod="dir/b.safetensors", refmods=loaded_a).args[0]
        self.assertEqual(len(chained), 4)
        opts = ref.TelaRefModOptions.execute(refmods=chained).args[0]
        groups = replay.group_entries_by_source(opts["refmod_entries"])
        # Bundle a stays grouped (3 members) and file b stays separate (1 member).
        self.assertEqual([len(g) for g in groups], [3, 1])

        # Also accepted directly by TelaFaceRefineSettings(refmods=...).
        fr_opts = v2.TelaFaceRefineSettings.execute(enabled=True, refmods=chained).args[0]["face_refine"]
        self.assertEqual(len(fr_opts["refmod_entries"]), 4)

    def test_prompt_aware_tag_selection_and_zero_latent_downscale_on_large_bundle(self):
        replay.clear_cache()
        path = self.work / "tagged_char.safetensors"
        # 12 visual members (16x16 = 64 tok each -> 768 vis tok) + 1 FP32 audio (20 tok).
        members = [
            {"kind": "image", "tags": ["face close-up", "pose:front"], "user_tags": ["front face"]},
            {"kind": "image", "tags": ["face close-up", "pose:left_34"], "user_tags": ["left profile"]},
            {"kind": "image", "tags": ["body pose"], "user_tags": ["standing front"]},
            {"kind": "image", "tags": ["body pose"], "user_tags": ["turned around", "back side"]},
            {"kind": "image", "tags": ["body detail"], "user_tags": ["feet", "barefoot"]},
            {"kind": "image", "tags": ["body detail"], "user_tags": ["hands", "fingers"]},
            *[
                {"kind": "image", "tags": ["body pose"], "user_tags": [f"extra pose {i}"]}
                for i in range(6)
            ],
            {"kind": "audio", "concept_type": "voice"},
        ]
        tensors = {
            f"ref_{i}": torch.full((1, 24, 1, 16, 16), float(i + 1), dtype=torch.float16)
            for i in range(12)
        }
        tensors["ref_12"] = torch.full((1, 32, 2, 10), 0.5, dtype=torch.float32)
        save_file(tensors, str(path), metadata={"refmod_meta": json.dumps({
            "_format_version": 5, "kind": "bundle", "members": members,
        })})

        entry = ref.RefMod(path, 1.0, 1)
        # Budget = 276 tokens -> 20 audio + 4 untouched 64-tok visual blocks (256 tok).
        # Prompt asks for "turned around" and "bare feet" -> MUST keep primary face (1), back (4), feet (5), and audio!
        # AND every selected visual block must stay 16x16 (ZERO bilinear latent downscaling!).
        blocks = replay.replay_blocks(
            [entry], max_total_tokens=276, budget_policy="truncate",
            prompt="woman standing turned around looking from behind showing her bare feet",
        )
        vis_vals = [round(float(b["latent"].mean())) for b in blocks if b["kind"] != "audio"]
        aud_blocks = [b for b in blocks if b["kind"] == "audio"]
        self.assertEqual(len(aud_blocks), 1)
        self.assertIn(1, vis_vals)  # Primary face close-up anchor
        self.assertIn(4, vis_vals)  # "turned around, back side"
        self.assertIn(5, vis_vals)  # "feet, barefoot"
        for b in blocks:
            if b["kind"] != "audio":
                self.assertEqual((b["latent_h"], b["latent_w"]), (16, 16))

        # Switching prompt to hands switches the matched view to member #6 ("hands, fingers")!
        blocks_hands = replay.replay_blocks(
            [entry], max_total_tokens=276, budget_policy="truncate",
            prompt="close-up of her hands and fingers holding a mug",
        )
        vis_hands = [round(float(b["latent"].mean())) for b in blocks_hands if b["kind"] != "audio"]
        self.assertIn(6, vis_hands)
        self.assertIn(1, vis_hands)

        # Native RefMod.argument() with prompt materializes prompt-matched order & budget cleanly.
        entry_p = ref.RefMod(path, 1.0, 1, max_tokens=276, prompt="turned around showing her bare feet")
        arg = entry_p.argument(self.work, 0)
        mat_path = Path(arg.rsplit(":", 2)[0])
        from safetensors import safe_open
        with safe_open(str(mat_path), framework="pt", device="cpu") as f:
            mat_meta = json.loads(f.metadata()["refmod_meta"])
            mat_shapes = [f.get_slice(f"ref_{i}").get_shape() for i in range(len(mat_meta["members"]))]
        mat_tags = [set(m.get("user_tags") or []) for m in mat_meta["members"]]
        self.assertTrue(any("turned around" in t for t in mat_tags))
        self.assertTrue(any("feet" in t for t in mat_tags))
        self.assertTrue(all(s[-2:] == [16, 16] for s in mat_shapes if len(s) == 5))

    def test_refmod_audio_survives_tight_token_budget_and_injects_audio_prompt_tag(self):
        replay.clear_cache()
        path = self.work / "a.safetensors"
        # Simulate user's kelsey_body_voice_hq: 12 visual blocks (~6000 tok) + 17.8s audio (711 steps = 1422 tok).
        members = [{"kind": "image", "tags": ["face close-up"] if i < 2 else ["body pose"]} for i in range(12)]
        members.append({"kind": "audio", "concept_type": "voice"})
        tensors = {f"ref_{i}": torch.randn(1, 24, 1, 44, 44, dtype=torch.float16) for i in range(12)}
        tensors["ref_12"] = torch.randn(1, 32, 2, 711, dtype=torch.float32)
        save_file(tensors, str(path), metadata={"refmod_meta": json.dumps({
            "_format_version": 5, "kind": "bundle", "members": members,
        })})

        # Under max_total_tokens=4096, audio MUST stay multi-second (never crushed to 1 frame = 25 ms!).
        entry = ref.RefMod(path, 1.0, 1, max_tokens=4096)
        blocks = replay.replay_blocks([entry], max_total_tokens=4096, budget_policy="truncate")
        aud_blocks = [b for b in blocks if b["kind"] == "audio"]
        vis_blocks = [b for b in blocks if b["kind"] != "audio"]
        self.assertEqual(len(aud_blocks), 1)
        self.assertGreaterEqual(aud_blocks[0]["ref_audio_t"], 711)
        self.assertGreaterEqual(len(vis_blocks), 4)
        self.assertLessEqual(sum(replay._block_tokens(b) for b in blocks), 4096)

        # Even under a very tight 2000-token budget, audio keeps >= 4 seconds (>= 160 steps) alongside visuals!
        blocks_tight = replay.replay_blocks([entry], max_total_tokens=2000, budget_policy="truncate")
        aud_tight = [b for b in blocks_tight if b["kind"] == "audio"]
        self.assertEqual(len(aud_tight), 1)
        self.assertGreaterEqual(aud_tight[0]["ref_audio_t"], 160)

        # Trigger-scoped RefMod voice binding:
        # Build two voiced RefMods with distinct trigger phrases: <Kelsey> and <Jim>.
        kelsey_path = self.work / "a.safetensors"
        jim_path = self.work / "dir/b.safetensors"
        jim_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"ref_0": torch.randn(1, 24, 1, 16, 16, dtype=torch.float16),
             "ref_1": torch.randn(1, 32, 2, 160, dtype=torch.float32)},
            str(kelsey_path),
            metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "trigger_phrase": "<Kelsey>",
                "members": [
                    {"kind": "image", "trigger_phrase": "<Kelsey>"},
                    {"kind": "audio", "concept_type": "voice", "trigger_phrase": "<Kelsey>"},
                ],
            })},
        )
        save_file(
            {"ref_0": torch.randn(1, 24, 1, 16, 16, dtype=torch.float16),
             "ref_1": torch.randn(1, 32, 2, 160, dtype=torch.float32)},
            str(jim_path),
            metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle", "trigger_phrase": "<Jim>",
                "members": [
                    {"kind": "image", "trigger_phrase": "<Jim>"},
                    {"kind": "audio", "concept_type": "voice", "trigger_phrase": "<Jim>"},
                ],
            })},
        )
        keywords = dict(
            samples={"samples": torch.zeros(1, 24, 7, 12, 20)},
            model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
        )
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            opts_k = self.options(refmod="a.safetensors", components="all", tuning="custom")

            # 1) Prompt mentions <Kelsey> AND another character (<Bob>): binds <Audio 1> EXCLUSIVELY to <Kelsey>!
            prompt_both = "subject_definitions:\n<Kelsey> is a woman.\n<Bob> is a man.\n\n<Kelsey> says hi and <Bob> replies."
            v2.TelaRef2VASamplerV2.execute(**keywords, prompt=prompt_both, options=opts_k)
            sent_prompt = generate.call_args.args[1]
            sent_rm = generate.call_args.kwargs["refmods"][0]
            self.assertEqual(sent_rm.components, "all")
            self.assertIn("<Kelsey>'s voice comes exclusively from <Audio 1>", sent_prompt)
            self.assertIn("other characters and speakers do not use <Audio 1>", sent_prompt)

            # 2) Prompt does NOT mention <Kelsey> (only <Bob> speaks): <Kelsey>'s audio is automatically muted
            #    (switched to visual-only) and prompt has NO <Audio 1> injection!
            generate.reset_mock()
            v2.TelaRef2VASamplerV2.execute(**keywords, prompt="<Bob> talks alone in the room.", options=opts_k)
            self.assertEqual(generate.call_args.args[1], "<Bob> talks alone in the room.")
            self.assertEqual(generate.call_args.kwargs["refmods"][0].components, "visual")

            # 3) Two voiced RefMods (<Kelsey> + <Jim>) both in prompt -> <Kelsey> -> <Audio 1>, <Jim> -> <Audio 2>.
            generate.reset_mock()
            opts_two = self.options(
                refmod="a.safetensors",
                extra_refmods=json.dumps([{"refmod": "dir/b.safetensors", "strength": 1.0, "copies": 1}]),
                components="all", tuning="custom",
            )
            v2.TelaRef2VASamplerV2.execute(**keywords, prompt="<Kelsey> laughs and <Jim> replies.", options=opts_two)
            p2 = generate.call_args.args[1]
            self.assertIn("<Kelsey>'s voice comes exclusively from <Audio 1>", p2)
            self.assertIn("<Jim>'s voice comes exclusively from <Audio 2>", p2)

            # 4) components='visual' never injects audio even when <Kelsey> is in the prompt.
            generate.reset_mock()
            opts_vis = self.options(refmod="a.safetensors", components="visual", tuning="custom")
            v2.TelaRef2VASamplerV2.execute(**keywords, prompt="<Kelsey> speaks clearly", options=opts_vis)
            self.assertEqual(generate.call_args.args[1], "<Kelsey> speaks clearly")

        # 5) In-memory LoadedRefMod (from Tela Load RefMods): drops only the audio member when <Kelsey> is absent,
        #    keeps visuals intact, and binds <Audio 1> to <Kelsey> when present.
        loaded_bundle = ref.TelaLoadRefMods.execute(refmod="a.safetensors").args[0]
        in_mem_entries = ref.TelaRefModOptions.execute(refmods=loaded_bundle).args[0]["refmod_entries"]
        self.assertEqual(len(in_mem_entries), 2)  # 1 visual + 1 audio
        filtered_no_k, p_no_k, binds_no_k = replay.bind_refmod_audio_to_prompt(in_mem_entries, "<Bob> talks alone.")
        self.assertEqual(len(filtered_no_k), 1)
        self.assertEqual(filtered_no_k[0].source.latent.ndim, 5)
        self.assertEqual(p_no_k, "<Bob> talks alone.")
        self.assertEqual(binds_no_k, [])

        filtered_k, p_k, binds_k = replay.bind_refmod_audio_to_prompt(in_mem_entries, "<Kelsey> speaks to <Bob>.")
        self.assertEqual(len(filtered_k), 2)
        self.assertEqual(binds_k, [(1, "<Kelsey>")])
        self.assertIn("<Kelsey>'s voice comes exclusively from <Audio 1>", p_k)

        # 6) Untagged voiced RefMod (empty trigger_phrase, sentence description) stays active as global voice fallback.
        untagged_path = self.work / "untagged.safetensors"
        save_file(
            {"latent": torch.randn(1, 32, 2, 160, dtype=torch.float32)},
            str(untagged_path),
            metadata={"refmod_meta": json.dumps({"kind": "audio", "description": "a warm female narrator voice"})},
        )
        u_entry = ref.RefMod(untagged_path, 1.0, 1)
        u_entries, u_prompt, u_binds = replay.bind_refmod_audio_to_prompt([u_entry], "A person speaks softly.")
        self.assertEqual(len(u_entries), 1)
        self.assertEqual(u_binds, [(1, "")])
        self.assertTrue(u_prompt.startswith("<Audio 1>: "))

    def test_prunes_unmatched_tagged_members_to_save_tokens(self):
        replay.clear_cache()
        bundle_path = self.work / "tagged_prune.safetensors"
        t_face = torch.full((1, 24, 1, 8, 8), 1.0, dtype=torch.float16)
        t_back = torch.full((1, 24, 1, 8, 8), 2.0, dtype=torch.float16)
        t_feet = torch.full((1, 24, 1, 8, 8), 3.0, dtype=torch.float16)
        t_audio = torch.full((1, 32, 2, 40), 0.5, dtype=torch.float32)
        meta = {
            "_format_version": 5,
            "kind": "bundle",
            "members": [
                {"kind": "image", "tags": ["face close-up"], "user_tags": ["face close-up"]},
                {"kind": "image", "tags": ["body pose", "back side", "turned around"],
                 "user_tags": ["back side", "turned around"]},
                {"kind": "image", "tags": ["body detail", "feet"], "user_tags": ["feet"]},
                {"kind": "audio", "tags": []},
            ],
        }
        save_file(
            {"ref_0": t_face, "ref_1": t_back, "ref_2": t_feet, "ref_3": t_audio},
            str(bundle_path),
            metadata={"refmod_meta": json.dumps(meta)},
        )

        # 1) Prompt does NOT mention turning around or feet -> both conditionally-tagged images are pruned;
        #    face anchor + audio remain, cutting visual tokens by 2/3.
        entry_front = ref.RefMod(bundle_path, 1.0, 1, prompt="She walks forward smiling at the camera.")
        arg_front = entry_front.argument(self.work, 0)
        out_front = Path(arg_front.rsplit(":", 2)[0])
        self.assertNotEqual(out_front, bundle_path)
        info_front = replay.file_info(out_front)
        self.assertEqual(info_front["image"], 1)
        self.assertEqual(info_front["audio"], 1)
        self.assertLess(info_front["visual_tokens"], replay.file_info(bundle_path)["visual_tokens"])

        # 2) "around" alone ("looks around the room") must NOT falsely trigger "turned around, back side".
        blocks_around = replay.replay_blocks(
            [ref.RefMod(bundle_path, 1.0, 1)], include_audio=False, prompt="She looks around the room smiling.",
        )
        self.assertEqual(len(blocks_around), 1)
        torch.testing.assert_close(blocks_around[0]["latent"], t_face.float())

        # 3) Prompt includes "turns around" -> keeps face anchor + back ref, still prunes unmatched "feet" ref.
        blocks_turn = replay.replay_blocks(
            [ref.RefMod(bundle_path, 1.0, 1)], include_audio=False, prompt="She turns around and waves.",
        )
        self.assertEqual(len(blocks_turn), 2)
        vals = sorted(int(round(float(b["latent"][0, 0, 0, 0, 0]))) for b in blocks_turn)
        self.assertEqual(vals, [1, 2])

        # 4) Fallback safety: if EVERY visual member has conditional tags and none match, keep 1 fallback visual.
        all_tagged_path = self.work / "all_tagged.safetensors"
        save_file(
            {"ref_0": t_back, "ref_1": t_feet},
            str(all_tagged_path),
            metadata={"refmod_meta": json.dumps({
                "_format_version": 5, "kind": "bundle",
                "members": [
                    {"kind": "image", "user_tags": ["back side", "turned around"]},
                    {"kind": "image", "user_tags": ["feet"]},
                ],
            })},
        )
        blocks_fallback = replay.replay_blocks(
            [ref.RefMod(all_tagged_path, 1.0, 1)], include_audio=False, prompt="She smiles at the camera.",
        )
        self.assertEqual(len(blocks_fallback), 1)
