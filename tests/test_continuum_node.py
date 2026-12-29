import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

continuum = load_plugin_module("continuum_node")


def _nested(values):
    return SimpleNamespace(is_nested=True, tensors=values)


def _fake_segment(width=64, height=64, frames=56, value=0.0):
    t_v = 2 + 5 * ((frames - 5) // 17)
    video = torch.full((1, 24, t_v, height // 16, width // 16), float(value))
    audio_lat = torch.full((1, 32, 2, continuum.h3_audio_steps(frames)), float(value))
    n_samples = round(frames * 32000 / continuum.H3_FPS)
    audio = {"sample_rate": 32000, "waveform": torch.full((1, 2, n_samples), 0.1 * (value + 1))}
    av = {"samples": _nested((video, audio_lat)), "_mie_tela_pcm": audio}
    return {"samples": video}, audio, av, 1


class ContinuumNodeTest(unittest.TestCase):
    def test_snap_h3_frames_grid(self):
        self.assertEqual(continuum.snap_h3_frames(1.0), 39)
        self.assertEqual(continuum.snap_h3_frames(5.0), 124)
        self.assertEqual((continuum.snap_h3_frames(10.0) - 5) % 17, 0)

    def test_parse_sequence_prompts_directives(self):
        text = (
            "[Chunk 1 seed=101 seconds=2]\nOpening walk.\n"
            "---\n"
            "[Chunk 2 mode=video_only history=22 steps=6]\nTurns around.\n"
            "[CUT]\nNew alley scene.\n"
        )
        specs = continuum.parse_sequence_prompts(text, shared_prompt="Handheld 35mm.")
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].seed, 101)
        self.assertEqual(specs[0].frames, continuum.snap_h3_frames(2.0))
        self.assertTrue(specs[0].prompt.startswith("Handheld 35mm.\nOpening walk."))
        self.assertTrue(specs[1].cut)
        self.assertEqual(specs[1].continuation_mode, "video_only")
        self.assertEqual(specs[1].history_frames, 22)
        self.assertEqual(specs[1].steps, 6)

    def test_parse_sequence_prompts_chunk_count(self):
        specs = continuum.parse_sequence_prompts("Single beat.", chunk_count=3)
        self.assertEqual(len(specs), 3)
        self.assertEqual([s.index for s in specs], [1, 2, 3])
        specs_cut = continuum.parse_sequence_prompts("A\n---\nB\n---\nC", chunk_count=2)
        self.assertEqual(len(specs_cut), 2)

    def test_validate_run_id_rejects_traversal(self):
        self.assertEqual(continuum._validate_run_id("my_run-01.test"), "my_run-01.test")
        for bad in ("", "..", "../escape", "a/b", "a\\b", "c:drive"):
            with self.assertRaises(ValueError):
                continuum._validate_run_id(bad)

    def test_stitch_audio_exact_clock(self):
        sr = 32000
        a = {"sample_rate": sr, "waveform": torch.full((1, 2, round(56 * sr / 24)), 0.2)}
        b = {"sample_rate": sr, "waveform": torch.full((1, 2, round(56 * sr / 24)), 0.25)}
        out = continuum.stitch_audio_segments([a, b], [56, 56], [22, 22], cuts=[True, False], audio_seam="auto")
        expected = round((56 + 56 - 22) * sr / 24)
        self.assertEqual(out["waveform"].shape[-1], expected)
        self.assertEqual(out["sample_rate"], sr)

    def test_tone_guard_adjusts_slight_luma_jump(self):
        prev = torch.full((4, 16, 16, 3), 0.50)
        nxt = torch.full((16, 16, 16, 3), 0.54)
        patched, note = continuum._tone_guard_boundary(prev, nxt, ramp_frames=12)
        self.assertTrue(note.startswith("tone("))
        self.assertLess(abs(patched[0].mean().item() - 0.50), abs(nxt[0].mean().item() - 0.50))
        # Last frame after ramp stays unchanged.
        self.assertAlmostEqual(patched[-1].mean().item(), 0.54, places=5)

    def test_director_cache_reuse_retake_and_driving_audio(self):
        calls = []

        def fake_sample(**kwargs):
            calls.append(kwargs)
            return _fake_segment(width=64, height=64, frames=56, value=len(calls))

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        common = dict(
            model=fake_model,
            mode="Ref2VA",
            sequence_prompt="Beat 1\n---\nBeat 2\n---\nBeat 3",
            width=64,
            height=64,
            chunk_seconds=2.0,  # snaps to 56? wait: 48 -> 56
            chunk_count=0,
            history_frames=22,
            continuation_mode="audio_video",
            sampler="euler",
            steps=4,
            denoise=1.0,
            base_seed=10,
            drift_control="anchor",
            anchor_strength=0.25,
            run_id="unit_test_run",
            retake_chunk=2,
            decode_mode="latent_only",
            video_seam="off",
            audio_seam="auto",
        )

        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                # Run 1: renders all 3 chunks.
                res1 = continuum.TelaContinuumDirector.execute(**common, cache_mode="reuse")
                self.assertEqual(len(calls), 3)
                # Chunk 1 has no previous (must use video_only); chunk 2 & 3 continue from previous with anchor.
                self.assertIsNone(calls[0]["previous"])
                self.assertEqual(calls[0]["continuation_mode"], "video_only")
                self.assertEqual(calls[1]["continuation_mode"], "audio_video")
                self.assertIsNotNone(calls[1]["previous"])
                self.assertIsNotNone(calls[1]["anchor_latent"])
                self.assertIn("render_calls=3 | cache_hits=0", res1.args[4])
                # Stitched frames = 56 + (56-22) + (56-22) = 124
                self.assertIn("total_frames=124", res1.args[4])

                # Run 2: reuse hits all 3 cached chunks.
                calls.clear()
                res2 = continuum.TelaContinuumDirector.execute(**common, cache_mode="reuse")
                self.assertEqual(len(calls), 0)
                self.assertIn("render_calls=0 | cache_hits=3", res2.args[4])

                # Run 3: retake_single re-runs only chunk 2.
                calls.clear()
                res3 = continuum.TelaContinuumDirector.execute(**common, cache_mode="retake_single")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["seed"], 11)
                self.assertIsNotNone(calls[0]["previous"])
                self.assertIn("render_calls=1 | cache_hits=2", res3.args[4])

                # Run 4: retake_cascade re-runs chunks 2 & 3.
                calls.clear()
                res4 = continuum.TelaContinuumDirector.execute(**common, cache_mode="retake_cascade")
                self.assertEqual(len(calls), 2)
                self.assertIn("render_calls=2 | cache_hits=1", res4.args[4])

                # Run 5: assemble_only skips sampling.
                calls.clear()
                res5 = continuum.TelaContinuumDirector.execute(**common, cache_mode="assemble_only")
                self.assertEqual(len(calls), 0)
                self.assertIn("cache_hits=3", res5.args[4])

                # Run 6: driving_audio forces video_only & preserves master waveform.
                calls.clear()
                driving = {"sample_rate": 32000, "waveform": torch.full((1, 2, round(124 * 32000 / 24)), 0.33)}
                res6 = continuum.TelaContinuumDirector.execute(
                    **common, cache_mode="force_all", driving_audio=driving
                )
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(c["continuation_mode"] == "video_only" for c in calls))
                self.assertTrue(all("source_audio" in c["references"] for c in calls))
                self.assertAlmostEqual(res6.args[1]["waveform"].mean().item(), 0.33, places=5)
                self.assertIn("audio=driving_locked", res6.args[4])

                # Run 7: editing chunk 1 prompt invalidates downstream continuation cache in reuse mode.
                calls.clear()
                continuum.TelaContinuumDirector.execute(
                    **{**common, "sequence_prompt": "Beat 1 edited\n---\nBeat 2\n---\nBeat 3"},
                    cache_mode="reuse",
                )
                self.assertEqual(len(calls), 3)

    def test_hard_cut_stitched_decode_splits_by_shot_on_h3_grid(self):
        decode_shapes = []

        def fake_decode(lat):
            decode_shapes.append(tuple(lat.shape))
            t_v = lat.shape[2]
            n_frames = 5 + 17 * ((t_v - 2) // 5)
            return torch.zeros((n_frames, 64, 64, 3), dtype=torch.float32)

        fake_vae = SimpleNamespace(decode=fake_decode)
        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=lambda **kw: _fake_segment(64, 64, 56, 1.0)), \
                 patch.object(continuum, "load_vae", return_value=fake_vae), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                res = continuum.TelaContinuumDirector.execute(
                    model=fake_model, mode="Ref2VA",
                    sequence_prompt="[Chunk 1]\nShot A\n---\n[Chunk 2 cut]\nShot B",
                    width=64, height=64, chunk_seconds=2.0, chunk_count=0, history_frames=22,
                    continuation_mode="audio_video", sampler="euler", steps=6, denoise=1.0,
                    base_seed=1, drift_control="off", anchor_strength=0.0, run_id="cut_decode",
                    cache_mode="force_all", retake_chunk=1, decode_mode="stitched_video",
                    video_seam="off", audio_seam="off",
                )
        # Two hard-cut shots must decode separately so each stays on H3's 2+5k latent grid (17, not 34).
        self.assertEqual(len(decode_shapes), 2)
        self.assertTrue(all((s[2] - 2) % 5 == 0 for s in decode_shapes))
        self.assertEqual(res.args[0].shape[0], 112)

    def test_parse_audio_gating_directives(self):
        text = (
            "[Chunk 1 speaker=alice|bob]\n\"Hi.\"\n"
            "---\n"
            "[Chunk 2 silent]\nRain on glass.\n"
            "---\n"
            "[Chunk 3 mute_audio=bob dialogue=auto]\nJust breathing.\n"
        )
        specs = continuum.parse_sequence_prompts(text)
        self.assertEqual(specs[0].directives["speakers"], ("alice", "bob"))
        self.assertEqual(specs[1].directives["dialogue"], "none")
        self.assertEqual(specs[2].directives["mute_audio"], ("bob",))
        self.assertEqual(specs[2].directives["dialogue"], "auto")

    def test_filter_chunk_refmods_gates_speakers_and_keeps_ambience(self):
        refmod_opts = load_plugin_module("refmod_options")

        def _fake_mod(name, concept, is_audio=False):
            shape = (1, 32, 2, 4) if is_audio else (1, 24, 1, 2, 2)
            return SimpleNamespace(
                name=name,
                latent=torch.zeros(shape),
                metadata=lambda: {"name": name, "concept_type": concept, "kind": "audio" if is_audio else "image"},
            )

        # Path-backed bundles with both visual and audio members (tested via mocked file_info).
        alice_bundle = refmod_opts.RefMod(Path("alice.safetensors"), 1.0, 1)
        bob_bundle = refmod_opts.RefMod(Path("bob.safetensors"), 1.0, 1)
        vis_only = refmod_opts.RefMod(Path("scene_style.safetensors"), 1.0, 1)
        alice_voice = refmod_opts.RefMod(_fake_mod("alice_voice", "voice", is_audio=True), 1.0, 1)
        al_voice = refmod_opts.RefMod(_fake_mod("al_voice", "voice", is_audio=True), 1.0, 1)
        rain_amb = refmod_opts.RefMod(_fake_mod("rain_amb", "ambience", is_audio=True), 1.0, 1)
        entries = (alice_bundle, bob_bundle, vis_only, alice_voice, al_voice, rain_amb)

        fake_infos = {
            Path("alice.safetensors"): {"image": 1, "video": 0, "audio": 1, "concept_type": "identity", "description": "", "trigger_phrase": "alice"},
            Path("bob.safetensors"): {"image": 1, "video": 0, "audio": 1, "concept_type": "identity", "description": "", "trigger_phrase": "bob"},
            Path("scene_style.safetensors"): {"image": 1, "video": 0, "audio": 0, "concept_type": "style", "description": "", "trigger_phrase": ""},
        }
        refmod_replay = load_plugin_module("refmod_replay")

        with patch.object(refmod_replay, "file_info", side_effect=lambda p: fake_infos[p]):
            # Only alice speaks: bob's bundle audio is muted, al_voice is dropped (word boundary),
            # visual-only scene_style stays untouched (no redundant materialization), ambience kept.
            s1 = continuum.parse_sequence_prompts("[Chunk 1 speaker=alice]\nAlice waves.")[0]
            f1, m1 = continuum._filter_chunk_refmods(entries, s1)
            self.assertEqual(m1, 2)
            self.assertEqual(len(f1), 5)
            self.assertEqual(f1[0].audio_strength, 1.0)  # alice_bundle
            self.assertEqual(f1[1].audio_strength, 0.0)  # bob_bundle muted
            self.assertIs(f1[2], vis_only)               # visual-only untouched
            self.assertEqual(f1[3].source.name, "alice_voice")
            self.assertEqual(f1[4].source.name, "rain_amb")

            # speaker=al must NOT match alice or alice_voice (token-boundary match).
            s_al = continuum.parse_sequence_prompts("[Chunk 1 speaker=al]\nAl speaks.")[0]
            f_al, m_al = continuum._filter_chunk_refmods(entries, s_al)
            self.assertEqual(m_al, 3)  # alice_bundle, bob_bundle, alice_voice
            self.assertEqual(f_al[0].audio_strength, 0.0)
            self.assertEqual(f_al[1].audio_strength, 0.0)
            self.assertIs(f_al[2], vis_only)
            self.assertEqual(f_al[3].source.name, "al_voice")
            self.assertEqual(f_al[4].source.name, "rain_amb")

            # Silent chunk: visual+audio bundles muted, audio-only voices dropped, visual-only & ambience kept.
            s2 = continuum.parse_sequence_prompts("[Chunk 1 silent]\nQuiet hallway.")[0]
            f2, m2 = continuum._filter_chunk_refmods(entries, s2)
            self.assertEqual(m2, 4)
            self.assertEqual(len(f2), 4)
            self.assertEqual(f2[0].audio_strength, 0.0)
            self.assertEqual(f2[1].audio_strength, 0.0)
            self.assertIs(f2[2], vis_only)
            self.assertEqual(f2[3].source.name, "rain_amb")

            # dialogue=auto ignores speech words in shared_prompt and checks only chunk body.
            s3 = continuum.parse_sequence_prompts(
                "[Chunk 1 dialogue=auto]\nShe gazes out the window.",
                shared_prompt="Naturalistic dialogue film with realistic speaking.",
            )[0]
            f3, m3 = continuum._filter_chunk_refmods(entries, s3)
            self.assertEqual(m3, 4)
            self.assertEqual(f3[-1].source.name, "rain_amb")

            # dialogue=auto with quoted dialogue in chunk body keeps everything active.
            s4 = continuum.parse_sequence_prompts('[Chunk 1 dialogue=auto]\n"We should go."')[0]
            f4, m4 = continuum._filter_chunk_refmods(entries, s4)
            self.assertEqual(m4, 0)
            self.assertEqual(len(f4), 6)

            # Non-RefMod speaker (speaker=none) mutes all voice RefMods while leaving ambience & non-RefMod refs intact.
            s5 = continuum.parse_sequence_prompts("[Chunk 1 speaker=none]\nA passerby shouts.")[0]
            f5, m5 = continuum._filter_chunk_refmods(entries, s5)
            self.assertEqual(m5, 4)
            self.assertEqual(f5[-1].source.name, "rain_amb")

            # mute_audio=alice mutes alice_bundle and drops alice_voice, leaves bob, al_voice & ambience.
            s6 = continuum.parse_sequence_prompts("[Chunk 1 mute_audio=alice]\nBob answers.")[0]
            f6, m6 = continuum._filter_chunk_refmods(entries, s6)
            self.assertEqual(m6, 2)
            self.assertEqual(f6[0].audio_strength, 0.0)
            self.assertEqual(f6[1].audio_strength, 1.0)
            self.assertEqual([getattr(e.source, "name", None) for e in f6[3:]], ["al_voice", "rain_amb"])

    def test_director_leaves_non_refmod_audio_references_untouched(self):
        captured = []

        def fake_sample(**kwargs):
            captured.append(kwargs)
            return _fake_segment(width=64, height=64, frames=56, value=1.0)

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        non_refmod_audio = {"sample_rate": 32000, "waveform": torch.zeros((1, 2, 16000))}
        refs = {"audio": non_refmod_audio, "audio_references": [non_refmod_audio]}

        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                continuum.TelaContinuumDirector.execute(
                    model=fake_model, mode="Ref2VA",
                    sequence_prompt="[Chunk 1 speaker=none]\nStranger talks.",
                    width=64, height=64, chunk_seconds=2.0, chunk_count=0, history_frames=22,
                    continuation_mode="audio_video", sampler="euler", steps=4, denoise=1.0,
                    base_seed=1, drift_control="off", anchor_strength=0.0, run_id="non_refmod_audio",
                    cache_mode="force_all", retake_chunk=1, decode_mode="latent_only",
                    video_seam="off", audio_seam="off", references=refs,
                )
        self.assertEqual(len(captured), 1)
        self.assertIs(captured[0]["references"]["audio"], non_refmod_audio)
        self.assertIs(captured[0]["references"]["audio_references"][0], non_refmod_audio)

    def test_base_seed_defaults_to_fixed_and_fingerprint_forces_retake(self):
        schema = continuum.TelaContinuumDirector.define_schema()
        base_seed_in = next(i for i in schema.inputs if i.id == "base_seed")
        self.assertEqual(base_seed_in["control_after_generate"], "fixed")

        import math
        for mode in ("retake_single", "retake_cascade", "force_all"):
            fp = continuum.TelaContinuumDirector.fingerprint_inputs(cache_mode=mode, run_id="r1")
            self.assertTrue(isinstance(fp, float) and math.isnan(fp), f"Expected NaN fingerprint for {mode}")

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp):
                fp_empty = continuum.TelaContinuumDirector.fingerprint_inputs(cache_mode="reuse", run_id="r1")
                cache_dir = Path(tmp) / "tela_continuum" / "r1"
                cache_dir.mkdir(parents=True)
                (cache_dir / "chunk_001.pt").write_bytes(b"abc")
                fp_after = continuum.TelaContinuumDirector.fingerprint_inputs(cache_mode="reuse", run_id="r1")
                self.assertNotEqual(fp_empty, fp_after)

    def test_retake_cascade_and_single_preserve_earlier_chunks_when_base_seed_changes(self):
        calls = []

        def fake_sample(**kwargs):
            calls.append(kwargs)
            frames = continuum.video_geometry(continuum.split_latents(kwargs["samples"])[0])[2]
            return _fake_segment(width=64, height=64, frames=frames, value=len(calls))

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        common = dict(
            model=fake_model,
            mode="Ref2VA",
            sequence_prompt="Shot 1\n---\nShot 2\n---\nShot 3",
            width=64,
            height=64,
            chunk_seconds=2.0,
            chunk_count=0,
            history_frames=22,
            continuation_mode="audio_video",
            sampler="euler",
            steps=4,
            denoise=1.0,
            drift_control="anchor",
            anchor_strength=0.25,
            run_id="retake_preserve_test",
            decode_mode="latent_only",
            video_seam="off",
            audio_seam="auto",
        )

        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                # Initial full render with base_seed=42
                continuum.TelaContinuumDirector.execute(**common, base_seed=42, cache_mode="reuse", retake_chunk=1)
                self.assertEqual(len(calls), 3)

                # Simulate ComfyUI randomizing base_seed to 99999 before retake_cascade on chunk 2:
                # Chunk 1 MUST be reused from cache, NOT regenerated!
                calls.clear()
                res_cascade = continuum.TelaContinuumDirector.execute(
                    **common, base_seed=99999, cache_mode="retake_cascade", retake_chunk=2
                )
                self.assertEqual(len(calls), 2)
                self.assertEqual([c["prompt"] for c in calls], ["Shot 2", "Shot 3"])
                self.assertIn("render_calls=2 | cache_hits=1", res_cascade.args[4])

                # retake_single on chunk 2 with different chunk_seconds (3.0 -> 73f) must keep chunk 1 & 3 cached
                # and stitch using each chunk's actual frame count (56 + (73-22) + (56-22) = 141).
                calls.clear()
                res_single = continuum.TelaContinuumDirector.execute(
                    **{**common, "chunk_seconds": 3.0},
                    base_seed=12345, cache_mode="retake_single", retake_chunk=2,
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["prompt"], "Shot 2")
                self.assertIn("render_calls=1 | cache_hits=2", res_single.args[4])
                self.assertIn("total_frames=141", res_single.args[4])

                # Out-of-range retake_chunk raises ValueError.
                with self.assertRaises(ValueError):
                    continuum.TelaContinuumDirector.execute(
                        **common, base_seed=42, cache_mode="retake_single", retake_chunk=5
                    )

    def test_in_memory_refmod_and_driving_audio_fingerprints(self):
        refmod_opts = load_plugin_module("refmod_options")
        calls = []

        def fake_sample(**kwargs):
            calls.append(kwargs)
            return _fake_segment(width=64, height=64, frames=56, value=len(calls))

        class _InMemMod:
            def __init__(self, name, val):
                self.name = name
                self.latent = torch.full((1, 24, 1, 2, 2), float(val))

            def metadata(self):
                return {"name": self.name, "concept_type": "identity", "kind": "image"}

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        common = dict(
            model=fake_model, mode="Ref2VA", sequence_prompt="Shot 1",
            width=64, height=64, chunk_seconds=2.0, chunk_count=0, history_frames=22,
            continuation_mode="audio_video", sampler="euler", steps=4, denoise=1.0,
            base_seed=42, drift_control="off", anchor_strength=0.0,
            run_id="fp_determinism", cache_mode="reuse", retake_chunk=1,
            decode_mode="latent_only", video_seam="off", audio_seam="off",
        )

        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                opts1 = {"refmod_entries": (refmod_opts.RefMod(_InMemMod("hero", 1.0), 1.0, 1),)}
                driving1 = {"sample_rate": 32000, "waveform": torch.full((1, 2, 16000), 0.1)}
                continuum.TelaContinuumDirector.execute(**common, options=opts1, driving_audio=driving1)
                self.assertEqual(len(calls), 1)

                # Fresh in-memory RefMod instance with identical content MUST hit cache (no 0x... address drift).
                calls.clear()
                opts2 = {"refmod_entries": (refmod_opts.RefMod(_InMemMod("hero", 1.0), 1.0, 1),)}
                continuum.TelaContinuumDirector.execute(**common, options=opts2, driving_audio=driving1)
                self.assertEqual(len(calls), 0)

                # Swapping driving_audio waveform MUST invalidate cache.
                calls.clear()
                driving2 = {"sample_rate": 32000, "waveform": torch.full((1, 2, 16000), 0.5)}
                continuum.TelaContinuumDirector.execute(**common, options=opts2, driving_audio=driving2)
                self.assertEqual(len(calls), 1)

                # Corrupted cache file recovers cleanly by re-rendering.
                calls.clear()
                chunk_dir = Path(tmp) / "tela_continuum" / "fp_determinism" / "chunks" / "chunk_001"
                for pt in chunk_dir.glob("*.pt"):
                    pt.write_bytes(b"corrupt")
                continuum.TelaContinuumDirector.execute(**common, options=opts2, driving_audio=driving2)
                self.assertEqual(len(calls), 1)

    def test_parse_media_directives_and_path_safety(self):
        text = (
            "[Chunk 1 first_frame=tela_continuum/a.png last_frame=tela_continuum/b.png]\nFL2VA beat.\n"
            "---\n"
            "[Chunk 2 clip=tela_continuum/cut.mp4 clip_role=cut]\nHard cut clip.\n"
            "---\n"
            "[Chunk 3 clip=tela_continuum/seed.mp4 clip_role=continue]\nContinue from clip.\n"
        )
        specs = continuum.parse_sequence_prompts(text)
        self.assertEqual(specs[0].first_frame, "tela_continuum/a.png")
        self.assertEqual(specs[0].last_frame, "tela_continuum/b.png")
        self.assertEqual(specs[1].clip, "tela_continuum/cut.mp4")
        self.assertEqual(specs[1].clip_role, "cut")
        self.assertEqual(specs[2].clip, "tela_continuum/seed.mp4")
        self.assertEqual(specs[2].clip_role, "continue")

        with self.assertRaises(ValueError):
            continuum.parse_sequence_prompts("[Chunk 1 clip=a.mp4 clip_role=invalid]\nBad.")

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(continuum.folder_paths, "get_input_directory", return_value=tmp):
                for bad in ("", "../escape.png", "/abs/path.png", "a/../../b.png"):
                    with self.assertRaises(ValueError):
                        continuum._resolve_input_media(bad)

    def test_director_fl2va_images_and_clip_roles(self):
        calls = []

        def fake_sample(**kwargs):
            calls.append(kwargs)
            return _fake_segment(width=64, height=64, frames=56, value=len(calls))

        def fake_encode_clip(frames_t, audio_out, model, vae_cache):
            n = frames_t.shape[0]
            _, _, av, _ = _fake_segment(width=64, height=64, frames=n, value=9.0)
            v, a = av["samples"].tensors
            return v, a, audio_out, av

        def fake_load_clip(rel_path, width, height, *, min_frames=22, max_frames=None, tail_only=False):
            n = max(min_frames, 39) if not tail_only else min_frames
            frames = torch.full((n, height, width, 3), 0.25)
            audio = {"sample_rate": 32000, "waveform": torch.zeros((1, 2, round(n * 32000 / 24)))}
            return frames, audio, n

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        seq = (
            "[Chunk 1 first_frame=tela_continuum/f1.png last_frame=tela_continuum/f2.png]\nFL2VA shot.\n"
            "---\n"
            "[Chunk 2 clip=tela_continuum/cut.mp4 clip_role=cut]\n\n"
            "---\n"
            "[Chunk 3]\nContinue after cut clip.\n"
            "---\n"
            "[Chunk 4 clip=tela_continuum/seed.mp4 clip_role=continue]\nContinue from dropped clip.\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            fake_img = torch.full((1, 64, 64, 3), 0.5)
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.object(continuum, "_load_image_tensor", return_value=fake_img), \
                 patch.object(continuum, "_load_video_clip", side_effect=fake_load_clip), \
                 patch.object(continuum, "_encode_clip_to_av", side_effect=fake_encode_clip), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                res = continuum.TelaContinuumDirector.execute(
                    model=fake_model, mode="Ref2VA", sequence_prompt=seq,
                    width=64, height=64, chunk_seconds=2.0, chunk_count=0, history_frames=22,
                    continuation_mode="audio_video", sampler="euler", steps=4, denoise=1.0,
                    base_seed=42, drift_control="anchor", anchor_strength=0.25,
                    run_id="media_timeline_test", cache_mode="reuse", retake_chunk=1,
                    decode_mode="latent_only", video_seam="off", audio_seam="off",
                )
                # Chunk 2 is a hard-cut clip (no sample_segment call), so 3 render calls total.
                self.assertEqual(len(calls), 3)
                # Chunk 1 auto-switches to FL2VA with both frames attached.
                self.assertEqual(calls[0]["mode"], "FL2VA")
                self.assertIn("reference_image", calls[0]["references"])
                self.assertIn("last_frame", calls[0]["references"])
                # Chunk 3 continues from Chunk 2's encoded clip.
                self.assertIsNotNone(calls[1]["previous"])
                # Chunk 4 continues from its own dropped clip tail.
                self.assertIsNotNone(calls[2]["previous"])
                self.assertIn("[CLIP CUT]", res.args[4])

    def test_keep_existing_separate_takes_and_instant_retake_restore(self):
        calls = []

        def fake_sample(**kwargs):
            calls.append(kwargs)
            return _fake_segment(width=64, height=64, frames=56, value=len(calls))

        fake_model = {
            "checkpoint": "m.safetensors",
            "text_encoder": "t.safetensors",
            "video_vae": "v.safetensors",
            "audio_vae": "a.safetensors",
        }
        common = dict(
            model=fake_model, mode="Ref2VA",
            width=64, height=64, chunk_seconds=2.0, chunk_count=0, history_frames=22,
            continuation_mode="audio_video", sampler="euler", steps=4, denoise=1.0,
            base_seed=42, drift_control="anchor", anchor_strength=0.25,
            run_id="nle_takes_run", retake_chunk=1, decode_mode="latent_only",
            video_seam="off", audio_seam="auto",
        )

        # Default cache_mode must be keep_existing.
        schema = continuum.TelaContinuumDirector.define_schema()
        cm_in = next(i for i in schema.inputs if i.id == "cache_mode")
        self.assertEqual(cm_in["default"], "keep_existing")

        with tempfile.TemporaryDirectory() as tmp:
            fake_nested_mod = SimpleNamespace(NestedTensor=_nested)
            with patch.object(continuum.folder_paths, "get_output_directory", return_value=tmp), \
                 patch.object(continuum, "sample_segment", side_effect=fake_sample), \
                 patch.dict(sys.modules, {"comfy.nested_tensor": fake_nested_mod}):
                # Step 1: Render Clip 1.
                continuum.TelaContinuumDirector.execute(
                    **common, cache_mode="keep_existing",
                    sequence_prompt="[Chunk 1 id=c_one]\nOpening shot.",
                )
                self.assertEqual(len(calls), 1)

                # Step 2: Continue with Clip 2 while changing global steps & base_seed -> Clip 1 MUST NOT regenerate!
                calls.clear()
                continuum.TelaContinuumDirector.execute(
                    **{**common, "steps": 8, "base_seed": 999},
                    cache_mode="keep_existing",
                    sequence_prompt="[Chunk 1 id=c_one]\nOpening shot.\n---\n[Chunk 2 id=c_two]\nContinuation.",
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["prompt"], "Continuation.")

                # Step 3: Retake Clip 2 -> saves a SECOND separate take file (Take 1 is preserved!).
                calls.clear()
                continuum.TelaContinuumDirector.execute(
                    **{**common, "retake_chunk": 2, "base_seed": 777},
                    cache_mode="retake_single",
                    sequence_prompt="[Chunk 1 id=c_one]\nOpening shot.\n---\n[Chunk 2 id=c_two]\nContinuation.",
                )
                self.assertEqual(len(calls), 1)
                payload = continuum.build_timeline_payload("nle_takes_run")
                c2_takes = payload["chunks"]["c_two"]["takes"]
                self.assertEqual(len(c2_takes), 2)
                take1_id = c2_takes[0]["take_id"]
                take2_id = c2_takes[1]["take_id"]
                self.assertNotEqual(take1_id, take2_id)
                self.assertEqual(payload["chunks"]["c_two"]["active_take"], take2_id)

                # Step 4: Switch Clip 2 back to Take 1 via select_chunk_take -> fingerprint changes & 0 render calls!
                fp_before = continuum.TelaContinuumDirector.fingerprint_inputs(cache_mode="keep_existing", run_id="nle_takes_run")
                continuum.select_chunk_take("nle_takes_run", "c_two", take1_id)
                fp_after = continuum.TelaContinuumDirector.fingerprint_inputs(cache_mode="keep_existing", run_id="nle_takes_run")
                self.assertNotEqual(fp_before, fp_after)

                calls.clear()
                res_restored = continuum.TelaContinuumDirector.execute(
                    **common, cache_mode="keep_existing",
                    sequence_prompt=f"[Chunk 1 id=c_one]\nOpening shot.\n---\n[Chunk 2 id=c_two take={take1_id}]\nContinuation.",
                )
                self.assertEqual(len(calls), 0)
                self.assertIn(f"take={take1_id}", res_restored.args[4])

                # Step 5: Reorder clips (c_two before c_one) -> 0 render calls because ids preserve their takes!
                calls.clear()
                continuum.TelaContinuumDirector.execute(
                    **common, cache_mode="keep_existing",
                    sequence_prompt=f"[Chunk 1 id=c_two take={take1_id}]\nContinuation.\n---\n[Chunk 2 id=c_one cut]\nOpening shot.",
                )
                self.assertEqual(len(calls), 0)


if __name__ == "__main__":
    unittest.main()
