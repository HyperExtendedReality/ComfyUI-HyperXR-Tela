"""Unit tests for Tela Audio Refine settings, standalone node, mask replay, and pipeline integration."""

from dataclasses import dataclass
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

audio_refine = load_plugin_module("audio_refine")
audio_refine_node = load_plugin_module("audio_refine_node")
refine_request = load_plugin_module("refine_request")
sampler_node = load_plugin_module("sampler_node")


def _nested(tensors):
    return SimpleNamespace(is_nested=True, tensors=tensors)


class AudioRefineUnitTest(unittest.TestCase):
    def test_extract_noise_masks_accepts_h3_audio_refine_mask_shape(self):
        video = torch.zeros(1, 24, 7, 4, 4)
        audio = torch.ones(1, 32, 2, 37)
        v_mask = torch.zeros(1, 1, 7, 4, 4)
        a_mask = torch.ones(1, 1, 2, 37)  # exact shape from H3AudioRefineMask
        vm, am = refine_request.extract_noise_masks({"noise_mask": _nested((v_mask, a_mask))}, video, audio)
        self.assertEqual(tuple(vm.shape), (1, 1, 7, 1, 1))
        self.assertEqual(float(vm.max()), 0.0)
        self.assertEqual(tuple(am.shape), (1, 1, 1, 37))
        self.assertEqual(float(am.min()), 1.0)

        # Non-uniform stereo lanes must be rejected.
        bad_a = torch.ones(1, 1, 2, 37)
        bad_a[0, 0, 1, 5] = 0.0
        with self.assertRaisesRegex(ValueError, "uniform mask"):
            refine_request.extract_noise_masks({"noise_mask": _nested((v_mask, bad_a))}, video, audio)

    def test_build_request_supports_explicit_audio_mask_and_frozen_video(self):
        class FakeLayout:
            def __init__(self, text_rows, t, h, w, audio_t, **_kwargs):
                self.segments = [
                    (0, text_rows, "text"),
                    (text_rows, text_rows + 2 * audio_t, "audio"),
                    (text_rows + 2 * audio_t, text_rows + 2 * audio_t + t * (h // 2) * (w // 2), "video"),
                ]
                self.position_ids = torch.zeros((self.segments[-1][1], 3), dtype=torch.int32)

        fake_minimax = types.ModuleType("comfy.ldm.minimax.model")
        fake_minimax.VISUAL_COND_TIMESTEP = 0.999
        fake_minimax.AUDIO_COND_TIMESTEP = 0.999
        fake_minimax.PackedLayout = FakeLayout
        fake_minimax.patchify_video = lambda x: x.reshape(-1, 96)
        fake_minimax.pack_audio = lambda x: x.reshape(-1, 32)

        video = torch.zeros(1, 24, 2, 4, 4)
        audio = torch.ones(1, 32, 2, 8)
        positive = [(torch.zeros(1, 2, 5120), {})]
        v_mask = audio_refine.build_video_freeze_mask(2, 0.0)
        a_mask = torch.zeros(1, 1, 1, 8)
        a_mask[..., 2:6] = 1.0

        with patch.dict(sys.modules, {
            "comfy": types.ModuleType("comfy"),
            "comfy.ldm": types.ModuleType("comfy.ldm"),
            "comfy.ldm.minimax": types.ModuleType("comfy.ldm.minimax"),
            "comfy.ldm.minimax.model": fake_minimax,
        }):
            req = refine_request.build_request(
                video, audio, positive, torch.tensor([0.5, 0.0]), seed=7,
                video_mask=v_mask, audio_mask=a_mask,
            )
            self.assertEqual(tuple(req["mask_video"].shape), (24, 2, 4, 4))
            self.assertEqual(float(req["mask_video"].max()), 0.0)
            self.assertEqual(tuple(req["mask_audio"].shape), (32, 2, 8))
            self.assertTrue(torch.all(req["mask_audio"][..., :2] == 0.0))
            self.assertTrue(torch.all(req["mask_audio"][..., 2:6] == 1.0))
            self.assertTrue(torch.all(req["mask_audio"][..., 6:] == 0.0))

            with self.assertRaisesRegex(ValueError, "Cannot combine"):
                refine_request.build_request(
                    video, audio, positive, torch.tensor([0.5, 0.0]), seed=7,
                    audio_history_steps=2, audio_mask=a_mask,
                )

    def test_filter_audio_refine_loras(self):
        pika = SimpleNamespace(path=pathlib.Path("pika_h3_flex_ref2va_v1.safetensors"))
        turbo = SimpleNamespace(path=pathlib.Path("h3_4step_turbo.safetensors"))
        voice = SimpleNamespace(path=pathlib.Path("narrator_voice_v2.safetensors"))
        custom = SimpleNamespace(path=pathlib.Path("studio_eq.safetensors"))
        stack = (pika, turbo, voice)

        self.assertEqual(audio_refine.filter_audio_refine_loras(stack, "none"), ())
        self.assertEqual(audio_refine.filter_audio_refine_loras(stack, "drop_accel"), (voice,))
        self.assertEqual(audio_refine.filter_audio_refine_loras(stack, "keep"), stack)
        self.assertEqual(audio_refine.filter_audio_refine_loras(stack, "custom", (custom,)), (custom,))

    def test_audio_only_refmod_entries(self):
        @dataclass(frozen=True)
        class FakeEntry:
            source: object
            components: str = "all"
            audio_strength: float = 1.0

        aud_mem = FakeEntry(source=SimpleNamespace(latent=torch.zeros(1, 32, 2, 40)), components="all")
        vis_mem = FakeEntry(source=SimpleNamespace(latent=torch.zeros(1, 24, 1, 4, 4)), components="all")
        muted = FakeEntry(source=SimpleNamespace(latent=torch.zeros(1, 32, 2, 40)), components="all", audio_strength=0.0)
        vis_only = FakeEntry(source=SimpleNamespace(latent=torch.zeros(1, 32, 2, 40)), components="visual")

        out = audio_refine.audio_only_refmod_entries((aud_mem, vis_mem, muted, vis_only))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].components, "audio")

    def test_build_audio_time_mask(self):
        full = audio_refine.build_audio_time_mask(100, frames=60, start_s=0.0, end_s=0.0)
        self.assertEqual(tuple(full.shape), (1, 1, 1, 100))
        self.assertTrue(torch.all(full == 1.0))

        sub = audio_refine.build_audio_time_mask(100, frames=60, start_s=0.5, end_s=1.5)
        self.assertTrue(torch.all(sub[..., :20] == 0.0))
        self.assertTrue(torch.all(sub[..., 20:60] == 1.0))
        self.assertTrue(torch.all(sub[..., 60:] == 0.0))

        with self.assertRaises(ValueError):
            audio_refine.build_audio_time_mask(100, frames=60, start_s=1.5, end_s=1.0)

    def test_decode_h3_audio_latent_dc_remove_and_loudness_match(self):
        # Decoder returns [1, samples, 2]
        raw = torch.full((1, 16000, 2), 0.25) + 0.05 * torch.sin(torch.linspace(0, 50, 16000)).view(1, -1, 1)
        fake_vae = SimpleNamespace(decode=lambda z: raw, audio_sample_rate_output=32000)
        ref = {"waveform": 0.4 * torch.sin(torch.linspace(0, 50, 16000)).view(1, 1, -1).expand(1, 2, -1), "sample_rate": 32000}

        out = audio_refine.decode_h3_audio_latent(
            torch.zeros(1, 32, 2, 20), "avae", frames=12,
            load_vae_fn=lambda *a, **kw: fake_vae,
            trim_fn=sampler_node.trim_decoded_audio,
            reference_audio=ref, dc_remove=True, match_loudness=True,
        )
        w = out["waveform"]
        self.assertAlmostEqual(float(w.mean()), 0.0, places=4)
        self.assertLessEqual(float(w.abs().max()), 0.9901)

    def test_settings_node_chaining_and_validation(self):
        schema = audio_refine_node.TelaAudioRefineSettings.define_schema()
        self.assertEqual(schema.node_id, "MieTelaAudioRefineSettings")
        prior = {"vram_budget": "8gb"}
        out = audio_refine_node.TelaAudioRefineSettings.execute(
            enabled=True, steps=8, audio_denoise=0.45, lora_mode="drop_accel", ref_mode="audio_only",
            tuning={"tuning": "custom", "sampler": "res_multistep", "video_denoise": 0.05, "seed_offset": 3},
            options=prior,
        ).args[0]
        self.assertNotIn("audio_refine", prior)
        self.assertEqual(out["vram_budget"], "8gb")
        cfg = out["audio_refine"]
        self.assertEqual((cfg["steps"], cfg["audio_denoise"], cfg["lora_mode"]), (8, 0.45, "drop_accel"))
        self.assertEqual((cfg["sampler"], cfg["video_denoise"], cfg["seed_offset"]), ("res_multistep", 0.05, 3))

        with self.assertRaises(ValueError):
            audio_refine_node.TelaAudioRefineSettings.execute(enabled=True, steps=0)
        with self.assertRaises(ValueError):
            audio_refine_node.TelaAudioRefineSettings.execute(enabled=True, audio_denoise=0.0)
        with self.assertRaises(ValueError):
            audio_refine_node.TelaAudioRefineSettings.execute(
                enabled=True, tuning={"tuning": "custom", "audio_start_s": 2.0, "audio_end_s": 1.0},
            )

    def test_sample_h3_empty_latent_runs_audio_refine_before_face_refine(self):
        video = torch.zeros(1, 24, 2, 4, 4)
        gen_audio_lat = torch.ones(1, 32, 2, 8)
        refined_audio_lat = torch.full((1, 32, 2, 8), 2.0)
        pass1_images = torch.full((5, 64, 64, 3), 0.3)
        pass1_audio = {"waveform": torch.zeros(1, 2, 6667), "sample_rate": 32000}
        refined_audio = {"waveform": torch.ones(1, 2, 6667), "sample_rate": 32000}

        order = []

        def fake_audio_refine(*a, **kw):
            order.append("audio_refine")
            return video, refined_audio_lat, refined_audio, False

        def fake_face_refine(imgs, aud_lat, *a, **kw):
            order.append("face_refine")
            self.assertTrue(torch.equal(aud_lat, refined_audio_lat))
            return imgs

        with (
            patch.object(sampler_node, "generate_latent", return_value=({"samples": video, "generated_audio": gen_audio_lat}, pass1_audio, pass1_images)),
            patch.object(sampler_node, "apply_audio_refine", side_effect=fake_audio_refine) as ar_mock,
            patch.object(sampler_node, "run_refine_passes", side_effect=fake_face_refine),
            patch.object(sampler_node, "sampler_outputs", return_value="OK") as out_mock,
        ):
            res = sampler_node.sample_h3(
                samples={"samples": torch.zeros(1, 24, 2, 4, 4)},
                start_from="empty latent", model_type="Ref2VA", checkpoint="base",
                prompt="hello", sampler="euler", steps=4, denoise=1.0, seed=1,
                text_encoder="enc", video_vae="vvae", audio_vae="avae",
                audio_refine={"enabled": True, "steps": 6, "audio_denoise": 0.5},
                face_refine={"enabled": True},
            )
            self.assertEqual(res, "OK")
            self.assertEqual(order, ["audio_refine", "face_refine"])
            ar_mock.assert_called_once()
            # video_denoise == 0 -> pass-1 images preserved without re-decode.
            self.assertIs(out_mock.call_args.kwargs["images"], pass1_images)
            self.assertIs(out_mock.call_args.kwargs["audio_latent"], refined_audio_lat)

    def test_sample_h3_input_latent_honors_h3_audio_refine_mask(self):
        video = torch.zeros(1, 24, 2, 4, 4)
        audio = torch.ones(1, 32, 2, 8)
        v_mask = torch.zeros(1, 1, 2, 4, 4)
        a_mask = torch.ones(1, 1, 2, 8)
        samples = {"samples": _nested((video, audio)), "noise_mask": _nested((v_mask, a_mask))}
        fake_audio_vae = SimpleNamespace(decode=lambda z: torch.ones(1, 6667, 2), audio_sample_rate_output=32000)

        with (
            patch.object(sampler_node, "encode_conditions", return_value=([(torch.zeros(1, 2, 5120), {})], object())),
            patch.object(sampler_node, "refine_latent", return_value={"samples": video, "generated_audio": audio * 2.0}) as ref_mock,
            patch.object(sampler_node, "load_vae", return_value=fake_audio_vae),
            patch.object(sampler_node, "sampler_outputs", return_value="OK") as out_mock,
        ):
            res = sampler_node.sample_h3(
                samples=samples, start_from="input latent", model_type="Ref2VA", checkpoint="base",
                prompt="hello", sampler="euler", steps=4, denoise=0.5, seed=1,
                text_encoder="enc", video_vae="vvae", audio_vae="avae",
            )
            self.assertEqual(res, "OK")
            self.assertIsNotNone(ref_mock.call_args.kwargs["audio_mask"])
            self.assertTrue(torch.equal(out_mock.call_args.kwargs["audio_latent"], audio * 2.0))

    def test_standalone_tela_audio_refine_bypass_when_disabled(self):
        video = torch.zeros(1, 24, 2, 4, 4)
        audio = torch.ones(1, 32, 2, 8)
        pcm = {"waveform": torch.full((1, 2, 6667), 0.2), "sample_rate": 32000}
        model = {"checkpoint": "base", "text_encoder": "enc", "video_vae": "vvae", "audio_vae": "avae", "lora_stack": ()}
        with (
            patch.object(audio_refine_node, "make_av_latent", return_value={"samples": _nested((video, audio))}),
            patch.object(audio_refine_node, "apply_audio_refine") as ar_mock,
        ):
            out = audio_refine_node.TelaAudioRefine.execute(
                model=model, samples={"samples": _nested((video, audio))}, prompt="hi",
                options={"audio_refine": {"enabled": False}}, audio=pcm,
            )
            ar_mock.assert_not_called()
            self.assertIs(out.args[0], pcm)


if __name__ == "__main__":
    unittest.main()
