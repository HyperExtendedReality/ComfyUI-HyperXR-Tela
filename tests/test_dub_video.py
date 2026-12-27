"""Tela Dub Video: what Tela is asked to do, and which picture and sound end up in the result."""
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module
from test_rotated_video import TURNED, ComfyVideo, RotatedClipCase, read_stored, write_clip

import av

backend = load_plugin_module("backend")
dub = load_plugin_module("dub_node")
refvsr = load_plugin_module("refvsr_node")
v2 = load_plugin_module("sampler_v2")
from comfy_api.latest import InputImpl

MODEL = dict(checkpoint="h3.safetensors", text_encoder="qwen.safetensors", video_vae="video.safetensors",
             audio_vae="audio.safetensors")
AUDIO = {"waveform": torch.arange(6, dtype=torch.float32).reshape(1, 2, 3), "sample_rate": 32000}
read_sound = dub.read_sound


def packets(path, kind):
    with av.open(str(path)) as clip:
        return [bytes(packet) for packet in clip.demux(getattr(clip.streams, kind)[0]) if packet.size]


def starts(path):
    """When the picture and the sound of a file begin, in seconds."""
    with av.open(str(path)) as clip:
        return [float((stream.start_time or 0) * stream.time_base) for stream in (clip.streams.video[0], clip.streams.audio[0])]


class DubCase(RotatedClipCase):
    read_sound = staticmethod(lambda path: AUDIO)

    def setUp(self):
        super().setUp()
        self.work.rmdir()  # The node makes its own folder for inputs.
        self.runs = []

    def tela(self, task, args, name, **options):
        """Stands in for run_cli(). Reads the text files that the node deletes after the run."""
        args = [(task / arg[1:]).read_text(encoding="utf-8") if arg.startswith("@") else arg for arg in args]
        self.runs.append(SimpleNamespace(args=args, name=name, options=options))
        return task / name

    def dub(self, video, *, tela=None, features=("dub",), prompt="Rain on a tin roof", seed=42, model=MODEL, **inputs):
        with (patch.object(InputImpl, "VideoFromFile", ComfyVideo),
              patch.object(dub, "allocate_comfy_task_directory", return_value=self.root),
              patch.object(dub, "find_executable", return_value=Path("tela")),
              patch.object(dub, "executable_features", return_value=features),
              patch.object(dub, "run_cli", side_effect=tela or self.tela),
              patch.object(dub, "read_sound", self.read_sound)):
            return dub.TelaDubVideo.execute(model, video, prompt, seed, **inputs).args

    def command(self, *args, **inputs):
        """The options for Tela behind the paths of the weights."""
        self.dub(*args, **inputs)
        command = self.runs[-1].args
        return command[command.index("--dub"):]


class CommandTests(DubCase):
    def setUp(self):
        super().setUp()
        self.clip = write_clip(self.root / "clip.mp4")

    def test_schema(self):
        inputs = {item.id: item for item in dub.TelaDubVideo.define_schema().inputs}
        self.assertEqual(list(inputs), ["model", "video", "prompt", "seed", "steps", "sampler", "megapixels", "frames",
                                        "reference_audio", "options"])
        self.assertEqual([name for name, item in inputs.items() if item.get("optional")], ["reference_audio", "options"])
        self.assertEqual([name for name, item in inputs.items() if item.get("advanced")], ["frames"])
        self.assertEqual([item.io_type for item in dub.TelaDubVideo.define_schema().outputs], ["VIDEO", "AUDIO"])

    def test_defaults_are_left_to_tela(self):
        video, audio = self.dub(ComfyVideo(self.clip))
        (run,) = self.runs
        self.assertEqual(run.args, [
            "--checkpoint", str(Path("h3.safetensors").resolve()), "--text-encoder", str(Path("qwen.safetensors").resolve()),
            "--video-vae", str(Path("video.safetensors").resolve()),
            "--video-vae-decode", str(Path("video.safetensors").resolve()),
            "--audio-vae", str(Path("audio.safetensors").resolve()),
            "--dub", str(self.clip), "--prompt", "Rain on a tin roof", "--seed", "42", "--vram-budget", "auto",
            "--lora", "none", "--size", "0.5mp"])
        self.assertEqual((run.name, run.options), ("dub.mp4", dict(vram_budget="auto", keep_comfy_models=False)))
        self.assertEqual(video.path, self.root / "dub.mp4")
        self.assertIs(audio, AUDIO)
        self.assertEqual([path.name for path in self.root.iterdir()], ["clip.mp4"])

    def test_inputs_reach_tela(self):
        model = {**MODEL, "plato_key": "small.safetensors", "lora_stack": (backend.LoRA(Path("turbo.safetensors"), 1.0, "fold"),)}
        sound = {"waveform": torch.zeros(1, 1, 1600), "sample_rate": 16000}
        command = self.command(ComfyVideo(self.clip), model=model, steps=8, sampler="euler", megapixels=0.25, frames=39,
                               reference_audio=sound)
        reference = command.pop(command.index("--ref") + 1)
        self.assertRegex(reference, r"inputs-\w+[\\/]reference\.wav$")
        self.assertEqual(command[8:], ["--plato-key", str(Path("small.safetensors").resolve()),
                                       "--lora", "none", "--lora", "turbo.safetensors:1:fold",
                                       "--steps", "8", "--sampler", "euler", "--size", "0.25mp", "--frames", "39", "--ref"])
        self.assertNotIn("--size", self.command(ComfyVideo(self.clip), megapixels=0))

    def test_connected_settings(self):
        guidance = v2.TelaGuidanceSettings.execute(cfg=4.0, guidance="linear", negative_prompt="music").args[0]
        command = self.command(ComfyVideo(self.clip), options={**guidance, "vram_budget": "8gb", "keep_comfy_models": True,
                                                              "attention_mode": "dense"})
        self.assertEqual(command[6:], ["--vram-budget", "8gb", "--lora", "none", "--size", "0.5mp", "--cfg", "4.0",
                                       "--prompt-neg", "music", "--spark", "off"])
        self.assertEqual(self.runs[-1].options, dict(vram_budget="8gb", keep_comfy_models=True))
        self.assertEqual(self.command(ComfyVideo(self.clip), frames=56, options={"force_single_pass": True})[-2:],
                         ["--window-frames", "56"])
        with self.assertRaisesRegex(ValueError, "Set Frames to use Force Single Pass"):
            self.dub(ComfyVideo(self.clip), options={"force_single_pass": True})

    def test_video_encoding_options_are_forwarded_to_tela(self):
        for codec, preset in (("auto", None), ("libx264", "fast"), ("h264_nvenc", "p4")):
            with self.subTest(codec=codec):
                settings = refvsr.TelaVideoEncodingOptions.execute({"codec": codec, "preset": preset}).args[0]
                command = self.command(ComfyVideo(self.clip), options=settings)
                self.assertEqual(command[command.index("--video-codec") + 1], codec)
                if preset is None:
                    self.assertNotIn("--video-preset", command)
                else:
                    self.assertEqual(command[command.index("--video-preset") + 1], preset)

    def test_runtime_without_dub_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"Tela v0\.5\.22 or newer.*Update Tela"):
            self.dub(ComfyVideo(self.clip), features=())
        self.assertFalse(self.runs)

    def test_result_keeps_the_container(self):
        for name, result in (("a.MP4", "dub.mp4"), ("a.m4v", "dub.mp4"), ("a.mov", "dub.mov"), ("a.webm", "dub.webm"),
                             ("a.mkv", "dub.mkv"), ("a.avi", "dub.mkv")):
            with self.subTest(name), patch.object(dub, "upright_clip", side_effect=lambda source, work: source):
                clip = self.root / name
                clip.write_bytes(b"clip")
                self.dub(ComfyVideo(clip))
                self.assertEqual(self.runs[-1].name, result)

    def test_edited_clip_is_written_by_comfyui(self):
        class Trimmed(ComfyVideo):
            def get_active_trim_window(self):
                return 1, 2

        class Memory(ComfyVideo):
            def get_stream_source(self):
                return BytesIO(b"clip")

        class Components:  # Not a file at all.
            save_to = ComfyVideo.save_to

        for kind in (Trimmed, Memory, Components):
            with self.subTest(kind.__name__), patch.object(kind, "save_to", autospec=True, side_effect=ComfyVideo.save_to) as save:
                video = kind() if kind is Components else kind(self.clip)
                video.path = self.clip
                command = self.command(video)
                self.assertRegex(command[1], r"inputs-\w+[\\/]source\.mp4$")
                self.assertEqual(save.call_args.kwargs, dict(format="mp4", codec="auto"))
                self.assertEqual(self.runs[-1].name, "dub.mp4")


@unittest.skipUnless(shutil.which("ffmpeg"), "Requires FFmpeg")
class TurnedClipTests(DubCase):
    """Tela must see the clip upright, and the result must still hold the picture of the original file."""

    @staticmethod
    def read_sound(path):
        # The FFmpeg inside older PyAV versions also decodes what fills up the last AAC frame.
        load = SimpleNamespace(load=lambda path: (torch.zeros(2, 7168), 32000))
        with patch.dict("sys.modules", {"comfy_extras.nodes_audio": load}):
            return read_sound(path)

    def tela(self, task, args, name, **options):
        """Copies the picture of the clip next to new sound, like remux_video_with_audio() in Tela's media.cpp."""
        super().tela(task, args, name, **options)
        clip = args[args.index("--dub") + 1]
        self.seen = read_stored(clip)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-f", "lavfi", "-i", "sine=sample_rate=32000:duration=0.2",
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-metadata", "comment=settings",
                        str(task / name)], check=True)
        self.sound = packets(task / name, "audio")
        return task / name

    def test_result_has_the_original_picture_and_its_tag(self):
        for name, (matrix, shown) in TURNED.items():
            for suffix in (".mp4", ".mov"):
                with self.subTest(name, suffix=suffix):
                    clip = write_clip(self.root / f"phone{suffix}", matrix)
                    video, audio = self.dub(ComfyVideo(clip))
                    result = video.path
                    self.assertEqual(self.seen[1], {0})
                    self.assert_shows(self.seen[0], shown)
                    self.assertEqual(result.name, "dub" + suffix)
                    self.assertEqual(packets(result, "video"), packets(clip, "video"))
                    self.assertEqual(read_stored(result)[1], read_stored(clip)[1])
                    self.assertEqual(packets(result, "audio"), self.sound)
                    self.assertEqual((audio["waveform"].shape, audio["sample_rate"]), ((1, 2, 6400), 32000))
                    with av.open(str(result)) as container:
                        self.assertEqual(container.metadata["comment"], "settings")
                    self.assertEqual({path.name for path in self.root.iterdir()}, {clip.name, result.name, "dub.log"})
                    for path in self.root.iterdir():
                        path.unlink()

    def test_turned_clip_from_memory(self):
        class Memory(ComfyVideo):
            def get_stream_source(self):
                return BytesIO(self.path.read_bytes())

        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0))
        result = self.dub(Memory(clip))[0].path
        self.assert_shows(self.seen[0], "CADB")
        self.assertEqual((packets(result, "video"), read_stored(result)[1]), (packets(clip, "video"), read_stored(clip)[1]))

    def test_sound_starts_with_the_first_picture(self):
        # Cutting a clip without encoding it can leave a picture that starts later than the file.
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0), starts=range(24, 48, 4))
        self.assertAlmostEqual(starts(clip)[0], 0.2, delta=0.001)
        picture, sound = starts(self.dub(ComfyVideo(clip))[0].path)
        self.assertAlmostEqual(picture, 0.2, delta=0.001)
        self.assertAlmostEqual(sound, picture, delta=0.033)  # One AAC frame, which players skip.

    def test_failure_leaves_no_video_behind(self):
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0))

        def stop(command, output, *_args, **_options):
            output.write_bytes(b"half a file")
            raise InterruptedError

        with patch.object(dub, "run_output_process", side_effect=stop), self.assertRaises(InterruptedError):
            self.dub(ComfyVideo(clip))
        self.assertEqual([path.name for path in self.root.iterdir()], ["phone.mp4"])

    def test_webm_becomes_matroska(self):
        clip = write_clip(self.root / "phone.mp4", (0, 1, -1, 0)).rename(self.root / "phone.webm")
        self.assertEqual(self.dub(ComfyVideo(clip))[0].path.name, "dub.mkv")


if __name__ == "__main__":
    unittest.main()
