import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import spec_agent


class FakeInputStream:
	def __init__(self, frames):
		self.frames = iter(frames)
		self.read_count = 0

	def __enter__(self):
		return self

	def __exit__(self, *_):
		return False

	def read(self, frame_samples):
		self.read_count += 1
		return next(self.frames)[:frame_samples], False


class AgentAudioTests(unittest.TestCase):
	def test_model_cache_paths_are_shared_under_models(self):
		self.assertEqual(spec_agent.WHISPER_MODEL_DIR, spec_agent.spec_tool.WHISPER_MODEL_DIR)
		self.assertEqual(spec_agent.WHISPER_MODEL_DIR, spec_agent.spec_tool.WORK_DIR / "models" / "whisper")
		self.assertEqual(spec_agent.spec_tool.VOICE_MODEL.parent, spec_agent.spec_tool.WORK_DIR / "models" / "voices")

	def test_record_utterance_captures_preroll_and_stops_after_silence(self):
		frame_samples = int(spec_agent.FRAME_SEC * spec_agent.SR)
		silence = np.zeros((frame_samples, 1), dtype=np.float32)
		speech = np.ones((frame_samples, 1), dtype=np.float32)
		stream = FakeInputStream([silence, speech, speech, silence, silence])

		with patch("spec_agent.sd.InputStream", return_value=stream):
			audio = spec_agent.record_utterance(
				pre_roll_sec=spec_agent.FRAME_SEC * 2,
				silence_stop_sec=spec_agent.FRAME_SEC * 2,
				max_sec=1.0,
			)

		self.assertEqual(stream.read_count, 5)
		self.assertEqual(audio.size, frame_samples * 5)

	def test_record_utterance_returns_empty_when_no_speech_starts(self):
		frame_samples = int(spec_agent.FRAME_SEC * spec_agent.SR)
		silence = np.zeros((frame_samples, 1), dtype=np.float32)
		stream = FakeInputStream([silence, silence])

		with patch("spec_agent.sd.InputStream", return_value=stream):
			audio = spec_agent.record_utterance(
				pre_roll_sec=spec_agent.FRAME_SEC,
				max_sec=spec_agent.FRAME_SEC * 2,
			)

		self.assertEqual(stream.read_count, 2)
		self.assertEqual(audio.size, 0)

	def test_transcribe_uses_cached_model_with_audio_test_settings(self):
		model = SimpleNamespace(
			transcribe=Mock(
				return_value=(iter([SimpleNamespace(text="hello there")]), None)
			)
		)
		with (
			patch.object(spec_agent, "trim_edge_silence", side_effect=lambda audio: audio),
			patch.object(spec_agent, "load_whisper_model", return_value=model),
		):
			text = spec_agent.transcribe(np.ones(100, dtype=np.float32))

		self.assertEqual(text, "hello there")
		options = model.transcribe.call_args.kwargs
		self.assertEqual(options["beam_size"], 1)
		self.assertFalse(options["condition_on_previous_text"])
		self.assertTrue(options["without_timestamps"])
		self.assertFalse(options["vad_filter"])


if __name__ == "__main__":
	unittest.main()
