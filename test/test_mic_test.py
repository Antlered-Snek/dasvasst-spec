import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import mic_test


class AudioProcessingTests(unittest.TestCase):
	def test_model_cache_is_under_workspace_models(self):
		expected = Path(mic_test.__file__).resolve().parent / "models" / "whisper"
		self.assertEqual(mic_test.WHISPER_MODEL_DIR, expected)

	def test_rms_level_handles_empty_and_constant_audio(self):
		self.assertEqual(mic_test.rms_level(np.empty(0, dtype=np.float32)), 0.0)
		self.assertAlmostEqual(mic_test.rms_level(np.full(100, 0.5, dtype=np.float32)), 0.5)

	def test_trim_edge_silence_keeps_one_frame_of_context(self):
		frame_len = int(mic_test.FRAME_SEC * mic_test.SR)
		audio = np.concatenate((
			np.zeros(frame_len * 2, dtype=np.float32),
			np.ones(frame_len * 3, dtype=np.float32),
			np.zeros(frame_len * 2, dtype=np.float32),
		))

		trimmed = mic_test.trim_edge_silence(audio, threshold=0.1)

		self.assertEqual(len(trimmed), frame_len * 5)
		self.assertTrue(np.all(trimmed[:frame_len] == 0))
		self.assertTrue(np.all(trimmed[-frame_len:] == 0))

	def test_recording_times_out_when_speech_never_starts(self):
		class SilentStream:
			read_calls = 0

			def __enter__(self):
				return self

			def __exit__(self, *_):
				return False

			def read(self, frame_samples):
				self.read_calls += 1
				return np.zeros((frame_samples, 1), dtype=np.float32), False

		stream = SilentStream()
		with patch("mic_test.sd.InputStream", return_value=stream):
			audio = mic_test.record_utterance(
				pre_roll_sec=mic_test.FRAME_SEC,
				max_sec=mic_test.FRAME_SEC * 2,
			)

		self.assertEqual(audio.size, 0)
		self.assertEqual(stream.read_calls, 2)

	def test_transcription_skips_whisper_for_empty_audio(self):
		with patch.object(mic_test, "load_whisper_model") as load_model:
			result = mic_test.transcribe(np.empty(0, dtype=np.float32))

		self.assertEqual(result, "")
		load_model.assert_not_called()

	def test_transcription_uses_fast_options_for_independent_utterances(self):
		model = SimpleNamespace(
			transcribe=Mock(
				return_value=(iter([SimpleNamespace(text="recognized words")]), None)
			)
		)
		with (
			patch.object(mic_test, "trim_edge_silence", side_effect=lambda audio: audio),
			patch.object(mic_test, "load_whisper_model", return_value=model),
		):
			result = mic_test.transcribe(np.ones(100, dtype=np.float32))

		self.assertEqual(result, "recognized words")
		options = model.transcribe.call_args.kwargs
		self.assertEqual(options["beam_size"], 1)
		self.assertFalse(options["condition_on_previous_text"])
		self.assertTrue(options["without_timestamps"])
		self.assertFalse(options["vad_filter"])


if __name__ == "__main__":
	unittest.main()
