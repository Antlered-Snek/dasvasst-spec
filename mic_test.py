import re
import math
from collections import deque
from pathlib import Path
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Configs (matched to your voice listener)
CALLOUT = "computer"
WHISPER_MODEL = "small"
SR = 16000
CHUNK_SEC = 6.0
RMS_THRESHOLD = 0.015
PRE_ROLL_SEC = 1.5
FRAME_SEC = 0.2          # 200 ms polling frames
SILENCE_STOP_SEC = 0.5   # Stop after this much trailing silence
MAX_UTTERANCE_SEC = 15.0 # Hard cap so background hum never records forever
VAD_FILTER = False       # The streaming recorder already detects speech and trims silence.
WHISPER_MODEL_DIR = Path(__file__).resolve().parent / "models" / "whisper"
whisper: WhisperModel | None = None


def rms_level(audio: np.ndarray) -> float:
	"""Compute RMS energy without allocating a temporary squared-audio array."""
	if audio.size == 0:
		return 0.0
	return float(np.sqrt(np.dot(audio, audio) / audio.size))


def record_utterance(
	threshold: float = RMS_THRESHOLD,
	pre_roll_sec: float = PRE_ROLL_SEC,
	silence_stop_sec: float = SILENCE_STOP_SEC,
	max_sec: float = MAX_UTTERANCE_SEC,
) -> np.ndarray:
	"""Wait for speech onset, keep a pre-roll buffer, and stop after trailing silence."""
	frame_samples = int(FRAME_SEC * SR)
	pre_roll_frames = max(1, int(pre_roll_sec / FRAME_SEC))
	stop_frames = max(1, math.ceil(silence_stop_sec / FRAME_SEC))
	max_frames = max(1, math.ceil(max_sec / FRAME_SEC))

	ring: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
	captured: list[np.ndarray] = []
	speaking = False
	silent_streak = 0
	frames_before_speech = 0

	with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=frame_samples) as stream:
		while True:
			if not speaking and frames_before_speech >= max_frames:
				break
			frame, _ = stream.read(frame_samples)
			mono = frame.reshape(-1)
			rms = rms_level(mono)

			if not speaking:
				ring.append(mono)
				frames_before_speech += 1
				if rms >= threshold:
					speaking = True
					captured.extend(ring)
					ring.clear()
					silent_streak = 0
			else:
				captured.append(mono)
				if rms < threshold:
					silent_streak += 1
					if silent_streak >= stop_frames:
						break
				else:
					silent_streak = 0

				if len(captured) >= max_frames:
					break

	return np.concatenate(captured) if captured else np.empty(0, dtype=np.float32)

def trim_edge_silence(audio: np.ndarray, threshold: float = RMS_THRESHOLD) -> np.ndarray:
	"""Trim only leading and trailing low-energy frames so mid-sentence pauses stay intact."""
	frame_len = int(FRAME_SEC * SR)
	if len(audio) < frame_len:
		return audio

	n_frames = len(audio) // frame_len
	frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
	frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
	active_indices = np.flatnonzero(frame_rms >= threshold)
	if active_indices.size == 0:
		return audio

	start_idx = max(0, int(active_indices[0]) - 1)
	end_idx = min(n_frames, int(active_indices[-1]) + 2)
	return audio[start_idx * frame_len : end_idx * frame_len]


def load_whisper_model() -> WhisperModel:
	"""Load the model once so later utterances avoid model initialization latency."""
	global whisper
	if whisper is None:
		WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
		whisper = WhisperModel(
			WHISPER_MODEL,
			device="cuda",
			compute_type="int8_float16",
			download_root=str(WHISPER_MODEL_DIR),
		)
	return whisper


def transcribe(audio: np.ndarray) -> str:
	if audio.size == 0:
		return ""
	cleaned = trim_edge_silence(audio)
	segments, _ = load_whisper_model().transcribe(
		cleaned,
		beam_size=1,
		language="en",
		condition_on_previous_text=False,
		without_timestamps=True,
		vad_filter=VAD_FILTER,
	)
	return " ".join(s.text.strip() for s in segments).strip()


def main():
	default_in = sd.query_devices(kind="input")
	print(f"[MIC] Using input device: {default_in['name']} ({SR} Hz)")
	print(f"[CONFIG] RMS_THRESHOLD={RMS_THRESHOLD} | SILENCE_STOP_SEC={SILENCE_STOP_SEC} | CALLOUT='{CALLOUT}'")
	print(f"[INIT] Loading Whisper '{WHISPER_MODEL}' model...")
	load_whisper_model()
	print("[READY] Speak into your mic (Ctrl+C to stop)...\n")

	utterance_idx = 0
	try:
		while True:
			audio = record_utterance()
			if audio.size == 0:
				print("[MIC] No speech detected before the recording limit.")
				continue
			rms = rms_level(audio)
			peak = float(np.max(np.abs(audio)))

			heard = transcribe(audio)
			if not heard:
				print(f"[UTT {utterance_idx:03d}] CAPTURED (rms={rms:.4f}, peak={peak:.4f}) -> <no speech decoded>")
				utterance_idx += 1
				continue

			match = re.search(rf"\b{re.escape(CALLOUT)}\b[,:\s]*(.*)", heard, flags=re.IGNORECASE)
			if match:
				cmd = match.group(1).strip()
				print(f"[UTT {utterance_idx:03d}] MATCHED CALLOUT (rms={rms:.4f}) | RAW: '{heard}' | CMD: '{cmd}'")
			else:
				print(f"[UTT {utterance_idx:03d}] HEARD (rms={rms:.4f}) | RAW: '{heard}'")

			utterance_idx += 1

	except KeyboardInterrupt:
		sd.stop()
		print("\n[EXIT] Mic test stopped.")


if __name__ == "__main__":
	main()