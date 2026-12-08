import json
import math
import os
import re
from collections import deque
from pathlib import Path
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import ollama
from yaspin import yaspin
from yaspin.spinners import Spinners

import spec_tool

# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"


# Configs
CALLOUT = "computer"  # Say this before your command.
LLM_MODEL = spec_tool.LLM_MODEL
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "int8_float16"
WHISPER_MODEL_DIR = spec_tool.WHISPER_MODEL_DIR
SR = 16000
FOLLOWUP_CHUNK_SEC = 6.0
CONFIRMATION_CHUNK_SEC = 5.0
CLARIFICATION_CHUNK_SEC = 5.0
CONFIRM_ACTIONS = True  # Set False to skip the spoken yes/no confirmation.
SPEAK_RESPONSES = True  # Set False for on-screen responses only.
MIN_INTENT_CONFIDENCE = 0.75
MAX_CONFIRMATION_ATTEMPTS = 2
MAX_CLARIFICATION_TURNS = 2
PRE_ROLL_SEC = 1.5
VAD_FRAME_SAMPLES = 512
FRAME_SEC = VAD_FRAME_SAMPLES / SR
VAD_SPEECH_THRESHOLD = 0.5
VAD_SILENCE_THRESHOLD = 0.35
SILENCE_STOP_SEC = 0.5
VAD_SPEECH_PAD_SEC = 0.2
MAX_UTTERANCE_SEC = 15.0
VAD_FILTER = False  # The streaming recorder already detects speech and trims silence.
whisper: WhisperModel | None = None


# Classes
class StreamingSileroVAD:
	"""Run the bundled Silero ONNX model while preserving its recurrent state."""

	def __init__(self):
		from faster_whisper.vad import get_vad_model

		self.session = get_vad_model().session
		self.hidden = np.zeros((1, 1, 128), dtype=np.float32)
		self.cell = np.zeros((1, 1, 128), dtype=np.float32)
		self.context = np.zeros((1, 64), dtype=np.float32)

	def speech_probability(self, frame: np.ndarray) -> float:
		model_input = np.concatenate((self.context, frame.reshape(1, -1)), axis=1)
		probabilities, self.hidden, self.cell = self.session.run(
			None,
			{
				"input": model_input,
				"h": self.hidden,
				"c": self.cell,
			},
		)
		self.context = frame[-64:].reshape(1, -1)
		return float(np.asarray(probabilities).item())


# Functions and Processes
@yaspin(spinner=Spinners.dots, text="Recording...", timer=True)
def record_utterance(
	pre_roll_sec: float = PRE_ROLL_SEC,
	silence_stop_sec: float = SILENCE_STOP_SEC,
	max_sec: float = MAX_UTTERANCE_SEC,
) -> np.ndarray:
	"""Wait for speech onset, retain a short pre-roll, and stop after trailing silence."""
	frame_samples = VAD_FRAME_SAMPLES
	pre_roll_frames = max(1, math.ceil(pre_roll_sec / FRAME_SEC))
	stop_frames = max(1, math.ceil(silence_stop_sec / FRAME_SEC))
	max_frames = max(1, math.ceil(max_sec / FRAME_SEC))

	ring: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
	captured: list[np.ndarray] = []
	speaking = False
	silent_streak = 0
	frames_before_speech = 0
	vad = StreamingSileroVAD()

	with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=frame_samples) as stream:
		while True:
			if not speaking and frames_before_speech >= max_frames:
				break
			frame, _ = stream.read(frame_samples)
			mono = frame.reshape(-1)
			speech_probability = vad.speech_probability(mono)

			if not speaking:
				ring.append(mono)
				frames_before_speech += 1
				if speech_probability >= VAD_SPEECH_THRESHOLD:
					# print(f"{YELLOW}[REC] Speech detected, recording...{RESET}", flush=True)
					speaking = True
					captured.extend(ring)
					ring.clear()
			else:
				captured.append(mono)
				if speech_probability < VAD_SILENCE_THRESHOLD:
					silent_streak += 1
					if silent_streak >= stop_frames:
						# print(f"{YELLOW}[REC] Silence detected, finished utterance.{RESET}", flush=True)
						break
				else:
					silent_streak = 0

				if len(captured) >= max_frames:
					break

	return np.concatenate(captured) if captured else np.empty(0, dtype=np.float32)


def trim_edge_silence(audio: np.ndarray) -> np.ndarray:
	"""Trim leading and trailing silence using Silero probabilities, preserving interior pauses."""
	if len(audio) < VAD_FRAME_SAMPLES:
		return audio

	vad = StreamingSileroVAD()
	active_indices = []
	for start in range(0, len(audio), VAD_FRAME_SAMPLES):
		frame = audio[start : start + VAD_FRAME_SAMPLES]
		if frame.size < VAD_FRAME_SAMPLES:
			frame = np.pad(frame, (0, VAD_FRAME_SAMPLES - frame.size))
		if vad.speech_probability(frame) >= VAD_SPEECH_THRESHOLD:
			active_indices.append(start // VAD_FRAME_SAMPLES)

	if not active_indices:
		return audio

	pad_samples = int(VAD_SPEECH_PAD_SEC * SR)
	start_idx = max(0, active_indices[0] * VAD_FRAME_SAMPLES - pad_samples)
	end_idx = min(
		len(audio),
		(active_indices[-1] + 1) * VAD_FRAME_SAMPLES + pad_samples,
	)
	return audio[start_idx:end_idx]


def load_whisper_model() -> WhisperModel:
	"""Load the model once so later utterances avoid model initialization latency."""
	global whisper
	if whisper is None:
		# Keep the speech model cache in the project working directory.
		WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
		whisper = WhisperModel(
			WHISPER_MODEL,
			device=WHISPER_DEVICE,
			compute_type=WHISPER_COMPUTE_TYPE,
			download_root=str(WHISPER_MODEL_DIR),
		)
	return whisper

@yaspin(spinner=Spinners.dots, text="Transcribing Audio...", timer=True)
def transcribe(audio: np.ndarray) -> str:
	"""Turns an array of words into a string"""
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
	# print(f"{YELLOW}[WHISPER] Transcribing ({cleaned.size / SR:.1f}s)...{RESET}", flush=True)
	transcript = " ".join(s.text.strip() for s in list(segments)).strip()
	print(f"\n{GREEN}[HEARD]{RESET} {transcript!r}", flush=True)
	return transcript


def list_specs(folder: str | None = None) -> list[str]:
	folder = folder or str(spec_tool.OUT_DIR)
	if not os.path.isdir(folder):
		return []
	return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".md")]


def list_inputs() -> list[str]:
	"""List supported files in the workspace inbox for voice-command ingestion."""
	return [
		str(spec_tool.INPUT_DIR / name)
		for name in sorted(os.listdir(spec_tool.INPUT_DIR))
		if (spec_tool.INPUT_DIR / name).is_file()
		and (spec_tool.INPUT_DIR / name).suffix.lower() in spec_tool.SUPPORTED_EXTENSIONS
	]

@yaspin(spinner=Spinners.dots, text="Processing Command...", timer=True)
def route_command(
	utterance: str,
	available_specs: list[str],
	available_inputs: list[str],
	conversation_context: list[dict[str, str]] | None = None,
) -> dict:
	"""Map a natural-language request to a safe action or a clarifying question."""
	def clarify(message: str | None = None) -> dict:
		return {
			"action": f"clarify",
			"message": message or "I didn't understand that. Would you like to process a file or ask about a datasheet?",
		}

	if not utterance.strip():
		return clarify("I didn't hear a request. What would you like me to do?")

	# Edit System Prompt for command recognition HERE
	system_prompt = (
		"You understand natural spoken requests as a local datasheet assistant. Infer what the "
		"user means from ordinary conversational language, not just fixed commands. Common intents "
		"include processing/reading/summarizing a file and asking a question about a "
		"processed datasheet. If the intent, file, or datasheet is ambiguous or missing, ask one "
		"short clarifying question; do not guess and never force an action.\n"
		# Archived clipboard-enabled prompt text:
		# "include processing/reading/summarizing a file or clipboard, and asking a question about a "
		"When conversation_context is present, use it to resolve the user's latest clarification "
		"against the original request and the available files.\n"
		"Return ONLY valid JSON in exactly one of these forms:\n"
		'{"action":"ingest_file","path":"<exact path from available_inputs>","confidence":0.0-1.0}\n'
		# Archived clipboard action schema:
		# '{"action":"ingest_clipboard","confidence":0.0-1.0}\n'
		'{"action":"ask_spec","md_file":"<exact path from available_specs>","question":"<question>","confidence":0.0-1.0}\n'
		'{"action":"clarify","message":"<short natural question>","confidence":0.0-1.0}\n'
		"Only use an exact path from available_inputs for ingest_file. "
		"Only use an exact path from available_specs for ask_spec. "
		f"Use clarify when confidence is below {MIN_INTENT_CONFIDENCE}, when a request could mean multiple actions, "
		"when more than one file/spec could match, or when the required item is unavailable. "
		"Never treat a statement or background conversation as permission to act."
	)
	user_payload = json.dumps({
		"utterance": utterance,
		"available_specs": available_specs,
		"available_inputs": available_inputs,
		"conversation_context": conversation_context or [],
	})
	response = ollama.chat(
		model=LLM_MODEL,
		format="json",
		messages=[
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": user_payload},
		],
	)
	try:
		plan = json.loads(response["message"]["content"])
	except (KeyError, TypeError, json.JSONDecodeError):
		return clarify()
	if not isinstance(plan, dict):
		return clarify()


	# Processing LLM Answer
	action = plan.get("action")
	if action == "clarify":
		message = plan.get("message")
		return clarify(message.strip() if isinstance(message, str) and message.strip() else None)
	confidence = plan.get("confidence")
	if (
		not isinstance(confidence, (int, float))
		or isinstance(confidence, bool)
		or not math.isfinite(confidence)
		or not 0 <= confidence <= 1
		or confidence < MIN_INTENT_CONFIDENCE
	):
		return clarify()
	if action == "ingest_file":
		if plan.get("path") not in available_inputs:
			return clarify("Which file in the inputs folder should I process?")
	# elif action == "ingest_clipboard":
	# 	pass
	elif action == "ask_spec":
		if plan.get("md_file") not in available_specs:
			return clarify("Which processed datasheet should I use?")
		if not isinstance(plan.get("question"), str) or not plan["question"].strip():
			return clarify("What would you like to know about that datasheet?")
	else:
		return clarify()
	return plan

def clarify_command(utterance: str, available_specs: list[str], available_inputs: list[str]) -> dict:
	"""Ask and listen for brief follow-ups instead of requiring the wake phrase again."""
	context: list[dict[str, str]] = []
	plan = route_command(utterance, available_specs, available_inputs)
	
	for _ in range(MAX_CLARIFICATION_TURNS):
		if plan.get("action") != "clarify":
			return plan
		question = plan.get("message", "Could you clarify what you would like me to do?")
		communicate(question)
		reply = transcribe(record_utterance(max_sec=CLARIFICATION_CHUNK_SEC))
		if not reply.strip():
			communicate("I didn't hear a reply, so I won't take any action.")
			return {"action": "clarify", "message": question}
		context.append({"assistant": question, "user": reply})
		plan = route_command(utterance, available_specs, available_inputs, context)
	if plan.get("action") == "clarify":
		communicate(plan.get("message", "I still don't have enough information, so I won't take any action."))
	return plan


def communicate(message: str) -> None:
	"""Show and, when enabled, speak a short interaction response."""
	# Print it out
	print(f"{CYAN}[AGENT]{RESET} {message}")
	if SPEAK_RESPONSES:
		try:
			# Clean up styling (ANSI color codes)
			ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
			message = ANSI_ESCAPE.sub("", message)

			# TTS
			spec_tool.speak_answer(message)
		except Exception as exc:
			print(f"{RED}[SPEECH ERROR] {type(exc).__name__}: {exc}{RESET}")


def confirmation_prompt(plan: dict) -> str:
	"""Describe the intended effect in plain language before asking permission."""
	action = plan.get("action")
	if action == "ingest_file":
		item = os.path.basename(plan["path"])
		return f"I heard you ask me to process {CYAN}{item}{RESET}. {YELLOW}Should I go ahead?{RESET}"
	# if action == "ingest_clipboard":
	# 	return f"I heard you ask me to process the {CYAN}clipboard{RESET}. {YELLOW}Should I go ahead?{RESET}"
	if action == "ask_spec":
		item = os.path.basename(plan["md_file"])
		question = plan["question"].strip()
		if len(question) > 80:
			question = question[:77].rsplit(" ", 1)[0] + "..."
		return f"I heard your question about {CYAN}{Path(item).stem}:{BLUE} {question}{RESET}. {YELLOW}Should I answer it?{RESET}"
	return "Should I go ahead with that?"


def parse_confirmation(utterance: str) -> bool | None:
	"""Return True/False for clear yes/no speech, or None when it remains ambiguous."""
	text = re.sub(r"[^\w\s']", " ", utterance.lower())
	text = " ".join(text.split())
	if re.search(r"\b(no|nope|nah|cancel|stop|don't|dont|do not|not now)\b", text):
		return False
	if re.search(r"\b(yes|yeah|yep|sure|okay|ok|go ahead|do it|confirm)\b", text):
		return True
	return None


def confirm_plan(plan: dict) -> bool:
	"""Require a clear spoken yes before executing an action when confirmation is enabled."""
	if not CONFIRM_ACTIONS:
		return True

	communicate(confirmation_prompt(plan))
	for attempt in range(MAX_CONFIRMATION_ATTEMPTS):
		response = transcribe(record_utterance(max_sec=CONFIRMATION_CHUNK_SEC))
		confirmed = parse_confirmation(response)
		if confirmed is True:
			return True
		if confirmed is False:
			communicate("Okay, I won't do that.")
			return False
		if attempt + 1 < MAX_CONFIRMATION_ATTEMPTS:
			communicate("I didn't catch a clear yes or no. Please say yes or no.")
	communicate("I didn't get a clear confirmation, so I won't take any action.")
	return False


def run_plan(plan: dict):
	"""Runs the plan after several steps of clarification"""
	# Getting the action/command that's called
	act = plan.get("action")

	# Ingesting a file to generate a .md
	if act == "ingest_file" and plan.get("path"):
		if os.path.realpath(plan["path"]) not in {os.path.realpath(path) for path in list_inputs()}:
			raise ValueError("The requested input is not in the workspace inputs folder.")
		name, raw = spec_tool.extract_source(plan["path"], from_clipboard=False)
		out = spec_tool.build_and_audit_md(name, raw)
		communicate(f"Done. The summary for {Path(out).stem} is saved in the specs_md folder.")

	# Archived clipboard ingestion path:
	# elif act == "ingest_clipboard":
	# 	name, raw = spec_tool.extract_source(None, from_clipboard=True)
	# 	out = spec_tool.build_and_audit_md(name, raw)
	# 	communicate(f"Done. The summary for {Path(out).stem} is saved in the specs_md folder.")

	# Reading a .md to answer a User's question
	elif act == "ask_spec" and plan.get("md_file") and plan.get("question"):
		if os.path.realpath(plan["md_file"]) not in {
			os.path.realpath(path) for path in list_specs(str(spec_tool.OUT_DIR))
		}:
			raise ValueError("The requested spec sheet is not in the workspace specs_md folder.")
		spec_tool.answer_from_md(
			plan["md_file"],
			plan["question"],
			speak=SPEAK_RESPONSES,
		)

	# Asking for clarification
	elif act == "clarify":
		communicate(plan.get("message", "Could you say whether you want to process a file or ask a question?"))
	
	# Programmer somehow fed unknown commands
	else:
		raise ValueError("The command router returned an unsupported or incomplete action.")


# Main
def main():
	# Initializing the models
	print(f"{BLUE}[INIT] Loading Whisper '{WHISPER_MODEL}' model...{RESET}")
	load_whisper_model()
	print(f"{YELLOW}[LISTENING] Say '{CALLOUT} ...' (Ctrl+C to stop){RESET}")
	try:
		while True:
			# Wait for and record Audio input
			audio = record_utterance()
			if audio.size == 0:
				continue
			
			# If audio input exists, transcribe
			heard = transcribe(audio)
			if not heard:
				continue

			# Match to find the CALLOUT 
			match = re.search(rf"\b{re.escape(CALLOUT)}\b[,:\s]*(.*)", heard, flags=re.IGNORECASE)
			if not match:
				print(f"{MAGENTA}[SKIP] Callout {CALLOUT!r} not found in transcript.{RESET}", flush=True)
				continue
			command_text = match.group(1).strip()

			# Fallback for when command is not heard properly
			if len(command_text.split()) < 2:
				print(f"{BLUE}[CALLOUT DETECTED] Listening for command...{RESET}")
				extra = transcribe(record_utterance(max_sec=FOLLOWUP_CHUNK_SEC))
				command_text = f"{command_text} {extra}".strip()

			# Command not detected. Repeating the loop from Start
			if not command_text:
				print(f"{MAGENTA}[CLARIFY] Please repeat the command after the callout.{RESET}")
				continue
			print(f"{BLUE}[CMD] {command_text}{RESET}")


			try:
				# Process the command
				plan = clarify_command(command_text, list_specs(str(spec_tool.OUT_DIR)), list_inputs())
				# print(f"{BLUE}[PLAN] {plan}{RESET}")
				
				# Continue loop if the Plan needs Clarification or is Not confirmed
				if plan.get("action") == "clarify":
					continue
				if not confirm_plan(plan):
					continue

				# Execute plan
				run_plan(plan)

			except Exception as exc:
				# Report command failures and keep the always-on listener available.
				print(f"{RED}[ERROR] {type(exc).__name__}: {exc}{RESET}")
				communicate("Sorry, I couldn't complete that. Please try again.")
	except KeyboardInterrupt:
		sd.stop()
		print(f"\n{GREEN}[EXIT] Stopped listening.{RESET}")


if __name__ == "__main__":
	main()