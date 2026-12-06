import json
import math
import os
import re
from pathlib import Path
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import ollama

import spec_tool

# Configs
CALLOUT = "computer"  # Say this before your command.
LLM_MODEL = spec_tool.LLM_MODEL
SR = 16000
CHUNK_SEC = 6.0
FOLLOWUP_CHUNK_SEC = 6.0
CONFIRMATION_CHUNK_SEC = 5.0
CLARIFICATION_CHUNK_SEC = 5.0
CONFIRM_ACTIONS = True  # Set False to skip the spoken yes/no confirmation.
SPEAK_RESPONSES = True  # Set False for on-screen responses only.
MIN_INTENT_CONFIDENCE = 0.75
MAX_CONFIRMATION_ATTEMPTS = 2
MAX_CLARIFICATION_TURNS = 2
RMS_THRESHOLD = 0.015  # tune to your mic/room noise floor
whisper: WhisperModel | None = None


def record_chunk(seconds: float = CHUNK_SEC) -> np.ndarray:
	audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
	sd.wait()
	return audio.flatten()


def transcribe(audio: np.ndarray) -> str:
	global whisper
	if whisper is None:
		# Keep the speech model cache in the project working directory.
		spec_tool.WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
		whisper = WhisperModel(
			"tiny",
			device="cpu",
			compute_type="int8",
			download_root=str(spec_tool.WHISPER_MODEL_DIR),
		)
	segments, _ = whisper.transcribe(audio, beam_size=1)
	return " ".join(s.text.strip() for s in segments).strip()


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


def route_command(
	utterance: str,
	available_specs: list[str],
	available_inputs: list[str],
	conversation_context: list[dict[str, str]] | None = None,
) -> dict:
	"""Map a natural-language request to a safe action or a clarifying question."""
	def clarify(message: str | None = None) -> dict:
		return {
			"action": "clarify",
			"message": message or "I didn't understand that. Would you like to process a file or ask about a datasheet?",
		}

	if not utterance.strip():
		return clarify("I didn't hear a request. What would you like me to do?")

	system_prompt = (
		"You understand natural spoken requests for a local datasheet assistant. Infer what the "
		"user means from ordinary conversational language, not just fixed commands. Common intents "
		"include processing/reading/summarizing a file or clipboard, and asking a question about a "
		"processed datasheet. If the intent, file, or datasheet is ambiguous or missing, ask one "
		"short clarifying question; do not guess and never force an action.\n"
		"When conversation_context is present, use it to resolve the user's latest clarification "
		"against the original request and the available files.\n"
		"Return ONLY valid JSON in exactly one of these forms:\n"
		'{"action":"ingest_file","path":"<exact path from available_inputs>","confidence":0.0-1.0}\n'
		'{"action":"ingest_clipboard","confidence":0.0-1.0}\n'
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
	elif action == "ingest_clipboard":
		pass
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
		reply = transcribe(record_chunk(CLARIFICATION_CHUNK_SEC))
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
	print(f"[AGENT] {message}")
	if SPEAK_RESPONSES:
		try:
			spec_tool.speak_answer(message)
		except Exception as exc:
			print(f"[SPEECH ERROR] {type(exc).__name__}: {exc}")


def confirmation_prompt(plan: dict) -> str:
	"""Describe the intended effect in plain language before asking permission."""
	action = plan.get("action")
	if action == "ingest_file":
		item = os.path.basename(plan["path"])
		return f"I heard you ask me to process {item}. Should I go ahead?"
	if action == "ingest_clipboard":
		return "I heard you ask me to process the clipboard. Should I go ahead?"
	if action == "ask_spec":
		item = os.path.basename(plan["md_file"])
		question = plan["question"].strip()
		if len(question) > 80:
			question = question[:77].rsplit(" ", 1)[0] + "..."
		return f"I heard your question about {Path(item).stem}: {question}. Should I answer it?"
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
		response = transcribe(record_chunk(CONFIRMATION_CHUNK_SEC))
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
	act = plan.get("action")
	if act == "ingest_file" and plan.get("path"):
		if os.path.realpath(plan["path"]) not in {os.path.realpath(path) for path in list_inputs()}:
			raise ValueError("The requested input is not in the workspace inputs folder.")
		name, raw = spec_tool.extract_source(plan["path"], from_clipboard=False)
		out = spec_tool.build_and_audit_md(name, raw)
		communicate(f"Done. The summary for {Path(out).stem} is saved in the specs_md folder.")
	elif act == "ingest_clipboard":
		name, raw = spec_tool.extract_source(None, from_clipboard=True)
		out = spec_tool.build_and_audit_md(name, raw)
		communicate(f"Done. The summary for {Path(out).stem} is saved in the specs_md folder.")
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
	elif act == "clarify":
		communicate(plan.get("message", "Could you say whether you want to process a file or ask a question?"))
	else:
		raise ValueError("The command router returned an unsupported or incomplete action.")


# Main
def main():
	print(f"[LISTENING] Say '{CALLOUT} ...' (Ctrl+C to stop)")
	try:
		while True:
			chunk = record_chunk()
			rms = float(np.sqrt(np.mean(chunk ** 2)))
			if rms < RMS_THRESHOLD:
				continue

			heard = transcribe(chunk)
			if not heard:
				continue

			match = re.search(rf"\b{re.escape(CALLOUT)}\b[,:\s]*(.*)", heard, flags=re.IGNORECASE)
			if not match:
				continue

			command_text = match.group(1).strip()
			# Listen again when the callout arrives at the end of an audio chunk.
			if len(command_text.split()) < 2:
				print("[CALLOUT DETECTED] Listening for command...")
				extra = transcribe(record_chunk(FOLLOWUP_CHUNK_SEC))
				command_text = f"{command_text} {extra}".strip()

			if not command_text:
				print("[CLARIFY] Please repeat the command after the callout.")
				continue
			print(f"[CMD] {command_text}")
			try:
				plan = clarify_command(command_text, list_specs(str(spec_tool.OUT_DIR)), list_inputs())
				print(f"[PLAN] {plan}")
				if plan.get("action") == "clarify":
					continue
				if not confirm_plan(plan):
					continue
				run_plan(plan)
			except Exception as exc:
				# Report command failures and keep the always-on listener available.
				print(f"[ERROR] {type(exc).__name__}: {exc}")
				communicate("Sorry, I couldn't complete that. Please try again.")
	except KeyboardInterrupt:
		sd.stop()
		print("\n[EXIT] Stopped listening.")


if __name__ == "__main__":
	main()