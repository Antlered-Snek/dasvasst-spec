import json
import os
import re
import subprocess
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import ollama

import spec_tool

CALLOUT = "hey spec"  # say this before your command
LLM_MODEL = "qwen2.5:3b"
SR = 16000
CHUNK_SEC = 3.0
RMS_THRESHOLD = 0.015  # tune to your mic/room noise floor
whisper = WhisperModel("tiny", device="cpu", compute_type="int8")



def record_chunk(seconds: float = CHUNK_SEC) -> np.ndarray:
	audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
	sd.wait()
	return audio.flatten()


def transcribe(audio: np.ndarray) -> str:
	segments, _ = whisper.transcribe(audio, beam_size=1)
	return " ".join(s.text.strip() for s in segments).strip()


def list_specs(folder: str = "./specs_md") -> list[str]:
	if not os.path.isdir(folder):
		return []
	return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".md")]


def route_command(utterance: str, available_specs: list[str]) -> dict:
	system_prompt = (
		"You are a command router for a local datasheet tool.\n"
		"Output ONLY valid JSON matching one of these schemas:\n"
		'1. {"action": "ingest_file", "path": "<file_path>"}\n'
		'2. {"action": "ingest_clipboard"}\n'
		'3. {"action": "ask_spec", "md_file": "<path_from_available>", "question": "<question>", "speak": true|false}\n'
		'4. {"action": "clarify", "message": "<short_question>"}\n'
		"Never invent paths outside available_specs for ask_spec."
	)
	user_payload = json.dumps({"utterance": utterance, "available_specs": available_specs})
	resp = ollama.chat(
		model=LLM_MODEL,
		format="json",
		messages=[
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": user_payload},
		],
	)["message"]["content"]
	return json.loads(resp)


def execute_plan(plan: dict):
	act = plan.get("action")
	if act == "ingest_file" and plan.get("path"):
		subprocess.run(["python3", "spec_tool.py", "ingest", plan["path"]], check=False)
	elif act == "ingest_clipboard":
		subprocess.run(["python3", "spec_tool.py", "ingest", "--clipboard"], check=False)
	elif act == "ask_spec" and plan.get("md_file") and plan.get("question"):
		cmd = ["python3", "spec_tool.py", "ask", plan["md_file"], plan["question"]]
		if plan.get("speak"):
			cmd.append("--speak")
		subprocess.run(cmd, check=False)
	else:
		print(f"[CLARIFY] {plan.get('message', 'Could not map that command to an action.')}")

def run_plan(plan: dict):
	act = plan.get("action")
	if act == "ingest_file" and plan.get("path"):
		name, raw = spec_tool.extract_source(plan["path"], from_clipboard=False)
		out = spec_tool.build_and_audit_md(name, raw)
		print(f"[SAVED] {out}")
	elif act == "ingest_clipboard":
		name, raw = spec_tool.extract_source(None, from_clipboard=True)
		out = spec_tool.build_and_audit_md(name, raw)
		print(f"[SAVED] {out}")
	elif act == "ask_spec" and plan.get("md_file") and plan.get("question"):
		spec_tool.answer_from_md(
			plan["md_file"],
			plan["question"],
			speak=bool(plan.get("speak")),
		)
	else:
		print(f"[CLARIFY] {plan.get('message', 'Could not map that command to an action.')}")







# Main
def main():
	print(f"[LISTENING] Say '{CALLOUT} ...' (Ctrl+C to stop)")
	while True:
		chunk = record_chunk()
		rms = float(np.sqrt(np.mean(chunk ** 2)))
		if rms < RMS_THRESHOLD:
			continue

		heard = transcribe(chunk).lower()
		if not heard:
			continue

		# Match callout and capture everything after it
		m = re.search(rf"\b{re.escape(CALLOUT)}\b[,:\s]*(.*)", heard)
		if not m:
			continue

		command_text = m.group(1).strip()
		# If the callout hit near the end of a 3s chunk, grab one more follow-up chunk
		if len(command_text.split()) < 2:
			print("[CALLOUT DETECTED] Listening for command...")
			extra = transcribe(record_chunk(4.0))
			command_text = f"{command_text} {extra}".strip()

		print(f"[CMD] {command_text}")
		plan = route_command(command_text, list_specs())
		print(f"[PLAN] {plan}")
		execute_plan(plan)


if __name__ == "__main__":
	main()