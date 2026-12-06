import argparse
import io
import os
import wave
import numpy as np
import pyperclip
import sounddevice as sd
from PIL import ImageGrab
from pypdf import PdfReader
from rapidocr_onnxruntime import RapidOCR
import langid
import argostranslate.translate
import ollama
from faster_whisper import WhisperModel
from piper import PiperVoice

# Configs
PWD = "/mnt/2ABE6E23BE6DE7B1/Users/AntleredSnek/Documents/Code Stuff/Python/datasheet-reader/"
LLM_MODEL = f"{PWD}qwen2.5:3b"
VOICE_MODEL = f"{PWD}/voices/en_US-lessac-medium.onnx"
OUT_DIR = f"{PWD}/specs_md"
os.makedirs(OUT_DIR, exist_ok=True)


# Functions and Processes
# - - - OCR
def extract_source(source: str | None, from_clipboard: bool) -> tuple[str, str]:
	if from_clipboard:
		img = ImageGrab.grabclipboard()
		if img is not None and hasattr(img, "tobytes"):
			ocr = RapidOCR()
			res, _ = ocr(np.array(img))
			text = "\n".join([r[1] for r in res]) if res else ""
			return "clipboard_image", text
		return "clipboard_text", pyperclip.paste() or ""

	ext = os.path.splitext(source)[1].lower()
	name = os.path.basename(source)
	if ext in [".png", ".jpg", ".jpeg", ".bmp", ".webp"]:
		ocr = RapidOCR()
		res, _ = ocr(source)
		text = "\n".join([r[1] for r in res]) if res else ""
		return name, text
	if ext == ".pdf":
		reader = PdfReader(source)
		text = "\n".join([(p.extract_text() or "") for p in reader.pages])
		return name, text
	with open(source, "r", encoding="utf-8", errors="ignore") as f:
		return name, f.read()

# - - - NLP
def normalize_lang(text: str) -> str:
	lang, _ = langid.classify(text)
	if lang != "en":
		try:
			return argostranslate.translate.translate(text, lang, "en")
		except Exception:
			return text
	return text


# - - - LLM generates .md
def build_and_audit_md(source_name: str, raw_text: str) -> str:
	norm_text = normalize_lang(raw_text)

	draft_prompt = (
		"Convert this technical text into a structured Markdown spec sheet.\n"
		"Rank items by importance (CRITICAL, HIGH, MEDIUM) and include spec type "
		"(e.g., Electrical, Thermal, Timing, Interface, Exceptions).\n"
		"Every item must have a concise explanation of why it matters.\n"
		"Use sections: '## 1. CRITICAL Constraints', '## 2. HIGH Importance', "
		"'## 3. MEDIUM / Reference Notes', and '## Audit Notes'."
	)
	draft = ollama.chat(
		model=LLM_MODEL,
		messages=[
			{"role": "system", "content": draft_prompt},
			{"role": "user", "content": norm_text[:4000]},
		],
	)["message"]["content"]

	audit_prompt = (
		"Compare the DRAFT Markdown against the ORIGINAL source text.\n"
		"Check for missing numbers/limits, wrong units, or missed exceptions/footnotes.\n"
		"Return the corrected, complete Markdown document using the same headings, "
		"and record what was checked or fixed under '## Audit Notes'."
	)
	audited = ollama.chat(
		model=LLM_MODEL,
		messages=[
			{"role": "system", "content": audit_prompt},
			{
				"role": "user",
				"content": f"ORIGINAL:\n{norm_text[:4000]}\n\nDRAFT:\n{draft}",
			},
		],
	)["message"]["content"]

	stem = os.path.splitext(source_name)[0]
	md_path = os.path.join(OUT_DIR, f"{stem}.md")
	with open(md_path, "w", encoding="utf-8") as f:
		f.write(f"# Source: {source_name}\n\n{audited}\n")
	return md_path

# - - - Speech Recognition
def listen_voice(seconds: int = 5, sr: int = 16000) -> str:
	print(f"[MIC] Recording for {seconds}s...")
	audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
	sd.wait()
	model = WhisperModel("tiny", device="cpu", compute_type="int8")
	segments, _ = model.transcribe(audio.flatten(), beam_size=1)
	return " ".join([s.text.strip() for s in segments]).strip()

# - - - TTS
def speak_answer(text: str):
	voice = PiperVoice.load(VOICE_MODEL)
	buf = io.BytesIO()
	with wave.open(buf, "wb") as wf:
		voice.synthesize_wav(text, wf)
	buf.seek(0)
	with wave.open(buf, "rb") as wf:
		rate = wf.getframerate()
		data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
	sd.play(data, samplerate=rate)
	sd.wait()

# - - - LLM answer from .md
def answer_from_md(md_path: str, question: str, speak: bool = False):
	with open(md_path, "r", encoding="utf-8") as f:
		md_content = f.read()

	reply = ollama.chat(
		model=LLM_MODEL,
		messages=[
			{
				"role": "system",
				"content": (
					"Answer strictly using the provided Markdown spec sheet. "
					"Cite the importance level and explain clearly. If missing, say so."
				),
			},
			{
				"role": "user",
				"content": f"SPEC SHEET:\n{md_content}\n\nQUESTION:\n{question}",
			},
		],
	)["message"]["content"]

	print(f"\n{reply}\n")
	if speak:
		speak_answer(reply)


def setup_terminal_inputs() -> argparse:
	return parser



# Main
if __name__ == "__main__":
	
	parser = argparse.ArgumentParser(
		prog="spec_tool.py",
		description="Offline datasheet and spec constraint verifier.",
		epilog=(
			"Examples:\n"
			"  python spec_tool.py ingest ./datasheets/sensor.pdf\n"
			"  python spec_tool.py ingest --clipboard\n"
			"  python spec_tool.py ask ./specs_md/sensor.md \"What is the max voltage?\" --speak"
		),
		formatter_class=argparse.RawDescriptionHelpFormatter,
	)
	sub = parser.add_subparsers(dest="cmd", required=True)

	p_in = sub.add_parser("ingest")
	p_in.add_argument("source", nargs="?")
	p_in.add_argument("--clipboard", action="store_true")

	p_ask = sub.add_parser("ask")
	p_ask.add_argument("md_file")
	p_ask.add_argument("question", nargs="?")
	p_ask.add_argument("--voice", action="store_true")
	p_ask.add_argument("--speak", action="store_true")

	args = parser.parse_args()
	if args.cmd == "ingest":
		name, raw = extract_source(args.source, args.clipboard)
		out = build_and_audit_md(name, raw)
		print(f"[SAVED] {out}")
	elif args.cmd == "ask":
		q = listen_voice() if args.voice else (args.question or "")
		print(f"[Q] {q}")
		answer_from_md(args.md_file, q, speak=args.speak)