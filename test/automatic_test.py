
# Import Modules
import os
import time
import hashlib
import wave
import io
from pathlib import Path
import numpy as np
import sounddevice as sd
import pyperclip
from PIL import ImageGrab
from pypdf import PdfReader

# --- Local OCR ---
from rapidocr_onnxruntime import RapidOCR

# --- Local Language Detection & Translation ---
import langid
import argostranslate.translate

# --- Local LLM ---
import ollama

# --- Local Neural TTS ---
from piper import PiperVoice


# Configs
INBOX_DIR = "./inbox"
VOICE_MODEL = str(Path(__file__).resolve().parent / "models" / "voices" / "en_US-lessac-medium.onnx")
LLM_MODEL = "qwen2.5:3b"
POLL_INTERVAL = 0.5

os.makedirs(INBOX_DIR, exist_ok=True)

print("[INIT] Loading local AI models...")
ocr_engine = RapidOCR()
tts_voice = PiperVoice.load(VOICE_MODEL)
print("[READY] Watching clipboard and ./inbox/ for specs...")







# Processes
# - - - OCR
def extract_text_from_image(img_input) -> str:
	"""AI 1: Runs local ONNX OCR on an image path or numpy array."""
	result, _ = ocr_engine(img_input)
	if not result:
		return ""
	return "\n".join([line[1] for line in result])

# - - - OCR
def extract_text_from_pdf(pdf_path: str) -> str:
	"""Extracts selectable PDF text, falling back to OCR if needed."""
	reader = PdfReader(pdf_path)
	text = "\n".join([page.extract_text() or "" for page in reader.pages]).strip()
	return text

# - - - NLP
def normalize_language(text: str) -> tuple[str, str]:
	"""AI 2: Detects language and translates to English locally if needed."""
	detected_lang, _ = langid.classify(text)
	if detected_lang != "en":
		translated = argostranslate.translate.translate(text, detected_lang, "en")
		return detected_lang, translated
	return "en", text

# - - - LLM
def analyze_constraints(spec_text: str) -> dict:
	system_prompt = (
		"You are a strict technical datasheet verifier. Do NOT write a generic summary. "
		"Extract ONLY:\n"
		"1. HARD LIMITS: Exact voltage, current, timing, temperature, or numeric thresholds.\n"
		"2. EXCEPTIONS / GOTCHAS: Conditional clauses ('unless', 'except', footnotes, derating).\n"
		"3. VERIFICATION CHECK: One concrete action to verify before using this spec.\n"
		"Keep each section to 1-2 short, direct bullet points."
	)

	response = ollama.chat(
		model=LLM_MODEL,
		messages=[
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": f"Analyze this datasheet excerpt:\n\n{spec_text[:3000]}"},
		],
	)
	return response["message"]["content"]

# - - - TTS
def speak_local(text: str):
	"""AI 4: Synthesizes speech locally with Piper and plays via sounddevice."""
	buf = io.BytesIO()
	with wave.open(buf, "wb") as wav_file:
		tts_voice.synthesize_wav(text, wav_file)

	buf.seek(0)
	with wave.open(buf, "rb") as wav_file:
		samplerate = wav_file.getframerate()
		frames = wav_file.readframes(wav_file.getnframes())
		audio_data = np.frombuffer(frames, dtype=np.int16)

	sd.stop()  # Interrupt any previous playback cleanly
	sd.play(audio_data, samplerate=samplerate)

# - - - Entire Generic Process
def run_pipeline(raw_text: str, source_label: str):
	raw_text = raw_text.strip()
	if len(raw_text) < 10:
		return

	print(f"\n{'='*50}\n[TRIGGERED] Source: {source_label}")

	# AI 2: Language Detection & Translation
	lang, clean_text = normalize_language(raw_text)
	print(f"[NLP] Language Detected: {lang}")

	# AI 3: Constraint Extraction
	print("[LLM] Extracting hard limits & exceptions...")
	analysis = analyze_constraints(clean_text)
	print(f"\n{analysis}\n{'='*50}")

	# AI 4: Local Audio Readout (speaks the concise result)
	speak_local(analysis)








# Main
def main():
	last_clip_hash = ""
	seen_files = set(os.listdir(INBOX_DIR))

	while True:
		try:
			# Check Clipboard for Image first (e.g., screenshot snippet)
			clip_img = ImageGrab.grabclipboard()
			if clip_img is not None and hasattr(clip_img, "tobytes"):
				img_hash = hashlib.sha256(clip_img.tobytes()).hexdigest()
				if img_hash != last_clip_hash:
					last_clip_hash = img_hash
					text = extract_text_from_image(np.array(clip_img))
					run_pipeline(text, "Clipboard Screenshot (OCR)")

			# Then Check Clipboard for Text
			else:
				clip_text = pyperclip.paste()
				if clip_text:
					txt_hash = hashlib.sha256(clip_text.encode("utf-8")).hexdigest()
					if txt_hash != last_clip_hash:
						last_clip_hash = txt_hash
						run_pipeline(clip_text, "Clipboard Text")

			# Check ./inbox/ for new dropped files
			current_files = set(os.listdir(INBOX_DIR))
			new_files = current_files - seen_files
			for fname in new_files:
				fpath = os.path.join(INBOX_DIR, fname)
				if not os.path.isfile(fpath):
					continue
				time.sleep(0.4)  # Brief debounce so file copy finishes
				ext = os.path.splitext(fname)[1].lower()
				
				# Process differs for file types
				if ext in [".png", ".jpg", ".jpeg", ".bmp"]:
					text = extract_text_from_image(fpath)
					run_pipeline(text, f"File Drop Image: {fname}")
				elif ext == ".pdf":
					text = extract_text_from_pdf(fpath)
					run_pipeline(text, f"File Drop PDF: {fname}")
				elif ext in [".txt", ".md", ".log"]:
					with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
						run_pipeline(f.read(), f"File Drop Text: {fname}")

			seen_files = current_files
			time.sleep(POLL_INTERVAL)

		except KeyboardInterrupt:
			sd.stop()
			print("\n[EXIT] Stopped watcher.")
			break






if __name__ == "__main__":
	main()