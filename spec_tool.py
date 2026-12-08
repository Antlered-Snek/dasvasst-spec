"""Ingest datasheets into cited Markdown summaries and answer questions about them."""

import argparse
import math
import os
import re
import shutil
import sys
# from datetime import datetime  # Used by the archived clipboard feature.
from pathlib import Path
from yaspin import yaspin
from yaspin.spinners import Spinners

# ANSI Colors
RED		= "\033[91m"
BLUE	= "\033[94m"
MAGENTA	= "\033[95m"
CYAN	= "\033[96m"
YELLOW	= "\033[93m"
GREEN	= "\033[92m"
RESET	= "\033[0m"



# TTS Text Clean Up
# _TTS_UNIT_MAP = [
# 	(r"(?<=\d)\s*mV\b", " millivolts"),
# 	(r"(?<=\d)\s*kV\b", " kilovolts"),
# 	(r"(?<=\d)\s*V\b", " volts"),
# 	(r"(?<=\d)\s*mA\b", " milliamps"),
# 	(r"(?<=\d)\s*A\b", " amps"),
# 	(r"(?<=\d)\s*kΩ\b|\b(?<=\d)\s*kOhm\b", " kilohms"),
# 	(r"(?<=\d)\s*Ω\b|\b(?<=\d)\s*Ohm\b", " ohms"),
# 	(r"(?<=\d)\s*MHz\b", " megahertz"),
# 	(r"(?<=\d)\s*kHz\b", " kilohertz"),
# 	(r"(?<=\d)\s*Hz\b", " hertz"),
# 	(r"(?:[°º]\s*C|℃|(?<=\d)\s*deg\s*C)\b", " degrees Celsius"),
# 	(r"\s*p\.\s*(\d+)", r", page \1"),  # Turns " (p. 1)" into ", (page 1)"
# ]
_TTS_UNIT_MAP = [
	# Voltage
	(r"(?<=\d)\s*mV\b", " millivolts"),
	(r"(?<=\d)\s*kV\b", " kilovolts"),
	(r"(?<=\d)\s*V\b", " volts"),
	# Current
	(r"(?<=\d)\s*mA\b", " milliamps"),
	(r"(?<=\d)\s*A\b", " amps"),
	# Power
	(r"(?<=\d)\s*mW\b", " milliwatts"),
	(r"(?<=\d)\s*W\b", " watts"),
	# Resistance
	(r"(?<=\d)\s*M(?:Ω|Ohm)\b", " megohms"),
	(r"(?<=\d)\s*k(?:Ω|Ohm)\b", " kilohms"),
	(r"(?<=\d)\s*(?:Ω|Ohm)\b", " ohms"),
	# Capacitance (supports µ, μ, u, n, p)
	(r"(?<=\d)\s*(?:µ|μ|u)F\b", " microfarads"),
	(r"(?<=\d)\s*nF\b", " nanofarads"),
	(r"(?<=\d)\s*pF\b", " picofarads"),
	(r"(?<=\d)\s*F\b", " farads"),
	# Inductance
	(r"(?<=\d)\s*mH\b", " millihenries"),
	(r"(?<=\d)\s*(?:µ|μ|u)H\b", " microhenries"),
	# Frequency
	(r"(?<=\d)\s*GHz\b", " gigahertz"),
	(r"(?<=\d)\s*MHz\b", " megahertz"),
	(r"(?<=\d)\s*kHz\b", " kilohertz"),
	(r"(?<=\d)\s*Hz\b", " hertz"),
	# Temperature
	(r"(?:[°º]\s*C|℃|(?<=\d)\s*deg\s*C)\b", " degrees Celsius"),
	# RF / Gain / Level
	(r"(?<=\d)\s*dBm\b", " d B m"),
	(r"(?<=\d)\s*dBi\b", " d B i"),
	(r"(?<=\d)\s*dB\b", " decibels"),
	# Memory / Storage (only after digits to avoid matching "MB" in names/words)
	(r"(?<=\d)\s*GB\b", " gigabytes"),
	(r"(?<=\d)\s*MB\b", " megabytes"),
	(r"(?<=\d)\s*kB\b|\b(?<=\d)\s*KB\b", " kilobytes"),
	# Page references
	(r"\s*p\.\s*(\d+)", r", page \1"),
]



# Configs
WORK_DIR = Path(__file__).resolve().parent
INPUT_DIR = WORK_DIR / "inputs"
OUT_DIR = WORK_DIR / "specs_md"
WHISPER_MODEL_DIR = WORK_DIR / "models" / "whisper"
VOICE_MODEL = WORK_DIR / "models" / "voices" / "en_US-lessac-medium.onnx"
# LLM_MODEL = os.environ.get("DATASHEET_LLM_MODEL", "qwen2.5:3b")
LLM_MODEL = os.environ.get("DATASHEET_LLM_MODEL", "qwen3:4b-instruct")
# SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".txt", ".md", ".log"}
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".log"}
MAX_SOURCE_CHARS = 5000

# Keep all generated and copied files beside the scripts, regardless of launch directory.
INPUT_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


# Functions and Processes
	# A lot of unused features such as OCR and clipboard features are archived

# def _clipboard_content() -> tuple[str, str]:
# 	"""Read clipboard text or an image and persist a copy in the workspace inputs folder."""
# 	from PIL import ImageGrab

# 	clipboard_image = ImageGrab.grabclipboard()
# 	timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
# 	if clipboard_image is not None and hasattr(clipboard_image, "save"):
# 		source_path = INPUT_DIR / f"clipboard-{timestamp}.png"
# 		clipboard_image.save(source_path)
# 		from rapidocr_onnxruntime import RapidOCR

# 		result, _ = RapidOCR()(str(source_path))
# 		text = "\n".join(line[1] for line in result) if result else ""
# 		return source_path.name, text

# 	import pyperclip

# 	text = pyperclip.paste() or ""
# 	source_path = INPUT_DIR / f"clipboard-{timestamp}.txt"
# 	source_path.write_text(text, encoding="utf-8")
# 	return source_path.name, text


def _copy_input(source: str | os.PathLike[str]) -> Path:
	"""
	Copy external inputs into the project input folder while preserving their names.
	This is only ever run when spec_tool.py is run as a main.py
	Otherwise, it only returns the path 
	"""
	path = Path(source).expanduser().resolve()
	if not path.is_file():
		raise FileNotFoundError(f"Input file does not exist: {path}")
	if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
		raise ValueError(f"Unsupported input type: {path.suffix or '(no extension)'}")

	try:
		# Function always ends here when called via spec_agent.py
		path.relative_to(INPUT_DIR.resolve())
		return path
	except ValueError:
		pass

	destination = INPUT_DIR / path.name
	index = 2
	while destination.exists():
		destination = INPUT_DIR / f"{path.stem}-{index}{path.suffix}"
		index += 1
	shutil.copy2(path, destination)
	return destination

@yaspin(spinner=Spinners.dots, text="Extracting Source", timer=True)
def extract_source(source: str | None, from_clipboard: bool) -> tuple[str, str]:
	"""Extract text from a supported input and keep a workspace copy of the source."""
	
	if from_clipboard:
		raise ValueError("Clipboard ingestion is disabled.")
		# return _clipboard_content()
	if source is None:
		raise ValueError("Provide an input file.")

	path = _copy_input(source)
	extension = path.suffix.lower()
	
	if extension in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
		raise ValueError("Image OCR is disabled. Use a PDF or text-based input file.")
		# from rapidocr_onnxruntime import RapidOCR
		# print(f"{YELLOW}Reading OCR{RESET}", flush=True)
		# result, _ = RapidOCR()(str(path))
		# text = "\n".join(line[1] for line in result) if result else ""
	
	# If file is a PDF, run PDFReader
	elif extension == ".pdf":
		# from pypdf import PdfReader
		import pymupdf4llm
		# from tqdm import tqdm

		chunks = pymupdf4llm.to_markdown(path, page_chunks=True, use_ocr=False)
		pages: list[str] = []
		for idx, chunk in enumerate(chunks, start=1):
			meta = chunk.get("metadata") or {}
			raw_page = meta.get("page")
			page_num = (raw_page + 1) if isinstance(raw_page, int) else idx
			body = (chunk.get("text") or "").strip()
			pages.append(f"< --- PAGE {page_num} START --- >\n\n{body}\n\n< --- PAGE {page_num} END --- >\n\n")
						

		text = "\n\n".join(pages)
	
	# Otherwise, read the file as a .txt
	else:
		text = path.read_text(encoding="utf-8", errors="replace")

	if not text.strip():
		raise ValueError(
			f"No text could be extracted from {path.name}. "
			"Scanned PDFs without selectable text are not supported."
		)
	return path.name, text


def _split_long_text(text: str, max_chars: int) -> list[str]:
	"""Split long text near whitespace so each source excerpt fits the local model context."""
	parts = []
	remaining = text.strip()
	while len(remaining) > max_chars:
		cut = remaining.rfind(" ", 0, max_chars + 1)
		if cut < max_chars // 2:
			cut = max_chars
		parts.append(remaining[:cut].strip())
		remaining = remaining[cut:].strip()
	if remaining:
		parts.append(remaining)
	return parts


def split_source_text(text: str, max_chars: int = MAX_SOURCE_CHARS) -> list[str]:
	"""Chunk all source pages without losing the page number attached to each excerpt."""
	if max_chars < 1:
		raise ValueError("max_chars must be a positive integer.")

	page_sections = re.split(r"(?m)(?=^\[Page \d+\]\s*$)", text.strip())
	chunks = []
	for section in page_sections:
		if not section.strip():
			continue
		match = re.match(r"(?m)^\[Page (\d+)\]\s*$", section)
		page_label = f"[Page {match.group(1)}]\n" if match else ""
		body = section[match.end():].strip() if match else section.strip()
		if not body:
			chunks.append(page_label.rstrip())
			continue

		paragraphs = re.split(r"\n\s*\n", body)
		current = ""
		for paragraph in paragraphs:
			for piece in _split_long_text(paragraph, max(1, max_chars - len(page_label))):
				candidate = f"{current}\n\n{piece}".strip()
				if current and len(page_label) + len(candidate) > max_chars:
					chunks.append(f"{page_label}{current}")
					current = piece
				else:
					current = candidate
		if current:
			chunks.append(f"{page_label}{current}")
	return chunks

@yaspin(spinner=Spinners.dots, text="Normalizing Language", timer=True)
def _normalize_language(text: str) -> tuple[str, str]:
	"""Detect the source language and translate non-English text for consistent extraction."""
	import argostranslate.translate
	import langid

	language, _ = langid.classify(text)
	if language == "en":
		return language, text
	try:
		translated = argostranslate.translate.translate(text, language, "en")
	except Exception as exc:
		raise RuntimeError(
			f"Detected language {language!r}, but no working Argos translation to English "
			f"is available. Install its language pair or provide English source text. Details: {exc}"
		) from exc
	return language, translated


def normalize_lang(text: str) -> str:
	"""Return English text for callers that only need the normalized source."""
	return _normalize_language(text)[1]


def _chat(messages: list[dict[str, str]]) -> str:
	"""Call the configured local Ollama model and report server/model errors clearly."""
	import ollama

	try:
		response = ollama.chat(model=LLM_MODEL, messages=messages, options={"num_ctx": 8192, "temperature": 0.1})
		# response = ollama.chat(model=LLM_MODEL, messages=messages, options={"temperature": 0.1})
		# print(response["message"]["content"])
	except Exception as exc:
		raise RuntimeError(
			f"Could not use Ollama model {LLM_MODEL!r}. Start Ollama and ensure the model "
			f"is installed (ollama pull {LLM_MODEL}). Details: {exc}"
		) from exc
	return response["message"]["content"]


def _extract_section_bodies(markdown: str) -> dict[str, list[str]]:
	"""Collect model output under the four headings required by schema.md."""
	headings = {
		"1. CRITICAL": "critical",
		"2. HIGH": "high",
		"3. MEDIUM": "medium",
		"Audit Notes": "audit",
	}
	sections = {key: [] for key in headings.values()}
	active = None
	for line in markdown.splitlines():
		if line.startswith("## ") and not line.startswith("### "):
			active = next((value for heading, value in headings.items() if heading in line), None)
			continue
		if active and line.strip():
			sections[active].append(line)
	return sections


def _apply_source_citation(lines: list[str], citation: str) -> list[str]:
	"""Replace model-provided citations with the known source for this excerpt."""
	cited_lines = []
	for line in lines:
		if re.search(r"\*\*Audit Status:\*\*", line, flags=re.IGNORECASE):
			continue
		# Citations come from extracted source metadata, not unverified model output.
		line = re.sub(r"\s*\((?:p\.\s*[^)]*|source:\s*[^)]*)\)", "", line, flags=re.IGNORECASE)
		if line.strip():
			cited_lines.append(f"{line.rstrip()} {citation}")
	return cited_lines


def build_and_audit_md(source_name: str, raw_text: str) -> str:
	"""Build a source-cited Markdown summary by extracting and auditing every text chunk."""
	if not raw_text.strip():
		raise ValueError("The source contains no readable text.")
	detected_language, normalized_text = _normalize_language(raw_text)
			
	# Store text into .md file
	safe_stem = Path(source_name).stem or "datasheet"
	output_path = OUT_DIR / f"{safe_stem}.md"
	output_path.write_text(normalized_text, encoding="utf-8")
	print(f"{BLUE}[SAVED] {output_path}{RESET}")
	return str(output_path)

	# # Edit system prompts for answering HERE
	# draft_prompt = (
	# 	"Extract technical datasheet facts as Markdown using exactly these headings: "
	# 	"'## 1. CRITICAL Constraints (Safety, Absolute Maximums, Hard Limits)', "
	# 	"'## 2. HIGH Importance (Operating Ranges, Interfaces, Timing)', "
	# 	"'## 3. MEDIUM / Reference Notes (Defaults, Packaging, General Behavior)', "
	# 	"and '## Audit Notes'. Rank each fact, name its category, and explain briefly why it matters. "
	# 	"Write each fact as one concise bullet, for example "
	# 	"'- **[Electrical / Power | Critical]** Maximum supply voltage is 5.5 V — exceeding "
	# 	"this limit risks damage.' Replace the example with facts from the source; never output "
	# 	"the words 'fact' or 'why it matters' as placeholders. Do not split a fact into "
	# 	"separate Fact, Category, or Explanation bullets. Do not add per-fact audit statuses. "
	# 	"Cite every fact immediately with its original source, using '(p. N)' for [Page N] "
	# 	"and '(source: filename)' when no page number exists. Never invent a value, page, or citation; "
	# 	"write 'Not specified in this excerpt' for empty sections."
	# )
	# audit_prompt = (
	# 	"Audit the draft against only the original excerpt below. Correct unsupported claims, "
	# 	"numbers, units, and citations; do not add outside knowledge. Keep all four headings "
	# 	"and cite every fact. State briefly what was checked under Audit Notes. Add "
	# 	"'**Audit Status:** PASS' if no corrections were needed or "
	# 	"'**Audit Status:** FIXED_OMISSIONS' if claims were corrected or removed."
	# )
	# merged = {key: [] for key in ("critical", "high", "medium", "audit")}
	# chunks = split_source_text(normalized_text)
	# audit_status = "PASS"

	# from tqdm import tqdm
	# with tqdm(total=len(chunks), desc=f"Writing {source_name}'s markdown transcript", unit="chunk") as bar:
	# 	for chunk_number, chunk in enumerate(chunks, start=1):
	# 		draft = _chat([
	# 			{"role": "system", "content": draft_prompt},
	# 			{"role": "user", "content": f"Source: {source_name}\n\n{chunk}"},
	# 		])
	# 		audited = _chat([
	# 			{"role": "system", "content": audit_prompt},
	# 			{"role": "user", "content": f"ORIGINAL:\n{chunk}\n\nDRAFT:\n{draft}"},
	# 		])
	# 		draft_sections = _extract_section_bodies(draft)
	# 		audited_sections = _extract_section_bodies(audited)
	# 		required_sections = ("critical", "high", "medium")
	# 		audit_incomplete = not all(audited_sections[section] for section in required_sections)
	# 		if audit_incomplete:
	# 			# Keep useful extracted facts, but mark the missing audit response explicitly.
	# 			audit_status = "AUDIT_INCOMPLETE"
	# 			chosen_sections = draft_sections
	# 		else:
	# 			chosen_sections = audited_sections
	# 		if audit_status != "AUDIT_INCOMPLETE" and re.search(
	# 			r"\bFIXED_OMISSIONS\b", audited, flags=re.IGNORECASE
	# 		):
	# 			audit_status = "FIXED_OMISSIONS"
	# 		page_match = re.match(r"^\[Page (\d+)\]", chunk)
	# 		citation = f"(p. {page_match.group(1)})" if page_match else f"(source: {source_name})"
	# 		if audit_incomplete:
	# 			merged["audit"].append(
	# 				f"- Audit response omitted summary sections; retained the draft for source verification. {citation}"
	# 			)
	# 		for section, lines in chosen_sections.items():
	# 			if lines:
	# 				merged[section].extend(_apply_source_citation(lines, citation))
	# 		merged["audit"].append(
	# 			f"- Checked source excerpt {chunk_number} of {len(chunks)}. {citation}"
	# 		)
	# 		bar.update(1)

	# headings = (
	# 	("critical", "## 1. CRITICAL Constraints (Safety, Absolute Maximums, Hard Limits)"),
	# 	("high", "## 2. HIGH Importance (Operating Ranges, Interfaces, Timing)"),
	# 	("medium", "## 3. MEDIUM / Reference Notes (Defaults, Packaging, General Behavior)"),
	# 	("audit", "## Audit Notes"),
	# )
	# output = []
	# for section, heading in headings:
	# 	output.append(heading)
	# 	output.extend(merged[section] or ["- Not specified in the source."])

	# safe_stem = Path(source_name).stem or "datasheet"
	# output_path = OUT_DIR / f"{safe_stem}.md"
	# header = (
	# 	f"# Source: {source_name}\n"
	# 	f"- **Detected Language:** {detected_language}\n"
	# 	f"- **Audit Status:** {audit_status}\n\n"
	# )
	# output_path.write_text(header + "\n".join(output) + "\n", encoding="utf-8")
	# return str(output_path)


def listen_voice(seconds: int = 5, sr: int = 16000) -> str:
	"""Record a short question and transcribe it with the local Whisper model."""
	import sounddevice as sd
	from faster_whisper import WhisperModel

	print(f"{YELLOW}[MIC] Recording for {seconds}s...{RESET}")
	audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
	sd.wait()
	WHISPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
	model = WhisperModel(
		"tiny",
		device="cpu",
		compute_type="int8",
		download_root=str(WHISPER_MODEL_DIR),
	)
	segments, _ = model.transcribe(audio.flatten(), beam_size=1)
	return " ".join(segment.text.strip() for segment in segments).strip()


def speak_answer(text: str) -> None:
	"""Speak an answer using the bundled local Piper voice."""
	import sounddevice as sd
	import wave
	from piper import PiperVoice

	if not VOICE_MODEL.is_file():
		raise FileNotFoundError(f"Bundled voice model is missing: {VOICE_MODEL}")
	voice = PiperVoice.load(str(VOICE_MODEL))
	import io
	import numpy as np

	buffer = io.BytesIO()
	with wave.open(buffer, "wb") as wav_file:
		voice.synthesize_wav(text, wav_file)
	buffer.seek(0)
	with wave.open(buffer, "rb") as wav_file:
		sample_rate = wav_file.getframerate()
		audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
	sd.play(audio, samplerate=sample_rate)
	sd.wait()


def _clean_reply(text: str) -> str:
	# Remove bold/italic asterisks and leading markdown bullets/headers
	text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
	text = re.sub(r"^\s*[#*-]+\s+", "", text, flags=re.MULTILINE)
	return text.strip()


def _format_and_strip(raw_reply: str) -> tuple[str, str]:
	plain = _clean_reply(raw_reply)
	# Plain version for TTS (no tags, no ANSI)
	tts_text = re.sub(r"\[/?(?:VAR|WARN|VAL)\]", "", plain)

	# Turn units into spoken version (V -> Volts)
	for pattern, replacement in _TTS_UNIT_MAP:
		tts_text = re.sub(pattern, replacement, tts_text)

	# Colored version for terminal
	colored = plain
	colored = re.sub(r"\[VAR\](.*?)\[/VAR\]", rf"{YELLOW}\1{RESET}", colored)
	colored = re.sub(r"\[WARN\](.*?)\[/WARN\]", rf"{RED}\1{RESET}", colored)
	colored = re.sub(r"\[VAL\](.*?)\[/VAL\]", rf"{GREEN}\1{RESET}", colored)
	return colored, tts_text


def _search_markdown_context(markdown: str, question: str, max_chars: int = 12000) -> str:
	"""Retrieve relevant Markdown passages with lexical, domain, and safety-aware ranking."""
	if max_chars < 1:
		raise ValueError("max_chars must be a positive integer.")
	if len(markdown) <= max_chars:
		return markdown

	page_matches = list(re.finditer(
		r"(?ms)^<\s*---\s*PAGE\s+(\d+)\s+START\s*---\s*>\s*(.*?)^<\s*---\s*PAGE\s+\1\s+END\s*---\s*>",
		markdown,
	))
	if page_matches:
		pages = [(int(match.group(1)), match.group(2)) for match in page_matches]
	else:
		pages = []
		for section in re.split(r"(?m)(?=^\[Page \d+\]\s*$)", markdown):
			page_match = re.match(r"(?m)^\[Page (\d+)\]\s*$", section)
			page_number = int(page_match.group(1)) if page_match else None
			body = section[page_match.end():] if page_match else section
			if body.strip():
				pages.append((page_number, body))
		if not pages:
			pages = [(None, markdown)]

	chunks: list[tuple[int | None, str]] = []
	for page_number, body in pages:
		for block in re.split(r"\n\s*\n", body.strip()):
			block = block.strip()
			if not block:
				continue
			lines = block.splitlines()
			if all(line.strip().startswith("|") and line.strip().endswith("|") for line in lines):
				header_size = 2 if len(lines) > 1 and re.fullmatch(r"\|[\s:|-]+\|", lines[1].strip()) else 1
				header = lines[:header_size]
				rows = lines[header_size:]
				for start in range(0, max(1, len(rows)), 8):
					chunks.append((page_number, "\n".join(header + rows[start:start + 8])))
			else:
				chunks.extend((page_number, piece) for piece in _split_long_text(block, 1400))

	if not chunks:
		return markdown[:max_chars]

	stop_words = {
		"a", "an", "and", "are", "for", "from", "how", "is", "it", "of",
		"on", "or", "the", "to", "what", "when", "where", "which", "with",
	}
	token_pattern = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
	query_terms = {
		term for term in token_pattern.findall(question.casefold())
		if term not in stop_words
	}
	aliases = {
		"voltage": {"supply", "vdd", "vcc", "vin", "vout", "volt", "ovp", "uvlo"},
		"current": {"amp", "amps", "ma", "ua", "current_sense"},
		"temperature": {"temp", "thermal", "junction", "ambient"},
		"power": {"watt", "watts", "dissipation"},
		"maximum": {"max", "absolute", "rating", "ratings"},
		"minimum": {"min"},
		"safe": {"warning", "caution", "hazard", "limit"},
		"protection": {"ovp", "ocp", "otp", "uvlo"},
	}
	weighted_terms = {term: 1.0 for term in query_terms}
	for term in query_terms:
		for alias in aliases.get(term, set()):
			weighted_terms[alias] = max(weighted_terms.get(alias, 0.0), 0.35)

	chunk_terms = [token_pattern.findall(text.casefold()) for _, text in chunks]
	document_frequency: dict[str, int] = {}
	for terms in chunk_terms:
		for term in set(terms):
			document_frequency[term] = document_frequency.get(term, 0) + 1
	average_length = max(1.0, sum(map(len, chunk_terms)) / len(chunk_terms))
	scores = []
	safety_scores = []
	safety_pattern = re.compile(
		r"\b(?:absolute maximum|maximum ratings?|stress ratings?|recommended operating conditions|"
		r"do not exceed|must not|warning|caution|hazard|permanent damage|over.?voltage|"
		r"over.?current|over.?temperature|protection|shutdown)\b",
		re.IGNORECASE,
	)
	for (_, text), terms in zip(chunks, chunk_terms):
		frequencies: dict[str, int] = {}
		for term in terms:
			frequencies[term] = frequencies.get(term, 0) + 1
		score = 0.0
		for term, query_weight in weighted_terms.items():
			frequency = frequencies.get(term, 0)
			if not frequency:
				continue
			df = document_frequency[term]
			inverse_frequency = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
			length_norm = 1.2 * (0.25 + 0.75 * len(terms) / average_length)
			score += query_weight * inverse_frequency * (frequency * 2.2) / (frequency + length_norm)
		if question.casefold().strip() in text.casefold():
			score += 3.0
		safety_match = safety_pattern.search(text)
		safety_score = 1.0 if safety_match else 0.0
		if safety_match and re.search(
			r"\b(?:absolute maximum|maximum ratings?|stress ratings?|do not exceed|permanent damage)\b",
			text,
			re.IGNORECASE,
		):
			safety_score += 2.0
		scores.append(score + safety_score * 0.35)
		safety_scores.append(safety_score)

	relevant = [index for index in sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True) if scores[index] > 0][:7]
	safety = sorted(
		(index for index, value in enumerate(safety_scores) if value > 0),
		key=lambda index: (safety_scores[index], scores[index]),
		reverse=True,
	)[:3]
	priority = list(dict.fromkeys(relevant + safety))
	if not priority:
		priority = [0]

	selected: set[int] = set()
	used_chars = 0
	for index in priority:
		group = {index}
		if scores[index] > 0:
			group.update(neighbor for neighbor in (index - 1, index + 1) if 0 <= neighbor < len(chunks))
		additions = group - selected
		added_chars = sum(len(chunks[item][1]) + (len(str(chunks[item][0])) + 10 if chunks[item][0] is not None else 0) for item in additions)
		if used_chars + added_chars > max_chars:
			additions = {index} if index not in selected else set()
			added_chars = sum(
				len(chunks[item][1]) + (len(str(chunks[item][0])) + 10 if chunks[item][0] is not None else 0)
				for item in additions
			)
		if used_chars + added_chars <= max_chars:
			selected.update(additions)
			used_chars += added_chars

	excerpts = []
	for index in sorted(selected):
		page_number, text = chunks[index]
		excerpts.append(f"[Page {page_number}]\n{text}" if page_number is not None else text)
	return "\n\n".join(excerpts)


@yaspin(spinner=Spinners.dots, text="Answering Question", timer=True)
def answer_from_md(md_path: str, question: str, speak: bool = False) -> str:
	"""Answer a question using one generated Markdown datasheet summary."""
	path = Path(md_path).expanduser().resolve()
	if not path.is_file():
		raise FileNotFoundError(f"Markdown spec sheet does not exist: {path}")
	md_content = path.read_text(encoding="utf-8")
	if not md_content.strip():
		raise ValueError(f"Markdown spec sheet is empty: {path}")
	if not question.strip():
		raise ValueError("A question is required.")
	search_context = _search_markdown_context(md_content, question)

	# Edit system prompt for answering HERE
	system_prompt = (
		"You are a concise hardware datasheet voice assistant. Answer strictly from the SPEC SHEET.\n"
		"Rules:\n"
		"1. Start with the direct answer in sentence 1. If the asked value is missing, immediately state "
		"'The spec sheet does not state [metric].' and mention at most 1-2 closely related limits.\n"
		"2. Keep the entire reply under short sentences. Never add filler intros ('Based on the provided...'), "
		"speculation about part-number typos, or closing advice ('refer to the datasheet').\n"
		"3. Write plain sentences only—no bullet lists, line breaks, #, or *.\n"
		"4. Always provide the page citation of a fact.\n"
		"5. Wrap EVERY metric name in [VAR]...[/VAR], EVERY danger/max limit in [WARN]...[/WARN], and EVERY normal number/unit in [VAL]...[/VAL] without failure.\n\n"
		"Example 1 (found):\n"
		"The [VAR]maximum drain-source voltage[/VAR] is [WARN]10 V[/WARN] and the [VAR]maximum current[/VAR] is [WARN]25 A[/WARN] (p. 1).\n\n"
		"Example 2 (missing):\n"
		"The spec sheet does not state the [VAR]maximum output voltage[/VAR]. The closest limits listed are a [VAR]maximum D-S voltage[/VAR]"
		" of [WARN]10 V[/WARN] (p. 5) and a [VAR]switching frequency[/VAR] of [VAL]500 kHz[/VAL] (p. 9).\n"
	)

	# LLM processing
	raw_reply = _chat([
		{
			"role": "system",
			"content": system_prompt,
		},
		{
			"role": "user",
			"content": f"""
				SPEC SHEET:\n{search_context}\n\nQUESTION:\n{question}.\n
				Format your answer using [VAR]...[/VAR], [WARN]...[/WARN], and [VAL]...[/VAL] tags and page citations precisely like the examples.\n
				Keep it short, straight to the values and/or confirmation.
			"""
		},
	])
	colored_reply, tts_reply = _format_and_strip(raw_reply)
	print(f"\n{CYAN}[AGENT]{RESET} {colored_reply}\n")
	if speak:
		speak_answer(tts_reply)
	return tts_reply


def answer_from_text(text_src: str, question: str, speak: bool = False) -> str:
	"""Answer a question using raw text as source."""
	if not text_src.strip():
		raise ValueError(f"Source text is empty")
	if not question.strip():
		raise ValueError("A question is required.")

	# Edit system prompt for answering HERE
	system_prompt = (
		"You are a concise hardware datasheet voice assistant. Answer strictly from the SPEC SHEET.\n"
		"Rules:\n"
		"1. Start with the direct answer in sentence 1. If the asked value is missing, immediately state "
		"'The spec sheet does not state [metric].' and mention at most 1-2 closely related limits.\n"
		"2. Keep the entire reply under short sentences. Never add filler intros ('Based on the provided...'), "
		"speculation about part-number typos, or closing advice ('refer to the datasheet').\n"
		"3. Write plain sentences only—no bullet lists, line breaks, #, or *.\n"
		"4. Always provide the page citation of a fact.\n"
		"5. Wrap EVERY metric name in [VAR]...[/VAR], EVERY danger/max limit in [WARN]...[/WARN], and EVERY normal number/unit in [VAL]...[/VAL] without failure.\n\n"
		"Example 1 (found):\n"
		"The [VAR]maximum drain-source voltage[/VAR] is [WARN]10 V[/WARN] and the [VAR]maximum current[/VAR] is [WARN]25 A[/WARN] (p. 1).\n\n"
		"Example 2 (missing):\n"
		"The spec sheet does not state the [VAR]maximum output voltage[/VAR]. The closest limits listed are a [VAR]maximum D-S voltage[/VAR]"
		" of [WARN]10 V[/WARN] (p. 5) and a [VAR]switching frequency[/VAR] of [VAL]500 kHz[/VAL] (p. 9).\n"
	)

	# LLM processing
	raw_reply = _chat([
		{
			"role": "system",
			"content": system_prompt,
		},
		{
			"role": "user",
			"content": f"""
				SPEC SHEET:\n{text_src}\n\nQUESTION:\n{question}.\n
				Format your answer using [VAR]...[/VAR], [WARN]...[/WARN], and [VAL]...[/VAL] tags and page citations precisely like the examples.\n
				Don't forget the '/' to end your tags.
				Keep it short, straight to the values and/or confirmation.
				Don't lie if you can't find a value.
				Get the correct page citation.
			"""
		},
	])
	colored_reply, tts_reply = _format_and_strip(raw_reply)
	print(f"\n{CYAN}[AGENT]{RESET} {colored_reply}\n")
	if speak:
		speak_answer(tts_reply)
	return tts_reply


def build_parser() -> argparse.ArgumentParser:
	"""Create the command-line interface for standalone testing and ingestion."""
	# Archived CLI example: python spec_tool.py ingest --clipboard
	parser = argparse.ArgumentParser(
		prog="spec_tool.py",
		description="Ingest datasheets into cited Markdown and answer questions locally.",
		epilog=(
			"Examples:\n"
			"  python spec_tool.py ingest ./datasheets/sensor.pdf\n"
			"  python spec_tool.py ask ./specs_md/sensor.md \"What is the max voltage?\" --speak"
		),
		formatter_class=argparse.RawDescriptionHelpFormatter,
	)
	subparsers = parser.add_subparsers(dest="cmd", required=True)
	ingest = subparsers.add_parser("ingest", help="Extract and summarize a datasheet.")
	# ingest.add_argument("source", nargs="?", help="PDF, image, text, Markdown, or log file.")
	# ingest.add_argument("--clipboard", action="store_true", help="Read clipboard text or image.")
	ingest.add_argument("source", help="PDF, text, Markdown, or log file.")
	ask = subparsers.add_parser("ask", help="Ask a question about a generated Markdown spec.")
	# ask.add_argument("source", nargs="?", help="PDF, image, text, Markdown, or log file.")
	# ask.add_argument("--clipboard", action="store_true", help="Read clipboard text or image.")
	ask.add_argument("md_file", help="Path to a Markdown spec sheet.")
	ask.add_argument("question", nargs="?", help="Question to answer.")
	ask.add_argument("--voice", action="store_true", help="Record the question from a microphone.")
	ask.add_argument("--speak", action="store_true", help="Speak the answer aloud.")
	return parser


def main(argv: list[str] | None = None) -> int:
	"""Run the CLI and turn operational errors into visible, nonzero exits."""
	parser = build_parser()
	args = parser.parse_args(argv)
	try:
		# if args.cmd == "ingest":
		# 	if args.clipboard == bool(args.source):
		# 		parser.error("Choose exactly one input: a file path or --clipboard.")
		# 	name, raw_text = extract_source(args.source, args.clipboard)
		# 	if len(raw_text.strip()) < 10:
		# 		raise ValueError(f"Not enough readable text was extracted from {name}.")
		# 	output = build_and_audit_md(name, raw_text)
		# 	print(f"{BLUE}[SAVED] {output}{RESET}")
		# 	return 0

		# question = listen_voice() if args.voice else (args.question or "")
		# if not question.strip():
		# 	parser.error("Provide a question or use --voice.")
		# answer_from_md(args.md_file, question, speak=args.speak)
		# return 0

		# question = listen_voice() if args.voice else (args.question or "")
		# if not question.strip():
		# 	parser.error("Provide a question or use --voice.")
		# _, raw_text = extract_source(args.source, args.clipboard)
		# print(raw_text)
		# answer_from_text(raw_text, question, speak=args.speak)
		# return 0
		if args.cmd == "ingest":
			# Extracting raw text
			name, raw_text = extract_source(args.source, from_clipboard=False)
			if len(raw_text.strip()) < 10:
				raise ValueError(f"Not enough readable text was extracted from {name}.")
			output = build_and_audit_md(name, raw_text)
			return 0

		# Getting Question
		question = listen_voice() if args.voice else (args.question or "")
		if not question.strip():
			parser.error("Provide a question or use --voice.")
		
		# LLM Answers here
		answer_from_md(args.md_file, question, speak=args.speak)
		return 0
	except (OSError, ValueError, RuntimeError, ImportError) as exc:
		print(f"{RED}[ERROR] {exc}{RESET}", file=sys.stderr)
		return 1


if __name__ == "__main__":
	raise SystemExit(main())
