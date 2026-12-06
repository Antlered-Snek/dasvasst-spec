import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import spec_tool


class SourceChunkTests(unittest.TestCase):
	def test_long_pdf_page_is_split_without_losing_page_citation(self):
		chunks = spec_tool.split_source_text(
			"[Page 12]\n" + ("Voltage limit is 5.5 V. " * 8),
			max_chars=40,
		)

		self.assertGreater(len(chunks), 1)
		self.assertTrue(all(chunk.startswith("[Page 12]") for chunk in chunks))

	def test_multiple_pages_keep_their_own_numbers(self):
		chunks = spec_tool.split_source_text("[Page 2]\nMax voltage: 5 V.\n\n[Page 9]\nMax current: 2 A.")

		self.assertEqual(len(chunks), 2)
		self.assertTrue(chunks[0].startswith("[Page 2]"))
		self.assertTrue(chunks[1].startswith("[Page 9]"))

	def test_extracts_content_under_expected_sections(self):
		sections = spec_tool._extract_section_bodies(
			"## 1. CRITICAL Constraints\n- Limit (p. 1)\n"
			"### Electrical\n- Keep nested details\n"
			"## Audit Notes\n- Checked page 1\n"
		)

		self.assertEqual(sections["critical"], ["- Limit (p. 1)", "### Electrical", "- Keep nested details"])
		self.assertEqual(sections["audit"], ["- Checked page 1"])

	def test_citations_are_taken_from_source_not_model_text(self):
		lines = spec_tool._apply_source_citation(
			["- Limit (p. 99)", "- **Audit Status:** PASS"], "(p. 4)"
		)

		self.assertEqual(lines, ["- Limit (p. 4)"])

	def test_external_source_is_copied_into_input_folder(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			source = Path(temp_dir) / "sensor.txt"
			source.write_text("A datasheet source with enough content.", encoding="utf-8")
			input_dir = Path(temp_dir) / "inputs"
			input_dir.mkdir()
			with patch.object(spec_tool, "INPUT_DIR", input_dir):
				copied = spec_tool._copy_input(source)

			self.assertEqual(copied.parent, input_dir)
			self.assertEqual(copied.read_text(encoding="utf-8"), source.read_text(encoding="utf-8"))

	def test_pdf_extraction_labels_original_page_numbers(self):
		class FakePage:
			def extract_text(self):
				return "Maximum voltage is 5 V."

		class FakeReader:
			pages = [FakePage(), FakePage()]

		with tempfile.TemporaryDirectory() as temp_dir:
			source = Path(temp_dir) / "device.pdf"
			source.touch()
			with patch("pypdf.PdfReader", return_value=FakeReader()):
				with patch.object(spec_tool, "_copy_input", return_value=source):
					name, text = spec_tool.extract_source(str(source), from_clipboard=False)

		self.assertEqual(name, "device.pdf")
		self.assertIn("[Page 1]\nMaximum voltage is 5 V.", text)
		self.assertIn("[Page 2]\nMaximum voltage is 5 V.", text)

	def test_summary_writes_citation_from_actual_page(self):
		audited = (
			"## 1. CRITICAL Constraints\n- Maximum voltage is 5 V. (p. 99)\n"
			"## 2. HIGH Importance\n- Not specified.\n"
			"## 3. MEDIUM / Reference Notes\n- Not specified.\n"
			"## Audit Notes\n- Checked the voltage. (p. 99)\n**Audit Status:** PASS"
		)
		with tempfile.TemporaryDirectory() as temp_dir:
			with patch.object(spec_tool, "OUT_DIR", Path(temp_dir)):
				with patch.object(spec_tool, "_normalize_language", return_value=("en", "[Page 4]\nMaximum voltage is 5 V.")):
					with patch.object(spec_tool, "_chat", side_effect=["draft", audited]):
						output = Path(spec_tool.build_and_audit_md("device.pdf", "[Page 4]\nMaximum voltage is 5 V."))
			result = output.read_text(encoding="utf-8")

		self.assertIn("Maximum voltage is 5 V. (p. 4)", result)
		self.assertNotIn("(p. 99)", result)

	def test_incomplete_audit_retains_draft_and_is_reported(self):
		draft = (
			"## 1. CRITICAL Constraints\n- Maximum voltage is 5 V.\n"
			"## 2. HIGH Importance\n- Not specified.\n"
			"## 3. MEDIUM / Reference Notes\n- Not specified.\n"
			"## Audit Notes\n- Draft checked."
		)
		audit = "## Audit Notes\n- Found a draft omission."
		with tempfile.TemporaryDirectory() as temp_dir:
			with patch.object(spec_tool, "OUT_DIR", Path(temp_dir)):
				with patch.object(spec_tool, "_normalize_language", return_value=("en", "[Page 4]\nMaximum voltage is 5 V.")):
					with patch.object(spec_tool, "_chat", side_effect=[draft, audit]):
						output = Path(spec_tool.build_and_audit_md("device.pdf", "[Page 4]\nMaximum voltage is 5 V."))
			result = output.read_text(encoding="utf-8")

		self.assertIn("- **Audit Status:** AUDIT_INCOMPLETE", result)
		self.assertIn("Maximum voltage is 5 V. (p. 4)", result)
		self.assertIn("Audit response omitted summary sections", result)


if __name__ == "__main__":
	unittest.main()
