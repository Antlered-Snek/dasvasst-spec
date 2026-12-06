import json
import unittest
from unittest.mock import patch

import spec_agent


class NaturalCommandTests(unittest.TestCase):
	def test_natural_language_request_routes_to_matching_file(self):
		input_path = "/workspace/inputs/sensor.pdf"
		plan = {
			"action": "ingest_file",
			"path": input_path,
			"confidence": 0.96,
		}
		response = {"message": {"content": json.dumps(plan)}}

		with patch("spec_agent.ollama.chat", return_value=response):
			result = spec_agent.route_command(
				"Could you take a look at the sensor datasheet for me?",
				[],
				[input_path],
			)

		self.assertEqual(result["action"], "ingest_file")
		self.assertEqual(result["path"], input_path)

	def test_low_confidence_is_a_clarification_not_an_action(self):
		plan = {
			"action": "ingest_clipboard",
			"confidence": 0.42,
		}
		with patch("spec_agent.ollama.chat", return_value={"message": {"content": json.dumps(plan)}}):
			result = spec_agent.route_command("Can you check this?", [], [])

		self.assertEqual(result["action"], "clarify")
		self.assertTrue(result["message"])

	def test_unknown_file_is_not_ingested_even_with_high_confidence(self):
		plan = {
			"action": "ingest_file",
			"path": "/outside/private.pdf",
			"confidence": 0.99,
		}
		with patch("spec_agent.ollama.chat", return_value={"message": {"content": json.dumps(plan)}}):
			result = spec_agent.route_command("Process my PDF", [], [])

		self.assertEqual(result["action"], "clarify")

	def test_non_finite_confidence_is_not_accepted(self):
		plan = {
			"action": "ingest_clipboard",
			"confidence": float("nan"),
		}
		with patch("spec_agent.ollama.chat", return_value={"message": {"content": json.dumps(plan)}}):
			result = spec_agent.route_command("Process the clipboard", [], [])

		self.assertEqual(result["action"], "clarify")

	def test_malformed_router_response_asks_instead_of_acting(self):
		with patch("spec_agent.ollama.chat", return_value={"message": {"content": "not json"}}):
			result = spec_agent.route_command("Do the thing", [], [])

		self.assertEqual(result["action"], "clarify")


class VoiceInteractionTests(unittest.TestCase):
	def test_parse_confirmation_handles_yes_no_and_ambiguous_responses(self):
		self.assertIs(spec_agent.parse_confirmation("Yes, go ahead."), True)
		self.assertIs(spec_agent.parse_confirmation("No, not now."), False)
		self.assertIsNone(spec_agent.parse_confirmation("What did you say?"))

	def test_confirmation_uses_configured_recording_time(self):
		plan = {"action": "ingest_clipboard"}
		with (
			patch.object(spec_agent, "CONFIRM_ACTIONS", True),
			patch.object(spec_agent, "communicate"),
			patch.object(spec_agent, "record_utterance", return_value=object()) as record,
			patch.object(spec_agent, "transcribe", return_value="yes"),
		):
			confirmed = spec_agent.confirm_plan(plan)

		self.assertTrue(confirmed)
		record.assert_called_once_with(max_sec=spec_agent.CONFIRMATION_CHUNK_SEC)

	def test_unclear_confirmation_does_not_execute(self):
		plan = {"action": "ingest_clipboard"}
		with (
			patch.object(spec_agent, "CONFIRM_ACTIONS", True),
			patch.object(spec_agent, "MAX_CONFIRMATION_ATTEMPTS", 1),
			patch.object(spec_agent, "communicate"),
			patch.object(spec_agent, "record_utterance", return_value=object()),
			patch.object(spec_agent, "transcribe", return_value="maybe"),
		):
			confirmed = spec_agent.confirm_plan(plan)

		self.assertFalse(confirmed)

	def test_clarification_listens_for_followup_without_wake_phrase(self):
		first_plan = {"action": "clarify", "message": "Which file should I process?"}
		final_plan = {
			"action": "ingest_file",
			"path": "/workspace/inputs/sensor.pdf",
			"confidence": 0.94,
		}
		with (
			patch.object(spec_agent, "route_command", side_effect=[first_plan, final_plan]) as route,
			patch.object(spec_agent, "communicate"),
			patch.object(spec_agent, "record_utterance", return_value=object()) as record,
			patch.object(spec_agent, "transcribe", return_value="The sensor PDF."),
		):
			result = spec_agent.clarify_command("Please process a datasheet", [], [final_plan["path"]])

		self.assertEqual(result["action"], "ingest_file")
		record.assert_called_once_with(max_sec=spec_agent.CLARIFICATION_CHUNK_SEC)
		self.assertEqual(route.call_args.args[3], [{"assistant": first_plan["message"], "user": "The sensor PDF."}])

	def test_no_clarification_reply_returns_without_action(self):
		with (
			patch.object(
				spec_agent,
				"route_command",
				return_value={"action": "clarify", "message": "Which file should I process?"},
			),
			patch.object(spec_agent, "communicate"),
			patch.object(spec_agent, "record_utterance", return_value=object()),
			patch.object(spec_agent, "transcribe", return_value=""),
		):
			result = spec_agent.clarify_command("Process a datasheet", [], [])

		self.assertEqual(result["action"], "clarify")

	def test_confirmation_can_be_disabled_in_config(self):
		with (
			patch.object(spec_agent, "CONFIRM_ACTIONS", False),
			patch.object(spec_agent, "communicate") as communicate,
			patch.object(spec_agent, "record_utterance") as record,
		):
			confirmed = spec_agent.confirm_plan({"action": "ingest_clipboard"})

		self.assertTrue(confirmed)
		communicate.assert_not_called()
		record.assert_not_called()


if __name__ == "__main__":
	unittest.main()
