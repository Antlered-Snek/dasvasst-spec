# Datasheet Reader

The project has two entry points:

- `spec_agent.py` listens for the configured wake phrase (default: **“computer”**) and routes voice commands.
- `spec_tool.py` ingests files or answers questions directly from a terminal.

Voice-agent settings are at the top of `spec_agent.py`. By default, commands require a
spoken yes/no confirmation and responses are spoken aloud. The agent records until
trailing silence, with a 15-second maximum utterance by default. Adjust
`CONFIRM_ACTIONS`, `SPEAK_RESPONSES`, `MAX_UTTERANCE_SEC`, `PRE_ROLL_SEC`,
`FRAME_SEC`, and `SILENCE_STOP_SEC` there to change those behaviors. Unclear requests
prompt for clarification and listen for a follow-up rather than running an action.

## Setup

Use Python 3.10 or later, install the packages in `requirements.txt`, and install
[Ollama](https://ollama.com/). Start Ollama and download the default model:

```sh
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

Set `DATASHEET_LLM_MODEL` to use a different model already available in Ollama.
Voice input and output require a working microphone and audio device.
Non-English source files also need the matching Argos Translate language pair installed.

## Use

Put source files in `inputs/` (it is created automatically) and run:

```sh
python3 spec_tool.py ingest inputs/component.pdf
python3 spec_tool.py ask specs_md/component.md "What is the maximum supply voltage?"
python3 spec_tool.py ask specs_md/component.md --voice --speak
python3 spec_tool.py ingest --clipboard
python3 spec_agent.py
```

Supported input types are PDF, common image formats, TXT, Markdown, and LOG.
Files passed from elsewhere are copied into `inputs/`. Generated summaries are
written to `specs_md/`; both directories live beside the scripts, independent of
the current terminal directory. Whisper caches and the bundled Piper voice are kept
under `models/` (`models/whisper/` and `models/voices/`).
PDF page numbers are retained for citations.

The local model must be running in Ollama before ingestion or question answering.
Scanned PDFs without selectable text currently need OCR'd images or text before
ingestion.
