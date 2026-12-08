# DASVASST

DASVASST, short for **Datasheet-Summarizing Voice Assistant**, is a program which utilizes a locally run LLM to answer the users' questions on technical documentation through *voice commands*.  

It is an **AI-powered search tool** that allows engineers to locally look-up information within *dense technical documents* while their hands are busy with other tasks.

The program also acts as a blazingly *fast* and *accurate* summarizer for those who are comfortable with the terminal. 

```text
██████╗  █████╗  ██████╗██╗   ██╗ █████╗  ██████╗ ██████╗████████╗
██╔══██╗██╔══██╗██╔════╝██║   ██║██╔══██╗██╔════╝██╔════╝╚══██╔══╝
██║  ██║███████║╚█████╗ ██║   ██║███████║╚█████╗ ╚█████╗    ██║
██║  ██║██╔══██║ ╚═══██╗╚██╗ ██╔╝██╔══██║ ╚═══██╗ ╚═══██╗   ██║
██████╔╝██║  ██║██████╔╝ ╚████╔╝ ██║  ██║██████╔╝██████╔╝   ██║
╚═════╝ ╚═╝  ╚═╝╚═════╝   ╚═══╝  ╚═╝  ╚═╝╚═════╝ ╚═════╝    ╚═╝
```
                                            

## Features

### Speech Recognition and TTS
- Full *voice command* implementation, everything can be done through only speech.
- Configurable TTS answers.

### LLM Actions
- Technical document **ingestion**, which processes them into markdown for LLM's to read easily.
- **Asking** the LLM questions about information within ingested documents.
	- Accurate *page citations*.
	- Quick, un-bloated, easy-to-understand answers.

## Design Decisions
This section covers the several challenges and decision decisions the author has encountered throughout development.
The contents are purely educational for those who would like to build a similar project or are curious about the technical challenges of the project.

The program utilizes 5 types of AI:

| Type of AI                       | Model Family    | Role                                                  |
| -------------------------------- | --------------- | ----------------------------------------------------- |
| Large Language Model (LLM)       | Qwen            | processes the user's commands to do actions           |
| Speech-to-Text (ASR)             | Whisper         | transcribes the user's speech into text commands      |
| Voice Activity Detection (VAD)   | SIlero VAD      | detects when human speech has started/ended           |
| Text-to-Speech (TTS)             | Piper TTS       | outputting information for the user through speech    |
| Neural Machine Translation (NMT) | Argos Translate | translates datasheets of foreign languages to English |

`qwen3:4b-instruct` is the LLM used as it provides a good balance between accuracty and inference speed. Weaker models such as `qwen2.5:3b` were used early in development with mixed results.

`faster-whisper-small` is used for ASR, whose output, given to Qwen, is responsible for running the program's commands, mainly file **ingestion** and **answering** questions.

Whisper shows its confidence to Qwen, allowing the Voice-Assistant to ask for *clarification* to avoid unintended comamnd execution. Silero VAD, which comes packaged with Whisper, is also used independently as a lightweight model to detect the start and end of human speech.

*By default*, the program itself constantly asks the user to confirm commands before executing them. Despite being a safety precaution, if the user deems this feature unnecessary, it can be disabled by setting `CONFIRM_ACTIONS` to `FALSE` within `spec_agent.py`'s configs section.

The `pymupdf4llm` package is used during **ingestion** to process document text, converting them into markdown while preserving elemets such as lists and tables to allow LLM's to cleanly navigate through the information.
Despite this, cases where markdown file actually exceeds the **context window** of the LLM is not uncommon, especially for microcontroller datasheets. This is why before being processed by the LLM, the text is first filtered by page using a normal deterministic filter. This also speeds up effective infererence, as unrelated pages are completedly omitted.

Due to how heavy LLM's are, Qwen Does have a **cold-start** issue. The first time you ask it a question on a document it never read before, it may take upwards of *30 seconds* instead of the usual sub-10 second speeds I have observed using my machine. This also gets reset whenever the local Ollama server gets reset, so do expect to wait a bit.


## Setup
The program requires Python 3.10 or later.

Setup can either be done manually, or by using the available *setup scripts* in the `/setup` directory:
- `setup.ps1` for Windows.
- `setup.sh` for Linux/macOS 

For manual setup, follow the steps below. make sure to do execute these within the **root of the repository**.

Install the packages in `requirements.txt`.
```shell
python -m pip install -r requirements.txt
```

The requirements would have already installed the [Ollama](https://ollama.com/) Python library, but not the server itself. Install it with:
```shell
curl -fsSL https://ollama.com/install.sh | sh
```

Go ahead and download `qwen3:4b-instruct` as it is the default LLM used in the project:
```shell
ollama pull qwen3:4b-instruct
```

So far, changing configs or models requires you to *modify* the script itself.
Whether because of perforamance issues, you can use a different model by changing `DATASHEET_LLM_MODEL`.

Open up python and execute the folowing to get the NMT model:
```python
import argostranslate.package
argostranslate.package.update_package_index()
available = argostranslate.package.get_available_packages()
# Example: install Chinese ('zh') to English ('en')
pkg = next(p for p in available if p.from_code == "zh" and p.to_code == "en")
argostranslate.package.install_from_path(pkg.download())
```

Still within the root of the repo, execute these commands to get the voice models:
```shell
mkdir -p ./models/voices
wget -P ./models/voices https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget -P ./models/voices https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

You should be all setup now.

## Usage

Before executing any scripts, you should be familiar with the placement of documents withing the program:
- Place your technical documentation into the `/inputs` directory.
- When processed, documentation gets converted to markdown and placed into `/specs_md`.

![dasvasst_input.gif](assets/dasvasst_input.gif)

___
Using the main **Voice-Agent** version only requires executing the `spec_agent.py` script like shown below:
```shell
python spec_agent.py
```
At which point, regular operation will be a breeze as **DaSVAsst** recognizes commands in natural human language.
Just start your command using the `CALLOUT` word, which is *"computer"* by default.

==EXAMPLE GIF HERE==
___
A **Text-Only** version of the program without voice inputs is also available as `spec_tool.py`.
Although running it as a main executable was originally for testing, use the command below the pull-up the help menu:
```shell
python spec_tool.py -h
```
It has the same basic functionality as the voice-agent version and for some users, they may find it faster to use it this way.

![dasvasst_spectool.gif](assets/dasvasst_spectool.gif)

Below are some generic use-case examples:
```shell
python spec_tool.py ingest inputs/component.pdf
python spec_tool.py ask specs_md/component.md "What is the maximum supply voltage?"
python spec_tool.py ask specs_md/component.md --voice --speak
python spec_tool.py ingest --clipboard
```