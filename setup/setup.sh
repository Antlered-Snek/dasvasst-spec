#!/usr/bin/env bash
set -euo pipefail

# Move to project root (parent of setups/) regardless of where the script was called from
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Install Requirements
python -m pip install -r requirements.txt

# Pull Ollama model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:4b-instruct

# Install Argos Translate model (zh -> en)
python3 - <<'EOF'
import argostranslate.package

argostranslate.package.update_package_index()
available = argostranslate.package.get_available_packages()
pkg = next(p for p in available if p.from_code == "zh" and p.to_code == "en")
argostranslate.package.install_from_path(pkg.download())
EOF

# Download Piper voice model
mkdir -p ./models/voices
wget -nc -P ./models/voices https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget -nc -P ./models/voices https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

# Making Input and Ouput DIrectories
mkdir -p ./inputs
mkdir -p ./specs_md

# Setup required because the models themselves are too big