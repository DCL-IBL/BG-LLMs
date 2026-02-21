#!/bin/bash

git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
python3 -m venv buf_env
source buf_env/bin/activate
pip3 install -r requirements/requirements-convert_hf_to_gguf.txt

pip3 install huggingface_hub
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='jkralev/dcl_tinyllama_bg_sentence', local_dir='dcl_tinyllama_bg_sentence')
"

python3 convert_hf_to_gguf.py dcl_tinyllama_bg_sentence --outfile dcl_tinyllama_bg_sentence.gguf --outtype f16
