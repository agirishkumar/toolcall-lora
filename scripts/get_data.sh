#!/usr/bin/env bash
# Fetch the model (1.5 GB) into the Hugging Face cache, and the training and test sets (about 70 MB) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets
mkdir -p data/bfcl/possible_answer
get() { [ -s "$2" ] || curl -fL --retry 3 -sS -o "$2" "$1"; }
get $HF/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json data/toolace.json
echo "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e  data/toolace.json" | sha256sum -c
B=$HF/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main
for c in simple multiple irrelevance; do get $B/BFCL_v3_$c.json data/bfcl/BFCL_v3_$c.json; done
for c in simple multiple; do get $B/possible_answer/BFCL_v3_$c.json data/bfcl/possible_answer/BFCL_v3_$c.json; done
get $HF/google/IFEval/resolve/main/ifeval_input_data.jsonl data/ifeval_input_data.jsonl
mkdir -p data/dolly  # plain prompts with no tools, CC BY-SA 3.0
get $HF/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl data/dolly/databricks-dolly-15k.jsonl
echo "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec  data/dolly/databricks-dolly-15k.jsonl" | sha256sum -c
uv run python -c "import nltk; nltk.download('punkt', download_dir='data/nltk_data', quiet=True)"
uv run hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
