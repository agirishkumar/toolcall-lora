# toolcall-lora

Fine-tuning a 0.6B-parameter language model to call tools, on one 6 GB laptop GPU, and serving it with vLLM.

- **Model:** Qwen3-0.6B with a LoRA adapter (rank 16, 10.1 M trainable parameters), LoRA written from scratch
- **Data:** 9,868 ToolACE conversations, one epoch, 53 minutes on an RTX 3060 Laptop (peak 4.7 GB)
- **Result:** picking the right tool out of several rose from **77.0 % to 87.0 %**
- **Trained adapter:** [Asuran9/qwen3-0.6b-toolcall-lora](https://huggingface.co/Asuran9/qwen3-0.6b-toolcall-lora) on
  Hugging Face, ready to load with PEFT or vLLM
- **Cost, and the fix:** plain instruction following fell by 8.3 points; routing only tool requests to the adapter
  removes the loss

## Accuracy

![Accuracy before and after](results/accuracy.png)

| Test | Items | Base | Adapter for everything | Adapter for tool requests only |
|---|---|---|---|---|
| BFCL multiple (pick the right tool) | 200 | 77.0 % | **87.0 %** | **87.0 %** |
| BFCL simple (one tool offered) | 400 | 83.0 % | 85.2 % | 85.0 % |
| BFCL irrelevance (make no call) | 240 | 88.3 % | 88.8 % | 89.2 % |
| BFCL, all items | 840 | 83.1 % | 86.7 % | 86.7 % |
| IFEval, strict, per prompt | 541 | 58.4 % | **50.1 %** | 59.3 % |

Adapter against base, paired by question:

| Test | Change in points (95 % interval) | Exact McNemar p |
|---|---|---|
| BFCL multiple | +10.0 (+4.5 to +15.5) | 0.0005 |
| BFCL simple | +2.2 (−0.8 to +5.2) | 0.19 |
| BFCL irrelevance | +0.4 (−2.9 to +3.8) | 1.0 |
| BFCL, all items | +3.6 (+1.4 to +5.7) | 0.0016 |
| IFEval | −8.3 (−12.0 to −4.6) | < 0.0001 |

**What changed.** The base model often answers from memory when it should call a tool ("The capital of Brazil is
Brasília"). After training those cases fell from 17 to 8, and wrong argument values from 18 to 13, on the 200
*multiple* items.

**What broke.** Every training example offers tools, so plain-text behaviour was never rehearsed. Answers without
tools became longer (251 to 433 tokens on average) and hit the length limit more often (26 to 74 of 541).

**The fix.** vLLM holds the base model and the adapter in one server. [`tcl/route.py`](tcl/route.py) sends a request to
the adapter only when it offers tools. Both gains survive: 87.0 % on *multiple* and 59.3 % on IFEval.

## Serving

![Throughput and latency](results/serving.png)

Output tokens per second (time to first token, 95th percentile):

| Concurrent requests | Base | Fine-tuned, merged | Fine-tuned, adapter |
|---|---|---|---|
| 1 | 183 (41 ms) | 177 (43 ms) | 110 (53 ms) |
| 4 | 548 (94 ms) | 529 (96 ms) | 383 (105 ms) |
| 16 | 1,359 (285 ms) | 1,310 (272 ms) | 1,027 (351 ms) |
| 32 | 1,698 (507 ms) | 1,637 (516 ms) | 1,341 (639 ms) |
| 64 | 1,747 (1,094 ms) | 1,722 (1,104 ms) | 1,309 (2,223 ms) |

- **Batching pays up to 32 requests:** 9.3× the tokens per second of one request at a time. At 64 the GPU is full, so extra
  requests only wait.
- **Serving the adapter separately costs 21 to 40 % of throughput**, because its matrices are applied on every token.
- **Merging it into the weights removes that cost** (within 4 % of base) and keeps the accuracy: 86.0 / 85.2 / 89.2 % on
  BFCL multiple / simple / irrelevance. A merged model cannot be switched off per request, though.
- **Routing keeps plain traffic fast:** the base model runs within 4 % of full speed while the adapter is loaded.

So: merge for a server that only calls tools; keep the adapter and route for mixed traffic.

Each request streams exactly 64 tokens from BFCL prompts, the same mix at every level, with prefix caching off and the
GPU cooled to 62 °C before each level. One run per level.

## How it works

| File | What it does |
|---|---|
| [`tcl/lora.py`](tcl/lora.py) | LoRA from scratch: inject, train, merge, and save in PEFT's format so vLLM loads it directly |
| [`tcl/prepare.py`](tcl/prepare.py) | Parses ToolACE's call syntax strictly, checks calls against their schemas, removes overlap with the tests |
| [`tcl/train.py`](tcl/train.py) | Training loop: loss on the answer only, length-grouped batches, partial gradient checkpointing |
| [`tcl/evaluate.py`](tcl/evaluate.py) | BFCL and IFEval through vLLM's OpenAI-compatible API |
| [`tcl/compare.py`](tcl/compare.py) | Paired bootstrap intervals and exact McNemar tests |
| [`tcl/bench_serving.py`](tcl/bench_serving.py) | Streaming latency and throughput at rising concurrency |

Choices that mattered:

- **The training text is exactly what the server renders.** A test checks it token for token against the chat template.
- **The test sets were never used for tuning.** One configuration was trained; its checkpoint was chosen on 400 held-out
  ToolACE examples. Training questions similar to a BFCL question, or offering a function with a BFCL name, were
  removed (119 rows, all by function name).
- **Fitting 6 GB.** Computing the adapter in bf16 with fp32 weights, and checkpointing every second layer, brought the
  largest batch to 4.6 GB. Training runs the largest batches first, so a memory failure shows up in seconds.

## Reproduce

```bash
uv sync
./scripts/get_data.sh
uv run python -m tcl.prepare data/toolace.json
uv run python -m tcl.train --train data/train.jsonl --val data/val.jsonl --out runs/toolace_s0
uv run python -m tcl.evaluate --out results/base
uv run python -m tcl.evaluate --adapter toolace=runs/toolace_s0/adapter --out results/toolace_s0
uv run python -m tcl.compare results/base results/toolace_s0
uv run pytest
```

Run from the repository root. For the serving benchmark, start `uv run python -m tcl.serve --no-prefix-cache`, then run
`uv run python -m tcl.bench_serving --url http://127.0.0.1:8011 --out results/serving_base.json`.

## Limits

- One training seed and one configuration, so the gain's variation between training runs is unknown.
- The BFCL scorer re-implements the official rules and covers three single-turn categories. Scores compare models
  inside this repository, not with the public leaderboard.
- Batched greedy decoding in vLLM is not bit-exact. Repeating the base model moved BFCL categories by at most one
  item and IFEval by about one point.
- Multi-turn tool use and several calls per request are not evaluated.

## Credits

[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE),
[BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html), [IFEval](https://huggingface.co/datasets/google/IFEval)
(checkers vendored in `third_party/`, Apache-2.0), [vLLM](https://github.com/vllm-project/vllm).
