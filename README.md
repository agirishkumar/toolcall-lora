# toolcall-lora

Fine-tuning a 0.6B-parameter language model to call tools, on one 6 GB laptop GPU, and serving it with vLLM.

- **Model:** Qwen3-0.6B with a LoRA adapter (rank 16, 10.1 M trainable parameters), LoRA written from scratch
- **Data:** 9,868 ToolACE conversations, one epoch, 53 minutes on an RTX 3060 Laptop (peak 4.7 GB)
- **Result:** picking the right tool out of several rose from **77.0 % to 87.0 %**
- **Trained adapter:** [Asuran9/qwen3-0.6b-toolcall-lora](https://huggingface.co/Asuran9/qwen3-0.6b-toolcall-lora) on
  Hugging Face, ready to load with PEFT or vLLM
- **Cost:** plain instruction following fell by 8.3 points
- **Two fixes:** routing only tool requests to the adapter removes the loss. Retraining with a penalty on drifting
  from the base model on plain prompts gives **one merged model** that keeps the tool gain, stays within 1.7 points of
  the base model on plain instructions, and serves at base speed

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

| Concurrent requests | Base | Fine-tuned, merged | Fine-tuned, adapter | Anchored, merged |
|---|---|---|---|---|
| 1 | 183 (41 ms) | 177 (43 ms) | 110 (53 ms) | 185 (43 ms) |
| 4 | 548 (94 ms) | 529 (96 ms) | 383 (105 ms) | 549 (92 ms) |
| 16 | 1,359 (285 ms) | 1,310 (272 ms) | 1,027 (351 ms) | 1,358 (273 ms) |
| 32 | 1,698 (507 ms) | 1,637 (516 ms) | 1,341 (639 ms) | 1,708 (481 ms) |
| 64 | 1,747 (1,094 ms) | 1,722 (1,104 ms) | 1,309 (2,223 ms) | 1,767 (1,074 ms) |

- **Batching pays up to 32 requests:** 9.3× the tokens per second of one request at a time. At 64 the GPU is full, so extra
  requests only wait.
- **Serving the adapter separately costs 21 to 40 % of throughput**, because its matrices are applied on every token.
- **Merging it into the weights removes that cost** (within 4 % of base) and keeps the accuracy: 86.0 / 85.2 / 89.2 % on
  BFCL multiple / simple / irrelevance. A merged model cannot be switched off per request, though.
- **Routing keeps plain traffic fast:** the base model runs within 4 % of full speed while the adapter is loaded.

So: merge for a server that only calls tools; keep the adapter and route for mixed traffic. The anchored adapter
[below](#one-model-for-both-jobs) is built to be merged for mixed traffic too; merged, it runs within 2 % of base at
every level. The chart leaves it out because its line would sit on the base model's.

Each request streams exactly 64 tokens from BFCL prompts, the same mix at every level, with prefix caching off and the
GPU cooled to 62 °C before each level. One run per level.

## What each part of the adapter does

![Each layer group's share of the adapter's effect](results/ablation.png)

[`tcl/ablate.py`](tcl/ablate.py) switches parts of the trained adapter off and measures the model again. The 28 layers
are cut into four groups of seven, and all 16 on/off combinations are evaluated. The chart shows each group's Shapley
share of the whole adapter's effect, with 95 % intervals from resampling the test items.

| Adapter switched on in layers | BFCL multiple | BFCL irrelevance | IFEval | IFEval answer length |
|---|---|---|---|---|
| none (the base model) | 76.0 % | 88.8 % | 58.0 % | 247 tokens |
| 0–6 only | 88.0 % | 79.6 % | 55.5 % | 284 |
| 7–13 only | 88.0 % | 86.7 % | 54.2 % | 324 |
| 14–20 only | 80.0 % | 90.4 % | 55.1 % | 366 |
| 21–27 only | 78.0 % | 88.3 % | 58.0 % | 225 |
| 0–13 | 88.5 % | 83.8 % | 56.2 % | 338 |
| 0–20 | 88.0 % | 88.8 % | 49.4 % | 508 |
| all 28 | 87.0 % | 89.2 % | 48.2 % | 440 |

- **Picking the right tool is learned early, and twice.** Layers 0–6 alone give the whole gain, and so do layers 7–13
  alone. The second half adds almost nothing to it.
- **The early layers also call too eagerly.** With only layers 0–6 on, the model calls a tool in 20 % of the cases
  where none fits, against 11 % for the base model. Layers 14–20 take that back.
- **Layers 14–20 also do the most harm to plain answers.** They carry the largest share of the IFEval loss and of the
  extra answer length (123 of the 193 added tokens).
- **So dropping layers moves the trade-off and does not remove it.** Keeping layers 0–13 keeps the tool gain and cuts
  the IFEval loss from 9.8 points to 1.8, but gives up 5.4 points of holding back (interval 2.9 to 8.3).

The split by module type shows the same redundancy: the attention matrices alone reach 88.5 % on *multiple*, and the
MLP matrices alone reach 89.0 %.

This map was measured on the test sets, so nothing was chosen from it. The same 18 variants were also scored with two
numbers that need no test set: the tool-calling loss on 400 held-out training examples, and the KL divergence from the
base model on 300 held-out plain prompts.

- **The KL on plain prompts ranks the variants much as IFEval does** (Spearman −0.76). It is zero for the base model
  and 0.115 nats per token for the whole adapter.
- **The held-out loss follows the overall BFCL score (−0.69) but not *multiple* (−0.14).** The loss keeps falling as
  layers are switched on (0.19 with layers 0–6, 0.11 with all), long after *multiple* has stopped improving.
- **Chosen by those two numbers alone, the best cut is the MLP matrices only:** 89.0 % on *multiple*, 85.0 % on
  *irrelevance* and 55.5 % on IFEval. It is the baseline a retrained adapter has to beat.

## One model for both jobs

![Base, the first adapter, and the adapter trained with the anchor](results/anchored.png)

Routing needs the adapter served beside the base model, and tool requests then run 21 to 40 % slower. The other way
is an adapter that changes nothing when no tool is offered, so that it can be merged into the weights.

**Method.** [`tcl/plain.py`](tcl/plain.py) takes 2,287 prompts without tools from databricks-dolly-15k and has the
base model answer them. Every training step then adds one batch of these, on which the adapted model's next-token
distribution is pulled towards the base model's (KL divergence, weight 1). The base model is the same network with
the adapters switched off, so no second copy sits in memory. Everything else is the first run's configuration.

| Test | Base | First adapter | Anchored adapter, merged | Against base (95 % interval) | p |
|---|---|---|---|---|---|
| BFCL multiple | 77.0 % | 87.0 % | **87.0 %** | +10.0 (+5.0 to +15.5) | 0.0003 |
| BFCL simple | 83.0 % | 85.2 % | 84.8 % | +1.8 (−1.0 to +4.8) | 0.30 |
| BFCL irrelevance | 88.3 % | 88.8 % | 90.4 % | +2.1 (−0.8 to +5.4) | 0.30 |
| BFCL, all items | 83.1 % | 86.7 % | 86.9 % | +3.8 (+1.8 to +5.8) | 0.0004 |
| IFEval, strict, per prompt | 58.4 % | 50.1 % | **56.7 %** | −1.7 (−4.4 to +1.1) | 0.29 |

- **The tool gain is intact.** *Multiple* stays at 87.0 %, and the held-out tool-calling loss is 0.109 against 0.108.
- **Most of the plain-instruction loss is gone.** IFEval is 6.7 points above the first adapter (+3.0 to +10.4,
  p = 0.0006). The 1.7 points left against base cannot be told from zero and are inside the run-to-run variation, but
  a loss of up to 4.4 points is not ruled out.
- **Answers are close to their old length:** 294 tokens on average (base 251, first adapter 433), and 40 of 541 hit
  the length limit (base 26, first adapter 74).
- **The drift itself fell 22-fold:** the KL from the base model on held-out plain prompts went from 0.115 to 0.005
  nats per token.
- **It beats the best cut of the first adapter** (MLP matrices only) on *irrelevance*, by 5.4 points (+2.5 to +8.8).
  Their differences on *multiple* (−2.0) and IFEval (+1.3) are not significant.
- **The price is small:** 59 minutes of training instead of 53, at the same peak memory.

Before merging, the adapter scores the same: 87.0 / 85.0 / 90.4 % on BFCL multiple / simple / irrelevance and 56.7 %
on IFEval.

Routing still scores highest on IFEval (59.3 %), because there the base model answers plain requests itself. The
anchored model gives up about 2.6 points of that (−5.4 to +0.2) for a single set of weights at base speed.

## How it works

| File | What it does |
|---|---|
| [`tcl/lora.py`](tcl/lora.py) | LoRA from scratch: inject, train, merge, and save in PEFT's format so vLLM loads it directly |
| [`tcl/prepare.py`](tcl/prepare.py) | Parses ToolACE's call syntax strictly, checks calls against their schemas, removes overlap with the tests |
| [`tcl/train.py`](tcl/train.py) | Training loop: loss on the answer only, length-grouped batches, partial gradient checkpointing, optional anchor to the base model on plain prompts |
| [`tcl/plain.py`](tcl/plain.py) | Picks plain prompts, removes any that share wording with IFEval, and records the base model's answers |
| [`tcl/evaluate.py`](tcl/evaluate.py) | BFCL and IFEval through vLLM's OpenAI-compatible API |
| [`tcl/compare.py`](tcl/compare.py) | Paired bootstrap intervals and exact McNemar tests |
| [`tcl/ablate.py`](tcl/ablate.py) | Switches adapter parts off, evaluates every combination, and splits the effect between them |
| [`tcl/bench_serving.py`](tcl/bench_serving.py) | Streaming latency and throughput at rising concurrency |

Choices that mattered:

- **The training text is exactly what the server renders.** A test checks it token for token against the chat template.
- **The test sets were never used for tuning.** Each adapter was trained once, with one configuration; its checkpoint
  was chosen on 400 held-out ToolACE examples, plus 300 held-out plain prompts for the anchored run. Training questions
  similar to a BFCL question, or offering a function with a BFCL name, were removed (119 rows, all by function name).
  One plain prompt sharing wording with an IFEval prompt was removed.
- **Fitting 6 GB.** Computing the adapter in bf16 with fp32 weights, and checkpointing every second layer, brought the
  largest batch to 4.6 GB. Training runs the largest batches first, so a memory failure shows up in seconds.
- **The anchor in 6 GB.** The vocabulary is 152k wide, so the logits of a long plain answer do not fit beside the
  activations. The KL is taken 256 positions at a time against detached hidden states, and the gradient collected
  there goes through the network once. A test checks it against the direct gradient.

## Reproduce

```bash
uv sync
./scripts/get_data.sh
uv run python -m tcl.prepare data/toolace.json
uv run python -m tcl.train --train data/train.jsonl --val data/val.jsonl --out runs/toolace_s0
uv run python -m tcl.evaluate --out results/base
uv run python -m tcl.evaluate --adapter toolace=runs/toolace_s0/adapter --out results/toolace_s0
uv run python -m tcl.compare results/base results/toolace_s0
uv run python -m tcl.plain data/dolly/databricks-dolly-15k.jsonl
uv run python -m tcl.ablate runs/toolace_s0/adapter --full results/toolace_s0 --dev-val data/val.jsonl --dev-plain data/plain_dev.jsonl
uv run python -m tcl.train --train data/train.jsonl --val data/val.jsonl --plain data/plain_train.jsonl --plain-val data/plain_dev.jsonl --evals 6 --out runs/anchor_s0
uv run python -m tcl.merge_adapter runs/anchor_s0
uv run pytest
```

Run from the repository root. For the serving benchmark, start `uv run python -m tcl.serve --no-prefix-cache`, then run
`uv run python -m tcl.bench_serving --url http://127.0.0.1:8011 --out results/serving_base.json`. A merged model is
served with `--model runs/anchor_s0/merged`, and `tcl.evaluate --url http://127.0.0.1:8011` then tests it.

## Limits

- One training seed per adapter, so the variation between training runs is unknown. The anchor's weight (1.0) was the
  only value tried.
- IFEval is the only test of plain behaviour. The anchor was trained on single-turn prompts, and conversations with
  several turns or a system prompt were not tested.
- The BFCL scorer re-implements the official rules and covers three single-turn categories. Scores compare models
  inside this repository, not with the public leaderboard.
- Batched greedy decoding in vLLM is not bit-exact. Running the same weights twice changed the verdict on at most 5
  of the 840 BFCL items, but on 24 to 40 of the 541 IFEval prompts, moving the IFEval score by 0.4 and 1.9 points.
  IFEval differences of about two points between single runs are therefore not resolved, and the intervals above
  cover the choice of test items only.
- Multi-turn tool use and several calls per request are not evaluated.

## Credits

[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE),
[BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html), [IFEval](https://huggingface.co/datasets/google/IFEval)
(checkers vendored in `third_party/`, Apache-2.0),
[databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0),
[vLLM](https://github.com/vllm-project/vllm).
