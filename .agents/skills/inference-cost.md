---
name: inference-cost
description: Before renting GPUs for any model, compute its decode speed and $ per million tokens from the model's bytes and the card's specs, compare with the cheapest API host, then measure the engine's share of that ceiling
user-invocable: true
disable-model-invocation: false
---

# Inference cost: compute first, measure second

The question is always the same: does a token served on a rented card cost less than the same model's cheapest API host? Answer it with arithmetic before renting, then with one small measured run. Never with a guess.

## 1. Compute the ceiling

```bash
hyperscalr speed MODEL --openrouter OPENROUTER_ID --context 16384 [--speed TOK/S] [--batch N] [filters]
```

| Input | Source | Never |
|---|---|---|
| Bytes per layer, experts, head | the repo's safetensors headers (read by byte range, cached by commit) | a parameter count times a guessed bits per weight |
| Layers, passes, attention kinds, KV heads, linear state | `config.json` (`text_config` first) | a model card's prose |
| Bandwidth, memory, FLOPS, $/h | the vast offer (measured `gpu_mem_bw`, not the datasheet) | a datasheet figure |
| API price | OpenRouter's endpoints list, cheapest output price, same quantization when possible | the model's headline price |
| Speed a stream to match | the API's measured tok/s from our own calls (output tokens ÷ duration, median) | OpenRouter's `throughput_last_30m`, often null |

| Term | Formula |
|---|---|
| bytes a step, B streams | Σ layers · passes · (dense + experts · u(B)) + head + B · cache read |
| u(B) | 1 − (1 − k/E)^B: uniform routing, the most bytes any routing reads (Jensen) |
| cache a token, attention layer | 2 · kv heads · head dim · bytes; sliding layers stop at the window; linear layers hold a fixed state, read and written each step |
| step time | max(bytes / bandwidth, B · FLOPs a token / FLOPS) |
| tok/s | 1/step a stream; B/step the box |
| B | the most streams whose caches fit beside the weights, or the most that keep the target speed |
| $/M | $/h ÷ (3,600 · box tok/s) · 10⁶ |
| break-even share | ceiling $/M ÷ API $/M: the share of the ceiling the engine must reach |

Rules:

| # | Rule |
|---|---|
| 1 | Break-even share above 100% on every card: do not rent to save money. A perfect engine still loses. |
| 2 | Memory, not bandwidth, usually sets the stream count. Look at STREAMS before GB/S. |
| 3 | A mixture of experts gains little from batching until most experts are touched: read u(B), not "active params". |
| 4 | Looped or repeated layers are read once a pass. Count passes, not layers. |
| 5 | vast's `total_flops` is FP32 without tensor cores: a `compute` bound and input $/M are pessimistic. |
| 6 | Several GPUs: `--split tensor` (every GPU on every layer: bandwidth and memory add up, the exchange not counted) or `--split layers` (memory adds up, bandwidth does not, a stream slows with each GPU). |

## 2. Measure the engine's share

One card, one model, a sweep of streams. Under $1 with the box destroyed after.

| Step | How |
|---|---|
| Requests | N at once, each its own prompt (no shared prefix), the same `max_tokens`, streamed |
| Time | each stream from its first token to its last; box tok/s = tokens ÷ wall time |
| Check they decoded together | time to first token must not grow by a fixed amount per request. If it does, the engine queued them: the per-stream rate is one stream's, and the box made one stream's worth |
| Ceiling | `hyperscalr speed MODEL --batch N --context C` for the same card, C = prompt + half the output |
| Record | measured, ceiling, share, $/M, in the PR or issue |

Known shares (memdoorllm, 2026-11-28): Inkling 2 Mini one stream 19% (RTX 5090), 25% (RTX A6000). Inkling batched: memdoorllm#75, not yet measured on a GPU.

Qwen3.5-4B-MLX-4bit on an RTX 4090 (memdoorllm 3cc5f80, 2026-11-29):

| Streams | Context | Measured | Ceiling | Share |
|---|---|---|---|---|
| 16 | ~1k | 390 tok/s | 3,098 | 13% |
| 24 | ~1k | 393 tok/s | not computed | queued or engine bound: no gain over 16 |
| 8 | up to 16k, 280 replies, 1.48 M tokens in 67 min | 367 tok/s | 1,331 at 8k | 28% |

Memory: `speed` says 66 streams fit at 8k context. memdoorllm ran out of device memory with 16 streams near 11k tokens each (`ggml: no room on the device for a batch of 1398 results`). 8 streams ran to 16,384. The engine's memory a stream is above the formula's cache: measure it before trusting STREAMS.

## 3. Then the real workload

| Rule | Why |
|---|---|
| Sample with the model's own `generation_config.json` | Inkling at temperature 0.2 repeated itself to the 65,536 cap: 31 min of box time a call, $0.007 on the API |
| Count setup and idle | $/M = box $/h × hours rented ÷ output tokens, not × busy hours |
| Same tokens on both arms | the API's meter and the box's token counts, from the same workflow |
| On-demand only | a bid box is preempted mid-run |
| Destroy the box when the run ends | an idle box is billed |
| Sweep at the run's own reply length | 16 streams passed at 1,024 tokens and ran out of device memory at 11k: a short sweep does not test memory |
| Keep results as they arrive | a run that writes one file at the end loses everything on one failed request (`memdoorllm eval` keeps `OUT.partial`, memdoorllm#97) |
| A box still loading after 15 minutes: destroy it, rent another host | three RTX 3090 hosts sat 28 minutes each pulling `nvidia/cuda:12.9.1-devel-ubuntu22.04` (2026-11-29); an RTX 4090 host was ready, memdoorllm and the model installed, in 32 |

## Results so far (16k context, ceilings)

| Model | API cheapest | Best card | Ceiling $/M | vs API |
|---|---|---|---|---|
| Inkling 2 Mini 4-bit | Darkbloom $0.105 | 1× RTX 5090, 21 streams | 0.171–0.208 | 1.6–2× |
| Inkling 2 Mini 4-bit | Darkbloom $0.105 | 2× RTX 5090, 8-bit KV, 139 streams | 0.060 | 0.57× |
| Qwen3.8-27B 4-bit | StreamLake $1.05 | 1× RTX 5090, 13 streams | 0.286 | 0.27× |

Issue #12 tracks the work to reach these.
