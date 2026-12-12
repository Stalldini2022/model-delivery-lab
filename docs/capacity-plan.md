# Capacity plan: Qwen2.5-1.5B-Instruct (Q4_K_M) on one Radeon 8060S

**Question:** how many simultaneous users can the endpoint this pipeline deploys serve within a stated SLO, what does a
million tokens cost at that load, and what would the same exercise look like on H100s in a production inference
service?

**Status:** the method, SLO and cost model are final. The measured sections are **pending the first load-test run**;
they get filled from `runs/loadtest/*.md`, which `deliver.py loadtest` writes. Everything labeled **Estimate** is
arithmetic from specs and assumptions, not a measurement.

## 1. The system under test

| | |
| --- | --- |
| Model | Qwen2.5-1.5B-Instruct, Q4_K_M GGUF (0.99 GB), promoted by this repo's gate |
| Server | llama.cpp `llama-server` build 12977, Vulkan, `-ngl 99`, OpenAI-compatible `/v1` |
| Default config | `-np 4 -c 16384`: 4 parallel slots of 4,096 tokens each |
| Hardware | AMD Radeon 8060S (integrated), 32 GB LPDDR5X-8000 shared, 16 GB assigned to the GPU, ~256 GB/s theoretical |
| Single-stream baseline (`llama-bench`) | 177 tok/s generation, 3,582 tok/s prefill |

Two facts from the baseline frame the whole plan:

- **Decode is memory-bound.** Each generated token reads the whole 0.99 GB of weights once, so 177 tok/s means about
  175 GB/s of effective bandwidth, roughly 68% of the theoretical 256 GB/s. Batching several users into one step
  reuses that same read, which is why aggregate throughput should rise with concurrency until compute or the
  kernel path gets in the way.
- **Memory is not the limit at this size.** Qwen2.5-1.5B has 28 layers and 2 KV heads of 128 dimensions, so the
  FP16 KV cache costs about 28 KB per token: 117 MB for a full 4,096-token slot, under 2 GB even for 16 slots. Slot
  count is a scheduling choice here, not a memory one.

## 2. SLO

Defined for an interactive chat assistant, and set in the template's `capacity` section so they are reviewable:

| SLO | Target | Why |
| --- | --- | --- |
| Time to first token, p95 | <= 1.5 s | The wait before anything appears. Includes time queued for a free slot, which is what users feel when the server is full. |
| Per-user decode speed, 5th percentile | >= 20 tok/s | A floor, not an average: the slowest 1 in 20 streams should still outpace reading speed comfortably. Matches the gate's `min_generation_tps`. |
| Error rate | 0% | Any failed or dropped stream in a cell fails that load. |

A load **meets the SLO** only if it and every lighter load tested meet all three. **Max concurrency** is the highest
such load. **Planned concurrency** holds back 30% of that as headroom for bursts, longer-than-expected prompts and
the variance of a short test.

## 3. Method

`python deliver.py loadtest` runs a closed-loop sweep against the live endpoint:

- **Cells:** every combination of concurrency (default 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16 users), prompt length
  (~256 and ~2,048 tokens) and output length (256 tokens). Each user sends a request, waits for the full streamed
  answer, then sends the next; a cell runs 4 requests per user (at least 8).
- **Fair prompts:** each prompt starts with a unique nonce so llama-server's prompt cache can't skip the prefill,
  and requests set `ignore_eos` so every answer is exactly the requested length. Prompt length is calibrated
  against the server's own token counts before the sweep.
- **Per request:** TTFT (send to first streamed token), per-user decode speed ((tokens - 1) / time from first to
  last token), end-to-end latency.
- **Per cell:** TTFT p50/p95/p99, per-user tok/s p50 and p5, aggregate output tok/s (all users' tokens over the
  cell's wall time), errors. Saved to `runs/loadtest/<time>-<label>.json` (every request) and `.csv` (one row per
  cell), plus a capacity report `.md`.
- **Slot count:** `--np 4,8,16` relaunches llama-server once per slot count (same model, port and 4,096 tokens per
  slot) and restores the template's setting at the end. With more users than slots, the extra users queue, and
  that shows up in TTFT.

**Why concurrency past 4 matters:** the earlier llm-cost-optimizer study found aggregate throughput falling at batch 5
in llama.cpp's Vulkan matrix-vector (MMVQ) path. The template's `parallel: 4` came from that finding. This sweep
checks it end to end, through the server, and the report flags any step where adding users lowers aggregate
throughput by more than 3% as a **cliff**.

**Limits of this test:** one machine, one model, synthetic prompts, a closed loop (real traffic arrives open-loop and
bursts), and short cells (tens of requests, so p95 at low concurrency rests on few samples). Power draw is assumed,
not metered.

## 4. Results (pending the first run)

To fill from `runs/loadtest/*-np4.md`, `*-np8.md`, `*-np16.md`.

### 4.1 Throughput curve, prompt ~256 tokens, output 256

| Users | np=4 aggregate tok/s | np=4 TTFT p95 | np=8 aggregate tok/s | np=8 TTFT p95 | np=16 aggregate tok/s | np=16 TTFT p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | | | | | | |
| 2 | | | | | | |
| 4 | | | | | | |
| 5 | | | | | | |
| 6 | | | | | | |
| 8 | | | | | | |
| 12 | | | | | | |
| 16 | | | | | | |

### 4.2 Capacity answer

| Config | Prompt | Max users within SLO | Aggregate tok/s there | First miss and why | Planned users (30% headroom) | Cliff? |
| --- | --- | ---: | ---: | --- | ---: | --- |
| np=4 | ~256 | | | | | |
| np=4 | ~2,048 | | | | | |
| np=8 | ~256 | | | | | |
| np=8 | ~2,048 | | | | | |
| np=16 | ~256 | | | | | |
| np=16 | ~2,048 | | | | | |

**Recommendation:** pending. The decision this section makes is which `-np` to ship in the template, and how many
users to admit per server before queueing or shedding load.

**What to expect (Estimate):** with 4 slots, users 5 and up must queue, so TTFT p95 should jump right after 4 users
whatever the kernel does. With 8 or 16 slots the queue moves out, and the question becomes whether per-user speed
and aggregate throughput hold up past batch 4 or fall off the MMVQ cliff.

## 5. Cost per million tokens

Cost per 1M output tokens = (dollars per hour) / (aggregate output tok/s x 3,600) x 1,000,000.

Assumptions, all in the template and all printed beside each result:

| Input | Value | Basis |
| --- | --- | --- |
| Power at the wall under load | 100 W | **Assumption.** Strix Halo systems are configurable to well over this; a plug meter during the sweep replaces it. |
| Electricity | $0.18/kWh | **Assumption**, roughly a US residential rate. |
| Hardware | $2,500 over 3 years at 100% use | **Assumption**, for an all-in figure. Real utilization is far lower, which raises it. |

That makes **$0.018 per hour for power** and **$0.095 per hour for hardware**.

| Aggregate output tok/s (illustrative) | Power only, per 1M output tokens | Power + hardware, per 1M output tokens |
| ---: | ---: | ---: |
| 177 (one user) | $0.028 | $0.18 |
| 400 | $0.013 | $0.079 |
| measured at planned load | pending | pending |

The lesson that carries over: **cost per token is set by aggregate throughput at the load you can actually run within
the SLO**, not by single-stream speed. A server that is fast for one user and idle the rest of the time is
expensive per token.

## 6. Extrapolating to H100 serving (every number in this section is an estimate)

A production service such as Nebius Token Factory runs on H100/H200/B200-class GPUs with batching engines (vLLM,
SGLang, TensorRT-LLM), not llama.cpp on an iGPU. The method above transfers directly; the numbers do not. Here is
how the same plan scales, with the reasoning shown so each estimate can be replaced by a measurement.

| Factor | Radeon 8060S (measured) | H100 SXM (spec) | Effect (Estimate) |
| --- | --- | --- | --- |
| Memory bandwidth | ~256 GB/s theoretical, ~175 GB/s effective | 3.35 TB/s HBM3 | ~13x on the memory-bound decode step |
| Dense BF16 compute | — | ~990 TFLOPS | Sets the ceiling once batches are large |
| Memory for KV cache | ~14 GB free | ~75 GB free after FP16 weights | ~2.6M tokens of KV at 28 KB/token: hundreds of concurrent long sessions |
| Batching | llama.cpp slots, fixed `-np` | Continuous batching, paged KV | Batch sizes of 64 to 256 are normal |

**Single stream (Estimate):** at the same 68% bandwidth efficiency the ceiling would be about 2,300 tok/s for this
model; in practice a 1.5B model is too small to keep an H100 busy for one user, and per-step overheads put
single-stream speed in the high hundreds of tok/s. This barely matters, because nobody runs an H100 for one user.

**Aggregate (Estimate):** at large batch, decode becomes compute-bound. A 1.5B model costs about 3 GFLOPs per token,
so even at 30 to 50% utilization of 990 TFLOPS the compute ceiling is around 100,000 to 165,000 tokens per second.
Real engines land well below that on output tokens because of prefill work, scheduling and sampling. A planning
number of **20,000 output tok/s per H100, with a range of 10,000 to 50,000**, is deliberately wide.

**SLO check (Estimate):** at batch 256 and 20,000 tok/s aggregate, each user gets about 78 tok/s, far above the 20
tok/s floor; TTFT is then governed by how the scheduler interleaves prefills with decode steps, which is the
parameter to tune (chunked prefill, max batched tokens) and to measure.

**Cost (Estimate):** Nebius lists H100 at **$4.50 per GPU-hour on demand** ([nebius.com/prices](https://nebius.com/prices),
December 2026; reserved capacity is cheaper and unlisted).

| Utilization of the SLO-limited throughput | Output tok/s | Cost per 1M output tokens |
| ---: | ---: | ---: |
| 100% (20,000 tok/s) | 20,000 | $0.063 |
| 50% | 10,000 | $0.125 |
| 25% | 5,000 | $0.25 |

For reference, Token Factory's published prices for its smallest text models are around **$0.06 per 1M output
tokens** (for example Llama-3.1-8B-Instruct base and Gemma-2-2b-it, [nebius.com/prices-ai-studio](https://nebius.com/prices-ai-studio),
December 2026), on larger models than this one. Read together, the estimates say that at small-model price points the
margin is made or lost on **utilization and batching efficiency**: the same GPU-hour costs 4x more per token at 25%
utilization than at 100%. That is the capacity-planning problem at production scale: forecast demand, size the
fleet to the SLO-limited throughput with headroom, and keep utilization high without breaking TTFT.

**How to replace these estimates:** the same `deliver.py loadtest` command runs against any OpenAI-compatible
endpoint (`--url`, with `--api-key-env` naming an environment variable for the key), so the platform-qualification
item on the roadmap can produce a measured H100 curve with the identical SLO and report.

## 7. Sizing for a forecast

`--peak-users N` adds a server count to the report: servers = ceil(N / planned users per server). Both numbers are in
users at once, not users per day: converting daily active users needs a concurrency ratio from real traffic (the
share of users mid-request at the peak minute), which this lab doesn't have and doesn't guess.

## 8. How to reproduce

```bat
python deliver.py loadtest --template templates\qwen2.5-1.5b-instruct.yaml --np 4,8,16
python deliver.py capacity runs\loadtest\<np4 file>.json runs\loadtest\<np8 file>.json runs\loadtest\<np16 file>.json
```

Try the command first with `--dry-run` (a simulated server; every number it prints is fake and labeled so).
