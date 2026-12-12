# Capacity plan: Qwen2.5-1.5B-Instruct (Q4_K_M) on one Radeon 8060S

**Question:** how many simultaneous users can the endpoint this pipeline deploys serve within a stated SLO, what does a
million tokens cost at that load, and what would the same exercise look like on H100s in a production inference
service?

**Answer (measured 2026-12-12):** with short prompts, one laptop serves **8 users at once within the SLO with `-np 8`**
(372 output tok/s, 51 tok/s each), or 16 or more with `-np 16` at about 25 tok/s each. Long (~2,048-token) prompts
cap at **2 users whatever the slot count**, because prefill sets TTFT. Cost is about **$0.08 to $0.24 per million
output tokens** at the SLO limit including hardware, under the stated assumptions. Everything labeled **Estimate**
is arithmetic from specs and assumptions, not a measurement.

## 1. The system under test

| | |
| --- | --- |
| Model | Qwen2.5-1.5B-Instruct, Q4_K_M GGUF (0.99 GB), promoted by this repo's gate |
| Server | llama.cpp `llama-server` build 12977, Vulkan, `-ngl 99`, OpenAI-compatible `/v1` |
| Config tested | `-np 4`, `8` and `16`, each slot 4,096 tokens (`-c` = slots x 4,096); the template had `-np 4` before this plan |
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
in llama.cpp's Vulkan matrix-vector (MMVQ) path. The template's earlier `parallel: 4` came from that finding. This sweep
checks it end to end, through the server, and the report flags any step where adding users lowers aggregate
throughput by more than 3% as a **cliff**.

**Limits of this test:** one machine, one model, synthetic prompts, a closed loop (real traffic arrives open-loop and
bursts), and short cells (tens of requests, so p95 at low concurrency rests on few samples). Power draw is assumed,
not metered.

## 4. Results

Measured 2026-12-12 on the Radeon 8060S: one sweep per slot count (`-np 4`, `8`, `16`, each slot 4,096 tokens),
output 256 tokens, 4 requests per user per cell, no errors in any cell. Source runs: `20261212-112149-sweep-np4`,
`20261212-113436-sweep-np8`, `20261212-114642-sweep-np16` (JSON, CSV and capacity report in `runs/loadtest/`).

### 4.1 Throughput curve

Each cell is aggregate output tok/s, then TTFT p95. **Bold** cells miss the SLO.

**Short prompts (~256 tokens):**

| Users | np=4 | np=8 | np=16 |
| ---: | ---: | ---: | ---: |
| 1 | 145.7 · 0.09 s | 133.3 · 0.10 s | 135.6 · 0.09 s |
| 2 | 165.6 · 0.17 s | 141.8 · 0.17 s | 111.9 · 0.17 s |
| 3 | 188.6 · 0.25 s | 170.3 · 0.24 s | 123.2 · 0.26 s |
| 4 | 286.7 · 0.31 s | 190.5 · 0.32 s | 136.1 · 0.34 s |
| 5 | **284.8 · 3.90 s** | 191.8 · 0.40 s | 143.1 · 0.43 s |
| 6 | **286.4 · 3.89 s** | 215.2 · 0.48 s | 170.2 · 0.49 s |
| 7 | **282.4 · 3.97 s** | 265.3 · 0.57 s | 164.3 · 0.56 s |
| 8 | **282.4 · 3.96 s** | 371.5 · 0.65 s | 202.8 · 0.64 s |
| 10 | **281.9 · 7.69 s** | **368.2 · 6.19 s** | 238.7 · 0.86 s |
| 12 | **283.9 · 7.56 s** | **368.9 · 6.19 s** | 287.0 · 0.99 s |
| 16 | **282.0 · 11.27 s** | **368.5 · 6.21 s** | 378.4 · 1.28 s |

Per-user decode speed (p50) with every slot busy: 77.8 tok/s at np=4, 51.5 at np=8, 25.1 at np=16.

**Long prompts (~2,048 tokens):**

| Users | np=4 | np=8 | np=16 |
| ---: | ---: | ---: | ---: |
| 1 | 96.9 · 0.93 s | 100.4 · 0.65 s | 100.1 · 0.68 s |
| 2 | 132.1 · 1.25 s | 133.1 · 1.25 s | 133.3 · 1.26 s |
| 3 | **131.2 · 1.50 s** | **140.0 · 1.52 s** | **153.5 · 1.54 s** |
| 4 | **169.1 · 1.97 s** | **167.9 · 1.97 s** | **167.0 · 1.97 s** |
| 5 | **168.7 · 4.92 s** | **148.6 · 2.47 s** | **156.6 · 2.52 s** |
| 6 | **168.5 · 6.52 s** | **159.6 · 3.02 s** | **152.7 · 3.05 s** |
| 8 | **169.3 · 7.57 s** | **193.3 · 4.00 s** | **157.4 · 4.08 s** |
| 12 | **167.5 · 13.17 s** | **193.2 · 11.57 s** | **179.9 · 6.18 s** |
| 16 | **167.5 · 19.25 s** | **193.7 · 13.59 s** | **194.2 · 8.00 s** |

(7 and 10 users omitted here; they are in the CSVs. At np=16, per-user p5 also drops below 20 tok/s from 10 users.)

### 4.2 Capacity answer

| Config | Prompt | Max users within SLO | Aggregate tok/s there | First miss and why | Planned users (30% headroom) | Cliff flagged |
| --- | --- | ---: | ---: | --- | ---: | --- |
| np=4 | ~256 | 4 | 286.7 | 5 users: TTFT p95 3.90 s (queued for a slot) | 2 (165.6 tok/s) | none |
| np=4 | ~2,048 | 2 | 132.1 | 3 users: TTFT p95 1.503 s | 1 (96.9) | none |
| np=8 | ~256 | 8 | 371.5 | 10 users: TTFT p95 6.19 s (queued) | 5 (191.8) | none |
| np=8 | ~2,048 | 2 | 133.1 | 3 users: TTFT p95 1.52 s | 1 (100.4) | 4 -> 5 users, -11% |
| np=16 | ~256 | 16 or more (not reached) | 378.4 | none up to 16 | 10 (238.7) | 1 -> 2, -17%; 6 -> 7, -3% |
| np=16 | ~2,048 | 2 | 133.3 | 3 users: TTFT p95 1.54 s | 1 (100.1) | 4 -> 5 users, -6% |

### 4.3 What the curves say

1. **Short prompts scale with slots, up to a ceiling of about 375 tok/s.** With every slot busy, aggregate output was
   287 tok/s at np=4, 372 at np=8 and 378 at np=16. From 8 to 16 slots, twice the users got the same total
   throughput, each at half the speed (51.5 to 25.1 tok/s). So the GPU tops out near 375 tok/s for this model, about
   2.1 to 2.6 times single-stream speed. That is far below its raw compute, so the limit appears to be how well the
   batched Q4_K kernels on the Vulkan backend use the GPU (an inference from the numbers, not a profile). np=16 met
   the SLO at 16 users, the most tested, so its true limit is higher. But its per-user speed (25 tok/s, p5 as low as
   20.7 at 7 users) sits close to the 20 tok/s floor, and the floor, not TTFT, will probably be what it hits first.
2. **Long prompts cap at 2 users whatever the slot count.** Prefill is the binding constraint. One 2,048-token
   prompt takes about 0.6 s to prefill at roughly 3,500 tok/s. When three arrive close together, the last waits
   for the other two, which puts TTFT p95 right at the 1.5 s line (1.50 to 1.54 s in all three configs). More
   slots can't help, because the prefills share one GPU. At np=16, from 10 users the long prefills also slow every
   decode stream below the 20 tok/s floor.
3. **A 4-slot server shows a queueing staircase.** Past 4 users, the extra users wait for a whole request to finish
   before they get a slot. TTFT p95 jumps to about 3.9 s at 5 to 8 users, which is one request time (256 tokens at
   about 77 tok/s, plus prefill). It reaches about 7.6 s at 10 to 12 users (two request times) and 11.3 s at 16
   (three). At 5 and 6 users the median stays at 0.3 s while p95 jumps, because only the queued requests wait.
   np=8 shows the same step at 10 users (about 6.2 s, one request time at 51 tok/s). Under overload, TTFT grows in
   whole multiples of the service time, not gradually.
4. **The 4 -> 5 user dip on long prompts may be the batch-5 cliff, and may not be.** At np=8 and np=16, aggregate
   throughput fell 11% and 6% going from 4 to 5 users with long prompts. That is where llm-cost-optimizer found a
   throughput cliff in llama.cpp's Vulkan matrix-vector (MMVQ) path, so it is a natural **hypothesis**. Against
   it, the short-prompt runs at the same slot counts show no drop from 4 to 5 users (190.5 to 191.8, and 136.1 to
   143.1). So the dip could just as well come from a fifth long prefill crowding out decode steps. Telling the two
   apart needs a decode-only test at batch 4, 5 and 6, or a profile.
5. **Partly filled slot pools behave unevenly.** At np=8 and np=16, aggregate throughput with fewer users than slots
   was well below the full-pool rate (for example np=16: 112 to 203 tok/s at 2 to 8 users). Per-user speed at 7
   users (41 tok/s at np=8) was lower than at 8 (51.5). The 1 -> 2 user drop at np=16 (-17%) is the same effect.
   The cause isn't established. Its practical effect is that a large slot pool costs per-user speed at light load.

### 4.4 Recommendation

| Workload mix | Setting | Admit per server | Why |
| --- | --- | --- | --- |
| Mostly short prompts, per-user speed matters (default) | **`-np 8`** | up to 8 at once | 372 tok/s, nearly the same as np=16, at 51 tok/s per user (2.5x the floor). Beyond 8 users, TTFT jumps to about 6 s, so a ninth user should be queued or routed elsewhere on purpose. |
| Short prompts only, more users matter than speed | `-np 16` | up to 12, then extend the sweep | Meets the SLO at 16 users, but at about 25 tok/s per user, close to the floor. |
| Any share of long prompts (over ~1,000 tokens) | either, plus admission control | at most 2 long prompts at once | Prefill caps long prompts at 2 users regardless of slots. Options: a separate long-prompt SLO (for example TTFT p95 <= 3 s, which would allow 5 users at np=8 or np=16); limiting concurrent long prefills; or smaller prefill chunks (llama-server's `-b`, default 2,048, caps how many prompt tokens join each step, which spreads a long prefill over several steps so decode keeps moving). The last option needs its own sweep. |
| np=4 | not recommended | | Fewer users and less throughput than np=8. Its only advantage is per-user speed (78 tok/s). |

The template's `serve.parallel` changes from 4 to **8** in this PR.

**Next measurements:** np=16 at 24 and 32 users to find its real limit; a `-b 512` run on long prompts; a
decode-only run at 4, 5 and 6 users to test the batch-5 hypothesis; and a plug-meter reading during the sweep to
replace the 100 W assumption.

## 5. Cost per million tokens

Cost per 1M output tokens = (dollars per hour) / (aggregate output tok/s x 3,600) x 1,000,000.

Assumptions, all in the template and all printed beside each result:

| Input | Value | Basis |
| --- | --- | --- |
| Power at the wall under load | 100 W | **Assumption.** Strix Halo systems are configurable to well over this; a plug meter during the sweep replaces it. |
| Electricity | $0.18/kWh | **Assumption**, roughly a US residential rate. |
| Hardware | $2,500 over 3 years at 100% use | **Assumption**, for an all-in figure. Real utilization is far lower, which raises it. |

That makes **$0.018 per hour for power** and **$0.095 per hour for hardware**.

Measured, at the SLO limit (most users within the SLO) and at the planned load (30% headroom):

| Config | Prompt | Aggregate tok/s at SLO limit | Power only | Power + hardware | Power + hardware at planned load |
| --- | --- | ---: | ---: | ---: | ---: |
| np=4 | ~256 | 286.7 | $0.017 | $0.110 | $0.190 |
| np=8 | ~256 | 371.5 | $0.014 | $0.085 | $0.164 |
| np=16 | ~256 | 378.4 (limit not reached) | $0.013 | $0.083 | $0.132 |
| np=4 / 8 / 16 | ~2,048 | 132 to 133 | $0.038 | $0.236 to $0.238 | about $0.31 to $0.32 |

All per 1M output tokens. So **$0.08 to $0.24 per million output tokens including hardware** at the SLO limit,
and $0.013 to $0.038 for electricity alone. Long prompts cost about 2.8x more per output token, because prefill uses
GPU time that produces no output tokens. The hardware share assumes the laptop serves at that load 24 hours a day
for 3 years, so real cost per token would be higher.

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

**What the laptop showed that carries over:** batching raised aggregate throughput only 2.1 to 2.6 times over a
single stream before it leveled off near 375 tok/s, and long prompts were capped by prefill, not by slots. Engines
built for continuous batching are designed to keep scaling to batches of 100 or more, which is the core assumption
behind the estimates below and is still unmeasured here. Prefill as the binding constraint for long contexts carries
over to any GPU. The usual levers at production scale are chunked prefill, separating prefill from decode, and
prefix caching (this sweep deliberately defeated the prompt cache, so traffic with shared system prompts would see
lower TTFT).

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
