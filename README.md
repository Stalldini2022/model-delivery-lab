# Model Delivery Lab: from raw weights to a gated production endpoint

![tests](https://github.com/Stalldini2022/model-delivery-lab/actions/workflows/tests.yml/badge.svg) ![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg) ![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Launching a new open model means more than downloading it. Someone has to build the variants, check they still answer
correctly, measure them on the target hardware, decide which one ships, serve it, and record exactly what went out.
This repo turns that into one repeatable pipeline driven by a single template file per model.

```
fetch -> convert -> quantize -> benchmark -> validate -> gate -> deploy -> catalog
```

| Stage | What it does |
| --- | --- |
| fetch | Downloads the model from Hugging Face and pins the exact commit |
| convert | Converts the weights to a full-precision GGUF reference (llama.cpp `convert_hf_to_gguf.py`) |
| quantize | Builds each candidate variant (for example Q8_0 and Q4_K_M) with `llama-quantize` |
| benchmark | Measures generation and prefill speed on the target GPU with `llama-bench` |
| validate | Answers a fixed, versioned prompt set with every variant (greedy decoding), compares each to the reference, and optionally scores quality with an LLM judge |
| gate | Go/no-go per variant: judged quality drop vs the reference (with a 95% interval), speed, memory budget; early divergence is a warning, or a blocker when there are no judge scores; picks the variant to promote |
| deploy | Serves the promoted variant with `llama-server` (OpenAI-compatible) and runs a smoke test |
| catalog | Records every variant's source commit, license, file hash, metrics and status in `catalog.yaml` |

Each run also writes `runs/<time>-<model>.json` with how long every stage took, so launches can be planned and tracked
against actuals.

> **Status:** first real run done on an AMD Radeon 8060S (Vulkan llama.cpp, build 12977); it led to the gate change
> described under [What the first run taught](#what-the-first-run-taught). A rerun on the larger prompt set is next. Companion to [llm-cost-optimizer](https://github.com/Stalldini2022/llm-cost-optimizer), which
> measured inference cost and performance; this repo covers getting a model safely into service.

## The template

Launching a model = one YAML file. See [`templates/qwen2.5-1.5b-instruct.yaml`](templates/qwen2.5-1.5b-instruct.yaml):

- **source:** Hugging Face repo, revision, license
- **build:** the reference precision and the candidate quantizations
- **validate:** the prompt set, answer length, whether to judge quality
- **gate:** the thresholds a variant must meet, and how to choose among passing variants
- **serve:** port, parallel slots, context per slot

To launch another model, copy the template and change `source`. Thresholds stay explicit and reviewable.

## How validation works

1. Every variant answers the same 120 prompts (`eval/prompts.jsonl`) with greedy decoding and a fixed seed. They
   cover eight categories: code, reasoning, factual, instruction-following, math, summarization, explanation and
   writing.
2. **Agreement with the reference:** for each prompt, how many leading words match the full-precision answer.
   "Early divergence" is the share of prompts where a variant departs within the first 10 words.
3. **Quality (optional):** an LLM judge scores every answer 1–10, using the same single-answer method as the
   llm-cost-optimizer study. Scores are kept per prompt.

## How the gate decides

- **Quality drop decides.** For each prompt, the gate takes the reference's score minus the variant's, then averages
  those differences. Pairing by prompt removes the spread between easy and hard prompts, so the comparison is
  tighter than comparing two averages. The gate reports a 95% confidence interval for the drop and how many prompts
  got worse, better or stayed the same. A variant passes when the average drop is within `max_quality_drop`.
- **A wide interval is a warning,** not a failure, unless `require_confident_quality: true`. It means the prompt set
  can't yet tell a small drop from noise.
- **Per-category drops** past the limit are flagged as warnings (for example, a variant that holds up overall but
  slips on math).
- **Early divergence is a warning when the judge ran.** Rewording an answer is not the same as a worse answer.
  With `--skip-judge` there is no quality signal, so divergence becomes a blocker again.
- **Speed and size** still block.
- **Choosing among GO variants:** `prefer` sets the order (`smallest`, `fastest`, `best_quality`, or a list such as
  `[fastest, smallest]`). The ones not listed break ties in that order, then the variant name, so the choice is
  stable.

Agreement catches *change*; the judge estimates whether the change *matters*. The llm-cost-optimizer project found
two judges can disagree sharply, so the interval and warnings are there to keep a small difference from being
over-read.

## What the first run taught

Qwen2.5-1.5B-Instruct on the Radeon 8060S, 30 prompts, judged by one LLM judge:

| Variant | Size | Gen tok/s | Judge mean | Exact match | Early divergence |
| --- | --- | --- | --- | --- | --- |
| F16 (reference) | | 67.5 | 6.93 | | |
| Q8_0 | 1.65 GB | 119.9 | 6.97 | 27% | 7% |
| Q4_K_M | 0.99 GB | 177.4 | 6.90 | 0% | 57% |

The old gate treated early divergence as a hard limit (30%), so it blocked Q4_K_M even though the judge saw no
quality drop. That looked like a false negative: greedy decoding from slightly different weights picks a different
first few words, and the rest of the answer follows a different path while staying just as good. So the gate now
lets the judge decide and treats divergence as a warning. 30 prompts was also too few to tell a small difference
from noise, so the set grew to 120 and the gate reports an interval.

## Setup (Windows)

```bat
:: llama.cpp binaries (Vulkan build) in C:\Tools\llama.cpp, plus the source for the converter:
git clone --depth 1 https://github.com/ggml-org/llama.cpp C:\Tools\llama.cpp-src

cd C:\Projects\model-delivery-lab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r C:\Tools\llama.cpp-src\requirements\requirements-convert_hf_to_gguf.txt
```

Paths live in `settings.yaml` (override in `settings.local.yaml`, which is not committed).

## Run

Run each command on its own line. Don't paste the explanations: in cmd, anything after a command (even `::`)
becomes part of it.

Check the wiring with fake tools (seconds, no downloads):

```bat
python deliver.py run templates\qwen2.5-1.5b-instruct.yaml --dry-run
```

For judge scores, set the key in this window only (the quotes keep stray spaces out of the value; it is never written
to a file):

```bat
set "OPENROUTER_API_KEY=your-key-here"
```

The real thing, then the catalog, then stop the endpoint:

```bat
python deliver.py run templates\qwen2.5-1.5b-instruct.yaml
python deliver.py status
python deliver.py stop templates\qwen2.5-1.5b-instruct.yaml
```

Rerun part of a launch with `--from validate` or `--stages gate,catalog`. Skip judge scores with `--skip-judge`
(then early divergence blocks again).

With 120 prompts the judge scores up to 360 answers (one per answer per variant). Calls are paced to `judge_rpm` in
`settings.yaml` (default 18 a minute, under OpenRouter's limit of 20 for new accounts), so a judged validate takes
about 15 to 20 minutes. If the judge is rate limited anyway, it waits as long as the server asks and tries again.
Scores are cached in `work/<model>/judge_cache.json`, keyed by judge model, prompt and answer. An answer that is the
same across variants is scored only once, and a rerun after a stop picks up where it left off.

## Load test and capacity plan

`deliver.py loadtest` sweeps the live endpoint across concurrency, prompt length and output length, and records TTFT
p50/p95/p99, per-user decode speed, aggregate throughput and errors to `runs/loadtest/` (JSON per request, CSV per
cell). It then writes a capacity report against the SLO in the template's `capacity` section: the most users that
meet it, a planned load with headroom, any throughput cliff, and cost per million tokens under stated assumptions.
`--np 4,8,16` relaunches llama-server with each slot count. The plan and its H100 extrapolation are in
[docs/capacity-plan.md](docs/capacity-plan.md).

Try it against a simulated server first (fake numbers, labeled), then the real endpoint:

```bat
python deliver.py loadtest --template templates\qwen2.5-1.5b-instruct.yaml --dry-run
python deliver.py loadtest --template templates\qwen2.5-1.5b-instruct.yaml --np 4,8,16
```

## Operations and incident game day

Once an endpoint is serving, `deliver.py` also runs it:

- `restart` relaunches the deployed variant after checking its file against the catalog's sha256, and refuses a
  damaged file or a gate-rejected variant.
- `rollback` serves the previous good deployment, else the next variant that passed the gate, else the reference.
- `verify` checks every model file against the catalog.
- `monitor` probes the endpoint every 2 s (health, a 32-token answer, and a long-prompt canary with a model-identity
  check), logs UP / DEGRADED / DOWN to `runs/gameday/`, and can restart or roll back by itself with `--heal`.
- `drill <scenario>` injects one fault (kill, overload, bad-config, port-conflict, corrupt-model, slow-gpu,
  judge-429, judge-down, redeploy), touching only what the pipeline owns, and `drill clear` undoes it.
- `report` turns the logs into time to detect, time to recover and error-budget burn per scenario.

The [runbook](docs/runbook.md) covers symptoms, triage, rollback and comms, plus the three real incidents from the
first run. The [game-day plan](docs/game-day-plan.md) sets out the scenarios, the SLO (99% of probes UP, 432 bad
minutes a month) and the safety rules, and [game-day-results.md](docs/game-day-results.md) is the template for what
was measured.

```bat
python deliver.py monitor templates\qwen2.5-1.5b-instruct.yaml
python deliver.py drill kill templates\qwen2.5-1.5b-instruct.yaml
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml
python deliver.py report
```

## Tests

`python -m pytest tests` runs the metrics, the judge parser, the gate rules (judge decides, divergence as warning or
fallback blocker, the confidence interval, tie-breaks) and the whole pipeline in dry-run mode, including a gate that
blocks every variant, plus the load tester (stream timing, percentiles, a sweep on a simulated server) and the
capacity math, plus restart and rollback (bad config, damaged file, gate-rejected variant), the drills' undo, the
judge drills, the health probe against a fake server, and the game-day report math.

## Roadmap

- **Platform qualification:** run the same template on an NVIDIA H100 as a "new GPU platform" and write a go/no-go
  qualification report against the AMD baseline.
- **Capacity plan:** done for the laptop ([docs/capacity-plan.md](docs/capacity-plan.md)): 8 users within the SLO
  at `-np 8` with short prompts, 2 with long prompts. Next: a measured H100 curve to replace the estimates.
- **Incident game day:** tooling, runbook and plan written ([docs/game-day-plan.md](docs/game-day-plan.md)); measured
  results pending the first game day.
- **Delivery plan:** the critical path and dependency graph for onboarding a model onto new hardware, with planned
  vs. actual stage times from `runs/`.
