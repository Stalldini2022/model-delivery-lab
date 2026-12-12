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
| gate | Go/no-go per variant: quality drop, early divergence from the reference, speed, memory budget; picks the variant to promote |
| deploy | Serves the promoted variant with `llama-server` (OpenAI-compatible) and runs a smoke test |
| catalog | Records every variant's source commit, license, file hash, metrics and status in `catalog.yaml` |

Each run also writes `runs/<time>-<model>.json` with how long every stage took, so launches can be planned and tracked
against actuals.

> **Status:** pipeline built and tested end to end in dry-run mode. First real results on an AMD Radeon 8060S
> (Vulkan) coming next. Companion to [llm-cost-optimizer](https://github.com/Stalldini2022/llm-cost-optimizer), which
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

1. Every variant answers the same 30 prompts (`eval/prompts.jsonl`) with greedy decoding and a fixed seed.
2. **Agreement with the reference:** for each prompt, how many leading words match the full-precision answer.
   "Early divergence" is the share of prompts where a variant departs within the first 10 words.
3. **Quality (optional):** an LLM judge scores every answer 1–10, using the same single-answer method as the
   llm-cost-optimizer study. The gate compares each variant's mean against the reference's.

Agreement catches *change*; the judge estimates whether the change *matters*. That project found two judges can
disagree sharply, so judge scores here are one signal among several, not the whole gate.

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

Rerun part of a launch with `--from validate` or `--stages gate,catalog`. Skip judge scores with `--skip-judge`.

## Tests

`python -m pytest tests` runs the metrics, the judge parser, and the whole pipeline in dry-run mode, including a gate
that blocks every variant.

## Roadmap

- **Platform qualification:** run the same template on an NVIDIA H100 as a "new GPU platform" and write a go/no-go
  qualification report against the AMD baseline.
- **Capacity plan:** turn measured throughput into GPU counts and monthly cost for a traffic forecast.
- **Incident game day:** break the serving path on purpose and write the postmortem and triage runbook.
- **Delivery plan:** the critical path and dependency graph for onboarding a model onto new hardware, with planned
  vs. actual stage times from `runs/`.
