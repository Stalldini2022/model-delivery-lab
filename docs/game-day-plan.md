# Game-day plan: breaking the Qwen endpoint on purpose

A game day injects realistic faults into a running service, on a schedule, to find out three things before a real
incident does: does monitoring notice, does the runbook work, and how long does recovery take. This one runs on a single
laptop in about 90 minutes. It is practice for the process, not a claim about fleet-scale operations.

## 1. Objectives

1. Measure **time to detect** (TTD) and **time to recover** (TTR) for each fault, with timestamps from tooling rather
   than memory.
2. Test the [runbook](runbook.md): every playbook used at least once, and every gap written down.
3. Test the safety rails the pipeline claims: restart refuses a damaged file, rollback skips gate-rejected variants,
   validate fails closed when the judge is down, judge pacing rides out 429s.
4. Put a price on each failure in **error budget** terms, so the fixes can be prioritized by what they would save.

## 2. SLO and error budget

| | |
| --- | --- |
| SLI | Share of synthetic probes that are UP (every 2 s: `/health` 200, then a 32-token answer within 2 s at normal decode speed, and every 5th probe a ~700-token canary plus a model-identity check) |
| SLO | 99.0% over 30 days |
| Error budget | 1% of 30 days = **432 bad minutes** a window |
| Budget policy | Burn over 50% in a window: freeze promotions until the fixes land. Over 100%: only reliability work. |

Why 99%: one node with no redundancy can't do better than its restart time allows. Every planned redeploy is a few
seconds of DOWN, and a crash with a human in the loop is minutes. The game day measures how much of the budget each kind
of event costs, which is what you need to argue for redundancy (a second node, blue/green deploys) with numbers.

How the budget maps to the capacity plan: the latency SLO there (TTFT p95 <= 1.5 s, per-user p5 >= 20 tok/s) is
what a load test measures. The probe here is the always-on, coarse version of it: a probe slower than 2 s counts as bad.

## 3. Scope and safety

- **In scope:** the llama-server the pipeline started, port 8081, model files under `work\qwen2.5-1.5b-instruct\`, and
  the judge path (simulated locally).
- **Never touched:** other processes, other files, the real OpenRouter API, the GPU driver or power settings.
- Every drill is reversible. `drill corrupt-model` moves the real file to `*.drill-bak` and leaves a truncated copy, so
  nothing is overwritten. The port squatter exits by itself within an hour. `drill clear` undoes whatever is still
  active, and is safe to run any time.
- **Abort** if anything outside the scope misbehaves, the laptop runs hot, or you lose track of what is injected. Run
  `python deliver.py drill clear`, then `python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml`.
- No API key is needed or used. Don't set `OPENROUTER_API_KEY` in the game-day windows.

**Known bias:** you inject and respond, so detection isn't blind. Two ways to keep the numbers honest: respond only to
what the monitor window shows, not to what you know you injected, and run some drills a second time with
`monitor --heal` to measure automated recovery against your manual time.

## 4. Setup

Two cmd windows, both in `C:\Projects\model-delivery-lab` with the venv active.

- **Window A (monitor):** `python deliver.py monitor templates\qwen2.5-1.5b-instruct.yaml`. Leave it running the whole time.
- **Window B (operator):** drills and fixes.

Preflight, in window B:

- `python deliver.py status` shows Q4_K_M `serving`.
- `python deliver.py verify templates\qwen2.5-1.5b-instruct.yaml` shows ok for all three files.
- Window A shows UP and has printed a baseline decode speed.
- On mains power, performance power mode, nothing else heavy on the GPU.

## 5. Scenarios

Run them in this order: the gentle ones first, the destructive ones once rollback has been seen working. Leave a minute
of UP between scenarios so the report can separate them.

| # | Scenario | Real-world analogue | Inject (window B) | Hypothesis: detection | Expected recovery | Pass if |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | redeploy | A planned release | `drill redeploy` | DOWN for a few seconds per restart | By itself | Both redeploys succeed (no port race); downtime under 15 s each |
| 2 | kill | Process crash, OOM kill | `drill kill` | DOWN within one probe (2 s) | `restart` | TTR under 2 min by hand |
| 3 | overload | Traffic spike past capacity | `drill overload` (12 users x 2048-token prompts, 60 s) | DEGRADED or DOWN (probes queue behind the load) within 10 s | Drains by itself after the load stops | Recovered within 30 s of the load ending; no errors, only waiting |
| 4 | slow-gpu | Thermal or power throttling, a noisy neighbour | `drill slow-gpu` (llama-bench competing for 90 s) | DEGRADED on decode speed, if the slowdown passes 50% | By itself after the load stops | Detected; if not, record that the threshold missed it |
| 5 | bad-config | A bad config push | `drill bad-config` (512 tokens per slot) | Canary fails within ~10 s (every 5th probe), if this build rejects over-long prompts | `rollback` | Rollback returns to 4096 tokens per slot |
| 6 | corrupt-model | Disk fault, partial copy, then a crash | `drill corrupt-model` | DOWN within one probe | `restart` refuses the file, then `rollback` to Q8_0 | Restart refuses; rollback serves Q8_0; `drill clear` and `restart --variant Q4_K_M` return to normal |
| 7 | port-conflict | Another app takes the port | `drill port-conflict` | DOWN ("HTTP 404", something else on the port) | Find the owner, `drill clear`, `restart` | Restart refuses to kill the stranger, and says who holds the port |
| 8 | judge-429 | Upstream rate limit (incident 2) | `drill judge-429` | Self-contained | Waits and completes | All scored, Retry-After honored |
| 9 | judge-down | Upstream outage | `drill judge-down` | Self-contained | The gate fails closed | Validate would stop, not pass unjudged |
| 10 | kill, automated (optional) | Same as 2, with a supervisor | Restart window A with `--heal`, then `drill kill` | DOWN | The monitor restarts it after 3 DOWN probes | Automated TTR well under the manual one |

Each scenario's full commands, one line at a time, are in the thread where this plan was handed over and in section 7.

## 6. Timeline (about 90 minutes)

| Time | Step |
| --- | --- |
| 0:00 | Setup and preflight (section 4) |
| 0:10 | Scenarios 1 to 4 (self-recovering or one-command fixes) |
| 0:35 | Scenarios 5 to 7 (rollback and triage) |
| 1:00 | Scenarios 8 to 9 (judge), optional 10 |
| 1:10 | Stop the monitor (Ctrl+C), `python deliver.py report`, fill in [game-day-results.md](game-day-results.md) |
| 1:30 | Back to normal: Q4_K_M serving, `verify` all ok, `drill clear` reports 0 faults |

## 7. Command reference

```bat
python deliver.py monitor templates\qwen2.5-1.5b-instruct.yaml
python deliver.py drill list
python deliver.py drill <scenario> templates\qwen2.5-1.5b-instruct.yaml
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml
python deliver.py rollback templates\qwen2.5-1.5b-instruct.yaml
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml --variant Q4_K_M
python deliver.py drill clear
python deliver.py report
```

`report` joins `runs\gameday\monitor-*.jsonl` (every probe) and `runs\gameday\events.jsonl` (every inject, clear,
restart, rollback and drill result) into one row per scenario: injected, detected (TTD), first action, recovered (TTR
from inject, after 3 UP probes in a row), bad minutes, and the share of the 432-minute budget. `--since 14:00` limits it
to today's session.

## 8. What to look for

- **Detection gaps.** Any fault the monitor doesn't flag is a finding, not a failed drill. Two candidates to watch:
  slow-gpu (is a 50% drop the right threshold?) and bad-config (does this llama.cpp build reject an over-long prompt, or
  quietly truncate it?).
- **Time to mitigate versus time to recover.** A long gap between detection and first action points to the runbook or
  the tooling, while a long gap after the action points to the system (model load time, port release).
- **Budget arithmetic.** If a crash costs about 2 minutes with a human in the loop, 432 minutes allows about 200 of them
  a month. If a planned redeploy costs 5 s, daily releases cost about 2.5 minutes a month. That's the case for or against
  blue/green, made with numbers.
