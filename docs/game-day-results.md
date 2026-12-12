# Game-day results: Qwen2.5-1.5B endpoint

_Template: fill in after the game day. Paste the output of `python deliver.py report` into section 3; it is generated
from the logs, so the times in it are measured, not remembered. Everything in brackets is a placeholder._

## 1. Summary

- **Date / duration:** [date], [start] to [end]
- **System:** Qwen2.5-1.5B-Instruct [variant] on llama-server (llama.cpp Vulkan build 12977), Radeon 8060S, [slots] x
  4096 tokens, port 8081
- **Participants:** [name] (injector, responder and scribe: a solo game day, so detection was not blind)
- **Headline:** [one or two sentences: what held, what broke, the biggest finding]
- **Error budget:** [X] bad minutes in total, [Y]% of the 432-minute window (SLO: 99% of probes UP over 30 days)

## 2. Scorecard

| # | Scenario | Detected? | TTD | TTR | Bad min | Budget | Runbook worked? | Pass? |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | redeploy | | | | | | | |
| 2 | kill | | | | | | | |
| 3 | overload | | | | | | | |
| 4 | slow-gpu | | | | | | | |
| 5 | bad-config | | | | | | | |
| 6 | corrupt-model | | | | | | | |
| 7 | port-conflict | | | | | | | |
| 8 | judge-429 | n/a | n/a | | 0 | 0% | | |
| 9 | judge-down | n/a | n/a | | 0 | 0% | | |
| 10 | kill with `--heal` (optional) | | | | | | | |

TTD: inject to the first non-UP probe. TTR: inject to the first of three UP probes in a row.

## 3. Measured report

[Paste the output of `python deliver.py report` here.]

## 4. Per-scenario notes

For each scenario: what the monitor said, what you did, anything that surprised you or slowed you down.

### [scenario]
- **Saw:** [monitor line, e.g. `14:02:13 DOWN connection refused`]
- **Did:** [commands, in order]
- **Surprise / friction:** [...]
- **Runbook change:** [section and edit, or none]

## 5. Findings and action items

| # | Finding | Action | Owner | Due | Budget it would save |
| ---: | --- | --- | --- | --- | --- |
| 1 | [e.g. a single node means every redeploy is downtime] | [e.g. blue/green: start the new server on a second port, switch, then stop the old one] | [name] | [date] | [~N min/month] |

## 6. Error-budget view

- Bad minutes by cause: [crash X, overload Y, bad push Z, planned redeploy W]
- At today's measured costs, the monthly budget (432 min) allows about [N] crashes with a human responding, or [M]
  planned redeploys.
- What would change the picture most: [e.g. automated restart cuts crash cost from X to Y min]

## 7. What I'd do differently at production scale

[Short and honest: what this single-node lab can't show (multi-node failover, load balancer health checks, paging and
handoffs, real traffic), and how the same method would extend to it.]
