# Runbook: Qwen2.5-1.5B-Instruct endpoint (llama-server, one Radeon 8060S)

The on-call guide for the endpoint `deliver.py` deploys. It is written for one node in a home lab, but it is laid out
the way a production runbook would be: what the service is, how to tell what is wrong, what to do first, how to
roll back, and what to tell people. Every procedure here was exercised in the game day
([game-day-plan.md](game-day-plan.md)); the measured times go in [game-day-results.md](game-day-results.md).

Commands are for Windows cmd, run from `C:\Projects\model-delivery-lab` with the venv active. Type one line at a time.

## 1. The service

| | |
| --- | --- |
| What | OpenAI-compatible chat endpoint, `http://127.0.0.1:8081/v1` |
| Model | Qwen2.5-1.5B-Instruct, served variant in `catalog.yaml` (status `serving`); today Q4_K_M |
| Process | `llama-server.exe` from `C:\Tools\llama.cpp` (Vulkan build 12977), pid in `work\qwen2.5-1.5b-instruct\server.pid` |
| Config | `templates\qwen2.5-1.5b-instruct.yaml`, `serve` section: port 8081, 8 slots x 4096 tokens (the capacity plan's choice) |
| Logs | `work\qwen2.5-1.5b-instruct\serve-<variant>.log` (server), `runs\gameday\` (monitor and events) |
| Health | `python deliver.py monitor templates\qwen2.5-1.5b-instruct.yaml` |
| SLO | 99% of probes UP over 30 days (432 bad minutes of budget). Latency SLO from the capacity plan: TTFT p95 <= 1.5 s, per-user decode p5 >= 20 tok/s |
| Capacity | Short prompts (~256 tokens): 8 users within the SLO at 8 slots, 16+ at 16 slots. Long prompts (~2048): **2 users**, whatever the slot count, because prefill sets TTFT ([capacity-plan.md](capacity-plan.md)) |
| Upstream | OpenRouter LLM judge, only for releasing new variants. Serving never calls it. |

What the monitor's states mean:

- **UP**: `/health` is 200 and a 32-token answer arrives within 2 s at normal decode speed.
- **DEGRADED**: it answers, but slowly, slower than half the session's baseline decode speed, fails the long-prompt
  canary, or serves a different model than the deployment record says.
- **DOWN**: nothing listening, still loading, an HTTP error, something else on the port, or no answer in 10 s.

## 2. Severity

| Sev | Meaning | Examples | Response |
| --- | --- | --- | --- |
| SEV1 | Endpoint DOWN | Server crashed, port taken, model file damaged | Act now. Restart or roll back first, investigate after. |
| SEV2 | Endpoint DEGRADED | Overload, slow GPU, bad config push | Act within 15 min. Shed load or roll back. |
| SEV3 | No user impact, release path blocked | Judge 429s or outage, a failed gate | Freeze promotions. Fix in working hours. |
| SEV1 (security) | Secret exposed | API key in a paste, a file or a log | Rotate the key at once, whatever else is going on. |

## 3. First five minutes

1. Look at the monitor window: which state, which reason, since when.
2. Write down the time. Every later number (time to detect, time to recover) starts here.
3. Check what is serving and whether the files are intact:

```bat
python deliver.py status
```
```bat
python deliver.py verify templates\qwen2.5-1.5b-instruct.yaml
```

4. Check what holds the port, if the endpoint is DOWN:

```bat
netstat -ano | findstr :8081
```
```bat
tasklist | findstr /I "llama python"
```

5. Read the end of the server log (the variant from `status`):

```bat
powershell -command "Get-Content work\qwen2.5-1.5b-instruct\serve-Q4_K_M.log -Tail 30"
```

6. Pick the playbook below from the symptom. **Mitigate first** (restart, roll back, shed load), find the root cause
   once users are served again.

## 4. Playbooks by symptom

### 4.1 DOWN: "connection refused: nothing is listening"

The server process is gone (crash, killed, laptop slept).

```bat
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml
```

`restart` checks the model file against the catalog hash, frees the port, relaunches with the deployment's config and
smoke-tests it. If it refuses because of the hash, go to 4.5. If it crashes again within minutes, roll back (4.6) and
read the server log. Once it is serving again, find out why it died: the end of the log, Windows Event Viewer, sleep
settings.

### 4.2 DOWN: "/health returned HTTP 404" or restart says "Port 8081 is still in use by ..."

Another program holds the port. `restart` never kills anything that isn't a llama-server, by design.

1. Find the owner: `netstat -ano | findstr :8081`, then `tasklist /FI "PID eq <pid>"`.
2. If it is the game day's stand-in, run `python deliver.py drill clear`.
3. If it is a leftover `llama-server.exe`, `restart` stops it by itself.
4. If it is another app, close that app, or move the endpoint: change `serve.port` in the template and tell clients.
5. Then:

```bat
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml
```

Background: the first real deploy hit a related race. The old server was stopped, but Windows hadn't released the
port yet when the new one checked it. Deploy now waits up to 30 s for the port (incident 1 below).

### 4.3 DEGRADED: "slow" with many requests in flight (overload)

Demand is above capacity. With long prompts, anything past 2 users queues whatever the slot count, and TTFT grows by about one
prefill time per waiting request.

- **Mitigate:** shed load. Stop or throttle the client sending the most traffic. On this node there is no gateway to
  rate-limit, so the client is where you shed.
- **If the traffic is mostly short prompts:** more slots help. 16 slots served 16 short-prompt users within the SLO:
  `python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml --np 16`
- **If the prompts are long:** more slots don't help (prefill is the bottleneck). Only more nodes or a faster GPU do.
- It recovers by itself once the queue drains. Confirm three UP probes in a row before calling it resolved.

### 4.4 DEGRADED: decode speed under half the baseline, little traffic (slow GPU)

Something else is using the GPU, or it is throttled for power or heat (on battery, a quiet power mode, a hot room).

- Check that the laptop is on mains power and in a performance power mode.
- `tasklist | findstr /I "llama"`: a stray `llama-bench` or a second server? In Task Manager, the GPU column shows
  who else is using it.
- No quick fix from the endpoint side. If it lasts, shed load so the slower GPU stays within the SLO.

### 4.5 Restart refuses: "Not serving Q4_K_M: sha256 ... does not match the catalog"

The model file changed since it was released (disk fault, partial copy, someone rebuilt it). Don't serve it. Roll back:

```bat
python deliver.py rollback templates\qwen2.5-1.5b-instruct.yaml
```

Then repair at leisure: rebuild the variant (`python deliver.py run templates\qwen2.5-1.5b-instruct.yaml --stages
quantize,catalog` re-quantizes from F16 and records new hashes; rerun validate and gate before serving it again), or,
during a game day, `python deliver.py drill clear` puts the original back.

Don't run the catalog stage while a file is damaged: it records the current hash, so the damage would be blessed.

### 4.6 DEGRADED: "long-prompt canary failed" or "serving X, expected Y" (bad push)

A deploy changed something it shouldn't have: a smaller context, the wrong model. Short requests still work, so
it can look healthy at a glance. Roll back to the last good deployment:

```bat
python deliver.py rollback templates\qwen2.5-1.5b-instruct.yaml
```

### 4.7 SEV3: judge 429s ("Rate limit exceeded: new-account-rpm")

OpenRouter limits new accounts to 20 requests a minute for the judge model. The judge paces itself at `judge_rpm` (18)
and waits as long as `Retry-After` says, and scores are cached, so 429 lines during validate are waits, not failures.
Nothing to do unless validate stops making progress. If you need more throughput, the fix is a higher account limit,
not a higher `judge_rpm`.

### 4.8 SEV3: judge unreachable or failing

Serving is not affected. Releasing is: if the judge scores fewer than half the answers, validate stops with an error
rather than letting a variant through unjudged ("fail closed"). Options: wait and rerun `--from validate` (cached scores
are reused), or release on agreement alone with `--skip-judge`, where early divergence becomes a blocker again, which is
stricter.

### 4.9 SEV1 (security): API key exposed

It happened twice on day one: the key appeared in terminal output pasted into a chat.

1. Revoke the key on OpenRouter now. Assume it's compromised the moment it leaves your machine.
2. Create a new key. Set it in the one cmd window that needs it, never in a file:
   `set "OPENROUTER_API_KEY=..."`
3. Run `cls` before copying any output from that window.
4. Check the OpenRouter activity page for calls you didn't make.

## 5. Rollback

`python deliver.py rollback templates\qwen2.5-1.5b-instruct.yaml` serves the first of these whose file matches the
catalog and which didn't fail the gate:

1. earlier good deployments, newest first (deploy, restart and rollback each record one in `state.json`; drill
   deployments are never targets);
2. variants that passed the gate, in the template's preference order (today: Q8_0, which is 1.65 GB and about 120
   tok/s against Q4_K_M's 177);
3. the reference F16 (3.1 GB, about 68 tok/s, full quality).

`--to Q8_0` picks a target yourself. `--force` allows a gate-rejected variant (don't). It updates the catalog
statuses, so `status` always shows what is really serving. To return to the normal variant after the incident:

```bat
python deliver.py restart templates\qwen2.5-1.5b-instruct.yaml --variant Q4_K_M
```

A rollback to Q8_0 trades speed for safety. At 120 tok/s single-user it still clears the 20 tok/s floor easily, but
the capacity numbers in the plan were measured on Q4_K_M, so expect fewer users within the SLO until you return.

## 6. Comms

One owner speaks. Post at the start, at every change of state, and at least every 30 minutes for SEV1 (60 for SEV2).

**Initial**
> [SEV1] Qwen endpoint DOWN since 14:02. Impact: all chat requests fail. Cause: under investigation (server process
> exited). Mitigation: restarting now. Next update by 14:15.

**Update**
> [SEV1] Restart refused: the Q4_K_M model file fails its integrity check. Rolling back to Q8_0 (passed the gate, about
> a third slower). Next update by 14:20.

**Resolved**
> [Resolved] Endpoint UP on Q8_0 since 14:09 (7 min of impact, 1.6% of the monthly error budget). Q4_K_M will be
> rebuilt and revalidated before it returns. Postmortem by Friday.

For SEV3 (judge), tell whoever is waiting on a release, not the endpoint's users.

## 7. After the incident

Write it up within a few days, blameless, in the results file's format: timeline (inject or start, detect, first
action, recovered), impact in bad minutes and share of the error budget, what went well, what was hard, and action
items with an owner and a date. If the incident burned more than half of the month's budget, freeze promotions until
the action items that would have prevented it are done.

## 8. Incidents so far (first real run, Dec 12)

| # | What happened | Impact | Detected by | Fix |
| --- | --- | --- | --- | --- |
| 1 | Redeploy failed: the old server was stopped, but Windows still held port 8081 when the new one checked | Endpoint down until a manual `taskkill` and rerun | The deploy's own port check | Deploy waits up to 30 s for the port, and stops a leftover llama-server on it (commit c539670) |
| 2 | OpenRouter 429s: new accounts get 20 requests/min for the judge model, and validate sent faster | Judged validate slowed down, noisy logs; no scores lost (120/120) | Error lines in validate output | Pace at 18/min, honor Retry-After, cache scores by prompt and answer (commit 871b097) |
| 3 | The OpenRouter key appeared in pasted terminal output, twice | Key exposed; rotated both times | Spotted in the paste | Key only in the window's environment, `cls` before copying output, never in files |
