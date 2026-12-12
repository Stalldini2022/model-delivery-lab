"""Incident game day: watch the endpoint, inject faults on purpose, and score detection and recovery.

  monitor  probes the endpoint every couple of seconds and logs UP / DEGRADED / DOWN to runs/gameday/
  drill    injects one fault and logs when it did, so the report can measure time to detect and recover
  report   joins the monitor logs and the event log into a results table with error-budget burn

Safety rules for every drill: it only touches what the pipeline owns (the llama-server it started, checked by
image name; helper processes it spawns itself, recorded with a secret token; model files under work/<model>/,
moved aside rather than overwritten), and `drill clear` undoes whatever is still active.
"""
import datetime as dt
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import ROOT

GD_DIR = ROOT / "runs" / "gameday"

DEFAULTS = {
    "availability_slo": 0.99,   # share of probes that must be UP over the window
    "slo_window_days": 30,
    "probe_interval_s": 2,
    "probe_timeout_s": 10,      # no answer in this long counts as DOWN: a user would give up
    "slow_probe_s": 2.0,        # a 32-token answer slower than this is DEGRADED (TTFT SLO is 1.5 s)
    "slow_decode_ratio": 0.5,   # decode below half of this session's baseline is DEGRADED
    "canary_every": 5,          # every Nth probe also sends a long prompt and checks which model answers
    "canary_tokens": 700,
    "heal_after": 3,            # --heal: consecutive DOWN probes before restarting
    "recovered_after": 3,       # consecutive UP probes that count as recovered
}

SCENARIOS = ["kill", "overload", "bad-config", "port-conflict", "corrupt-model", "slow-gpu", "judge-429",
             "judge-down", "redeploy"]


def config(template):
    return {**DEFAULTS, **((template or {}).get("gameday") or {})}


def stamp():
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def clock(t=None):
    return dt.datetime.fromtimestamp(t or time.time()).strftime("%H:%M:%S")


# -- event log -----------------------------------------------------------------------------------

def log_event(event, base=None, **fields):
    """Append one timestamped event (inject, clear, restart, rollback, result...) to runs/gameday/events.jsonl."""
    base = Path(base or GD_DIR)
    base.mkdir(parents=True, exist_ok=True)
    rec = {"t": time.time(), "at": dt.datetime.now().isoformat(timespec="seconds"), "event": event, **fields}
    with open(base / "events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def read_jsonl(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut off by Ctrl+C
    return out


# -- active faults (what `drill clear` undoes) -----------------------------------------------------

def _active_path(base):
    return Path(base or GD_DIR) / "active-faults.json"


def load_faults(base=None):
    p = _active_path(base)
    return json.loads(p.read_text()) if p.exists() else []


def save_faults(faults, base=None):
    p = _active_path(base)
    p.parent.mkdir(parents=True, exist_ok=True)
    if faults:
        p.write_text(json.dumps(faults, indent=2))
    elif p.exists():
        p.unlink()


def add_fault(fault, base=None):
    save_faults(load_faults(base) + [fault], base)


def kill_pid(pid, image=None):
    if os.name == "nt":
        cmd = ["taskkill", "/F", "/T", "/PID", str(pid)] + (["/FI", f"IMAGENAME eq {image}"] if image else [])
        subprocess.run(cmd, capture_output=True, text=True)
    else:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def _token_on_port(port):
    import httpx
    try:
        return httpx.get(f"http://127.0.0.1:{port}/drill-token", timeout=2).text.strip()
    except Exception:
        return None


def clear_faults(base=None, log=print):
    """Undo every fault a drill left active. Returns how many it cleared."""
    faults, left = load_faults(base), []
    for f in faults:
        try:
            if f["kind"] == "file":
                path, bak = Path(f["path"]), Path(f["backup"])
                if bak.exists():
                    os.replace(bak, path)
                    log(f"  Restored {path.name} from its drill backup")
                else:
                    log(f"  {path.name}: no drill backup left, nothing to restore")
            elif f["kind"] == "impostor":
                if _token_on_port(f["port"]) == f["token"]:  # proves the pid is still our helper, not a reused pid
                    kill_pid(f["pid"])
                    log(f"  Stopped the drill's port squatter (pid {f['pid']}) on port {f['port']}")
                else:
                    log(f"  The port squatter on {f['port']} is already gone")
            elif f["kind"] == "process":
                kill_pid(f["pid"], f.get("image"))
                log(f"  Stopped drill process {f.get('image', '')} (pid {f['pid']})")
        except OSError as e:
            log(f"  Could not clear {f}: {e}")
            left.append(f)
    save_faults(left, base)
    return len(faults) - len(left)


# -- probing ---------------------------------------------------------------------------------------

def probe(port, cfg=None, baseline_tps=None, canary_prompt=None, expect_variant=None, host="127.0.0.1"):
    """One synthetic check, the way a user would see the endpoint. Returns a dict with state UP/DEGRADED/DOWN."""
    import httpx
    cfg = cfg or DEFAULTS
    base = f"http://{host}:{port}"
    rec = {"t": time.time(), "state": "UP", "reason": "", "latency_s": None, "decode_tps": None}

    def down(reason):
        rec.update(state="DOWN", reason=reason)
        return rec

    try:
        h = httpx.get(base + "/health", timeout=2)
    except httpx.ConnectError:
        return down("connection refused: nothing is listening on the port")
    except httpx.TimeoutException:
        return down("/health timed out")
    except httpx.HTTPError as e:
        return down(f"/health failed: {type(e).__name__}")
    if h.status_code == 503:
        return down("server is up but still loading the model (/health 503)")
    if h.status_code != 200:
        return down(f"/health returned HTTP {h.status_code}: something other than llama-server holds the port?")
    body = {"messages": [{"role": "user", "content": "Count from 1 to 100, separated by spaces."}],
            "max_tokens": 32, "temperature": 0, "ignore_eos": True}
    t0 = time.perf_counter()
    try:
        r = httpx.post(base + "/v1/chat/completions", json=body, timeout=cfg["probe_timeout_s"])
    except httpx.TimeoutException:
        return down(f"no answer within {cfg['probe_timeout_s']}s")
    except httpx.HTTPError as e:
        return down(f"chat request failed: {type(e).__name__}")
    rec["latency_s"] = round(time.perf_counter() - t0, 3)
    if r.status_code != 200:
        return down(f"chat returned HTTP {r.status_code}: {r.text[:100]}")
    try:
        data = r.json()
        data["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return down("chat answer was not a valid completion")
    tps = (data.get("timings") or {}).get("predicted_per_second")
    rec["decode_tps"] = round(tps, 1) if tps else None
    problems = []
    if rec["latency_s"] > cfg["slow_probe_s"]:
        problems.append(f"slow: {rec['latency_s']:.2f}s for 32 tokens (limit {cfg['slow_probe_s']}s)")
    if baseline_tps and tps and tps < cfg["slow_decode_ratio"] * baseline_tps:
        problems.append(f"decode {tps:.0f} tok/s, under {cfg['slow_decode_ratio']:.0%} of the {baseline_tps:.0f} "
                        "tok/s baseline")
    if canary_prompt:
        rec["canary"] = True
        try:
            c = httpx.post(base + "/v1/chat/completions", timeout=cfg["probe_timeout_s"],
                           json={"messages": [{"role": "user", "content": canary_prompt}], "max_tokens": 1})
            if c.status_code != 200:
                problems.append(f"long-prompt canary failed: HTTP {c.status_code} {c.text[:80]}")
        except httpx.HTTPError as e:
            problems.append(f"long-prompt canary failed: {type(e).__name__}")
        if expect_variant:
            try:
                ids = [m.get("id", "") for m in httpx.get(base + "/v1/models", timeout=2).json().get("data", [])]
                if ids and not any(expect_variant.lower() in i.lower() for i in ids):
                    problems.append(f"serving {ids[0]!r}, expected {expect_variant}")
            except Exception:
                pass
    if problems:
        rec.update(state="DEGRADED", reason="; ".join(problems))
    return rec


def monitor(port, cfg, expected=lambda: None, heal=None, minutes=None, base=None, log=print, sleep=time.sleep):
    """Probe until Ctrl+C (or `minutes`), print every state change, log every probe. Returns the probe list."""
    from .loadtest import make_prompt
    base = Path(base or GD_DIR)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"monitor-{stamp()}.jsonl"
    canary = make_prompt(int(cfg["canary_tokens"] / 1.35), seed=99)
    probes, warm, baseline = [], [], None
    state, since, last_beat, down_run, last_heal = None, time.time(), 0, 0, 0
    t_end = time.time() + minutes * 60 if minutes else None
    log(f"Monitoring 127.0.0.1:{port} every {cfg['probe_interval_s']}s. Log: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    log("Leave this window open. Ctrl+C stops it and prints a summary.\n")
    try:
        with open(path, "a", encoding="utf-8") as f:
            n = 0
            while t_end is None or time.time() < t_end:
                n += 1
                is_canary = cfg["canary_every"] and n % cfg["canary_every"] == 0
                rec = probe(port, cfg, baseline, canary if is_canary else None, expected() if is_canary else None)
                probes.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if baseline is None and rec["state"] == "UP" and rec["decode_tps"]:
                    warm.append(rec["decode_tps"])
                    if len(warm) >= 5:
                        baseline = sorted(warm)[len(warm) // 2]
                        log(f"{clock()}  baseline decode speed {baseline:.0f} tok/s (32-token probe)")
                if rec["state"] != state:
                    held = f"  [{state} for {rec['t'] - since:.0f}s]" if state else ""
                    log(f"{clock(rec['t'])}  {rec['state']:<8} {rec['reason'] or _fmt_ok(rec)}{held}")
                    state, since, last_beat = rec["state"], rec["t"], rec["t"]
                elif rec["t"] - last_beat >= 30:
                    log(f"{clock(rec['t'])}  {rec['state']:<8} {rec['reason'] or _fmt_ok(rec)}")
                    last_beat = rec["t"]
                down_run = down_run + 1 if rec["state"] == "DOWN" else 0
                if heal and down_run >= cfg["heal_after"] and time.time() - last_heal > 60:
                    last_heal = time.time()
                    log(f"{clock()}  --heal: DOWN for {down_run} probes, healing")
                    heal()
                sleep(cfg["probe_interval_s"])
    except KeyboardInterrupt:
        pass
    log("\n" + summarize_probes(probes))
    return probes


def _fmt_ok(rec):
    if rec["latency_s"] is None:
        return ""
    return f"{rec['latency_s']:.2f}s" + (f", {rec['decode_tps']:.0f} tok/s" if rec.get("decode_tps") else "")


def summarize_probes(probes):
    if not probes:
        return "No probes."
    good = sum(p["state"] == "UP" for p in probes)
    return (f"{len(probes)} probes over {(probes[-1]['t'] - probes[0]['t']) / 60:.1f} min: {good / len(probes):.1%} UP, "
            f"{sum(p['state'] == 'DEGRADED' for p in probes)} DEGRADED, {sum(p['state'] == 'DOWN' for p in probes)} DOWN")


# -- report ----------------------------------------------------------------------------------------

def _with_coverage(probes, cap=60.0):
    """Each probe stands for the time until the next probe of the same monitor session (capped)."""
    probes = sorted(probes, key=lambda p: p["t"])
    for a, b in zip(probes, probes[1:]):
        a["covers"] = min(b["t"] - a["t"], cap)
    if probes:
        probes[-1]["covers"] = 0.0
    return probes


def load_logs(base=None, since=None):
    base = Path(base or GD_DIR)
    probes = []
    for p in sorted(base.glob("monitor-*.jsonl")):
        probes += _with_coverage(read_jsonl(p))
    events = read_jsonl(base / "events.jsonl") if (base / "events.jsonl").exists() else []
    if since is not None:
        probes = [p for p in probes if p["t"] >= since]
        events = [e for e in events if e["t"] >= since]
    return sorted(probes, key=lambda p: p["t"]), sorted(events, key=lambda e: e["t"])


ACTIONS = ("restart", "rollback", "clear", "auto-restart", "auto-rollback")


def analyze(probes, events, cfg=None):
    """One row per injected fault: time to detect, to first action, to recover, and the bad minutes it cost."""
    cfg = cfg or DEFAULTS
    injects = [e for e in events if e["event"] == "inject"]
    rows = []
    for i, inj in enumerate(injects):
        t0 = inj["t"]
        end = injects[i + 1]["t"] if i + 1 < len(injects) else float("inf")
        win = [p for p in probes if t0 <= p["t"] < end]
        evs = [e for e in events if t0 <= e["t"] < end]
        bad = next((k for k, p in enumerate(win) if p["state"] != "UP"), None)
        row = {"scenario": inj.get("scenario"), "injected": t0, "detail": inj.get("detail", ""),
               "probes": len(win), "detected": None, "how": None, "recovered": None, "first_action": None,
               "actions": [f"{e['event']}{' ' + e['detail'] if e.get('detail') else ''}" for e in evs
                           if e["event"] in ACTIONS],
               "results": [e.get("detail", "") for e in evs if e["event"] == "result"],
               "bad_s": round(sum(p.get("covers", 0) for p in win if p["state"] != "UP"), 1),
               "states": sorted({p["state"] for p in win})}
        if bad is not None:
            row["detected"], row["how"] = win[bad]["t"], f"{win[bad]['state']}: {win[bad]['reason']}"
            need = cfg["recovered_after"]
            for k in range(bad + 1, len(win)):
                streak = win[k:k + need]
                if len(streak) == need and all(p["state"] == "UP" for p in streak):
                    row["recovered"] = win[k]["t"]
                    break
            act = next((e for e in evs if e["event"] in ACTIONS and e["t"] >= win[bad]["t"]), None)
            row["first_action"] = act["t"] if act else None
        rows.append(row)
    return rows


def budget_minutes(cfg):
    return (1 - cfg["availability_slo"]) * cfg["slo_window_days"] * 24 * 60


def _secs(a, b):
    return f"{b - a:.0f}s" if a is not None and b is not None else "-"


def report(rows, probes, cfg, source=""):
    budget = budget_minutes(cfg)
    good = sum(p["state"] == "UP" for p in probes)
    lines = ["# Game day results (measured)", ""]
    if source:
        lines += [source, ""]
    lines += [f"**SLO:** {cfg['availability_slo']:.2%} of probes UP over {cfg['slo_window_days']} days, which leaves an "
              f"error budget of **{budget:.0f} bad minutes** a window. A probe is UP when /health is 200 and a 32-token "
              f"answer comes back within {cfg['slow_probe_s']} s at normal decode speed; DEGRADED and DOWN both "
              f"count against the budget.", ""]
    if probes:
        lines += [f"Monitor: {len(probes)} probes, {good / len(probes):.1%} UP during the game day "
                  "(a game day breaks things on purpose, so this number is expected to be bad).", ""]
    lines += ["| # | Scenario | Injected | Detected (TTD) | First action (after detect) | Recovered (TTR from inject) "
              "| Bad min | Budget used | How it was detected |",
              "| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |"]
    total = 0.0
    for n, r in enumerate(rows, 1):
        bad_min = r["bad_s"] / 60
        total += bad_min
        det = f"{clock(r['detected'])} ({_secs(r['injected'], r['detected'])})" if r["detected"] else "not by the monitor"
        act = _secs(r["detected"], r["first_action"]) if r["first_action"] else "-"
        rec = (f"{clock(r['recovered'])} ({_secs(r['injected'], r['recovered'])})" if r["recovered"] else
               "-" if not r["detected"] else "not within the log")
        how = (r["how"] or "; ".join(r["results"]) or "-").replace("|", "/")
        lines.append(f"| {n} | {r['scenario']} | {clock(r['injected'])} | {det} | {act} | {rec} | {bad_min:.1f} "
                     f"| {bad_min / budget:.2%} | {how[:160]} |")
    lines += ["", f"**Total:** {total:.1f} bad minutes, {total / budget:.0%} of one window's error budget.", ""]
    notes = [(n, r) for n, r in enumerate(rows, 1) if r["actions"] or r["results"]]
    if notes:
        lines += ["Actions and drill results:", ""]
        for n, r in notes:
            parts = r["actions"] + [f"result: {x}" for x in r["results"]]
            lines.append(f"- {n}. {r['scenario']}: " + "; ".join(parts))
    return "\n".join(lines)


# -- helpers the drills spawn ----------------------------------------------------------------------

# A stand-in for "some other program grabbed the port": answers 404 to everything except /drill-token, and exits by
# itself after an hour so a forgotten drill can't squat on the port for ever.
SQUATTER = r"""
import sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, token = int(sys.argv[1]), sys.argv[2]
class H(BaseHTTPRequestHandler):
    def _reply(self):
        code, body = (200, token) if self.path == "/drill-token" else (404, "drill port squatter, not llama-server")
        self.send_response(code); self.end_headers(); self.wfile.write(body.encode())
    do_GET = do_POST = _reply
    def log_message(self, *a): pass
srv = HTTPServer(("127.0.0.1", port), H); srv.timeout = 1
end = time.time() + 3600
while time.time() < end:
    srv.handle_request()
"""


def spawn_squatter(port, base=None):
    token = secrets.token_hex(8)
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if os.name == "nt" else {}
    proc = subprocess.Popen([sys.executable, "-c", SQUATTER, str(port), token], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, **kwargs)
    add_fault({"kind": "impostor", "pid": proc.pid, "port": port, "token": token}, base)
    for _ in range(50):
        if _token_on_port(port) == token:
            return proc
        time.sleep(0.1)
    return proc


def corrupt_file(path, base=None, keep_bytes=32 << 20):
    """Move the model aside (kept, byte for byte) and leave a truncated copy where it was."""
    path = Path(path)
    bak = path.with_name(path.name + ".drill-bak")
    if bak.exists():
        raise SystemExit(f"{bak.name} already exists: an earlier corrupt-model drill is still active. "
                         "Run: python deliver.py drill clear")
    os.replace(path, bak)
    add_fault({"kind": "file", "path": str(path), "backup": str(bak)}, base)
    with open(bak, "rb") as src, open(path, "wb") as dst:
        dst.write(src.read(min(keep_bytes, max(1, bak.stat().st_size // 2))))
    return bak


class FakeJudge:
    """A local stand-in for OpenRouter: 429s for the first `fail` calls (with Retry-After), then real-looking scores."""

    def __init__(self, fail=3, retry_after=2):
        self.calls, self.fail, self.retry_after = 0, fail, retry_after
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.calls += 1
                if outer.calls <= outer.fail:
                    body = {"error": {"message": "Rate limit exceeded (drill)", "code": 429}}
                    self.send_response(429)
                    self.send_header("Retry-After", str(outer.retry_after))
                else:
                    body = {"id": "drill", "object": "chat.completion", "created": int(time.time()), "model": "drill",
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": "Fine answer. Rating: [[7]]"}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
                    self.send_response(200)
                data = json.dumps(body).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def judge_drill(mode, base=None, n=3, sleep=time.sleep, log=print):
    """judge-429: does pacing + Retry-After ride out a rate limit? judge-down: does the pipeline fail closed?
    Uses a local fake server or a closed port, and a placeholder key, so no real key or API call is involved."""
    from .judge import Judge
    from .stages import check_judge_coverage
    fake = FakeJudge(fail=n) if mode == "judge-429" else None
    url = fake.url if fake else f"http://127.0.0.1:{closed_port()}/v1"
    judge = Judge("drill-judge", url, rpm=0, sleep=sleep, api_key="drill-placeholder-not-a-key")
    scenario = mode
    log_event("inject", base, scenario=scenario,
              detail="judge returns 429 for the first calls" if fake else "judge API unreachable")
    t0 = time.time()
    try:
        scores = [judge.score(f"drill question {i}", "drill answer", retries=3) for i in range(n)]
    finally:
        if fake:
            fake.close()
    secs = time.time() - t0
    ok = sum(s is not None for s in scores)
    if fake:
        passed = ok == n
        detail = (f"{ok}/{n} scored after {fake.calls - ok} rate-limited calls; recovered in {secs:.1f}s "
                  f"({'PASS' if passed else 'FAIL'}: waits, then completes)")
    else:
        try:
            check_judge_coverage("drill", ok, n)
            passed, why = False, "FAIL: the gate would have passed with no judge"
        except SystemExit as e:
            passed, why = True, f"PASS: fails closed ({str(e)[:70]}...)"
        detail = f"{ok}/{n} scored in {secs:.1f}s; {why}"
    log_event("result", base, scenario=scenario, detail=detail, passed=passed)
    log_event("clear", base, scenario=scenario, detail="drill finished")
    log(f"  {detail}")
    return passed, detail
