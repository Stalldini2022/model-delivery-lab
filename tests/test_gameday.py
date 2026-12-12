import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delivery import gameday  # noqa: E402
from delivery.config import load_template  # noqa: E402
from delivery.ops import check_integrity, rollback, rollback_candidates, serve  # noqa: E402
from delivery.stages import STAGE_FUNCS, Run  # noqa: E402
from delivery.tools import DryRunJudge, DryRunTools  # noqa: E402

TEMPLATE = ROOT / "templates" / "qwen2.5-1.5b-instruct.yaml"


def _delivered(tmp_path):
    t = load_template(TEMPLATE)
    settings = {"work_dir": str(tmp_path), "catalog_dir": str(tmp_path)}
    wd = tmp_path / t["name"]
    wd.mkdir(parents=True, exist_ok=True)
    run = Run(t, settings, DryRunTools(settings), wd, DryRunJudge())
    for stage in STAGE_FUNCS:
        STAGE_FUNCS[stage](run)
    return run


def _statuses(tmp_path):
    cat = yaml.safe_load((tmp_path / "catalog_dryrun.yaml").read_text())
    return {m["variant"]: m["status"] for m in cat["models"]}


# -- restart / rollback ------------------------------------------------------------------------------

def test_rollback_undoes_a_bad_config_push(tmp_path):
    run = _delivered(tmp_path)
    good = dict(run.state["deployment"])
    serve(run, good["variant"], good["parallel"], 512, reason="drill bad-config", force=True, log=lambda *a: None)
    assert run.state["deployment"]["ctx_per_slot"] == 512
    rec, _ = rollback(run, log=lambda *a: None)
    assert (rec["variant"], rec["ctx_per_slot"]) == (good["variant"], good["ctx_per_slot"])
    assert _statuses(tmp_path)[good["variant"]] == "serving"


def test_corrupt_file_is_refused_and_rollback_picks_another_variant(tmp_path):
    run = _delivered(tmp_path)
    served = run.state["deployment"]["variant"]
    run.path(served).write_bytes(b"truncated")
    assert check_integrity(run, served)[0] is False
    with pytest.raises(SystemExit, match="Not serving"):
        serve(run, served, log=lambda *a: None)
    rec, _ = rollback(run, log=lambda *a: None)
    assert rec["variant"] != served
    st = _statuses(tmp_path)
    assert st[rec["variant"]] == "serving" and st[served] != "serving"


def test_serve_refuses_a_gate_rejected_variant_unless_forced(tmp_path):
    run = _delivered(tmp_path)
    name = "Q8_0"
    run.state["gate"]["decisions"][name]["pass"] = False
    with pytest.raises(SystemExit, match="failed the gate"):
        serve(run, name, log=lambda *a: None)
    rec, _ = serve(run, name, reason="forced", force=True, log=lambda *a: None)
    assert rec["variant"] == name
    assert all(c[0] != name for c in rollback_candidates(run))


def test_drill_deployments_are_never_rollback_targets(tmp_path):
    run = _delivered(tmp_path)
    v = run.state["deployment"]["variant"]
    serve(run, v, 4, 512, reason="drill bad-config", force=True, log=lambda *a: None)
    serve(run, v, 4, 256, reason="drill bad-config", force=True, log=lambda *a: None)
    assert all(c[2] not in (256, 512) for c in rollback_candidates(run))


# -- faults ------------------------------------------------------------------------------------------

def test_corrupt_then_clear_restores_the_file_exactly(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(bytes(range(256)) * 400)
    original = model.read_bytes()
    gameday.corrupt_file(model, base=tmp_path, keep_bytes=1000)
    assert model.stat().st_size == 1000
    with pytest.raises(SystemExit, match="still active"):
        gameday.corrupt_file(model, base=tmp_path)
    assert gameday.clear_faults(base=tmp_path, log=lambda *a: None) == 1
    assert model.read_bytes() == original
    assert gameday.load_faults(tmp_path) == []


def test_judge_429_drill_waits_then_completes(tmp_path):
    waits = []
    passed, detail = gameday.judge_drill("judge-429", base=tmp_path, sleep=waits.append, log=lambda *a: None)
    assert passed, detail
    assert waits.count(2.0) == 3  # honored Retry-After: 2 for each 429


def test_judge_down_drill_fails_closed(tmp_path):
    passed, detail = gameday.judge_drill("judge-down", base=tmp_path, n=2, sleep=lambda s: None, log=lambda *a: None)
    assert passed and "fails closed" in detail


# -- probe -------------------------------------------------------------------------------------------

class _FakeLlama:
    def __init__(self):
        self.health, self.ctx_ok, self.model = 200, True, "qwen2.5-1.5b-instruct-Q4_K_M.gguf"
        outer = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    self._send(outer.health, {"status": "ok"})
                else:
                    self._send(200, {"data": [{"id": outer.model}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if len(req["messages"][0]["content"]) > 1000 and not outer.ctx_ok:
                    return self._send(400, {"error": {"message": "exceeds the available context size"}})
                self._send(200, {"choices": [{"message": {"content": "1 2 3"}}],
                                 "timings": {"predicted_per_second": 150.0}})

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def test_probe_states():
    fake = _FakeLlama()
    try:
        assert gameday.probe(fake.port)["state"] == "UP"
        assert gameday.probe(fake.port, baseline_tps=400)["state"] == "DEGRADED"
        fake.ctx_ok = False
        r = gameday.probe(fake.port, canary_prompt="x" * 3000, expect_variant="Q4_K_M")
        assert r["state"] == "DEGRADED" and "canary" in r["reason"]
        fake.ctx_ok = True
        r = gameday.probe(fake.port, canary_prompt="x" * 3000, expect_variant="Q8_0")
        assert r["state"] == "DEGRADED" and "expected Q8_0" in r["reason"]
        fake.health = 503
        assert gameday.probe(fake.port)["state"] == "DOWN"
    finally:
        fake.srv.shutdown()
    assert "nothing is listening" in gameday.probe(gameday.closed_port())["reason"]


# -- report ------------------------------------------------------------------------------------------

def test_analyze_measures_detect_and_recover():
    t0 = 1_000_000.0
    states = ["UP"] * 3 + ["DOWN"] * 5 + ["UP"] * 4          # probes every 2 s from t0
    probes = gameday._with_coverage([{"t": t0 + 2 * i, "state": s, "reason": "refused" if s == "DOWN" else ""}
                                     for i, s in enumerate(states)])
    events = [{"t": t0 + 5, "event": "inject", "scenario": "kill"},
              {"t": t0 + 12, "event": "restart", "detail": "Q4_K_M"}]
    (row,) = gameday.analyze(probes, events)
    assert row["detected"] - row["injected"] == 1        # first DOWN probe at t0+6
    assert row["first_action"] - row["detected"] == 6
    assert row["recovered"] - row["injected"] == 11      # first of 3 UP probes at t0+16
    assert row["bad_s"] == 10
    text = gameday.report([row], probes, gameday.DEFAULTS)
    assert "432 bad minutes" in text and "| 1 | kill |" in text
