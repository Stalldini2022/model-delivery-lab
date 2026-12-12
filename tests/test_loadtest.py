import asyncio
import csv
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delivery import capacity  # noqa: E402
from delivery.loadtest import (Endpoint, SimulatedEndpoint, api_key_from_env, make_prompt, parse_sse_line,  # noqa: E402
                               pct, summarize, sweep)


def _sse(tokens, usage=True):
    lines = ['data: {"choices":[{"delta":{"role":"assistant"}}]}']
    lines += [json.dumps({"choices": [{"delta": {"content": t}}]}) for t in tokens]
    lines = [lines[0]] + [f"data: {x}" for x in lines[1:]]
    if usage:
        lines.append('data: {"choices":[],"usage":{"prompt_tokens":321,"completion_tokens":%d}}' % len(tokens))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def _endpoint(handler):
    return Endpoint("http://test/v1", model="m", transport=httpx.MockTransport(handler))


def test_parse_sse_line():
    assert parse_sse_line('data: {"a": 1}') == {"a": 1}
    assert parse_sse_line("data: [DONE]") == "DONE"
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: not json") is None


def test_prompt_is_unique_per_seed_and_deterministic():
    assert make_prompt(50, 1) == make_prompt(50, 1)
    assert make_prompt(50, 1).split(".")[0] != make_prompt(50, 2).split(".")[0]  # different nonce defeats the cache


def test_send_times_a_stream_and_reads_usage():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(["a", "b", "c", "d"]))

    async def go():
        ep = _endpoint(handler)
        try:
            return await ep.send("hi", 4)
        finally:
            await ep.close()
    rec = asyncio.run(go())
    assert rec["ok"] and rec["error"] is None
    assert rec["output_tokens"] == 4 and rec["prompt_tokens"] == 321
    assert 0 <= rec["ttft"] <= rec["e2e"]
    assert seen["body"]["stream"] is True and seen["body"]["ignore_eos"] is True and seen["body"]["max_tokens"] == 4


def test_send_counts_chunks_without_usage_and_reports_http_errors():
    async def go(handler):
        ep = _endpoint(handler)
        try:
            return await ep.send("hi", 3)
        finally:
            await ep.close()
    rec = asyncio.run(go(lambda r: httpx.Response(200, content=_sse(["x", "y", "z"], usage=False))))
    assert rec["ok"] and rec["output_tokens"] == 3
    bad = asyncio.run(go(lambda r: httpx.Response(503, content=b"busy")))
    assert not bad["ok"] and bad["error"].startswith("HTTP 503")


def test_pct_and_summarize():
    assert pct([1, 2, 3, 4, 5], 50) == 3
    assert pct([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert pct([], 50) is None
    recs = [{"ok": True, "ttft": 0.1 * i, "e2e": 1.0 + 0.1 * i, "decode_s": 1.0, "prompt_tokens": 100,
             "output_tokens": 101} for i in range(1, 11)]
    recs.append({"ok": False, "error": "boom", "ttft": None, "e2e": None, "decode_s": None, "prompt_tokens": None,
                 "output_tokens": None})
    s = summarize(recs, wall=10.0)
    assert s["requests"] == 11 and s["errors"] == 1 and s["error_rate"] == pytest.approx(1 / 11, abs=1e-4)
    assert s["user_tps_p50"] == 100.0
    assert s["agg_output_tps"] == 101.0  # 10 x 101 tokens over 10 s
    assert s["ttft_p50"] == pytest.approx(0.55)


def test_api_key_only_from_environment(monkeypatch):
    monkeypatch.delenv("LT_TEST_KEY", raising=False)
    assert api_key_from_env(None) is None
    with pytest.raises(SystemExit):
        api_key_from_env("LT_TEST_KEY")
    monkeypatch.setenv("LT_TEST_KEY", "k")
    assert api_key_from_env("LT_TEST_KEY") == "k"


def test_sweep_on_simulated_server_writes_json_and_csv(tmp_path):
    ep = SimulatedEndpoint(slots=2, scale=0.002)
    rows, jp, cp = asyncio.run(sweep(ep, [1, 3], [128], [16], requests_per_user=2, min_requests=3, label="t",
                                     parallel_slots=2, out_dir=tmp_path, time_scale=ep.scale, log=lambda *_: None))
    assert [r["concurrency"] for r in rows] == [1, 3]
    assert all(r["errors"] == 0 and r["ok"] == r["requests"] for r in rows)
    doc = json.loads(jp.read_text())
    assert doc["dry_run"] and len(doc["cells"]) == 2 and len(doc["cells"][1]["records"]) == 6
    assert len(list(csv.DictReader(open(cp)))) == 2
    # 3 users on 2 slots: someone waits for a slot, so TTFT p95 rises
    assert rows[1]["ttft_p95"] > rows[0]["ttft_p95"]


def _row(c, ttft, user_p5, agg, errors=0, slots=4):
    return {"parallel_slots": slots, "concurrency": c, "prompt_tokens_target": 256, "output_tokens_target": 256,
            "requests": 8, "ok": 8 - errors, "errors": errors, "error_rate": errors / 8, "ttft_p50": ttft,
            "ttft_p95": ttft, "user_tps_p50": user_p5 + 5, "user_tps_p5": user_p5, "agg_output_tps": agg,
            "agg_total_tps": agg * 2}


def test_capacity_finds_limit_cliff_and_costs():
    cfg = capacity.merged_config(None, ttft_p95_s=1.0, min_user_tps=20, headroom=0.3, power_watts=100,
                                 electricity_per_kwh=0.2, hardware_cost_usd=0)
    rows = [_row(1, 0.2, 170, 170), _row(2, 0.3, 140, 280), _row(4, 0.4, 100, 400), _row(5, 0.5, 60, 300),
            _row(6, 0.7, 50, 310), _row(8, 1.4, 45, 360)]
    (res,) = capacity.analyze(rows, cfg)
    assert res["max_ok"]["concurrency"] == 6
    assert res["first_fail"][0]["concurrency"] == 8
    assert res["planned"]["concurrency"] == 4  # floor(6 x 0.7)
    assert res["cliffs"] == [(4, 5, 400, 300)]
    # 100 W x $0.20/kWh = $0.02/h; 310 tok/s = 1.116M tok/h -> $0.0179 per 1M
    assert res["cost_at_max"]["power_per_m_output"] == pytest.approx(0.02 / (310 * 3600) * 1e6)
    assert capacity.devices_needed(50, 4) == 13


def test_capacity_limit_needs_every_lighter_load_to_pass():
    cfg = capacity.merged_config(None, ttft_p95_s=1.0, min_user_tps=20)
    rows = [_row(1, 0.2, 170, 170), _row(2, 0.3, 140, 280, errors=1), _row(4, 0.4, 100, 400)]
    (res,) = capacity.analyze(rows, cfg)
    assert res["max_ok"]["concurrency"] == 1 and res["non_monotonic"]
    text = capacity.report([res], cfg, [{"file": "x.json", "model": "m", "parallel_slots": 4}])
    assert "Max users within SLO: 1" in text and "rerun that range" in text


def test_template_capacity_section_feeds_config():
    from delivery.config import load_template
    t = load_template(ROOT / "templates" / "qwen2.5-1.5b-instruct.yaml")
    cfg = capacity.merged_config(t.get("capacity"), min_user_tps=30)
    assert cfg["slo"]["ttft_p95_s"] == t["capacity"]["slo"]["ttft_p95_s"]
    assert cfg["slo"]["min_user_tps"] == 30  # a flag overrides the template
