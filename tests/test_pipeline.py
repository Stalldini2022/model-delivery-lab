import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delivery.config import load_template  # noqa: E402
from delivery.judge import parse_rating  # noqa: E402
from delivery.metrics import agreement, matching_prefix  # noqa: E402
from delivery.stages import STAGE_FUNCS, Run  # noqa: E402
from delivery.tools import DryRunJudge, DryRunTools  # noqa: E402

TEMPLATE = ROOT / "templates" / "qwen2.5-1.5b-instruct.yaml"


def test_matching_prefix_ignores_case_and_punctuation():
    assert matching_prefix("The sky is blue.", "the sky, is BLUE") == 4
    assert matching_prefix("The sky is blue", "The sea is blue") == 1


def test_agreement_counts_early_divergence():
    ref = {"a": "one two three four five six seven eight nine ten eleven", "b": "same words here"}
    out = {"a": "one two DIFFERENT four five six seven eight nine ten eleven", "b": "same words here"}
    a = agreement(ref, out)
    assert a["exact_match"] == 0.5
    assert a["early_divergence"] == 0.5


def test_parse_rating():
    assert parse_rating("Good answer. Rating: [[8]]") == 8
    assert parse_rating("Rating: [[11]]") is None
    assert parse_rating("no rating") is None


def _run(tmp_path, template=None):
    t = template or load_template(TEMPLATE)
    settings = {"work_dir": str(tmp_path), "catalog_dir": str(tmp_path)}
    wd = tmp_path / t["name"]
    wd.mkdir(parents=True, exist_ok=True)
    return Run(t, settings, DryRunTools(settings), wd, DryRunJudge())


def test_dry_run_pipeline_promotes_and_catalogs(tmp_path):
    run = _run(tmp_path)
    for stage in STAGE_FUNCS:
        STAGE_FUNCS[stage](run)
    assert run.state["gate"]["promoted"] in ("Q8_0", "Q4_K_M")
    assert run.state["deployment"]["status"] == "serving"
    import yaml
    cat = yaml.safe_load((tmp_path / "catalog_dryrun.yaml").read_text())
    statuses = {m["variant"]: m["status"] for m in cat["models"]}
    assert statuses["F16"] == "reference"
    assert "serving" in statuses.values()
    assert all(m["sha256"] for m in cat["models"])


def test_gate_blocks_slow_variants(tmp_path):
    t = copy.deepcopy(load_template(TEMPLATE))
    t["gate"]["min_generation_tps"] = 10_000
    run = _run(tmp_path, t)
    for stage in ["fetch", "convert", "quantize", "benchmark", "validate", "gate"]:
        STAGE_FUNCS[stage](run)
    assert run.state["gate"]["promoted"] is None
    with pytest.raises(SystemExit):
        STAGE_FUNCS["deploy"](run)


def test_prefer_fastest(tmp_path):
    t = copy.deepcopy(load_template(TEMPLATE))
    t["gate"]["prefer"] = "fastest"
    t["gate"]["max_early_divergence"] = 1.0
    t["gate"]["max_quality_drop"] = 10
    run = _run(tmp_path, t)
    for stage in ["fetch", "convert", "quantize", "benchmark", "validate", "gate"]:
        STAGE_FUNCS[stage](run)
    assert run.state["gate"]["promoted"] == "Q4_K_M"


class _BrokenJudge:
    def score(self, question, answer):
        return None


def test_broken_judge_stops_validation(tmp_path):
    run = _run(tmp_path)
    run.judge = _BrokenJudge()
    for stage in ("fetch", "convert", "quantize", "benchmark"):
        STAGE_FUNCS[stage](run)
    with pytest.raises(SystemExit, match="judge scored only 0"):
        STAGE_FUNCS["validate"](run)


def test_real_server_refuses_a_busy_port(tmp_path):
    import socket
    from delivery.tools import RealTools
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        with pytest.raises(SystemExit, match="already in use"):
            RealTools({"llama_cpp_bin": str(tmp_path)}).start_server("m.gguf", port, 1, 4096, tmp_path / "s.log")


class _PortTools:
    """RealTools with the OS calls faked: the port stays busy until the owner is stopped."""

    def __new__(cls, owner_name, frees_after_stop=True):
        from delivery.tools import RealTools

        class T(RealTools):
            busy, stopped = True, []

            def port_in_use(self, port):
                return self.busy

            def port_owner(self, port):
                return "4242", owner_name

            def stop_server(self, proc=None, pid=None):
                self.stopped.append(pid)
                if frees_after_stop:
                    self.busy = False

        t = T({"llama_cpp_bin": "."})
        t.stopped = []
        return t


def test_free_port_stops_a_leftover_llama_server(monkeypatch):
    monkeypatch.setattr("delivery.tools.time.sleep", lambda s: None)
    t = _PortTools("llama-server.exe")
    t.free_port(8081, timeout=1, grace=0)
    assert t.stopped == ["4242"]


def test_free_port_never_kills_another_program(monkeypatch):
    monkeypatch.setattr("delivery.tools.time.sleep", lambda s: None)
    t = _PortTools("postgres.exe")
    with pytest.raises(SystemExit, match="postgres.exe"):
        t.free_port(8081, timeout=0, grace=0)
    assert t.stopped == []


def test_free_port_gives_up_if_the_server_will_not_die(monkeypatch):
    monkeypatch.setattr("delivery.tools.time.sleep", lambda s: None)
    t = _PortTools("llama-server.exe", frees_after_stop=False)
    with pytest.raises(SystemExit, match="still in use"):
        t.free_port(8081, timeout=0, grace=0)
