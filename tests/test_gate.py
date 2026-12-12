import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delivery.config import load_template  # noqa: E402
from delivery.gate import choose, evaluate, paired_drop, preference_order  # noqa: E402
from delivery.stages import STAGE_FUNCS, Run  # noqa: E402
from delivery.tools import DryRunJudge, DryRunTools  # noqa: E402

TEMPLATE = ROOT / "templates" / "qwen2.5-1.5b-instruct.yaml"
GATE = load_template(TEMPLATE)["gate"]


def variant(scores=None, ed=0.1, gen=100.0, size=1.0):
    q = {"mean": sum(scores.values()) / len(scores), "scores": scores} if scores else {"mean": None}
    return {"quality": q, "agreement": {"early_divergence": ed}, "bench": {"gen_tps": gen}, "size_gb": size}


def scores(values):
    return {f"p{i}": v for i, v in enumerate(values)}


def status(checks, name):
    return next(c["status"] for c in checks if c["check"] == name)


REF = scores([7, 8, 6, 7, 9, 5, 7, 8, 6, 7] * 3)


def test_judge_decides_when_answers_diverge_early():
    # The first real run: Q4_K_M diverged early on 57% of prompts but the judge saw no drop.
    q4 = variant(scores([7, 7, 6, 8, 9, 5, 7, 8, 7, 6] * 3), ed=0.57)
    passed, checks, stats = evaluate(q4, variant(REF), GATE)
    assert passed
    assert status(checks, "early divergence from reference") == "warn"
    assert status(checks, "quality drop vs reference") == "pass"
    assert abs(stats["drop"]) < 0.1


def test_divergence_blocks_without_a_judge():
    passed, checks, _ = evaluate(variant(ed=0.57), variant(), GATE)
    assert not passed
    assert status(checks, "early divergence from reference") == "fail"
    assert status(checks, "quality drop vs reference") == "skip"
    passed, _, _ = evaluate(variant(ed=0.20), variant(), GATE)
    assert passed


def test_real_quality_drop_blocks_even_with_low_divergence():
    worse = variant({k: v - 1 for k, v in REF.items()}, ed=0.05)
    passed, checks, stats = evaluate(worse, variant(REF), GATE)
    assert not passed
    assert status(checks, "quality drop vs reference") == "fail"
    assert stats["drop"] == pytest.approx(1.0)


def test_paired_drop_interval():
    ref = {"a": 8, "b": 6, "c": 7, "d": 9}
    var = {"a": 7, "b": 6, "c": 8, "d": 7, "e": 5}   # 'e' has no reference score and is ignored
    s = paired_drop(ref, var)
    assert s["n"] == 4
    assert s["drop"] == pytest.approx(0.5)             # diffs 1, 0, -1, 2
    assert s["sd"] == pytest.approx(1.2910, abs=1e-3)
    lo, hi = s["ci95"]
    assert lo == pytest.approx(0.5 - 3.18 * 1.2910 / 2, abs=1e-3)
    assert hi == pytest.approx(0.5 + 3.18 * 1.2910 / 2, abs=1e-3)
    assert (s["worse"], s["better"], s["same"]) == (2, 1, 1)


def test_paired_drop_skips_unparseable_scores():
    s = paired_drop({"a": 8, "b": None, "c": 6}, {"a": 7, "b": 9, "c": None})
    assert s["n"] == 1 and s["drop"] == 1


def test_wide_interval_warns_and_can_block():
    noisy = variant(scores([9, 4] * 5), ed=0.1)          # mean 6.5, very noisy
    ref = variant(scores([6, 7] * 5))                   # mean 6.5
    passed, checks, stats = evaluate(noisy, ref, GATE)
    assert passed and stats["ci95"][1] > GATE["max_quality_drop"]
    assert status(checks, "quality confidence") == "warn"
    strict = dict(GATE, require_confident_quality=True)
    passed, checks, _ = evaluate(noisy, ref, strict)
    assert not passed


def test_category_drop_is_reported_but_not_blocking():
    cats = {k: ("math" if i < 5 else "other") for i, k in enumerate(REF)}
    var = {k: (v - 3 if cats[k] == "math" else v) for k, v in REF.items()}
    passed, checks, stats = evaluate(variant(var), variant(REF), GATE, cats)
    assert passed                                     # overall drop 0.5 is within the limit
    assert status(checks, "category quality") == "warn"
    assert stats["by_category"]["math"]["drop"] == pytest.approx(3)


def test_state_without_per_prompt_scores_compares_means():
    old_ref = {**variant(), "quality": {"mean": 6.93}}
    old_q4 = {**variant(ed=0.57), "quality": {"mean": 6.90}}
    passed, checks, stats = evaluate(old_q4, old_ref, GATE)
    assert passed and stats is None
    assert status(checks, "early divergence from reference") == "warn"


def test_tie_breaks():
    vs = {"A": variant(size=1.0, gen=100), "B": variant(size=1.0, gen=150), "C": variant(size=2.0, gen=200)}
    assert choose(["A", "B", "C"], vs, "smallest") == "B"            # same size: the faster one
    assert choose(["A", "B", "C"], vs, "fastest") == "C"
    assert choose(["A", "B", "C"], vs, ["fastest", "smallest"]) == "C"
    assert choose([], vs, "smallest") is None
    same = {"X": variant(), "Y": variant()}
    assert choose(["Y", "X"], same, "smallest") == "X"               # full tie: stable by name
    assert preference_order("fastest") == ["fastest", "smallest", "best_quality"]
    with pytest.raises(SystemExit):
        preference_order("cheapest")


def _run(tmp_path, template, judge):
    settings = {"work_dir": str(tmp_path), "catalog_dir": str(tmp_path)}
    wd = tmp_path / template["name"]
    wd.mkdir(parents=True, exist_ok=True)
    return Run(template, settings, DryRunTools(settings), wd, judge)


def _through_gate(run):
    for stage in ["fetch", "convert", "quantize", "benchmark", "validate", "gate"]:
        STAGE_FUNCS[stage](run)
    return run.state["gate"]


def test_dry_run_with_judge_promotes_the_diverging_small_variant(tmp_path):
    t = load_template(TEMPLATE)
    g = _through_gate(_run(tmp_path, t, DryRunJudge()))
    q4 = g["decisions"]["Q4_K_M"]
    assert q4["pass"]
    assert "ci95" in q4["quality_drop"]
    assert g["promoted"] == "Q4_K_M"


def test_dry_run_skip_judge_falls_back_to_divergence(tmp_path):
    t = copy.deepcopy(load_template(TEMPLATE))
    t["validate"]["judge"] = False
    g = _through_gate(_run(tmp_path, t, None))
    q4 = g["decisions"]["Q4_K_M"]
    assert not q4["pass"]
    assert any(c["check"].startswith("early divergence") and c["status"] == "fail" for c in q4["checks"])
    assert g["promoted"] == "Q8_0"


def test_prompt_set_is_large_and_varied():
    rows = [json.loads(line) for line in (ROOT / "eval" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    assert len(rows) >= 100
    assert len({r["id"] for r in rows}) == len(rows)
    cats = Counter(r["category"] for r in rows)
    for c in ("reasoning", "code", "factual", "instruction", "summarize"):
        assert cats[c] >= 10, c
