import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delivery.config import load_template  # noqa: E402
from delivery.judge import Judge  # noqa: E402
from delivery.stages import STAGE_FUNCS, JudgeCache, Run  # noqa: E402
from delivery.tools import DryRunJudge, DryRunTools  # noqa: E402

TEMPLATE = ROOT / "templates" / "qwen2.5-1.5b-instruct.yaml"


class RateLimitError(Exception):
    def __init__(self, retry_after=None):
        super().__init__("429")
        self.status_code = 429
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


class FakeClient:
    """Fails with the queued errors first, then answers 'Rating: [[7]]'."""

    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok. Rating: [[7]]"))])


def make_judge(monkeypatch, errors=(), rpm=18):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    clock = {"t": 0.0}
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["t"] += s

    j = Judge("m", "http://localhost", rpm=rpm, sleep=sleep, clock=lambda: clock["t"])
    j.client = FakeClient(errors)
    return j, sleeps


def test_judge_paces_calls_to_the_rpm_limit(monkeypatch):
    j, sleeps = make_judge(monkeypatch, rpm=20)
    for _ in range(3):
        assert j.score("q", "a") == 7
    assert sleeps == [3.0, 3.0]                 # 60 / 20 between calls, none before the first


def test_rate_limits_wait_and_do_not_use_the_retry_budget(monkeypatch):
    j, sleeps = make_judge(monkeypatch, errors=[RateLimitError("12")] + [RateLimitError()] * 6, rpm=0)
    assert j.score("q", "a", retries=2) == 7    # 7 rate limits > 2 retries, still scored
    assert sleeps[0] == 12                      # honors Retry-After
    assert all(s > 0 for s in sleeps)


def test_other_errors_use_the_retry_budget(monkeypatch):
    j, _ = make_judge(monkeypatch, errors=[ValueError("boom")] * 3, rpm=0)
    assert j.score("q", "a", retries=3) is None


def test_judge_cache_resumes_and_skips_failures(tmp_path):
    c = JudgeCache(tmp_path / "c.json", "m")
    c.put("q", "a", 8)
    c.put("q", "b", None)
    again = JudgeCache(tmp_path / "c.json", "m")
    assert again.get("q", "a") == 8
    assert again.get("q", "b") is None
    assert JudgeCache(tmp_path / "c.json", "other-judge").get("q", "a") is None


class CountingJudge(DryRunJudge):
    calls = 0

    def score(self, question, answer):
        CountingJudge.calls += 1
        return super().score(question, answer)


def test_validate_rerun_uses_the_cache(tmp_path):
    t = load_template(TEMPLATE)
    settings = {"work_dir": str(tmp_path), "catalog_dir": str(tmp_path)}
    wd = tmp_path / t["name"]
    wd.mkdir(parents=True)
    run = Run(t, settings, DryRunTools(settings), wd, CountingJudge())
    for stage in ("fetch", "convert", "quantize", "benchmark", "validate"):
        STAGE_FUNCS[stage](run)
    first = CountingJudge.calls
    assert 0 < first < 3 * 120                  # identical answers across variants are scored once
    run.tools = DryRunTools(settings)           # fresh fake tools give the same answers again
    for stage in ("benchmark", "validate"):
        STAGE_FUNCS[stage](run)
    assert CountingJudge.calls == first
