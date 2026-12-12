"""The delivery stages. Each reads and updates one state file, so any stage can be rerun on its own.

fetch -> convert -> quantize -> benchmark -> validate -> gate -> deploy -> catalog
"""
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

from .config import ROOT, gguf_path, variants
from .gate import choose, evaluate, preference_order
from .metrics import agreement
from .tools import sha256


class JudgeCache:
    """Judge scores on disk, keyed by judge model, question and answer, so a rerun resumes instead of re-judging.

    Identical answers (common for Q8_0 vs F16) are scored once. Failed scores (None) are not kept.
    """

    def __init__(self, path, model):
        self.path, self.model = path, model
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def _key(self, question, answer):
        return hashlib.sha256(f"{self.model}\0{question}\0{answer}".encode("utf-8")).hexdigest()

    def get(self, question, answer):
        return self.data.get(self._key(question, answer))

    def put(self, question, answer, score):
        if score is None:
            return
        self.data[self._key(question, answer)] = score
        self.path.write_text(json.dumps(self.data))


def check_judge_coverage(name, scored, total):
    """A broken judge (bad key, outage, empty replies) must not look like "not judged, pass": fail closed."""
    if scored < total / 2:
        raise SystemExit(f"The judge scored only {scored} of {total} answers for {name}. "
                         "Check the key and judge_model, or rerun with --skip-judge.")


def catalog_path(run):
    return Path(run.s.get("catalog_dir") or ROOT) / ("catalog_dryrun.yaml" if run.tools.dry_run else "catalog.yaml")


def record_deployment(run, record, keep=20):
    """The live deployment, plus a short history that rollback walks back through."""
    run.state["deployment"] = record
    hist = run.state.setdefault("deployments", [])
    hist.append(record)
    del hist[:-keep]


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


class Run:
    """Holds the template, tools and the persisted state for one model."""

    def __init__(self, template, settings, tools, wd, judge=None):
        self.t, self.s, self.tools, self.wd, self.judge = template, settings, tools, wd, judge
        self.state_file = wd / ("state_dryrun.json" if tools.dry_run else "state.json")
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.state.setdefault("template", template["name"])
        self.state.setdefault("variants", {})
        self.state.setdefault("history", [])

    def save(self):
        self.state_file.write_text(json.dumps(self.state, indent=2))

    def v(self, name):
        return self.state["variants"].setdefault(name, {})

    def path(self, variant):
        p = gguf_path(self.wd, self.t, variant)
        return p.with_name(p.stem + "-dryrun.gguf") if self.tools.dry_run else p

    def size_gb(self, variant):
        if self.tools.dry_run:
            return self.tools.size_gb(self.path(variant))
        return self.path(variant).stat().st_size / 1e9


# ---------------------------------------------------------------- stages

def fetch(run):
    src = run.t["source"]
    dest = run.wd / ("hf-dryrun" if run.tools.dry_run else "hf")
    print(f"  Downloading {src['hf_repo']} @ {src.get('revision', 'main')}")
    info = run.tools.fetch(src["hf_repo"], src.get("revision", "main"), dest)
    run.state["source"] = {"hf_repo": src["hf_repo"], "commit": info["commit"], "license": src.get("license"),
                           "local_dir": str(dest), "fetched": now()}
    print(f"  Pinned to commit {info['commit'][:12]}")


def convert(run):
    ref = variants(run.t)[0]
    hf_dir = run.state.get("source", {}).get("local_dir")
    if not hf_dir:
        raise SystemExit("Run the fetch stage first.")
    out = run.path(ref)
    print(f"  Converting Hugging Face weights to {out.name}")
    run.tools.convert(hf_dir, out, outtype=ref.lower())
    run.v(ref).update({"file": str(out), "size_gb": round(run.size_gb(ref), 3), "built": now()})


def quantize(run):
    ref, *quants = variants(run.t)
    src = run.path(ref)
    if not src.exists():
        raise SystemExit("Run the convert stage first.")
    for q in quants:
        out = run.path(q)
        print(f"  Quantizing to {q}")
        run.tools.quantize(src, out, q)
        run.v(q).update({"file": str(out), "size_gb": round(run.size_gb(q), 3), "built": now()})


def benchmark(run):
    for name in variants(run.t):
        p = run.path(name)
        if not p.exists():
            raise SystemExit(f"{p.name} is missing; run convert/quantize first.")
        print(f"  Benchmarking {name}")
        r = run.tools.bench(p, run.t["benchmark"].get("reps", 5))
        run.v(name)["bench"] = {k: round(v, 2) for k, v in r.items()}
        print(f"    {r.get('gen_tps', 0):.1f} tok/s generation, {r.get('prefill_tps', 0):,.0f} tok/s prefill")


def _load_prompts(run):
    path = ROOT / run.t["validate"]["prompts"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def validate(run):
    """Answer the fixed prompts with every variant (greedy), compare to the reference, optionally judge."""
    prompts = _load_prompts(run)
    vt = run.t["validate"]
    port = run.t["serve"]["port"] + 1   # separate port so a deployed endpoint can keep running
    ref = variants(run.t)[0]
    answers = {}
    for name in variants(run.t):
        p = run.path(name)
        if not p.exists():
            raise SystemExit(f"{p.name} is missing; run convert/quantize first.")
        print(f"  Validating {name} on {len(prompts)} prompts")
        log = run.wd / f"validate-{name}.log"
        proc = run.tools.start_server(p, port, 1, 4096, log)
        try:
            load_s = run.tools.wait_ready(port, proc)
            outs = {}
            for row in prompts:
                outs[row["id"]] = run.tools.chat(port, row["prompt"], vt.get("max_tokens", 200))["text"]
        finally:
            run.tools.stop_server(proc)
        answers[name] = outs
        run.v(name)["load_seconds"] = round(load_s, 1)
        (run.wd / f"answers-{name}{'-dryrun' if run.tools.dry_run else ''}.json").write_text(
            json.dumps(outs, indent=2))

    for name in variants(run.t):
        a = agreement(answers[ref], answers[name])
        run.v(name)["agreement"] = {k: (round(v, 3) if isinstance(v, float) else v)
                                    for k, v in a.items() if k != "rows"}
        if name != ref:
            print(f"  {name} vs {ref}: exact match {a['exact_match']:.0%}, "
                  f"diverged in the first 10 words on {a['early_divergence']:.0%} of prompts")

    run.state["prompt_set"] = {"file": vt["prompts"], "count": len(prompts),
                               "categories": {r["id"]: r.get("category", "other") for r in prompts}}
    if run.judge and vt.get("judge", True):
        text = {r["id"]: r["prompt"] for r in prompts}
        cache = JudgeCache(run.wd / f"judge_cache{'-dryrun' if run.tools.dry_run else ''}.json",
                           getattr(run.judge, "model", "dry-run"))
        for name in variants(run.t):
            todo = sum(cache.get(text[i], a) is None for i, a in answers[name].items())
            print(f"  Judging {name}: {len(answers[name]) - todo} cached, {todo} to score")
            scores, t0, done = {}, time.time(), 0
            for i, ans in answers[name].items():
                s = cache.get(text[i], ans)
                if s is None:
                    s = run.judge.score(text[i], ans)
                    cache.put(text[i], ans, s)
                    done += 1
                    if done % 10 == 0 or done == todo:
                        left = (time.time() - t0) / done * (todo - done)
                        print(f"    {done}/{todo} scored, about {left / 60:.0f} min left")
                scores[i] = s
            ok = [x for x in scores.values() if x is not None]
            mean = sum(ok) / len(ok) if ok else None
            sd = (sum((x - mean) ** 2 for x in ok) / (len(ok) - 1)) ** 0.5 if len(ok) > 1 else None
            run.v(name)["quality"] = {"mean": round(mean, 2) if ok else None, "sd": round(sd, 2) if sd else sd,
                                      "scored": len(ok), "unparseable": len(scores) - len(ok), "scores": scores}
            print(f"    mean score {run.v(name)['quality']['mean']} (sd {run.v(name)['quality']['sd']}, "
                  f"{len(ok)} of {len(scores)} scored)")
            check_judge_coverage(name, len(ok), len(scores))
    else:
        for name in variants(run.t):
            run.v(name)["quality"] = {"mean": None, "note": "not judged"}


def gate(run):
    """Go/no-go for every candidate variant, then pick the one to promote.

    The judge's paired quality drop decides; early divergence is a warning when judged, a blocker when not.
    See delivery/gate.py.
    """
    g = run.t["gate"]
    ref = variants(run.t)[0]
    cats = run.state.get("prompt_set", {}).get("categories")
    marks = {"pass": "ok  ", "fail": "FAIL", "warn": "warn", "skip": "--  "}
    decisions = {}
    for name in variants(run.t)[1:]:
        passed, checks, stats = evaluate(run.v(name), run.v(ref), g, cats)
        decisions[name] = {"pass": passed, "checks": checks}
        if stats and stats["n"]:
            decisions[name]["quality_drop"] = {k: (round(v, 3) if isinstance(v, float) else
                                                   [round(x, 3) for x in v] if k == "ci95" else v)
                                               for k, v in stats.items() if k != "by_category"}
            decisions[name]["quality_drop"]["by_category"] = {
                c: {"n": s["n"], "drop": round(s["drop"], 3)} for c, s in stats.get("by_category", {}).items()}
        print(f"  {name}: {'GO' if passed else 'NO-GO'}")
        for c in checks:
            print(f"    [{marks[c['status']]}] {c['check']}: {c['detail']}")

    passing = [n for n, d in decisions.items() if d["pass"]]
    order = preference_order(g.get("prefer", "smallest"))
    chosen = choose(passing, run.state["variants"], order)
    run.state["gate"] = {"decisions": decisions, "promoted": chosen, "prefer": order, "decided": now()}
    if chosen and len(passing) > 1:
        print(f"  {len(passing)} variants passed; choosing by {' > '.join(order)}")
    print(f"  Promote: {chosen or 'nothing (no variant passed)'}")


def deploy(run):
    chosen = run.state.get("gate", {}).get("promoted")
    if not chosen:
        raise SystemExit("Nothing to deploy: no variant passed the gate.")
    sv = run.t["serve"]
    pid_file = run.wd / "server.pid"
    if pid_file.exists() and not run.tools.dry_run:  # replace the endpoint from an earlier run
        print(f"  Stopping the earlier endpoint (pid {pid_file.read_text().strip()})")
        run.tools.stop_server(pid=pid_file.read_text().strip())
        pid_file.unlink()
    run.tools.free_port(sv["port"])  # waits for the old server to let go; stops a leftover llama-server if needed
    log = run.wd / f"serve-{chosen}.log"
    print(f"  Serving {chosen} on port {sv['port']} ({sv['parallel']} parallel slots)")
    proc = run.tools.start_server(run.path(chosen), sv["port"], sv["parallel"], sv["ctx_per_slot"], log)
    load_s = run.tools.wait_ready(sv["port"], proc)
    smoke = run.tools.chat(sv["port"], "Reply with the single word: ready", 8)
    ok = bool(smoke["text"].strip())
    pid = getattr(proc, "pid", None)
    record_deployment(run, {"variant": chosen, "port": sv["port"], "pid": pid, "status": "serving" if ok else "failed",
                            "parallel": sv["parallel"], "ctx_per_slot": sv["ctx_per_slot"],
                            "endpoint": f"http://127.0.0.1:{sv['port']}/v1", "load_seconds": round(load_s, 1),
                            "smoke_test": smoke["text"][:80], "deployed": now(), "log": str(log), "reason": "deploy"})
    if pid:
        (run.wd / "server.pid").write_text(str(pid))
    print(f"  Endpoint {run.state['deployment']['endpoint']} (OpenAI-compatible). Smoke test: {'passed' if ok else 'FAILED'}")
    if run.tools.dry_run:
        run.tools.stop_server(proc)


def catalog(run):
    """Record every variant, its artifact hash, metrics and status in catalog.yaml."""
    import yaml
    cat_path = catalog_path(run)
    cat = yaml.safe_load(cat_path.read_text()) if cat_path.exists() else None
    cat = cat or {"models": []}
    promoted = run.state.get("gate", {}).get("promoted")
    decisions = run.state.get("gate", {}).get("decisions", {})
    deployed = run.state.get("deployment", {})
    entries = [m for m in cat["models"] if m.get("name") != run.t["name"]]
    ref = variants(run.t)[0]
    for name in variants(run.t):
        v = run.v(name)
        p = run.path(name)
        status = ("reference" if name == ref else
                  "serving" if deployed.get("variant") == name and deployed.get("status") == "serving" else
                  "promoted" if name == promoted else
                  "passed" if decisions.get(name, {}).get("pass") else "rejected")
        entries.append({
            "name": run.t["name"], "variant": name, "status": status,
            "source": run.state.get("source", {}).get("hf_repo"),
            "commit": run.state.get("source", {}).get("commit"),
            "license": run.state.get("source", {}).get("license"),
            "file": p.name, "sha256": sha256(p) if p.exists() else None, "size_gb": v.get("size_gb"),
            "generation_tps": v.get("bench", {}).get("gen_tps"), "prefill_tps": v.get("bench", {}).get("prefill_tps"),
            "quality": v.get("quality", {}).get("mean"),
            "quality_drop": decisions.get(name, {}).get("quality_drop", {}).get("drop"),
            "quality_drop_ci95": decisions.get(name, {}).get("quality_drop", {}).get("ci95"),
            "early_divergence": v.get("agreement", {}).get("early_divergence"),
            "updated": now(), "dry_run": run.tools.dry_run,
        })
    cat["models"] = entries
    cat_path.write_text(yaml.safe_dump(cat, sort_keys=False))
    print(f"  Wrote {cat_path.name}: {len(variants(run.t))} variants of {run.t['name']}")


STAGE_FUNCS = {"fetch": fetch, "convert": convert, "quantize": quantize, "benchmark": benchmark,
               "validate": validate, "gate": gate, "deploy": deploy, "catalog": catalog}
