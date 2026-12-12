"""Gate logic, kept free of I/O so it can be tested directly.

The judge's quality drop decides. Early divergence from the reference is only a warning when the judge ran: a
quantized model can word an answer differently from the first token and still be just as good (the first real run
showed Q4_K_M diverging early on 57% of prompts with no measurable quality drop). Without a judge there is no
quality signal, so divergence falls back to being a blocker.
"""
import math

# Two-sided 95% critical values of Student's t, by degrees of freedom; 1.96 beyond the table.
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
        12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00, 120: 1.98}

PREFERENCES = ("smallest", "fastest", "best_quality")


def t95(df):
    if df < 1:
        return float("nan")
    for k in sorted(_T95):
        if df <= k:
            return _T95[k]
    return 1.96


def paired_drop(ref_scores, scores, categories=None):
    """Quality drop of a variant vs. the reference, paired prompt by prompt.

    ref_scores and scores map prompt id -> judge score (None if unparseable). Only prompts scored for both count.
    Pairing removes the prompt-difficulty spread from the comparison, so the interval is much tighter than
    comparing two independent means. Positive drop = the variant scored lower.
    """
    ids = [i for i in ref_scores if ref_scores[i] is not None and scores.get(i) is not None]
    n = len(ids)
    if n == 0:
        return {"n": 0, "drop": None}
    diffs = [ref_scores[i] - scores[i] for i in ids]
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    half = t95(n - 1) * sd / math.sqrt(n) if n > 1 else float("inf")
    out = {"n": n, "drop": mean, "sd": sd, "ci95": [mean - half, mean + half],
           "worse": sum(d > 0 for d in diffs), "better": sum(d < 0 for d in diffs), "same": sum(d == 0 for d in diffs)}
    if categories:
        by = {}
        for i, d in zip(ids, diffs):
            by.setdefault(categories.get(i, "other"), []).append(d)
        out["by_category"] = {c: {"n": len(ds), "drop": sum(ds) / len(ds)} for c, ds in sorted(by.items())}
    return out


def _check(name, status, detail, blocking=True):
    return {"check": name, "status": status, "blocking": blocking,
            "pass": {"pass": True, "fail": False}.get(status), "detail": detail}


def evaluate(variant, reference, g, categories=None):
    """Checks for one candidate variant. Returns (passed, checks, quality_stats)."""
    checks = []
    ref_q, var_q = reference.get("quality", {}), variant.get("quality", {})
    ref_s, var_s = ref_q.get("scores"), var_q.get("scores")
    judged = ref_q.get("mean") is not None and var_q.get("mean") is not None
    stats = None

    limit = g["max_quality_drop"]
    if judged and ref_s and var_s:
        stats = paired_drop(ref_s, var_s, categories)
    if judged and not (ref_s and var_s):
        # State from before per-prompt scores were kept: compare the means, without an interval.
        drop = ref_q["mean"] - var_q["mean"]
        checks.append(_check("quality drop vs reference", "pass" if drop <= limit else "fail",
                             f"{drop:+.2f} points (limit {limit}); rerun validate for a confidence interval"))
    elif stats and stats["n"]:
        lo, hi = stats["ci95"]
        ok = stats["drop"] <= limit
        if g.get("require_confident_quality"):
            ok = ok and hi <= limit
        detail = (f"{stats['drop']:+.2f} points (95% CI {lo:+.2f} to {hi:+.2f}, n={stats['n']}; limit {limit}); "
                  f"worse on {stats['worse']}, better on {stats['better']}, same on {stats['same']}")
        checks.append(_check("quality drop vs reference", "pass" if ok else "fail", detail))
        if ok and hi > limit:
            checks.append(_check("quality confidence", "warn",
                                 f"the interval reaches {hi:+.2f}, past the {limit} limit: more prompts would "
                                 "settle it (set require_confident_quality: true to block on this)", blocking=False))
        weak = [f"{c} {s['drop']:+.2f} (n={s['n']})" for c, s in stats.get("by_category", {}).items()
                if s["drop"] > limit and s["n"] >= 3]
        if weak:
            checks.append(_check("category quality", "warn", "larger drop in " + ", ".join(weak), blocking=False))
    elif judged:
        checks.append(_check("quality drop vs reference", "fail", "no prompt was scored for both variants"))
    else:
        checks.append(_check("quality drop vs reference", "skip", "not judged", blocking=False))

    ed = variant.get("agreement", {}).get("early_divergence")
    ed_limit = g["max_early_divergence"]
    if ed is None:
        checks.append(_check("early divergence from reference", "fail", "missing"))
    elif judged:
        checks.append(_check("early divergence from reference", "pass" if ed <= ed_limit else "warn",
                             f"{ed:.0%} of prompts (warning above {ed_limit:.0%}; the judge decides quality)",
                             blocking=False))
    else:
        checks.append(_check("early divergence from reference", "pass" if ed <= ed_limit else "fail",
                             f"{ed:.0%} of prompts (limit {ed_limit:.0%}; blocking because there are no judge scores)"))

    gen = variant.get("bench", {}).get("gen_tps")
    checks.append(_check("generation speed", "pass" if gen and gen >= g["min_generation_tps"] else "fail",
                         f"{gen:.1f} tok/s (minimum {g['min_generation_tps']})" if gen else "missing"))
    size = variant.get("size_gb")
    checks.append(_check("fits memory budget", "pass" if size and size <= g["max_size_gb"] else "fail",
                         f"{size:.2f} GB (limit {g['max_size_gb']})" if size else "missing"))

    passed = not any(c["blocking"] and c["status"] == "fail" for c in checks)
    return passed, checks, stats


def preference_order(prefer):
    """'smallest' or ['fastest', 'smallest'] -> the full order, the rest appended as tie-breaks."""
    given = [prefer] if isinstance(prefer, str) else list(prefer or [])
    bad = [p for p in given if p not in PREFERENCES]
    if bad:
        raise SystemExit(f"Unknown gate.prefer value(s) {bad}. Use {', '.join(PREFERENCES)}.")
    return given + [p for p in PREFERENCES if p not in given]


def choose(passing, variants_state, prefer):
    """Pick one GO variant: by the preference order, then the tie-breaks, then by name so the result is stable."""
    if not passing:
        return None
    order = preference_order(prefer)
    keys = {"smallest": lambda v: v.get("size_gb") or float("inf"),
            "fastest": lambda v: -(v.get("bench", {}).get("gen_tps") or 0),
            "best_quality": lambda v: -(v.get("quality", {}).get("mean") or 0)}
    return min(passing, key=lambda n: tuple(keys[p](variants_state[n]) for p in order) + (n,))
