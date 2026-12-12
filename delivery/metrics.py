"""How closely a variant's answers match the reference's (same prompts, greedy decoding)."""
import re

_WORD = re.compile(r"[a-z0-9]+(?:['.][a-z0-9]+)*")


def words(text):
    return _WORD.findall((text or "").lower())


def matching_prefix(ref, out):
    """Number of leading words the two answers share before they first differ."""
    a, b = words(ref), words(out)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def agreement(ref_answers, answers, early=10):
    """Compare answers prompt by prompt (both dicts keyed by prompt id)."""
    ids = [i for i in ref_answers if i in answers]
    if not ids:
        return {"prompts": 0}
    rows = []
    for i in ids:
        ref_w = words(ref_answers[i])
        n = matching_prefix(ref_answers[i], answers[i])
        exact = ref_w == words(answers[i])
        rows.append({"id": i, "prefix_words": n, "ref_words": len(ref_w), "exact": exact,
                     "early_divergence": (not exact) and n < early})
    k = len(rows)
    prefix = sorted(r["prefix_words"] for r in rows)
    return {
        "prompts": k,
        "exact_match": sum(r["exact"] for r in rows) / k,
        "early_divergence": sum(r["early_divergence"] for r in rows) / k,
        "median_prefix_words": prefix[k // 2],
        "mean_prefix_share": sum(r["prefix_words"] / max(r["ref_words"], 1) for r in rows) / k,
        "rows": rows,
    }
