"""Turn load-test results into a capacity answer: how many users one server holds within the SLO, the throughput
curve and any cliff in it, how much to hold back as headroom, cost per million tokens, and devices for a forecast.

Every input that is an assumption (power draw, electricity price, hardware price) comes from the template's
`capacity` section or a flag, and the report prints it next to the result it drives.
"""
import json
import math
import re
from pathlib import Path

DEFAULTS = {
    "slo": {"ttft_p95_s": 1.5, "min_user_tps": 20, "max_error_rate": 0.0},
    "headroom": 0.3,
    "power_watts": 100,
    "electricity_per_kwh": 0.18,
    "hardware_cost_usd": 0,
    "hardware_life_years": 3,
}

CLIFF_DROP = 0.03  # aggregate throughput falling by more than 3% when users are added counts as a cliff


def merged_config(template_capacity=None, **overrides):
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in (template_capacity or {}).items():
        if k == "slo":
            cfg["slo"].update(v or {})
        else:
            cfg[k] = v
    for k, v in overrides.items():
        if v is None:
            continue
        if k in cfg["slo"]:
            cfg["slo"][k] = v
        else:
            cfg[k] = v
    return cfg


def load_rows(paths):
    rows, meta = [], []
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        meta.append({k: doc.get(k) for k in ("label", "model", "endpoint", "parallel_slots", "dry_run", "started")}
                    | {"file": str(p)})
        for c in doc["cells"]:
            rows.append({k: v for k, v in c.items() if k != "records"})
    return rows, meta


def slo_check(row, slo):
    """List of reasons the cell misses the SLO (empty = it meets it)."""
    why = []
    if row["ok"] == 0:
        return ["no successful requests"]
    if row["error_rate"] > slo["max_error_rate"]:
        why.append(f"errors {row['error_rate']:.1%}")
    if row["ttft_p95"] is None or row["ttft_p95"] > slo["ttft_p95_s"]:
        why.append(f"TTFT p95 {row['ttft_p95']}s")
    if row["user_tps_p5"] is None or row["user_tps_p5"] < slo["min_user_tps"]:
        why.append(f"per-user p5 {row['user_tps_p5']} tok/s")
    return why


def hourly_cost(cfg):
    power = cfg["power_watts"] / 1000 * cfg["electricity_per_kwh"]
    hw = (cfg["hardware_cost_usd"] or 0) / (cfg["hardware_life_years"] * 365 * 24) if cfg["hardware_life_years"] else 0
    return power, hw


def per_million(tps, dollars_per_hour):
    if not tps:
        return None
    return dollars_per_hour / (tps * 3600) * 1e6


def analyze(rows, cfg):
    """One result per (slots, prompt length, output length) group, concurrency ascending."""
    groups = {}
    for r in rows:
        groups.setdefault((r.get("parallel_slots"), r["prompt_tokens_target"], r["output_tokens_target"]), []).append(r)
    power_h, hw_h = hourly_cost(cfg)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(-1 if x is None else x for x in kv[0])):
        rs = sorted(rs, key=lambda r: r["concurrency"])
        checks = [(r, slo_check(r, cfg["slo"])) for r in rs]
        max_ok = None
        for r, why in checks:  # the highest load that passes with every lighter load passing too
            if why:
                break
            max_ok = r
        later_pass = max_ok is not None and any(not why and r["concurrency"] > max_ok["concurrency"]
                                                for r, why in checks)
        first_fail = next(((r, why) for r, why in checks if why), None)
        peak = max(rs, key=lambda r: r["agg_output_tps"] or 0)
        cliffs = [(a["concurrency"], b["concurrency"], a["agg_output_tps"], b["agg_output_tps"])
                  for a, b in zip(rs, rs[1:])
                  if a["agg_output_tps"] and b["agg_output_tps"] is not None
                  and b["agg_output_tps"] < a["agg_output_tps"] * (1 - CLIFF_DROP)]
        planned = None
        if max_ok:
            target = max(1, math.floor(max_ok["concurrency"] * (1 - cfg["headroom"])))
            planned = max((r for r in rs if r["concurrency"] <= target), key=lambda r: r["concurrency"], default=None)
        res = {"slots": key[0], "prompt": key[1], "output": key[2], "rows": rs, "checks": checks,
               "max_ok": max_ok, "first_fail": first_fail, "non_monotonic": later_pass, "peak": peak,
               "cliffs": cliffs, "planned": planned, "power_per_hour": power_h, "hw_per_hour": hw_h}
        for name, r in (("at_max", max_ok), ("at_planned", planned)):
            if r:
                res[f"cost_{name}"] = {
                    "power_per_m_output": per_million(r["agg_output_tps"], power_h),
                    "all_in_per_m_output": per_million(r["agg_output_tps"], power_h + hw_h),
                    "power_per_m_total": per_million(r["agg_total_tps"], power_h),
                }
        out.append(res)
    return out


def devices_needed(peak_users, planned_concurrency):
    return math.ceil(peak_users / planned_concurrency) if planned_concurrency else None


def _short(model):
    """llama-server reports the model file path as its id; keep just the file name."""
    return re.split(r"[\\/]", str(model))[-1]


def _f(x, fmt="{:.1f}", dash="-"):
    return dash if x is None else fmt.format(x)


def _money(x):
    if x is None:
        return "-"
    return f"${x:.4f}" if x < 0.1 else f"${x:.3f}"


def report(results, cfg, meta, peak_users=None):
    """Markdown: SLO, assumptions, then one section per group with the curve table and the capacity answer."""
    slo = cfg["slo"]
    L = ["# Capacity report", ""]
    if any(m.get("dry_run") for m in meta):
        L += ["> **DRY RUN: simulated server, every number below is fake.**", ""]
    L += ["Source runs: " + ", ".join(f"`{Path(m['file']).name}` ({_short(m.get('model'))}"
                                      + (f", {m['parallel_slots']} slots)" if m.get("parallel_slots") else ")")
                                      for m in meta), "",
          "**SLO** (every condition must hold at a load, and at every lighter load, for it to count):",
          f"- TTFT p95 <= {slo['ttft_p95_s']} s (includes time queued for a slot)",
          f"- per-user decode speed, 5th percentile >= {slo['min_user_tps']} tok/s",
          f"- error rate <= {slo['max_error_rate']:.1%}", "",
          f"**Assumptions** (edit in the template's `capacity` section): {cfg['power_watts']} W at the wall under load, "
          f"${cfg['electricity_per_kwh']}/kWh, hardware ${cfg['hardware_cost_usd']} over {cfg['hardware_life_years']} "
          f"years at 100% use, headroom {cfg['headroom']:.0%}.", ""]
    for res in results:
        slots = f"{res['slots']} slots, " if res["slots"] else ""
        L += [f"## {slots}prompt ~{res['prompt']} tokens, output {res['output']} tokens", "",
              "| Users | TTFT p50 | TTFT p95 | Per-user p50 | Per-user p5 | Aggregate out tok/s | Errors | SLO |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for r, why in res["checks"]:
            L.append(f"| {r['concurrency']} | {_f(r['ttft_p50'], '{:.2f}')} s | {_f(r['ttft_p95'], '{:.2f}')} s | "
                     f"{_f(r['user_tps_p50'])} | {_f(r['user_tps_p5'])} | {_f(r['agg_output_tps'])} | {r['errors']} | "
                     f"{'meets' if not why else 'misses: ' + ', '.join(why)} |")
        L.append("")
        m, p = res["max_ok"], res["planned"]
        if m:
            L.append(f"- **Max users within SLO: {m['concurrency']}**, at {_f(m['agg_output_tps'])} output tok/s "
                     f"aggregate ({_f(m['user_tps_p50'])} tok/s per user, TTFT p95 {_f(m['ttft_p95'], '{:.2f}')} s).")
        else:
            L.append("- **No load in this sweep meets the SLO.**")
        if res["first_fail"]:
            r, why = res["first_fail"]
            L.append(f"- First miss at {r['concurrency']} users: {', '.join(why)}.")
        elif m:
            L.append("- Every load tested met the SLO; the true limit is higher than this sweep went.")
        if res["non_monotonic"]:
            L.append("- A heavier load passed after a lighter one failed; rerun that range before trusting the limit.")
        if p:
            L.append(f"- **Plan to run at {p['concurrency']} user{'s' if p['concurrency'] != 1 else ''}** ({cfg['headroom']:.0%} headroom): "
                     f"{_f(p['agg_output_tps'])} output tok/s aggregate.")
            if peak_users:
                L.append(f"- For {peak_users} peak concurrent users: {devices_needed(peak_users, p['concurrency'])} "
                         f"servers like this one.")
        pk = res["peak"]
        L.append(f"- Peak aggregate throughput: {_f(pk['agg_output_tps'])} tok/s at {pk['concurrency']} users.")
        for a, b, ta, tb in res["cliffs"]:
            L.append(f"- **Throughput cliff:** {a} -> {b} users drops aggregate output from {ta:.1f} to {tb:.1f} tok/s "
                     f"({(tb - ta) / ta:+.0%}).")
        for name, label in (("cost_at_max", "at the SLO limit"), ("cost_at_planned", "at the planned load")):
            c = res.get(name)
            if c:
                L.append(f"- Cost per 1M output tokens {label}: {_money(c['power_per_m_output'])} electricity only, "
                         f"{_money(c['all_in_per_m_output'])} with hardware (assumptions above).")
        L.append("")
    return "\n".join(L)
