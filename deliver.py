"""Take a model from raw weights to a gated, cataloged endpoint.

  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml               # every stage
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --from validate
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --stages gate,catalog
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --skip-judge
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --dry-run     # fake tools, seconds, no downloads
  python deliver.py stop templates/qwen2.5-1.5b-instruct.yaml              # stop the deployed endpoint
  python deliver.py status                                                 # print the catalog
  python deliver.py loadtest --template templates/qwen2.5-1.5b-instruct.yaml   # sweep the live endpoint
  python deliver.py loadtest --template templates/qwen2.5-1.5b-instruct.yaml --np 4,8,16   # relaunch per slot count
  python deliver.py capacity runs/loadtest/<file>.json [more.json]         # capacity report from saved results

Every run writes runs/<time>-<model>.json with how long each stage took, for planned-vs-actual tracking.
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from delivery.config import ROOT, STAGES, load_settings, load_template, work_dir  # noqa: E402
from delivery.stages import STAGE_FUNCS, Run  # noqa: E402
from delivery.tools import DryRunJudge, DryRunTools, RealTools  # noqa: E402


def cmd_run(args):
    settings = load_settings()
    template = load_template(args.template)
    tools = DryRunTools(settings) if args.dry_run else RealTools(settings)
    judge = None
    if not args.skip_judge and template["validate"].get("judge", True):
        if args.dry_run:
            judge = DryRunJudge()
        else:
            from delivery.judge import Judge
            judge = Judge(settings["judge_model"], settings["judge_base_url"], rpm=settings.get("judge_rpm", 18))

    stages = STAGES
    if args.stages:
        stages = [s.strip() for s in args.stages.split(",")]
    elif args.from_stage:
        stages = STAGES[STAGES.index(args.from_stage):]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"Unknown stage(s): {bad}. Stages: {', '.join(STAGES)}")

    run = Run(template, settings, tools, work_dir(settings, template), judge)
    label = " (DRY RUN: fake tools and numbers)" if args.dry_run else ""
    print(f"Delivering {template['name']}{label}: {' -> '.join(stages)}\n")
    log = {"model": template["name"], "template": template["_path"], "dry_run": args.dry_run,
           "started": dt.datetime.now().isoformat(timespec="seconds"), "stages": []}
    t_all = time.time()
    try:
        for s in stages:
            print(f"[{s}]")
            t0 = time.time()
            status = "ok"
            try:
                STAGE_FUNCS[s](run)
            except SystemExit as e:
                status = f"failed: {e}"
                raise
            finally:
                secs = round(time.time() - t0, 1)
                log["stages"].append({"stage": s, "seconds": secs, "status": status})
                run.state["history"].append({"stage": s, "seconds": secs, "status": status,
                                             "at": dt.datetime.now().isoformat(timespec="seconds")})
                run.save()
                print(f"  ({secs:.1f}s)\n")
    finally:
        log["total_seconds"] = round(time.time() - t_all, 1)
        log["promoted"] = run.state.get("gate", {}).get("promoted")
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}-{template['name']}{'-dryrun' if args.dry_run else ''}.json"
        (runs / name).write_text(json.dumps(log, indent=2))
        print(f"Run log: runs/{name}  (total {log['total_seconds']:.1f}s)")


def cmd_stop(args):
    settings = load_settings()
    template = load_template(args.template)
    pid_file = work_dir(settings, template) / "server.pid"
    if not pid_file.exists():
        print("No deployed endpoint recorded for this model.")
        return
    RealTools(settings).stop_server(pid=pid_file.read_text().strip())
    pid_file.unlink()
    print(f"Stopped the {template['name']} endpoint.")


def cmd_status(args):
    import yaml
    path = ROOT / ("catalog_dryrun.yaml" if args.dry_run else "catalog.yaml")
    if not path.exists():
        print(f"No {path.name} yet. Run a delivery first.")
        return
    cat = yaml.safe_load(path.read_text()) or {}
    print(f"{'Model':<28} {'Variant':<8} {'Status':<9} {'Size GB':>8} {'Gen tok/s':>10} {'Quality':>8} {'Drop (95% CI)':>22} {'Early div':>10}")
    for m in cat.get("models", []):
        q = f"{m['quality']:.2f}" if m.get("quality") is not None else "-"
        ed = f"{m['early_divergence']:.0%}" if m.get("early_divergence") is not None else "-"
        gen = f"{m['generation_tps']:.1f}" if m.get("generation_tps") else "-"
        ci = m.get("quality_drop_ci95")
        drop = (f"{m['quality_drop']:+.2f}" + (f" ({ci[0]:+.2f} to {ci[1]:+.2f})" if ci else "")
                if m.get("quality_drop") is not None else "-")
        print(f"{m['name']:<28} {m['variant']:<8} {m['status']:<9} {m.get('size_gb') or 0:>8.2f} {gen:>10} {q:>8} {drop:>22} {ed:>10}")


def _capacity_cfg(args, template=None):
    from delivery.capacity import merged_config
    return merged_config((template or {}).get("capacity"), ttft_p95_s=args.ttft_p95, min_user_tps=args.min_user_tps,
                         headroom=args.headroom, power_watts=args.watts, electricity_per_kwh=args.kwh_price,
                         hardware_cost_usd=args.hardware_cost)


def _write_report(json_paths, cfg, peak_users, out=None):
    from delivery.capacity import analyze, load_rows, report
    rows, meta = load_rows(json_paths)
    text = report(analyze(rows, cfg), cfg, meta, peak_users)
    out = Path(out) if out else Path(json_paths[-1]).with_suffix(".md")
    out.write_text(text + "\n", encoding="utf-8")
    return text, out


def cmd_loadtest(args):
    import asyncio
    from delivery.loadtest import Endpoint, SimulatedEndpoint, api_key_from_env, parse_ints, sweep

    template = load_template(args.template) if args.template else None
    conc, prompts, outs = parse_ints(args.concurrency), parse_ints(args.prompt_tokens), parse_ints(args.output_tokens)
    out_dir = ROOT / "runs" / "loadtest"
    nps = parse_ints(args.np) if args.np else [None]
    if args.np and not template and not args.dry_run:
        raise SystemExit("--np relaunches llama-server, so it needs --template (for the model and port).")
    if template:
        sv = template["serve"]
        ctx = args.ctx_per_slot or sv["ctx_per_slot"]
        too_long = [(p, o) for p in prompts for o in outs if p + o > ctx]
        if too_long:
            raise SystemExit(f"Prompt + output {too_long[0]} won't fit a {ctx}-token slot. Use shorter lengths or "
                             f"--ctx-per-slot.")
    url = args.url or (f"http://127.0.0.1:{template['serve']['port']}/v1" if template else "http://127.0.0.1:8081/v1")
    key = api_key_from_env(args.api_key_env)
    json_paths = []
    tools = run = None
    if args.np and not args.dry_run:
        settings = load_settings()
        tools = RealTools(settings)
        run = Run(template, settings, tools, work_dir(settings, template))
    try:
        for np_ in nps:
            slots = np_ or (template["serve"]["parallel"] if template else None)
            if run is not None:
                _relaunch(run, tools, np_, args)
            label = args.label or ("dryrun" if args.dry_run else "sweep")
            if slots:
                label += f"-np{slots}"
            if args.dry_run:
                ep = SimulatedEndpoint(slots=slots or 4)
                print(f"Load test (DRY RUN: simulated server, fake numbers), {slots or 4} slots")
            else:
                ep = Endpoint(url, model=args.model, api_key=key, ignore_eos=not args.no_ignore_eos)
                print(f"Load test of {url}" + (f", {slots} slots" if slots else ""))

            async def go():
                try:
                    return await sweep(ep, conc, prompts, outs, args.requests_per_user, label=label,
                                       parallel_slots=slots, out_dir=out_dir,
                                       time_scale=ep.scale if args.dry_run else 1.0)
                finally:
                    await ep.close()
            _, jp, cp = asyncio.run(go())
            json_paths.append(jp)
            print(f"  Saved {jp.relative_to(ROOT)} and {cp.name}\n")
    finally:
        if run is not None:
            _relaunch(run, tools, template["serve"]["parallel"], args, restore=True)
    text, md = _write_report([str(p) for p in json_paths], _capacity_cfg(args, template), args.peak_users)
    print(text)
    print(f"\nCapacity report: {md.relative_to(ROOT) if md.is_relative_to(ROOT) else md}")


def _relaunch(run, tools, parallel, args, restore=False):
    """Restart the endpoint with a different number of slots (same model, port and context per slot)."""
    sv = run.t["serve"]
    variant = args.variant or run.state.get("deployment", {}).get("variant") or run.state.get("gate", {}).get("promoted")
    if not variant:
        raise SystemExit("No deployed or promoted variant recorded; pass --variant, e.g. --variant Q4_K_M.")
    pid_file = run.wd / "server.pid"
    if pid_file.exists():
        tools.stop_server(pid=pid_file.read_text().strip())
        pid_file.unlink()
    tools.free_port(sv["port"])
    ctx = args.ctx_per_slot or sv["ctx_per_slot"]
    print(f"{'Restoring' if restore else 'Starting'} llama-server: {variant}, {parallel} slots x {ctx} tokens")
    log = run.wd / f"serve-{variant}-np{parallel}.log"
    proc = tools.start_server(run.path(variant), sv["port"], parallel, ctx, log)
    tools.wait_ready(sv["port"], proc)
    if getattr(proc, "pid", None):
        pid_file.write_text(str(proc.pid))


def cmd_capacity(args):
    template = load_template(args.template) if args.template else None
    text, md = _write_report(args.results, _capacity_cfg(args, template), args.peak_users, args.out)
    print(text)
    print(f"\nCapacity report: {md}")


def _add_capacity_args(p):
    p.add_argument("--template", help="model template; its capacity section sets the SLO and cost assumptions")
    p.add_argument("--ttft-p95", type=float, help="SLO: TTFT p95 limit in seconds")
    p.add_argument("--min-user-tps", type=float, help="SLO: 5th-percentile per-user decode tok/s floor")
    p.add_argument("--headroom", type=float, help="share of the SLO limit to hold back, e.g. 0.3")
    p.add_argument("--watts", type=float, help="assumed power draw at the wall under load")
    p.add_argument("--kwh-price", type=float, help="assumed electricity price, $/kWh")
    p.add_argument("--hardware-cost", type=float, help="assumed hardware price in $, spread over its life")
    p.add_argument("--peak-users", type=int, help="forecast peak concurrent users, to size the server count")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run delivery stages for a model template")
    r.add_argument("template")
    r.add_argument("--stages", help="comma-separated subset, e.g. gate,catalog")
    r.add_argument("--from", dest="from_stage", choices=STAGES, help="start at this stage and run the rest")
    r.add_argument("--skip-judge", action="store_true", help="validate without LLM judge scores")
    r.add_argument("--dry-run", action="store_true", help="fake tools and numbers, to test the pipeline")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("stop", help="stop a deployed endpoint")
    s.add_argument("template")
    s.set_defaults(func=cmd_stop)
    st = sub.add_parser("status", help="print the model catalog")
    st.add_argument("--dry-run", action="store_true")
    st.set_defaults(func=cmd_status)
    lt = sub.add_parser("loadtest", help="sweep concurrency and prompt/output lengths against the endpoint")
    lt.add_argument("--url", help="OpenAI-compatible base URL (default: the template's port, or 127.0.0.1:8081/v1)")
    lt.add_argument("--concurrency", default="1,2,3,4,5,6,7,8,10,12,16", help="simultaneous users, comma-separated")
    lt.add_argument("--prompt-tokens", default="256,2048", help="approximate prompt lengths, comma-separated")
    lt.add_argument("--output-tokens", default="256", help="exact output lengths, comma-separated")
    lt.add_argument("--requests-per-user", type=int, default=4, help="requests per user in each cell (minimum 8 per cell)")
    lt.add_argument("--np", help="relaunch llama-server with each of these slot counts, e.g. 4,8,16 (needs --template)")
    lt.add_argument("--ctx-per-slot", type=int, help="context per slot when relaunching (default: the template's)")
    lt.add_argument("--variant", help="which built variant to relaunch (default: the deployed one)")
    lt.add_argument("--label", help="name for the result files")
    lt.add_argument("--model", help="model name to send (default: the server's first model)")
    lt.add_argument("--no-ignore-eos", action="store_true", help="let answers stop early (lengths then vary)")
    lt.add_argument("--api-key-env", help="name of an environment variable holding an API key, for hosted endpoints")
    lt.add_argument("--dry-run", action="store_true", help="simulated server with fake numbers, to test the command")
    _add_capacity_args(lt)
    lt.set_defaults(func=cmd_loadtest)
    cp = sub.add_parser("capacity", help="capacity report from saved load-test results")
    cp.add_argument("results", nargs="+", help="runs/loadtest/*.json files (one per slot count is fine)")
    cp.add_argument("--out", help="where to write the markdown (default: next to the last results file)")
    _add_capacity_args(cp)
    cp.set_defaults(func=cmd_capacity)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
