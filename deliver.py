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

Operations and game day (docs/runbook.md, docs/game-day-plan.md):
  python deliver.py restart  templates/qwen2.5-1.5b-instruct.yaml          # relaunch the deployed variant
  python deliver.py rollback templates/qwen2.5-1.5b-instruct.yaml          # serve the previous good variant
  python deliver.py verify   templates/qwen2.5-1.5b-instruct.yaml          # model files vs. catalog hashes
  python deliver.py monitor  templates/qwen2.5-1.5b-instruct.yaml          # probe the endpoint until Ctrl+C
  python deliver.py drill kill templates/qwen2.5-1.5b-instruct.yaml        # inject a fault (drill list: all)
  python deliver.py drill clear templates/qwen2.5-1.5b-instruct.yaml       # undo any active drill fault
  python deliver.py report                                                 # game-day results table

Every run writes runs/<time>-<model>.json with how long each stage took, for planned-vs-actual tracking.
"""
import argparse
import datetime as dt
import json
import subprocess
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


def _ops_run(args):
    settings = load_settings()
    template = load_template(args.template)
    tools = DryRunTools(settings) if getattr(args, "dry_run", False) else RealTools(settings)
    return Run(template, settings, tools, work_dir(settings, template))


def _log(event, args, **kw):
    if not getattr(args, "dry_run", False):
        from delivery.gameday import log_event
        log_event(event, **kw)


def cmd_restart(args):
    from delivery.ops import serve
    run = _ops_run(args)
    cur = run.state.get("deployment") or {}
    variant = args.variant or cur.get("variant") or run.state.get("gate", {}).get("promoted")
    if not variant:
        raise SystemExit("No deployed or promoted variant recorded; pass --variant.")
    sv = run.t["serve"]
    parallel = args.np or (cur.get("parallel") if not args.variant else None) or sv["parallel"]
    ctx = args.ctx_per_slot or (cur.get("ctx_per_slot") if not args.variant else None) or sv["ctx_per_slot"]
    if cur.get("reason", "").startswith("drill") and not (args.np or args.ctx_per_slot):
        parallel, ctx = sv["parallel"], sv["ctx_per_slot"]  # don't restart onto a drill's bad config
    print(f"Restarting {run.t['name']}")
    _, down = serve(run, variant, parallel, ctx, reason="restart", force=args.force)
    _log("restart", args, detail=f"{variant} {parallel}x{ctx}, down {down:.0f}s")


def cmd_rollback(args):
    from delivery.ops import rollback
    run = _ops_run(args)
    print(f"Rolling back {run.t['name']}")
    rec, down = rollback(run, to=args.to, force=args.force)
    _log("rollback", args, detail=f"to {rec['variant']} {rec['parallel']}x{rec['ctx_per_slot']}, down {down:.0f}s")


def cmd_verify(args):
    from delivery.config import variants
    from delivery.ops import check_integrity
    run = _ops_run(args)
    bad = 0
    for v in variants(run.t):
        ok, detail = check_integrity(run, v)
        bad += ok is False
        print(f"  {v:<8} {'ok  ' if ok else 'FAIL' if ok is False else '--  '} {detail}")
    if bad:
        raise SystemExit(f"{bad} model file(s) don't match the catalog. Roll back, then rebuild or run: "
                         "python deliver.py drill clear <template> (if a drill did it)")


def cmd_monitor(args):
    from delivery import gameday
    from delivery.ops import rollback, serve
    template = load_template(args.template)
    cfg = gameday.config(template)
    if args.interval:
        cfg["probe_interval_s"] = args.interval
    if args.slow:
        cfg["slow_probe_s"] = args.slow
    if args.no_canary:
        cfg["canary_every"] = 0
    settings = load_settings()

    def fresh():
        return Run(template, settings, RealTools(settings), work_dir(settings, template))

    def expected():
        return (fresh().state.get("deployment") or {}).get("variant")

    def heal():
        run = fresh()
        cur = run.state.get("deployment") or {}
        try:
            v = cur.get("variant")
            par, ctx = cur.get("parallel"), cur.get("ctx_per_slot")
            if "drill" in (cur.get("reason") or ""):
                par = ctx = None
            _, down = serve(run, v, par, ctx, reason="auto-restart")
            gameday.log_event("auto-restart", detail=f"{v}, down {down:.0f}s")
        except SystemExit as e:
            print(f"  restart failed: {e}")
            try:
                rec, down = rollback(fresh())
                gameday.log_event("auto-rollback", detail=f"to {rec['variant']}, down {down:.0f}s")
            except SystemExit as e2:
                print(f"  rollback failed too: {e2}. A human is needed: see docs/runbook.md")
                gameday.log_event("heal-failed", detail=str(e2)[:200])

    gameday.monitor(template["serve"]["port"], cfg, expected=expected, heal=heal if args.heal else None,
                    minutes=args.minutes)


def cmd_drill(args):
    from delivery import gameday
    from delivery.ops import serve, stop_recorded_server
    if args.scenario == "list":
        print(DRILL_HELP)
        return
    if args.scenario == "clear":
        n = gameday.clear_faults()
        gameday.log_event("clear", scenario="clear", detail=f"{n} fault(s) undone")
        print(f"Cleared {n} active fault(s)." + (" Now restart or roll back the endpoint if it is down." if n else ""))
        return
    if args.scenario in ("judge-429", "judge-down"):
        print(f"Drill {args.scenario} (local fake judge, placeholder key, no API calls)")
        gameday.judge_drill(args.scenario)
        return
    if not args.template:
        raise SystemExit(f"drill {args.scenario} needs the template, e.g. templates\\qwen2.5-1.5b-instruct.yaml")
    settings = load_settings()
    template = load_template(args.template)
    tools = RealTools(settings)
    run = Run(template, settings, tools, work_dir(settings, template))
    port = template["serve"]["port"]
    cur = run.state.get("deployment") or {}
    variant = args.variant or cur.get("variant")
    sc = args.scenario
    print(f"Drill {sc} at {gameday.clock()} (the monitor window should show it)")

    if sc == "kill":
        pid_file = run.wd / "server.pid"
        pid = pid_file.read_text().strip() if pid_file.exists() else None
        if not pid:
            pid, name = tools.port_owner(port)
            if not (name or "").lower().startswith("llama-server"):
                raise SystemExit("No running endpoint recorded for this model; nothing to kill.")
        gameday.log_event("inject", scenario=sc, detail=f"killed llama-server pid {pid}")
        tools.stop_server(pid=pid)
        print(f"  Killed llama-server (pid {pid}). Recover it with the runbook (restart).")

    elif sc == "overload":
        import asyncio
        from delivery.loadtest import Endpoint, calibrate, make_prompt, summarize, words_for

        async def flood():
            ep = Endpoint(f"http://127.0.0.1:{port}/v1")
            try:
                per_word, overhead = await calibrate(ep)
                words = words_for(args.prompt_tokens, per_word, overhead)
                gameday.log_event("inject", scenario=sc, detail=f"{args.users} users x {args.prompt_tokens}-token "
                                  f"prompts for {args.seconds}s")
                t0 = time.time()
                deadline, recs = t0 + args.seconds, []

                async def user(u):
                    k = 0
                    while time.time() < deadline:
                        recs.append(await ep.send(make_prompt(words, seed=u * 1000 + k), 256))
                        k += 1
                await asyncio.gather(*(user(u) for u in range(args.users)))
                return summarize(recs, time.time() - t0)
            finally:
                await ep.close()
        print(f"  {args.users} users sending ~{args.prompt_tokens}-token prompts for {args.seconds}s "
              "(the capacity plan says 2 users is the SLO limit for long prompts)")
        s = asyncio.run(flood())
        ttft = f"{s['ttft_p95']:.1f}s" if s.get("ttft_p95") is not None else "-"
        detail = f"{s['requests']} requests, TTFT p95 {ttft}, {s['errors']} errors"
        gameday.log_event("result", scenario=sc, detail=detail)
        gameday.log_event("clear", scenario=sc, detail="load stopped")
        print(f"  Load stopped: {detail}")

    elif sc == "bad-config":
        if not variant:
            raise SystemExit("No deployed variant recorded.")
        gameday.log_event("inject", scenario=sc, detail=f"redeployed {variant} with {args.ctx} tokens per slot")
        print(f"  Pushing a bad config: {variant} with only {args.ctx} tokens per slot (the template says "
              f"{template['serve']['ctx_per_slot']}). Long prompts will now fail.")
        serve(run, variant, cur.get("parallel"), args.ctx, reason="drill bad-config", force=True)

    elif sc == "port-conflict":
        pid = stop_recorded_server(run)
        if not tools.wait_port_free(port, timeout=30):
            raise SystemExit(f"Port {port} didn't free up; not starting the drill. Run: python deliver.py restart ...")
        gameday.log_event("inject", scenario=sc, detail=f"stopped llama-server {pid or ''}, another program took "
                          f"port {port}")
        p = gameday.spawn_squatter(port)
        print(f"  Stopped the endpoint and started a stand-in program (pid {p.pid}) on port {port}, like another "
              "app grabbing it. It exits by itself within an hour.")

    elif sc == "corrupt-model":
        if not variant:
            raise SystemExit("No deployed variant recorded.")
        path = run.path(variant)
        if not path.exists():
            raise SystemExit(f"{path} not found.")
        pid = stop_recorded_server(run) if variant == cur.get("variant") else None
        time.sleep(2)  # let Windows release the file
        gameday.log_event("inject", scenario=sc, detail=f"{path.name} truncated, then the server crashed")
        bak = gameday.corrupt_file(path)
        print(f"  {path.name} moved to {bak.name} (kept intact) and replaced by a truncated copy."
              + (f" Then the server crashed (killed pid {pid})." if pid else ""))

    elif sc == "slow-gpu":
        from delivery.config import variants as all_variants
        from delivery.tools import exe, load_flags
        ref = run.path(all_variants(template)[0])
        tool = exe(settings["llama_cpp_bin"], "llama-bench")
        cmd = [tool, "-m", str(ref), "-ngl", "99", "-p", "2048", "-n", "512", "-r", "1000"] + load_flags(tool)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        gameday.add_fault({"kind": "process", "pid": proc.pid, "image": "llama-bench.exe"})
        gameday.log_event("inject", scenario=sc, detail=f"llama-bench on {ref.name} competing for the GPU "
                          f"for {args.seconds}s")
        print(f"  Running llama-bench on {ref.name} for {args.seconds}s to steal GPU time, like a throttled or "
              "shared GPU. Ctrl+C ends it early.")
        try:
            end = time.time() + args.seconds
            while time.time() < end and proc.poll() is None:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            gameday.kill_pid(proc.pid)  # whole tree: the small .exe files in this build are launchers
            gameday.save_faults([f for f in gameday.load_faults() if f.get("pid") != proc.pid])
            gameday.log_event("clear", scenario=sc, detail="competing GPU load stopped")
        print("  Competing load stopped.")

    elif sc == "redeploy":
        if not variant:
            raise SystemExit("No deployed variant recorded.")
        gameday.log_event("inject", scenario=sc, detail="planned redeploy, twice back to back (port-race regression)")
        downs = []
        for _ in range(2):
            _, d = serve(run, variant, cur.get("parallel"), cur.get("ctx_per_slot"), reason="drill redeploy")
            downs.append(d)
        detail = f"2 redeploys OK, down {downs[0]:.1f}s and {downs[1]:.1f}s"
        gameday.log_event("result", scenario=sc, detail=detail)
        print(f"  {detail}")


DRILL_HELP = """Scenarios (each logs when it injected, for the report):
  kill           kill the endpoint's llama-server              recover: restart
  overload       flood it with long prompts past capacity      recovers when the load stops (shed load)
  bad-config     redeploy with a tiny context per slot         recover: rollback
  port-conflict  stop it and let another program take the port recover: drill clear, then restart
  corrupt-model  truncate the served model file, then crash    recover: rollback (restart refuses the file)
  slow-gpu       compete for the GPU with llama-bench          recovers when the competing load stops
  judge-429      judge rate-limits the first calls (local)     expect: waits, then completes
  judge-down     judge unreachable (local)                     expect: the gate fails closed
  redeploy       planned restart twice in a row                measures deploy downtime
  clear          undo any fault a drill left behind"""


def cmd_report(args):
    from delivery import gameday
    cfg = gameday.config(load_template(args.template) if args.template else None)
    since = None
    if args.since:
        try:
            since = dt.datetime.fromisoformat(args.since).timestamp()
        except ValueError:
            h, m = (int(x) for x in args.since.split(":"))
            since = dt.datetime.now().replace(hour=h, minute=m, second=0, microsecond=0).timestamp()
    probes, events = gameday.load_logs(since=since)
    if not events:
        raise SystemExit("No game-day events logged yet (runs/gameday/events.jsonl). Run a drill first.")
    text = gameday.report(gameday.analyze(probes, events, cfg), probes, cfg,
                          source=f"From runs/gameday/ (monitor logs and events.jsonl), generated {gameday.stamp()}.")
    out = gameday.GD_DIR / f"{gameday.stamp()}-report.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved {out.relative_to(ROOT)}")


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


SCENARIO_CHOICES = ["list", "clear", "kill", "overload", "bad-config", "port-conflict", "corrupt-model", "slow-gpu",
                    "judge-429", "judge-down", "redeploy"]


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
    rs = sub.add_parser("restart", help="relaunch the deployed variant (checks its file against the catalog)")
    rs.add_argument("template")
    rs.add_argument("--variant", help="serve this variant instead of the deployed one")
    rs.add_argument("--np", type=int, help="slots (default: the deployment's)")
    rs.add_argument("--ctx-per-slot", type=int, help="context per slot (default: the deployment's)")
    rs.add_argument("--force", action="store_true", help="serve a variant even if the gate rejected it")
    rs.add_argument("--dry-run", action="store_true")
    rs.set_defaults(func=cmd_restart)
    rb = sub.add_parser("rollback", help="serve the previous good deployment, else the next variant that passed")
    rb.add_argument("template")
    rb.add_argument("--to", help="roll back to this variant")
    rb.add_argument("--force", action="store_true", help="allow a variant the gate rejected")
    rb.add_argument("--dry-run", action="store_true")
    rb.set_defaults(func=cmd_rollback)
    vf = sub.add_parser("verify", help="check every model file's sha256 against the catalog")
    vf.add_argument("template")
    vf.add_argument("--dry-run", action="store_true")
    vf.set_defaults(func=cmd_verify)
    mo = sub.add_parser("monitor", help="probe the endpoint until Ctrl+C and log UP/DEGRADED/DOWN")
    mo.add_argument("template")
    mo.add_argument("--interval", type=float, help="seconds between probes (default 2)")
    mo.add_argument("--slow", type=float, help="probe latency in seconds that counts as DEGRADED (default 2.0)")
    mo.add_argument("--minutes", type=float, help="stop after this many minutes")
    mo.add_argument("--no-canary", action="store_true", help="skip the long-prompt and model-identity checks")
    mo.add_argument("--heal", action="store_true", help="restart (then roll back) by itself after 3 DOWN probes")
    mo.set_defaults(func=cmd_monitor)
    dr = sub.add_parser("drill", help="inject a game-day fault; 'drill list' shows them")
    dr.add_argument("scenario", choices=SCENARIO_CHOICES)
    dr.add_argument("template", nargs="?")
    dr.add_argument("--users", type=int, default=12, help="overload: simultaneous users")
    dr.add_argument("--prompt-tokens", type=int, default=2048, help="overload: prompt length")
    dr.add_argument("--seconds", type=int, default=60, help="overload / slow-gpu: how long")
    dr.add_argument("--ctx", type=int, default=512, help="bad-config: context per slot to push")
    dr.add_argument("--variant", help="corrupt-model: which variant's file (default: the deployed one)")
    dr.set_defaults(func=cmd_drill)
    rp = sub.add_parser("report", help="game-day results: time to detect and recover, error budget used")
    rp.add_argument("--since", help="only events from this time on, e.g. 14:30 (today) or 2026-12-12T14:30")
    rp.add_argument("--template", help="for its gameday section (SLO and error budget)")
    rp.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
