"""Take a model from raw weights to a gated, cataloged endpoint.

  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml               # every stage
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --from validate
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --stages gate,catalog
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --skip-judge
  python deliver.py run templates/qwen2.5-1.5b-instruct.yaml --dry-run     # fake tools, seconds, no downloads
  python deliver.py stop templates/qwen2.5-1.5b-instruct.yaml              # stop the deployed endpoint
  python deliver.py status                                                 # print the catalog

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
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
