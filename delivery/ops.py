"""Day-2 operations on a deployed endpoint: restart, roll back, verify model files.

Every path here only touches what the pipeline owns: the llama-server it started (by its recorded pid, checked to
still be a llama-server), the endpoint port from the template, and the model files under work/<model>/.
"""
import time

import yaml

from .config import variants
from .gate import choose, preference_order
from .stages import catalog_path, now, record_deployment
from .tools import sha256


def _catalog(run):
    p = catalog_path(run)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def check_integrity(run, variant):
    """(True | False | None, detail): does the file's sha256 match the one the catalog recorded at release?"""
    p = run.path(variant)
    if not p.exists():
        return False, f"{p.name} is missing"
    entry = next((m for m in _catalog(run).get("models", [])
                  if m.get("name") == run.t["name"] and m.get("variant") == variant), None)
    if not entry or not entry.get("sha256"):
        return None, "no catalog hash recorded (run the catalog stage)"
    h = sha256(p)
    if h != entry["sha256"]:
        return False, f"sha256 {h[:12]}... does not match the catalog's {entry['sha256'][:12]}..."
    return True, "sha256 matches the catalog"


def gate_blocks(run, variant):
    """True if the gate said NO-GO for this variant. The reference and never-gated variants are not blocked."""
    if variant == variants(run.t)[0]:
        return False
    d = run.state.get("gate", {}).get("decisions", {}).get(variant)
    return d is not None and not d.get("pass")


def set_catalog_serving(run, serving):
    """Mark `serving` as the serving variant in the catalog; whatever served before goes back to its gate status.
    Statuses only: hashes and metrics recorded at release are never rewritten here."""
    p = catalog_path(run)
    if not p.exists():
        return
    cat = yaml.safe_load(p.read_text()) or {}
    ref = variants(run.t)[0]
    gate = run.state.get("gate", {})
    for m in cat.get("models", []):
        if m.get("name") != run.t["name"]:
            continue
        v = m.get("variant")
        if v == serving:
            m["status"] = "serving"
        elif m.get("status") == "serving":
            m["status"] = ("reference" if v == ref else "promoted" if v == gate.get("promoted") else
                           "passed" if gate.get("decisions", {}).get(v, {}).get("pass") else "rejected")
    p.write_text(yaml.safe_dump(cat, sort_keys=False))


def stop_recorded_server(run):
    """Stop the llama-server this pipeline started (pid file), if any. Returns the pid it tried, or None."""
    pid_file = run.wd / "server.pid"
    if not pid_file.exists() or run.tools.dry_run:
        return None
    pid = pid_file.read_text().strip()
    run.tools.stop_server(pid=pid)  # taskkill filtered to llama-server.exe, so a reused pid is never hit
    pid_file.unlink()
    return pid


def serve(run, variant, parallel=None, ctx_per_slot=None, reason="restart", force=False, verify=True, log=print):
    """(Re)launch the endpoint with this variant and config, smoke-test it and record the deployment.

    Refuses a variant the gate rejected (unless force) and a file whose hash doesn't match the catalog (unless
    verify=False), because restarting onto a damaged or rejected model turns one incident into two.
    Returns (record, seconds the endpoint was down).
    """
    sv = run.t["serve"]
    parallel = parallel or sv["parallel"]
    ctx_per_slot = ctx_per_slot or sv["ctx_per_slot"]
    if variant not in variants(run.t):
        raise SystemExit(f"Unknown variant {variant}. This template builds: {', '.join(variants(run.t))}")
    if gate_blocks(run, variant) and not force:
        raise SystemExit(f"{variant} failed the gate (NO-GO), so it is not served. Pass --force to override.")
    if not run.path(variant).exists():
        raise SystemExit(f"{run.path(variant).name} is missing. Rebuild it: python deliver.py run <template> "
                         f"--stages quantize")
    if verify:
        ok, detail = check_integrity(run, variant)
        log(f"  Integrity check, {variant}: {detail}")
        if ok is False:
            raise SystemExit(f"Not serving {variant}: {detail}. Roll back instead: python deliver.py rollback "
                             f"{run.t['_path']}")
    t_down = time.time()
    pid = stop_recorded_server(run)
    if pid:
        log(f"  Stopped the running endpoint (pid {pid})")
    run.tools.free_port(sv["port"])
    log(f"  Starting {variant} on port {sv['port']}: {parallel} slots x {ctx_per_slot} tokens ({reason})")
    srv_log = run.wd / f"serve-{variant}.log"
    proc = run.tools.start_server(run.path(variant), sv["port"], parallel, ctx_per_slot, srv_log)
    load_s = run.tools.wait_ready(sv["port"], proc)
    smoke = run.tools.chat(sv["port"], "Reply with the single word: ready", 8)
    down_s = time.time() - t_down
    ok = bool(smoke["text"].strip())
    new_pid = getattr(proc, "pid", None)
    if new_pid:
        (run.wd / "server.pid").write_text(str(new_pid))
    record = {"variant": variant, "port": sv["port"], "pid": new_pid, "status": "serving" if ok else "failed",
              "parallel": parallel, "ctx_per_slot": ctx_per_slot, "endpoint": f"http://127.0.0.1:{sv['port']}/v1",
              "load_seconds": round(load_s, 1), "smoke_test": smoke["text"][:80], "deployed": now(),
              "log": str(srv_log), "reason": reason}
    record_deployment(run, record)
    run.save()
    if ok:
        set_catalog_serving(run, variant)
    log(f"  Endpoint {record['endpoint']}: {variant} {'serving' if ok else 'FAILED the smoke test'} "
        f"(down {down_s:.1f}s, model load {load_s:.1f}s)")
    if not ok:
        raise SystemExit("The smoke test failed; the endpoint is up but not answering properly.")
    return record, down_s


def _key(variant, parallel, ctx):
    return (variant, parallel, ctx)


def rollback_candidates(run):
    """Where to roll back to, best first: earlier good deployments (newest first), then variants that passed the
    gate in the template's preference order, then the reference. Drill deployments are never targets."""
    sv = run.t["serve"]
    cur = run.state.get("deployment") or {}
    seen = {_key(cur.get("variant"), cur.get("parallel", sv["parallel"]), cur.get("ctx_per_slot", sv["ctx_per_slot"]))}
    out = []
    for d in reversed(run.state.get("deployments") or []):
        k = _key(d.get("variant"), d.get("parallel", sv["parallel"]), d.get("ctx_per_slot", sv["ctx_per_slot"]))
        if d.get("status") != "serving" or "drill" in (d.get("reason") or "") or k in seen:
            continue
        seen.add(k)
        out.append((*k, f"previous deployment from {d.get('deployed', '?')}"))
    gate = run.state.get("gate", {})
    passing = [n for n, d in gate.get("decisions", {}).items() if d.get("pass")]
    order = preference_order(gate.get("prefer") or run.t["gate"].get("prefer", "smallest"))
    while passing:
        v = choose(passing, run.state["variants"], order)
        passing.remove(v)
        k = _key(v, sv["parallel"], sv["ctx_per_slot"])
        if k not in seen:
            seen.add(k)
            out.append((*k, "passed the gate"))
    ref = variants(run.t)[0]
    k = _key(ref, sv["parallel"], sv["ctx_per_slot"])
    if k not in seen:
        out.append((*k, "reference model (largest, slowest, full quality)"))
    return out


def rollback(run, to=None, force=False, log=print):
    """Serve the first rollback candidate that passes the gate and its integrity check."""
    sv = run.t["serve"]
    cands = [(to, sv["parallel"], sv["ctx_per_slot"], "requested")] if to else rollback_candidates(run)
    cur = run.state.get("deployment") or {}
    log(f"  Rolling back from {cur.get('variant', 'nothing recorded')} "
        f"({cur.get('parallel', '?')} slots x {cur.get('ctx_per_slot', '?')} tokens)")
    for variant, parallel, ctx, why in cands:
        if gate_blocks(run, variant) and not force:
            log(f"  Skip {variant}: failed the gate")
            continue
        ok, detail = check_integrity(run, variant)
        if ok is False:
            log(f"  Skip {variant}: {detail}")
            continue
        log(f"  Target: {variant}, {parallel} slots x {ctx} tokens ({why}; {detail})")
        return serve(run, variant, parallel, ctx, reason=f"rollback ({why})", force=force, verify=False, log=log)
    raise SystemExit("No healthy rollback target. Rebuild: python deliver.py run <template> --from quantize")
