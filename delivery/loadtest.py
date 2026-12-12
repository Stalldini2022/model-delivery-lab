"""Load-test an OpenAI-compatible endpoint: sweep concurrency, prompt length and output length.

Each cell of the sweep is a closed loop: `concurrency` simulated users each send a request, wait for the whole
streamed answer, and send the next, until the cell's request budget is spent. For every request we record:

  ttft      seconds from sending to the first streamed token (includes any time queued for a free slot)
  user_tps  that user's decode speed: (output tokens - 1) / (last token time - first token time)
  e2e       seconds from sending to the last token

and for the cell as a whole the aggregate output tokens per second (all users together, over the cell's wall time)
and the error count. Results go to runs/loadtest/<time>-<label>.json (every request) and .csv (one row per cell).

Prompts start with a unique nonce so the server's prompt cache can't skip the prefill, and ask for `ignore_eos`
(llama-server and vLLM honor it) so every answer is exactly the requested length.
"""
import asyncio
import csv
import datetime as dt
import json
import math
import os
import random
import time
import uuid
from pathlib import Path

import httpx

_WORDS = ("the of and to in is that for it as with was on be by at this from or an are which have not but had "
          "they were all their there been one would more when who will can each about if into up out them some "
          "time could these two may then do first any my now such like other than our over even most made after "
          "also did many before must through back years where much your way well down should because each just "
          "those people how too little state good very make world still own see men work long get here between "
          "both life being under never day same another know while last might us great old year off come since "
          "against go came right used take three river garden market bridge winter signal harbor engine valley").split()


def filler(n_words, rng):
    """Deterministic, varied English-like text, so token counts per word are stable."""
    out, sentence = [], []
    for _ in range(n_words):
        sentence.append(rng.choice(_WORDS))
        if len(sentence) >= rng.randint(8, 16):
            out.append(" ".join(sentence).capitalize() + ".")
            sentence = []
    if sentence:
        out.append(" ".join(sentence).capitalize() + ".")
    return " ".join(out)


def make_prompt(n_words, seed):
    rng = random.Random(seed)
    nonce = uuid.UUID(int=rng.getrandbits(128)).hex
    return (f"Request {nonce}. Read the notes below, then write a long, detailed story inspired by them.\n\n"
            f"{filler(n_words, rng)}\n\nStory:")


def pct(values, p):
    """Percentile with linear interpolation (numpy's default), without needing numpy."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


# -- one request ---------------------------------------------------------------------------------

def parse_sse_line(line):
    """The JSON payload of one server-sent-events line, 'DONE' at the end, or None for anything else."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return "DONE"
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


class Endpoint:
    """Streams chat completions from an OpenAI-compatible server and times each one."""

    def __init__(self, base_url, model=None, api_key=None, ignore_eos=True, timeout=600, max_conn=256,
                 transport=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.ignore_eos = ignore_eos
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(timeout, connect=10),
                                        limits=httpx.Limits(max_connections=max_conn, max_keepalive_connections=max_conn),
                                        transport=transport)

    async def resolve_model(self):
        if self.model:
            return self.model
        try:
            r = await self.client.get(self.base_url + "/models")
            r.raise_for_status()
            self.model = r.json()["data"][0]["id"]
        except Exception:
            self.model = "default"  # llama-server serves one model and ignores the name
        return self.model

    async def close(self):
        await self.client.aclose()

    async def send(self, prompt, max_tokens):
        body = {"model": self.model or "default", "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.7, "seed": 42, "stream": True,
                "stream_options": {"include_usage": True}}
        if self.ignore_eos:
            body["ignore_eos"] = True
        rec = {"ok": False, "error": None, "ttft": None, "e2e": None, "decode_s": None,
               "prompt_tokens": None, "output_tokens": None}
        t0 = time.perf_counter()
        t_first = t_last = None
        chunks = 0
        usage = timings = None
        try:
            async with self.client.stream("POST", self.url, json=body) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode("utf-8", "replace")[:200]
                    rec["error"] = f"HTTP {r.status_code}: {text}"
                    return rec
                async for line in r.aiter_lines():
                    msg = parse_sse_line(line)
                    if msg is None:
                        continue
                    if msg == "DONE":
                        break
                    if msg.get("error"):
                        rec["error"] = str(msg["error"])[:200]
                        return rec
                    usage = msg.get("usage") or usage
                    timings = msg.get("timings") or timings
                    for ch in msg.get("choices") or []:
                        if (ch.get("delta") or {}).get("content"):
                            now = time.perf_counter()
                            t_first = t_first or now
                            t_last = now
                            chunks += 1
        except Exception as e:  # timeouts, refused connections, dropped streams
            rec["error"] = f"{type(e).__name__}: {e}"[:200]
            return rec
        if t_first is None:
            rec["error"] = "no tokens streamed"
            return rec
        out_tok = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunks
        rec.update(ok=True, ttft=t_first - t0, e2e=t_last - t0, decode_s=t_last - t_first, output_tokens=out_tok,
                   prompt_tokens=(usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n"))
        return rec


# -- a fake server, for --dry-run and tests ------------------------------------------------------

class SimulatedEndpoint:
    """A made-up llama-server: `slots` parallel slots, prefill and decode speeds loosely shaped like the
    Radeon 8060S numbers, and a decode slowdown from batch 5 up (the shape llm-cost-optimizer saw).
    Sleeps `scale` x the simulated time so a sweep takes seconds; reported times are unscaled.
    Every number it produces is fake."""

    def __init__(self, slots=4, prefill_tps=3500, decode_tps=177, scale=0.02, cliff_at=5, cliff_factor=1.6):
        self.slots, self.prefill, self.decode = slots, prefill_tps, decode_tps
        self.scale, self.cliff_at, self.cliff_factor = scale, cliff_at, cliff_factor
        self.sem = None
        self.active = 0
        self.model = "simulated"

    async def resolve_model(self):
        return self.model

    async def close(self):
        pass

    def step_s(self, batch):
        s = (1 / self.decode) * (1 + 0.15 * (batch - 1))
        return s * (self.cliff_factor if batch >= self.cliff_at else 1)

    async def send(self, prompt, max_tokens):
        if self.sem is None:
            self.sem = asyncio.Semaphore(self.slots)
        p_tok = int(len(prompt.split()) * 1.3)
        t0 = time.perf_counter()
        async with self.sem:
            self.active += 1
            try:
                await asyncio.sleep(p_tok / self.prefill * self.scale)
                t_first = time.perf_counter()
                done = 1
                while done < max_tokens:
                    n = min(32, max_tokens - done)
                    await asyncio.sleep(n * self.step_s(self.active) * self.scale)
                    done += n
                t_last = time.perf_counter()
            finally:
                self.active -= 1
        k = 1 / self.scale
        return {"ok": True, "error": None, "ttft": (t_first - t0) * k, "e2e": (t_last - t0) * k,
                "decode_s": (t_last - t_first) * k, "prompt_tokens": p_tok, "output_tokens": max_tokens}


# -- one cell of the sweep -----------------------------------------------------------------------

async def run_cell(endpoint, concurrency, n_requests, prompt_words, output_tokens, seed=0, time_scale=1.0):
    """Closed loop: `concurrency` users share `n_requests` requests, each sending its next as soon as one ends."""
    counter = iter(range(n_requests))
    records = []

    async def user(uid):
        for i in counter:
            rec = await endpoint.send(make_prompt(prompt_words, seed * 1_000_003 + i), output_tokens)
            rec.update(user=uid, i=i)
            records.append(rec)

    t0 = time.perf_counter()
    await asyncio.gather(*(user(u) for u in range(concurrency)))
    wall = (time.perf_counter() - t0) / time_scale
    return records, wall


def summarize(records, wall):
    ok = [r for r in records if r["ok"]]
    user_tps = [(r["output_tokens"] - 1) / r["decode_s"] for r in ok if r["output_tokens"] > 1 and r["decode_s"]]
    tpot_ms = [1000 * r["decode_s"] / (r["output_tokens"] - 1) for r in ok if r["output_tokens"] > 1]
    out_tok = sum(r["output_tokens"] for r in ok)
    in_tok = sum(r["prompt_tokens"] or 0 for r in ok)
    r3 = lambda x: None if x is None else round(x, 3)  # noqa: E731
    r1 = lambda x: None if x is None else round(x, 1)  # noqa: E731
    return {
        "requests": len(records), "ok": len(ok), "errors": len(records) - len(ok),
        "error_rate": round((len(records) - len(ok)) / len(records), 4) if records else None,
        "wall_s": round(wall, 2),
        "ttft_p50": r3(pct([r["ttft"] for r in ok], 50)), "ttft_p95": r3(pct([r["ttft"] for r in ok], 95)),
        "ttft_p99": r3(pct([r["ttft"] for r in ok], 99)),
        "user_tps_p50": r1(pct(user_tps, 50)), "user_tps_p5": r1(pct(user_tps, 5)),
        "tpot_ms_p50": r1(pct(tpot_ms, 50)), "tpot_ms_p95": r1(pct(tpot_ms, 95)),
        "e2e_p50": r3(pct([r["e2e"] for r in ok], 50)), "e2e_p95": r3(pct([r["e2e"] for r in ok], 95)),
        "agg_output_tps": r1(out_tok / wall) if wall else None,
        "agg_total_tps": r1((out_tok + in_tok) / wall) if wall else None,
        "requests_per_s": round(len(ok) / wall, 3) if wall else None,
        "prompt_tokens_mean": round(in_tok / len(ok)) if ok else None,
        "output_tokens_mean": round(out_tok / len(ok)) if ok else None,
    }


# -- the sweep -----------------------------------------------------------------------------------

CSV_FIELDS = ["label", "parallel_slots", "concurrency", "prompt_tokens_target", "output_tokens_target",
              "requests", "ok", "errors", "error_rate", "wall_s", "ttft_p50", "ttft_p95", "ttft_p99",
              "user_tps_p50", "user_tps_p5", "tpot_ms_p50", "tpot_ms_p95", "e2e_p50", "e2e_p95",
              "agg_output_tps", "agg_total_tps", "requests_per_s", "prompt_tokens_mean", "output_tokens_mean"]


async def calibrate(endpoint, words=400):
    """Prompt tokens per filler word on this server's tokenizer (one short request)."""
    rec = await endpoint.send(make_prompt(words, seed=-1), 2)
    if not rec["ok"]:
        raise SystemExit(f"The endpoint didn't answer the calibration request: {rec['error']}")
    base = await endpoint.send(make_prompt(0, seed=-2), 2)
    if rec.get("prompt_tokens") and base.get("prompt_tokens") is not None:
        return max(0.5, (rec["prompt_tokens"] - base["prompt_tokens"]) / words), base["prompt_tokens"]
    return 1.3, 40  # typical for English with a BPE tokenizer, when the server reports no usage


def words_for(target_tokens, per_word, overhead):
    return max(1, round((target_tokens - overhead) / per_word))


async def sweep(endpoint, concurrency, prompt_tokens, output_tokens, requests_per_user=4, min_requests=8,
                label="sweep", parallel_slots=None, out_dir=None, time_scale=1.0, log=print):
    """Run every (prompt, output, concurrency) cell. Writes JSON and CSV after every cell, so a crash keeps
    what was measured. Returns (rows, json_path, csv_path)."""
    await endpoint.resolve_model()
    per_word, overhead = await calibrate(endpoint)
    log(f"  Model: {endpoint.model}. Calibration: {per_word:.2f} tokens per filler word, "
        f"{overhead} tokens of template overhead")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path, csv_path = out_dir / f"{stamp}-{label}.json", out_dir / f"{stamp}-{label}.csv"
    doc = {"label": label, "started": dt.datetime.now().isoformat(timespec="seconds"),
           "endpoint": getattr(endpoint, "base_url", "simulated"), "model": endpoint.model,
           "parallel_slots": parallel_slots, "ignore_eos": getattr(endpoint, "ignore_eos", True),
           "dry_run": isinstance(endpoint, SimulatedEndpoint), "tokens_per_word": round(per_word, 3),
           "cells": []}
    rows = []
    cells = [(p, o, c) for p in prompt_tokens for o in output_tokens for c in concurrency]
    for n, (p, o, c) in enumerate(cells, 1):
        n_req = max(min_requests, requests_per_user * c)
        records, wall = await run_cell(endpoint, c, n_req, words_for(p, per_word, overhead), o, seed=n,
                                       time_scale=time_scale)
        s = summarize(records, wall)
        row = {"label": label, "parallel_slots": parallel_slots, "concurrency": c, "prompt_tokens_target": p,
               "output_tokens_target": o, **s}
        rows.append(row)
        doc["cells"].append({**row, "records": records})
        json_path.write_text(json.dumps(doc, indent=1))
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        ttft = f"{s['ttft_p95']:.2f}s" if s["ttft_p95"] is not None else "-"
        log(f"  [{n}/{len(cells)}] prompt {p:>5} out {o:>4} users {c:>3}: TTFT p95 {ttft:>7}  "
            f"per-user p50 {s['user_tps_p50'] or 0:>6.1f} tok/s  aggregate {s['agg_output_tps'] or 0:>7.1f} tok/s  "
            f"errors {s['errors']}")
    doc["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    json_path.write_text(json.dumps(doc, indent=1))
    return rows, json_path, csv_path


def parse_ints(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def api_key_from_env(name):
    """Keys are only ever read from the environment, never from files or arguments."""
    if not name:
        return None
    key = os.environ.get(name)
    if not key:
        raise SystemExit(f"{name} is not set in this window.")
    return key
