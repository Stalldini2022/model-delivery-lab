"""Thin wrappers around the llama.cpp tools and Hugging Face, with a dry-run twin for testing.

Real mode shells out to llama.cpp (convert_hf_to_gguf.py, llama-quantize, llama-bench, llama-server).
Dry-run mode writes small placeholder files and returns plausible numbers, so the whole pipeline
can be exercised on any machine in seconds. Dry-run numbers are fake and are labeled as such.
"""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Windows decodes child output as cp1252 by default; llama.cpp and Python tools write UTF-8.
TEXT = {"text": True, "encoding": "utf-8", "errors": "replace"}


def exe(bin_dir, name):
    for cand in (Path(bin_dir) / f"{name}.exe", Path(bin_dir) / name):
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"Can't find {name} in {bin_dir}. Set llama_cpp_bin in settings.yaml.")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_flags(tool):
    """This build's flag for loading without memory-mapping (names have changed between builds)."""
    try:
        text = subprocess.run([tool, "--help"], capture_output=True, timeout=60, **TEXT)
        text = text.stdout + text.stderr
    except Exception:
        return []
    if "--load-mode" in text:
        return ["--load-mode", "none"]
    if "--no-mmap" in text:
        return ["--no-mmap"]
    if "-mmp" in text:
        return ["-mmp", "0"]
    return []


class RealTools:
    dry_run = False

    def __init__(self, settings):
        self.s = settings
        self.bin = settings["llama_cpp_bin"]

    # -- fetch -------------------------------------------------------------
    def fetch(self, repo, revision, dest):
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(repo, revision=revision)
        snapshot_download(repo_id=repo, revision=info.sha, local_dir=str(dest),
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "*.tiktoken"])
        return {"commit": info.sha}

    # -- convert -----------------------------------------------------------
    def convert(self, hf_dir, out_file, outtype="f16"):
        src = Path(self.s["llama_cpp_src"])
        script = src / "convert_hf_to_gguf.py"
        if not script.exists():
            raise SystemExit(f"{script} not found. Clone llama.cpp to {src} (see README).")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(src / "gguf-py") + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"  # piped output on Windows is cp1252 otherwise
        cmd = [sys.executable, str(script), str(hf_dir), "--outfile", str(out_file), "--outtype", outtype]
        print("    " + " ".join(cmd))
        r = subprocess.run(cmd, env=env, capture_output=True, **TEXT)
        if r.returncode != 0:
            raise SystemExit(f"Conversion failed:\n{r.stderr[-3000:]}")

    # -- quantize ----------------------------------------------------------
    def quantize(self, src_file, out_file, qtype):
        cmd = [exe(self.bin, "llama-quantize"), str(src_file), str(out_file), qtype]
        print("    " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, **TEXT)
        if r.returncode != 0:
            raise SystemExit(f"Quantize to {qtype} failed:\n{r.stderr[-3000:]}")

    # -- benchmark ---------------------------------------------------------
    def bench(self, model_file, reps):
        tool = exe(self.bin, "llama-bench")
        cmd = [tool, "-m", str(model_file), "-ngl", "99", "-r", str(reps), "-p", "512", "-n", "128",
               "-o", "json"] + load_flags(tool)
        print("    " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, **TEXT)
        if r.returncode != 0:
            raise SystemExit(f"llama-bench failed:\n{r.stderr[-3000:]}")
        out = {}
        for rec in json.loads(r.stdout):
            if rec.get("n_gen", 0) > 0 and rec.get("n_prompt", 0) == 0:
                out["gen_tps"], out["gen_sd"] = rec["avg_ts"], rec["stddev_ts"]
            elif rec.get("n_prompt", 0) > 0 and rec.get("n_gen", 0) == 0:
                out["prefill_tps"], out["prefill_sd"] = rec["avg_ts"], rec["stddev_ts"]
        return out

    # -- server ------------------------------------------------------------
    @staticmethod
    def port_in_use(port):
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            return sock.connect_ex(("127.0.0.1", int(port))) == 0

    @staticmethod
    def port_owner(port):
        """(pid, image name) of the process listening on 127.0.0.1:port, on Windows; (None, None) if unknown."""
        if os.name != "nt":
            return None, None
        r = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, **TEXT)
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3] == "LISTENING" and parts[1].rsplit(":", 1)[-1] == str(port):
                pid = parts[4]
                t = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, **TEXT)
                name = t.stdout.strip().split(",")[0].strip('"') if t.stdout.strip().startswith('"') else None
                return pid, name
        return None, None

    def wait_port_free(self, port, timeout=30):
        """True once nothing listens on the port. A killed server can hold it for a few seconds on Windows."""
        t0 = time.time()
        while self.port_in_use(port):
            if time.time() - t0 > timeout:
                return False
            time.sleep(1)
        return True

    def free_port(self, port, timeout=30, grace=3):
        """Make sure the endpoint port is free, stopping a leftover llama-server on it. Never kills anything else."""
        if self.wait_port_free(port, timeout=grace):
            return
        pid, name = self.port_owner(port)
        if pid and name and name.lower().startswith("llama-server"):
            print(f"  Port {port} is held by a leftover llama-server (pid {pid}); stopping it")
            self.stop_server(pid=pid)
            if self.wait_port_free(port, timeout):
                return
        who = f" by {name or 'a process'} (pid {pid})" if pid else ""
        raise SystemExit(f"Port {port} is still in use{who}. Stop it, e.g. taskkill /IM llama-server.exe /F, "
                         "or set a different serve.port in the template.")

    def start_server(self, model_file, port, parallel, ctx_per_slot, log_file):
        if self.port_in_use(port):
            # Otherwise the old server answers /health and every request, and results are silently wrong.
            raise SystemExit(f"Port {port} is already in use (an earlier llama-server?). "
                             f"Stop it first, e.g. python deliver.py stop <template>, or taskkill /IM llama-server.exe /F")
        tool = exe(self.bin, "llama-server")
        cmd = [tool, "-m", str(model_file), "-ngl", "99", "-np", str(parallel), "-c", str(parallel * ctx_per_slot),
               "--host", "127.0.0.1", "--port", str(port)] + load_flags(tool)
        print("    " + " ".join(cmd))
        log = open(log_file, "w")
        kwargs = {}
        if os.name == "nt":  # keep running after this script exits
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        return proc

    def wait_ready(self, port, proc=None, timeout=300):
        import httpx
        t0 = time.time()
        while time.time() - t0 < timeout:
            if proc is not None and proc.poll() is not None:
                raise SystemExit("llama-server exited while loading; check the server log.")
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    return time.time() - t0
            except Exception:
                pass
            time.sleep(1)
        raise SystemExit("llama-server didn't become ready in time.")

    def chat(self, port, prompt, max_tokens, seed=42):
        import httpx
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": 0, "seed": seed, "cache_prompt": False}
        t0 = time.perf_counter()
        r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=600)
        r.raise_for_status()
        data = r.json()
        return {"text": data["choices"][0]["message"]["content"], "seconds": time.perf_counter() - t0,
                "tokens": data.get("usage", {}).get("completion_tokens")}

    def stop_server(self, proc=None, pid=None):
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        if pid:
            if os.name == "nt":
                # Only kill it if that pid is still a llama-server (Windows reuses pids). /T takes child processes too.
                r = subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid), "/FI", "IMAGENAME eq llama-server.exe"],
                                   capture_output=True, **TEXT)
                if r.returncode != 0 or "SUCCESS" not in (r.stdout or "").upper():
                    print(f"    (taskkill pid {pid}: {(r.stdout + r.stderr).strip()[:200] or 'no output'})")
            else:
                try:
                    os.kill(int(pid), 15)
                except ProcessLookupError:
                    pass


class DryRunTools(RealTools):
    """Same interface, no llama.cpp, no downloads. Numbers are fake."""
    dry_run = True
    # Rough shape: size in GB, generation tok/s, prefill tok/s, quality loss, early divergence rate.
    # Shaped like the first real run: Q4_K_M rewords most answers early yet loses little judged quality.
    PROFILE = {"F16": (3.1, 70, 1900, 0.0, 0.0), "Q8_0": (1.6, 118, 2300, 0.05, 0.07),
               "Q4_K_M": (1.0, 160, 2100, 0.2, 0.55), "Q6_K": (1.3, 135, 2150, 0.1, 0.25)}

    def __init__(self, settings):
        self.s = settings
        self.rng = random.Random(7)

    def fetch(self, repo, revision, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "config.json").write_text(json.dumps({"dry_run": True, "repo": repo}))
        return {"commit": "dryrun0000000000000000000000000000000000"}

    def convert(self, hf_dir, out_file, outtype="f16"):
        Path(out_file).write_bytes(b"GGUF-dry-run-F16")

    def quantize(self, src_file, out_file, qtype):
        Path(out_file).write_bytes(f"GGUF-dry-run-{qtype}".encode())

    def _variant(self, model_file):
        name = Path(model_file).stem
        return next((v for v in self.PROFILE if f"-{v}" in name), "Q8_0")

    def size_gb(self, model_file):
        return self.PROFILE[self._variant(model_file)][0]

    def bench(self, model_file, reps):
        _, gen, pp, _, _ = self.PROFILE[self._variant(model_file)]
        return {"gen_tps": gen * self.rng.uniform(0.98, 1.02), "gen_sd": gen * 0.01,
                "prefill_tps": pp * self.rng.uniform(0.97, 1.03), "prefill_sd": pp * 0.02}

    def start_server(self, model_file, port, parallel, ctx_per_slot, log_file):
        Path(log_file).write_text("dry run\n")
        self._serving = self._variant(model_file)
        return None

    def wait_ready(self, port, proc=None, timeout=300):
        return 0.5

    def free_port(self, port, timeout=30, grace=3):
        return None

    def chat(self, port, prompt, max_tokens, seed=42):
        v = getattr(self, "_serving", "F16")
        base = f"Here is a clear answer to: {prompt} " + " ".join(f"word{i}" for i in range(60))
        div = self.PROFILE[v][4]
        r = self.rng.random()
        if v != "F16" and r < div + 0.2:   # early divergence at the variant's rate, plus some late divergence
            cut = self.rng.randint(2, 9) if r < div else self.rng.randint(10, 50)
            ws = base.split()
            base = " ".join(ws[:cut] + ["different"] + ws[cut + 1:])
        return {"text": base, "seconds": 0.01, "tokens": max_tokens}

    def stop_server(self, proc=None, pid=None):
        self._serving = None


class DryRunJudge:
    """Fake judge for dry runs: reference ~8, quantized variants a bit lower."""

    def __init__(self):
        self.rng = random.Random(11)

    def score(self, question, answer):
        loss = 0.3 if "different" in answer else 0.0
        return max(1.0, min(10.0, round(8 + self.rng.uniform(-1, 1) - loss)))
