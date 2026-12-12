"""Loading a model template and the machine settings."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

STAGES = ["fetch", "convert", "quantize", "benchmark", "validate", "gate", "deploy", "catalog"]


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings():
    """settings.yaml, overridden by settings.local.yaml if present."""
    s = load_yaml(ROOT / "settings.yaml")
    local = ROOT / "settings.local.yaml"
    if local.exists():
        s.update(load_yaml(local))
    return s


def load_template(path):
    t = load_yaml(path)
    for key in ("name", "source", "build", "validate", "gate", "serve"):
        if key not in t:
            raise SystemExit(f"Template {path} is missing '{key}'.")
    t.setdefault("benchmark", {"reps": 5})
    t["_path"] = str(path)
    return t


def work_dir(settings, template):
    d = Path(settings.get("work_dir", "work"))
    if not d.is_absolute():
        d = ROOT / d
    d = d / template["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def variants(template):
    """Reference first, then candidates: ['F16', 'Q8_0', 'Q4_K_M']."""
    ref = template["build"].get("reference", "F16")
    return [ref] + [q for q in template["build"]["quants"] if q != ref]


def gguf_path(wd, template, variant):
    return wd / f"{template['name']}-{variant}.gguf"
