"""Step 5 - REGISTER: every model gets a version, its metrics and a way back.

A small file-based registry, to keep the idea visible. MLflow does the same job at scale.
"""
import json

from . import config
from .model import Forecaster


def read():
    f = config.MODELS / "registry.json"
    return json.loads(f.read_text()) if f.exists() else {"live": None, "versions": {}}


def _write(reg):
    (config.MODELS / "registry.json").write_text(json.dumps(reg, indent=2))


def register(model, meta, promote):
    reg = read()
    version = f"v{len(reg['versions']) + 1:03d}"
    folder = config.MODELS / version
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder)
    reg["versions"][version] = meta
    if promote:
        reg["live"] = version
    _write(reg)
    return version


def live():
    """Return (version, model, meta) of the live model, or None."""
    reg = read()
    v = reg["live"]
    return (v, Forecaster.load(config.MODELS / v), reg["versions"][v]) if v else None


def rollback(version):
    reg = read()
    if not reg["versions"].get(version, {}).get("promoted"):
        raise ValueError(f"{version} is unknown or never passed the gate")
    reg["live"] = version
    _write(reg)
