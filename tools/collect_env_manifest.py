#!/usr/bin/env python
"""Capture the exact environment that produced the results.

    python tools/collect_env_manifest.py

Phase 2 section 7 records python/torch/rdkit/numpy/sklearn but NOT pandas, and no phase records
PyTDC in its results table (it appears only in prose). Phase 3's report recorded pandas 3.0.6,
which cannot be compared against the earlier phases because they never wrote it down. This closes
that gap in one file, so the write-up can state one environment instead of three partial ones.

Writes `Phase 3/env_manifest.json` and prints a markdown table ready to paste into a results doc.
"""
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKGS = ["numpy", "pandas", "scipy", "sklearn", "rdkit", "torch", "tdc",
        "matplotlib", "joblib", "networkx", "jupytext", "nbformat"]
ALIAS = {"sklearn": "scikit-learn", "tdc": "PyTDC"}


def version_of(mod):
    try:
        m = __import__(mod)
    except Exception as e:
        return None, f"{type(e).__name__}"
    for attr in ("__version__", "version", "VERSION"):
        v = getattr(m, attr, None)
        if isinstance(v, str):
            return v, None
        if v is not None and not callable(v):
            return str(v), None
    try:
        from importlib.metadata import version
        return version(ALIAS.get(mod, mod)), None
    except Exception:
        return "installed, version unknown", None


def gpu_info():
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda_available": False}
        p = torch.cuda.get_device_properties(0)
        return {"cuda_available": True, "name": torch.cuda.get_device_name(0),
                "total_memory_GB": round(p.total_memory / 1024**3, 2),
                "capability": f"sm_{p.major}{p.minor}",
                "torch_cuda": torch.version.cuda, "device_count": torch.cuda.device_count()}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    import os
    pkgs, missing = {}, {}
    for mod in PKGS:
        v, err = version_of(mod)
        (pkgs if v else missing)[ALIAS.get(mod, mod)] = v or err

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "single environment record; Phase 2 section 7 omits pandas and PyTDC",
        "python": platform.python_version(),
        "python_build": " ".join(platform.python_build()),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "packages": pkgs,
        "unavailable": missing,
        "gpu": gpu_info(),
    }
    out = ROOT / "Phase 3" / "env_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))

    print(f"| component | version |\n|---|---|")
    print(f"| Python | {payload['python']} ({platform.system()}) |")
    for k, v in pkgs.items():
        print(f"| {k} | {v} |")
    g = payload["gpu"]
    if g.get("cuda_available"):
        print(f"| GPU | {g['name']}, {g['total_memory_GB']} GB, {g['capability']} |")
        print(f"| torch CUDA | {g['torch_cuda']} |")
    print(f"| CPU | {payload['cpu_count_logical']} logical cores |")
    if missing:
        print(f"\nnot importable: {missing}")
    print(f"\nwrote {out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
