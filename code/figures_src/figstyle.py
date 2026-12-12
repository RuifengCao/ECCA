"""Shared helpers for the ECCA figure scripts — paths, styling, loaders.

This module deliberately contains NO figure-drawing code: each figure lives in
its own ``fig_*.py`` so that one figure = one file. Scripts import only the
small utilities below.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Canonical model order + display labels (single source of truth for all figs).
MODELS: List[str] = ["gptoss", "gemma4", "qwen3", "phi"]
LABELS: Dict[str, str] = {
    "gptoss": "GPT-OSS-20B",
    "gemma4": "Gemma-4",
    "qwen3": "Qwen3-30B-A3B",
    "phi": "Phi-3.5-MoE",
}
# One stable colour per model, reused across every figure.
COLORS: Dict[str, str] = {
    "gptoss": "#1f77b4", "gemma4": "#ff7f0e", "qwen3": "#2ca02c", "phi": "#d62728",
}
MARKERS: Dict[str, str] = {"gptoss": "o", "gemma4": "s", "qwen3": "^", "phi": "D"}

_DEFAULT_RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def apply_rcparams() -> None:
    """Consistent, publication-ish defaults for every figure."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
    })


def parse_args(description: str) -> argparse.Namespace:
    """Standard ``--results`` / ``--out`` CLI shared by all figure scripts."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--results", default=_DEFAULT_RESULTS,
                    help="results dir containing tables/<model>/*.{json,csv}")
    ap.add_argument("--out", default=os.path.join(_DEFAULT_RESULTS, "figures"),
                    help="directory to write the PNG into")
    return ap.parse_args()


def table_path(results: str, model: str, name: str) -> str:
    return os.path.join(results, "tables", model, name)


def load_json(results: str, model: str, name: str) -> dict:
    with open(table_path(results, model, name), encoding="utf-8") as f:
        return json.load(f)


def load_rows(results: str, model: str, name: str) -> List[dict]:
    import csv
    with open(table_path(results, model, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ensure_out(out: str) -> str:
    os.makedirs(out, exist_ok=True)
    return out


def available_models(results: str) -> List[str]:
    """Canonical-order models that actually have a tables/<m> dir on disk."""
    return [m for m in MODELS
            if os.path.isdir(os.path.join(results, "tables", m))]
