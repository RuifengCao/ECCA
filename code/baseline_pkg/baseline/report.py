"""report.py — write joint_baseline_results.json and the markdown report."""
from __future__ import annotations

import json
import os
from typing import Dict, List


def write_reports(out_dir: str, model_key: str, payload: Dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "joint_baseline_results.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    j = payload["joint"]
    fq = payload["freq_reproduction"]
    g = payload["gates"]
    lines = [
        f"# Joint lexical baseline (E8-B, post-hoc; protocol frozen 2026-07-16) — {model_key}",
        "",
        f"n = {j['n_joined']} words in {j['n_pairs']} pairs; "
        f"features: {', '.join(payload['params']['features'])}",
        "",
        "| predictor | AUC | ΔAUC (attention − predictor) [95% CI] |",
        "|---|---|---|",
        (f"| attention (E8) | {j['auc_attention']:.3f} | — |"),
        (f"| **joint lexical (OOF)** | **{j['auc_freq_same_words']:.3f}** | "
         f"**{j['delta_auc']:+.3f} [{j['ci_lo']:+.3f}, {j['ci_hi']:+.3f}]** "
         f"{'sig' if j['significant'] else 'n.s.'} |"),
        (f"| frequency alone (D6 repro) | {fq['auc_freq_same_words']:.3f} | "
         f"{fq['delta_auc']:+.3f} [{fq['ci_lo']:+.3f}, {fq['ci_hi']:+.3f}] |"),
        "",
        "Gates: attention-AUC vs downstream.json: "
        f"**{g.get('gate1_status', g['attention_auc_matches'])}**; "
        f"D6 frequency ΔAUC (source: {g.get('d6_source', '?')}): "
        f"**{g.get('gate2_status', g['d6_reproduced'])}**.",
        ""
        + ("dead feature column(s) on this population (kept for protocol "
           f"fidelity): {', '.join(payload['constant_features'])}\n"
           if payload.get("constant_features") else ""),
        "Single-feature AUCs (oriented):",
    ]
    for name, d in payload["single_feature_aucs"].items():
        lines.append(f"- {name}: {d['auc_oriented']:.3f}")
    lines += ["", "Standardized coefficients (full-data refit, reporting only):"]
    for c in payload["coefficients"]:
        lines.append(f"- {c['feature']}: {c['coef_std']:+.3f}")
    lines.append("")
    with open(os.path.join(out_dir, "joint_baseline_report.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))
    return jpath
