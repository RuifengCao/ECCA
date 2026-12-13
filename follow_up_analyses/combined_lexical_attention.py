#!/usr/bin/env python3
"""Follow-up analysis (Table 6): AUC gain from adding the word-level attention read-out f(u)
to the frozen E8-B joint lexical model (same 19 features, LogisticRegression(C=1, lbfgs, max_iter=1000)
after StandardScaler, 5-fold GroupKFold by pair_id on rows sorted by (pair_id, src_word_id)).
Variants: lexical only; + raw f(u); + log f(u). Paired pair-cluster bootstrap of the AUC gain (n=400, seed 42).
Usage: python3 combined_lexical_attention.py <baseline_run_outputs dir> <out.json>"""
import csv, json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["neg_log_freq", "char_len", "n_subwords", "rel_pos", "sent_len", "is_function",
         "pos_n", "pos_v", "pos_a", "pos_d", "pos_p", "pos_r", "pos_m", "pos_q", "pos_c", "pos_u", "pos_t",
         "pos_f", "pos_OTHER"]


def oof(X, y, g):
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        p = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))])
        p.fit(X[tr], y[tr]); s[te] = p.predict_proba(X[te])[:, 1]
    return s


def boot_delta(a, b, y, g, n=400, seed=42):
    uniq = np.unique(g); idx_of = {p: np.where(g == p)[0] for p in uniq}
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        idx = np.concatenate([idx_of[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main(root, out):
    res = {}
    for m in ["gptoss", "gemma4", "qwen3", "phi"]:
        rows = list(csv.DictReader(open(f"{root}/{m}/lexical_features.csv")))
        rows.sort(key=lambda r: (int(r["pair_id"]), int(r["src_word_id"])))
        y = np.array([int(r["label"]) for r in rows]); g = np.array([int(r["pair_id"]) for r in rows])
        X = np.array([[float(r[f]) for f in FEATS] for r in rows])
        f = np.array([float(r["attention_feat"]) for r in rows])
        released = np.array([float(r["joint_oof_score"]) for r in rows])
        lex = oof(X, y, g)
        raw = oof(np.column_stack([X, f]), y, g)
        eps = 0.0 if f.min() > 0 else 1e-9
        lg = oof(np.column_stack([X, np.log(f + eps)]), y, g)
        a_lex = roc_auc_score(y, lex)
        r = dict(n_words=len(y), n_pairs=int(len(np.unique(g))), f_min=float(f.min()), log_eps=eps,
                 auc_readout_alone=roc_auc_score(y, f), auc_lex=a_lex,
                 auc_lex_released_oof=roc_auc_score(y, released),
                 max_abs_diff_vs_released_oof=float(np.max(np.abs(lex - released))),
                 auc_lex_plus_raw=roc_auc_score(y, raw), auc_lex_plus_log=roc_auc_score(y, lg))
        r["gain_raw"] = r["auc_lex_plus_raw"] - a_lex; r["gain_raw_ci"] = boot_delta(raw, lex, y, g)
        r["gain_log"] = r["auc_lex_plus_log"] - a_lex; r["gain_log_ci"] = boot_delta(lg, lex, y, g)
        res[m] = r
        print(m, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
