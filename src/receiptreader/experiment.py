"""5-fold cross-validation over receipts: rules vs learned extractor, per field, plus the OCR ceiling."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .data import FIELDS, load
from .model import ReceiptExtractor, field_match, field_similarity, oracle, rule_baseline


def run(cfg: dict, out: Path, artifacts: Path) -> dict:
    t0 = time.time()
    R = load(cfg.get("data_root", "data/raw"))
    rows = []
    for k, (a, b) in enumerate(KFold(cfg.get("folds", 5), shuffle=True, random_state=cfg.get("seed", 0)).split(R)):
        m = ReceiptExtractor(seed=k).fit([R[i] for i in a])
        for i in b:
            r = R[i]
            pred = m.predict(r, with_confidence=True)
            rule = rule_baseline(r)
            for f in FIELDS:
                if not r.key[f]:
                    continue
                rows.append({"fold": k, "receipt": r.rid, "field": f, "gold": r.key[f],
                             "model": pred[f]["value"], "confidence": pred[f]["confidence"], "rules": rule[f],
                             "model_ok": field_match(f, pred[f]["value"], r.key[f]),
                             "rules_ok": field_match(f, rule[f], r.key[f]),
                             "model_similarity": field_similarity(pred[f]["value"], r.key[f]),
                             "oracle_ok": field_match(f, oracle(r, f), r.key[f]) if f in ("company", "address") else None})
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions_cv.csv", index=False)

    per_field = {}
    for f in FIELDS:
        d = df[df.field == f]
        per_field[f] = {"receipts": int(len(d)), "rules_exact": round(d.rules_ok.mean(), 4),
                        "model_exact": round(d.model_ok.mean(), 4),
                        "model_exact_fold_std": round(d.groupby("fold").model_ok.mean().std(), 4),
                        "model_similarity_mean": round(d.model_similarity.mean(), 4)}
        if f in ("company", "address"):
            per_field[f]["ocr_line_ceiling"] = round(d.oracle_ok.astype(float).mean(), 4)
    wide = df.pivot_table(index="receipt", columns="field", values="model_ok", aggfunc="first")
    wide_r = df.pivot_table(index="receipt", columns="field", values="rules_ok", aggfunc="first")

    # auto-fill policy: fill a field only when confident, ask the user otherwise
    policy = []
    for t in cfg.get("confidence_levels", [0.5, 0.7, 0.9]):
        d = df[df.confidence >= t]
        policy.append({"confidence_at_least": t, "fields_auto_filled": round(len(d) / len(df), 4),
                       "accuracy_of_auto_filled": round(d.model_ok.mean(), 4) if len(d) else None})

    errors = df[~df.model_ok][["receipt", "field", "gold", "model", "confidence"]]
    errors.to_csv(out / "errors_cv.csv", index=False)

    summary = {"data": {"receipts": len(R), "folds": cfg.get("folds", 5)}, "per_field": per_field,
               "all_four_fields_correct": {"rules": round(wide_r.all(axis=1).mean(), 4), "model": round(wide.all(axis=1).mean(), 4)},
               "auto_fill_policy": policy}

    final = ReceiptExtractor(seed=0).fit(R)
    imp = {f: dict(sorted(zip(_names(f), map(int, final.models[f].feature_importances_)), key=lambda x: -x[1])[:8])
           for f in FIELDS}
    summary["top_features"] = imp
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    artifacts.mkdir(parents=True, exist_ok=True)
    with open(artifacts / "receipt_reader.pkl", "wb") as fh:
        pickle.dump(final, fh)
    return summary


def _names(field):
    from .features import DATE_FEATURES, LINE_FEATURES, TOTAL_FEATURES
    return {"company": LINE_FEATURES, "address": LINE_FEATURES, "date": DATE_FEATURES, "total": TOTAL_FEATURES}[field]
