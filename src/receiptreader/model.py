"""Learned extractor (LightGBM over candidates and lines) and a rule-based baseline."""
from __future__ import annotations

import re
import warnings

import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz

from .data import Receipt
from .features import (ADDRESS_WORDS, AMOUNT_KEYS, COMPANY_WORDS, DATE_FEATURES, DATE_PATTERNS, LINE_FEATURES,
                       POSTCODE_RE, TOTAL_FEATURES, _amount, clean_company, date_candidates, line_features,
                       total_candidates)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


# ---------------------------------------------------------------------------- matching / scoring
def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.upper()).strip(" .,")


def norm_date(s: str) -> str:
    return re.sub(r"\s", "", s.upper())


def field_match(field: str, pred: str, gold: str) -> bool:
    if not gold:
        return False
    if field == "total":
        try:
            return abs(_amount(pred) - _amount(gold)) < 1e-6
        except ValueError:
            return False
    if field == "date":
        return norm_date(pred) == norm_date(gold)
    return norm_text(pred) == norm_text(gold)


def field_similarity(pred: str, gold: str) -> float:
    return fuzz.ratio(norm_text(pred), norm_text(gold)) / 100.0


# ---------------------------------------------------------------------------- weak line labels
def line_labels(r: Receipt, field: str, thr: int = 90) -> np.ndarray:
    gold = norm_text(r.key.get(field, ""))
    out = np.zeros(len(r.lines), dtype=int)
    if not gold:
        return out
    for i, l in enumerate(r.lines):
        t = norm_text(clean_company(l.text) if field == "company" else l.text)
        if len(t) >= 3 and fuzz.partial_ratio(t, gold) >= thr and len(t) <= len(gold) + 4:
            out[i] = 1
    return out


def oracle(r: Receipt, field: str) -> str:
    """Best answer obtainable by choosing whole OCR lines: tells us how much error is the OCR's, not the model's."""
    lab = line_labels(r, field)
    txt = [clean_company(l.text) if field == "company" else l.text for l, y in zip(r.lines, lab) if y]
    return " ".join(txt)


# ---------------------------------------------------------------------------- model
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def _cand_matrix(cands, names):
    return np.array([[f.get(k, 0.0) for k in names] for _, f in cands], dtype=float).reshape(-1, len(names))


class ReceiptExtractor:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.models: dict[str, lgb.LGBMClassifier] = {}

    def fit(self, receipts: list[Receipt]):
        for field in ("company", "address"):
            X = np.vstack([line_features(r) for r in receipts])
            y = np.concatenate([line_labels(r, field) for r in receipts])
            self.models[field] = lgb.LGBMClassifier(**PARAMS, random_state=self.seed).fit(X, y)
        for field, gen, names in (("date", date_candidates, DATE_FEATURES), ("total", total_candidates, TOTAL_FEATURES)):
            Xs, ys = [], []
            for r in receipts:
                c = gen(r)
                if not c:
                    continue
                Xs.append(_cand_matrix(c, names))
                ys.append([int(field_match(field, s, r.key[field])) for s, _ in c])
            self.models[field] = lgb.LGBMClassifier(**PARAMS, random_state=self.seed).fit(np.vstack(Xs), np.concatenate(ys))
        return self

    def _lines(self, r: Receipt, field: str, grow: float) -> tuple[str, float]:
        if not r.lines:
            return "", 0.0
        p = self.models[field].predict_proba(line_features(r))[:, 1]
        best = int(np.argmax(p))
        lo = hi = best
        while lo - 1 >= 0 and p[lo - 1] >= grow:
            lo -= 1
        while hi + 1 < len(p) and p[hi + 1] >= grow:
            hi += 1
        texts = [r.lines[i].text for i in range(lo, hi + 1)]
        text = " ".join(clean_company(t) for t in texts) if field == "company" else " ".join(texts)
        return text, float(p[best])

    def _cands(self, r, field, gen, names) -> tuple[str, float]:
        c = gen(r)
        if not c:
            return "", 0.0
        p = self.models[field].predict_proba(_cand_matrix(c, names))[:, 1]
        k = int(np.argmax(p))
        return c[k][0], float(p[k])

    def predict(self, r: Receipt, with_confidence: bool = False) -> dict:
        out = {
            "company": self._lines(r, "company", 0.5),
            "date": self._cands(r, "date", date_candidates, DATE_FEATURES),
            "address": self._lines(r, "address", 0.3),
            "total": self._cands(r, "total", total_candidates, TOTAL_FEATURES),
        }
        if with_confidence:
            return {k: {"value": v, "confidence": round(c, 3)} for k, (v, c) in out.items()}
        return {k: v for k, (v, _) in out.items()}


# ---------------------------------------------------------------------------- rule baseline
def rule_baseline(r: Receipt) -> dict:
    """What a quick regex script would do: company = first line with a company word (else first line),
    date = first date-looking string, address = the lines between company and the first postcode,
    total = amount on the last line that says TOTAL (else the largest amount)."""
    lines = [l.text for l in r.lines]
    ci = next((i for i, t in enumerate(lines[:8]) if COMPANY_WORDS.search(t)), 0)
    company = clean_company(lines[ci]) if lines else ""
    date = ""
    for t in lines:
        m = next((m for _, p in DATE_PATTERNS for m in [p.search(t)] if m), None)
        if m:
            date = m.group(0)
            break
    pc = next((i for i, t in enumerate(lines) if POSTCODE_RE.search(t) and i > ci), None)
    if pc is not None:
        start = ci + 1
        while start <= pc and not ADDRESS_WORDS.search(lines[start]) and not POSTCODE_RE.search(lines[start]):
            start += 1
        address = " ".join(lines[start:pc + 1])
    else:
        address = " ".join(lines[ci + 1:ci + 3])
    total = ""
    for t in reversed(lines):
        if AMOUNT_KEYS["total"].search(t) and not AMOUNT_KEYS["sub"].search(t):
            amts = re.findall(r"\d+\.\d{2}", t)
            if amts:
                total = amts[-1]
                break
    if not total:
        amts = [a for t in lines for a in re.findall(r"\d+\.\d{2}", t)]
        total = max(amts, key=_amount) if amts else ""
    return {"company": company, "date": date, "address": address, "total": total}
