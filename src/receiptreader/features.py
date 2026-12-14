"""Candidate generation and features for each field."""
from __future__ import annotations

import re

import numpy as np

from .data import Receipt

MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC"
DATE_PATTERNS = [
    ("dmy_sep", re.compile(r"(?<!\d)\d{1,2}\s?[/.\-]\s?\d{1,2}\s?[/.\-]\s?\d{2,4}(?!\d)")),
    ("ymd", re.compile(r"(?<!\d)(?:19|20)\d{2}[/.\-]\d{1,2}[/.\-]\d{1,2}(?!\d)")),
    ("d_mon_y", re.compile(rf"(?<!\d)\d{{1,2}}[\s\-/]?(?:{MONTHS})[A-Z]*[\s\-/,]*\d{{2,4}}(?!\d)", re.I)),
    ("mon_d_y", re.compile(rf"\b(?:{MONTHS})[A-Z]*\s+\d{{1,2}},?\s+\d{{4}}(?!\d)", re.I)),
]
AMOUNT_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})*(?:\.\d{2})(?![\d])|(?<![\d.,])\d{1,6}\.\d{2}(?![\d])")

COMPANY_WORDS = re.compile(r"\b(SDN|BHD|BHD\.|ENTERPRISE|ENTERPRISES|TRADING|RESTAURANT|RESTORAN|CO\.|COMPANY|STORE|STORES|MART|"
                           r"SHOP|HARDWARE|BAKERY|CAFE|KEDAI|PERNIAGAAN|SYARIKAT|MARKETING|INDUSTRIES|SUPERMARKET|PHARMACY|"
                           r"STATIONERY|BOOK|HOLDINGS|PLT|LTD|BERHAD|GIFT|ELECTRICAL|FOOD|KITCHEN)\b", re.I)
ADDRESS_WORDS = re.compile(r"\b(JALAN|JLN|NO\.?|LOT|TAMAN|TMN|BANDAR|KAWASAN|PERSIARAN|LORONG|BLOK|BLOCK|FLOOR|FLR|LEVEL|"
                           r"KUALA|LUMPUR|SELANGOR|JOHOR|BAHRU|SHAH|ALAM|PETALING|JAYA|PUCHONG|KLANG|CHERAS|KAJANG|"
                           r"SETAPAK|AMPANG|SUBANG|SEKSYEN|PENANG|MELAKA|PERAK|PAHANG|SABAH|SARAWAK|MALAYSIA|"
                           r"BATU|KM|INDUSTRIAL|PARK|PLAZA|MALL|CENTRE|CENTER|SQUARE|GARDEN|UTAMA|MUTIARA|DAMANSARA)\b", re.I)
POSTCODE_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")
REGNO_RE = re.compile(r"\(?\s*(?:CO\.?\s*(?:REG\.?)?\s*(?:NO\.?)?\s*[:.]?\s*)?\d{3,8}\s?-?\s?[A-Z]\s*\)?")
PHONE_RE = re.compile(r"\b(TEL|FAX|PHONE|H/P|HP|MOBILE)\b|\d{2,3}-\d{6,8}", re.I)
GST_RE = re.compile(r"\bGST\b|\bSST\b|\bTAX\b|\bINVOICE\b|\bRECEIPT\b|\bCASHIER\b", re.I)
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")

AMOUNT_KEYS = {
    "total": r"\bTOTAL\b", "grand": r"\bGRAND\b", "net": r"\bNETT?\b", "amount": r"\bAMOUNT|\bAMT\b",
    "due": r"\bDUE\b|\bPAYABLE\b", "round": r"\bROUND", "sub": r"\bSUB[\s\-]?TOTAL", "gst": r"\bGST\b|\bTAX\b|\bSST\b|\bSR\b",
    "cash": r"\bCASH\b|\bTENDER|\bPAID\b|\bVISA\b|\bMASTER|\bCARD\b", "change": r"\bCHANGE\b|\bBALANCE\b",
    "qty": r"\bQTY\b|\bQUANTITY\b|\bITEMS?\b", "disc": r"\bDISC|\bDISCOUNT", "incl": r"\bINCL|\bINCLUSIVE",
    "excl": r"\bEXCL|\bEXCLUDING|\bBEFORE\b", "rm": r"\bRM\b|\bMYR\b|\$",
}
AMOUNT_KEYS = {k: re.compile(v, re.I) for k, v in AMOUNT_KEYS.items()}


def clean_company(text: str) -> str:
    return re.sub(r"\s+", " ", REGNO_RE.sub(" ", text)).strip(" ,.-")


# ---------------------------------------------------------------------------- line features (company / address)
LINE_FEATURES = ["idx", "idx_rel", "y_rel", "x_rel", "w_rel", "n_chars", "upper", "digits", "commas", "company_kw",
                 "address_kw", "postcode", "phone", "gst", "regno", "has_date", "has_amount", "first_postcode_dist",
                 "prev_company_kw", "next_company_kw", "prev_address_kw", "next_address_kw", "next_postcode",
                 "prev_regno", "next_regno", "next_phone", "before_first_phone", "before_first_gst"]


def _flags(t: str) -> dict:
    letters = [c for c in t if c.isalpha()]
    return {
        "n_chars": len(t), "upper": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "digits": sum(c.isdigit() for c in t) / max(len(t), 1), "commas": t.count(","),
        "company_kw": len(COMPANY_WORDS.findall(t)), "address_kw": len(ADDRESS_WORDS.findall(t)),
        "postcode": float(bool(POSTCODE_RE.search(t))), "phone": float(bool(PHONE_RE.search(t))),
        "gst": float(bool(GST_RE.search(t))), "regno": float(bool(re.search(r"\d{3,8}\s?-\s?[A-Z]\b", t))),
        "has_date": float(any(p.search(t) for _, p in DATE_PATTERNS)), "has_amount": float(bool(AMOUNT_RE.search(t))),
    }


def line_features(r: Receipt) -> np.ndarray:
    n = len(r.lines)
    fl = [_flags(l.text) for l in r.lines]
    first_pc = next((i for i, f in enumerate(fl) if f["postcode"]), n)
    first_phone = next((i for i, f in enumerate(fl) if f["phone"]), n)
    first_gst = next((i for i, f in enumerate(fl) if f["gst"]), n)
    rows = []
    for i, (l, f) in enumerate(zip(r.lines, fl)):
        prev = fl[i - 1] if i > 0 else {}
        nxt = fl[i + 1] if i + 1 < n else {}
        row = {"idx": min(i, 40), "idx_rel": i / max(n, 1), "y_rel": l.yc / r.height, "x_rel": l.x0 / r.width,
               "w_rel": (l.x1 - l.x0) / r.width, **f, "first_postcode_dist": max(min(i - first_pc, 10), -10),
               "prev_company_kw": prev.get("company_kw", -1), "next_company_kw": nxt.get("company_kw", -1),
               "prev_address_kw": prev.get("address_kw", -1), "next_address_kw": nxt.get("address_kw", -1),
               "next_postcode": nxt.get("postcode", -1), "prev_regno": prev.get("regno", -1),
               "next_regno": nxt.get("regno", -1), "next_phone": nxt.get("phone", -1),
               "before_first_phone": float(i < first_phone), "before_first_gst": float(i < first_gst)}
        rows.append([row[k] for k in LINE_FEATURES])
    return np.array(rows, dtype=float).reshape(-1, len(LINE_FEATURES))


# ---------------------------------------------------------------------------- date candidates
DATE_FEATURES = ["fmt", "y_rel", "idx_rel", "kw_date", "has_time", "nth", "count_same", "year4", "plausible", "n_cands"]


def date_candidates(r: Receipt) -> list[tuple[str, dict]]:
    found = []
    for i, l in enumerate(r.lines):
        for fi, (_, pat) in enumerate(DATE_PATTERNS):
            for m in pat.finditer(l.text):
                s = m.group(0).strip()
                if fi == 0 and _looks_like_amount_or_phone(s, l.text):
                    continue
                yr = re.findall(r"\d{4}|\d{2}$", s)
                y4 = bool(re.search(r"(19|20)\d{2}", s))
                plaus = _plausible(s, fi)
                found.append((s, {"fmt": fi, "y_rel": l.yc / r.height, "idx_rel": i / max(len(r.lines), 1),
                                  "kw_date": float(bool(re.search(r"DATE|TARIKH|DT\b", l.text, re.I))),
                                  "has_time": float(bool(TIME_RE.search(l.text))), "year4": float(y4),
                                  "plausible": float(plaus), "_yr": yr}))
    norm = [re.sub(r"\s", "", s) for s, _ in found]
    for k, (s, f) in enumerate(found):
        f["nth"] = min(k, 5)
        f["count_same"] = norm.count(norm[k])
        f["n_cands"] = len(found)
        f.pop("_yr", None)
    return found


def _looks_like_amount_or_phone(s: str, line: str) -> bool:
    return bool(re.search(r"\d{3,}-\d{4,}", line) and s in line and "-" in s and len(re.sub(r"\D", "", s)) > 8)


def _plausible(s: str, fmt: int) -> bool:
    nums = [int(x) for x in re.findall(r"\d+", s)]
    if fmt == 0 and len(nums) == 3:
        d, m, y = nums
        return 1 <= d <= 31 and 1 <= m <= 12
    if fmt == 1 and len(nums) == 3:
        y, m, d = nums
        return 1 <= d <= 31 and 1 <= m <= 12
    return True


# ---------------------------------------------------------------------------- total candidates
TOTAL_FEATURES = ["value_log", "rank_desc", "frac_of_max", "is_max", "count_same", "y_rel", "x_rel", "idx_rel",
                  "after_last_total_kw", "n_cands"] + [f"kw_{k}" for k in AMOUNT_KEYS] + [f"prevkw_{k}" for k in AMOUNT_KEYS] + \
                 ["rightmost", "line_has_letters", "gst_rate_line", "next_is_cash_ge"]


def _amount(s: str) -> float:
    """'1,234.50', 'RM 9.00', '$8.20' -> float. Raises ValueError if no number."""
    return float(re.sub(r"[^\d.]", "", s.replace(",", "")))


def total_candidates(r: Receipt) -> list[tuple[str, dict]]:
    raw = []
    for i, l in enumerate(r.lines):
        for m in AMOUNT_RE.finditer(l.text):
            raw.append((m.group(0), i, l, m.start()))
    if not raw:
        return []
    vals = [_amount(s) for s, *_ in raw]
    vmax = max(vals) or 1.0
    order = sorted(set(vals), reverse=True)
    last_total_kw = max((i for i, l in enumerate(r.lines) if AMOUNT_KEYS["total"].search(l.text)), default=-1)
    out = []
    for k, ((s, i, l, pos), v) in enumerate(zip(raw, vals)):
        prev = r.lines[i - 1].text if i > 0 else ""
        f = {"value_log": np.log1p(v), "rank_desc": min(order.index(v), 20), "frac_of_max": v / vmax,
             "is_max": float(v == vmax), "count_same": vals.count(v), "y_rel": l.yc / r.height,
             "x_rel": l.x0 / r.width, "idx_rel": i / max(len(r.lines), 1),
             "after_last_total_kw": float(i >= last_total_kw >= 0), "n_cands": len(raw)}
        for kk, pat in AMOUNT_KEYS.items():
            f[f"kw_{kk}"] = float(bool(pat.search(l.text)))
            f[f"prevkw_{kk}"] = float(bool(pat.search(prev)))
        f["rightmost"] = float(pos + len(s) >= len(l.text.rstrip()) - 2)
        f["line_has_letters"] = float(bool(re.search(r"[A-Za-z]{3,}", l.text)))
        f["gst_rate_line"] = float(bool(re.search(r"\d+\s?%", l.text)))
        nxt = [vals[j] for j in range(k + 1, min(k + 4, len(vals)))]
        f["next_is_cash_ge"] = float(any(n >= v for n in nxt) and any(AMOUNT_KEYS["cash"].search(raw[j][2].text) for j in range(k + 1, min(k + 4, len(raw)))))
        out.append((s, f))
    return out
