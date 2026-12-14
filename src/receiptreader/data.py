"""ICDAR-2019 SROIE (Scanned Receipts OCR and Information Extraction), task 3 training set.

626 scanned Malaysian shop receipts. For each one: OCR lines with their boxes
(x1,y1,...,x4,y4,text) and the four key fields a human typed in from the image.
We use the public mirror of the competition files on GitHub (boxes and keys only, no images).
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

REPO = "https://github.com/zzzDavid/ICDAR-2019-SROIE.git"
FIELDS = ("company", "date", "address", "total")


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Receipt:
    rid: str
    lines: list[Line]
    key: dict = field(default_factory=dict)
    width: float = 1.0
    height: float = 1.0


def parse_lines(rows: list[str]) -> list[Line]:
    out = []
    for r in rows:
        parts = r.rstrip("\n").split(",", 8)
        if len(parts) < 9 or not parts[8].strip():
            continue
        xs, ys = list(map(float, parts[0:8:2])), list(map(float, parts[1:8:2]))
        out.append(Line(re.sub(r"\s+", " ", parts[8]).strip(), min(xs), min(ys), max(xs), max(ys)))
    # reading order: top to bottom, then left to right
    out.sort(key=lambda l: (round(l.yc / 8), l.x0))
    return out


def make_receipt(rid: str, rows: list[str], key: dict | None = None) -> Receipt:
    lines = parse_lines(rows)
    w = max((l.x1 for l in lines), default=1.0)
    h = max((l.y1 for l in lines), default=1.0)
    return Receipt(rid, lines, key or {}, w, h)


def ensure_data(root: Path):
    if (root / "key").exists():
        return
    tmp = root.parent / "_sroie_clone"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "data/box", "data/key"], check=True)
    root.mkdir(parents=True, exist_ok=True)
    (tmp / "data" / "box").rename(root / "box")
    (tmp / "data" / "key").rename(root / "key")


def load(root: str | Path = "data/raw", download: bool = True) -> list[Receipt]:
    root = Path(root)
    if download:
        ensure_data(root)
    out = []
    for kp in sorted((root / "key").glob("*.json")):
        bp = root / "box" / f"{kp.stem}.csv"
        if not bp.exists():
            continue
        key = json.loads(kp.read_text(encoding="utf-8", errors="replace"))
        rows = bp.read_text(encoding="utf-8", errors="replace").splitlines()
        out.append(make_receipt(kp.stem, rows, {k: str(key.get(k, "")).strip() for k in FIELDS}))
    return out
