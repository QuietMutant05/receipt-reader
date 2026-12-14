"""FastAPI service. POST OCR lines (or a receipt image, if Tesseract is installed) and get expense fields back."""
from __future__ import annotations

import io
import os
import pickle
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .data import Line, Receipt

ARTIFACT = Path(os.environ.get("RECEIPT_READER_MODEL", "artifacts/receipt_reader.pkl"))
app = FastAPI(title="Receipt Reader", version="0.1.0")


class OcrLine(BaseModel):
    text: str
    box: list[float] = Field(min_length=4, max_length=4, description="x0, y0, x1, y1 in pixels")


class ExtractRequest(BaseModel):
    lines: list[OcrLine] = Field(min_length=1, max_length=500)


@lru_cache(maxsize=1)
def get_model():
    if not ARTIFACT.exists():
        raise HTTPException(503, "Model not trained yet. Run `make train` first.")
    with open(ARTIFACT, "rb") as f:
        return pickle.load(f)


def _to_receipt(lines: list[Line]) -> Receipt:
    lines = sorted(lines, key=lambda l: (round(l.yc / 8), l.x0))
    return Receipt("upload", lines, {}, max(l.x1 for l in lines), max(l.y1 for l in lines))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ARTIFACT.exists()}


@app.post("/extract")
def extract(req: ExtractRequest):
    r = _to_receipt([Line(l.text, *l.box) for l in req.lines])
    return get_model().predict(r, with_confidence=True)


@app.post("/extract-image")
async def extract_image(file: UploadFile = File(...)):
    """Optional: OCR the image with Tesseract first. Needs `pip install pytesseract pillow` and the tesseract binary."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise HTTPException(501, "Image upload needs pytesseract and pillow installed.")
    img = Image.open(io.BytesIO(await file.read()))
    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    rows: dict = {}
    for i, w in enumerate(d["text"]):
        if not w.strip():
            continue
        k = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        x, y, w_, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        t, x0, y0, x1, y1 = rows.get(k, ("", x, y, x + w_, y + h))
        rows[k] = ((t + " " + w).strip(), min(x0, x), min(y0, y), max(x1, x + w_), max(y1, y + h))
    if not rows:
        raise HTTPException(422, "No text found in the image.")
    return get_model().predict(_to_receipt([Line(*v) for v in rows.values()]), with_confidence=True)
