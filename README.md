# Receipt Reader: expense auto-fill from receipt OCR

Filing expenses means typing the shop name, date, address and total off every paper receipt. This project reads the OCR text of a receipt and fills those four fields for you, with a confidence score on each, so an expense app can auto-fill the ones it is sure about and ask the user to check the rest.

It is trained and evaluated on the public **ICDAR-2019 SROIE** dataset (626 scanned Malaysian receipts with OCR boxes and gold labels).

## Results (5-fold cross-validation, 626 receipts, exact match after normalising case and spaces)

| Field | Hand-written rules | This model | Fold std | Best possible from OCR lines* |
|---|---|---|---|---|
| Company | 83.6% | **90.7%** | 1.2 | 91.5% |
| Date | 89.0% | **96.3%** | 2.0 | n/a |
| Address | 49.8% | **73.9%** | 2.7 | 76.6% |
| Total | 47.4% | **92.3%** | 2.7 | n/a |
| All four correct on one receipt | 22.7% | **62.8%** | | |

\* Company and address are built from whole OCR lines. The "best possible" column is an oracle that picks exactly the right lines; where the OCR split or misread a line, no line picker can match the gold text. The model is within 1 to 3 points of that ceiling. Address errors are mostly OCR spacing (`TAMAN SRIPUTRA` vs `TAMAN SRI PUTRA`): mean character similarity of predicted addresses is 0.98.

**Auto-fill policy.** Using the model's confidence as a gate:

| Auto-fill when confidence ≥ | Share of fields filled automatically | Accuracy of those fields |
|---|---|---|
| 0.5 | 96.9% | 89.8% |
| 0.7 | 94.6% | 89.9% |
| 0.9 | 90.1% | 90.2% |

So about nine in ten fields need no typing, and the rest are flagged for a quick check.

## How it works

Each field is treated as a ranking problem over candidates rather than as free-text generation:

1. **Parse** the OCR boxes into lines in reading order (`data.py`).
2. **Generate candidates** (`features.py`):
   - Date: every date-like string (numeric, month-name and ISO styles, e.g. `25/12/2018`, `25 DEC 2018`, `2018-12-25`).
   - Total: every money amount on the receipt.
   - Company and address: every line.
3. **Featurise** each candidate: position on the page, its value relative to the largest amount (`frac_of_max`), nearby keywords (`TOTAL`, `ROUNDING`, `CASH`, `CHANGE`, `SDN BHD`, `JALAN`), postcode distance, how often the same value repeats, and so on.
4. **Score** candidates with LightGBM (`model.py`). Company and address grow outward from the best line while neighbouring lines also score above a threshold, because both often span 2 to 4 lines.
5. **Weak labels.** SROIE only gives the final text of each field, not which line it came from, so line labels are made by fuzzy matching (rapidfuzz `partial_ratio ≥ 90`) against the gold text.

The most useful features, by LightGBM split count:
- Total: `frac_of_max` (the total is usually the largest amount but not always, because of cash given and change), then the amount's size and position.
- Date: vertical position on the receipt and the line index (the transaction date is near the top; dates near the bottom are often expiry or return-policy dates).

## Run it

```bash
make install
make train     # clones SROIE boxes + keys from GitHub, runs 5-fold CV, saves artifacts/receipt_reader.pkl (~7 min on CPU)
make test      # 5 tests, use a small synthetic set so they run without the dataset
make serve     # http://localhost:8005/docs
```

```bash
curl -X POST localhost:8005/extract -H 'content-type: application/json' -d '{
  "lines": [
    {"text": "KEDAI MAJU SDN BHD (123456-X)", "box": [10, 20, 300, 35]},
    {"text": "DATE: 25/12/2018 12:30", "box": [10, 60, 300, 75]},
    {"text": "TOTAL: 18.70", "box": [10, 200, 300, 215]}
  ]}'
# returns {"company": {"value": ..., "confidence": ...}, "date": {...}, "address": {...}, "total": {...}}
```

`POST /extract-image` also works if `pytesseract`, `pillow` and the Tesseract binary are installed; it runs OCR first, then the same model.

## Layout

| Path | What it does |
|---|---|
| `src/receiptreader/data.py` | Downloads SROIE (sparse git clone), parses OCR boxes into lines |
| `src/receiptreader/features.py` | Candidate generation and features for each field |
| `src/receiptreader/model.py` | Weak labels, rule baseline, LightGBM extractor, confidence, oracle ceiling |
| `src/receiptreader/experiment.py` | 5-fold CV of rules vs model, auto-fill policy table, error file |
| `src/receiptreader/api.py` | FastAPI service: `/extract`, `/extract-image`, `/health` |
| `results/metrics.json` | All numbers above |
| `results/errors_cv.csv` | Every field the model got wrong, with its confidence, for error analysis |
| `tests/` | Parsing, amounts, candidates, weak labels, fit/predict, API |

## Limitations

- **Malaysian receipts only.** Keywords such as `SDN BHD` and `JALAN`, the RM currency and the date formats come from this data. Indian receipts (GSTIN, ₹, different layouts) would need new keywords and some labelled examples.
- **OCR input, not images.** The model starts from OCR text and boxes. Its accuracy on new photos depends on the OCR engine used.
- **Evaluated with cross-validation on SROIE's 626 training receipts.** It is not a score on the official SROIE test set, so it is not directly comparable with the leaderboard.
- **Exact-match scoring is strict.** One wrong digit in a total (60.31 vs 60.30 after rounding) counts as a miss, which is the right standard for money.

## Next steps

- Add a layout-aware transformer (LayoutLMv3) as a stronger baseline and compare cost vs accuracy.
- Add GSTIN, ₹ and Indian date formats, and test on a small set of Indian receipts.
- Use the confidence scores to route only low-confidence receipts to a human (active learning).

## License

MIT for the code. SROIE data belongs to its authors and is downloaded at run time, not stored in this repo.
