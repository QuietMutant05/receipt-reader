import pickle

import pytest
from fastapi.testclient import TestClient

from receiptreader.data import make_receipt, parse_lines
from receiptreader.features import _amount, clean_company, date_candidates, total_candidates
from receiptreader.model import ReceiptExtractor, field_match, line_labels, oracle, rule_baseline


def receipt(company, addr, date, items, total, rid="r", cash=None):
    rows, y = [], 20
    for t in [company + " (123456-X)", *addr, "TEL: 03-12345678", "GST ID: 000123456789", "TAX INVOICE", f"DATE: {date} 12:30:01"]:
        rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},{t}"); y += 20
    for name, price in items:
        rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},{name} 1 X {price}"); y += 20
    rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},SUB TOTAL {total}"); y += 20
    rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},TOTAL: {total}"); y += 20
    rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},CASH {cash or '100.00'}"); y += 20
    rows.append(f"10,{y},300,{y},300,{y + 15},10,{y + 15},THANK YOU")
    return make_receipt(rid, rows, {"company": company, "date": date, "address": " ".join(addr), "total": total})


@pytest.fixture(scope="module")
def receipts():
    out = []
    for i in range(40):
        out.append(receipt(f"KEDAI MAJU {i} SDN BHD", [f"NO {i}, JALAN BESAR {i},", f"{40000 + i} SHAH ALAM, SELANGOR."],
                           f"{(i % 28) + 1:02d}/0{(i % 9) + 1}/2018", [("BREAD", f"{i + 2}.50"), ("MILK", "3.20")],
                           f"{i + 5}.70", rid=str(i)))
    return out


def test_parse_lines_keeps_commas_in_text():
    ls = parse_lines(["1,2,30,2,30,10,1,10,NO 53, JALAN SAGU 18,"])
    assert ls[0].text == "NO 53, JALAN SAGU 18,"


def test_amounts_and_matching():
    assert _amount("RM 1,234.50") == 1234.5 and _amount("$8.20") == 8.2
    assert field_match("total", "8.20", "$8.20")
    assert field_match("date", "25/12/2018", "25/12/ 2018")
    assert field_match("company", "abc sdn bhd", "ABC SDN BHD.")
    assert clean_company("AEON CO. (M) BHD (126926-H)") == "AEON CO. (M) BHD"


def test_candidates(receipts):
    r = receipts[3]
    assert any(field_match("date", s, r.key["date"]) for s, _ in date_candidates(r))
    assert any(field_match("total", s, r.key["total"]) for s, _ in total_candidates(r))
    assert line_labels(r, "company")[0] == 1
    assert field_match("address", oracle(r, "address"), r.key["address"])


def test_rules_and_model(receipts):
    m = ReceiptExtractor().fit(receipts[:30])
    for r in receipts[30:]:
        p = m.predict(r)
        assert field_match("total", p["total"], r.key["total"])
        assert field_match("date", p["date"], r.key["date"])
        assert field_match("company", p["company"], r.key["company"])
    assert set(rule_baseline(receipts[0])) == {"company", "date", "address", "total"}


def test_api(receipts, tmp_path, monkeypatch):
    m = ReceiptExtractor().fit(receipts)
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps(m))
    import receiptreader.api as api
    monkeypatch.setattr(api, "ARTIFACT", path)
    api.get_model.cache_clear()
    c = TestClient(api.app)
    r = receipts[5]
    body = {"lines": [{"text": l.text, "box": [l.x0, l.y0, l.x1, l.y1]} for l in r.lines]}
    out = c.post("/extract", json=body).json()
    assert field_match("total", out["total"]["value"], r.key["total"]) and 0 <= out["total"]["confidence"] <= 1
    assert c.post("/extract", json={"lines": []}).status_code == 422
