.PHONY: install test train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
train:           ## download SROIE boxes + keys, 5-fold CV of rules vs model, save the final model (~7 min)
	PYTHONPATH=src python scripts/train.py --config configs/default.yaml --out results --artifacts artifacts
serve:           ## POST /extract at http://localhost:8005
	uvicorn receiptreader.api:app --app-dir src --port 8005
