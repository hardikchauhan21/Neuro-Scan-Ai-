.PHONY: install web serve test lint evaluate
install:
	pip install -r requirements-dev.txt && cd frontend && npm ci
web:
	cd frontend && npm run build
serve: web
	uvicorn api:app --port 5001
test:
	pytest -q
lint:
	ruff check . && cd frontend && npm run lint
evaluate:  # needs merged_dataset/ and the original Datasets/ with masks
	python scripts/fit_guard.py && python scripts/evaluate_external.py --out reports/external.json
	python scripts/compare_versions.py && python evaluate.py
	python scripts/evaluate_gradcam.py && python scripts/evaluate_erasure.py
	python scripts/evaluate_outline.py
