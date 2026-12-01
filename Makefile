.PHONY: install data models train evaluate cv benchmark uncertainty decisions augmentation drift drift-harm ncmapss-data ncmapss test lint serve docker space space-docker

install:
	pip install -e ".[dev,benchmark,ncmapss]"

data:
	python scripts/download_data.py

models: data
	python -m rul.serve --subsets FD001 FD002 FD003 FD004

train: data
	python -m rul.train --subset FD001
	python -m rul.train --subset FD003
	python scripts/quality_gate.py --subset FD001 --models baseline cnn
	python scripts/quality_gate.py --subset FD003 --models baseline cnn
	$(MAKE) evaluate

evaluate:
	python scripts/evaluate_predictions.py --subset FD001
	python scripts/evaluate_predictions.py --subset FD003

cv: data
	python scripts/cv_study.py --threads 4
	for s in 1 2; do python scripts/cv_study.py --threads 4 --subsets FD002 FD003 FD004 	    --configs default selected --seed $$s --no-oof --out-dir reports/cv/seed$$s; done

benchmark: data
	python scripts/benchmark.py --threads 4

uncertainty: data
	python scripts/uncertainty_study.py

decisions: data
	python scripts/decision_study.py

augmentation: data
	python scripts/augmentation_study.py --threads 4

drift:
	python scripts/drift_study.py

drift-harm: data
	python scripts/drift_harm_study.py --threads 4

ncmapss-data:
	python scripts/download_ncmapss.py

ncmapss:
	python scripts/ncmapss_study.py --threads 2

test:
	pytest -q

lint:
	ruff check .

serve:
	RUL_MODEL_DIR=models/FD001 uvicorn rul.api:app --reload --port 8000

docker:
	docker build -t turbofan-rul .
	docker run --rm -p 8000:8000 turbofan-rul

space:
	python scripts/deploy_space.py --static --space $(SPACE)

space-docker:
	python scripts/deploy_space.py --space $(SPACE)
