.PHONY: train train-final batch-score api test docker-build docker-train docker-api

train:
	python scripts/train_best_model.py

train-final:
	python scripts/train_final_lightgbm.py

batch-score:
	python scripts/batch_predict.py --input data/processed/nyc311_model/holdout_untouched.csv --output reports/nyc311/models/holdout_batch_scored.csv

api:
	uvicorn app.api:app --host 0.0.0.0 --port 8000

test:
	pytest tests

docker-build:
	docker compose build train-model

docker-train:
	docker compose run --rm train-model

docker-api:
	docker compose up api
