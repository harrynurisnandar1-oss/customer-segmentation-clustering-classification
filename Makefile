.PHONY: install train baseline predict test lint

install:
	pip install -r requirements-dev.txt && pip install -e .

train:
	python -m segmentation.pipeline

baseline:
	python -m segmentation.pipeline --baseline

predict:
	python -m segmentation.predict --input data/sample_customers.csv

test:
	pytest

lint:
	ruff check src tests
