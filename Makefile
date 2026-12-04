.PHONY: install data train test lint api app docker

install:
	pip install -r requirements-dev.txt && pip install -e .

data:
	python -m churn.data

train:
	python -m churn.train

test:
	pytest

lint:
	ruff check .

api:
	uvicorn api.main:app --reload

app:
	streamlit run app/streamlit_app.py

docker:
	docker compose up --build
