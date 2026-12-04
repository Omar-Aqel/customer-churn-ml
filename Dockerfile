FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit
COPY models ./models
COPY reports ./reports
COPY docs/images ./docs/images
COPY data/sample ./data/sample

ENV CHURN_ROOT=/app
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
