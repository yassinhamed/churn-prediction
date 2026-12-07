FROM python:3.11-slim
WORKDIR /app
# requirements.txt d'abord : Docker réutilise le cache tant que ce fichier ne change

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Code de l'API, modèle et description des variables
COPY api.py .
COPY model.joblib expected_columns.joblib best_run.json feature_schema.json ./
# Version fournie au build (--build-arg) et lue par l'API
ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]