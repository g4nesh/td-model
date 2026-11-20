ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

WORKDIR /workspace/td-model
ARG PROJECT_EXTRAS=ingest,test,train,sync
COPY pyproject.toml README.md ./
COPY tdmodel ./tdmodel
RUN python -m pip install --no-cache-dir ".[${PROJECT_EXTRAS}]"
COPY . .
CMD ["python", "-m", "pytest"]
