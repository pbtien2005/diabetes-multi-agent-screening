FROM python:3.13-slim@sha256:09a17cad02668ae61ece136b4fd36ac3849e14f670ebedb637ea3e15580525bc
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-ml.txt requirements-comparison.txt requirements-app.txt ./
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-app.txt
COPY src src
COPY app app
COPY .streamlit .streamlit
COPY examples examples
COPY experiments experiments
COPY models/clinical12 models/clinical12
COPY models/screening19 models/screening19
COPY knowledge knowledge
COPY reports/clinical12_bootstrap/validation.json reports/clinical12_bootstrap/validation.json
COPY reports/clinical12_nested_v1/ reports/clinical12_nested_v1/
COPY reports/dataset_v3/test_results.csv reports/dataset_v3/test_results.csv
COPY reports/retrieval_v1/neo4j_frozen.json reports/retrieval_v1/neo4j_frozen.json
COPY reports/rag_v2/ reports/rag_v2/
COPY reports/agent_evaluation/offline_no_gemini_frozen.json reports/agent_evaluation/offline_no_gemini_frozen.json
COPY reports/clinical12_hgb_ablation/evaluation.json reports/clinical12_hgb_ablation/evaluation.json
COPY docs docs
RUN useradd --create-home --uid 10001 demo && chown -R demo:demo /app
USER demo
CMD ["python","-m","uvicorn","app.api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
