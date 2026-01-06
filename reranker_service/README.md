# Triton Reranker Service

Python-backend Triton model that reranks recipe documents with an open-source cross-encoder.

## Model
- Default: `BAAI/bge-reranker-base` (CPU/GPU via PyTorch).
- Input: `TEXT` (string tensor) containing one JSON payload:
  ```json
  {"query": "...", "documents": ["doc text 1", "doc text 2", "..."]}
  ```
- Output:
  - `INDEX` (int64[1]): best document index.
  - `SCORES` (float32[n]): scores for each doc.

## Build
GPU image (default):
```bash
docker build -f reranker_service/Dockerfile -t ghcr.io/you/recipe-reranker:latest .
```
CPU image:
```bash
docker build --build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:23.10-py3-pt-cpu \
  -f reranker_service/Dockerfile \
  -t ghcr.io/you/recipe-reranker:cpu .
```

## Run locally
```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 ghcr.io/you/recipe-reranker:latest
```
Triton HTTP endpoint: `http://localhost:8000/v2/models/reranker/infer`

## Calling from app
Set `RERANKER_TRITON_URL=http://<host>:8000/v2/models/reranker/infer` in the main service. The app sends the JSON payload above; Triton returns the best index and scores.

## Notes
- Caches HF models under `/opt/triton/models/cache` (inside container).
- Adjust `RERANK_MODEL` env to change models; ensure it’s compatible with `sentence-transformers` CrossEncoder.
