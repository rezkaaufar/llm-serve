# llm-serve

FastAPI wrapper around an async LLM client, packaged for KServe.

Now includes recipe RAG + reranking with optional Triton-hosted open-source reranker.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export LLM_STUB=true  # omit to call a real upstream service
python -m app.main    # starts on http://0.0.0.0:8080
```

Send a request:

```bash
curl -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","prompt":"hello","max_tokens":64,"temperature":0.3}'
```

Search for a recipe with retrieval + OpenAI rerank:

```bash
curl -X POST http://localhost:8080/v1/recipes/search \
  -H "Content-Type: application/json" \
  -d '{"query":"quick vegetarian pasta","top_k":5}'
```

## KServe

1. Build/push the image:
   ```bash
   docker build -t ghcr.io/you/llm-serve:latest .
   docker push ghcr.io/you/llm-serve:latest
   ```
2. Update `k8s/inference-service.yaml` with your image and LLM endpoint.
3. Deploy:
   ```bash
   kubectl apply -f k8s/inference-service.yaml
   kubectl get isvc llm-serve -w
   ```
4. Query through the KServe ingress. For example, with `kubectl port-forward`:
   ```bash
   kubectl port-forward service/istio-ingressgateway -n istio-system 8080:80
   curl -X POST \
     "http://localhost:8080/v1/models/llm-model:predict" \
  -H "Host: llm-serve.example.com" \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","prompt":"hi","max_tokens":32,"temperature":0.1}'
  ```

Recipe search through KServe (uses `type: recipe` to disambiguate):

```bash
curl -X POST \
  "http://localhost:8080/v1/models/llm-model:predict" \
  -H "Host: llm-serve.example.com" \
  -H "Content-Type: application/json" \
  -d '{"type":"recipe","query":"best chocolate chip cookies","top_k":5}'
```

## Environment

- `LLM_BASE_URL` (required for real calls): HTTP endpoint for the upstream LLM.
- `LLM_API_KEY` (optional): API key to send as a bearer token.
- `LLM_TIMEOUT_SECONDS` (optional): Request timeout, seconds.
- `LLM_STUB` (optional): Set to `true` to return a stubbed response.
- `MODEL_NAME` (optional): Name surfaced to KServe; defaults to `llm-model`.
- `RECIPE_DATA_PATH` (optional): Path to recipe JSON corpus (default `data/recipes.json`).
- `OPENAI_API_KEY` (optional): Used for reranking; if omitted, fallback ordering is used.
- `OPENAI_RERANK_MODEL` (optional): OpenAI chat model name for reranking (default `gpt-3.5-turbo-0125`).
- `OPENAI_STUB` (optional): Set to `true` to skip API calls and use lexical ranking only.
- `RERANKER_TRITON_URL` (optional): HTTP inference URL for Triton-served reranker (e.g., `http://localhost:8000/v2/models/reranker/infer`). If set, it’s used before OpenAI.

## Triton reranker (self-hosted)
- Model repo: `triton_model_repository/reranker` (Python backend using `BAAI/bge-reranker-base`).
- Build GPU image: `docker build -f reranker_service/Dockerfile -t ghcr.io/you/recipe-reranker:latest .`
- Build CPU image: `docker build --build-arg TRITON_IMAGE=nvcr.io/nvidia/tritonserver:23.10-py3-pt-cpu -f reranker_service/Dockerfile -t ghcr.io/you/recipe-reranker:cpu .`
- Run: `docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 ghcr.io/you/recipe-reranker:latest`
- Configure app: set `RERANKER_TRITON_URL=http://<host>:8000/v2/models/reranker/infer`
