# llm-serve

FastAPI wrapper around an async LLM client, packaged for KServe.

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

## Environment

- `LLM_BASE_URL` (required for real calls): HTTP endpoint for the upstream LLM.
- `LLM_API_KEY` (optional): API key to send as a bearer token.
- `LLM_TIMEOUT_SECONDS` (optional): Request timeout, seconds.
- `LLM_STUB` (optional): Set to `true` to return a stubbed response.
- `MODEL_NAME` (optional): Name surfaced to KServe; defaults to `llm-model`.
