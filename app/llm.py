import os
from typing import Optional

import httpx

from .schemas import GenerateRequest, GenerateResponse


class LLMClient:
    """Async client that talks to an upstream LLM HTTP endpoint."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: int = 15,
    ) -> None:
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.timeout_seconds = timeout_seconds
        self.stub_mode = os.getenv("LLM_STUB", "false").lower() in {"1", "true", "yes"}

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Send the prompt to the upstream LLM or produce a stubbed response."""
        if self.stub_mode or not self.base_url:
            completion = f"(stubbed) Model {request.model} saw prompt: {request.prompt}"
            return GenerateResponse(
                model=request.model,
                completion=completion,
                finish_reason="stubbed",
                tokens_used=min(len(request.prompt.split()) + request.max_tokens, 4096),
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        return GenerateResponse(
            model=data.get("model", request.model),
            completion=data["completion"],
            finish_reason=data.get("finish_reason", "unknown"),
            tokens_used=data.get("tokens_used", 0),
        )


class LLMService:
    """Higher-level service to orchestrate generation and future policies."""

    def __init__(self, client: Optional[LLMClient] = None) -> None:
        self.client = client or LLMClient()

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        return await self.client.generate(request)
