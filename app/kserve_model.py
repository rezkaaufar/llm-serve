import os
from typing import Any, Dict, Optional

from kserve import Model, ModelServer

from .llm import LLMClient, LLMService
from .recipe_service import RecipeRAGService
from .schemas import GenerateRequest, GenerateResponse, RecipeSearchRequest, RecipeSearchResponse


def build_service() -> LLMService:
    """Create service using environment-driven configuration."""
    client = LLMClient(
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=os.getenv("LLM_API_KEY"),
        timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "15")),
    )
    return LLMService(client=client)


class LLMKServeModel(Model):
    """KServe-compatible model wrapper that delegates to the LLM service."""

    def __init__(self, name: Optional[str] = None, service: Optional[LLMService] = None):
        super().__init__(name=name or os.getenv("MODEL_NAME", "llm-model"))
        self.service = service or build_service()
        self.recipe_service = RecipeRAGService()

    async def predict(
        self, request: Dict[str, Any], headers: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        request_type = request.get("type") or request.get("mode")
        if (request_type == "recipe") or ("query" in request and "prompt" not in request):
            recipe_request = RecipeSearchRequest(**request)
            result: RecipeSearchResponse = await self.recipe_service.search(recipe_request)
            return result.dict()

        generate_request = GenerateRequest(**request)
        result = await self.service.generate(generate_request)
        return result.dict()


def start_kserve() -> None:
    model = LLMKServeModel()
    ModelServer().start([model])


if __name__ == "__main__":
    start_kserve()
