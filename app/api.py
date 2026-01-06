from fastapi import Depends, FastAPI

from .llm import LLMService
from .recipe_service import RecipeRAGService
from .schemas import (
    GenerateRequest,
    GenerateResponse,
    RecipeSearchRequest,
    RecipeSearchResponse,
)

app = FastAPI(title="LLM Serve", version="0.1.0")


def get_service() -> LLMService:
    return LLMService()


def get_recipe_service() -> RecipeRAGService:
    return RecipeRAGService()


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest, service: LLMService = Depends(get_service)
) -> GenerateResponse:
    return await service.generate(request)


@app.post("/v1/recipes/search", response_model=RecipeSearchResponse)
async def search_recipes(
    request: RecipeSearchRequest,
    service: RecipeRAGService = Depends(get_recipe_service),
) -> RecipeSearchResponse:
    return await service.search(request)
