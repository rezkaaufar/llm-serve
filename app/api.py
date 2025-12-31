from fastapi import Depends, FastAPI

from .llm import LLMService
from .schemas import GenerateRequest, GenerateResponse

app = FastAPI(title="LLM Serve", version="0.1.0")


def get_service() -> LLMService:
    return LLMService()


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest, service: LLMService = Depends(get_service)
) -> GenerateResponse:
    return await service.generate(request)
