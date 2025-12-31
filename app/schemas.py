from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    model: str = Field(..., description="Upstream LLM model identifier")
    prompt: str = Field(..., min_length=1, description="Prompt text to send to the LLM")
    max_tokens: int = Field(256, ge=1, le=2048, description="Maximum tokens to generate")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")


class GenerateResponse(BaseModel):
    model: str
    completion: str
    finish_reason: str
    tokens_used: int
