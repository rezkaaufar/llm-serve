from pydantic import BaseModel, Field, validator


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


class RecipeDocument(BaseModel):
    title: str
    url: str | None = None
    ingredients: list[str] | None = None
    instructions: list[str] | None = None
    source: str | None = None

    @staticmethod
    def _ensure_list(value):
        if value is None:
            return None
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return value
        return [str(value)]

    @validator("ingredients", "instructions", pre=True)
    def validate_lists(cls, value):
        return cls._ensure_list(value)


class ScoredRecipeDocument(BaseModel):
    document: RecipeDocument
    score: float


class RecipeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User cooking question or recipe query")
    top_k: int = Field(5, ge=1, le=20, description="Number of candidate recipes to retrieve before reranking")


class RecipeSearchResponse(BaseModel):
    query: str
    retrieved: list[ScoredRecipeDocument]
    top_recipe: RecipeDocument | None
