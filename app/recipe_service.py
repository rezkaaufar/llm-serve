from typing import List

from .rag import RecipeIndex, get_recipe_index
from .reranker import Reranker
from .schemas import (
    RecipeDocument,
    RecipeSearchRequest,
    RecipeSearchResponse,
    ScoredRecipeDocument,
)


class RecipeRAGService:
    """Retrieval augmented generation helper for recipes."""

    def __init__(self, index: RecipeIndex | None = None, reranker: Reranker | None = None):
        self.index = index or get_recipe_index()
        self.reranker = reranker or Reranker()

    async def search(self, request: RecipeSearchRequest) -> RecipeSearchResponse:
        scored = self.index.search(request.query, top_k=request.top_k)
        if not scored:
            return RecipeSearchResponse(query=request.query, retrieved=[], top_recipe=None)

        scored_docs: List[ScoredRecipeDocument] = [
            ScoredRecipeDocument(document=doc, score=score) for doc, score in scored
        ]

        reranked_top: RecipeDocument = await self.reranker.rerank(
            request.query, [s.document for s in scored_docs]
        )

        return RecipeSearchResponse(
            query=request.query,
            retrieved=scored_docs,
            top_recipe=reranked_top,
        )
