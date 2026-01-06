import json
import os
from typing import List, Optional

import httpx

from .schemas import RecipeDocument


class Reranker:
    """Reranker that prefers a Triton-served model and falls back to OpenAI or lexical."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        triton_url: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_RERANK_MODEL", "gpt-3.5-turbo-0125")
        self.stub_mode = os.getenv("OPENAI_STUB", "false").lower() in {"1", "true", "yes"}
        self.triton_url = triton_url or os.getenv("RERANKER_TRITON_URL")

    async def rerank(self, query: str, docs: List[RecipeDocument]) -> RecipeDocument:
        if self.triton_url:
            best = await self._rerank_triton(query, docs)
            if best is not None:
                return best

        if self.api_key and not self.stub_mode:
            best = await self._rerank_openai(query, docs)
            if best is not None:
                return best

        return docs[0]

    async def _rerank_triton(
        self, query: str, docs: List[RecipeDocument]
    ) -> Optional[RecipeDocument]:
        payload = {
            "query": query,
            "documents": [self._doc_to_text(doc) for doc in docs],
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(self.triton_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                index = int(data.get("index", 0))
                if 0 <= index < len(docs):
                    return docs[index]
        except Exception:
            return None
        return None

    async def _rerank_openai(
        self, query: str, docs: List[RecipeDocument]
    ) -> Optional[RecipeDocument]:
        payload = self._build_openai_payload(query, docs)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
                message = data["choices"][0]["message"]["content"]
                index = self._parse_index(message, len(docs))
                if 0 <= index < len(docs):
                    return docs[index]
        except Exception:
            return None
        return None

    def _build_openai_payload(self, query: str, docs: List[RecipeDocument]) -> dict:
        documents_text = []
        for i, doc in enumerate(docs):
            ingredients = "; ".join(doc.ingredients or [])
            instructions = " ".join(doc.instructions or [])
            documents_text.append(
                f"[{i}] Title: {doc.title}\nIngredients: {ingredients}\nInstructions: {instructions[:500]}"
            )
        prompt = (
            "You are a cooking assistant. Given a user query and a list of recipes, "
            "select the single best recipe index. Reply ONLY with the index number."
        )
        return {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Query: {query}\n\nRecipes:\n" + "\n\n".join(documents_text)},
            ],
        }

    @staticmethod
    def _parse_index(content: str, max_len: int) -> int:
        try:
            index = int(content.strip().split()[0])
            if 0 <= index < max_len:
                return index
        except Exception:
            pass
        return 0

    @staticmethod
    def _doc_to_text(doc: RecipeDocument) -> str:
        ingredients = "; ".join(doc.ingredients or [])
        instructions = " ".join(doc.instructions or [])
        return f"{doc.title}\nIngredients: {ingredients}\nInstructions: {instructions}"
