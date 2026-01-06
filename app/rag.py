import json
import os
import re
from collections import Counter
from functools import lru_cache
from math import sqrt
from pathlib import Path
from typing import List, Tuple

from .schemas import RecipeDocument


def _tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return [t for t in cleaned.split() if t]


class RecipeIndex:
    """Lightweight in-memory recipe index with simple lexical scoring."""

    def __init__(self, path: str = None) -> None:
        data_path = path or os.getenv("RECIPE_DATA_PATH", "data/recipes.json")
        self.path = Path(data_path)
        self.documents = self._load()

    def _load(self) -> List[RecipeDocument]:
        with self.path.open() as f:
            raw_docs = json.load(f)
        docs: List[RecipeDocument] = []
        for item in raw_docs:
            try:
                docs.append(RecipeDocument(**item))
            except Exception:
                continue
        return docs

    @staticmethod
    def _score(query_tokens: Counter, doc_tokens: Counter) -> float:
        numerator = sum(query_tokens[t] * doc_tokens[t] for t in query_tokens.keys())
        denom = sqrt(sum(v * v for v in query_tokens.values())) * sqrt(
            sum(v * v for v in doc_tokens.values())
        )
        return numerator / denom if denom else 0.0

    def search(self, query: str, top_k: int = 5) -> List[Tuple[RecipeDocument, float]]:
        q_tokens = Counter(_tokenize(query))
        scored: List[Tuple[RecipeDocument, float]] = []
        for doc in self.documents:
            doc_text = " ".join(
                [
                    doc.title or "",
                    " ".join(doc.ingredients or []),
                    " ".join(doc.instructions or []),
                ]
            )
            d_tokens = Counter(_tokenize(doc_text))
            score = self._score(q_tokens, d_tokens)
            scored.append((doc, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


@lru_cache(maxsize=1)
def get_recipe_index() -> RecipeIndex:
    return RecipeIndex()
