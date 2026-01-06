import json
import os
from typing import List, Tuple

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from sentence_transformers import CrossEncoder


class TritonPythonModel:
    """
    Python backend model for reranking recipes.
    Expects TEXT input as a single JSON string:
    {
      "query": "...",
      "documents": ["doc text 1", "doc text 2", ...]
    }
    Returns INDEX (int64) for the best doc and SCORES (float32) for all docs.
    """

    def initialize(self, args):
        model_name = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cross_encoder = CrossEncoder(model_name, device=device)

    def _predict_scores(self, query: str, documents: List[str]) -> List[float]:
        pairs: List[Tuple[str, str]] = [(query, doc) for doc in documents]
        scores = self.cross_encoder.predict(pairs, convert_to_numpy=True)
        return scores.tolist()

    def execute(self, requests):
        responses = []
        for request in requests:
            text_input = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy()
            payload_raw = text_input[0].decode("utf-8")
            payload = json.loads(payload_raw)
            query = payload["query"]
            documents = payload["documents"]

            scores = self._predict_scores(query, documents)
            best_index = int(np.argmax(scores))

            out_index = pb_utils.Tensor("INDEX", np.array([best_index], dtype=np.int64))
            out_scores = pb_utils.Tensor(
                "SCORES", np.array(scores, dtype=np.float32)
            )
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_index, out_scores]))
        return responses
