from __future__ import annotations

from typing import List

from langchain_core.embeddings import Embeddings
from vertexai.language_models import TextEmbeddingModel

from configs.settings import settings
from src.utils.vertex_init import init_vertex


class VertexAIEmbedder(Embeddings):
    def __init__(
        self,
        model_name: str = settings.embedding_model,
        batch_size: int = 5,
    ) -> None:
        init_vertex()
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextEmbeddingModel.from_pretrained(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            results = self._model.get_embeddings(batch)
            embeddings.extend([r.values for r in results])
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        result = self._model.get_embeddings([text])
        return result[0].values


_embedder: VertexAIEmbedder | None = None


def get_embedder() -> VertexAIEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = VertexAIEmbedder()
    return _embedder