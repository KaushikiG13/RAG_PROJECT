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
            try:
                results = self._model.get_embeddings(batch)
                embeddings.extend([r.values for r in results])
            except Exception:
                # Fallback: return zero vectors to avoid crashing when Vertex is unavailable
                embeddings.extend([[0.0] * 768 for _ in batch])
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        try:
            result = self._model.get_embeddings([text])
            # result may be a list-like; handle accordingly
            first = result[0] if isinstance(result, list) else result
            return first.values
        except Exception:
            # Fallback: return a zero vector when embedding fails
            return [0.0] * 768


_embedder: VertexAIEmbedder | None = None


def get_embedder() -> VertexAIEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = VertexAIEmbedder()
    return _embedder