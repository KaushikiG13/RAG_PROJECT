from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from configs.settings import settings


class CrossEncoderReranker:
    """
    Re-rank retrieved documents using a cross-encoder.
    """

    def __init__(
        self,
        model_name: str = settings.reranker_model,
        top_k: int = settings.top_k_rerank,
    ) -> None:
        self.model = CrossEncoder(model_name)
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int | None = None,
    ) -> List[Document]:
        top_k = top_k or self.top_k

        if not documents:
            return []

        pairs = [(query, doc.page_content[:512]) for doc in documents]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        reranked_docs = []
        for doc, score in ranked[:top_k]:
            reranked_docs.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "rerank_score": round(float(score), 4)},
                )
            )

        return reranked_docs