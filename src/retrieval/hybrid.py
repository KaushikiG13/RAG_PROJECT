from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from configs.settings import settings
from src.retrieval.bm25_retriever import BM25Retriever


_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    k: int = _RRF_K,
) -> List[Document]:
    scores: dict[str, float] = {}
    id_to_doc: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            doc_id = str(hash(doc.page_content[:200]))
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            id_to_doc[doc_id] = doc

    sorted_ids = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return [id_to_doc[i] for i in sorted_ids]


class HybridRetriever:
    def __init__(
        self,
        dense_store,
        bm25: BM25Retriever,
        top_k: int = settings.top_k_retrieval,
    ) -> None:
        self.dense_store = dense_store
        self.bm25 = bm25
        self.top_k = top_k

    def search(self, query: str, k: int | None = None) -> List[Document]:
        k = k or self.top_k
        fetch_k = k * 2

        dense_results = self.dense_store.similarity_search(query, k=fetch_k)
        sparse_results = self.bm25.search(query, k=fetch_k)

        fused = reciprocal_rank_fusion([dense_results, sparse_results])
        return fused[:k]