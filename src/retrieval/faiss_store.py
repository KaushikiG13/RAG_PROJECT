from __future__ import annotations

import time
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from configs.settings import settings
from src.embeddings.embedder import get_embedder


def build_faiss_index(
    documents: List[Document],
    index_path: Path | None = None,
) -> FAISS:
    index_path = index_path or settings.faiss_index_path
    index_path.parent.mkdir(parents=True, exist_ok=True)

    embedder = get_embedder()
    print(f"[faiss_store] Building index for {len(documents)} documents …")
    t0 = time.perf_counter()
    store = FAISS.from_documents(documents, embedder)
    elapsed = time.perf_counter() - t0

    store.save_local(str(index_path))
    print(f"[faiss_store] Index built in {elapsed:.2f}s → {index_path}")
    return store


def load_faiss_index(index_path: Path | None = None) -> FAISS:
    index_path = index_path or settings.faiss_index_path
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}")
    embedder = get_embedder()
    return FAISS.load_local(
        str(index_path),
        embedder,
        allow_dangerous_deserialization=True,
    )


def search(
    store: FAISS,
    query: str,
    k: int = settings.top_k_retrieval,
    filter_metadata: dict | None = None,
) -> List[Document]:
    results = store.similarity_search(query, k=k * 2)

    if filter_metadata:
        results = [
            r for r in results
            if all(r.metadata.get(key) == val for key, val in filter_metadata.items())
        ]

    return results[:k]