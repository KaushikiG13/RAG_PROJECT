from __future__ import annotations

import time
from typing import List

from langchain_core.documents import Document
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
)

from configs.settings import settings
from src.embeddings.embedder import get_embedder


EMBEDDING_DIM = 768


def _get_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def build_qdrant_collection(
    documents: List[Document],
    collection_name: str = settings.qdrant_collection_text,
    recreate: bool = False,
) -> Qdrant:

    client = _get_client()
    embedder = get_embedder()

    existing = [
        c.name
        for c in client.get_collections().collections
    ]

    if recreate and collection_name in existing:
        client.delete_collection(collection_name)
        existing.remove(collection_name)

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )

    print(
        f"[qdrant_store] Upserting "
        f"{len(documents)} documents → "
        f"'{collection_name}' ..."
    )

    t0 = time.perf_counter()

    store = Qdrant.from_documents(
        documents,
        embedder,
        url=settings.qdrant_url,
        collection_name=collection_name,
        force_recreate=False,
    )

    elapsed = time.perf_counter() - t0

    print(
        f"[qdrant_store] Upsert complete "
        f"in {elapsed:.2f}s"
    )

    return store


def load_qdrant_collection(
    collection_name: str = settings.qdrant_collection_text,
):
    embedder = get_embedder()

    return Qdrant.from_existing_collection(
        embedding=embedder,
        url=settings.qdrant_url,
        collection_name=collection_name,
    )


def search(
    store,
    query: str,
    k: int = settings.top_k_retrieval,
):
    embedder = get_embedder()

    query_vector = embedder.embed_query(query)

    results = store.client.query_points(
        collection_name=store.collection_name,
        query=query_vector,
        limit=k,
        with_payload=True,
    ).points

    docs = []

    for point in results:

        payload = point.payload or {}

        docs.append(
            Document(
                page_content=payload.get(
                    "page_content",
                    "",
                ),
                metadata=payload.get(
                    "metadata",
                    {},
                ),
            )
        )

    return docs


def metadata_filter_search(
    store,
    filters: dict,
    k: int = 5,
):
    """
    Metadata filtering for page ranges,
    single pages and content types.

    Examples:

    filters = {
        "page": 12
    }

    filters = {
        "page": {
            "gte": 10,
            "lte": 20
        }
    }

    filters = {
        "content_type": "table"
    }
    """

    conditions = []

    if "page" in filters:

        page = filters["page"]

        if isinstance(page, int):

            conditions.append(
                FieldCondition(
                    key="metadata.page",
                    match=MatchValue(
                        value=page
                    ),
                )
            )

        elif isinstance(page, dict):

            conditions.append(
                FieldCondition(
                    key="metadata.page",
                    range=Range(
                        gte=page.get("gte"),
                        lte=page.get("lte"),
                    ),
                )
            )

    if "content_type" in filters:

        conditions.append(
            FieldCondition(
                key="metadata.content_type",
                match=MatchValue(
                    value=filters["content_type"]
                ),
            )
        )

    records, _ = store.client.scroll(
        collection_name=store.collection_name,
        scroll_filter=Filter(
            must=conditions
        ),
        limit=k,
        with_payload=True,
    )

    docs = []

    for point in records:

        payload = point.payload or {}

        docs.append(
            Document(
                page_content=payload.get(
                    "page_content",
                    "",
                ),
                metadata=payload.get(
                    "metadata",
                    {},
                ),
            )
        )

    return docs