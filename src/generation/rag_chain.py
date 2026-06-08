from __future__ import annotations

import re
from typing import List

from langchain_core.documents import Document

from configs.settings import settings
from src.generation.gemini_client import generate_answer
from src.retrieval.faiss_store import search as faiss_search
from src.retrieval.qdrant_store import (
    load_qdrant_collection,
    search as qdrant_search,
    metadata_filter_search,
)
from src.retrieval.reranker import CrossEncoderReranker


class RAGPipeline:

    def __init__(self, text_store, mode: str = "auto"):
        self.text_store = text_store
        self.mode = mode

        self.table_store = load_qdrant_collection(
            settings.qdrant_collection_tables
        )

        self.image_store = load_qdrant_collection(
            settings.qdrant_collection_images
        )

        self.reranker = CrossEncoderReranker()

    def _extract_metadata_filters(self, query: str) -> dict | None:

        q = query.lower()
        filters = {}

        page_range = re.search(
            r"pages?\s+(\d+)\s*[-to]+\s*(\d+)",
            q,
        )

        if page_range:
            filters["page"] = {
                "gte": int(page_range.group(1)),
                "lte": int(page_range.group(2)),
            }

        page_single = re.search(
            r"page\s+(\d+)",
            q,
        )

        if page_single and "page" not in filters:
            filters["page"] = int(page_single.group(1))

        if "table" in q:
            filters["content_type"] = "table"

        elif any(
            x in q
            for x in [
                "image",
                "chart",
                "figure",
                "graph",
                "visual",
            ]
        ):
            filters["content_type"] = "image"

        elif "text" in q:
            filters["content_type"] = "text"

        return filters or None

    def _route(self, query: str) -> str:

        q = query.lower()

        if any(
            x in q
            for x in [
                "chart",
                "figure",
                "trend",
                "graph",
                "visual",
                "image",
            ]
        ):
            return "image"

        if any(
            x in q
            for x in [
                "table",
                "fy24",
                "fy23",
                "net income",
                "commitments",
                "%",
                "percentage",
            ]
        ):
            return "table"

        return "text"

    def _is_complex(self, query: str) -> bool:

        q = query.lower()

        return (
            (" and " in q and "what" in q)
            or ("which" in q and "and" in q)
            or ("percentage" in q and "which" in q)
        )

    def _retrieve(
        self,
        query: str,
    ) -> tuple[str, List[Document]]:

        mode = self._route(query)
        filters = self._extract_metadata_filters(query)

        if self._is_complex(query):

            docs = []

            docs.extend(
                qdrant_search(
                    self.table_store,
                    query,
                    k=6,
                )
            )

            docs.extend(
                faiss_search(
                    self.text_store,
                    query,
                    k=4,
                )
            )

            docs.extend(
                qdrant_search(
                    self.image_store,
                    query,
                    k=4,
                )
            )

            docs = self.reranker.rerank(
                query,
                docs,
                top_k=6,
            )

            return "multimodal", docs

        if mode == "table":

            if filters:

                docs = metadata_filter_search(
                    self.table_store,
                    filters,
                    k=8,
                )

                docs = self.reranker.rerank(
                    query,
                    docs,
                    top_k=4,
                )

                return mode, docs

            docs = qdrant_search(
                self.table_store,
                query,
                k=8,
            )

            docs = self.reranker.rerank(
                query,
                docs,
                top_k=4,
            )

            return mode, docs

        if mode == "image":

            if filters:

                docs = metadata_filter_search(
                    self.image_store,
                    filters,
                    k=8,
                )

                docs = self.reranker.rerank(
                    query,
                    docs,
                    top_k=4,
                )

                return mode, docs

            docs = []

            docs.extend(
                qdrant_search(
                    self.image_store,
                    query,
                    k=5,
                )
            )

            docs.extend(
                qdrant_search(
                    self.table_store,
                    query,
                    k=3,
                )
            )

            docs = self.reranker.rerank(
                query,
                docs,
                top_k=5,
            )

            return mode, docs

        docs = faiss_search(
            self.text_store,
            query,
            k=8,
        )

        docs = self.reranker.rerank(
            query,
            docs,
            top_k=4,
        )

        return mode, docs

    def _plan_answer(
        self,
        query: str,
        docs: List[Document],
        mode: str,
        context: str,
    ) -> str:

        if not docs:
            return "No relevant information was found."

        prompt = f"""
You are an IFC document assistant.

Answer ONLY from the retrieved evidence.

Rules:
- Use information from the retrieved evidence only.
- Perform calculations if required.
- Do not hallucinate.
- If the answer is not available, say so.
- Mention page numbers whenever possible.

Question:
{query}

Retrieved Evidence:
{context}
"""

        return generate_answer(
            query,
            prompt,
        )

    def query(
        self,
        query: str,
    ) -> dict:

        mode, docs = self._retrieve(query)

        context = "\n\n---\n\n".join(
            f"[Evidence {i+1} | Page {d.metadata.get('page', '?')} | "
            f"{d.metadata.get('content_type', 'text')}]\n"
            f"{d.page_content}"
            for i, d in enumerate(docs)
        )

        answer = self._plan_answer(
            query,
            docs,
            mode,
            context,
        )

        return {
            "answer": answer,
            "mode": mode,
            "sources": [
                {
                    "page": d.metadata.get("page"),
                    "type": d.metadata.get(
                        "content_type",
                        "text",
                    ),
                    "snippet": d.page_content[:220],
                }
                for d in docs
            ],
        }