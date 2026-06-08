from __future__ import annotations

from pathlib import Path

from vertexai.generative_models import Part, Image as VertexImage

from src.retrieval.colpali_retriever import maxsim_search
from src.utils.vertex_init import get_gemini_client


def colpali_generate(query: str, top_page_results: list[dict]) -> str:
    client = get_gemini_client()
    content_parts = []

    for result in top_page_results:
        page_no = result["page"]
        # prefer full-page image if available
        page_img_path = Path(result.get("top_page_filepath") or result.get("top_patch_filepath"))
        img_bytes = page_img_path.read_bytes()

        content_parts.append(Part.from_image(VertexImage.from_bytes(img_bytes)))
        content_parts.append(
            Part.from_text(f"[Page {page_no}, relevance score: {result['max_score']}]")
        )

    content_parts.append(
        Part.from_text(
            f"""Based on the document pages shown above, answer this question:

{query}

Be specific and cite page numbers in your answer."""
        )
    )

    response = client.generate_content(
        content_parts,
        generation_config={"temperature": 0.2, "max_output_tokens": 1024},
    )
    return response.text


class ColPaliPipeline:
    def query(self, question: str, top_pages: int = 3, allow_fallback: bool = False) -> dict:
        try:
            pages = maxsim_search(question, top_pages=top_pages, allow_fallback=allow_fallback)
        except Exception as exc:
            return {
                "answer": (
                    "ColPali retrieval is unavailable: "
                    f"{exc}"
                ),
                "mode": "colpali",
                "sources": [],
                "fallback_used": allow_fallback,
            }
        answer = colpali_generate(question, pages)

        return {
            "answer": answer,
            "mode": "colpali",
            "sources": [
                {
                    "page": p["page"],
                    "max_score": p["max_score"],
                    "page_image": p.get("top_page_filepath") or p.get("top_patch_filepath"),
                }
                for p in pages
            ],
            "fallback_used": allow_fallback,
        }