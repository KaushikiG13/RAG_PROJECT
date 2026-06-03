from __future__ import annotations

import io
from pathlib import Path
from typing import List

import fitz
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from vertexai.generative_models import Part, Image as VertexImage
from vertexai.vision_models import MultiModalEmbeddingModel

from configs.settings import settings
from src.utils.vertex_init import get_gemini_client

PATCH_GRID = 4
PATCH_DIM = 768
COLPALI_COLLECTION = "ifc_colpali_patches"


def pdf_to_page_images(pdf_path: Path, dpi: int = 150) -> List[tuple[int, Image.Image]]:
    doc = fitz.open(str(pdf_path))
    pages = []

    for page_no, page in enumerate(doc, start=1):
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append((page_no, img))

    doc.close()
    return pages


def image_to_patches(img: Image.Image, grid: int = PATCH_GRID) -> List[tuple[int, int, Image.Image]]:
    w, h = img.size
    pw, ph = w // grid, h // grid
    patches = []

    for r in range(grid):
        for c in range(grid):
            box = (c * pw, r * ph, (c + 1) * pw, (r + 1) * ph)
            patches.append((r, c, img.crop(box)))

    return patches


def _img_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def embed_patch(patch_img: Image.Image, client, embed_model=None) -> List[float]:
#def embed_patch(patch_img: Image.Image, client) -> List[float]:
    img_bytes = _img_to_bytes(patch_img)

    try:
        from vertexai.vision_models import Image as VImage

        vimage = VImage(image_bytes=img_bytes)
        result = embed_model.get_embeddings(image=vimage)
        return result.image_embedding

    except Exception:
        image_part = Part.from_image(VertexImage.from_bytes(img_bytes))
        desc_response = client.generate_content(
            [image_part, "Describe this image patch from a financial report in 2 sentences."],
            generation_config={"temperature": 0, "max_output_tokens": 100},
        )
        desc = desc_response.text if desc_response.text else "financial document patch"

        from src.embeddings.embedder import get_embedder
        return get_embedder().embed_query(desc)


def build_colpali_index(pdf_path: Path, out_dir: Path, max_pages: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = get_gemini_client()
    from vertexai.vision_models import MultiModalEmbeddingModel
    embed_model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")
    qdrant = QdrantClient(url=settings.qdrant_url)

    existing = [c.name for c in qdrant.get_collections().collections]
    if COLPALI_COLLECTION in existing:
        qdrant.delete_collection(COLPALI_COLLECTION)

    qdrant.create_collection(
        collection_name=COLPALI_COLLECTION,
        vectors_config=VectorParams(size=PATCH_DIM, distance=Distance.COSINE),
    )

    pages = pdf_to_page_images(pdf_path)
    if max_pages:
        pages = pages[:max_pages]

    print(f"[colpali] Indexing {len(pages)} pages × {PATCH_GRID**2} patches …")

    point_id = 0
    points_batch: List[PointStruct] = []

    for page_no, page_img in pages:
        print(f"  Page {page_no}/{len(pages)}")
        patches = image_to_patches(page_img, PATCH_GRID)

        for row, col, patch_img in patches:
            fname = f"page{page_no:03d}_r{row}_c{col}.png"
            patch_path = out_dir / fname

            if not patch_path.exists():
                patch_img.save(patch_path)

            try:
                emb = embed_patch(patch_img, client, embed_model)
                #emb = embed_patch(patch_img, client)
            except Exception as e:
                print(f"[WARN] embed failed page {page_no} r{row}c{col}: {e}")
                emb = [0.0] * PATCH_DIM

            emb = (emb + [0.0] * PATCH_DIM)[:PATCH_DIM]

            points_batch.append(
                PointStruct(
                    id=point_id,
                    vector=emb,
                    payload={
                        "page": page_no,
                        "patch_row": row,
                        "patch_col": col,
                        "filepath": str(patch_path),
                        "source": "ifc-annual-report-2024",
                    },
                )
            )
            point_id += 1

            if len(points_batch) >= 50:
                qdrant.upsert(collection_name=COLPALI_COLLECTION, points=points_batch)
                points_batch = []

    if points_batch:
        qdrant.upsert(collection_name=COLPALI_COLLECTION, points=points_batch)

    print(f"[colpali] Indexed {point_id} patches total")


def maxsim_search(query: str, top_pages: int = 3, patches_per_page: int = PATCH_GRID ** 2) -> List[dict]:
    client = get_gemini_client()

    query_desc = client.generate_content(
        f"Convert this financial question into a short visual retrieval description for locating the relevant financial report section:\n\n{query}",
        generation_config={"temperature": 0, "max_output_tokens": 60},
    ).text

    from src.embeddings.embedder import get_embedder
    query_emb = get_embedder().embed_query(query_desc)
    qdrant = QdrantClient(url=settings.qdrant_url)

    fetch_k = top_pages * patches_per_page * 2
    results = qdrant.query_points(
        collection_name=COLPALI_COLLECTION,
        query=query_emb[:PATCH_DIM],
        limit=fetch_k,
        with_payload=True,
    ).points

    page_scores: dict[int, list] = {}

    for r in results:
        page = r.payload["page"]
        page_scores.setdefault(page, []).append(
            {
                "score": r.score,
                "filepath": r.payload["filepath"],
                "row": r.payload["patch_row"],
                "col": r.payload["patch_col"],
            }
        )

    ranked_pages = []
    for page, patch_list in page_scores.items():
        max_score = max(p["score"] for p in patch_list)
        top_patch = max(patch_list, key=lambda p: p["score"])

        ranked_pages.append(
            {
                "page": page,
                "max_score": round(max_score, 4),
                "top_patch_filepath": top_patch["filepath"],
                "contributing_patches": sorted(patch_list, key=lambda p: p["score"], reverse=True)[:4],
            }
        )

    keywords = [k.lower() for k in query.split() if len(k) > 2]

    try:
        from src.parsers.text_parser import run_text_ingestion
        docs = run_text_ingestion()
    except Exception:
        docs = []

    for page in ranked_pages:
        page_num = page["page"]
        bonus = 0.0
        page_text = " ".join(
            d.content for d in docs if getattr(d, "page", None) == page_num
        ).lower()
        # page_text = " ".join(
        #     d["content"] for d in docs if d.get("page") == page_num
        # ).lower()

        matches = sum(1 for kw in keywords if kw in page_text)
        bonus = matches * 0.03

        page["rerank_score"] = page["max_score"] + bonus

    ranked_pages.sort(key=lambda p: p["rerank_score"], reverse=True)
    return ranked_pages[:top_pages]