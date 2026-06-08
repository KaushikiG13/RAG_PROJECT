
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import fitz
from langchain_core.documents import Document
from tqdm import tqdm
from vertexai.generative_models import Part

from configs.settings import settings
from src.utils.vertex_init import get_gemini_client


MIN_IMG_WIDTH = 100
MIN_IMG_HEIGHT = 100


def extract_images_from_pdf(pdf_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    images_meta: list[dict[str, Any]] = []

    print(f"[image_parser] Extracting images from {len(doc)} pages …")
    for page_no, page in enumerate(tqdm(doc, desc="Pages"), start=1):
        img_list = page.get_images(full=True)

        for img_idx, img_info in enumerate(img_list):
            xref = img_info[0]
            base_img = doc.extract_image(xref)

            img_bytes = base_img["image"]
            width = base_img["width"]
            height = base_img["height"]

            if width < MIN_IMG_WIDTH or height < MIN_IMG_HEIGHT:
                continue

            fname = f"page{page_no:03d}_img{img_idx:02d}.png"
            img_path = img_dir / fname
            if not img_path.exists():
                img_path.write_bytes(img_bytes)

            bbox = None
            for rect in page.get_image_rects(xref):
                bbox = {
                    "x0": round(rect.x0, 1),
                    "y0": round(rect.y0, 1),
                    "x1": round(rect.x1, 1),
                    "y1": round(rect.y1, 1),
                }
                break

            page_text = page.get_text("text") or ""

            images_meta.append(
                {
                    "page": page_no,
                    "image_index": img_idx,
                    "filename": fname,
                    "filepath": str(img_path),
                    "width": width,
                    "height": height,
                    "bbox": bbox,
                    "page_text_excerpt": page_text[:500],
                }
            )

    doc.close()
    print(f"[image_parser] Extracted {len(images_meta)} images (above size threshold)")
    return images_meta


_IMAGE_CAPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "chart_type": {"type": "string"},
        "x_axis": {"type": "string"},
        "y_axis": {"type": "string"},
        "data_series": {"type": "array", "items": {"type": "string"}},
        "key_insights": {"type": "array", "items": {"type": "string"}},
        "related_topic": {"type": "string"},
    },
    "required": ["caption", "chart_type", "key_insights"],
}


def caption_image_with_gemini(img_meta: dict[str, Any], client: Any) -> dict[str, Any]:
    img_bytes = Path(img_meta["filepath"]).read_bytes()

    prompt = (
        f"You are analysing an image extracted from the IFC Annual Report 2024, "
        f"page {img_meta['page']}.\n"
        f"Page context: {img_meta['page_text_excerpt']}\n\n"
        "Provide a detailed structured description of this image. "
        "If it is a chart or graph, extract axis labels, data series, and key insights. "
        "Respond ONLY with valid JSON matching the schema."
    )

    response = client.generate_content(
        [
            prompt,
            Part.from_data(data=img_bytes, mime_type="image/png"),
        ],
        generation_config={
            "temperature": 0.1,
            "max_output_tokens": 512,
        },
    )

    try:
        caption_data = json.loads(response.text)
    except Exception:
        caption_data = {
            "caption": response.text[:400] if response.text else "",
            "chart_type": "unknown",
            "key_insights": [],
            "data_series": [],
            "x_axis": "",
            "y_axis": "",
            "related_topic": "",
        }

    return {**img_meta, **caption_data}


def images_to_documents(enriched_images: list[dict]) -> list[Document]:
    docs: list[Document] = []

    for img in enriched_images:
        content = (
            f"IMAGE (Page {img['page']}): {img.get('chart_type', 'visual')}\n\n"
            f"Caption: {img.get('caption', '')}\n\n"
            f"Key Insights: {'; '.join(img.get('key_insights', []))}\n\n"
            f"Data Series: {', '.join(img.get('data_series', []))}\n"
            f"X-Axis: {img.get('x_axis', 'N/A')} | Y-Axis: {img.get('y_axis', 'N/A')}\n\n"
            f"Page Context: {img.get('page_text_excerpt', '')}"
        )

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": "ifc-annual-report-2024",
                    "page": img["page"],
                    "image_index": img["image_index"],
                    "filename": img["filename"],
                    "filepath": img["filepath"],
                    "content_type": "image",
                    "chart_type": img.get("chart_type", ""),
                    "related_topic": img.get("related_topic", ""),
                },
            )
        )

    return docs


def save_image_manifest(enriched: list[dict], out_dir: Path) -> None:
    manifest_path = out_dir / "image_manifest.json"
    manifest_path.write_text(json.dumps(enriched, indent=2, default=str), encoding="utf-8")
    print(f"[image_parser] Saved manifest → {manifest_path}")


def run_image_ingestion(pdf_path: Path | None = None) -> list[Document]:
    pdf_path = pdf_path or settings.pdf_path
    out_dir = settings.processed_dir / "images"
    manifest_path = out_dir / "image_manifest.json"

    if manifest_path.exists():
        print("[image_parser] Loading cached image manifest")
        enriched = json.loads(manifest_path.read_text())
    else:
        raw_images = extract_images_from_pdf(pdf_path, out_dir)
        client = get_gemini_client()

        enriched: list[dict] = []
        for img_meta in tqdm(raw_images, desc="Captioning images"):
            try:
                enriched.append(caption_image_with_gemini(img_meta, client))
            except Exception as e:
                print(f"  [WARN] page {img_meta['page']} img {img_meta['image_index']}: {e}")
                enriched.append(
                    {
                        **img_meta,
                        "caption": "",
                        "chart_type": "unknown",
                        "key_insights": [],
                        "data_series": [],
                        "x_axis": "",
                        "y_axis": "",
                        "related_topic": "",
                    }
                )
            time.sleep(0.5)

        save_image_manifest(enriched, out_dir)

    return images_to_documents(enriched)




