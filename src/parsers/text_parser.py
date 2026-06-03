from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from configs.settings import settings


_HEADING_PATTERN = re.compile(r"^(chapter|section|part|note|\d+\.)\s+.+", re.IGNORECASE)
_FOOTNOTE_PATTERN = re.compile(r"^\d+\s+[A-Z]")


def _classify_block(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "empty"
    if len(stripped) < 80 and _HEADING_PATTERN.match(stripped):
        return "heading"
    if _FOOTNOTE_PATTERN.match(stripped):
        return "footnote"
    return "paragraph"


def _extract_pdf_metadata(doc: fitz.Document) -> dict[str, Any]:
    meta = doc.metadata or {}
    return {
        "title": meta.get("title", "IFC Annual Report 2024"),
        "author": meta.get("author", ""),
        "subject": meta.get("subject", ""),
        "creator": meta.get("creator", ""),
        "producer": meta.get("producer", ""),
        "creation_date": meta.get("creationDate", ""),
        "mod_date": meta.get("modDate", ""),
        "total_pages": len(doc),
    }


def extract_text_blocks(pdf_path: Path) -> list[dict[str, Any]]:
    doc = fitz.open(str(pdf_path))
    doc_meta = _extract_pdf_metadata(doc)
    blocks_out: list[dict[str, Any]] = []

    print(f"[text_parser] Extracting text from {len(doc)} pages …")
    for page_no, page in enumerate(tqdm(doc, desc="Pages"), start=1):
        raw_blocks = page.get_text("blocks")
        for raw in raw_blocks:
            x0, y0, x1, y1, text, block_no, block_type_int = raw
            if block_type_int != 0:
                continue
            text = text.strip()
            if not text:
                continue
            blocks_out.append(
                {
                    "text": text,
                    "page": page_no,
                    "block_no": int(block_no),
                    "block_type": _classify_block(text),
                    "x0": round(x0, 1),
                    "y0": round(y0, 1),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "doc_meta": doc_meta,
                }
            )
    doc.close()
    return blocks_out


def _infer_section(blocks: list[dict], current_idx: int) -> str:
    for i in range(current_idx - 1, max(0, current_idx - 30), -1):
        if blocks[i]["block_type"] == "heading":
            return blocks[i]["text"][:120]
    return "Unknown Section"


def blocks_to_documents(blocks: list[dict]) -> list[Document]:
    docs: list[Document] = []
    for idx, b in enumerate(blocks):
        section = _infer_section(blocks, idx)
        docs.append(
            Document(
                page_content=b["text"],
                metadata={
                    "source": "ifc-annual-report-2024",
                    "page": b["page"],
                    "block_no": b["block_no"],
                    "block_type": b["block_type"],
                    "section": section,
                    "content_type": "text",
                    "position": {
                        "x0": b["x0"],
                        "y0": b["y0"],
                        "x1": b["x1"],
                        "y1": b["y1"],
                    },
                    **{k: v for k, v in b["doc_meta"].items()},
                },
            )
        )
    return docs


def chunk_documents(
    docs: list[Document],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Document] = []
    for doc in docs:
        if len(doc.page_content) <= chunk_size:
            chunks.append(doc)
        else:
            split = splitter.split_documents([doc])
            for i, chunk in enumerate(split):
                chunk.metadata["chunk_index"] = i
            chunks.extend(split)

    print(f"[text_parser] {len(docs)} blocks → {len(chunks)} chunks")
    return chunks


def save_chunks(chunks: list[Document], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    out_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"[text_parser] Saved {len(chunks)} chunks → {out_path}")


def load_chunks(json_path: Path) -> list[Document]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]


def run_text_ingestion(pdf_path: Path | None = None) -> list[Document]:
    pdf_path = pdf_path or settings.pdf_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    out_path = settings.processed_dir / "text_chunks.json"
    if out_path.exists():
        print(f"[text_parser] Loading cached chunks from {out_path}")
        return load_chunks(out_path)

    blocks = extract_text_blocks(pdf_path)
    docs = blocks_to_documents(blocks)
    chunks = chunk_documents(docs)
    save_chunks(chunks, out_path)
    return chunks