from __future__ import annotations

import json
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


PDF_PATH = Path("data/raw/ifc-annual-report-2024-financials.pdf")
OUT_DIR = Path("data/processed/colpali")
PAGES_DIR = OUT_DIR / "pages"
PATCHES_DIR = OUT_DIR / "patches"
MANIFEST_PATH = OUT_DIR / "patch_manifest.json"


def render_pdf_pages(dpi: int = 150) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    PATCHES_DIR.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(PDF_PATH)
    manifest = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        pix = page.get_pixmap(dpi=dpi)
        page_path = PAGES_DIR / f"page_{page_idx+1}.png"
        pix.save(page_path)

        patches = split_page_into_patches(page_path, page_idx + 1)
        manifest.extend(patches)

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[colpali_parser] Saved {len(manifest)} patches → {MANIFEST_PATH}")
    return manifest


def split_page_into_patches(page_path: Path, page_number: int, grid: int = 4) -> list[dict]:
    image = Image.open(page_path)
    width, height = image.size

    patch_w = width // grid
    patch_h = height // grid

    page_patch_dir = PATCHES_DIR / f"page_{page_number}"
    page_patch_dir.mkdir(parents=True, exist_ok=True)

    patches = []
    patch_id = 0

    for row in range(grid):
        for col in range(grid):
            left = col * patch_w
            upper = row * patch_h
            right = left + patch_w
            lower = upper + patch_h

            patch = image.crop((left, upper, right, lower))
            patch_path = page_patch_dir / f"patch_{patch_id}.png"
            patch.save(patch_path)

            patches.append(
                {
                    "page": page_number,
                    "patch_id": patch_id,
                    "row": row,
                    "col": col,
                    "bbox": [left, upper, right, lower],
                    "image_path": str(patch_path),
                    "page_path": str(page_path),
                }
            )
            patch_id += 1

    return patches


if __name__ == "__main__":
    render_pdf_pages()