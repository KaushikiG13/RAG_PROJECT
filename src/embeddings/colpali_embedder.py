from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


MANIFEST_PATH = Path("data/processed/colpali/patch_manifest.json")
OUT_PATH = Path("data/processed/colpali/patch_embeddings.json")


def load_manifest():
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


def build_patch_embeddings():
    model = SentenceTransformer("clip-ViT-B-32")
    manifest = load_manifest()

    enriched = []

    for item in tqdm(manifest, desc="Embedding patches"):
        image = Image.open(item["image_path"]).convert("RGB")
        embedding = model.encode(image).tolist()

        enriched.append(
            {
                **item,
                "embedding": embedding,
            }
        )

    with open(OUT_PATH, "w") as f:
        json.dump(enriched, f)

    print(f"[colpali_embedder] Saved embeddings → {OUT_PATH}")


if __name__ == "__main__":
    build_patch_embeddings()