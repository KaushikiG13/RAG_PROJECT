# src/build_indexes.py

# src/build_indexes.py

from src.parsers.text_parser import run_text_ingestion
from src.parsers.table_parser import run_table_ingestion
from src.parsers.image_parser import run_image_ingestion

from src.retrieval.faiss_store import build_faiss_index
from src.retrieval.qdrant_store import build_qdrant_collection
from src.retrieval.colpali_retriever import build_colpali_index
from pathlib import Path

def main():

    print("\n=== TEXT ===")
    text_docs = run_text_ingestion()

    print("\n=== TABLES ===")
    table_docs = run_table_ingestion()

    print("\n=== IMAGES ===")
    image_docs = run_image_ingestion()

    print("\n=== FAISS ===")
    build_faiss_index(text_docs)

    print("\n=== QDRANT TEXT ===")
    build_qdrant_collection(
        text_docs,
        collection_name="ifc_text",
        recreate=True,
    )

    print("\n=== QDRANT TABLES ===")
    build_qdrant_collection(
        table_docs,
        collection_name="ifc_tables",
        recreate=True,
    )

    print("\n=== QDRANT IMAGES ===")
    build_qdrant_collection(
        image_docs,
        collection_name="ifc_images",
        recreate=True,
    )

    print("\n=== COLPALI PATCHES ===")
    pdf_path = Path("data/raw/ifc-annual-report-2024-financials.pdf")
    out_dir = Path("data/processed/colpali_patches")
    try:
        build_colpali_index(pdf_path, out_dir)
    except Exception as e:
        print(f"[WARN] building colpali index failed: {e}")

    print("\nDONE")


if __name__ == "__main__":
    main()