from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Cloud
    gcp_project: str = Field("your-project", env="GCP_PROJECT")
    gcp_location: str = Field("us-central1", env="GCP_LOCATION")

    # Models
    gemini_model: str = Field("gemini-2.0-flash-001", env="GEMINI_MODEL")
    embedding_model: str = Field("text-embedding-004", env="EMBEDDING_MODEL")
    reranker_model: str = Field(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", env="RERANKER_MODEL"
    )

    # Qdrant
    qdrant_url: str = Field("http://localhost:6333", env="QDRANT_URL")
    qdrant_collection_text: str = Field("ifc_text", env="QDRANT_COLLECTION_TEXT")
    qdrant_collection_tables: str = Field("ifc_tables", env="QDRANT_COLLECTION_TABLES")
    qdrant_collection_images: str = Field("ifc_images", env="QDRANT_COLLECTION_IMAGES")

    # FAISS
    faiss_index_path: Path = Field(
        Path("data/indices/faiss_text.index"), env="FAISS_INDEX_PATH"
    )

    # Langfuse
    langfuse_public_key: str = Field("", env="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field("", env="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field("https://cloud.langfuse.com", env="LANGFUSE_HOST")

    # RAG hyperparameters
    chunk_size: int = Field(800, env="CHUNK_SIZE")
    chunk_overlap: int = Field(100, env="CHUNK_OVERLAP")
    top_k_retrieval: int = Field(10, env="TOP_K_RETRIEVAL")
    top_k_rerank: int = Field(4, env="TOP_K_RERANK")
    bm25_weight: float = Field(0.3, env="BM25_WEIGHT")
    dense_weight: float = Field(0.7, env="DENSE_WEIGHT")

    # Paths
    pdf_path: Path = Field(
        Path("data/raw/ifc-annual-report-2024-financials.pdf"), env="PDF_PATH"
    )
    processed_dir: Path = Path("data/processed")
    indices_dir: Path = Path("data/indices")


settings = Settings()