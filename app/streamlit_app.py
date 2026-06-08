from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.colpali_chain import ColPaliPipeline

import json
import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

from configs.settings import settings
from src.parsers.text_parser import run_text_ingestion
from src.retrieval.faiss_store import load_faiss_index
from src.generation.rag_chain import RAGPipeline

st.set_page_config(
    page_title="IFC Multimodal RAG",
    page_icon="",
    layout="wide",
)


def load_eval_results():
    path = "data/llm_judge_results.json"
    try:
        with open(path, "r") as f:
            return pd.DataFrame(json.load(f))
    except FileNotFoundError:
        return None


def check_environment():
    pdf_path = settings.pdf_path
    if not pdf_path.exists():
        st.error(
            f"IFC report not found. Place the IFC PDF at: {pdf_path}"
        )
        st.info(
            "If you do not have the IFC report, place it at `data/raw/ifc-annual-report-2024-financials.pdf`."
        )
        st.stop()

    try:
        client = QdrantClient(url=settings.qdrant_url)
        client.get_collections()
    except Exception as exc:
        st.error(
            f"Unable to connect to Qdrant at {settings.qdrant_url}: {exc}"
        )
        st.info(
            "Start Qdrant with: `docker run -d --name qdrant -p 6333:6333 qdrant/qdrant`."
        )
        st.stop()


@st.cache_resource
def load_pipeline():
    check_environment()
    run_text_ingestion()

    try:
        store = load_faiss_index()
    except FileNotFoundError:
        # Attempt to build indexes automatically if FAISS index is missing
        try:
            from src.build_indexes import main as build_main

            st.info("FAISS index not found — running index build. This may take a while.")
            build_main()
        except Exception:
            st.error("Failed to build indexes automatically. Please run: `python -m src.build_indexes`")
            raise

        store = load_faiss_index()
    return RAGPipeline(text_store=store, mode="auto")


pipe = load_pipeline()
colpali_pipe = ColPaliPipeline()

# ---------------- Sidebar ----------------
st.sidebar.title("IFC Multimodal RAG")
mode = st.sidebar.radio("Mode", ["Chat", "ColPali Chat", "Evaluation Dashboard"])
#mode = st.sidebar.radio("Mode", ["Chat", "Evaluation Dashboard"])
st.sidebar.markdown("---")
st.sidebar.caption("Multimodal RAG over IFC Annual Report")
st.sidebar.caption("Supports text, tables, images, reranking, and evaluation")


# ---------------- Evaluation Dashboard ----------------
if mode == "Evaluation Dashboard":
    st.title("RAG Evaluation Dashboard")

    df = load_eval_results()

    if df is None:
        st.warning("No evaluation results found. Run evaluation first.")
        st.stop()

    metric_cols = ["correctness", "completeness", "groundedness", "clarity", "overall"]

    st.subheader("Phase-wise Aggregate Metrics")
    phase_summary = df.groupby("phase")[metric_cols].mean().reset_index()
    st.dataframe(phase_summary, use_container_width=True)

    # st.subheader("Phase Comparison")
    # st.bar_chart(phase_summary.set_index("phase"))


    st.subheader("Phase Performance Summary")

    summary = df.groupby("phase").agg(
        avg_overall=("overall", "mean"),
        avg_correctness=("correctness", "mean"),
        avg_groundedness=("groundedness", "mean"),
        excellent=("verdict", lambda x: (x == "excellent").sum()),
        poor=("verdict", lambda x: (x == "poor").sum()),
    ).reset_index()

    st.dataframe(summary, use_container_width=True)
    # st.subheader("Detailed Evaluation Results")
    # st.dataframe(df, use_container_width=True)
    st.subheader("LLM Judge Reasoning")

    for _, row in df.iterrows():
        with st.expander(f"{row['phase']} · {row['question']}", expanded=False):
            st.markdown("### Question")
            st.write(row["question"])

            st.markdown("### Ground Truth Answer")
            st.write(row["ground_truth"])

            st.markdown("### Model Answer")
            st.write(row["answer"])

            st.markdown("### Verdict")
            st.write(row["verdict"])

            st.markdown("### Judge Reasoning")
            st.write(row["rationale"])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Correctness", f"{row['correctness']:.2f}")
            c2.metric("Completeness", f"{row['completeness']:.2f}")
            c3.metric("Groundedness", f"{row['groundedness']:.2f}")
            c4.metric("Clarity", f"{row['clarity']:.2f}")

            st.metric("Overall", f"{row['overall']:.2f}")
            st.divider()
    
    
    st.stop()
if mode == "ColPali Chat":
    st.title("ColPali Multimodal RAG")
    # st.caption("Ask visual questions over rendered IFC document pages.")
    st.caption("Best for visual grounding: page layout, chart/table location, section identification, and document evidence.")
    query = st.text_input(
        "Ask a visual question",
        placeholder="e.g. Which page contains the Net Income table?",
        # placeholder="e.g. What was IFC Net Income in FY24?",
        key="colpali_query",
    )
    st.caption("If Vertex multimodal embeddings are unavailable you can enable a text-embedding fallback (less precise).")
    allow_fallback = st.checkbox("Allow text-embed fallback (not recommended)", value=False)

    if query:
        with st.spinner("Searching visual document patches..."):
            result = colpali_pipe.query(query, allow_fallback=allow_fallback)
        if result.get("fallback_used") and allow_fallback:
            st.warning("Text-embed fallback was used — results may be less precise. Consider enabling Vertex multimodal model for best results.")

        if result.get("sources"):
            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Visual Sources")
            for src in result["sources"]:
                with st.expander(f"Page {src['page']} · score {src['max_score']}"):
                    # display the full-page image saved during indexing
                    st.image(src.get("page_image"), caption=f"Top page image · Page {src['page']} · score {src['max_score']}")
        else:
            st.error(result["answer"]) 

    st.stop()

# ---------------- Chat UI ----------------
st.title("IFC Multimodal RAG System")
st.caption("Ask questions across text, tables, and images from the IFC Annual Report.")

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=False):
    query = st.text_input(
        "Ask a question",
        placeholder="e.g. What was the Net Income for FY24 and FY23?",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        submitted = st.form_submit_button("Ask")
    with col2:
        clear = st.form_submit_button("Clear History")

if clear:
    st.session_state.history = []
    st.rerun()

if submitted and query:
    with st.spinner("Thinking..."):
        result = pipe.query(query)

    st.session_state.history.insert(
        0,
        {
            "query": query,
            "answer": result["answer"],
            "mode": result["mode"],
            "sources": result["sources"],
        },
    )

if st.session_state.history:
    latest = st.session_state.history[0]

    st.subheader("Answer")
    st.write(latest["answer"])

    c1, c2 = st.columns([1, 4])
    with c1:
        st.metric("Route", latest["mode"])
    with c2:
        st.caption("Answer generated using routed multimodal retrieval")

    st.subheader("Sources")
    for src in latest["sources"]:
        with st.expander(f"Page {src['page']} · {src['type']}"):
            st.write(src["snippet"])

    st.subheader("Recent Questions")
    for i, item in enumerate(st.session_state.history[:5], start=1):
        with st.expander(f"{i}. {item['query']}"):
            st.write(item["answer"])