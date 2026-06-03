# IFC Multimodal RAG System

A production-style **Multimodal Retrieval-Augmented Generation (RAG)** system built over the **IFC Annual Report 2024 Financials PDF**, supporting:

- text-first financial QA
- table-aware retrieval
- multimodal page understanding
- evaluation with LLM-as-a-Judge
- ColPali-inspired visual retrieval for layout-aware document grounding

This project incrementally evolves from a standard text RAG pipeline into an advanced multimodal retrieval system capable of visual-document reasoning.

---

# Project Objective

Build an advanced autonomous research-oriented RAG system that can:

- retrieve relevant evidence from complex financial documents
- answer factual and analytical questions
- ground answers in retrieved sources
- evaluate answer quality automatically
- support visual document reasoning through multimodal retrieval

The project is implemented in multiple phases to compare progressively stronger retrieval strategies.

---

# Dataset

## Primary Document
- IFC Annual Report 2024 Financials (`ifc-annual-report-2024-financials.pdf`)

## Evaluation Dataset
- `RAG_evaluation_dataset.csv`

The evaluation dataset contains:
- question
- ground truth answer
- ground truth context
- page number
- content type

Used for automatic evaluation of the RAG pipeline across phases.

---

# Project Architecture

## Phase 1 — Baseline Text RAG

Basic text-first RAG over extracted document chunks.

### Pipeline
1. Parse PDF text
2. Chunk content
3. Embed chunks
4. Store in FAISS
5. Retrieve top chunks
6. Generate answer with Gemini

### Strengths
- simple
- fast
- effective for direct textual lookup

### Limitations
- weak table handling
- no reranking
- no multimodal grounding

---

## Phase 2 — Improved Retrieval + Evaluation

Adds better retrieval and systematic evaluation.

### Enhancements
- improved retrieval quality
- stronger chunk relevance
- evaluation over full Q&A dataset
- LLM-as-a-Judge scoring

### Evaluation Metrics
- correctness
- completeness
- groundedness
- clarity
- overall

### Result
Improved factual correctness over Phase 1.

---

## Phase 3 — Stronger Grounding / Retrieval Refinement

Further improves evidence alignment and retrieval quality.

### Enhancements
- stronger grounding
- better evidence use
- fewer poor answers
- improved retrieval refinement

### Result
Best evidence grounding among text-first phases.

---

## Phase 4 — Vector Store Comparison (FAISS vs Qdrant)

Compares retrieval backends.

### Implemented
- FAISS local vector store
- Qdrant vector store
- side-by-side retrieval testing

### Goal
Compare:
- retrieval speed
- retrieval quality
- storage flexibility

---

## Phase 5 — Evaluation Dashboard

Interactive Streamlit dashboard for inspecting evaluation performance.

### Features
- phase-wise aggregate metrics
- phase performance summary
- per-question LLM judge reasoning
- answer vs ground truth inspection
- verdict and metric visualization

---

## Phase 6 — ColPali-Inspired Multimodal RAG

Implements a visual-document retrieval system inspired by **ColPali / ColBERT-style late interaction**.

This phase enables layout-aware retrieval over rendered document pages.

### Workflow
1. Render PDF pages as images
2. Split each page into **4×4 patches**
3. Generate patch embeddings
4. Store patch vectors in Qdrant
5. Embed query
6. Retrieve relevant patches
7. Rank pages using **MaxSim-style late interaction**
8. Pass top-ranked full page images to Gemini
9. Generate visually grounded answer

### Why Phase 6?
Traditional text RAG loses:
- layout
- tables as visual structures
- chart placement
- page-region evidence

Phase 6 preserves:
- page layout
- visual structure
- page-level evidence
- visual source attribution

### Strengths
- layout-aware retrieval
- visual grounding
- page evidence attribution
- useful for locating sections, charts, and tables

### Limitations
- weaker for exact numeric financial QA
- slower than text-first RAG
- more computationally expensive

### Best Use Cases
- Which page contains the Net Income table?
- Where is the balance sheet shown?
- Which page contains the commitments by region table?

Not ideal for:
- exact financial metric extraction
- direct numeric comparison

---

# Tech Stack

- **Python**
- **Streamlit** — UI
- **Gemini (Vertex AI)** — generation + evaluation
- **FAISS** — text vector retrieval
- **Qdrant** — multimodal patch retrieval
- **SentenceTransformers** — embeddings
- **PyMuPDF (fitz)** — PDF rendering
- **Pillow** — image processing
- **Pandas** — evaluation + analysis

---

# Features

## Chat Mode
Text-first multimodal RAG for accurate financial QA.

Best for:
- exact values
- financial comparisons
- table-based answers

---

## ColPali Chat
Visual-document multimodal retrieval mode.

Best for:
- visual grounding
- section identification
- page evidence
- chart/table location

---

## Evaluation Dashboard
Interactive inspection of RAG quality.

Includes:
- phase comparison
- per-question scores
- LLM judge reasoning
- verdicts
- answer quality diagnostics

---

# Evaluation Summary

| Phase | Strength |
|---|---|
| Phase 1 | Baseline |
| Phase 2 | Best factual correctness |
| Phase 3 | Best grounding |
| Phase 6 | Best visual grounding / page evidence |

### Key Findings
- Phase 2 improved factual correctness
- Phase 3 improved grounding and reduced weak answers
- Phase 6 improved visual grounding and explainability
- Text-first RAG remains strongest for exact financial QA
- ColPali-style retrieval is strongest for layout-aware visual document retrieval

---

# Final Conclusion

This project demonstrates the evolution of a financial-document RAG system from:

- simple text retrieval  
to
- evaluated retrieval  
to
- stronger grounded retrieval  
to
- multimodal visual retrieval

The final system shows that:

- **structured text/table RAG** is best for exact financial question answering
- **ColPali-style multimodal retrieval** is best for visual grounding, page attribution, and layout-aware evidence retrieval

Together, they form a practical hybrid multimodal RAG architecture for financial documents.

---

# Run the App

```bash
PYTHONPATH=. streamlit run app/streamlit_app.py