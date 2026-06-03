
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pdfplumber
from langchain_core.documents import Document

from configs.settings import settings


def _table_to_markdown(rows: list[list]) -> str:
    if not rows:
        return ""
    rows = [[str(c) if c is not None else "" for c in row] for row in rows]
    header = rows[0]
    body = rows[1:] if len(rows) > 1 else []

    md = "| " + " | ".join(header) + " |\n"
    md += "| " + " | ".join(["---"] * len(header)) + " |\n"

    for row in body:
        while len(row) < len(header):
            row.append("")
        md += "| " + " | ".join(row[: len(header)]) + " |\n"

    return md


def extract_tables(pdf_path: Path) -> List[Document]:
    docs: List[Document] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            page_text = page.extract_text() or ""

            for table_idx, table in enumerate(tables):
                if not table or len(table) < 2:
                    continue

                headers = [str(h).strip() if h else "" for h in table[0]]
                rows = table[1:]
                table_md = _table_to_markdown(table)
                table_title = headers[0] if headers and headers[0] else "Financial Table"

                for row_idx, row in enumerate(rows):
                    if not row:
                        continue

                    clean_row = [str(cell).strip() if cell else "" for cell in row]
                    clean_row = [c for c in clean_row if c]

                    if not clean_row:
                        continue

                    raw_row_text = " | ".join(clean_row)

                    structured_pairs = []
                    for h, v in zip(headers, row):
                        h = str(h).strip() if h else ""
                        v = str(v).strip() if v else ""
                        if h and v:
                            structured_pairs.append(f"{h}: {v}")

                    structured_text = " | ".join(structured_pairs)

                    row_text = raw_row_text
                    if structured_text and structured_text != raw_row_text:
                        row_text += f" || {structured_text}"

                    row_text = (
                        f"TABLE: {table_title}\n\n"
                        f"Row: {row_text}\n\n"
                        f"Page Context: {page_text[:300]}\n\n"
                        f"Table Markdown:\n{table_md[:1200]}"
                    )

                    docs.append(
                        Document(
                            page_content=row_text,
                            metadata={
                                "source": "ifc-annual-report-2024",
                                "page": page_num,
                                "table_index": table_idx + 1,
                                "row_index": row_idx + 1,
                                "content_type": "table",
                                "title": table_title,
                            },
                        )
                    )

    return docs


def save_table_docs(docs: List[Document], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_table_docs(path: Path) -> List[Document]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]


def run_table_ingestion() -> List[Document]:
    out_path = settings.processed_dir / "table_chunks.json"

    if out_path.exists():
        print(f"[table_parser] Loading cached table docs from {out_path}")
        return load_table_docs(out_path)

    print("[table_parser] Extracting tables …")
    docs = extract_tables(settings.pdf_path)
    save_table_docs(docs, out_path)
    print(f"[table_parser] Saved {len(docs)} table docs → {out_path}")
    return docs


# from __future__ import annotations

# import json
# from pathlib import Path
# from typing import List

# import pdfplumber
# from langchain_core.documents import Document

# from configs.settings import settings


# def extract_tables(pdf_path: Path) -> List[Document]:
#     docs: List[Document] = []

#     with pdfplumber.open(pdf_path) as pdf:
#         for page_num, page in enumerate(pdf.pages, start=1):
#             tables = page.extract_tables()

#             for table_idx, table in enumerate(tables):
#                 if not table or len(table) < 2:
#                     continue

#                 headers = [str(h).strip() if h else "" for h in table[0]]
#                 rows = table[1:]

#                 for row_idx, row in enumerate(rows):
#                     if not row:
#                         continue

#                     clean_row = [str(cell).strip() if cell else "" for cell in row]
#                     clean_row = [c for c in clean_row if c]

#                     if not clean_row:
#                         continue

#                     # Preserve raw full row (most important for financial tables)
#                     raw_row_text = " | ".join(clean_row)

#                     # Optional structured mapping if headers align
#                     structured_pairs = []
#                     for h, v in zip(headers, row):
#                         h = str(h).strip() if h else ""
#                         v = str(v).strip() if v else ""
#                         if h and v:
#                             structured_pairs.append(f"{h}: {v}")

#                     structured_text = " | ".join(structured_pairs)

#                     # Keep both raw row + structured mapping
#                     row_text = raw_row_text
#                     if structured_text and structured_text != raw_row_text:
#                         row_text += f" || {structured_text}"
#                     docs.append(
#                         Document(
#                             page_content=row_text,
#                             metadata={
#                                 "source": "ifc-annual-report-2024",
#                                 "page": page_num,
#                                 "table_index": table_idx + 1,
#                                 "row_index": row_idx + 1,
#                                 "content_type": "table",
#                             },
#                         )
#                     )

#     return docs


# def save_table_docs(docs: List[Document], out_path: Path) -> None:
#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     payload = [
#         {"page_content": d.page_content, "metadata": d.metadata}
#         for d in docs
#     ]
#     out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# def load_table_docs(path: Path) -> List[Document]:
#     data = json.loads(path.read_text(encoding="utf-8"))
#     return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]


# def run_table_ingestion() -> List[Document]:
#     out_path = settings.processed_dir / "table_chunks.json"

#     if out_path.exists():
#         print(f"[table_parser] Loading cached table docs from {out_path}")
#         return load_table_docs(out_path)

#     print("[table_parser] Extracting tables …")
#     docs = extract_tables(settings.pdf_path)
#     save_table_docs(docs, out_path)
#     print(f"[table_parser] Saved {len(docs)} table docs → {out_path}")
#     return docs