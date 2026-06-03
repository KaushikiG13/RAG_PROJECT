from src.utils.vertex_init import get_gemini_client


RAG_SYSTEM_PROMPT = """You are an expert financial analyst assistant specialised in
IFC (International Finance Corporation) reports.

You answer questions using ONLY the provided context.
If the context does not contain enough information, say so clearly.

Rules:
- For numerical questions, perform exact lookups.
- Preserve numeric units exactly.
- If values are from IFC financial statement rows, express them as USD millions unless stated otherwise.
- For trend questions, synthesise across multiple context chunks.
- For multi-part questions, answer every part clearly.
- Do not invent facts not present in context.
- Be concise, precise, and financially formal.
"""


def generate_answer(query: str, context: str) -> str:
    client = get_gemini_client()

    prompt = f"""{RAG_SYSTEM_PROMPT}

CONTEXT:
{context}

QUESTION:
{query}

Answer using only the context above. If relevant, synthesise across multiple retrieved chunks.
"""

    response = client.generate_content(
        prompt,
        generation_config={
            "temperature": 0.1,
            "max_output_tokens": 700,
        },
    )

    return response.text.strip()