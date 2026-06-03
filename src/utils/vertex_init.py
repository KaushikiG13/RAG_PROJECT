from __future__ import annotations

import vertexai
from vertexai.generative_models import GenerativeModel

from configs.settings import settings

_initialised = False


def init_vertex() -> None:
    """Initialise Vertex AI once per process."""
    global _initialised
    if _initialised:
        return

    vertexai.init(
        project=settings.gcp_project,
        location=settings.gcp_location,
    )
    _initialised = True


def get_gemini_client() -> GenerativeModel:
    """Return Gemini model client."""
    init_vertex()
    return GenerativeModel(settings.gemini_model)


def get_vertex_gemini() -> GenerativeModel:
    """Alias for Gemini client."""
    init_vertex()
    return GenerativeModel(settings.gemini_model)