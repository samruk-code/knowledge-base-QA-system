"""Ingest a directory of documents: uv run python scripts/ingest.py [directory]"""

import sys
from pathlib import Path

import anthropic

from kbqa.chunking import make_chunker
from kbqa.config import get_settings
from kbqa.contextualize import Contextualizer
from kbqa.db import apply_schema, connect
from kbqa.embeddings import LocalEmbedder
from kbqa.ingest import ingest_directory

CORPUS = Path(__file__).parents[1] / "docs" / "corpus"


def main() -> None:
    settings = get_settings()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else CORPUS
    chunker = make_chunker(settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap)
    contextualizer = None
    if settings.contextual_retrieval:
        api_key = settings.anthropic_api_key.get_secret_value() or None
        client = anthropic.Anthropic(api_key=api_key)
        contextualizer = Contextualizer(client, settings.llm_model)
    embedder = LocalEmbedder(settings.embedding_model)
    with connect(settings.database_url) as conn:
        apply_schema(conn)
        written = ingest_directory(conn, root, chunker, embedder, contextualizer)
    print(f"wrote {written} documents")


if __name__ == "__main__":
    main()
