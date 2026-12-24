"""Ingest a directory of documents: uv run python scripts/ingest.py [directory]"""

import sys
from pathlib import Path

from kbqa.chunking import fixed_size
from kbqa.config import get_settings
from kbqa.db import apply_schema, connect
from kbqa.embeddings import LocalEmbedder
from kbqa.ingest import ingest_directory

CORPUS = Path(__file__).parents[1] / "docs" / "corpus"


def main() -> None:
    settings = get_settings()
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else CORPUS
    chunker = fixed_size(settings.chunk_size, settings.chunk_overlap)
    embedder = LocalEmbedder(settings.embedding_model)
    with connect(settings.database_url) as conn:
        apply_schema(conn)
        written = ingest_directory(conn, root, chunker, embedder)
    print(f"wrote {written} documents")


if __name__ == "__main__":
    main()
