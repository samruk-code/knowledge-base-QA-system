"""Turn Markdown, HTML and PDF files into documents."""

import re
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from kbqa.models import Document

SUFFIXES = {".md", ".html", ".pdf"}
DOC_TYPES = {
    "policy": "policy",
    "policy_2026-01-01": "policy",  # superseded, kept to test conflicting sources
    "product_descriptions": "product",
}
LAST_UPDATED = re.compile(r"Last updated:\s*(\d{4}-\d{2}-\d{2})")


def _markdown(path: Path) -> tuple[str | None, str]:
    text = path.read_text(encoding="utf-8")
    heading = re.search(r"^# (.+)$", text, re.MULTILINE)
    return (heading.group(1).strip() if heading else None), text


def _html(path: Path) -> tuple[str | None, str]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else None
    for tag in soup(["title", "script", "style", "nav", "footer"]):
        tag.decompose()
    return title, soup.get_text("\n", strip=True)


def _pdf(path: Path) -> tuple[str | None, str]:
    reader = PdfReader(path)
    title = reader.metadata.title if reader.metadata else None
    return title, "\n".join(page.extract_text() for page in reader.pages)


def load_document(path: Path, root: Path) -> Document:
    readers = {".md": _markdown, ".html": _html, ".pdf": _pdf}
    title, text = readers[path.suffix.lower()](path)
    source_path = path.relative_to(root).as_posix()
    updated = LAST_UPDATED.search(text)
    return Document(
        source_path=source_path,
        title=title or path.stem,
        url=f"kb://{source_path}",
        doc_type=DOC_TYPES.get(path.stem, "other"),
        last_updated=date.fromisoformat(updated.group(1)) if updated else None,
        text=text,
        # By folder rather than a list of names, so a new internal file cannot be forgotten.
        visibility="internal" if source_path.lower().startswith("internal/") else "public",
    )


def load_directory(root: Path) -> list[Document]:
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    return [load_document(path, root) for path in paths]
