from datetime import date
from pathlib import Path

from pypdf import PdfWriter

from kbqa.loaders import load_directory


def test_loads_markdown_html_and_pdf(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text("# Policies\n\nLast updated: 2026-12-09\n")
    (tmp_path / "page.html").write_text(
        "<title>Care</title><nav>Menu</nav><p>Wash cold.</p><script>x()</script>"
    )
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_metadata({"/Title": "Sizing"})
    writer.write(tmp_path / "sizes.pdf")
    (tmp_path / "ignored.txt").write_text("no")

    html, markdown, pdf = load_directory(tmp_path)

    assert (html.title, html.text, html.doc_type) == ("Care", "Wash cold.", "other")
    assert (markdown.title, markdown.url, markdown.doc_type) == (
        "Policies",
        "kb://policy.md",
        "policy",
    )
    assert markdown.last_updated == date(2026, 12, 9)
    assert (pdf.title, pdf.last_updated) == ("Sizing", None)
