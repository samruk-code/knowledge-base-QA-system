"""Turn text from the API into what is safe to show."""

import html
import re


def safe_markdown(text: str) -> str:
    """An answer can repeat text from a document. Images would be fetched by the browser
    without a click, which can leak data, and links could hide where they lead. Streamlit
    also reads `$` as the start of a formula, which mangles prices."""
    text = text.replace("![", "[")
    text = re.sub(r"\]\s*(?=[(\[:])", "] ", text)  # leaves the address visible, not linked
    text = text.replace("<", "&lt;")
    return text.replace("$", "\\$")


def highlight(chunk: str, quote: str) -> str:
    """The chunk as HTML, with the cited words marked."""
    start = chunk.find(quote) if quote else -1
    if start < 0 or len(quote) >= len(chunk.strip()):
        body = html.escape(chunk)
    else:
        end = start + len(quote)
        body = (
            f"{html.escape(chunk[:start])}<mark>{html.escape(quote)}</mark>"
            f"{html.escape(chunk[end:])}"
        )
    return f'<div style="white-space: pre-wrap; font-size: 0.9rem">{body}</div>'
