"""Text cleanup shared by document extraction and the inference client."""

from __future__ import annotations


def valid_text(text: str) -> str:
    """Join split surrogate pairs and replace lone halves, which can be neither stored nor sent as UTF-8."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
