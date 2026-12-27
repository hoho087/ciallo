"""Turn an uploaded file into text, keeping page numbers where the format has them."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


class ExtractError(Exception):
    pass


@dataclass
class Page:
    number: int | None   # 1-based page for PDFs, None for plain text
    text: str


def extract_pages(path: Path) -> list[Page]:
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        return [Page(None, _read_text(path))]
    if ext == ".pdf":
        return _read_pdf(path)
    raise ExtractError(f"unsupported file type {ext}")


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    # UTF-16 only with a byte order mark: almost any short Big5/GB text also decodes as UTF-16,
    # without an error, into unrelated characters.
    has_bom = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    for encoding in ("utf-8-sig", *(("utf-16",) if has_bom else ()), "big5", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean(text: str) -> str:
    """Join split surrogate pairs and replace lone halves (from broken font tables), which no database accepts."""
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _read_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        pages = [Page(i + 1, _clean(page.extract_text() or "")) for i, page in enumerate(reader.pages)]
    except PdfReadError as exc:
        raise ExtractError(f"cannot read PDF: {exc}") from exc
    if not any(p.text.strip() for p in pages):
        raise ExtractError("the PDF has no extractable text (scanned images need OCR, which is not supported)")
    return pages
