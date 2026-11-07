"""Text extraction for stored documents.

PDF text comes from ``pypdf``; text/Markdown/HTML need no extra service.
Image-only PDFs are flagged ``needs_ocr`` instead of pretending to have
text.  OCR is intentionally deferred: silent empty documents would poison
retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

__all__ = [
    "ExtractedDocument",
    "ExtractionError",
    "PageText",
    "extract_document",
    "normalize_text",
]

_MIN_CHARS_PER_PAGE = 20


class ExtractionError(RuntimeError):
    """Extraction failed for a reason worth showing to an operator."""


@dataclass(frozen=True)
class PageText:
    """Text extracted from one page (``page=None`` for non-paginated files)."""

    page: Optional[int]
    text: str


@dataclass
class ExtractedDocument:
    """Normalized extraction result, before chunking."""

    pages: List[PageText] = field(default_factory=list)
    page_count: int = 0
    needs_ocr: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)


def normalize_text(text: str) -> str:
    """Canonical newlines, no NULs, no ragged trailing spaces."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_document(path: Path, extension: str) -> ExtractedDocument:
    """Extract one stored file by extension."""
    ext = extension.lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    if not path.is_file():
        raise ExtractionError(f"Stored file is missing: {path.name}")
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext in {".html", ".htm"}:
        return _extract_html(path)
    if ext in {".txt", ".md", ".markdown"}:
        return _extract_plain(path)
    raise ExtractionError(f"No extractor is registered for {ext or '(none)'}")


def _extract_plain(path: Path) -> ExtractedDocument:
    text = normalize_text(_decode_text(path.read_bytes()))
    if not text:
        raise ExtractionError("The file contains no readable text")
    return ExtractedDocument(pages=[PageText(None, text)], page_count=1)


def _extract_html(path: Path) -> ExtractedDocument:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - beautifulsoup4 is a base dep
        raise ExtractionError("HTML extraction requires beautifulsoup4") from exc
    soup = BeautifulSoup(_decode_text(path.read_bytes()), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()
    # Preserve heading structure for the heading-aware chunker.
    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            label = " ".join(heading.get_text(" ", strip=True).split())
            heading.replace_with(f"\n{'#' * level} {label}\n")
    text = normalize_text(soup.get_text("\n"))
    if not text:
        raise ExtractionError("The HTML file contains no readable text")
    return ExtractedDocument(pages=[PageText(None, text)], page_count=1)


def _extract_pdf(path: Path) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ExtractionError(
            "PDF extraction requires pypdf; install the base dependencies "
            "(pip install -e .)"
        ) from exc

    try:
        reader = PdfReader(str(path))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - keep the operator message clear
                raise ExtractionError("The PDF is password-protected") from exc
            if getattr(reader, "is_encrypted", False):
                raise ExtractionError("The PDF is password-protected")
        pages: List[PageText] = []
        warnings: List[str] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - one bad page is not fatal
                raw = ""
                warnings.append(f"page {index}: {type(exc).__name__}: {exc}")
            pages.append(PageText(index, normalize_text(raw)))
    except ExtractionError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises many parser errors
        raise ExtractionError(f"Could not parse PDF: {type(exc).__name__}: {exc}") from exc

    page_count = len(pages)
    total_chars = sum(len(p.text) for p in pages)
    average = total_chars / page_count if page_count else 0
    needs_ocr = page_count > 0 and average < _MIN_CHARS_PER_PAGE
    if page_count == 0:
        raise ExtractionError("The PDF has no pages")
    if not needs_ocr and total_chars == 0:
        needs_ocr = True
    if total_chars == 0:
        # Nothing to chunk; the caller records needs_ocr.  Returning empty
        # pages lets the service distinguish "scanned" from "broken".
        return ExtractedDocument(
            pages=pages,
            page_count=page_count,
            needs_ocr=True,
            warnings=warnings,
        )
    return ExtractedDocument(
        pages=pages,
        page_count=page_count,
        needs_ocr=needs_ocr,
        warnings=warnings,
    )
