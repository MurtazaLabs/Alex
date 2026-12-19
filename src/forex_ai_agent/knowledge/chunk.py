"""Deterministic, heading-aware chunking.

Token counts use a whitespace-token approximation: deterministic across
machines and independent of any tokenizer package.  The same extracted text
always produces byte-identical chunks, which is the S5 determinism gate.

Chunks retain the page number and the nearest heading so retrieval can cite
``file.pdf p.12 §Risk rules`` instead of an anonymous text blob.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from .extract import ExtractedDocument

__all__ = [
    "Chunk",
    "chunk_document",
    "estimate_tokens",
]

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_UNDERLINE = re.compile(r"^([=\-])\1{2,}\s*$")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(.+)$")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_WORD = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Whitespace tokens; a stable lower-bound proxy for model tokens."""
    return max(1, len(_WORD.findall(text or "")))


@dataclass(frozen=True)
class Chunk:
    """One citation-ready slice of a document."""

    chunk_index: int
    page: Optional[int]
    heading: Optional[str]
    text: str
    token_count: int


@dataclass(frozen=True)
class _Block:
    page: Optional[int]
    text: str
    tokens: int
    kind: str  # "heading" | "text"
    label: str = ""


def _heading(line: str) -> Optional[Tuple[int, str]]:
    """Return ``(level, label)`` when a line is a heading, else ``None``."""
    stripped = line.strip()
    match = _MD_HEADING.match(stripped)
    if match:
        return len(match.group(1)), match.group(2).strip()
    if _BULLET.match(stripped):
        return None
    words = stripped.split()
    if not words or len(words) > 12:
        return None
    if stripped.endswith((".", "?", "!", ";")):
        return None
    # ALL-CAPS section titles common in PDF extraction.
    if (
        stripped == stripped.upper()
        and any(ch.isalpha() for ch in stripped)
        and (len(words) >= 2 or len(stripped) >= 8)
        and 3 <= len(stripped) <= 80
    ):
        return 3, stripped.strip(":").strip()
    # Numbered section headings ("2.1 Position sizing").
    numbered = _NUMBERED.match(stripped)
    if numbered and 2 <= len(words) <= 12:
        return 3, stripped.strip(":").strip()
    return None


def _join_paragraph(lines: Iterable[str]) -> str:
    parts: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _BULLET.match(stripped):
            parts.append("\n" + stripped)
        else:
            parts.append((" " if parts else "") + stripped)
    return "".join(parts).strip()


def _build_blocks(extracted: ExtractedDocument) -> List[_Block]:
    blocks: List[_Block] = []

    def flush(paragraph: List[str], page: Optional[int]) -> None:
        if not paragraph:
            return
        text = _join_paragraph(paragraph)
        paragraph.clear()
        if text:
            blocks.append(_Block(page, text, estimate_tokens(text), "text"))

    for page in extracted.pages:
        lines = page.text.split("\n")
        paragraph: List[str] = []

        index = 0
        while index < len(lines):
            line = lines[index].rstrip()
            if not line.strip():
                flush(paragraph, page.page)
                index += 1
                continue
            # Setext heading: text underlined by === or ---.
            if (
                index + 1 < len(lines)
                and _UNDERLINE.match(lines[index + 1].strip())
                and not _BULLET.match(line)
            ):
                flush(paragraph, page.page)
                level = 1 if lines[index + 1].strip().startswith("=") else 2
                label = line.strip().strip(":").strip()
                if label:
                    blocks.append(
                        _Block(
                            page.page,
                            f"{'#' * level} {label}",
                            estimate_tokens(label) + 1,
                            "heading",
                            label[:255],
                        )
                    )
                index += 2
                continue
            heading = _heading(line)
            if heading is not None:
                flush(paragraph, page.page)
                level, label = heading
                blocks.append(
                    _Block(
                        page.page,
                        f"{'#' * level} {label}",
                        estimate_tokens(label) + 1,
                        "heading",
                        label[:255],
                    )
                )
                index += 1
                continue
            paragraph.append(line)
            index += 1
        flush(paragraph, page.page)
    return [block for block in blocks if block.text.strip()]


def _render(blocks: List[_Block], heading: Optional[str]) -> str:
    has_heading = any(block.kind == "heading" for block in blocks)
    parts: List[str] = []
    if heading and not has_heading:
        parts.append(heading)
    parts.extend(block.text.strip() for block in blocks if block.text.strip())
    return "\n\n".join(parts).strip()


def _overlap_tail(blocks: List[_Block], overlap_tokens: int) -> List[_Block]:
    if overlap_tokens <= 0:
        return []
    tail: List[_Block] = []
    total = 0
    for block in reversed(blocks):
        if block.kind == "heading":
            continue
        if total + block.tokens > overlap_tokens:
            break
        tail.insert(0, block)
        total += block.tokens
    return tail


def _split_oversized(
    text: str, max_tokens: int, overlap_tokens: int
) -> List[str]:
    words = _WORD.findall(text)
    if len(words) <= max_tokens:
        return [text.strip()] if text.strip() else []
    step = max(1, max_tokens - overlap_tokens)
    pieces: List[str] = []
    start = 0
    while start < len(words):
        piece = " ".join(words[start : start + max_tokens]).strip()
        if piece:
            pieces.append(piece)
        if start + max_tokens >= len(words):
            break
        start += step
    return pieces


def chunk_document(
    extracted: ExtractedDocument,
    *,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
) -> List[Chunk]:
    """Split an extraction into deterministic, heading-aware chunks."""
    max_tokens = max(50, int(max_tokens))
    overlap_tokens = max(0, min(int(overlap_tokens), max_tokens // 2))
    blocks = _build_blocks(extracted)
    if not blocks:
        return []

    chunks: List[Chunk] = []
    buffer: List[_Block] = []
    buffer_tokens = 0
    active_heading: Optional[str] = None

    def emit(current: List[_Block]) -> None:
        if not current or not any(b.kind == "text" for b in current):
            return
        text = _render(current, active_heading)
        if not text:
            return
        page = next(
            (b.page for b in current if b.kind == "text" and b.page is not None),
            None,
        )
        label = next(
            (b.label for b in reversed(current) if b.kind == "heading"),
            active_heading,
        )
        chunks.append(
            Chunk(
                chunk_index=len(chunks),
                page=page,
                heading=label,
                text=text,
                token_count=estimate_tokens(text),
            )
        )

    for block in blocks:
        if block.kind == "heading":
            if any(b.kind == "text" for b in buffer):
                emit(buffer)
                buffer = []
                buffer_tokens = 0
            active_heading = block.label or active_heading
            if buffer_tokens + block.tokens > max_tokens and buffer:
                buffer = []
                buffer_tokens = 0
            buffer.append(block)
            buffer_tokens += block.tokens
            continue

        if block.tokens > max_tokens:
            if any(b.kind == "text" for b in buffer):
                emit(buffer)
            buffer = []
            buffer_tokens = 0
            for piece in _split_oversized(block.text, max_tokens, overlap_tokens):
                piece_block = _Block(
                    block.page, piece, estimate_tokens(piece), "text"
                )
                emit([piece_block])
            continue

        if buffer_tokens + block.tokens > max_tokens and buffer:
            emit(buffer)
            tail = _overlap_tail(buffer, overlap_tokens)
            buffer = tail
            buffer_tokens = sum(b.tokens for b in tail)
            if buffer_tokens + block.tokens > max_tokens:
                buffer = []
                buffer_tokens = 0
        buffer.append(block)
        buffer_tokens += block.tokens

    emit(buffer)
    return chunks
