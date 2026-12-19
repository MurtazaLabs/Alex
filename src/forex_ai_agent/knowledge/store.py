"""Immutable content-addressed document store with upload validation.

Files live under ``<knowledge_dir>/files/<sha256>.<ext>`` — never inside a
web root.  Docker-style content addressing makes duplicate uploads cheap and
guarantees the bytes behind a citation cannot change after ingestion.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

__all__ = [
    "ALLOWED_EXTENSIONS",
    "KnowledgeStore",
    "StoredFile",
    "UploadRejected",
    "default_max_bytes",
    "mime_for_extension",
    "sanitize_filename",
]

#: Deliberately small allowlist.  DOCX/OCR are later slices; unknown types
#: fail closed instead of being stored and mis-parsed.
ALLOWED_EXTENSIONS: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
}

DEFAULT_MAX_BYTES = 25 * 1024 * 1024
_MAX_STEM = 100

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()\-]+")
_SPACES = re.compile(r"\s+")
_PDF_MAGIC = b"%PDF-"


class UploadRejected(ValueError):
    """An upload failed validation; the message is safe to show a human."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def default_max_bytes(max_upload_mb: int = 25) -> int:
    return max(1, int(max_upload_mb)) * 1024 * 1024


def mime_for_extension(extension: str) -> str:
    ext = extension.lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    return ALLOWED_EXTENSIONS.get(ext, "application/octet-stream")


def _split_extension(filename: str) -> str:
    name = filename.strip()
    if "." not in name:
        return ""
    return f".{name.rsplit('.', 1)[1].lower()}"


def sanitize_filename(raw: str) -> str:
    """Return a display-safe basename, or raise ``UploadRejected``.

    Both slash styles are treated as path separators, control characters are
    removed, and the extension is preserved while the stem is bounded.  The
    result never contains ``..`` or a directory component.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise UploadRejected("A filename is required")
    name = unicodedata.normalize("NFKC", raw)
    name = name.replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch >= " " and ch != "\x7f").strip()
    if not name or name in {".", ".."}:
        raise UploadRejected("The filename is not usable")
    name = name.strip(" .")
    if not name:
        raise UploadRejected("The filename is not usable")
    name = _SPACES.sub(" ", _SAFE_NAME.sub("_", name)).strip()
    extension = _split_extension(name)
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UploadRejected(
            f"Unsupported file type {extension or '(none)'}; allowed: {allowed}"
        )
    stem = name[: -len(extension)] if extension else name
    stem = stem.strip(" ._") or "document"
    if len(stem) > _MAX_STEM:
        stem = stem[:_MAX_STEM].rstrip(" ._") or "document"
    return f"{stem}{extension}"


def _validate_content(extension: str, content: bytes, filename: str) -> None:
    if not content:
        raise UploadRejected("The file is empty")
    if b"\x00" in content and extension != ".pdf":
        raise UploadRejected("The file looks binary; only text formats are accepted")
    if extension == ".pdf" and not content.startswith(_PDF_MAGIC):
        raise UploadRejected("The file does not look like a PDF (missing %PDF header)")
    if extension in {".html", ".htm"}:
        head = content[:4096].lstrip().lower()
        if not (head.startswith(b"<!doctype") or head.startswith(b"<html") or b"<html" in head):
            # Be permissive: an HTML fragment is still text and bs4 handles it.
            pass
    if extension == ".pdf" and len(content) < 64:
        raise UploadRejected("The PDF is too small to be valid")


@dataclass(frozen=True)
class StoredFile:
    """Result of a successful, validated save."""

    sha256: str
    filename: str
    extension: str
    mime_type: str
    size_bytes: int
    path: Path


@dataclass
class KnowledgeStore:
    """Content-addressed file store rooted outside the web root."""

    root: Path
    max_bytes: int = DEFAULT_MAX_BYTES

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.files_dir = self.root / "files"
        self.max_bytes = int(self.max_bytes)

    @classmethod
    def from_settings(cls, settings: Optional[object] = None) -> KnowledgeStore:
        if settings is None:
            from ..config import get_settings

            settings = get_settings()
        return cls(
            root=Path(str(getattr(settings, "knowledge_dir", "data/knowledge"))),
            max_bytes=default_max_bytes(
                int(getattr(settings, "knowledge_max_upload_mb", 25))
            ),
        )

    def ensure(self) -> None:
        self.files_dir.mkdir(parents=True, exist_ok=True)

    def save(self, *, filename: str, content: bytes) -> StoredFile:
        """Validate and atomically persist one upload.

        The returned path is content-addressed; saving the same bytes twice
        is idempotent and never rewrites the first copy.
        """
        clean = sanitize_filename(filename)
        extension = _split_extension(clean)
        size = len(content)
        if size <= 0:
            raise UploadRejected("The file is empty")
        if size > self.max_bytes:
            limit_mb = self.max_bytes / (1024 * 1024)
            raise UploadRejected(
                f"File is {size / (1024 * 1024):.1f} MB; the limit is "
                f"{limit_mb:.0f} MB",
                status_code=413,
            )
        _validate_content(extension, content, clean)

        digest = hashlib.sha256(content).hexdigest()
        self.ensure()
        target = self.files_dir / f"{digest}{extension}"
        if target.exists():
            if target.stat().st_size != size:
                raise UploadRejected(
                    "The content-addressed file exists with a different size; "
                    "refusing to overwrite immutable storage",
                    status_code=409,
                )
        else:
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{digest[:12]}-", suffix=".tmp", dir=self.files_dir
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, target)
            finally:
                if os.path.exists(temp_name):
                    try:
                        os.unlink(temp_name)
                    except OSError:
                        pass
        return StoredFile(
            sha256=digest,
            filename=clean,
            extension=extension,
            mime_type=mime_for_extension(extension),
            size_bytes=size,
            path=target,
        )

    def path_for(self, sha256: str, extension: str) -> Path:
        return self.files_dir / f"{sha256}{extension}"

    def resolve(self, stored_path: str, *, sha256: str = "", extension: str = "") -> Path:
        """Resolve a stored path while refusing anything outside ``files/``.

        Older rows may hold an absolute path; both absolute and relative
        forms are accepted, but the resolved file must stay under
        ``files_dir``.
        """
        files_root = self.files_dir.resolve()
        candidate = Path(stored_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(files_root)
        except ValueError:
            if sha256:
                return self.path_for(sha256, extension).resolve()
            raise UploadRejected(
                "Stored document path escapes the knowledge store",
                status_code=409,
            ) from None
        return resolved

    def exists(self, sha256: str, extension: str) -> bool:
        return self.path_for(sha256, extension).is_file()
