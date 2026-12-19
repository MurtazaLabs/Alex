"""S5 knowledge package: store, parse, chunk, embed, retrieve, propose.

The package is deliberately independent of the execution stack.  Importing
it must never give an agent a trading tool, a permission path or a mandate
mutation.
"""

from .backup import (
    BACKUP_FORMAT,
    BackupError,
    create_backup,
    create_backup_from_settings,
    list_backups,
    prune_backups,
    restore_backup,
)
from .chunk import Chunk, chunk_document, estimate_tokens
from .embed import (
    Embedder,
    HashingEmbedder,
    cosine_top_k,
    decode_vector,
    describe_embedder,
    encode_vector,
    get_embedder,
)
from .extract import ExtractedDocument, ExtractionError, extract_document
from .guard import (
    UNTRUSTED_CLOSE,
    UNTRUSTED_NOTE,
    UNTRUSTED_OPEN,
    format_untrusted_context,
    wrap_untrusted,
)
from .ingestion import (
    ALLOWED_TOOLS,
    FORBIDDEN_CAPABILITIES,
    INGESTOR_ROLE,
    DocumentIngestionAgent,
    run_ingestion_once,
)
from .obsidian import (
    INBOX_DIR,
    VAULT_SECTIONS,
    MirrorResult,
    ObsidianMirror,
    scan_inbox,
)
from .service import (
    DocumentIngestionError,
    IngestResult,
    action_to_dict,
    chunk_to_dict,
    document_stats,
    document_to_dict,
    get_document,
    ingest_document,
    list_documents,
    process_document,
    process_next_queued,
    propose_actions,
    reprocess_document,
    search_documents,
    set_instruction,
)
from .store import (
    ALLOWED_EXTENSIONS,
    KnowledgeStore,
    StoredFile,
    UploadRejected,
    mime_for_extension,
    sanitize_filename,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "ALLOWED_TOOLS",
    "BACKUP_FORMAT",
    "BackupError",
    "Chunk",
    "INBOX_DIR",
    "MirrorResult",
    "ObsidianMirror",
    "VAULT_SECTIONS",
    "DocumentIngestionAgent",
    "DocumentIngestionError",
    "Embedder",
    "ExtractedDocument",
    "ExtractionError",
    "FORBIDDEN_CAPABILITIES",
    "HashingEmbedder",
    "INGESTOR_ROLE",
    "IngestResult",
    "KnowledgeStore",
    "StoredFile",
    "UNTRUSTED_CLOSE",
    "UNTRUSTED_NOTE",
    "UNTRUSTED_OPEN",
    "UploadRejected",
    "action_to_dict",
    "chunk_document",
    "chunk_to_dict",
    "cosine_top_k",
    "create_backup",
    "create_backup_from_settings",
    "decode_vector",
    "describe_embedder",
    "document_stats",
    "document_to_dict",
    "encode_vector",
    "estimate_tokens",
    "extract_document",
    "format_untrusted_context",
    "get_document",
    "get_embedder",
    "ingest_document",
    "list_backups",
    "list_documents",
    "mime_for_extension",
    "process_document",
    "process_next_queued",
    "propose_actions",
    "prune_backups",
    "reprocess_document",
    "restore_backup",
    "run_ingestion_once",
    "sanitize_filename",
    "scan_inbox",
    "search_documents",
    "set_instruction",
    "wrap_untrusted",
]
