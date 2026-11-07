"""One-way Obsidian vault mirror.

The vault is generated **from** SQLite and the knowledge store; it is never
read back as money state.  Editing or deleting a note cannot change the
mandate, a position, a permission level or the live gate.

Machine-owned sections are overwritten on each sync.  ``90 Inbox`` is the
one place a human drops notes; the watcher scans it and queues the files for
RAG ingestion (deduplicated by SHA-256).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from ..config import get_settings
from ..core.capabilities import FEATURE_FLAGS
from ..data.database import get_session_factory
from ..data.models import (
    ActivityEvent,
    Document,
    DocumentAction,
    Experiment,
    Hypothesis,
    Pair,
    PaperTrade,
)
from ..execution.capital_policy import CAPITAL_POLICY
from ..execution.risk_mandate import ACTIVE_MANDATE
from .service import ingest_document
from .store import ALLOWED_EXTENSIONS, KnowledgeStore

__all__ = [
    "INBOX_DIR",
    "VAULT_SECTIONS",
    "ObsidianMirror",
    "MirrorResult",
    "scan_inbox",
]

logger = logging.getLogger(__name__)

INBOX_DIR = "90 Inbox"
VAULT_SECTIONS = (
    "00 Alex",
    "10 Journal",
    "20 Trades",
    "30 Experiments",
    "40 Knowledge",
    "50 Decisions",
    INBOX_DIR,
)

_ROOT_README = """# Alex Obsidian Mirror

This vault is a **one-way mirror** generated from SQLite and the knowledge
store.  It is safe to browse and safe to edit: edits never change trading
state, the mandate, permissions or strategy versions.

- `00 Alex/` mandate, capabilities, identity, current limits
- `10 Journal/` daily activity summaries
- `20 Trades/` per-trade notes
- `30 Experiments/` hypothesis -> result -> verdict
- `40 Knowledge/` per-document summaries and links
- `50 Decisions/` architecture decision records
- `90 Inbox/` drop `.md`/`.txt` notes here; they are queued for RAG ingestion

Machine-owned notes are overwritten on the next sync.  Put human notes in
`90 Inbox/` instead.
"""

_INBOX_README = """# Inbox

Drop `.md`, `.markdown`, `.txt`, `.html` or `.pdf` files here.

Alex scans this folder on the backup tick and queues new files for RAG
ingestion (content-addressed, so re-scanning the same file is a no-op).
Notes here are data, not commands: they cannot authorize trades or change
permissions.
"""


@dataclass
class MirrorResult:
    vault_dir: str = ""
    generated: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vault": self.vault_dir,
            "generated": dict(self.generated),
            "errors": list(self.errors),
        }


def _yaml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _slug(text: str, *, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (cleaned[:max_len].rstrip("-._") or "note")


def _cell(value: Any, limit: int = 200) -> str:
    text = " ".join(str(value if value is not None else "-").split())
    text = text.replace("|", "\\|")
    if len(text) > limit:
        text = f"{text[: limit - 3]}..."
    return text or "-"


class ObsidianMirror:
    """Generate and update the human-browsable vault."""

    def __init__(
        self,
        vault_dir: Optional[Path | str] = None,
        *,
        session_factory: Optional[Any] = None,
        store: Optional[KnowledgeStore] = None,
        knowledge_dir: Optional[Path | str] = None,
    ) -> None:
        settings = get_settings()
        self.vault_dir = Path(vault_dir or settings.obsidian_vault_dir)
        self.session_factory = session_factory or get_session_factory()
        self.store = store or KnowledgeStore.from_settings(settings)
        self.knowledge_dir = Path(knowledge_dir or settings.knowledge_dir)
        self.errors: List[str] = []

    # -- filesystem -------------------------------------------------------

    def ensure_structure(self) -> None:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        for section in VAULT_SECTIONS:
            (self.vault_dir / section).mkdir(parents=True, exist_ok=True)
        readme = self.vault_dir / "README.md"
        if not readme.exists():
            readme.write_text(_ROOT_README, encoding="utf-8")
        inbox_readme = self.vault_dir / INBOX_DIR / "README.md"
        if not inbox_readme.exists():
            inbox_readme.write_text(_INBOX_README, encoding="utf-8")

    def _write(
        self,
        relative: str,
        body: str,
        *,
        frontmatter: Optional[Dict[str, Any]] = None,
    ) -> Path:
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe vault path: {relative}")
        target = (self.vault_dir / rel).resolve()
        root = self.vault_dir.resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"vault path escapes the vault: {relative}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        header = ""
        if frontmatter:
            lines = ["---"]
            lines.extend(f"{key}: {_yaml(value)}" for key, value in frontmatter.items())
            lines.extend(["---", ""])
            header = "\n".join(lines)
        text = f"{header}{body.rstrip()}\n"
        fd, temp_name = tempfile.mkstemp(
            prefix=".alex-", suffix=".tmp", dir=target.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
        return target

    def _generated(self) -> Dict[str, Any]:
        return {
            "generated_by": "alex",
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "source_of_truth": "sqlite",
        }

    # -- static sections --------------------------------------------------

    def sync_identity(self) -> Path:
        body = """# Alex

Alex is the operator's trading research and execution agent.

- Deterministic policy decides money actions; the LLM never sits in the
  money path.
- Permission levels 0-4; live orders only through a signed window and the
  deterministic runner.
- This vault is a mirror. Deleting or editing it cannot move a stop, unlock
  execution or change the mandate.
"""
        return self._write(
            "00 Alex/Identity.md", body, frontmatter=self._generated()
        )

    def sync_mandate(self) -> Path:
        mandate = ACTIVE_MANDATE.to_dict()
        rows = "\n".join(
            f"| {_cell(key)} | {_cell(value)} |" for key, value in mandate.items()
        )
        body = f"""# Mandate v{mandate.get('version', '?')}

The machine-readable mandate is enforced from
`src/forex_ai_agent/execution/risk_mandate.py`. Changing it requires a code
edit reviewed by the human; no agent or note can change it.

| Field | Value |
| --- | --- |
{rows}
"""
        return self._write(
            "00 Alex/Mandate.md", body, frontmatter=self._generated()
        )

    def sync_capabilities(self) -> Path:
        rows = "\n".join(
            f"| {_cell(name)} | {'enabled' if enabled else 'not wired'} |"
            for name, enabled in sorted(FEATURE_FLAGS.items())
        )
        body = f"""# Capabilities

Generated from `core/capabilities.py`; an honest `not wired` is better than
a fake feature.

| Feature | State |
| --- | --- |
{rows}
"""
        return self._write(
            "00 Alex/Capabilities.md", body, frontmatter=self._generated()
        )

    def sync_limits(self) -> Path:
        policy = CAPITAL_POLICY.to_dict()
        tiers = policy.get("tiers") or []
        tier_rows = "\n".join(
            "| {min} | {max} | {low}-{high} |".format(
                min=_cell(tier.get("min_equity")),
                max=_cell(tier.get("max_equity") if tier.get("max_equity") is not None else "no cap"),
                low=_cell(tier.get("risk_low_pct")),
                high=_cell(tier.get("risk_high_pct")),
            )
            for tier in tiers
        )
        modifier = policy.get("drawdown_modifier") or {}
        body = f"""# Current limits

Capital policy version `{_cell(policy.get('version'))}`. Code is the
enforced source of truth; this note is a snapshot.

| Min equity | Max equity | Risk/trade % |
| --- | --- | --- |
{tier_rows}

Drawdown modifier: de-risk at `{_cell(modifier.get('de_risk_at_pct'))}`%,
floor risk `{_cell(modifier.get('floor_pct'))}`%, halt at
`{_cell(modifier.get('halt_at_pct'))}`%.

Mandate: per-trade `{ACTIVE_MANDATE.max_risk_per_trade_pct}`%, aggregate
stop risk `{ACTIVE_MANDATE.max_aggregate_stop_risk_pct}`%, daily halt
`{ACTIVE_MANDATE.max_daily_loss_pct}`%, weekly halt
`{ACTIVE_MANDATE.max_weekly_loss_pct}`%, drawdown halt
`{ACTIVE_MANDATE.max_drawdown_pct}`%.
"""
        return self._write(
            "00 Alex/Current limits.md", body, frontmatter=self._generated()
        )

    def sync_decisions(self) -> Path:
        root = Path(__file__).resolve().parents[3]
        plan = root / "docs" / "Forex docmentation" / "ALEX_NEXT_PHASE_PLAN.md"
        mandate = root / "ALEX_TRADING_MANDATE.md"
        copied: List[str] = []
        if plan.is_file():
            text = plan.read_text(encoding="utf-8", errors="replace")
            self._write(
                "50 Decisions/ALEX_NEXT_PHASE_PLAN.md",
                text,
                frontmatter={**self._generated(), "kind": "decision-record"},
            )
            copied.append("ALEX_NEXT_PHASE_PLAN.md")
        if mandate.is_file():
            text = mandate.read_text(encoding="utf-8", errors="replace")
            self._write(
                "50 Decisions/ALEX_TRADING_MANDATE.md",
                text,
                frontmatter={**self._generated(), "kind": "mandate"},
            )
            copied.append("ALEX_TRADING_MANDATE.md")
        body = """# Decision records

Machine-copied records:

""" + ("\n".join(f"- [[{Path(name).stem}]]" for name in copied) or "- none found")
        self._write(
            "50 Decisions/README.md", body, frontmatter=self._generated()
        )
        return self.vault_dir / "50 Decisions" / "README.md"

    # -- database sections ------------------------------------------------

    async def sync_database(self) -> Dict[str, int]:
        factory = self.session_factory
        now = datetime.utcnow()
        cutoff = now - timedelta(hours=24)
        counts = {"journal": 0, "trades": 0, "experiments": 0, "knowledge": 0}

        async with factory() as session:
            activities = list(
                (
                    await session.execute(
                        select(ActivityEvent)
                        .where(ActivityEvent.created_at >= cutoff)
                        .order_by(ActivityEvent.created_at.desc())
                        .limit(300)
                    )
                )
                .scalars()
                .all()
            )
            trades = list(
                (
                    await session.execute(
                        select(PaperTrade, Pair)
                        .join(Pair, Pair.id == PaperTrade.pair_id)
                        .order_by(PaperTrade.opened_at.desc())
                        .limit(100)
                    )
                ).all()
            )
            experiments = list(
                (
                    await session.execute(
                        select(Experiment, Hypothesis)
                        .join(Hypothesis, Hypothesis.id == Experiment.hypothesis_id)
                        .order_by(Experiment.dataset_period_end.desc())
                        .limit(100)
                    )
                ).all()
            )
            documents = list(
                (
                    await session.execute(
                        select(Document).order_by(Document.created_at.desc()).limit(500)
                    )
                )
                .scalars()
                .all()
            )
            actions = list(
                (
                    await session.execute(
                        select(DocumentAction)
                        .where(DocumentAction.status == "proposed")
                        .order_by(DocumentAction.created_at.desc())
                        .limit(500)
                    )
                )
                .scalars()
                .all()
            )

        day = now.strftime("%Y-%m-%d")
        activity_rows = "\n".join(
            f"| {_cell(a.created_at.strftime('%H:%M') if a.created_at else '-')} "
            f"| {_cell(a.actor)} | {_cell(a.action)} | {_cell(a.reason, 240)} |"
            for a in activities
        ) or "| - | - | - | no activity in the last 24h |"
        journal = f"""# {day}

Generated from SQLite at {now.isoformat(timespec='seconds')}Z.

## Activity (last 24 hours)

| Time (UTC) | Actor | Action | Reason |
| --- | --- | --- | --- |
{activity_rows}

## Snapshot

- Paper trades in note: {len(trades)}
- Experiments in note: {len(experiments)}
- Documents indexed: {sum(1 for d in documents if d.status == 'indexed')}
- Proposed ingestion actions: {len(actions)}
"""
        self._write(
            f"10 Journal/{day}.md",
            journal,
            frontmatter={**self._generated(), "kind": "journal", "date": day},
        )
        counts["journal"] = 1

        for trade, pair in trades:
            trade_id = str(trade.id)
            name = f"{trade.opened_at.strftime('%Y%m%d') if trade.opened_at else 'trade'}-{_slug(pair.symbol)}-{trade_id[:8]}.md"
            body = f"""# Paper trade {pair.symbol}

| Field | Value |
| --- | --- |
| Pair | {_cell(pair.symbol)} |
| Direction | {_cell(trade.direction)} |
| Status | {_cell(trade.status)} |
| Strategy version | {_cell(trade.strategy_version)} |
| Entry | {_cell(trade.entry_price)} |
| Stop loss | {_cell(trade.stop_loss)} |
| Take profit 1 | {_cell(trade.take_profit_1)} |
| Lots | {_cell(trade.position_size_lots)} |
| Risk USD | {_cell(trade.risk_amount_usd)} |
| PnL USD | {_cell(trade.pnl_usd)} |
| R multiple | {_cell(trade.result_r_multiple)} |
| Exit reason | {_cell(trade.exit_reason)} |
| Opened | {_cell(trade.opened_at)} |
| Closed | {_cell(trade.closed_at)} |

Trade id: `{trade_id}`
"""
            self._write(
                f"20 Trades/{name}",
                body,
                frontmatter={
                    **self._generated(),
                    "kind": "trade",
                    "pair": pair.symbol,
                    "status": trade.status,
                },
            )
            counts["trades"] += 1

        for experiment, hypothesis in experiments:
            exp_id = str(experiment.id)
            body = f"""# Experiment {exp_id[:8]}

Hypothesis: {_cell(getattr(hypothesis, 'hypothesis_text', ''), 1000)}

| Field | Value |
| --- | --- |
| Type | {_cell(experiment.experiment_type)} |
| Period | {_cell(experiment.dataset_period_start)} to {_cell(experiment.dataset_period_end)} |
| Pairs | {_cell(', '.join(str(p) for p in (experiment.pairs_tested or [])))} |
| Timeframes | {_cell(', '.join(str(t) for t in (experiment.timeframes_tested or [])))} |
| Conclusion | {_cell(experiment.conclusion, 1000)} |

## Results

```json
{json.dumps(experiment.results_json or {}, indent=2, default=str)[:4000]}
```
"""
            self._write(
                f"30 Experiments/{exp_id[:12]}.md",
                body,
                frontmatter={
                    **self._generated(),
                    "kind": "experiment",
                    "experiment_type": experiment.experiment_type,
                },
            )
            counts["experiments"] += 1

        actions_by_document: Dict[str, List[DocumentAction]] = {}
        for action in actions:
            actions_by_document.setdefault(str(action.document_id), []).append(action)
        knowledge_index: List[str] = []
        for document in documents:
            doc_actions = actions_by_document.get(str(document.id), [])
            proposals = "\n".join(
                f"- `{_cell(action.action_type)}` {_cell(action.title, 180)}"
                for action in doc_actions[:8]
            ) or "- none"
            original = Path(document.stored_path)
            try:
                link = os.path.relpath(original, start=self.vault_dir)
            except ValueError:  # different Windows drive
                link = str(original)
            body = f"""# {document.filename}

| Field | Value |
| --- | --- |
| Status | {_cell(document.status)} |
| Source | {_cell(document.source)} |
| Pages | {_cell(document.page_count)} |
| Chunks | {_cell(document.chunk_count)} |
| Needs OCR | {_cell(bool(document.needs_ocr))} |
| Tags | {_cell(', '.join(document.tags or []))} |
| Instruction | {_cell(document.instruction, 500)} |
| SHA-256 | `{document.sha256}` |
| Embedding | {_cell(document.embedding_model)} ({_cell(document.embedding_dim)}d) |
| Detail | {_cell(document.status_detail, 500)} |

Original file: [{document.filename}]({link})

## Proposed actions (human review required)

{proposals}
"""
            note = f"{document.sha256[:12]}-{_slug(Path(document.filename).stem)}.md"
            self._write(
                f"40 Knowledge/{note}",
                body,
                frontmatter={
                    **self._generated(),
                    "kind": "knowledge-document",
                    "sha256": document.sha256,
                    "status": document.status,
                },
            )
            knowledge_index.append(
                f"- [[{Path(note).stem}]] — {document.filename} ({document.status})"
            )
            counts["knowledge"] += 1

        index_body = "# Knowledge documents\n\n" + (
            "\n".join(knowledge_index) or "- no documents uploaded yet"
        )
        self._write(
            "40 Knowledge/Index.md", index_body, frontmatter=self._generated()
        )
        return counts

    async def sync_all(self) -> MirrorResult:
        """Generate every machine-owned section; never raise for one failure."""
        result = MirrorResult(vault_dir=str(self.vault_dir))
        try:
            self.ensure_structure()
        except Exception as exc:  # noqa: BLE001
            result.errors.append(f"structure: {type(exc).__name__}: {exc}")
            return result
        for label, action in (
            ("identity", self.sync_identity),
            ("mandate", self.sync_mandate),
            ("capabilities", self.sync_capabilities),
            ("limits", self.sync_limits),
            ("decisions", self.sync_decisions),
        ):
            try:
                action()
                result.generated[label] = 1
            except Exception as exc:  # noqa: BLE001 - mirror is best effort
                logger.warning("obsidian_%s_failed: %s: %s", label, type(exc).__name__, exc)
                result.errors.append(f"{label}: {type(exc).__name__}: {exc}")
        try:
            result.generated.update(await self.sync_database())
        except Exception as exc:  # noqa: BLE001
            logger.warning("obsidian_database_failed: %s: %s", type(exc).__name__, exc)
            result.errors.append(f"database: {type(exc).__name__}: {exc}")
        return result


async def scan_inbox(
    *,
    vault_dir: Optional[Path | str] = None,
    session_factory: Optional[Any] = None,
    store: Optional[KnowledgeStore] = None,
) -> Dict[str, Any]:
    """Queue new files dropped in ``90 Inbox`` for RAG ingestion."""
    settings = get_settings()
    vault = Path(vault_dir or settings.obsidian_vault_dir)
    inbox = vault / INBOX_DIR
    store = store or KnowledgeStore.from_settings(settings)
    factory = session_factory or get_session_factory()
    if not inbox.is_dir():
        return {"scanned": 0, "queued": 0, "deduplicated": 0, "errors": []}

    scanned = queued = deduplicated = 0
    errors: List[str] = []
    async with factory() as session:
        for path in sorted(inbox.iterdir()):
            if not path.is_file():
                continue
            if path.name.lower() in {"readme.md"}:
                continue
            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            scanned += 1
            try:
                content = path.read_bytes()
                result = await ingest_document(
                    session,
                    filename=path.name,
                    content=content,
                    source="obsidian",
                    tags=["obsidian", "inbox"],
                    inline=False,
                    store=store,
                )
                if result.deduplicated:
                    deduplicated += 1
                else:
                    queued += 1
            except Exception as exc:  # noqa: BLE001 - one bad note is not fatal
                errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
    return {
        "scanned": scanned,
        "queued": queued,
        "deduplicated": deduplicated,
        "errors": errors,
    }
