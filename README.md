# Alex — Forex AI Agent

Alex is a deterministic forex research, paper-trading and execution system.
The LLM proposes, explains and narrates. Deterministic code owns sizing,
stops, risk limits, signal validation and every execution gate.

## Architecture

| Layer | Where | Responsibility |
|---|---|---|
| Agent core | `src/forex_ai_agent/agent/` | Conversational agent, confirmed tool calls, memory, research director and plans; `alex-ui/` is the browser SPA |
| Market intelligence | `pipeline.py`, `data/`, `news/`, `analysis/` | Feed chain, market structure, indicators, signal rules and news state |
| Research engine | `agent/director.py`, `agent/hypothesis_gen.py`, `agent/experiments.py`, `agent/experiment_selector.py`, `agent/research_plan.py`, `agent/research_lessons.py`, `agent/research_graph.py`, `agent/probation_promotion.py`, `agent/robustness.py`, `agent/overfit.py`, `autonomy/`, `research/briefs.py` | Hypotheses, queued experiments, backtest gates, strategy versions, probation, promotion and lessons |
| Quant engine | `strategy/`, `backtest/`, `analysis/signal_rules/`, `analysis/indicators/`, `strategies/` | Strategy specs, versioning, A/B tests, walk-forward and backtests |
| Knowledge engine | `knowledge/`, `agent/report_gen.py`, `agent/memory.py` | Document store, extraction, chunking, local embeddings, citations, proposals, Obsidian mirror and backups |
| Risk and governance | `execution/risk_mandate.py`, `execution/policy.py`, `execution/governor.py`, `execution/live/`, `core/permission_manager.py`, `core/capabilities.py` | Machine-readable mandate, permission floors, policy caps, kill switch, live window and audit |
| Execution and evaluation | `paper/`, `brokers/`, `execution/`, `instruments/`, `ops/` | Paper ledger, broker adapters, instrument specs, flatten paths, daily reports and reconciliation |

The old multi-agent research package, generic orchestrator and placeholder
specialist agents are retired. The active research path is the persisted
queue in `agent/` and `autonomy/`.

## Permission levels

| Level | Capability |
|---|---|
| 0 | Observe and research |
| 1 | Market monitoring and research actions |
| 2 | Signal preparation |
| 3 | Paper trading |
| 4 | Live trading — disabled by default and gated by explicit human approval |

## Quick start

Python 3.11 is required.

```bash
.venv311\Scripts\python -m pip install -e ".[dev,feeds]"
```

Start the API and the Alex UI together:

```bash
run_api.bat
```

Open `http://localhost:8000`. The same server exposes the JSON API under
`/api`, WebSocket at `/ws`, and the `alex-ui/` single-page app at `/`.

Use the command-line interface with local SQLite:

```bash
.venv311\Scripts\python -m forex_ai_agent.cli
```

The feed chain is `mt5 -> yahoo -> twelvedata -> mock`. Configure `MT5_*` in
`.env` for the broker feed. See
`docs/Forex docmentation/MT5_CONNECTION_GUIDE.md` for the setup guide.

Docker Compose can start PostgreSQL, Redis and the API:

```bash
docker compose up --build
```

## Autonomy and knowledge

**S4 autonomy director.** `agent/director.py` owns the research queue and
cycles. `autonomy/director_schedule.py` evaluates named triggers with a
reason on every decision. `autonomy/paper_bridge.py` turns real closed H1
bars into instrument-sized paper trades in `paper_trades`, with SL/TP,
weekend flatten, duplicate refusal and risk caps. Paper autonomy is opt-in:
set `DIRECTOR_ENABLED=true` in `.env`; the loop is capped at permission level
3, and the kill switch and permission floors still apply. No live order path
exists in the bridge. See
`docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md`.

**S5 knowledge engine.** `knowledge/` stores uploaded files by content hash,
extracts text, chunks by heading, embeds locally with an honest lexical
fallback, and answers searches with citations. Ingestion writes proposals
only. Retrieved text is wrapped as untrusted data and cannot grant
permissions or place orders. The Obsidian mirror is one-way, and backups
include checksummed restore with traversal and size checks. See the S5 record
in `docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md`.

**S6 two chats.** Alex has two separate chat modes with separate persisted
threads. Operator (`POST /api/alex/agent/chat`) keeps the tool loop and
confirmations. Advisor (`POST /api/advisor/chat`) is read-only: it retrieves
indexed documents first, wraps the text as untrusted data, cites the source,
and has no tool, broker or state-changing path. The request cannot choose a
mode; each endpoint fixes its own mode. The Chat page has an Operator/Advisor
toggle and renders citations. See the S6 record in
`docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md`.

**S7 subagents.** `agent/subagents.py` runs a persisted `agent_tasks` queue
with at most three workers, five least-privilege roles (`ingestor`,
`researcher`, `backtester`, `analyst`, `ops`), explicit action allowlists and
global forbidden actions (no live orders, permission changes, mandate edits or
audit writes). Each task inherits only a subset of the caller's permission
level and has token, step and time budgets. The Operator chat has a
`delegate_subagent_task` tool to queue work for an allowed role and a
`get_subagent_task` tool to check status and summarize a completed result;
other orchestrators call `delegate_task`. Built-in role handlers dispatch safe
backtests, research tools, read-only analyst queries, ops health/reconcile/
drill/backup/vault actions, and document ingestion. Operators can inspect tasks
(`GET /api/alex/tasks`), cancel one or all, and resume tasks interrupted by a
restart (`running` becomes `interrupted` at startup). Delegations and outcomes
write to the activity feed. See the S7 record in
`docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md`.

## Safety

- The LLM never controls order size, stops, limits or execution.
- `ALEX_TRADING_MANDATE.md` is the human mandate. Its machine-readable form is
  `execution/risk_mandate.py`; `PolicyCaps`, `LiveCaps`, the execution policy
  and the governor reference it.
- Default operation is paper or observe. Live trading needs permission level
  4, explicit human sign-off and the live window checks.
- Every autonomous action or skip writes a readable reason to the activity
  feed. The kill switch and risk trips fail closed.

## Tests and development

```bash
.venv311\Scripts\python -m pytest
.venv311\Scripts\python -m ruff check src tests
.venv311\Scripts\python -m black --check src tests
```

## Documentation

- `ALEX_TRADING_MANDATE.md` — approved risk and autonomy mandate
- `docs/Forex docmentation/ALEX_NEXT_PHASE_PLAN.md` — S0–S7 delivery record and next stages
- `docs/Forex docmentation/ALEX_FULL_AUTONOMY_PLAN.md` — full autonomy design
- `docs/Forex docmentation/ALEX_RESEARCH_ROADMAP.md` — research roadmap
- `docs/Forex docmentation/ALEX_STAGE_E_PLAN.md` — staged live execution plan
