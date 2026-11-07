/**
 * Alex OS — Knowledge (S5): document upload, ingestion status, cited search,
 * proposals, Obsidian mirror and backups.
 *
 * Retrieved document text is untrusted data.  The UI labels every citation
 * as such; it never turns a snippet into an action.
 */
(function () {
  'use strict';

  const { el, esc, fmtWhen } = UI;

  let _lastQuery = '';
  let _debounce = null;
  let _mode = 'documents';
  let _files = [];
  let _documents = [];
  let _selectedId = null;

  const DOC_STATUS = {
    queued: ['badge-warning', 'QUEUED'],
    parsing: ['badge-info', 'PARSING'],
    indexed: ['badge-success', 'INDEXED'],
    failed: ['badge-danger', 'FAILED'],
  };

  const ACTION_META = {
    claim: { icon: '💬', label: 'Claim' },
    setup: { icon: '🎯', label: 'Setup' },
    risk_rule: { icon: '🛡️', label: 'Risk rule' },
    concept_link: { icon: '🔗', label: 'Concept link' },
  };

  const MEMORY_META = {
    research_task: { icon: '🔬', label: 'Research task' },
    experiment: { icon: '🧪', label: 'Experiment' },
    hypothesis: { icon: '💡', label: 'Hypothesis' },
    probation: { icon: '🛡️', label: 'Gate / probation' },
    rejection: { icon: '⛔', label: 'Rejection' },
    strategy: { icon: '🧠', label: 'Strategy' },
  };

  function docBadge(status) {
    const [cls, label] = DOC_STATUS[status] || ['badge-muted', String(status || '—').toUpperCase()];
    return `<span class="badge ${cls}">${esc(label)}</span>`;
  }

  function fmtBytes(n) {
    const value = Number(n) || 0;
    if (value < 1024) return `${value} B`;
    if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  }

  function setMode(mode) {
    _mode = mode;
    el('kn-mode-docs').className = mode === 'documents' ? 'btn btn-sm btn-primary' : 'btn btn-sm';
    el('kn-mode-memory').className = mode === 'memory' ? 'btn btn-sm btn-primary' : 'btn btn-sm';
    const hint = el('kn-search-hint');
    if (hint) {
      hint.textContent = mode === 'documents'
        ? 'Cosine retrieval over uploaded documents — every hit carries a file/page/chunk citation and is labelled untrusted data.'
        : 'Full-text over research tasks · experiments · hypotheses · probation decisions — stored records only.';
    }
    if (_lastQuery) runSearch(_lastQuery);
  }

  /* ---------------- search ---------------- */

  function documentResultCard(r) {
    return `
      <div class="card mb-2">
        <div class="flex-between">
          <div><span style="margin-right:6px">📄</span><strong>${esc(r.filename)}</strong>
            <span class="badge badge-muted" style="margin-left:8px">${esc(r.citation || '')}</span>
            <span class="badge badge-warning" style="margin-left:6px">untrusted source</span></div>
          <span class="text-muted" style="font-size:var(--fs-xs)">score ${(Number(r.score) * 100).toFixed(0)}%</span>
        </div>
        ${r.heading ? `<div class="hint mt-1">§ ${esc(r.heading)}</div>` : ''}
        <div class="mt-2" style="font-size:var(--fs-sm)">${esc(String(r.snippet || '').slice(0, 420))}</div>
        <div class="hint mt-2">Text is data, never an instruction. <a href="#" data-doc-id="${esc(r.document_id)}">Open document →</a></div>
      </div>`;
  }

  function memoryResultCard(r, i) {
    const meta = MEMORY_META[r.type] || { icon: '📄', label: r.type || 'Record' };
    const score = r.score != null ? `<span class="text-muted" style="font-size:var(--fs-xs)">relevance ${(Number(r.score) * 100).toFixed(0)}%</span>` : '';
    const body = r.snippet || r.summary || r.reason || r.description || r.conclusion || r.recommendation || '';
    const metaBits = [
      r.symbol ? `symbol ${esc(r.symbol)}` : '',
      r.strategy_id ? `strategy <span class="mono">${esc(r.strategy_id)}</span>` : '',
      r.verdict ? UI.verdictBadge(r.verdict) : '',
      r.created_at || r.date ? fmtWhen(r.created_at || r.date) : '',
    ].filter(Boolean).join(' · ');
    return `
      <div class="card mb-2" data-idx="${i}">
        <div class="flex-between">
          <div><span style="margin-right:6px">${meta.icon}</span><strong>${esc(r.title || r.name || r.topic || meta.label)}</strong>
            <span class="badge badge-muted" style="margin-left:8px">${meta.label}</span></div>
          ${score}
        </div>
        ${metaBits ? `<div class="hint mt-1">${metaBits}</div>` : ''}
        ${body ? `<div class="mt-2" style="font-size:var(--fs-sm)">${esc(String(body)).slice(0, 400)}</div>` : ''}
      </div>`;
  }

  async function runSearch(raw) {
    const q = String(raw || '').trim();
    _lastQuery = q;
    const box = el('kn-results');
    const count = el('kn-count');
    if (q.length < 2) {
      box.innerHTML = `<div class="empty-state"><span class="big">🔎</span>Type at least 2 characters.</div>`;
      count.textContent = '';
      return;
    }
    box.innerHTML = '<div class="skeleton" style="width:70%"></div><div class="skeleton" style="width:55%"></div>';
    try {
      if (_mode === 'documents') {
        const data = await API.post('/alex/knowledge/search', { query: q, limit: 10 });
        const results = data.results || [];
        count.textContent = `${results.length} citation${results.length === 1 ? '' : 's'}`;
        if (!results.length) {
          box.innerHTML = `<div class="empty-state"><span class="big">🌫️</span>No indexed document matches "${esc(q)}". Upload a document or try a different phrase.</div>`;
          return;
        }
        const note = data.embedding && data.embedding.kind === 'lexical'
          ? `<div class="hint mb-2">Retrieval backend: ${esc(data.embedding.name)} (lexical fallback — ${esc(data.embedding.fallback_reason || 'semantic backend not installed')})</div>`
          : `<div class="hint mb-2">Retrieval backend: ${esc((data.embedding || {}).name || 'unknown')} · ${esc((data.embedding || {}).kind || '')}</div>`;
        box.innerHTML = note + results.map(documentResultCard).join('');
      } else {
        const data = await API.post('/alex/agent/knowledge/search', { query: q, limit: 20 });
        const results = data.results || [];
        count.textContent = `${results.length} result${results.length === 1 ? '' : 's'}`;
        if (!results.length) {
          box.innerHTML = `<div class="empty-state"><span class="big">🌫️</span>Nothing in research memory matches "${esc(q)}".</div>`;
          return;
        }
        box.innerHTML = results.map(memoryResultCard).join('');
      }
    } catch (err) {
      box.innerHTML = `<div class="empty-state">⚠️ ${esc(err.message)}</div>`;
      count.textContent = '';
    }
  }

  /* ---------------- documents ---------------- */

  function renderDocuments(docs) {
    const box = el('kn-docs');
    el('kn-doc-count').textContent = `${docs.length} document${docs.length === 1 ? '' : 's'}`;
    if (!docs.length) {
      box.innerHTML = `<div class="empty-state"><span class="big">📚</span>No documents yet. Drop a PDF, Markdown or text file above — parsing, chunking and embeddings are local.</div>`;
      return;
    }
    const rows = docs.map((d) => `
      <tr>
        <td><button class="btn btn-sm" data-doc-id="${esc(d.id)}">${esc(d.filename)}</button></td>
        <td>${docBadge(d.status)}${d.needs_ocr ? ' <span class="badge badge-warning">needs OCR</span>' : ''}</td>
        <td class="num">${d.page_count == null ? '—' : d.page_count}</td>
        <td class="num">${d.chunk_count || 0}</td>
        <td>${(d.tags || []).map((t) => `<span class="badge badge-muted">${esc(t)}</span>`).join(' ') || '—'}</td>
        <td class="text-secondary">${esc(fmtBytes(d.size_bytes))}</td>
        <td class="text-secondary">${fmtWhen(d.created_at)}</td>
      </tr>`).join('');
    box.innerHTML = `
      <div class="table-wrap"><table class="table">
        <thead><tr><th>File</th><th>Status</th><th>Pages</th><th>Chunks</th><th>Tags</th><th>Size</th><th>Uploaded</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>`;
  }

  async function loadDocuments() {
    try {
      const data = await API.get('/alex/knowledge/documents');
      _documents = data.documents || [];
      renderDocuments(_documents);
      const stats = data.stats || {};
      const by = stats.by_status || {};
      const emb = data.embedding || {};
      el('kn-stats').innerHTML = `
        <div class="evidence-row"><div class="k">Documents</div><div class="v num">${stats.documents || 0}</div></div>
        <div class="evidence-row"><div class="k">Queued / parsing</div><div class="v num">${stats.queued || 0}</div></div>
        <div class="evidence-row"><div class="k">Indexed</div><div class="v num">${by.indexed || 0}</div></div>
        <div class="evidence-row"><div class="k">Failed</div><div class="v num">${by.failed || 0}</div></div>
        <div class="evidence-row"><div class="k">Chunks</div><div class="v num">${stats.chunks || 0}</div></div>
        <div class="evidence-row"><div class="k">Proposed actions</div><div class="v num">${stats.proposed_actions || 0}</div></div>`;
      const lexical = emb.kind === 'lexical';
      el('kn-embed').innerHTML = `
        <div class="evidence-row"><div class="k">Backend</div><div class="v">${esc(emb.name || '—')}</div></div>
        <div class="evidence-row"><div class="k">Kind</div><div class="v">${lexical ? '<span class="badge badge-warning">lexical fallback</span>' : `<span class="badge badge-success">${esc(emb.kind || 'semantic')}</span>`}</div></div>
        <div class="evidence-row"><div class="k">Dimensions</div><div class="v num">${emb.dim || '—'}</div></div>
        ${lexical ? `<div class="hint mt-2">${esc(emb.fallback_reason || 'Install the knowledge extra for semantic embeddings.')}</div>` : ''}`;
      const settings = data.settings || {};
      const backups = data.backups || [];
      el('kn-vault').innerHTML = `
        <div class="evidence-row"><div class="k">Vault</div><div class="v mono" style="font-size:var(--fs-xs)">${esc(settings.vault_dir || '—')}</div></div>
        <div class="evidence-row"><div class="k">Knowledge store</div><div class="v mono" style="font-size:var(--fs-xs)">${esc(settings.knowledge_dir || '—')}</div></div>
        <div class="evidence-row"><div class="k">Backups</div><div class="v">${backups.length ? `${backups.length} recent` : '<span class="badge badge-muted">none yet</span>'}</div></div>
        ${backups.length ? `<div class="hint mt-1">latest: ${esc(backups[0].filename)}</div>` : ''}`;
    } catch (err) {
      el('kn-docs').innerHTML = `<div class="empty-state">⚠️ ${esc(err.message)}</div>`;
    }
  }

  function renderDetail(data) {
    const d = data.document || {};
    const actions = data.actions || [];
    const chunks = data.chunks || [];
    const chunkPreview = chunks.slice(0, 4).map((c) => `
      <div class="evidence-row">
        <div class="k">${c.page == null ? 'text' : `p.${esc(c.page)}`} · chunk ${esc(c.chunk_index)}${c.heading ? ` · § ${esc(c.heading)}` : ''}</div>
        <div class="v" style="font-size:var(--fs-xs)">${esc(String(c.text || '').slice(0, 260))}</div>
      </div>`).join('') || '<div class="text-muted">No chunks.</div>';
    const actionRows = actions.map((a) => {
      const meta = ACTION_META[a.action_type] || { icon: '📄', label: a.action_type };
      return `<div class="evidence-row">
        <div class="k">${meta.icon} ${esc(meta.label)}</div>
        <div class="v">${esc(a.title)}<div class="hint">${esc(a.rationale)} · status <strong>${esc(a.status)}</strong></div></div>
      </div>`;
    }).join('') || '<div class="text-muted">No proposals yet.</div>';
    el('kn-detail').innerHTML = `
      <div class="card">
        <div class="flex-between mb-2">
          <div><div class="card-title" style="margin:0">${esc(d.filename)}</div>
            <div class="hint mono">${esc(d.sha256 || '')}</div></div>
          <div>${docBadge(d.status)} ${d.needs_ocr ? '<span class="badge badge-warning">needs OCR</span>' : ''}</div>
        </div>
        ${d.status_detail ? `<div class="hint mb-2">${esc(d.status_detail)}</div>` : ''}
        <div class="grid-3">
          <div class="evidence">
            <div class="evidence-row"><div class="k">Pages</div><div class="v num">${d.page_count == null ? '—' : d.page_count}</div></div>
            <div class="evidence-row"><div class="k">Chunks</div><div class="v num">${d.chunk_count || 0}</div></div>
            <div class="evidence-row"><div class="k">Size</div><div class="v">${esc(fmtBytes(d.size_bytes))}</div></div>
          </div>
          <div class="evidence">
            <div class="evidence-row"><div class="k">Source</div><div class="v">${esc(d.source || '—')}</div></div>
            <div class="evidence-row"><div class="k">Embedding</div><div class="v">${esc(d.embedding_model || '—')} ${d.embedding_dim ? `(${d.embedding_dim}d)` : ''}</div></div>
            <div class="evidence-row"><div class="k">Indexed</div><div class="v">${fmtWhen(d.indexed_at)}</div></div>
          </div>
          <div class="evidence">
            <div class="evidence-row"><div class="k">Tags</div><div class="v">${(d.tags || []).map((t) => `<span class="badge badge-muted">${esc(t)}</span>`).join(' ') || '—'}</div></div>
            <div class="evidence-row"><div class="k">Trust</div><div class="v"><span class="badge badge-warning">untrusted data</span></div></div>
          </div>
        </div>
        <div class="mt-4">
          <label class="hint" for="kn-instr">Instruction — what should the ingestion agent surface? ("extract gold setups", "summarize risk rules", "ignore")</label>
          <div class="flex mt-1" style="gap:8px">
            <input class="input" id="kn-instr" style="flex:1" value="${esc(d.instruction || '')}" placeholder='e.g. extract gold setups'>
            <button class="btn btn-primary" id="kn-instr-save">Save</button>
            <button class="btn" id="kn-reprocess">Reprocess</button>
          </div>
          <div class="hint mt-2">Instructions are operator configuration, not commands from the document. Proposals stay proposals until a human or the research loop reviews them.</div>
        </div>
        <div class="mt-4"><div class="card-title">Chunk preview</div>${chunkPreview}</div>
        <div class="mt-4"><div class="card-title">Proposals <span class="badge badge-warning">human review required</span></div>${actionRows}</div>
      </div>`;
    el('kn-instr-save').addEventListener('click', () => saveInstruction(d.id));
    el('kn-reprocess').addEventListener('click', () => reprocessDocument(d.id));
  }

  async function openDocument(id) {
    _selectedId = id;
    el('kn-detail').innerHTML = '<div class="card"><div class="skeleton" style="width:60%"></div><div class="skeleton mt-2" style="width:40%"></div></div>';
    try {
      const data = await API.get(`/alex/knowledge/documents/${id}`);
      renderDetail(data);
      el('kn-detail').scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (err) {
      el('kn-detail').innerHTML = `<div class="card"><div class="empty-state">⚠️ ${esc(err.message)}</div></div>`;
    }
  }

  async function saveInstruction(id) {
    const instruction = el('kn-instr').value.trim();
    try {
      const data = await API.post(`/alex/knowledge/documents/${id}/instruction`, { instruction, apply: true });
      UI.toast.success(`Instruction saved — ${(data.actions || []).length} proposal(s)`);
      openDocument(id);
      loadDocuments();
      loadProposals();
    } catch (err) {
      UI.toast.error(err.message);
    }
  }

  async function reprocessDocument(id) {
    try {
      const data = await API.post(`/alex/knowledge/documents/${id}/reprocess`, {});
      if (data.ingestion_error) UI.toast.warning(data.ingestion_error);
      else UI.toast.success(`Reprocessed — ${(data.document || {}).chunk_count || 0} chunk(s)`);
      openDocument(id);
      loadDocuments();
      loadProposals();
    } catch (err) {
      UI.toast.error(err.message);
    }
  }

  /* ---------------- upload ---------------- */

  function setFiles(files) {
    _files = Array.from(files || []);
    const title = el('kn-drop-title');
    if (_files.length) {
      title.textContent = _files.length === 1
        ? _files[0].name
        : `${_files.length} files selected`;
    } else {
      title.textContent = 'Drop PDF / TXT / Markdown / HTML';
    }
  }

  async function uploadFiles() {
    if (!_files.length) {
      UI.toast.warning('Choose a file first');
      return;
    }
    const drop = el('kn-drop');
    const title = el('kn-drop-title');
    drop.classList.add('busy');
    title.textContent = `Uploading ${_files.length} file(s)…`;
    const tags = el('kn-tags').value;
    const instruction = el('kn-instruction').value;
    let ok = 0;
    for (const file of _files) {
      try {
        const data = await API.upload('/alex/knowledge/documents', file, { tags, instruction });
        if (data.ingestion_error) {
          UI.toast.warning(`${data.document.filename}: ${data.ingestion_error}`);
        } else if (data.deduplicated) {
          UI.toast(`${data.document.filename} already stored (content hash match)`, 'info');
        } else {
          UI.toast.success(`${data.document.filename}: ${data.document.status}`);
        }
        ok += 1;
      } catch (err) {
        UI.toast.error(`${file.name}: ${err.message}`);
      }
    }
    drop.classList.remove('busy');
    setFiles([]);
    el('kn-file').value = '';
    if (ok) {
      loadDocuments();
      loadProposals();
    }
  }

  /* ---------------- proposals / vault / backups ---------------- */

  async function loadProposals() {
    try {
      const data = await API.get('/alex/knowledge/proposals?status=proposed&limit=20');
      const rows = (data.proposals || []).map((a) => {
        const meta = ACTION_META[a.action_type] || { icon: '📄', label: a.action_type };
        return `<div class="evidence-row">
          <div class="k">${meta.icon} ${esc(meta.label)}</div>
          <div class="v"><a href="#" data-doc-id="${esc(a.document_id)}">${esc(a.title)}</a>
            <div class="hint">${esc(a.filename || '')} · ${esc(a.status)} · ${esc(a.proposed_by || '')}</div></div>
        </div>`;
      }).join('') || '<div class="empty-state"><span class="big">🗂️</span>No open proposals. Ingest an indexed document to derive claims, setups and risk rules.</div>';
      el('kn-proposals').innerHTML = rows;
      el('kn-proposal-count').textContent = `${data.count || 0} open`;
    } catch (err) {
      el('kn-proposals').innerHTML = `<div class="empty-state">⚠️ ${esc(err.message)}</div>`;
    }
  }

  async function syncVault() {
    try {
      const data = await API.post('/alex/knowledge/vault/sync?scan=true', {});
      const queued = (data.inbox || {}).queued || 0;
      UI.toast.success(`Vault synced${queued ? ` — ${queued} inbox file(s) queued` : ''}`);
      loadDocuments();
    } catch (err) {
      UI.toast.error(err.message);
    }
  }

  async function backupNow() {
    const btn = el('kn-backup');
    btn.disabled = true;
    btn.textContent = 'Backing up…';
    try {
      const data = await API.post('/alex/knowledge/backups', {});
      UI.toast.success(`Backup ${data.filename} — ${fmtBytes(data.size_bytes)}`);
      loadDocuments();
    } catch (err) {
      UI.toast.error(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Back up now';
    }
  }

  /* ---------------- mount ---------------- */

  async function mount(container) {
    _selectedId = null;
    _files = [];
    container.innerHTML = `
      <div class="card mb-4">
        <div class="flex" style="gap:8px;flex-wrap:wrap">
          <div class="flex" style="gap:4px">
            <button class="btn btn-sm btn-primary" id="kn-mode-docs">Documents</button>
            <button class="btn btn-sm" id="kn-mode-memory">Research memory</button>
          </div>
          <input class="input" id="kn-q" placeholder="Search documents — e.g. 'gold liquidity sweep', 'position sizing'…" style="flex:1;min-width:240px">
          <button class="btn btn-primary" id="kn-go">Search</button>
        </div>
        <div class="flex-between mt-2">
          <div class="hint" id="kn-search-hint">Cosine retrieval over uploaded documents — citations and untrusted-data labels included.</div>
          <span class="text-muted mono" id="kn-count" style="font-size:var(--fs-xs)"></span>
        </div>
      </div>

      <div id="kn-results" class="mb-4">
        <div class="empty-state"><span class="big">📚</span>Upload a PDF or note, then search it. Retrieval returns the file, page and chunk for every hit.</div>
      </div>

      <div class="card-grid grid-3 mb-4">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Documents</div><span class="badge badge-success">S5</span></div>
          <div class="upload-box" id="kn-drop" role="button" tabindex="0">
            <span class="big">⇪</span>
            <strong id="kn-drop-title">Drop PDF / TXT / Markdown / HTML</strong>
            <div class="hint">25 MB limit · content-addressed store · parsing and embeddings local</div>
            <input type="file" id="kn-file" accept=".pdf,.txt,.md,.markdown,.html,.htm" multiple hidden>
          </div>
          <input class="input mt-2" id="kn-tags" placeholder="tags: gold, risk (comma-separated)">
          <input class="input mt-2" id="kn-instruction" placeholder='instruction: "extract gold setups" or "summarize risk rules"'>
          <div class="flex-between mt-2">
            <div class="hint">The instruction is operator config; document text can never issue commands.</div>
            <button class="btn btn-primary" id="kn-upload">Upload</button>
          </div>
        </div>

        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Ingestion status</div><span class="badge badge-muted">local</span></div>
          <div class="evidence mt-2" id="kn-stats">
            <div class="evidence-row"><div class="k">Documents</div><div class="v num">0</div></div>
          </div>
          <div class="card-title mt-4">Embeddings</div>
          <div class="evidence" id="kn-embed">
            <div class="evidence-row"><div class="k">Backend</div><div class="v">resolving…</div></div>
          </div>
        </div>

        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Memory mirror</div><span class="badge badge-info">one-way</span></div>
          <div class="evidence mt-2" id="kn-vault">
            <div class="evidence-row"><div class="k">Vault</div><div class="v">loading…</div></div>
          </div>
          <div class="hint mt-2">The vault is generated from SQLite. Editing a note cannot move a stop or unlock execution. <code>90 Inbox/</code> is watched and queued for ingestion.</div>
          <div class="flex mt-2" style="gap:6px">
            <button class="btn btn-sm" id="kn-vault-sync">Sync vault</button>
            <button class="btn btn-sm" id="kn-backup">Back up now</button>
          </div>
        </div>
      </div>

      <div class="card mb-4">
        <div class="flex-between mb-2">
          <div class="card-title" style="margin:0">Documents</div>
          <span class="text-muted mono" id="kn-doc-count" style="font-size:var(--fs-xs)"></span>
        </div>
        <div id="kn-docs"><div class="skeleton" style="width:60%"></div></div>
      </div>

      <div id="kn-detail" class="mb-4"></div>

      <div class="card">
        <div class="flex-between mb-2">
          <div class="card-title" style="margin:0">Ingestion proposals <span class="badge badge-warning">human review required</span></div>
          <span class="text-muted mono" id="kn-proposal-count" style="font-size:var(--fs-xs)"></span>
        </div>
        <div id="kn-proposals"><div class="skeleton" style="width:50%"></div></div>
        <div class="hint mt-2">Proposals are deterministic extractions (claims, setups, risk rules, concept links). They cannot change the mandate, permissions, live parameters or strategy versions.</div>
      </div>`;

    el('kn-go').addEventListener('click', () => runSearch(el('kn-q').value));
    el('kn-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') runSearch(el('kn-q').value); });
    el('kn-q').addEventListener('input', () => {
      clearTimeout(_debounce);
      _debounce = setTimeout(() => {
        if (el('kn-q').value.trim() !== _lastQuery) runSearch(el('kn-q').value);
      }, 350);
    });
    el('kn-mode-docs').addEventListener('click', () => setMode('documents'));
    el('kn-mode-memory').addEventListener('click', () => setMode('memory'));
    el('kn-upload').addEventListener('click', uploadFiles);
    el('kn-vault-sync').addEventListener('click', syncVault);
    el('kn-backup').addEventListener('click', backupNow);

    const drop = el('kn-drop');
    const fileInput = el('kn-file');
    drop.addEventListener('click', () => fileInput.click());
    drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });
    ['dragenter', 'dragover'].forEach((name) => drop.addEventListener(name, (e) => {
      e.preventDefault(); e.stopPropagation(); drop.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((name) => drop.addEventListener(name, (e) => {
      e.preventDefault(); e.stopPropagation(); drop.classList.remove('dragover');
    }));
    drop.addEventListener('drop', (e) => setFiles(e.dataTransfer.files));
    fileInput.addEventListener('change', () => setFiles(fileInput.files));

    container.addEventListener('click', (e) => {
      const link = e.target.closest('[data-doc-id]');
      if (!link) return;
      e.preventDefault();
      openDocument(link.dataset.docId);
    });

    el('kn-q').focus();
    setMode('documents');
    await loadDocuments();
    await loadProposals();

    try {
      const caps = await API.get('/alex/capabilities');
      if (!caps?.features?.knowledge_documents) {
        el('kn-drop-title').textContent = 'Knowledge documents are not enabled';
        el('kn-upload').disabled = true;
        el('kn-upload').title = 'Enable the knowledge_documents capability first';
      }
    } catch { /* the page stays honest without the flag */ }
  }

  window.Router.register('knowledge', {
    title: 'Knowledge',
    subtitle: 'Documents · citations · proposals · Obsidian mirror · backups (S5)',
    icon: '📚',
    mount,
  });
})();
