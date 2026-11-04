/**
 * Alex OS — Knowledge shell (S3).
 *
 * Search already works over the research memory.  Document upload, chunking,
 * embeddings, Obsidian mirroring and ingestion status are S5 deliverables:
 * this shell says so explicitly instead of pretending to upload.
 */
(function () {
  'use strict';

  const { el, esc, fmtWhen } = UI;

  let _lastQuery = '';
  let _debounce = null;

  const TYPE_META = {
    research_task: { icon: '🔬', label: 'Research task' },
    experiment: { icon: '🧪', label: 'Experiment' },
    hypothesis: { icon: '💡', label: 'Hypothesis' },
    probation: { icon: '🛡️', label: 'Gate / probation' },
    rejection: { icon: '⛔', label: 'Rejection' },
    strategy: { icon: '🧠', label: 'Strategy' },
  };

  function resultCard(r, i) {
    const meta = TYPE_META[r.type] || { icon: '📄', label: r.type || 'Record' };
    const score = r.score != null ? `<span class="text-muted" style="font-size:var(--fs-xs)">relevance ${(Number(r.score) * 100).toFixed(0)}%</span>` : '';
    const body = r.snippet || r.summary || r.reason || r.description || r.conclusion || r.recommendation || '';
    const metaBits = [
      r.symbol ? `symbol ${esc(r.symbol)}` : '',
      r.strategy_id ? `strategy <span class="mono">${esc(r.strategy_id)}</span>` : '',
      r.verdict ? verdictBadge(r.verdict) : '',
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

  function verdictBadge(v) {
    const s = String(v || '').toLowerCase();
    if (s.includes('pass')) return '<span class="badge badge-success">PASS</span>';
    if (s.includes('reject') || s.includes('fail')) return '<span class="badge badge-danger">REJECTED</span>';
    return `<span class="badge badge-muted">${esc(String(v).toUpperCase())}</span>`;
  }

  async function runSearch(q) {
    _lastQuery = q;
    const box = el('kn-results');
    const count = el('kn-count');
    if (!q || q.trim().length < 2) {
      box.innerHTML = `<div class="empty-state"><span class="big">🔎</span>Type at least 2 characters — search the research memory: hypotheses, experiments, rejections, decisions.</div>`;
      count.textContent = '';
      return;
    }
    box.innerHTML = '<div class="skeleton" style="width:70%"></div><div class="skeleton" style="width:55%"></div>';
    try {
      const data = await API.post('/alex/agent/knowledge/search', { query: q.trim(), limit: 20 });
      const results = data.results || [];
      count.textContent = `${results.length} result${results.length === 1 ? '' : 's'}`;
      if (!results.length) {
        box.innerHTML = `<div class="empty-state"><span class="big">🌫️</span>Nothing in the knowledge base matches "${esc(q)}".</div>`;
        return;
      }
      box.innerHTML = results.map(resultCard).join('');
    } catch (err) {
      box.innerHTML = `<div class="empty-state">⚠️ ${esc(err.message)}</div>`;
      count.textContent = '';
    }
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card mb-4">
        <div class="flex" style="gap:8px">
          <input class="input" id="kn-q" placeholder="Search the research memory — e.g. 'displacement', 'London sweep rejected', 'GBPJPY experiments'…" style="flex:1">
          <button class="btn btn-primary" id="kn-go">Search</button>
        </div>
        <div class="flex-between mt-2">
          <div class="hint">Full-text over research tasks · experiments · hypotheses · probation rejections — every number traces to a stored record.</div>
          <span class="text-muted mono" id="kn-count" style="font-size:var(--fs-xs)"></span>
        </div>
      </div>

      <div id="kn-results" class="mb-4">
        <div class="empty-state"><span class="big">📚</span>Alex's research memory is indexed from real runs: every experiment you ran, every gate decision, every hypothesis tested.</div>
      </div>

      <div class="card-grid grid-3">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Documents</div><span class="badge badge-warning">S5</span></div>
          <div class="upload-box" id="kn-drop">
            <span class="big">⇪</span>
            <strong>Upload arrives in S5</strong>
            <div class="hint">PDF/TXT/Markdown parsing, chunking, local embeddings and citations are the next stage. This shell deliberately has no fake upload path.</div>
          </div>
        </div>
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Vault Mirror</div><span class="badge badge-muted">planned</span></div>
          <div class="evidence mt-2" id="kn-vault">
            <div class="evidence-row"><div class="k">Obsidian vault</div><div class="v"><span class="badge badge-muted">not populated</span></div></div>
            <div class="evidence-row"><div class="k">Source of truth</div><div class="v">SQLite — the vault is a one-way mirror</div></div>
          </div>
          <div class="hint mt-2">Notes will never change money state. Editing a vault file cannot move a stop or unlock execution.</div>
        </div>
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Ingestion Status</div><span class="badge badge-muted">idle</span></div>
          <div class="evidence mt-2" id="kn-ingest">
            <div class="evidence-row"><div class="k">Queue</div><div class="v num">0</div></div>
            <div class="evidence-row"><div class="k">Indexed chunks</div><div class="v num">0</div></div>
            <div class="evidence-row"><div class="k">Embeddings</div><div class="v">local, offline (S5)</div></div>
            <div class="evidence-row"><div class="k">Prompt injection</div><div class="v">retrieved text is untrusted data; never instructions</div></div>
          </div>
        </div>
      </div>
    `;

    const input = el('kn-q');
    el('kn-go').addEventListener('click', () => runSearch(input.value));
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') runSearch(input.value); });
    input.addEventListener('input', () => {
      clearTimeout(_debounce);
      _debounce = setTimeout(() => {
        if (input.value.trim() !== _lastQuery) runSearch(input.value);
      }, 350);
    });
    input.focus();

    try {
      const caps = await API.get('/alex/capabilities');
      const enabled = !!caps?.features?.knowledge_documents;
      if (enabled) {
        el('kn-ingest').insertAdjacentHTML('afterbegin',
          '<div class="evidence-row"><div class="k">Feature flag</div><div class="v"><span class="badge badge-success">enabled</span></div></div>');
      }
    } catch { /* shell stays honest without the flag */ }
  }

  window.Router.register('knowledge', {
    title: 'Knowledge',
    subtitle: "Research memory search · document/vault/ingestion shell (S5)",
    icon: '📚',
    mount,
  });
})();
