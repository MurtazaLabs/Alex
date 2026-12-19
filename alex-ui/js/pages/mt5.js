/**
 * Alex OS — MT5: terminal/broker connection and account snapshot.
 *
 * Connection configuration only.  No order endpoints, no balance editing,
 * no credential display.  Live execution remains behind the signed window.
 */
(function () {
  'use strict';

  const { el, esc, fmtMoney, fmtWhen } = UI;

  function statusBadge(ok, yes, no) {
    return ok ? `<span class="badge badge-success">${esc(yes)}</span>` : `<span class="badge badge-danger">${esc(no)}</span>`;
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card-grid grid-4 mb-4">
        <div class="card stat-card"><div class="stat-label">Equity</div><div class="stat-value" id="mt5-equity">…</div><div class="stat-sub">mark-to-market</div></div>
        <div class="card stat-card"><div class="stat-label">Balance</div><div class="stat-value" id="mt5-balance">…</div><div class="stat-sub">closed P&amp;L booked</div></div>
        <div class="card stat-card"><div class="stat-label">Free Margin</div><div class="stat-value" id="mt5-free">…</div><div class="stat-sub">available to trade</div></div>
        <div class="card stat-card"><div class="stat-label">Margin Level</div><div class="stat-value" id="mt5-margin">…</div><div class="stat-sub">equity / margin</div></div>
      </div>

      <div class="card-grid grid-2 mb-4">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Broker Connection</div><span id="mt5-conn-badge" class="badge badge-muted">checking</span></div>
          <div id="mt5-conn"><div class="skeleton" style="width:70%"></div><div class="skeleton" style="width:50%"></div></div>
        </div>
        <div class="card">
          <div class="card-title">Terminal &amp; Feed</div>
          <div id="mt5-terminal"><div class="skeleton" style="width:65%"></div><div class="skeleton" style="width:45%"></div></div>
        </div>
      </div>

      <div class="card-grid grid-2">
        <div class="card">
          <div class="card-title">Live Window</div>
          <div id="mt5-window"><div class="skeleton" style="width:65%"></div></div>
        </div>
        <div class="card">
          <div class="card-title">Safety Posture</div>
          <div class="evidence">
            <div class="evidence-row"><div class="k">Order entry from UI</div><div class="v"><span class="badge badge-success">absent by design</span></div></div>
            <div class="evidence-row"><div class="k">Kill switch</div><div class="v"><span class="badge badge-info">persistent top bar</span></div></div>
            <div class="evidence-row"><div class="k">Credentials</div><div class="v"><span class="badge badge-muted">never rendered</span></div></div>
          </div>
          <div class="hint mt-2">The UI reads MT5 through the API. It cannot place, modify or close an order; those paths live only in reviewed scripts and the deterministic gate.</div>
        </div>
      </div>
    `;

    const results = await Promise.allSettled([
      API.get('/alex/account'),
      API.get('/alex/status'),
      API.get('/execution/window/status'),
    ]);
    const value = (i, fallback = null) => results[i].status === 'fulfilled' ? results[i].value : fallback;
    const a = value(0, { available: false, note: results[0].reason?.message });
    const st = value(1, {});
    const window = value(2, {});

    el('mt5-equity').textContent = a.available ? fmtMoney(a.equity, a.currency) : '—';
    el('mt5-balance').textContent = a.available ? fmtMoney(a.balance, a.currency) : '—';
    el('mt5-free').textContent = a.available ? fmtMoney(a.free_margin, a.currency) : '—';
    el('mt5-margin').textContent = a.available && a.margin_level != null ? `${Number(a.margin_level).toFixed(2)}%` : '—';
    el('mt5-conn-badge').outerHTML = `<span id="mt5-conn-badge" class="badge ${a.available ? 'badge-success' : 'badge-danger'}">${a.available ? 'CONNECTED' : 'OFFLINE'}</span>`;

    el('mt5-conn').innerHTML = a.available
      ? `<div class="evidence">
          <div class="evidence-row"><div class="k">Status</div><div class="v">${statusBadge(true, 'Connected', 'Offline')}</div></div>
          <div class="evidence-row"><div class="k">Login</div><div class="v mono">${esc(a.login ?? '—')}</div></div>
          <div class="evidence-row"><div class="k">Server</div><div class="v mono">${esc(a.server ?? '—')}</div></div>
          <div class="evidence-row"><div class="k">Leverage</div><div class="v mono">1:${esc(a.leverage ?? '—')}</div></div>
          <div class="evidence-row"><div class="k">Currency</div><div class="v mono">${esc(a.currency ?? '—')}</div></div>
          <div class="evidence-row"><div class="k">Open positions</div><div class="v mono">${esc(a.positions ?? 0)}</div></div>
        </div>`
      : `<div class="empty-state"><span class="big">🔌</span>${esc(a.note || 'MT5 terminal not reachable')}<div class="mt-2 text-muted">Start the terminal, sign in, then Refresh.</div></div>`;

    const llm = st.llm || {};
    el('mt5-terminal').innerHTML = `<div class="evidence">
      <div class="evidence-row"><div class="k">Active data feed</div><div class="v"><span class="badge badge-info">${esc(String(st.data_source || '—').toLowerCase())}</span></div></div>
      <div class="evidence-row"><div class="k">Feed chain</div><div class="v">${(st.feed_health || []).map((f) => `${esc(f.name || f.provider || '?')}${f.healthy === false ? ' ✗' : ' ✓'}`).join(' → ') || '—'}</div></div>
      <div class="evidence-row"><div class="k">LLM narration</div><div class="v">${llm.available === false ? '<span class="badge badge-warning">fallback templates</span>' : `<span class="badge badge-success">${esc(llm.model || llm.narration_model || 'available')}</span>`}</div></div>
      <div class="evidence-row"><div class="k">LLM budget</div><div class="v mono">${esc(llm.daily_token_budget ?? llm.daily_budget ?? '—')}</div></div>
    </div>`;

    const w = window.state || window || {};
    el('mt5-window').innerHTML = `<div class="evidence">
      <div class="evidence-row"><div class="k">Window state</div><div class="v">${window.active ? '<span class="badge badge-success">ACTIVE</span>' : `<span class="badge badge-muted">${esc(w.status || 'none')}</span>`}</div></div>
      <div class="evidence-row"><div class="k">Window ID</div><div class="v mono">${esc(w.window_id || '—')}</div></div>
      <div class="evidence-row"><div class="k">Pair / strategy</div><div class="v">${esc(w.pair || '—')}${w.version_id ? ` · <span class="mono">${esc(String(w.version_id).slice(0, 12))}</span>` : ''}</div></div>
      <div class="evidence-row"><div class="k">Remaining</div><div class="v num">${window.remaining_days != null ? `${Number(window.remaining_days).toFixed(1)} days` : '—'}</div></div>
      <div class="evidence-row"><div class="k">Sign-off</div><div class="v">${window.signoff ? `${esc(window.signoff.approver || '?')} · ${fmtWhen(window.signoff.expires_at)}` : 'none'}</div></div>
    </div>`;
  }

  window.Router.register('mt5', {
    title: 'MT5',
    subtitle: 'Broker connection · account · terminal and feed status · read-only',
    icon: '🔌',
    mount,
  });
})();
