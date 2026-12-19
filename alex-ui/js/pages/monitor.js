/**
 * Alex OS — Monitor: read-only operating picture.
 *
 * Equity, open positions, risk used vs legal limits, execution/window state,
 * reason-carrying activity and the Director's next scheduled work.  There is
 * deliberately no order entry, close button or manual trade control here.
 */
(function () {
  'use strict';

  const { el, esc, fmtMoney, fmtWhen } = UI;

  function pct(used, limit) {
    if (!isFinite(used) || !isFinite(limit) || limit <= 0) return null;
    return Math.max(0, Math.min(100, (used / limit) * 100));
  }

  function bar(used, limit, label) {
    const p = pct(used, limit);
    if (p == null) return '';
    return `<div class="progress mt-2" style="height:6px" title="${esc(label)}: ${p.toFixed(1)}%"><div style="width:${p}%"></div></div>`;
  }

  function money(v, cur) {
    return v == null || !isFinite(Number(v)) ? '—' : fmtMoney(v, cur || '$');
  }

  function renderStats(account, positions, policy) {
    const acct = account || {};
    const cur = acct.currency || 'USD';
    el('mon-equity').textContent = acct.available ? money(acct.equity, cur) : '—';
    el('mon-equity-sub').textContent = acct.available ? `free margin ${money(acct.free_margin, cur)}` : (acct.note || 'MT5 unreachable');
    el('mon-balance').textContent = acct.available ? money(acct.balance, cur) : '—';
    el('mon-balance-sub').textContent = acct.available ? `login ${acct.login} · ${acct.server}` : 'no broker snapshot';
    el('mon-positions').textContent = positions && positions.available ? String(positions.count) : (acct.available ? String(acct.positions ?? 0) : '—');
    el('mon-positions-sub').textContent = positions && positions.available
      ? (positions.risk_verified ? 'stop risk verified' : 'open risk unverified — fail closed')
      : 'positions API unavailable';
    const risk = positions && positions.available ? positions.open_stop_risk_usd : null;
    el('mon-risk').textContent = risk == null ? '—' : money(risk, cur);
    el('mon-risk-sub').textContent = risk == null
      ? 'no verified aggregate open stop risk'
      : `aggregate cap ${money((Number(acct.equity || 0) * ((policy?.mandate?.max_aggregate_stop_risk_pct ?? 0.75) / 100)), cur)}`;
  }

  function renderRisk(account, positions, governor, policy) {
    const box = el('mon-risk-rows');
    const equity = Number(account?.equity || 0);
    const mandate = policy?.mandate || {};
    const caps = governor?.policy_caps || {};
    const openRisk = positions && positions.available ? positions.open_stop_risk_usd : null;
    const aggregateLimit = equity * (Number(mandate.max_aggregate_stop_risk_pct ?? 0.75) / 100);
    const perTradeCap = equity * (Number(caps.max_risk_per_trade_pct ?? mandate.max_risk_per_trade_pct ?? 0.25) / 100);
    const dailyCap = equity * (Number(caps.max_daily_loss_pct ?? mandate.max_daily_loss_pct ?? 1.0) / 100);
    const maxPositions = Number(caps.max_concurrent_positions ?? mandate.max_concurrent_positions ?? 3);
    const openCount = Number(positions?.count ?? account?.positions ?? 0);
    const rows = [
      ['Open stop risk', openRisk == null ? 'unverified' : money(openRisk, account?.currency), `cap ${money(aggregateLimit, account?.currency)}`, openRisk == null ? null : bar(openRisk, aggregateLimit, 'aggregate stop risk')],
      ['Risk per trade', money(perTradeCap, account?.currency), `${Number(caps.max_risk_per_trade_pct ?? mandate.max_risk_per_trade_pct ?? 0.25)}% of equity`, ''],
      ['Daily loss cap', money(dailyCap, account?.currency), `${Number(caps.max_daily_loss_pct ?? mandate.max_daily_loss_pct ?? 1.0)}% of equity`, ''],
      ['Open positions', String(openCount), `max ${maxPositions}`, bar(openCount, maxPositions, 'position count')],
      ['Pending intents', String(governor?.pending_intents ?? 0), governor?.state || 'unknown', ''],
    ];
    box.innerHTML = rows.map(([k, v, sub, barHtml]) => `
      <div class="evidence-row" style="display:block">
        <div class="flex-between"><div class="k">${esc(k)}</div><div class="v num">${v}</div></div>
        <div class="hint">${sub}</div>${barHtml}
      </div>`).join('');
    el('mon-risk-source').textContent = openRisk == null
      ? 'Open risk is fail-closed: a missing stop or unknown symbol is not treated as zero.'
      : 'Open stop risk is computed from broker SLs and the registered contract specs.';
  }

  function renderExec(governor, window) {
    const state = governor?.state || 'unknown';
    const stateCls = state === 'ARMED' ? 'badge-success' : state === 'HALTED' ? 'badge-danger' : 'badge-muted';
    const win = window || {};
    const wState = win.state || {};
    el('mon-exec').innerHTML = `
      <div class="evidence">
        <div class="evidence-row"><div class="k">Governor</div><div class="v"><span class="badge ${stateCls}">${esc(state)}</span>
          ${governor?.tripped ? `<span class="badge badge-danger">TRIP ${esc(governor.trip_reason || '?')}</span>` : ''}</div></div>
        <div class="evidence-row"><div class="k">Kill switch</div><div class="v">${governor?.tripped ? '<span class="badge badge-danger">TRIPPED</span>' : '<span class="badge badge-muted">armed/persistent in top bar</span>'}</div></div>
        <div class="evidence-row"><div class="k">Live window</div><div class="v">${win.active ? `<span class="badge badge-success">ACTIVE</span> ${esc(wState.window_id || '')}` : `<span class="badge badge-muted">${esc(wState.status || 'none')}</span>`}</div></div>
        <div class="evidence-row"><div class="k">Window sign-off</div><div class="v">${win.signoff_active ? '<span class="badge badge-success">active</span>' : '<span class="badge badge-muted">none</span>'}</div></div>
        <div class="evidence-row"><div class="k">Remaining</div><div class="v num">${win.remaining_days != null ? `${Number(win.remaining_days).toFixed(1)} days` : '—'}</div></div>
        <div class="evidence-row"><div class="k">Eligibility</div><div class="v">${win.eligibility?.all_met ? '<span class="badge badge-success">all checks met</span>' : `<span class="badge badge-warning">${esc(win.eligibility?.note || 'not met')}</span>`}</div></div>
      </div>`;
  }

  function renderPositions(positions) {
    const box = el('mon-positions-table');
    if (!positions || !positions.available) {
      box.innerHTML = `<div class="empty-state"><span class="big">🔌</span>${esc(positions?.note || 'Positions unavailable')}</div>`;
      return;
    }
    if (!positions.positions.length) {
      box.innerHTML = '<div class="empty-state"><span class="big">📭</span>No open positions. Zero exposure is the honest default.</div>';
      return;
    }
    box.innerHTML = `<div class="table-wrap"><table class="table">
      <thead><tr><th>Ticket</th><th>Symbol</th><th>Side</th><th>Volume</th><th>Open</th><th>Current</th><th>SL</th><th>TP</th><th>Stop risk</th><th>P&amp;L</th></tr></thead>
      <tbody>${positions.positions.map((p) => `
        <tr>
          <td class="mono">${esc(p.ticket)}</td>
          <td><strong>${esc(p.canonical_symbol || p.symbol)}</strong><div class="text-muted mono" style="font-size:var(--fs-xs)">${esc(p.symbol)}</div></td>
          <td><span class="badge ${p.side === 'SHORT' ? 'badge-short' : 'badge-long'}">${esc(p.side || '—')}</span></td>
          <td class="num">${p.volume}</td>
          <td class="num">${p.open_price ?? '—'}</td>
          <td class="num">${p.current_price ?? '—'}</td>
          <td class="num">${p.sl ?? '—'}</td>
          <td class="num">${p.tp ?? '—'}</td>
          <td class="num">${p.stop_risk_usd == null ? '<span class="badge badge-warning">unverified</span>' : `$${p.stop_risk_usd}`}</td>
          <td class="num" style="color:${Number(p.profit) >= 0 ? 'var(--green)' : 'var(--red)'}">${Number(p.profit).toFixed(2)}</td>
        </tr>`).join('')}</tbody></table></div>`;
  }

  function renderActivity(data) {
    const box = el('mon-activity');
    const rows = (data && data.events) || [];
    if (!rows.length) {
      box.innerHTML = '<div class="empty-state"><span class="big">🕊️</span>No activity yet. Permission changes, instrument edits, drills and trips all land here with a reason.</div>';
      return;
    }
    box.innerHTML = rows.map((e) => `
      <div class="flex-between" style="padding:7px 0;border-bottom:1px dashed var(--border-subtle);gap:10px">
        <div style="min-width:0">
          <div><span class="mono">${esc(e.action)}</span>
            <span class="badge ${e.severity === 'warning' ? 'badge-warning' : e.severity === 'critical' ? 'badge-danger' : 'badge-muted'}">${esc(e.category || 'event')}</span></div>
          <div class="hint">${esc(e.reason || 'no reason recorded')}</div>
        </div>
        <div class="text-muted nowrap" style="font-size:var(--fs-xs)">${esc(e.actor || '?')} · ${fmtWhen(e.created_at)}</div>
      </div>`).join('');
  }

  function renderDirector(data, schedule) {
    const box = el('mon-director');
    const snap = data || {};
    const triggers = (schedule?.triggers || []).slice().sort((a, b) => {
      const rank = { DUE: 0, SKIPPED: 1, WAITING: 2, UNAVAILABLE: 3 };
      return (rank[a.status] ?? 4) - (rank[b.status] ?? 4);
    });
    if (triggers.length) {
      const rank = { DUE: 'badge-warning', SKIPPED: 'badge-danger', WAITING: 'badge-muted', UNAVAILABLE: 'badge-muted' };
      box.innerHTML = triggers.slice(0, 5).map((t) => `
        <div class="evidence-row" style="display:block">
          <div class="flex-between">
            <div class="k">${esc(t.title || t.key)}</div>
            <div class="v"><span class="badge ${rank[t.status] || 'badge-muted'}">${esc(t.status)}</span></div>
          </div>
          <div class="hint">${esc(t.reason || 'no reason recorded')}</div>
          ${t.next_due ? `<div class="hint">next due ${esc(fmtWhen(t.next_due))}</div>` : ''}
        </div>`).join('');
      el('mon-director-sub').textContent = `${snap.open_items ?? 0} open queue item(s) · ${schedule?.governor?.tripped ? 'kill switch blocks mutating work' : 'every action and skip carries a reason'}`;
      return;
    }
    const items = (snap.queue || []).filter((i) => !['DONE_VALIDATED', 'DONE_REJECTED', 'DONE_ERROR', 'CANCELLED'].includes(i.status));
    const next = items.slice(0, 5);
    box.innerHTML = next.length
      ? next.map((i) => `<div class="evidence-row">
          <div class="k">${esc(i.priority || 'NORMAL')} · ${esc(i.pair || '?')}</div>
          <div class="v">${esc(i.status)} <span class="text-muted">${esc((i.hypothesis || '').slice(0, 90))}</span></div>
        </div>`).join('')
      : '<div class="empty-state"><span class="big">🎬</span>Director queue empty — no scheduled research work is open.</div>';
    el('mon-director-sub').textContent = `${snap.open_items ?? 0} open item(s) · every action and skip carries a reason`;
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card-grid grid-4 mb-4">
        <div class="card stat-card"><div class="stat-label">Equity</div><div class="stat-value" id="mon-equity">…</div><div class="stat-sub" id="mon-equity-sub">mark-to-market</div></div>
        <div class="card stat-card"><div class="stat-label">Balance</div><div class="stat-value" id="mon-balance">…</div><div class="stat-sub" id="mon-balance-sub">closed P&amp;L booked</div></div>
        <div class="card stat-card"><div class="stat-label">Open Positions</div><div class="stat-value" id="mon-positions">…</div><div class="stat-sub" id="mon-positions-sub">broker truth</div></div>
        <div class="card stat-card"><div class="stat-label">Open Stop Risk</div><div class="stat-value" id="mon-risk">…</div><div class="stat-sub" id="mon-risk-sub">aggregate</div></div>
      </div>

      <div class="card-grid grid-2 mb-4">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Risk Used vs Limits</div><span class="badge badge-muted">read-only</span></div>
          <div id="mon-risk-rows"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>
          <div class="hint mt-2" id="mon-risk-source"></div>
        </div>
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Execution State</div><span class="badge badge-muted">kill switch in top bar</span></div>
          <div id="mon-exec"><div class="skeleton" style="width:75%"></div><div class="skeleton" style="width:55%"></div></div>
        </div>
      </div>

      <div class="card mb-4">
        <div class="flex-between"><div class="card-title" style="margin:0">Open Positions</div><span class="badge badge-muted">no order entry</span></div>
        <div id="mon-positions-table"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:65%"></div></div>
      </div>

      <div class="card-grid grid-2">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Activity</div><span class="badge badge-muted">reason required</span></div>
          <div id="mon-activity"><div class="skeleton" style="width:85%"></div><div class="skeleton" style="width:60%"></div></div>
        </div>
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Next Scheduled Actions</div><span class="badge badge-muted">Director</span></div>
          <div id="mon-director"><div class="skeleton" style="width:75%"></div><div class="skeleton" style="width:55%"></div></div>
          <div class="hint mt-2" id="mon-director-sub"></div>
        </div>
      </div>

      <div class="hint mt-4">Read-only by design. The kill switch is always in the top bar; clearing a trip is human-only and not a one-click UI action.</div>
    `;

    const results = await Promise.allSettled([
      API.get('/alex/account'),
      API.get('/alex/positions'),
      API.get('/execution/governor/status'),
      API.get('/execution/window/status'),
      API.get('/alex/policy'),
      API.get('/alex/activity?limit=20'),
      API.get('/alex/director/queue'),
      API.get('/alex/director/schedule'),
    ]);
    const value = (i, fallback = null) => results[i].status === 'fulfilled' ? results[i].value : fallback;
    const account = value(0, { available: false, note: results[0].reason?.message });
    const positions = value(1, { available: false, note: results[1].reason?.message, count: 0, positions: [], open_stop_risk_usd: null, risk_verified: false });
    const governor = value(2);
    const window = value(3);
    const policy = value(4)?.policy || null;
    const activity = value(5);
    const director = value(6);
    const schedule = value(7);

    renderStats(account, positions, policy);
    renderRisk(account, positions, governor, policy);
    renderExec(governor, window);
    renderPositions(positions);
    renderActivity(activity);
    renderDirector(director, schedule);
  }

  window.Router.register('monitor', {
    title: 'Monitor',
    subtitle: 'Equity · positions · risk used vs limits · activity · next actions',
    icon: '▦',
    mount,
  });
})();
