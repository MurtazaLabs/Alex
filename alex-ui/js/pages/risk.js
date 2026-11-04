/**
 * Alex OS — Risk: the legal envelope, current state and the trip record.
 *
 * The page is read-only.  It renders GET /alex/policy as the enforced
 * capital policy, current broker equity, governor trips and a closed-equity
 * curve.  Clearing a trip is never a UI button: it remains human-only.
 */
(function () {
  'use strict';

  const { el, esc, fmtMoney, fmtWhen } = UI;

  function tierFor(equity, tiers) {
    const value = Number(equity);
    if (!isFinite(value)) return null;
    for (const tier of tiers || []) {
      const min = Number(tier.min_equity);
      const max = tier.max_equity == null ? Infinity : Number(tier.max_equity);
      if (value >= min && value < max) return tier;
    }
    return (tiers || []).slice(-1)[0] || null;
  }

  function renderStats(account, policy, governor) {
    const cur = account?.currency || 'USD';
    const equity = account?.available ? Number(account.equity) : null;
    const tier = tierFor(equity, policy?.tiers);
    el('risk-equity').textContent = equity == null ? '—' : fmtMoney(equity, cur);
    el('risk-equity-sub').textContent = account?.available
      ? `balance ${fmtMoney(account.balance, cur)} · ${account.login}`
      : (account?.note || 'broker unavailable');
    el('risk-tier').textContent = tier ? `${tier.name.replace(/_/g, ' ')}` : '—';
    el('risk-tier-sub').textContent = tier ? `${tier.risk_low_pct}–${tier.risk_high_pct}% per trade · ${tier.live_allowed ? 'live allowed' : 'paper/cent only'}` : 'policy tier';
    const caps = governor?.policy_caps || {};
    const basePct = tier ? Number(tier.base_risk_pct) : null;
    el('risk-per-trade').textContent = equity == null || basePct == null
      ? '—'
      : fmtMoney(equity * (basePct / 100), cur);
    el('risk-per-trade-sub').textContent = tier
      ? `policy base ${basePct}% · live runner cap ${caps.max_risk_per_trade_pct ?? policy?.mandate?.max_risk_per_trade_pct ?? '—'}%`
      : 'policy base unavailable';
    el('risk-governor').textContent = governor?.state || '—';
    el('risk-governor-sub').textContent = governor?.tripped ? `TRIP: ${governor.trip_reason || '?'}` : 'kill switch in the top bar';
  }

  function renderMandate(policy) {
    const m = policy?.mandate || {};
    const rows = [
      ['Mandate version', m.version || '—'],
      ['Max risk / trade', `${m.max_risk_per_trade_pct ?? '—'}%`],
      ['Max aggregate stop risk', `${m.max_aggregate_stop_risk_pct ?? '—'}%`],
      ['Max daily loss', `${m.max_daily_loss_pct ?? '—'}%`],
      ['Max weekly loss', `${m.max_weekly_loss_pct ?? '—'}%`],
      ['Drawdown halt', `${m.max_drawdown_pct ?? '—'}%`],
      ['Max concurrent positions', m.max_concurrent_positions ?? '—'],
      ['Approved', m.approved_at || '—'],
    ];
    el('risk-mandate').innerHTML = `<div class="evidence">${rows.map(([k, v]) => `
      <div class="evidence-row"><div class="k">${esc(k)}</div><div class="v num">${esc(String(v))}</div></div>`).join('')}</div>`;
  }

  function renderTiers(policy, account) {
    const tiers = policy?.tiers || [];
    const current = tierFor(account?.available ? account.equity : null, tiers);
    el('risk-tiers').innerHTML = tiers.length
      ? `<div class="table-wrap"><table class="table">
          <thead><tr><th>Tier</th><th>Equity band</th><th>Risk band</th><th>Base</th><th>Live</th></tr></thead>
          <tbody>${tiers.map((t) => `
            <tr style="${current && t.name === current.name ? 'background:rgba(47,214,163,.06)' : ''}">
              <td><strong>${esc(t.name.replace(/_/g, ' '))}</strong>${current && t.name === current.name ? ' <span class="badge badge-success">CURRENT</span>' : ''}</td>
              <td>${t.max_equity == null ? `$${Number(t.min_equity).toLocaleString()}+` : `$${Number(t.min_equity).toLocaleString()}–$${Number(t.max_equity).toLocaleString()}`}</td>
              <td class="num">${t.risk_low_pct}–${t.risk_high_pct}%</td>
              <td class="num">${t.base_risk_pct}%</td>
              <td>${t.live_allowed ? '<span class="badge badge-success">allowed</span>' : '<span class="badge badge-warning">paper/cent</span>'}</td>
            </tr>`).join('')}</tbody></table></div>`
      : '<div class="empty-state">Policy tiers unavailable.</div>';
  }

  function renderModifiers(policy) {
    const dd = policy?.drawdown_modifier || {};
    const aggregate = policy?.aggregate || {};
    const halts = policy?.halts || {};
    const promotion = policy?.promotion || {};
    el('risk-modifiers').innerHTML = `
      <div class="evidence">
        <div class="evidence-row"><div class="k">De-risk at drawdown</div><div class="v num">${dd.de_risk_at_pct ?? '—'}%</div></div>
        <div class="evidence-row"><div class="k">De-risked floor</div><div class="v num">${dd.floor_pct ?? '—'}%</div></div>
        <div class="evidence-row"><div class="k">Halt at drawdown</div><div class="v num">${dd.halt_at_pct ?? '—'}%</div></div>
        <div class="evidence-row"><div class="k">USD cluster cap</div><div class="v num">${aggregate.max_cluster_stop_risk_pct ?? '—'}%</div></div>
        <div class="evidence-row"><div class="k">Daily / weekly halt</div><div class="v num">${halts.daily_loss_pct ?? '—'}% / ${halts.weekly_loss_pct ?? '—'}%</div></div>
        <div class="evidence-row"><div class="k">Promotion evidence</div><div class="v">${promotion.closed_trades ?? '—'} trades · PF ≥ ${promotion.profit_factor ?? '—'} · DD &lt; ${promotion.max_drawdown_pct_lt ?? '—'}% · human sign-off</div></div>
      </div>
      <div class="hint mt-2">Daily/week start equity and the high-water mark are owned by the live runner. This page does not fabricate baselines it cannot read. The policy base is the S2 decision; the live runner still uses its mandate cap until the reviewed S3/S4 wiring lands.</div>`;
  }

  function renderTrips(audit) {
    const events = (audit && audit.events) || [];
    el('risk-trips').innerHTML = events.length
      ? `<div class="table-wrap"><table class="table">
          <thead><tr><th>When</th><th>Event</th><th>Reason</th></tr></thead>
          <tbody>${events.slice(-20).reverse().map((e) => `
            <tr><td class="text-muted nowrap">${esc(e.at || e.timestamp || '—')}</td>
              <td class="mono">${esc(e.event || e.type || 'event')}</td>
              <td>${esc(e.reason || '—')}</td></tr>`).join('')}</tbody></table></div>`
      : '<div class="empty-state"><span class="big">🛡️</span>No governor trips or refusals recorded in this process.</div>';
  }

  function renderCurve(curve) {
    const points = (curve && curve.points) || [];
    el('risk-curve-note').textContent = curve?.available
      ? `${curve.basis || 'closed deals'} · ${points.length} point(s)`
      : (curve?.note || 'No broker history available.');
    el('risk-curve-empty').classList.toggle('hidden', points.length >= 1 && curve?.available);
    if (!curve?.available || !points.length) return;
    const canvas = el('risk-curve');
    if (!canvas) return;
    if (points.length === 1) {
      el('risk-curve-empty').classList.remove('hidden');
      el('risk-curve-empty').textContent = 'One closed-equity point only — the curve fills as broker deals accumulate.';
      return;
    }
    window.AlexCharts.lines(canvas, [{ name: 'Closed equity', values: points.map((p) => Number(p.equity)) }], { height: 260 });
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card-grid grid-4 mb-4">
        <div class="card stat-card"><div class="stat-label">Equity</div><div class="stat-value" id="risk-equity">…</div><div class="stat-sub" id="risk-equity-sub">broker truth</div></div>
        <div class="card stat-card"><div class="stat-label">Capital Tier</div><div class="stat-value" style="font-size:var(--fs-xl)" id="risk-tier">…</div><div class="stat-sub" id="risk-tier-sub">S2 policy</div></div>
        <div class="card stat-card"><div class="stat-label">Policy Risk / Trade</div><div class="stat-value" id="risk-per-trade">…</div><div class="stat-sub" id="risk-per-trade-sub">mandate</div></div>
        <div class="card stat-card"><div class="stat-label">Governor</div><div class="stat-value" style="font-size:var(--fs-xl)" id="risk-governor">…</div><div class="stat-sub" id="risk-governor-sub">execution state</div></div>
      </div>

      <div class="card-grid grid-2 mb-4">
        <div class="card"><div class="card-title">Mandate Limits (v1.0 — immutable here)</div><div id="risk-mandate"><div class="skeleton" style="width:75%"></div></div></div>
        <div class="card"><div class="card-title">Drawdown Modifier &amp; Guards</div><div id="risk-modifiers"><div class="skeleton" style="width:75%"></div></div></div>
      </div>

      <div class="card mb-4">
        <div class="flex-between"><div class="card-title" style="margin:0">Equity Curve</div><span class="badge badge-muted">closed deals</span></div>
        <div class="text-muted" id="risk-curve-note" style="font-size:var(--fs-sm);margin-top:6px"></div>
        <div class="mt-4"><canvas id="risk-curve" data-h="260"></canvas></div>
        <div class="empty-state" id="risk-curve-empty"><span class="big">📈</span>Waiting for the first closed deals.</div>
        <div class="hint mt-2">Closed-deal equity includes commission and swap. It is not a mark-to-market curve and does not include floating P&amp;L.</div>
      </div>

      <div class="card mb-4">
        <div class="flex-between"><div class="card-title" style="margin:0">Capital Tiers</div><span class="badge badge-info" id="risk-policy-version">policy —</span></div>
        <div class="text-muted" id="risk-policy-warning" style="font-size:var(--fs-sm);margin:6px 0 12px"></div>
        <div id="risk-tiers"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>
      </div>

      <div class="card">
        <div class="flex-between"><div class="card-title" style="margin:0">Trips &amp; Refusals</div><span class="badge badge-warning">clearing is human-only</span></div>
        <div id="risk-trips"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>
        <div class="hint mt-2">A trip is not cleared by this page. There is no one-click recover: the signed window, risk state and kill switch stay authoritative.</div>
      </div>
    `;

    const results = await Promise.allSettled([
      API.get('/alex/account'),
      API.get('/alex/policy'),
      API.get('/execution/governor/status'),
      API.get('/execution/governor/audit'),
      API.get('/alex/risk/equity-curve?days=30'),
    ]);
    const value = (i, fallback = null) => results[i].status === 'fulfilled' ? results[i].value : fallback;
    const account = value(0, { available: false, note: results[0].reason?.message });
    const policyEnvelope = value(1);
    const policy = policyEnvelope?.policy || null;
    const governor = value(2);
    const audit = value(3);
    const curve = value(4, { available: false, note: results[4].reason?.message, points: [] });

    renderStats(account, policy, governor);
    renderMandate(policy);
    renderTiers(policy, account);
    renderModifiers(policy);
    renderTrips(audit);
    renderCurve(curve);
    el('risk-policy-version').textContent = `policy ${policy?.version || '—'}`;
    el('risk-policy-warning').textContent = policyEnvelope?.warning || (policyEnvelope?.in_sync ? 'Stored snapshot is in sync with enforced code.' : '');
  }

  window.Router.register('risk', {
    title: 'Risk',
    subtitle: 'Mandate · capital tiers · drawdown modifier · trips · closed-equity curve',
    icon: '🛡',
    mount,
  });
})();
