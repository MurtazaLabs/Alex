/**
 * Alex OS — Settings: permission ladder 0–4, capability self-check and audit.
 *
 * The UI is not the security boundary.  The server enforces the environment
 * ceiling, level-4 password re-auth, typed reason, lockout and audit.  This
 * page only renders what /alex/permissions and /alex/capabilities return.
 */
(function () {
  'use strict';

  const { el, esc, toast, modal, fmtWhen } = UI;

  let _permissions = null;
  let _capabilities = null;

  function levelCard(row, current, ceiling, lockout) {
    const disabled = Number(row.level) > ceiling || Number(row.level) === Number(current) || lockout > 0;
    const isCurrent = Number(row.level) === Number(current);
    const isLive = row.level === 4;
    const tools = (row.new_tools || []).slice(0, 6);
    return `
      <div class="card" style="border-left:3px solid ${isCurrent ? 'var(--accent)' : isLive ? 'var(--danger)' : 'var(--border-default)'}">
        <div class="flex-between">
          <div>
            <div class="flex" style="gap:8px">
              <strong>Level ${row.level} · ${esc(row.label)}</strong>
              ${isCurrent ? '<span class="badge badge-success">CURRENT</span>' : ''}
              ${isLive ? '<span class="badge badge-danger">LIVE AUTHORITY</span>' : ''}
              ${Number(row.level) > ceiling ? '<span class="badge badge-warning">ABOVE ENV CEILING</span>' : ''}
            </div>
            <div class="hint mt-1">${esc((row.authority || []).join(' · ') || 'No state authority listed.')}</div>
          </div>
          <button class="btn btn-sm ${isLive ? 'btn-danger' : 'btn-primary'}" data-level="${row.level}" ${disabled ? 'disabled' : ''}>
            ${isCurrent ? 'Active' : isLive ? 'Unlock level 4' : `Set level ${row.level}`}
          </button>
        </div>
        <div class="mt-2 text-secondary" style="font-size:var(--fs-sm)">
          <strong>New tools:</strong> ${tools.length ? tools.map((t) => `<span class="badge badge-muted">${esc(t)}</span>`).join(' ') : '<span class="text-muted">none</span>'}
          <span class="text-muted"> · ${(row.tools_available || []).length} available at this level</span>
        </div>
      </div>`;
  }

  function renderPermissions() {
    const p = _permissions || {};
    const current = Number(p.current_level ?? 0);
    const ceiling = Number(p.ceiling ?? 0);
    const lockout = Number(p.lockout_seconds_remaining || 0);
    el('set-perm-summary').innerHTML = `
      <div class="evidence">
        <div class="evidence-row"><div class="k">Current</div><div class="v"><span class="badge ${p.live_authority ? 'badge-danger' : 'badge-info'}">L${current} · ${esc(p.current_label || '?')}</span></div></div>
        <div class="evidence-row"><div class="k">Effective</div><div class="v">L${esc(p.effective_level ?? current)} · ${esc(p.effective_label || '?')}</div></div>
        <div class="evidence-row"><div class="k">Environment ceiling</div><div class="v mono">L${ceiling}</div></div>
        <div class="evidence-row"><div class="k">Level 4 password</div><div class="v">${p.level4_password_required ? 'required + typed reason + audit' : 'not configured'}</div></div>
        <div class="evidence-row"><div class="k">Failure lockout</div><div class="v">${lockout > 0 ? `<span class="badge badge-danger">${lockout}s remaining</span>` : 'clear'}</div></div>
      </div>`;
    el('set-levels').innerHTML = (p.levels || []).map((row) => levelCard(row, current, ceiling, lockout)).join('');
    el('set-levels').querySelectorAll('[data-level]').forEach((btn) => {
      btn.addEventListener('click', () => changeLevel(Number(btn.dataset.level)));
    });
    el('set-audit').innerHTML = (p.recent_audit || []).length
      ? `<div class="table-wrap"><table class="table">
          <thead><tr><th>When</th><th>From → To</th><th>Result</th><th>Reason</th></tr></thead>
          <tbody>${(p.recent_audit || []).map((a) => `
            <tr>
              <td class="text-muted nowrap">${fmtWhen(a.created_at)}</td>
              <td class="mono">${esc(a.from_level)} → ${esc(a.to_level)}</td>
              <td>${a.success ? '<span class="badge badge-success">ok</span>' : '<span class="badge badge-danger">refused</span>'}</td>
              <td>${esc(a.reason || '—')}${a.ip ? ` <span class="text-muted">(${esc(a.ip)})</span>` : ''}</td>
            </tr>`).join('')}</tbody></table></div>`
      : '<div class="empty-state">No permission changes audited yet.</div>';
  }

  function renderCapabilities() {
    const m = _capabilities || {};
    const can = (m.capabilities && m.capabilities.can) || [];
    const cannot = m.capabilities?.cannot || [];
    const blockers = m.blockers || [];
    el('set-cap-can').innerHTML = can.length
      ? can.slice(0, 24).map((t) => `<div class="evidence-row"><div class="k mono">${esc(t.name)}</div><div class="v">${esc(t.description || '')} <span class="text-muted">L${esc(t.required_level)}</span></div></div>`).join('')
      : '<div class="text-muted">No tools available at this level.</div>';
    el('set-cap-cannot').innerHTML = cannot.length
      ? cannot.slice(0, 24).map((t) => `<div class="evidence-row"><div class="k mono">${esc(t.name)}</div><div class="v">${esc(t.description || '')}<div class="hint">${esc(t.reason || '')}</div></div></div>`).join('')
      : '<div class="text-muted">No locked items reported.</div>';
    el('set-cap-blockers').innerHTML = blockers.length
      ? blockers.map((b) => `<div style="padding:5px 0;border-bottom:1px dashed var(--border-subtle)">⚠ ${esc(b)}</div>`).join('')
      : '<div class="text-success">No blockers reported.</div>';
    el('set-cap-meta').textContent = m.generated_at
      ? `Generated ${fmtWhen(m.generated_at)} · effective L${m.permission?.effective_level ?? '?'} · ceiling L${m.permission?.ceiling ?? '?'}`
      : '';
  }

  function renderSystem(st) {
    const llm = st.llm || {};
    const feed = st.feed_health || [];
    el('set-system').innerHTML = `
      <div class="evidence">
        <div class="evidence-row"><div class="k">Active feed</div><div class="v"><span class="badge badge-info">${esc(String(st.data_source || '—').toLowerCase())}</span></div></div>
        <div class="evidence-row"><div class="k">Feed chain</div><div class="v">${feed.length ? feed.map((f) => `${esc(f.name || f.provider || '?')}${f.healthy === false ? ' ✗' : ' ✓'}`).join(' → ') : '—'}</div></div>
        <div class="evidence-row"><div class="k">LLM model</div><div class="v mono">${esc(llm.reasoning_model || llm.model || '—')}</div></div>
        <div class="evidence-row"><div class="k">LLM budget</div><div class="v mono">${esc(llm.daily_budget ?? llm.daily_token_budget ?? '—')} limit · ${esc(llm.tokens_used_today ?? '—')} used today</div></div>
        <div class="evidence-row"><div class="k">LLM available</div><div class="v">${llm.available === false ? '<span class="badge badge-warning">fallback templates</span>' : '<span class="badge badge-success">yes</span>'}</div></div>
        <div class="evidence-row"><div class="k">Backups</div><div class="v"><span class="badge badge-muted">S5 — not wired yet</span></div></div>
      </div>`;
  }

  function changeLevel(level) {
    const p = _permissions || {};
    const row = (p.levels || []).find((r) => Number(r.level) === level);
    if (!row) return;
    const id = `perm-${Date.now()}`;
    const isLive = level === 4;
    modal.show({
      title: `Set permission level ${level} — ${row.label}`,
      body: `
        ${isLive ? '<div class="card mb-4" style="border-color:rgba(255,107,126,.45)"><strong style="color:var(--danger)">LIVE AUTHORITY</strong><div class="hint mt-1">This raises the system to level 4. The signed window, mandate, broker gate, risk state and kill switch still apply. It does not authorize an order by itself.</div></div>' : ''}
        <div class="text-secondary mb-4">${esc((row.authority || []).join(' · '))}</div>
        <div class="field"><label>Reason (required, audited)</label><input class="input" id="${id}-reason" placeholder="why this level is needed"></div>
        ${isLive ? `<div class="field"><label>Operator password</label><input class="input" id="${id}-password" type="password" autocomplete="current-password" placeholder="re-authenticate for level 4"></div>` : ''}
        <div class="hint">Every attempt is audited, including failures. The environment ceiling is L${esc(p.ceiling ?? '?')}.</div>
      `,
      footer: `<button class="btn" id="${id}-cancel">Cancel</button><button class="btn ${isLive ? 'btn-danger' : 'btn-primary'}" id="${id}-go">Confirm level ${level}</button>`,
    });
    el(`${id}-cancel`).addEventListener('click', () => modal.hide());
    el(`${id}-go`).addEventListener('click', async () => {
      const reason = el(`${id}-reason`).value.trim();
      if (reason.length < 3) { toast.warning('Type a reason (at least 3 characters)'); return; }
      const body = { level, reason };
      if (isLive) {
        const password = el(`${id}-password`).value;
        if (!password) { toast.warning('Level 4 requires the operator password'); return; }
        body.password = password;
      }
      const ok = await modal.confirm({
        title: 'Confirm permission change',
        message: `Change the permission level to <strong>${level}</strong>? This is audited and takes effect immediately.`,
        confirmLabel: `Set level ${level}`,
        danger: isLive,
      });
      if (!ok) return;
      try {
        const res = await API.post('/alex/permissions', body);
        toast.success(res.changed ? `Permission level changed to ${res.to_level}` : 'Level already current');
        await Shell.refreshPermission();
        await load();
      } catch (err) {
        toast.error(err.message);
        await load();
      }
    });
  }

  async function load() {
    const results = await Promise.allSettled([
      API.get('/alex/permissions'),
      API.get('/alex/capabilities'),
      API.get('/alex/status'),
    ]);
    _permissions = results[0].status === 'fulfilled' ? results[0].value : null;
    _capabilities = results[1].status === 'fulfilled' ? results[1].value : null;
    if (!_permissions) {
      el('set-perm-summary').innerHTML = `<div class="empty-state">⚠️ ${esc(results[0].reason?.message || 'Permissions unavailable')}</div>`;
      return;
    }
    State.permissions = _permissions;
    renderPermissions();
    renderCapabilities();
    renderSystem(results[2].status === 'fulfilled' ? results[2].value : {});
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card-grid grid-2 mb-4">
        <div class="card">
          <div class="flex-between"><div class="card-title" style="margin:0">Current Authority</div><span class="badge badge-muted">human-only changes</span></div>
          <div id="set-perm-summary"><div class="skeleton" style="width:75%"></div></div>
        </div>
        <div class="card">
          <div class="card-title">System &amp; LLM Budget</div>
          <div id="set-system"><div class="skeleton" style="width:70%"></div></div>
        </div>
      </div>

      <div class="card mb-4">
        <div class="flex-between"><div class="card-title" style="margin:0">Permission Ladder 0–4</div><span class="badge badge-warning">level 4 needs password</span></div>
        <div class="hint mb-4">Capabilities are generated from the server tool registry, not hand-written. The environment ceiling is enforced server-side; no button can exceed it.</div>
        <div class="card-grid mb-4" id="set-levels"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>
        <div class="card-title">Recent Permission Audit</div>
        <div id="set-audit"><div class="skeleton" style="width:80%"></div></div>
      </div>

      <div class="card mb-4">
        <div class="flex-between"><div class="card-title" style="margin:0">Capability Self-Check</div><span class="badge badge-info" id="set-cap-meta"></span></div>
        <div class="card-grid grid-2 mt-4">
          <div><div class="text-secondary mb-2"><strong>What I can do</strong></div><div id="set-cap-can"><div class="skeleton" style="width:80%"></div></div></div>
          <div><div class="text-secondary mb-2"><strong>What I cannot do</strong></div><div id="set-cap-cannot"><div class="skeleton" style="width:80%"></div></div></div>
        </div>
        <div class="card-title mt-4">Current Blockers</div>
        <div id="set-cap-blockers"><div class="skeleton" style="width:80%"></div></div>
      </div>

      <div class="card">
        <div class="card-title">Safety Rules</div>
        <div class="hint">No self-promotion: Alex can display and request a level, never execute a change. Level 4 is bounded by the signed live window and the mandate. The UI never stores the operator password beyond the request.</div>
      </div>
    `;
    await load();
  }

  window.Router.register('settings', {
    title: 'Settings',
    subtitle: 'Permissions 0–4 · capability self-check · audit · LLM budget',
    icon: '⚙',
    mount,
  });
})();
