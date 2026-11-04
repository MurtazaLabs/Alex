/**
 * Alex OS — Instruments: registry, broker mapping, specs and staged enablement.
 *
 * Safety contract:
 * - new instruments always start unvalidated / non-live (server-enforced)
 * - live_approved is never reachable from this UI
 * - enabling live is not offered; disabling live is offered as a safe action
 * - delete is blocked server-side for live-enabled instruments or open exposure
 */
(function () {
  'use strict';

  const { el, esc, toast, modal } = UI;

  let _instruments = [];
  let _canEdit = false;

  function badgeState(row) {
    if (row.enabled_live) return '<span class="badge badge-danger">LIVE</span>';
    if (row.validation_state === 'live_approved') return '<span class="badge badge-warning">LIVE APPROVED · disabled</span>';
    if (row.enabled_demo) return '<span class="badge badge-info">DEMO</span>';
    if (row.enabled_paper) return '<span class="badge badge-success">PAPER</span>';
    return '<span class="badge badge-muted">STAGED</span>';
  }

  function specRows(row) {
    return [
      ['Broker symbol', row.broker_symbol],
      ['Asset / quote', `${row.asset_class} · ${row.quote_currency}`],
      ['Contract size', row.contract_size],
      ['Digits / point', `${row.digits} · ${row.point}`],
      ['Volume', `${row.volume_min}–${row.volume_max} (step ${row.volume_step})`],
      ['Spread ceiling', `${row.spread_ceiling} ${row.spread_unit}`],
      ['Risk cap', `${row.risk_cap_pct}% · cluster ${row.cluster}`],
      ['Sessions', (row.sessions || []).join(', ') || '—'],
      ['Weekend flatten', row.weekend_flatten ? `${row.weekend_flatten_minutes} min buffer` : 'off'],
      ['Spec version', row.spec_version],
    ];
  }

  function rowCard(row) {
    const canToggle = _canEdit;
    const paper = canToggle
      ? `<button class="btn btn-sm" data-act="paper" data-id="${esc(row.id)}" data-on="${row.enabled_paper ? '0' : '1'}">${row.enabled_paper ? 'Disable paper' : 'Enable paper'}</button>`
      : '';
    const demo = canToggle
      ? `<button class="btn btn-sm" data-act="demo" data-id="${esc(row.id)}" data-on="${row.enabled_demo ? '0' : '1'}">${row.enabled_demo ? 'Disable demo' : 'Enable demo'}</button>`
      : '';
    const live = row.enabled_live && canToggle
      ? `<button class="btn btn-sm btn-danger" data-act="live-off" data-id="${esc(row.id)}">Disable live</button>`
      : '';
    return `
      <div class="card mb-3" data-instrument="${esc(row.id)}">
        <div class="flex-between" style="align-items:flex-start">
          <div>
            <div class="flex" style="gap:8px;flex-wrap:wrap">
              <strong style="font-size:var(--fs-lg)">${esc(row.symbol)}</strong>
              ${badgeState(row)}
              <span class="badge badge-muted">${esc(row.validation_state)}</span>
              <span class="badge badge-muted">${esc(row.asset_class)}</span>
            </div>
            <div class="hint mt-1">${esc(row.notes || 'No notes recorded.')}</div>
          </div>
          <div class="flex" style="gap:6px;flex-wrap:wrap;justify-content:flex-end">
            ${canToggle ? `<button class="btn btn-sm" data-act="edit" data-id="${esc(row.id)}">Edit spec</button>
            ${live}${demo}${paper}
            <button class="btn btn-sm btn-danger" data-act="delete" data-id="${esc(row.id)}">Remove</button>`
              : '<span class="badge badge-muted">read-only</span>'}
          </div>
        </div>
        <div class="evidence mt-3">
          ${specRows(row).map(([k, v]) => `<div class="evidence-row"><div class="k">${esc(k)}</div><div class="v mono">${esc(String(v))}</div></div>`).join('')}
        </div>
      </div>`;
  }

  function renderList() {
    const box = el('inst-list');
    if (!_instruments.length) {
      box.innerHTML = '<div class="empty-state"><span class="big">🧭</span>No instruments registered. Add one below; it will start unvalidated and non-live.</div>';
      return;
    }
    box.innerHTML = _instruments.map(rowCard).join('');
    box.querySelectorAll('[data-act]').forEach((btn) => {
      btn.addEventListener('click', () => handleAction(btn.dataset.act, btn.dataset.id, btn.dataset.on));
    });
  }

  function numberField(label, id, value, extra = '') {
    return `<div class="field"><label>${esc(label)}</label><input class="input" id="${id}" type="number" step="any" value="${esc(String(value ?? ''))}" ${extra}></div>`;
  }

  async function savePatch(id, body, reason) {
    try {
      await API.patch(`/alex/instruments/${encodeURIComponent(id)}`, { ...body, notes: reason });
      toast.success('Instrument updated');
      await load();
    } catch (err) {
      toast.error(err.message);
    }
  }

  async function openEdit(row) {
    const id = `inst-edit-${Date.now()}`;
    modal.show({
      title: `Edit ${row.symbol}`,
      body: `
        <div class="hint mb-4">Live approval cannot be changed here. Use the signed validation flow; this form only edits mapping, spec and staged enablement.</div>
        <div class="field"><label>Broker symbol</label><input class="input" id="${id}-broker" value="${esc(row.broker_symbol || '')}"></div>
        <div class="grid-2 card-grid">
          ${numberField('Contract size', `${id}-contract`, row.contract_size, 'min="0"')}
          ${numberField('Digits', `${id}-digits`, row.digits, 'min="0" max="8"')}
          ${numberField('Point', `${id}-point`, row.point, 'min="0"')}
          ${numberField('Spread ceiling', `${id}-spread`, row.spread_ceiling, 'min="0"')}
          ${numberField('Risk cap %', `${id}-risk`, row.risk_cap_pct, 'min="0" max="0.25"')}
          <div class="field"><label>Cluster</label><input class="input" id="${id}-cluster" value="${esc(row.cluster || 'USD')}"></div>
        </div>
        <div class="flex mt-2" style="gap:16px;flex-wrap:wrap">
          <label class="flex" style="gap:6px"><input type="checkbox" id="${id}-paper" ${row.enabled_paper ? 'checked' : ''}> Paper enabled</label>
          <label class="flex" style="gap:6px"><input type="checkbox" id="${id}-demo" ${row.enabled_demo ? 'checked' : ''}> Demo enabled</label>
          <span class="text-muted" style="font-size:var(--fs-xs)">Live is controlled by validation + a separate human sign-off.</span>
        </div>
        <div class="field mt-4"><label>Reason / note</label><input class="input" id="${id}-reason" placeholder="why this spec changed"></div>
      `,
      footer: `<button class="btn" id="${id}-cancel">Cancel</button><button class="btn btn-primary" id="${id}-save">Save spec</button>`,
    });
    el(`${id}-cancel`).addEventListener('click', () => modal.hide());
    el(`${id}-save`).addEventListener('click', async () => {
      const reason = el(`${id}-reason`).value.trim();
      if (!reason) { toast.warning('A reason is required for the audit trail'); return; }
      const body = {
        broker_symbol: el(`${id}-broker`).value.trim(),
        contract_size: el(`${id}-contract`).value,
        digits: Number(el(`${id}-digits`).value),
        point: el(`${id}-point`).value,
        spread_ceiling: el(`${id}-spread`).value,
        risk_cap_pct: el(`${id}-risk`).value,
        cluster: el(`${id}-cluster`).value.trim(),
        enabled_paper: el(`${id}-paper`).checked,
        enabled_demo: el(`${id}-demo`).checked,
      };
      modal.hide();
      await savePatch(row.id, body, reason);
    });
  }

  async function handleAction(act, id, on) {
    const row = _instruments.find((i) => String(i.id) === String(id));
    if (!row) return;
    if (act === 'edit') { openEdit(row); return; }
    if (act === 'delete') {
      const ok = await modal.confirm({
        title: `Remove ${row.symbol}?`,
        message: 'The server refuses removal while the instrument is live-enabled or has an open position. This is audited.',
        confirmLabel: 'Remove instrument',
        danger: true,
      });
      if (!ok) return;
      try {
        await API.delete(`/alex/instruments/${encodeURIComponent(id)}`);
        toast.success(`${row.symbol} removed`);
        await load();
      } catch (err) { toast.error(err.message); }
      return;
    }
    if (act === 'live-off') {
      const ok = await modal.confirm({
        title: `Disable live trading for ${row.symbol}?`,
        message: 'This is the safe direction. Re-enabling live requires live_approved validation and a separate human sign-off outside this UI.',
        confirmLabel: 'Disable live',
        danger: true,
      });
      if (!ok) return;
      await savePatch(id, { enabled_live: false }, 'operator disabled live trading from Instruments');
      return;
    }
    const field = act === 'paper' ? 'enabled_paper' : 'enabled_demo';
    await savePatch(id, { [field]: on === '1' }, `operator ${on === '1' ? 'enabled' : 'disabled'} ${act} from Instruments`);
  }

  async function load() {
    try {
      const perms = State.permissions || await Shell.refreshPermission();
      const effective = Number(perms?.effective_level ?? 0);
      _canEdit = effective >= 2;
      const rows = await API.get('/alex/instruments');
      _instruments = Array.isArray(rows) ? rows : [];
      renderList();
      el('inst-count').textContent = `${_instruments.length} registered`;
      el('inst-perm').textContent = _canEdit
        ? `level ${effective} — staged enablement available`
        : `level ${effective} — read-only (level 2 required to edit)`;
      const add = el('inst-add');
      if (add) {
        add.disabled = !_canEdit;
        add.title = _canEdit ? '' : 'Level 2 is required to register instruments';
      }
    } catch (err) {
      el('inst-list').innerHTML = `<div class="empty-state">⚠️ ${esc(err.message)}</div>`;
    }
  }

  async function addInstrument() {
    const body = {
      symbol: el('inst-symbol').value.trim().toUpperCase(),
      broker_symbol: el('inst-broker').value.trim() || undefined,
      asset_class: el('inst-class').value,
      contract_size: el('inst-contract').value,
      digits: Number(el('inst-digits').value),
      point: el('inst-point').value,
      volume_min: el('inst-min').value || '0.01',
      spread_ceiling: el('inst-spread').value || '1.5',
      risk_cap_pct: el('inst-risk').value || '0.25',
      cluster: el('inst-cluster').value.trim() || 'USD',
      notes: el('inst-notes').value.trim() || 'added from Instruments',
    };
    if (!body.symbol || !body.contract_size || !body.point) {
      toast.error('Symbol, contract size and point are required');
      return;
    }
    try {
      const row = await API.post('/alex/instruments', body);
      toast.success(`${row.symbol} registered — unvalidated, non-live`);
      ['inst-symbol', 'inst-broker', 'inst-notes'].forEach((id) => { el(id).value = ''; });
      await load();
    } catch (err) {
      toast.error(err.message);
    }
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card mb-4">
        <div class="flex-between">
          <div class="card-title" style="margin:0">Registered Instruments</div>
          <div class="flex" style="gap:8px;flex-wrap:wrap">
            <span class="badge badge-muted" id="inst-count">…</span>
            <span class="badge badge-info" id="inst-perm">permission —</span>
            <button class="btn btn-sm" id="inst-refresh">⟳ Refresh</button>
          </div>
        </div>
        <div class="hint mb-4">Canonical symbol is the registry key; the broker symbol is its MT5 mapping. New rows always start unvalidated and non-live. live_approved is not reachable here.</div>
        <div id="inst-list"><div class="skeleton" style="width:80%"></div><div class="skeleton" style="width:60%"></div></div>
      </div>

      <div class="card">
        <div class="card-title">Add Instrument</div>
        <div class="card-grid grid-4">
          <div class="field"><label>Canonical symbol</label><input class="input" id="inst-symbol" placeholder="AUD/USD"></div>
          <div class="field"><label>Broker symbol (optional)</label><input class="input" id="inst-broker" placeholder="AUDUSDm"></div>
          <div class="field"><label>Asset class</label><select class="input" id="inst-class"><option value="fx">FX</option><option value="metal">Metal</option></select></div>
          <div class="field"><label>Cluster</label><input class="input" id="inst-cluster" value="USD"></div>
          ${numberField('Contract size', 'inst-contract', '100000', 'min="0"')}
          ${numberField('Digits', 'inst-digits', '5', 'min="0" max="8"')}
          ${numberField('Point', 'inst-point', '0.00001', 'min="0"')}
          ${numberField('Volume min', 'inst-min', '0.01', 'min="0"')}
          ${numberField('Spread ceiling', 'inst-spread', '1.5', 'min="0"')}
          ${numberField('Risk cap %', 'inst-risk', '0.25', 'min="0" max="0.25"')}
          <div class="field" style="grid-column:span 2"><label>Notes</label><input class="input" id="inst-notes" placeholder="why this instrument is being added"></div>
        </div>
        <div class="flex-between mt-4">
          <div class="hint">Server rules: max risk cap is the mandate's 0.25%; a new row cannot be live; delete is blocked with open exposure.</div>
          <button class="btn btn-primary" id="inst-add">+ Register instrument</button>
        </div>
      </div>
    `;
    el('inst-refresh').addEventListener('click', load);
    el('inst-add').addEventListener('click', addInstrument);
    await load();
  }

  window.Router.register('instruments', {
    title: 'Instruments',
    subtitle: 'Broker mapping · specs · staged paper/demo enablement · no live promotion',
    icon: '🧭',
    mount,
  });
})();
