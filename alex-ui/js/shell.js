/**
 * Alex OS — Shell: navigation registry, status bar, login gate, global actions.
 *
 * S3 surface: Chat · Monitor · MT5 · Instruments · Risk · Research ·
 * Knowledge · Settings.  Dashboard/Markets/Signals/Trading/Strategies/
 * Experiments/Account are dead routes and are intentionally not loaded.
 *
 * Safety controls live in the persistent top bar, not in a page: permission
 * badge, kill switch, feed/LLM health.  The UI is never the security
 * boundary; every action is still enforced server-side.
 */
(function () {
  'use strict';

  const { el, esc, toast, modal } = UI;

  const NAV = [
    { id: 'chat',        label: 'Chat',        icon: '💬' },
    { id: 'monitor',     label: 'Monitor',     icon: '▦', group: 'Operate' },
    { id: 'mt5',         label: 'MT5',         icon: '🔌' },
    { id: 'instruments', label: 'Instruments', icon: '🧭' },
    { id: 'risk',        label: 'Risk',        icon: '🛡' },
    { id: 'research',    label: 'Research',    icon: '🔬', group: 'Research' },
    { id: 'knowledge',   label: 'Knowledge',   icon: '📚' },
    { id: 'settings',    label: 'Settings',    icon: '⚙', group: 'System' },
  ];

  function buildNav() {
    const nav = el('nav');
    let group = null;
    let html = '';
    NAV.forEach((item) => {
      if (item.group && item.group !== group) {
        group = item.group;
        html += `<div class="nav-label">${esc(group)}</div>`;
      }
      html +=
        `<button class="nav-item" data-page="${item.id}" onclick="location.hash='#/${item.id}'">` +
          `<span class="ico">${item.icon}</span><span>${esc(item.label)}</span>` +
          (item.id === 'research' ? `<span class="nav-badge hidden" id="nav-badge-research"></span>` : '') +
        `</button>`;
    });
    nav.innerHTML = html;
  }

  function setFeed(name) {
    State.feed = name;
    const f = String(name || '—').toLowerCase();
    el('st-feed').textContent = f;
    el('sb-feed').textContent = f;
    const chip = el('tb-feed');
    if (chip) chip.textContent = `feed ${f}`;
  }

  /* ---------------- Statusbar widgets: feed lights + LLM chain ---------------- */

  function setFeedLights(health) {
    const box = el('st-feed-lights');
    if (!box) return;
    const list = Array.isArray(health) ? health : [];
    if (!list.length) { box.innerHTML = ''; box.title = 'No feed health data'; return; }
    box.innerHTML = list.map((f) => {
      const ok = f.healthy !== false;
      const name = String(f.name || f.provider || '?').toLowerCase();
      return `<span class="dot ${ok ? 'dot-ok' : 'dot-bad'}" title="${name}: ${ok ? 'healthy' : 'down'} (✓${f.total_successes ?? 0} ✗${f.total_failures ?? 0})"></span>`;
    }).join('');
  }

  async function refreshLlmChip() {
    const chip = el('st-llm-model');
    if (!chip) return;
    try {
      const st = await API.get('/alex/status');
      const llm = (st && st.llm) || {};
      const chain = Array.isArray(llm.provider_chain) && llm.provider_chain.length
        ? llm.provider_chain.join('→') : 'openrouter→unorouter';
      const model = String(llm.reasoning_model || llm.model || '—').split('/').pop();
      const budget = llm.daily_budget ? ` · ${llm.tokens_used_today ?? 0}/${llm.daily_budget} tok` : '';
      chip.textContent = model;
      el('st-llm').title = `LLM chain: ${chain} · ${llm.openrouter_configured ? 'OpenRouter✓' : 'OpenRouter✗'} ${llm.unorouter_configured ? 'UnoRouter✓' : 'UnoRouter✗'}${budget}`;
      const top = el('tb-llm');
      if (top) {
        top.textContent = `LLM ${model}`;
        top.title = `LLM chain: ${chain}${budget}`;
        top.className = 'badge ' + (llm.available === false ? 'badge-warning' : 'badge-info');
      }
    } catch {
      chip.textContent = '—';
      const top = el('tb-llm');
      if (top) top.textContent = 'LLM —';
    }
  }

  /* ---------------- Permission badge + LIVE AUTHORITY banner ---------------- */

  async function refreshPermission() {
    const chip = el('tb-perm');
    try {
      const p = await API.get('/alex/permissions');
      State.permissions = p;
      if (chip) {
        const current = Number(p.current_level);
        const effective = Number(p.effective_level);
        const suffix = current !== effective ? ` (capped ${effective})` : '';
        chip.textContent = `L${current} · ${String(p.current_label || '').toUpperCase()}${suffix}`;
        chip.className = 'btn btn-sm ' + (p.live_authority ? 'btn-danger' : '');
        chip.title = `Permission level ${current}/${p.ceiling} — click to open Settings`;
      }
      const banner = el('live-banner');
      if (banner) banner.classList.toggle('hidden', !p.live_authority);
      return p;
    } catch (err) {
      if (chip) {
        chip.textContent = 'L? · permissions';
        chip.title = err.message || 'permission status unavailable';
        chip.className = 'btn btn-sm btn-danger';
      }
      return null;
    }
  }

  /* ---------------- Persistent kill switch ---------------- */

  function paintKillSwitch(status) {
    const btn = el('btn-kill');
    if (!btn) return;
    if (!status) {
      btn.textContent = '🛑 Kill switch';
      btn.title = 'Governor status unavailable — open Risk';
      return;
    }
    const tripped = !!status.tripped;
    btn.textContent = tripped ? '🛑 TRIPPED' : '🛑 Kill switch';
    btn.title = tripped
      ? `Governor halted: ${status.trip_reason || 'manual'} — clear is human-only on the Risk page`
      : `Trip the execution governor now (state ${status.state})`;
    btn.disabled = tripped;
    btn.className = 'btn btn-sm btn-danger' + (tripped ? ' kill-tripped' : '');
  }

  async function refreshKillSwitch() {
    try {
      const status = await API.get('/execution/governor/status');
      State.governor = status;
      paintKillSwitch(status);
      return status;
    } catch {
      paintKillSwitch(null);
      return null;
    }
  }

  async function killSwitch() {
    const status = State.governor || await refreshKillSwitch();
    if (status && status.tripped) {
      toast.warning('Kill switch is already tripped. Clearing it is human-only and not exposed as a one-click action.');
      return;
    }
    const ok = await modal.confirm({
      title: 'Trip the kill switch?',
      message: 'This halts the execution governor immediately. It does not close positions; the trip policy is POSITION_HOLD. ' +
        'Clearing a trip is a human-only action and is not automatic.',
      confirmLabel: 'Trip kill switch',
      danger: true,
    });
    if (!ok) return;
    try {
      const res = await API.post('/execution/governor/trip', { reason: 'operator topbar kill switch' });
      await refreshKillSwitch();
      toast.warning(`Kill switch tripped: ${res.reason || 'manual'}`);
      window.dispatchEvent(new CustomEvent('alex:kill', { detail: res }));
    } catch (err) {
      toast.error(err.message);
    }
  }

  function setClock() {
    const tick = () => {
      const c = el('st-clock');
      if (c) c.textContent = new Date().toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    };
    tick();
    setInterval(tick, 1000);
  }

  function setBadges(overview) {
    const b = el('nav-badge-research');
    if (!b || !overview) return;
    const n = Number(overview.probation_active || 0);
    b.textContent = String(n);
    b.classList.toggle('hidden', n === 0);
  }

  /* ---------------- Login gate ---------------- */

  function showLogin() {
    el('login-overlay').classList.add('open');   // pure CSS display
    el('login-error').classList.remove('show');
    setTimeout(() => el('login-user').focus(), 60);
  }

  function hideLogin() { el('login-overlay').classList.remove('open'); }

  async function doLogin() {
    const btn = el('login-go');
    const user = el('login-user').value.trim();
    const pass = el('login-pass').value;
    const errBox = el('login-error');
    errBox.classList.remove('show');
    if (!user || !pass) {
      errBox.textContent = 'Enter your username and password.';
      errBox.classList.add('show');
      return;
    }
    btn.disabled = true;
    btn.textContent = 'Signing in…';
    try {
      await API.login(user, pass);
      hideLogin();
      el('login-pass').value = '';
      await enterApp();
      toast.success('Welcome back');
    } catch (err) {
      errBox.textContent = err.message || 'Sign-in failed';
      errBox.classList.add('show');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Sign in';
    }
  }

  /* ---------------- App lifecycle ---------------- */

  async function enterApp() {
    try { State.user = await API.get('/auth/me'); } catch { State.user = null; }
    el('st-user').textContent = State.user ? `👤 ${State.user.username}` : '';
    try {
      const ov = await API.get('/alex/overview');
      setFeed(ov.data_source);
      setFeedLights(ov.feed_health);
      el('st-pairs').textContent = (ov.watchlist || []).length || '—';
      setBadges(ov);
    } catch { setFeed(null); }
    refreshLlmChip();
    refreshPermission();
    refreshKillSwitch();
    if (!Router.current()) Router.start('monitor');
    else Router.navigate(Router.current(), { force: true });
    WS.connect();
  }

  async function logout() {
    await API.logout();
    location.reload();
  }

  /* ---------------- Wire-up ---------------- */

  document.addEventListener('DOMContentLoaded', () => {
    // Scripts executed and the shell exists — boot is proven. Data loading may
    // still be in flight, but that is not a boot failure.
    window.__alexBooted = true;
    window.__bootHide && window.__bootHide();
    buildNav();
    setClock();
    el('login-go').addEventListener('click', doLogin);
    el('login-pass').addEventListener('keydown', (e) => { if (e.key === 'Enter') doLogin(); });
    el('login-user').addEventListener('keydown', (e) => { if (e.key === 'Enter') doLogin(); });
    el('btn-logout').addEventListener('click', logout);
    el('btn-kill').addEventListener('click', killSwitch);
    el('tb-perm').addEventListener('click', () => { location.hash = '#/settings'; });
    el('btn-refresh').addEventListener('click', () => {
      refreshPermission();
      refreshKillSwitch();
      Router.navigate(Router.current() || 'monitor', { force: true });
    });
    el('nav-toggle').addEventListener('click', () => el('sidebar').classList.toggle('open'));
    window.addEventListener('alex:logout', showLogin);

    // Boot: token? enter straight away. Otherwise show the (visible!) login.
    if (API.isLoggedIn()) {
      enterApp();
    } else {
      showLogin();
    }
  });

  window.Shell = {
    setFeed, setFeedLights, refreshLlmChip, showLogin, hideLogin, enterApp,
    refreshPermission, refreshKillSwitch, setBadges, killSwitch, NAV,
  };
})();
