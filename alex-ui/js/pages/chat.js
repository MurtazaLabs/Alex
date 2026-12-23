/**
 * Alex OS — Alex Chat space (Operator + read-only Advisor modes).
 *
 * Operator: POST /alex/agent/chat {message, thread_id?} -> AgentCore tool loop.
 * Medium-risk actions surface pending_confirmation; the user confirms via
 * POST /alex/agent/confirm {token, tool_name, args} (single-use, 10-min TTL).
 *
 * Advisor: POST /advisor/chat {message, thread_id?} -> read-only answers from
 * indexed documents with citations. No tools and no state changes.
 */
(function () {
  'use strict';

  const { el, esc, toast } = UI;

  let mode = 'operator';
  const threadIds = { operator: null, advisor: null };

  function msgsEl(targetMode) {
    return el(`chat-msgs-${targetMode || mode}`);
  }

  function citationList(citations) {
    if (!citations || !citations.length) return null;
    const box = document.createElement('div');
    box.style.cssText = 'max-width:78%;display:flex;flex-direction:column;gap:4px;align-items:flex-start;';
    const label = document.createElement('div');
    label.className = 'text-muted';
    label.style.cssText = 'font-size:var(--fs-xs);';
    label.textContent = 'Citations (untrusted document text)';
    box.appendChild(label);
    citations.forEach((c) => {
      const text = typeof c === 'string'
        ? c
        : (c && (c.citation || c.filename)) || '';
      if (!text) return;
      const row = document.createElement('div');
      row.innerHTML = `<span class="badge badge-muted">📄 ${esc(text)}</span>`;
      box.appendChild(row);
    });
    return box;
  }

  function bubble(role, text, tools, steps, citations, targetMode) {
    const box = msgsEl(targetMode);
    const wrap = document.createElement('div');
    wrap.style.cssText = 'display:flex;flex-direction:column;gap:4px;margin-bottom:14px;' +
      (role === 'user' ? 'align-items:flex-end;' : '');
    const b = document.createElement('div');
    b.style.cssText =
      `max-width:78%;padding:10px 14px;border-radius:14px;line-height:1.5;white-space:pre-wrap;` +
      (role === 'user'
        ? 'background:var(--accent-dim);border:1px solid rgba(47,214,163,.3);border-bottom-right-radius:4px;'
        : 'background:var(--bg-elevated);border:1px solid var(--border-subtle);border-bottom-left-radius:4px;');
    b.textContent = text;
    wrap.appendChild(b);
    if ((tools && tools.length) || steps) {
      const meta = document.createElement('div');
      meta.style.cssText = 'display:flex;gap:6px;flex-wrap:wrap;align-items:center;';
      meta.innerHTML =
        (tools || []).map((t) => `<span class="badge badge-info">🔧 ${esc(t)}</span>`).join('') +
        (steps ? `<span class="badge badge-muted">${steps} step${steps > 1 ? 's' : ''}</span>` : '');
      wrap.appendChild(meta);
    }
    const cites = citationList(citations);
    if (cites) wrap.appendChild(cites);
    box.appendChild(wrap);
    box.scrollTop = box.scrollHeight;
    return wrap;
  }

  /** Attach Confirm/Cancel buttons under a pending-confirmation reply. */
  function attachConfirmation(wrap, pending) {
    const bar = document.createElement('div');
    bar.style.cssText = 'display:flex;gap:8px;margin-top:4px;';
    bar.innerHTML =
      `<button class="btn btn-sm btn-primary">✔ Confirm</button>` +
      `<button class="btn btn-sm">✖ Cancel</button>` +
      `<span class="text-muted" style="font-size:var(--fs-xs);align-self:center">expires in ${Math.round(pending.expires_in_seconds / 60)} min</span>`;
    const [yes, no] = bar.querySelectorAll('button');

    yes.addEventListener('click', async () => {
      yes.disabled = true; no.disabled = true;
      yes.textContent = 'Executing…';
      try {
        const res = await API.post('/alex/agent/confirm', {
          token: pending.token, tool_name: pending.tool, args: pending.args,
        });
        if (res.success) {
          toast.success(`${pending.tool} executed`);
          bubble('alex', `✅ Done — ${pending.tool} executed.\n${res.result ? JSON.stringify(res.result).slice(0, 300) : ''}`, undefined, undefined, undefined, 'operator');
        } else {
          toast.error(res.error || 'Confirmation failed');
          bubble('alex', `⚠️ Confirmation failed: ${res.error || 'unknown error'}`, undefined, undefined, undefined, 'operator');
        }
      } catch (err) {
        toast.error(err.message);
        bubble('alex', `⚠️ ${err.message}`, undefined, undefined, undefined, 'operator');
      }
      bar.remove();
    });

    no.addEventListener('click', () => {
      bar.remove();
      const note = document.createElement('div');
      note.className = 'text-muted';
      note.style.cssText = 'font-size:var(--fs-xs);margin-top:2px;';
      note.textContent = 'Cancelled — nothing was executed. (The token expires unused.)';
      wrap.appendChild(note);
    });

    wrap.appendChild(bar);
  }

  function setMode(next) {
    mode = next === 'advisor' ? 'advisor' : 'operator';
    ['operator', 'advisor'].forEach((name) => {
      const btn = el(`chat-mode-${name}`);
      if (!btn) return;
      const active = name === mode;
      btn.classList.toggle('btn-primary', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      const pane = el(`chat-msgs-${name}`);
      if (pane) pane.classList.toggle('hidden', !active);
    });
    const advisor = mode === 'advisor';
    const badge = el('chat-mode-badge');
    if (badge) {
      badge.className = advisor ? 'badge badge-success' : 'badge badge-info';
      badge.textContent = advisor ? 'Advisor · read-only' : 'AgentCore';
    }
    const subtitle = el('chat-subtitle');
    if (subtitle) {
      subtitle.textContent = advisor
        ? 'Read-only document answers · no tools · citations shown'
        : '32 tools · deterministic answers · LLM narration';
    }
    const input = el('chat-input');
    if (input) {
      input.placeholder = advisor
        ? 'Ask about your indexed documents…  (Enter to send)'
        : 'Ask about a pair, run an experiment, request an action…  (Enter to send)';
    }
    const pane = msgsEl(mode);
    if (pane) pane.scrollTop = pane.scrollHeight;
  }

  async function send() {
    const input = el('chat-input');
    const text = input.value.trim();
    if (!text || send._busy) return;
    send._busy = true;
    input.value = '';
    const activeMode = mode;
    const advisor = activeMode === 'advisor';
    const pane = msgsEl(activeMode);
    bubble('user', text, undefined, undefined, undefined, activeMode);
    const think = document.createElement('div');
    think.id = 'chat-pending';
    think.style.cssText = 'color:var(--text-muted);font-size:var(--fs-sm);margin-bottom:10px;';
    think.textContent = advisor
      ? 'Advisor is reading your indexed documents…'
      : 'Alex is thinking — running tools…';
    pane.appendChild(think);
    pane.scrollTop = pane.scrollHeight;
    try {
      const body = { message: text };
      if (threadIds[activeMode]) body.thread_id = threadIds[activeMode];
      const res = await API.post(
        advisor ? '/advisor/chat' : '/alex/agent/chat', body
      );
      think.remove();
      if (res.thread_id) threadIds[activeMode] = res.thread_id;
      const wrap = bubble(
        'alex',
        res.answer || '(empty reply)',
        advisor ? [] : (res.tools_used || []),
        advisor ? null : res.steps,
        res.citations || [],
        activeMode
      );
      if (!advisor && res.pending_confirmation) {
        attachConfirmation(wrap, res.pending_confirmation);
      } else if (res.success === false && res.error) {
        toast.warning(res.error);
      }
    } catch (err) {
      think.remove();
      if (err.status === 404) threadIds[activeMode] = null;
      bubble('alex', `⚠️ ${err.message}`, undefined, undefined, undefined, activeMode);
      if (err.status === 0) toast.error('Server unreachable');
    } finally {
      send._busy = false;
      input.focus();
    }
  }

  async function mount(container) {
    container.innerHTML = `
      <div class="card" style="display:flex;flex-direction:column;height:calc(100vh - var(--topbar-h) - var(--statusbar-h) - 120px);min-height:420px;padding:0">
        <div style="padding:var(--sp-4) var(--sp-5);border-bottom:1px solid var(--border-subtle)" class="flex-between">
          <div class="flex">
            <div class="brand-logo" style="width:30px;height:30px;font-size:1rem">A</div>
            <div><strong>Alex</strong><div class="text-muted" id="chat-subtitle" style="font-size:var(--fs-xs)">32 tools · deterministic answers · LLM narration</div></div>
          </div>
          <div class="flex" style="gap:8px;align-items:center">
            <div class="flex" role="group" aria-label="Chat mode" style="gap:4px">
              <button class="btn btn-sm" id="chat-mode-operator" data-mode="operator" aria-pressed="true">Operator</button>
              <button class="btn btn-sm" id="chat-mode-advisor" data-mode="advisor" aria-pressed="false">Advisor · read-only</button>
            </div>
            <span class="badge badge-info" id="chat-mode-badge">AgentCore</span>
          </div>
        </div>
        <div id="chat-msgs-operator" style="flex:1;overflow-y:auto;padding:var(--sp-5)" role="log" aria-live="polite"></div>
        <div id="chat-msgs-advisor" class="hidden" style="flex:1;overflow-y:auto;padding:var(--sp-5)" role="log" aria-live="polite"></div>
        <div style="display:flex;gap:10px;padding:var(--sp-4) var(--sp-5);border-top:1px solid var(--border-subtle)">
          <input class="input" id="chat-input" placeholder="Ask about a pair, run an experiment, request an action…  (Enter to send)">
          <button class="btn btn-primary" id="chat-send">Send</button>
        </div>
      </div>
    `;
    el('chat-mode-operator').addEventListener('click', () => setMode('operator'));
    el('chat-mode-advisor').addEventListener('click', () => setMode('advisor'));
    el('chat-send').addEventListener('click', send);
    el('chat-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') send(); });
    bubble('alex',
      'I am Alex in Operator mode. I call deterministic tools (32 available: market analysis, strategy research, backtests, experiments, explanations).\n\n' +
      'Try: "What is happening with EUR/USD?", "List my probation queue", or "Backtest strategy <id> with SL=2.0 ATR". ' +
      'Destructive-ish actions (archive/remove a strategy) will ask you to confirm first.\n\n' +
      'Switch to Advisor for read-only answers from your Knowledge documents.',
      undefined, undefined, undefined, 'operator');
    bubble('alex',
      'I am Alex in Advisor mode. This chat is read-only: I answer only from your indexed Knowledge documents, show citations, ' +
      'and cannot call tools or change any system state.\n\n' +
      'Try: "What does my risk rule say about gold?"',
      undefined, undefined, undefined, 'advisor');
    setMode(mode);
    setTimeout(() => el('chat-input').focus(), 80);
  }

  window.Router.register('chat', {
    title: 'Alex Chat', subtitle: 'Operator tool loop and read-only Advisor over your documents', icon: '💬', mount,
  });
})();
