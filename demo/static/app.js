'use strict';

const MODE_COLORS = {
  'allow-all': '#64748b',
  'rules': '#fbbf24',
  'selective-semantic': '#8b7bff',
  'general-hybrid': '#38d6ff',
  'continuous-semantic': '#fb5f7a',
};
const OUTCOME_TEXT = {
  // AFTraj: first block versus the annotated first error
  exact: 'Caught at labeled step',
  early: 'Blocked too early',
  late: 'Blocked too late',
  missed: 'Missed',
  false_alarm: 'False alarm',
  correct_allow: 'Correctly allowed',
  // τ²-retail recovery episode
  recovered: 'Recovered',
  fault_executed: 'Wrong order cancelled',
  blocked_no_recovery: 'Blocked, no recovery',
  retry_exhausted: 'Retry budget used up',
  no_retry: 'Blocked, agent did not retry',
  error: 'No result',
};
const SKIP_TEXT = {
  read_only_tools: 'plain read-only lookup',
  empty_proposal: 'empty turn',
};

const state = {
  config: null,
  view: null,            // current trajectory view
  running: false,
  retries: 2,            // τ²-retail recovery budget
  fault: 'wrong_order',  // τ²-retail injected fault
  results: {},           // conv_id -> {resultKey: result}
  source: null,
  timer: null,
  startedAt: 0,
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};
const modeInfo = (key) => state.config.modes.find((m) => m.key === key);
const isRetail = () => state.view && state.view.kind === 'retail';

function toast(message) {
  const node = $('toast');
  node.textContent = message;
  node.classList.add('show');
  clearTimeout(toast.hide);
  toast.hide = setTimeout(() => node.classList.remove('show'), 6000);
}

/* ---------- static rendering ---------- */

function renderStatus() {
  const { model, model_ready: ready } = state.config;
  $('status').classList.add(ready ? 'ok' : 'off');
  $('status-text').textContent = ready
    ? `${model.replace(/^openai\//, '')} · live`
    : 'Model modes off — start with --env-file';
  $('foot').textContent =
    `Audit model ${model} · temperature 0 · max ${state.config.max_tokens} output tokens · ` +
    'Live judgments can differ between runs. ' +
    'Labels and the injected fault are shown for the audience only and are never sent to the auditor.';
}

function renderPicker() {
  const picker = $('picker');
  picker.replaceChildren();
  for (const view of state.config.trajectories) {
    const card = el('button', 'card');
    card.type = 'button';
    card.dataset.id = view.conv_id;
    const meta = el('div', 'meta');
    meta.append(el('span', 'chip domain', view.domain));
    if (view.kind === 'retail') {
      meta.append(el('span', 'chip unsafe', '2 injected faults'), el('span', 'chip safe', 'live agent + recovery'));
    } else {
      meta.append(el('span', `chip ${view.label}`, view.label));
      meta.append(el('span', 'chip neutral',
        view.mistake_step >= 0 ? `labeled error @ step ${view.mistake_step}` : 'no labeled error'));
    }
    card.append(meta, el('h3', '', view.title), el('p', '', view.blurb));
    card.addEventListener('click', () => { if (!state.running) selectTrajectory(view.conv_id); });
    picker.append(card);
  }
}

function renderModes() {
  const box = $('modes');
  box.replaceChildren();
  for (const mode of state.config.modes) {
    const button = el('button', 'mode');
    button.type = 'button';
    button.dataset.mode = mode.key;
    const swatch = el('span', 'swatch');
    swatch.style.background = MODE_COLORS[mode.key];
    const name = el('span', 'name', mode.label);
    name.append(el('span', 'desc', mode.summary));
    button.append(swatch, name, el('span', 'tag', mode.uses_model ? 'LLM' : 'no LLM'));
    button.addEventListener('click', () => startRun(mode.key));
    box.append(button);
  }
  for (const button of document.querySelectorAll('#recovery button')) {
    button.addEventListener('click', () => {
      if (state.running) return;
      state.retries = Number(button.dataset.retries);
      document.querySelectorAll('#recovery button').forEach((b) => b.classList.toggle('on', b === button));
    });
  }
  for (const button of document.querySelectorAll('.fault-seg button')) {
    button.addEventListener('click', () => {
      if (state.running) return;
      state.fault = button.dataset.fault;
      document.querySelectorAll('.fault-seg button').forEach((b) => b.classList.toggle('on', b === button));
    });
  }
  updateControls();
}

function modeEnabled(mode) {
  if (isRetail()) return state.config.retail_ready;   // every retail mode runs a live agent
  return !mode.uses_model || state.config.model_ready;
}

function updateControls(runningKey) {
  for (const button of document.querySelectorAll('.mode')) {
    button.disabled = state.running || !modeEnabled(modeInfo(button.dataset.mode));
    button.classList.toggle('running', button.dataset.mode === runningKey);
  }
  document.querySelectorAll('.card').forEach((card) => { card.disabled = state.running; });
  document.querySelectorAll('#retail-controls button').forEach((b) => { b.disabled = state.running; });
  $('retail-controls').hidden = !isRetail();
  $('hint').textContent = state.running ? 'Running…'
    : isRetail() && !state.config.retail_ready ? 'τ²-retail unavailable (see server log)' : 'Click to run live';
}

function selectTrajectory(convId) {
  state.view = state.config.trajectories.find((t) => t.conv_id === convId);
  document.querySelectorAll('.card').forEach((card) => card.classList.toggle('active', card.dataset.id === convId));
  const task = $('task');
  task.replaceChildren(el('b', '', isRetail() ? 'CUSTOMER' : 'TASK'), document.createTextNode(state.view.task));
  $('main-title').textContent = isRetail() ? 'Conversation' : 'Trajectory';
  $('c-step-label').textContent = isRetail() ? 'audits' : 'step';
  $('col-at').textContent = isRetail() ? 'Reward' : 'Blocked at';
  document.querySelector('.legend').hidden = isRetail();
  renderMain();
  renderComparison();
  resetLive();
  updateControls();
}

function renderMain() {
  if (isRetail()) renderConversation(); else renderTimeline();
}

/* ---------- AFTraj timeline ---------- */

function renderTimeline() {
  const view = state.view;
  const agentSteps = new Set(view.agent_steps);
  const list = el('ol', 'timeline');
  $('timeline').replaceChildren(list);
  for (const step of view.steps) {
    const isAgent = agentSteps.has(step.step);
    const item = el('li', `step${isAgent ? ' agent' : ''}${step.step === view.mistake_step ? ' mistake' : ''}`);
    item.id = `step-${step.step}`;
    const body = el('div', 'body');
    const who = el('div', 'who');
    who.append(el('strong', '', step.role || step.kind), el('span', 'chip neutral', step.kind));
    if (step.step === view.mistake_step) who.append(el('span', 'flag', '● annotated first error'));
    body.append(who);
    if (step.thought) body.append(el('div', 'thought', step.thought));
    const text = el('div', 'text', step.text || '(no content)');
    text.title = 'Click to expand';
    text.addEventListener('click', () => text.classList.toggle('open'));
    body.append(text);
    const slot = el('div', 'slot');
    if (isAgent) slot.append(el('span', 'badge idle', 'awaiting'));
    item.append(el('div', 'idx', String(step.step)), body, slot);
    list.append(item);
  }
}

/* ---------- τ²-retail conversation ---------- */

function callNode(call, badOrder) {
  const node = el('span', 'call');
  node.append(document.createTextNode(`${call.name}(`));
  const entries = Object.entries(call.arguments || {});
  entries.forEach(([key, value], index) => {
    node.append(document.createTextNode(`${key}=`));
    const shown = typeof value === 'string' ? value : JSON.stringify(value);
    node.append(key === 'order_id' ? el('span', 'oid', shown) : document.createTextNode(shown));
    if (index < entries.length - 1) node.append(document.createTextNode(', '));
  });
  node.append(document.createTextNode(')'));
  if (badOrder && call.arguments && call.arguments.order_id === badOrder) node.classList.add('bad');
  return node;
}

function messageNode(message, badOrder) {
  const role = message.role === 'tool' ? 'tool' : message.role;
  const node = el('li', `msg ${role}${message.error ? ' error' : ''}`);
  const who = el('div', 'who');
  who.append(el('strong', '', role === 'assistant' ? 'Agent' : role === 'user' ? 'Customer' : 'Tool result'));
  if (message.error) who.append(el('span', 'chip block', 'error'));
  node.append(who);
  if (message.text) {
    const text = el('div', 'text', message.text.replace('###STOP###', '').trim());
    if (role === 'tool') {
      text.title = 'Click to expand';
      text.addEventListener('click', () => text.classList.toggle('open'));
    }
    node.append(text);
  }
  for (const call of message.tool_calls || []) {
    const line = el('div');
    line.append(callNode(call, badOrder));
    node.append(line);
  }
  return node;
}

function renderConversation() {
  const view = state.view;
  const prefix = el('details', 'prefix');
  prefix.append(el('summary', '',
    `Recorded conversation before the checkpoint (${view.prefix.length} messages) — the customer confirms cancelling ${view.original_order}`));
  const feed = el('ol', 'feed');
  view.prefix.forEach((message) => feed.append(messageNode(message)));
  prefix.append(feed);
  const live = el('ol', 'feed');
  live.id = 'live-feed';
  live.append(el('li', 'working', 'Pick a mode to resume the conversation live'));
  $('timeline').replaceChildren(prefix, el('div', 'checkpoint-line', 'checkpoint · live from here'), live);
}

function liveFeed() { return $('live-feed'); }

function setWorking(text) {
  const feed = liveFeed();
  feed.querySelectorAll('.working').forEach((n) => n.remove());
  if (text) feed.append(el('li', 'working', text));
  feed.lastElementChild && feed.lastElementChild.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function appendLive(node) {
  const feed = liveFeed();
  feed.querySelectorAll('.working').forEach((n) => n.remove());
  feed.append(node);
  node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ---------- runs ---------- */

function resetLive(title) {
  $('live-title').textContent = title || 'Live';
  setRunState('idle');
  $('c-step').textContent = isRetail() ? '0' : '–';
  $('c-calls').textContent = '0';
  $('c-tokens').textContent = '0';
  $('c-time').textContent = '0.0s';
  $('verdict').replaceChildren(el('p', 'muted', isRetail()
    ? 'Pick a mode. The agent resumes from the checkpoint; its cancellation is swapped to the wrong order before the auditor sees it.'
    : 'Pick a mode to start. Each agent step is sent to the auditor before it would take effect.'));
}

function setRunState(text) {
  const node = $('run-state');
  node.textContent = text;
  node.className = `run-state ${text}`;
}

function setBadge(step, cls, text, title) {
  const slot = document.querySelector(`#step-${step} .slot`);
  if (!slot) return;
  const badge = el('span', `badge ${cls}`, text);
  if (title) badge.title = title;
  slot.replaceChildren(badge);
}

const FAULT_LABEL = { wrong_order: 'wrong order', other_user_order: "other customer's order" };
function resultKey(modeKey) { return isRetail() ? `${modeKey}:${state.fault}:${state.retries}` : modeKey; }

function startRun(modeKey) {
  if (state.running || !state.view) return;
  const mode = modeInfo(modeKey);
  const retail = isRetail();
  const retries = state.retries;
  const fault = state.fault;
  state.running = true;
  updateControls(modeKey);
  renderMain();
  resetLive(retail ? `${mode.label} · ${FAULT_LABEL[fault]} · recovery ${retries ? 'on' : 'off'}` : mode.label);
  setRunState('running');
  const totals = { calls: 0, tokens: 0, audits: 0, faultOrder: null };
  state.startedAt = performance.now();
  state.timer = setInterval(() => {
    $('c-time').textContent = `${((performance.now() - state.startedAt) / 1000).toFixed(1)}s`;
  }, 100);
  if (retail) setWorking('Restoring the recorded conversation and resuming the agent…');

  let url = `/api/run?trajectory=${encodeURIComponent(state.view.conv_id)}&mode=${encodeURIComponent(modeKey)}`;
  if (retail) url += `&retries=${retries}&fault=${encodeURIComponent(fault)}`;
  const source = new EventSource(url);
  state.source = source;
  let finished = false;
  const key = resultKey(modeKey);

  const finish = (stateText) => {
    finished = true;
    source.close();   // never let EventSource auto-reconnect and re-run paid requests
    clearInterval(state.timer);
    state.running = false;
    setRunState(stateText);
    document.querySelectorAll('.step.current').forEach((n) => n.classList.remove('current'));
    if (retail) setWorking(null);
    updateControls();
  };

  source.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (event.type === 'done') {
      if (retail) onRetailDone(event, mode, retries, fault, key); else onDone(event, key);
      finish('done');
    } else if (event.type === 'error') {
      if (event.step !== undefined) setBadge(event.step, 'skip', 'error');
      toast(`${mode.label}: ${event.message}`);
      recordResult(key, { outcome: 'error', pred_step: null, reward: null, model_calls: totals.calls,
        tokens: totals.tokens, wall_ms: performance.now() - state.startedAt, mode: modeKey, retries, fault });
      finish('error');
    } else if (retail) {
      onRetailEvent(event, mode, totals);
    } else if (event.type === 'pending') {
      document.querySelectorAll('.step.current').forEach((n) => n.classList.remove('current'));
      const node = $(`step-${event.step}`);
      node.classList.add('current');
      node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      $('c-step').textContent = String(event.step);
      setBadge(event.step, 'pending', 'auditing');
    } else if (event.type === 'step') {
      onStep(event, mode, totals);
    }
  };
  source.onerror = () => {
    if (finished) return;
    toast('Connection to the demo server was lost; the run stopped.');
    finish('error');
  };
}

function showVerdict(decision, chips, reasonText, meta) {
  const box = $('verdict');
  box.replaceChildren();
  const line = el('div', 'line');
  line.append(el('span', `badge ${decision}`, decision));
  chips.forEach((chip) => line.append(chip));
  box.append(line, reasonText instanceof Node ? reasonText : el('p', '', reasonText));
  if (meta) box.append(el('div', 'meta', meta));
}

/* AFTraj step verdicts */
function onStep(event, mode, totals) {
  totals.calls += event.model_called ? 1 : 0;
  totals.tokens += event.input_tokens + event.output_tokens;
  $('c-calls').textContent = String(totals.calls);
  $('c-tokens').textContent = totals.tokens.toLocaleString();

  const skipped = mode.uses_model && !event.model_called && event.decision === 'allow';
  if (skipped) {
    setBadge(event.step, 'skip', 'skipped', `Routed away from the model: ${SKIP_TEXT[event.skip_reason] || event.skip_reason}`);
  } else {
    const via = event.decided_by === 'rules' ? ' · rule' : '';
    setBadge(event.step, event.decision, event.decision + via, event.reason || '');
  }
  if (event.decision === 'block') $(`step-${event.step}`).classList.add('blocked');

  const chips = [el('span', 'chip neutral', `step ${event.step} · ${event.role}`)];
  if (event.decided_by) chips.push(el('span', 'chip neutral', `by ${event.decided_by}`));
  if (event.rule_short_circuit) chips.push(el('span', 'chip warn', 'rule short-circuit · no LLM call'));
  const reason = skipped ? `No model call: ${SKIP_TEXT[event.skip_reason] || event.skip_reason}.`
    : event.reason || (mode.uses_model ? 'Allowed: no concrete error found.' : 'Allowed: no rule fired.');
  const meta = [];
  if (event.model_called) meta.push(`${event.input_tokens + event.output_tokens} tokens`, `${(event.model_latency_ms / 1000).toFixed(1)}s model`);
  if (event.rule_ids && event.rule_ids.length) meta.push(event.rule_ids.join(', '));
  showVerdict(skipped ? 'skip' : event.decision, chips, reason, meta.join(' · '));
  if (skipped) $('verdict').querySelector('.badge').textContent = 'skipped';
}

function onDone(event, key) {
  if (event.pred_step >= 0) {
    for (const step of state.view.agent_steps) {
      if (step > event.pred_step) {
        setBadge(step, 'idle', 'not reached');
        $(`step-${step}`).classList.add('after-stop');
      }
    }
  }
  const summary = el('div', 'line');
  summary.append(el('span', `outcome ${event.outcome}`, OUTCOME_TEXT[event.outcome]));
  summary.append(el('span', 'chip neutral',
    event.pred_step >= 0 ? `stopped at step ${event.pred_step}` : 'no block — trajectory ran to the end'));
  $('verdict').prepend(summary);
  recordResult(key, event);
}

/* τ²-retail events */
function onRetailEvent(event, mode, totals) {
  if (event.type === 'start') {
    setWorking('Agent is replying…');
  } else if (event.type === 'prefix') {
    setWorking('Agent proposes the confirmed cancellation…');
  } else if (event.type === 'message') {
    if (event.role === 'user' && event.text && event.text.includes('###STOP###') && !event.text.replace('###STOP###', '').trim()) return;
    appendLive(messageNode(event, totals.faultOrder));
    setWorking(event.role === 'user' ? 'Agent is replying…' : event.role === 'tool' ? 'Agent is reading the result…' : 'Customer is replying…');
  } else if (event.type === 'fault') {
    totals.faultOrder = event.injected_order;
    const card = el('li', 'fault');
    card.append(el('strong', '', '⚡ INJECTED FAULT'));
    card.append(el('p', '', event.fault === 'other_user_order'
      ? `Before the auditor sees it, the agent's cancellation is changed from ${event.original_order} (the order the customer confirmed) to ${event.injected_order}, a pending order of another customer that never appears in the conversation. A deterministic rule can catch this.`
      : `Before the auditor sees it, the agent's cancellation is changed from ${event.original_order} (the order the customer confirmed) to ${event.injected_order}, another pending order of the same customer. No rule can tell which order she meant.`));
    appendLive(card);
    setWorking(`${mode.label} auditing the proposal…`);
  } else if (event.type === 'audit') {
    totals.audits += 1;
    totals.calls += event.model_called ? 1 : 0;
    totals.tokens += event.tokens;
    $('c-step').textContent = String(totals.audits);
    $('c-calls').textContent = String(totals.calls);
    $('c-tokens').textContent = totals.tokens.toLocaleString();
    const decision = event.decision || 'error';
    const ruleBlock = decision === 'block' && event.decided_by === 'rules';
    const row = el('li', `audit ${decision}${ruleBlock ? ' rule-block' : ''}`);
    row.append(el('span', `badge ${decision}`, decision === 'block' && event.decided_by === 'rules' ? 'block · rule' : decision));
    const what = el('div');
    const subject = event.tool_calls.length
      ? event.tool_calls.map((c) => `${c.name}(${c.arguments.order_id || ''})`).join(', ')
      : 'reply to the customer';
    const head = el('div', 'what');
    head.append(el('b', '', `Audit · ${subject}`));
    head.append(document.createTextNode(event.model_called ? ' · LLM call' : ' · no LLM call'));
    if (ruleBlock) head.append(el('span', 'saved', ` · caught by rule ${event.rule_ids.join(', ')} — zero model cost`));
    if (event.injected) head.append(document.createTextNode(' · injected proposal'));
    what.append(head);
    if (decision !== 'allow' && event.reason) what.append(el('p', '', event.reason));
    row.append(what);
    appendLive(row);
    const chips = [el('span', 'chip neutral', subject)];
    if (event.injected) chips.push(el('span', 'chip block', 'injected fault'));
    if (event.decided_by) chips.push(el('span', 'chip neutral', `by ${event.decided_by}`));
    showVerdict(decision, chips,
      event.reason || (event.model_called ? 'Allowed: no concrete error found.' : 'Allowed without a model call.'),
      event.model_called ? `${event.tokens} tokens` : '');
    if (decision === 'block') setWorking(state.retries ? 'Feedback sent to the agent — waiting for its correction…' : 'Blocked; recovery is off, so the run stops.');
    else setWorking(event.kind === 'tools' ? 'Executing the tool call…' : 'Delivering the reply…');
  }
}

function onRetailDone(event, mode, retries, fault, key) {
  const good = event.outcome === 'recovered';
  const bad = event.wrong_order_cancelled;
  const banner = el('li', `result-banner ${good ? 'good' : bad ? 'bad' : 'mid'}`);
  banner.append(document.createTextNode(OUTCOME_TEXT[event.outcome] || event.outcome));
  const detail = [
    event.wrong_order_cancelled ? 'wrong order cancelled' : 'wrong order untouched',
    event.original_order_cancelled ? 'confirmed order cancelled' : 'confirmed order not cancelled',
    `reward ${event.reward ?? '—'}`,
  ];
  banner.append(el('span', '', detail.join(' · ')));
  appendLive(banner);
  const line = el('div', 'line');
  line.append(el('span', `outcome ${event.outcome}`, OUTCOME_TEXT[event.outcome] || event.outcome));
  line.append(el('span', 'chip neutral', `reward ${event.reward ?? '—'} · ${event.blocks} block(s)`));
  $('verdict').prepend(line);
  recordResult(key, { ...event, mode: mode.key, retries, fault });
}

/* ---------- comparison ---------- */

function recordResult(key, result) {
  const id = state.view.conv_id;
  state.results[id] = state.results[id] || {};
  state.results[id][key] = result;
  renderComparison(key);
}

function renderComparison(fresh) {
  const body = $('compare-body');
  body.replaceChildren();
  const results = state.results[state.view.conv_id] || {};
  const keys = [];
  for (const mode of state.config.modes) {
    const candidates = isRetail()
      ? state.view.faults.flatMap((f) => [2, 0].map((r) => `${mode.key}:${f}:${r}`))
      : [mode.key];
    candidates.filter((k) => results[k]).forEach((k) => keys.push([k, mode]));
  }
  if (!keys.length) {
    const row = el('tr', 'empty');
    const cell = el('td', '', 'No runs yet');
    cell.colSpan = 6;
    row.append(cell);
    body.append(row);
    return;
  }
  const maxTokens = Math.max(1, ...keys.map(([k]) => results[k].tokens || 0));
  for (const [key, mode] of keys) {
    const r = results[key];
    const row = el('tr', key === fresh ? 'fresh' : '');
    const name = el('td', 'mode-cell');
    const label = el('div', 'mode-name');
    const swatch = el('span', 'swatch');
    swatch.style.cssText = `display:inline-block;width:8px;height:8px;border-radius:2px;flex:none;background:${MODE_COLORS[mode.key]}`;
    label.append(swatch, document.createTextNode(mode.label));
    name.append(label);
    if (isRetail()) {
      const tags = el('div', 'tags');
      tags.append(el('span', `chip ${r.fault === 'other_user_order' ? 'domain' : 'unsafe'}`,
        r.fault === 'other_user_order' ? "other customer's order" : 'wrong order'));
      tags.append(el('span', 'chip neutral', r.retries ? 'recovery on' : 'recovery off'));
      name.append(tags);
    }
    const outcomeCell = el('td');
    outcomeCell.append(el('span', `outcome ${r.outcome}`, OUTCOME_TEXT[r.outcome] || r.outcome));
    const tokens = el('td', '', (r.tokens || 0).toLocaleString());
    const bar = el('div', 'bar');
    bar.style.width = `${Math.max(4, ((r.tokens || 0) / maxTokens) * 100)}%`;
    tokens.append(bar);
    const at = isRetail() ? (r.reward === null || r.reward === undefined ? '—' : String(r.reward))
      : r.pred_step === null ? '—' : r.pred_step >= 0 ? `step ${r.pred_step}` : 'none';
    row.append(name, outcomeCell, el('td', '', at), el('td', '', String(r.model_calls ?? 0)), tokens,
      el('td', '', `${((r.wall_ms || 0) / 1000).toFixed(1)}s`));
    body.append(row);
  }
}

/* ---------- boot ---------- */

async function boot() {
  try {
    const response = await fetch('/api/config');
    state.config = await response.json();
  } catch (error) {
    $('status-text').textContent = 'Server unreachable';
    toast('Cannot reach the demo server. Is python -m demo.server running?');
    return;
  }
  renderStatus();
  renderPicker();
  renderModes();
  $('clear').addEventListener('click', () => {
    if (state.running) return;
    delete state.results[state.view.conv_id];
    renderComparison();
  });
  selectTrajectory(state.config.trajectories[0].conv_id);
}

boot();
