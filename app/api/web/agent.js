/* Agent 运行台：运行列表 + SSE 时间线 + 审批/取消 + 详情回放。
 * 事件协议见 app/agent/events.py：
 *   run.started / step.started / step.finished / run.awaiting / run.answer / run.finished
 * SSE 有两个入口：
 *   POST /agent/run/stream        发起一段执行（新建或 resume），流到本段结束；
 *   GET  /agent/runs/{id}/events  补播 after_seq 之后的历史并持续跟随（多页可同时看）。
 */
"use strict";

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtMs = v => {
  v = Number(v) || 0;
  return v >= 1000 ? (v / 1000).toFixed(2) + " s" : v + " ms";
};
const pretty = text => {
  if (!text) return "";
  try { return JSON.stringify(JSON.parse(text), null, 2); } catch { return String(text); }
};
const clip = (s, n) => {
  s = String(s ?? "");
  return s.length > n ? s.slice(0, n) + "…" : s;
};

const STATUS_CN = {
  running: "运行中", awaiting_approval: "等待审批", done: "完成",
  error: "失败", timeout: "超时", cancelled: "已取消", interrupted: "已中断",
};
const KIND_CN = {
  plan: "计划", tool: "工具", observation: "观察", replan: "重规划",
  answer: "回答", error: "错误",
};
const ST_STEP = { ok: "完成", error: "失败", skipped: "跳过", running: "进行中" };
const TERMINAL = new Set(["done", "error", "timeout", "cancelled"]);

// 管理令牌：?token= 优先，其次 localStorage；服务端 ADMIN_TOKEN 为空时留空即可
const params = new URLSearchParams(location.search);
if (params.get("token")) localStorage.setItem("admin_token", params.get("token"));
const TOKEN = params.get("token") || localStorage.getItem("admin_token") || "";
const authHeaders = () => (TOKEN ? { "X-Admin-Token": TOKEN } : {});
const sessionFilter = params.get("session") || "";

let currentRun = "";
let runMeta = null;            // 当前 run 的 DB 快照（随事件更新）
let liveAnswer = "";           // run.answer 的完整回答
let liveCitations = [];
let lastSeq = 0;               // 已处理的最大事件 seq
const stepEls = new Map();     // step.seq -> DOM
let follower = null;           // 当前 GET events 的 AbortController
let starting = false;          // 正在 POST 新运行

// ── 基础请求 ─────────────────────────────────────────────────────────
async function api(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {}, authHeaders());
  const r = await fetch(path, Object.assign({}, opts, { headers }));
  if (r.status === 401) throw new Error("需要管理员 token：在地址后加 ?token=...");
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch { /* 非 JSON */ }
    throw new Error(detail);
  }
  return r.json();
}

/** 读取一个 SSE 响应，逐事件回调；返回 Promise 在流关闭时 resolve。 */
async function pumpSSE(resp, onEvent) {
  if (!resp.ok) {
    let detail = resp.statusText;
    try { detail = (await resp.json()).detail || detail; } catch { /* 非 JSON */ }
    throw new Error(detail);
  }
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let data = "";
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;                 // ": ping" 心跳等注释行
      try { onEvent(JSON.parse(data)); } catch { /* 半截 JSON 忽略 */ }
    }
  }
}

const setConn = (text, cls) => {
  const el = $("conn");
  el.textContent = text;
  el.className = "conn" + (cls ? " " + cls : "");
};

// ── 运行列表 ─────────────────────────────────────────────────────────
async function loadRuns() {
  const status = $("filter-status").value;
  const qs = new URLSearchParams({ limit: "60" });
  if (status) qs.set("status", status);
  if (sessionFilter) qs.set("session_id", sessionFilter);
  const box = $("runs");
  try {
    const data = await api(`/agent/runs?${qs}`);
    if (!data.items.length) {
      box.innerHTML = '<div class="empty">没有运行记录<br><span class="muted">在上方输入问题发起一次</span></div>';
      return;
    }
    box.innerHTML = data.items.map(r => `
      <div class="run-row ${r.id === currentRun ? "active" : ""}" data-id="${esc(r.id)}">
        <div class="q">${esc(r.question)}</div>
        <div class="meta">
          <span class="status-pill ${esc(r.status)}">${esc(STATUS_CN[r.status] || r.status)}</span>
          <span>${esc(r.id)}</span>
          <span>${fmtMs(r.latency_ms)}</span>
        </div>
        <div class="meta">
          <span>${esc((r.session_id || "—").slice(-14))}</span>
          <span>${esc(r.created_at || "")}</span>
        </div>
      </div>`).join("");
    box.querySelectorAll(".run-row").forEach(el => {
      el.onclick = () => openRun(el.dataset.id);
    });
  } catch (e) {
    box.innerHTML = `<div class="empty">加载失败：${esc(e.message)}</div>`;
  }
}

// ── 打开一次运行：DB 快照 + 事件跟随 ─────────────────────────────────
async function openRun(runId) {
  if (!runId || (runId === currentRun && !TERMINAL.has(runMeta?.status))) return;
  stopFollower();
  currentRun = runId;
  lastSeq = 0;
  stepEls.clear();
  liveAnswer = "";
  liveCitations = [];
  runMeta = null;
  $("timeline").innerHTML = '<div class="empty">加载中…</div>';
  $("detail").innerHTML = '<div class="empty">加载中…</div>';
  $("tl-title").textContent = runId;
  $("btn-cancel").hidden = true;
  markActiveRow();

  try {
    const data = await api(`/agent/runs/${encodeURIComponent(runId)}`);
    runMeta = data.run;
    liveAnswer = runMeta.answer || "";
    $("timeline").innerHTML = "";
    renderStepsFromDB(data.steps || []);
    if (!stepEls.size) {
      $("timeline").innerHTML = '<div class="empty">这次运行还没有步骤</div>';
    }
    renderDetail();
    updateCancelBtn();
  } catch (e) {
    $("timeline").innerHTML = `<div class="empty">加载失败：${esc(e.message)}</div>`;
    return;
  }
  const url = `/agent/ui?run=${encodeURIComponent(runId)}` +
    (sessionFilter ? `&session=${encodeURIComponent(sessionFilter)}` : "");
  history.replaceState(null, "", url);
  followRun(runId);
}

function renderStepsFromDB(steps) {
  for (const s of steps) {
    let args = {};
    try { args = JSON.parse(s.args || "{}"); } catch { /* 保留空 */ }
    upsertStep({
      seq: s.seq, kind: s.kind, name: s.name, args,
      status: s.status, result: s.result, error: s.error,
      latency_ms: s.latency_ms,
    });
  }
}

function markActiveRow() {
  document.querySelectorAll(".run-row").forEach(el =>
    el.classList.toggle("active", el.dataset.id === currentRun));
}

function stopFollower() {
  if (follower) { follower.abort(); follower = null; }
}

async function followRun(runId) {
  stopFollower();
  const ctrl = new AbortController();
  follower = ctrl;
  setConn("跟随中", "run");
  try {
    const res = await fetch(
      `/agent/runs/${encodeURIComponent(runId)}/events?after_seq=${lastSeq}`,
      { headers: authHeaders(), signal: ctrl.signal });
    await pumpSSE(res, handleEvent);
    if (follower === ctrl) {
      const done = runMeta && TERMINAL.has(runMeta.status);
      setConn(done ? "已结束" : "连接关闭", done ? "ok" : "");
    }
  } catch (e) {
    if (e.name === "AbortError") return;
    setConn("连接失败", "err");
    addNotice(`事件流中断：${e.message}（刷新可续播）`);
  }
}

// ── 事件处理 ─────────────────────────────────────────────────────────
function handleEvent(ev) {
  if (!ev || !ev.type) return;
  if (ev.seq && ev.seq <= lastSeq) return;
  if (ev.seq) lastSeq = ev.seq;
  if (ev.run_id && !currentRun) {
    currentRun = ev.run_id;
    $("tl-title").textContent = currentRun;
    markActiveRow();
  }
  const d = ev.data || {};
  switch (ev.type) {
    case "run.started":
      if (!runMeta) runMeta = { id: ev.run_id, status: "running", question: d.question };
      runMeta.status = "running";
      if (d.resume) addNotice(`恢复运行（approval=${d.approval}）`);
      updateCancelBtn();
      renderDetail();
      break;
    case "step.started":
    case "step.finished":
      upsertStep(d);
      break;
    case "run.awaiting":
      showApproval(d);
      break;
    case "run.answer":
      liveAnswer = d.answer || liveAnswer;
      liveCitations = d.citations || [];
      renderDetail();
      break;
    case "run.finished":
      onFinished(d);
      break;
    case "run.error":
      onFinished({ status: "error", error: d.error || "未知错误" });
      break;
    default:
      break;
  }
}

function onFinished(d) {
  if (!runMeta) runMeta = { id: currentRun };
  runMeta.status = d.status || "done";
  if (d.error) runMeta.error = d.error;
  const usage = d.usage || {};
  if (usage.turns != null) runMeta.turns = usage.turns;
  if (usage.in != null) runMeta.tokens_in = usage.in;
  if (usage.out != null) runMeta.tokens_out = usage.out;
  if (usage.latency_ms != null) runMeta.latency_ms = usage.latency_ms;
  const ok = runMeta.status === "done";
  setConn(STATUS_CN[runMeta.status] || "已结束", ok ? "ok" : (runMeta.status === "error" ? "err" : ""));
  clearApproval();
  updateCancelBtn();
  renderDetail();
  loadRuns();
}

// ── 时间线渲染 ───────────────────────────────────────────────────────
function upsertStep(s) {
  if (!s || !s.seq) return;
  let el = stepEls.get(s.seq);
  if (!el) {
    el = document.createElement("div");
    el.dataset.seq = s.seq;
    $("timeline").appendChild(el);
    stepEls.set(s.seq, el);
  }
  const st = s.status || "running";
  el.className = `step kind-${s.kind || "other"} st-${st}`;
  const args = s.args && Object.keys(s.args).length
    ? clip(JSON.stringify(s.args), 400) : "";
  el.innerHTML = `
    <div class="step-head">
      <span class="step-idx">#${s.seq}</span>
      <span class="step-kind">${esc(KIND_CN[s.kind] || s.kind || "")}</span>
      <span class="step-name">${esc(s.name || "")}</span>
      <span class="step-status ${esc(st)}">${esc(ST_STEP[st] || st)}</span>
      ${s.latency_ms ? `<span class="step-ms">${fmtMs(s.latency_ms)}</span>` : ""}
    </div>
    ${args ? `<div class="step-args">${esc(args)}</div>` : ""}
    ${s.result ? `<pre class="step-result">${esc(clip(pretty(s.result), 4000))}</pre>` : ""}
    ${s.error ? `<div class="step-err ${s.error.includes("resumed") || s.error.includes("恢复") ? "resume-note" : ""}">${esc(s.error)}</div>` : ""}`;
  el.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function addNotice(text) {
  const el = document.createElement("div");
  el.className = "notice";
  el.textContent = text;
  $("timeline").appendChild(el);
}

// ── 审批 ─────────────────────────────────────────────────────────────
function showApproval(d) {
  if (runMeta) runMeta.status = "awaiting_approval";
  setConn("等待审批", "warn");
  updateCancelBtn();
  clearApproval();
  const calls = d.calls || [];
  const box = document.createElement("div");
  box.className = "approval";
  box.id = "approval";
  box.innerHTML = `
    <div class="approval-title">计划包含写操作，需要你确认</div>
    <div class="approval-sub">批准后继续执行；拒绝则跳过写工具，用已完成的结果回答。</div>
    <div class="approval-calls">${calls.map(c =>
      `<div><b>${esc(c.name)}</b> ${esc(clip(JSON.stringify(c.args || {}), 300))}</div>`).join("")}</div>
    <div class="approval-actions">
      <button class="btn primary" id="btn-approve">批准执行</button>
      <button class="btn ghost danger" id="btn-reject">拒绝并跳过</button>
    </div>`;
  $("timeline").appendChild(box);
  $("btn-approve").onclick = () => decide(true);
  $("btn-reject").onclick = () => decide(false);
  box.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function clearApproval() {
  const el = $("approval");
  if (el) el.remove();
}

async function decide(approval) {
  if (!currentRun || !runMeta) return;
  clearApproval();
  // 暂停 GET 跟随，审批这一段由 POST 流直播；结束后重新跟随避免重复
  stopFollower();
  const body = {
    question: runMeta.question || "（resume）",
    session_id: runMeta.session_id || "",
    resume_run_id: currentRun,
    approval,
  };
  setConn(approval ? "已批准，执行中" : "已拒绝写操作", "run");
  try {
    const res = await fetch("/agent/run/stream", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/json" }, authHeaders()),
      body: JSON.stringify(body),
    });
    await pumpSSE(res, handleEvent);
  } catch (e) {
    addNotice(`审批提交失败：${e.message}`);
    setConn("审批提交失败", "err");
  }
  if (currentRun) followRun(currentRun);
}

// ── 发起新运行 ───────────────────────────────────────────────────────
function consoleSession() {
  let s = localStorage.getItem("console_session");
  if (!s) {
    s = "console-" + Math.random().toString(36).slice(2, 10);
    localStorage.setItem("console_session", s);
  }
  return s;
}

async function startRun() {
  const q = $("new-q").value.trim();
  if (!q || starting) return;
  starting = true;
  $("btn-run").disabled = true;
  stopFollower();
  currentRun = "";
  lastSeq = 0;
  stepEls.clear();
  liveAnswer = "";
  liveCitations = [];
  runMeta = null;
  $("timeline").innerHTML = "";
  $("detail").innerHTML = '<div class="empty">运行中…</div>';
  $("tl-title").textContent = "新运行";
  $("btn-cancel").hidden = true;
  setConn("启动中", "run");

  try {
    const res = await fetch("/agent/run/stream", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/json" }, authHeaders()),
      body: JSON.stringify({ question: q, session_id: consoleSession() }),
    });
    await pumpSSE(res, handleEvent);
    if (currentRun) {
      const url = `/agent/ui?run=${encodeURIComponent(currentRun)}`;
      history.replaceState(null, "", url);
      await loadRuns();
      followRun(currentRun);       // 补播历史，防止 POST 段漏看
    }
  } catch (e) {
    setConn("启动失败", "err");
    addNotice(`启动失败：${e.message}`);
  } finally {
    starting = false;
    $("btn-run").disabled = false;
  }
}

// ── 取消运行 ─────────────────────────────────────────────────────────
function updateCancelBtn() {
  const st = runMeta && runMeta.status;
  $("btn-cancel").hidden = !(st === "running" || st === "awaiting_approval");
}

async function cancelRun() {
  if (!currentRun) return;
  if (!confirm(`取消运行 ${currentRun}？已完成的步骤会保留。`)) return;
  try {
    await api(`/agent/runs/${encodeURIComponent(currentRun)}/cancel`, { method: "POST" });
    addNotice("已请求取消；当前工具返回后停止");
  } catch (e) {
    addNotice(`取消失败：${e.message}`);
  }
}

// ── 详情面板 ─────────────────────────────────────────────────────────
function renderDetail() {
  if (!runMeta) return;
  const m = runMeta;
  const st = m.status || "running";
  const tokens = `${m.tokens_in || 0} + ${m.tokens_out || 0}`;
  const cites = (liveCitations && liveCitations.length)
    ? liveCitations : (m.citations || []);
  $("detail").innerHTML = `
    <div>
      <span class="status-pill ${esc(st)}">${esc(STATUS_CN[st] || st)}</span>
    </div>
    <dl class="kv" style="margin-top:10px">
      <dt>run</dt><dd>${esc(m.id || currentRun)}
        <button class="btn ghost" id="btn-copy" style="padding:1px 7px;font-size:11px">复制</button></dd>
      <dt>会话</dt><dd>${esc(m.session_id || "—")}</dd>
      <dt>计划器</dt><dd>${esc(m.planner || "—")}</dd>
      <dt>意图</dt><dd>${esc(m.intent || "—")}</dd>
      <dt>轮次</dt><dd>${m.turns ?? "—"}</dd>
      <dt>token</dt><dd>${esc(tokens)}</dd>
      <dt>耗时</dt><dd>${m.latency_ms ? fmtMs(m.latency_ms) : "—"}</dd>
      <dt>开始</dt><dd>${esc(m.created_at || "—")}</dd>
    </dl>
    <div class="detail-sec-title">问题</div>
    <div class="detail-q">${esc(m.question || "—")}</div>
    ${liveAnswer ? `<div class="detail-sec-title">回答</div>
      <div class="answer">${esc(liveAnswer)}</div>` : ""}
    ${m.error ? `<div class="detail-sec-title">错误</div>
      <div class="detail-err">${esc(m.error)}</div>` : ""}
    ${cites.length ? `<div class="detail-sec-title">引用（${cites.length}）</div>
      <div class="citations">${cites.map((c, i) => `
        <div class="citation"><b>[${c.rank || i + 1}]</b>
          ${esc(c.title || c.source || c.kind || "")}
          ${c.quote ? `<div class="muted">${esc(clip(c.quote, 160))}</div>` : ""}
        </div>`).join("")}</div>` : ""}`;
  const copy = $("btn-copy");
  if (copy) copy.onclick = () => {
    navigator.clipboard?.writeText(m.id || currentRun);
    copy.textContent = "已复制";
    setTimeout(() => { copy.textContent = "复制"; }, 1200);
  };
}

// ── 初始化 ───────────────────────────────────────────────────────────
$("btn-refresh").onclick = loadRuns;
$("filter-status").onchange = loadRuns;
$("btn-run").onclick = startRun;
$("btn-cancel").onclick = cancelRun;
$("new-q").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); startRun(); }
});

if (sessionFilter) {
  const tag = $("session-tag");
  tag.hidden = false;
  tag.textContent = `会话 ${sessionFilter}`;
  tag.title = "当前只显示该会话的运行（在 URL 去掉 ?session= 可看全部）";
}

loadRuns();
if (params.get("run")) openRun(params.get("run"));
// 列表每 12 秒刷新一次，运行中的状态能自动变
setInterval(() => { if (!document.hidden && !starting) loadRuns(); }, 12000);
