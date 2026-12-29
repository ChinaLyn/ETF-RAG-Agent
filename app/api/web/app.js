/* rag-agent 前端：问答 + 引用溯源 + 上传入库 + 状态轮询。零依赖，原生 DOM。 */
(() => {
  const $ = (s) => document.querySelector(s);
  const els = {
    q: $("#q"),
    send: $("#send"),
    sendText: $("#send-text"),
    sendSpin: $("#send-spin"),
    inputbox: $("#inputbox"),
    hero: $("#hero"),
    messages: $("#messages"),
    file: $("#file"),
    uploadLabel: $("#upload-label"),
    pillDocs: $("#pill-docs"),
    pillVectors: $("#pill-vectors"),
    pillPending: $("#pill-pending"),
    btnReports: $("#btn-reports"),
    btnMode: $("#btn-mode"),
    reportsModal: $("#reports-modal"),
    reportsList: $("#reports-list"),
    reportsClose: $("#reports-close"),
    footStatus: $("#foot-status"),
    toast: $("#toast"),
  };

  const state = {
    sessionId: sessionStorage.getItem("rag-session") || "",
    busy: false,
    toastTimer: 0,
    healthTimer: 0,
    agentMode: localStorage.getItem("rag-agent-mode") === "1",
  };

  const EXAMPLES = [
    "最近 1.6T 光模块有哪些进展？涉及哪些公司？",
    "央行降准对券商 ETF 有什么影响？",
    "半导体设备国产化率最新数据是多少？",
  ];

  // ── 小工具 ────────────────────────────────────────────
  const fmt = (n) => (n == null ? "…" : Number(n).toLocaleString("zh-CN"));

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function api(path, opts) {
    const res = await fetch(path, opts);
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) { /* 非 JSON */ }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || text || `HTTP ${res.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  function toast(text, kind) {
    clearTimeout(state.toastTimer);
    els.toast.hidden = false;
    els.toast.className = "toast" + (kind ? " " + kind : "");
    els.toast.textContent = text;
    state.toastTimer = setTimeout(() => { els.toast.hidden = true; }, 4200);
  }

  function scrollTo(el) {
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ── 健康状态 ──────────────────────────────────────────
  async function refreshHealth() {
    try {
      const d = await api("/healthz");
      const m = d.meta || {};
      els.pillDocs.textContent = `文档 ${fmt(m.docs)}`;
      els.pillVectors.textContent = `向量 ${fmt(d.vectors)}`;
      const pending = Number(m.pending_vectors || 0);
      els.pillPending.textContent = `待补偿 ${fmt(pending)}`;
      els.pillPending.className = "pill " + (pending > 0 ? "warn" : "ok");
      els.pillDocs.className = "pill ok";
      els.pillVectors.className = "pill ok";
    } catch (e) {
      els.pillDocs.textContent = "服务离线";
      els.pillDocs.className = "pill warn";
    }
  }

  // ── 答案渲染（轻量 markdown：加粗 / 列表 / [n] 引用） ──
  function renderAnswer(text, citations) {
    let html = escapeHtml(text || "");
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/^[ \t]*[-•][ \t]+(.+)$/gm, '<span class="li">• $1</span>');
    html = html.replace(/\[(\d+)\]/g, (m, d) => {
      const n = Number(d);
      const c = citations.find((x) => x.rank === n && x.used);
      return c ? `<button class="cite" data-rank="${n}" title="跳到引用 ${n}">[${n}]</button>` : m;
    });
    return html.replace(/\n/g, "<br>");
  }

  function citeCard(c, quote) {
    const title = escapeHtml(c.title || "（标题缺失）");
    const href = c.doc_id != null ? `/docs/${c.doc_id}` : "#";
    const chunk = c.chunk_id ? String(c.chunk_id).slice(0, 8) : "-";
    const score = Number(c.score || 0).toFixed(4);
    const quoteHtml = quote
      ? `<p class="cite-quote">${escapeHtml(quote)}</p>` : "";
    return `
      <article class="cite-card" id="cite-${c.rank}" data-rank="${c.rank}">
        <div class="cite-top">
          <span class="cite-no">[${c.rank}]</span>
          <span class="cite-title">${title}</span>
        </div>
        ${quoteHtml}
        <div class="cite-meta">
          <a class="tag" href="${href}" target="_blank" rel="noopener">doc #${c.doc_id ?? "-"}</a>
          <span class="tag soft">chunk ${escapeHtml(chunk)}</span>
          <span class="tag score">score ${score}</span>
        </div>
      </article>`;
  }

  // ── 对话 ──────────────────────────────────────────────
  function appendUser(text) {
    const div = document.createElement("div");
    div.className = "msg user";
    const b = document.createElement("div");
    b.className = "bubble";
    b.textContent = text;
    div.appendChild(b);
    els.messages.appendChild(div);
    scrollTo(div);
  }

  function appendThinking() {
    const div = document.createElement("div");
    div.className = "msg bot";
    div.innerHTML = `
      <div class="card">
        <div class="bot-head">
          <span class="avatar">AI</span><span>rag-agent</span>
          <span class="spacer"></span><span class="meta">检索中…</span>
        </div>
        <div class="body">
          <div class="thinking">
            <span class="dots"><i></i><i></i><i></i></span>
            正在检索知识库并组织答案…
          </div>
        </div>
      </div>`;
    els.messages.appendChild(div);
    scrollTo(div);
    return div;
  }

  async function ask(question) {
    if (state.busy) return;
    const q = String(question || "").trim();
    if (!q) return;

    state.busy = true;
    els.send.disabled = true;
    els.sendText.hidden = true;
    els.sendSpin.hidden = false;
    els.hero.style.display = "none";

    appendUser(q);
    els.q.value = "";
    autosize();
    const pending = appendThinking();

    try {
      if (state.agentMode) await agentAnswer(q, pending);
      else await chatAnswer(q, pending);
    } catch (e) {
      pending.querySelector(".body").innerHTML =
        `<div class="answer" style="color:#b91c1c">生成失败：${escapeHtml(e.message)}</div>`;
      toast("回答失败：" + e.message, "err");
    } finally {
      state.busy = false;
      els.send.disabled = false;
      els.sendText.hidden = false;
      els.sendSpin.hidden = true;
      refreshHealth();
    }
  }

  /** 普通模式：/chat 单轮 RAG（引用来自 message_citations） */
  async function chatAnswer(q, pending) {
    const d = await api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, session_id: state.sessionId }),
    });
    state.sessionId = d.session_id || state.sessionId;
    if (state.sessionId) sessionStorage.setItem("rag-session", state.sessionId);

    // 引用原文（存储在 message_citations 里，按 rank 取 quote）
    let quotes = {};
    try {
      const c = await api(`/messages/${d.message_id}/citations`);
      (c.items || []).forEach((it) => { quotes[it.rank] = it.quote || ""; });
    } catch (_) { /* 引用详情失败不影响主回答 */ }

    const citations = d.citations || [];
    const used = citations.filter((x) => x.used);
    const unusedCount = citations.length - used.length;
    const card = pending.querySelector(".card");
    const meta = card.querySelector(".meta");
    const latency = ((d.latency_ms || 0) / 1000).toFixed(1);
    const tokens = d.tokens || {};
    meta.textContent = `${latency}s · in ${tokens.in || 0} / out ${tokens.out || 0} tokens`;

    const citesHtml = used.length
      ? `<div class="cites">
           <div class="cites-head">
             引用来源 <span>${used.length}</span>
             <span class="spacer"></span>
             ${unusedCount > 0 ? `<span class="unused">另有 ${unusedCount} 条召回未进上下文</span>` : ""}
           </div>
           <div class="cite-grid">${used.map((c) => citeCard(c, quotes[c.rank] || "")).join("")}</div>
         </div>`
      : "";

    card.querySelector(".body").innerHTML =
      `<div class="answer">${renderAnswer(d.answer, citations)}</div>${citesHtml}`;
    els.footStatus.textContent = `上次回答 ${latency}s · ${used.length} 条引用`;
    bindCiteJump(card);
    scrollTo(pending);
  }

  // ── Agent 模式：/agent/run/stream + 迷你时间线 ─────────
  const MINI_KIND = { plan: "计划", tool: "工具", observation: "观察",
                      replan: "重规划", answer: "回答", error: "错误" };
  const MINI_ST = { ok: "完成", error: "失败", skipped: "跳过", running: "进行中" };

  /** 读取一个 SSE 响应，逐事件回调 */
  async function pumpSSE(resp, onEvent) {
    if (!resp.ok) {
      let detail = resp.statusText;
      try { detail = (await resp.json()).detail || detail; } catch (_) { /* 非 JSON */ }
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
        if (!data) continue;            // ": ping" 等心跳注释行
        try { onEvent(JSON.parse(data)); } catch (_) { /* 半截 JSON */ }
      }
    }
  }

  function renderMiniStep(box, map, s) {
    if (!s || !s.seq) return;
    let el = map.get(s.seq);
    if (!el) {
      el = document.createElement("div");
      box.appendChild(el);
      map.set(s.seq, el);
    }
    const status = s.status || "running";
    el.className = "mini-step " + status;
    el.innerHTML = `
      <span class="ms-kind">${escapeHtml(MINI_KIND[s.kind] || s.kind || "")}</span>
      <span class="ms-name">${escapeHtml(s.name || "")}</span>
      <span class="ms-st">${escapeHtml(MINI_ST[status] || status)}</span>
      ${s.latency_ms ? `<span class="ms-time">${s.latency_ms}ms</span>` : ""}`;
    if (status === "running") {
      const t = box.closest(".body")?.querySelector(".thinking");
      if (t) t.textContent = "执行中…";
    }
  }

  function addRunLink(card, runId) {
    const head = card.querySelector(".bot-head");
    let a = head.querySelector(".run-link");
    if (!a) {
      a = document.createElement("a");
      a.className = "run-link";
      a.target = "_blank";
      a.rel = "noopener";
      a.textContent = "运行台 ↗";
      head.insertBefore(a, head.querySelector(".meta"));
    }
    a.href = `/agent/ui?run=${encodeURIComponent(runId)}`;
  }

  /** 写操作审批：在回答卡里就地确认，返回用户选择 */
  function askMiniApproval(pending, calls) {
    return new Promise((resolve) => {
      const box = document.createElement("div");
      box.className = "mini-approval";
      box.innerHTML = `
        <div class="mini-approval-title">计划包含写操作，需要你确认</div>
        <div class="mini-approval-calls">${calls.map((c) =>
          `<div>${escapeHtml(c.name)} ${escapeHtml(JSON.stringify(c.args || {}))}</div>`).join("")}</div>
        <div class="mini-approval-actions">
          <button class="mini-btn primary" data-ok="1">批准执行</button>
          <button class="mini-btn danger" data-ok="0">拒绝并跳过</button>
        </div>`;
      pending.querySelector(".body").appendChild(box);
      box.querySelectorAll("button").forEach((btn) => {
        btn.onclick = () => {
          const approval = btn.dataset.ok === "1";
          box.querySelectorAll("button").forEach((b) => { b.disabled = true; });
          box.remove();
          resolve(approval);
        };
      });
      scrollTo(box);
    });
  }

  async function agentAnswer(q, pending) {
    const card = pending.querySelector(".card");
    const body = card.querySelector(".body");
    const meta = card.querySelector(".meta");
    const thinking = body.querySelector(".thinking");
    const mini = document.createElement("div");
    mini.className = "mini-steps";
    body.insertBefore(mini, thinking);
    thinking.textContent = "agent 正在规划…";

    const st = { runId: "", answer: "", citations: [], status: "", error: "",
                 usage: {}, seq: 0, awaiting: [], finished: false };
    const stepMap = new Map();

    const handle = (ev) => {
      if (ev.seq && ev.seq <= st.seq) return;
      if (ev.seq) st.seq = ev.seq;
      const d = ev.data || {};
      switch (ev.type) {
        case "run.started":
          st.runId = ev.run_id;
          mini.dataset.run = st.runId;
          if (d.session_id && !state.sessionId) {
            state.sessionId = d.session_id;
            sessionStorage.setItem("rag-session", state.sessionId);
          }
          addRunLink(card, st.runId);
          break;
        case "step.started":
        case "step.finished":
          renderMiniStep(mini, stepMap, d);
          break;
        case "run.awaiting":
          st.awaiting = d.calls || [];
          break;
        case "run.answer":
          st.answer = d.answer || st.answer;
          st.citations = d.citations || st.citations;
          break;
        case "run.finished":
          st.status = d.status || "done";
          st.error = d.error || "";
          st.usage = d.usage || {};
          st.finished = true;
          break;
        case "run.error":
          st.status = "error";
          st.error = d.error || "运行失败";
          st.finished = true;
          break;
      }
    };

    const runSegment = async (payload) => {
      st.awaiting = [];
      st.finished = false;
      const res = await fetch("/agent/run/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await pumpSSE(res, handle);
    };

    await runSegment({ question: q, session_id: state.sessionId });
    // 写操作审批：流停在 run.awaiting，用户选择后 resume 同一 run
    while (!st.finished && st.awaiting.length) {
      const approval = await askMiniApproval(pending, st.awaiting);
      const note = document.createElement("div");
      note.className = "mini-step ok";
      note.textContent = approval ? "已批准，继续执行" : "已拒绝，跳过写操作";
      mini.appendChild(note);
      await runSegment({ question: q, session_id: state.sessionId,
                         resume_run_id: st.runId, approval });
    }

    thinking.remove();
    const latency = ((st.usage.latency_ms || 0) / 1000).toFixed(1);
    meta.textContent = st.status === "done"
      ? `${latency}s · in ${st.usage.in || 0} / out ${st.usage.out || 0} tokens`
      : (st.status === "awaiting_approval" ? "等待审批" : (st.error || st.status));

    if (st.answer) {
      const citations = (st.citations || []).map((c) =>
        c.kind === "sql" && !c.title ? Object.assign({}, c, { title: "DuckDB 查询结果" }) : c);
      const used = citations.filter((c) => c.used !== false);
      const citesHtml = used.length
        ? `<div class="cites">
             <div class="cites-head">引用来源 <span>${used.length}</span></div>
             <div class="cite-grid">${used.map((c) => citeCard(c, c.quote || "")).join("")}</div>
           </div>`
        : "";
      body.insertAdjacentHTML("beforeend",
        `<div class="answer">${renderAnswer(st.answer, citations)}</div>${citesHtml}`);
      bindCiteJump(card);
    } else if (st.error) {
      body.insertAdjacentHTML("beforeend",
        `<div class="answer" style="color:#b91c1c">运行失败：${escapeHtml(st.error)}</div>`);
    }
    if (st.runId) els.footStatus.textContent = `Agent 运行 ${st.runId} · ${st.status || "结束"}`;
    scrollTo(pending);
  }

  function bindCiteJump(root) {
    root.querySelectorAll(".cite").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = root.querySelector(`#cite-${btn.dataset.rank}`);
        if (!target) return;
        target.classList.remove("flash");
        void target.offsetWidth;
        target.classList.add("flash");
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }

  // ── 研报库 ────────────────────────────────────────────
  const REPORT_STATUS = { done: ["ok", "已完成"], draft: ["warn", "草稿"],
                          queued: ["warn", "排队中"], failed: ["err", "失败"] };

  function reportCard(r) {
    const [cls, label] = REPORT_STATUS[r.status] || ["", r.status || "未知"];
    const when = (r.finished_at || r.created_at || "").replace("T", " ").slice(0, 16);
    const meta = [when, `${r.assets} 图`, `${r.citations} 引用`,
                  r.available ? `${r.size_kb} KB` : "产物未生成"].join(" · ");
    const actions = r.available
      ? `<a class="rbtn primary" href="/reports/${r.id}/view" target="_blank" rel="noopener">查看</a>
         <a class="rbtn" href="/reports/${r.id}/download">下载 HTML</a>
         <a class="rbtn" href="/reports/${r.id}/view" target="_blank" rel="noopener"
            title="打开报告后点页面右上角「导出 PDF」">打印 / PDF</a>`
      : `<span class="rbtn disabled">产物未生成</span>`;
    return `<article class="report-card">
        <div class="report-card-top">
          <span class="rbadge ${cls}">${escapeHtml(label)}</span>
          <h3>${escapeHtml(r.title)}</h3>
        </div>
        <div class="report-card-meta">${escapeHtml(meta)}</div>
        <div class="report-card-actions">${actions}</div>
      </article>`;
  }

  async function openReports() {
    els.reportsModal.hidden = false;
    els.reportsList.innerHTML = `<div class="reports-empty">加载中…</div>`;
    try {
      const d = await api("/reports?limit=50");
      const items = d.items || [];
      els.reportsList.innerHTML = items.length
        ? items.map(reportCard).join("")
        : `<div class="reports-empty">还没有报告。<br>在对话里说「写一份 515880 的研报」创建草稿。</div>`;
    } catch (e) {
      els.reportsList.innerHTML = `<div class="reports-empty">加载失败：${escapeHtml(e.message)}</div>`;
    }
  }

  function closeReports() {
    els.reportsModal.hidden = true;
  }

  // ── 上传 ──────────────────────────────────────────────
  function setUploadBusy(busy, label) {
    const pill = els.uploadLabel.closest(".pill");
    pill.classList.toggle("busy", busy);
    els.uploadLabel.textContent = label;
  }

  async function onFile(event) {
    const file = event.target.files && event.target.files[0];
    event.target.value = "";
    if (!file) return;
    setUploadBusy(true, "上传中…");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const d = await api("/upload", { method: "POST", body: fd });
      toast(`已上传《${file.name}》，排队抽取入库（doc #${d.doc_id}）`);
      pollDoc(d.doc_id, file.name);
    } catch (e) {
      toast("上传失败：" + e.message, "err");
      setUploadBusy(false, "上传资料");
    }
  }

  function pollDoc(docId, filename) {
    let tries = 0;
    const timer = setInterval(async () => {
      tries += 1;
      try {
        const d = await api(`/docs/${docId}`);
        const doc = d.document || {};
        if (doc.status === "indexed") {
          clearInterval(timer);
          toast(`《${filename}》入库完成：${d.chunks} 段`, "ok");
          setUploadBusy(false, "上传资料");
          refreshHealth();
        } else if (doc.status === "failed") {
          clearInterval(timer);
          toast(`《${filename}》入库失败：${doc.error || "未知错误"}`, "err");
          setUploadBusy(false, "上传资料");
        } else if (tries >= 40) {
          clearInterval(timer);
          toast(`《${filename}》还在处理（${doc.status}），稍后到文档列表查看`);
          setUploadBusy(false, "上传资料");
        }
      } catch (e) {
        if (tries >= 40) {
          clearInterval(timer);
          setUploadBusy(false, "上传资料");
        }
      }
    }, 3000);
  }

  // ── 输入框 ────────────────────────────────────────────
  function autosize() {
    els.q.style.height = "auto";
    els.q.style.height = Math.min(els.q.scrollHeight, 132) + "px";
  }

  function submit() {
    ask(els.q.value);
  }

  // ── Agent 模式开关 ────────────────────────────────────
  function applyMode() {
    if (!els.btnMode) return;
    els.btnMode.textContent = state.agentMode ? "Agent 模式 · 开" : "Agent 模式 · 关";
    els.btnMode.classList.toggle("on", state.agentMode);
    els.q.placeholder = state.agentMode
      ? "Agent 模式：能看到计划/工具/审批，比如：查一下 515880 最近 20 个交易日收盘价"
      : "问点什么，比如：最近 1.6T 光模块有哪些进展？";
  }

  // ── 绑定 ──────────────────────────────────────────────
  els.q.addEventListener("input", autosize);
  els.q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  });
  els.send.addEventListener("click", submit);
  if (els.btnMode) {
    els.btnMode.addEventListener("click", () => {
      state.agentMode = !state.agentMode;
      localStorage.setItem("rag-agent-mode", state.agentMode ? "1" : "0");
      applyMode();
      toast(state.agentMode
        ? "已开启 Agent 模式：回答卡会显示每一步，可审批写操作"
        : "已切回普通问答（/chat）");
    });
  }
  applyMode();
  els.file.addEventListener("change", onFile);
  els.btnReports.addEventListener("click", openReports);
  els.reportsClose.addEventListener("click", closeReports);
  els.reportsModal.addEventListener("click", (e) => {
    if (e.target === els.reportsModal) closeReports();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.reportsModal.hidden) closeReports();
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      ask(chip.dataset.q || chip.textContent);
    });
  });

  refreshHealth();
  state.healthTimer = setInterval(refreshHealth, 15000);
})();
