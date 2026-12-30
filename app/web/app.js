"use strict";

(() => {
  // XSS-safe DOM helper: builds elements with createElement and textContent only.
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") {
        node.className = String(value);
      } else if (key === "text") {
        node.textContent = String(value);
      } else if (key.startsWith("on") && typeof value === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), value);
      } else if (value === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(value));
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      node.append(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  // Local browser state persistence (active view, drafts, last answers)
  const STORAGE_KEY = "devpilot_workbench_state_v2";

  function loadSavedUiState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  let uiState = loadSavedUiState();

  function saveUiState(patch) {
    uiState = { ...uiState, ...patch };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(uiState));
    } catch {
      // Ignore storage quota errors in restricted browser modes
    }
  }

  // Alert banner controls
  const errorBanner = document.getElementById("error-banner");
  const errorCodeEl = document.getElementById("error-code");
  const errorDetailEl = document.getElementById("error-detail");
  const errorSettingsBtn = document.getElementById("error-open-settings");

  function clearError() {
    errorBanner.hidden = true;
    errorCodeEl.textContent = "";
    errorDetailEl.textContent = "";
    errorSettingsBtn.hidden = true;
  }

  function showError(code, detail) {
    errorCodeEl.textContent = code || "request_error";
    errorDetailEl.textContent = detail || "Request failed.";
    const needsSettings =
      code === "llm_not_configured" ||
      code === "llm_upstream_error" ||
      code === "invalid_base_url";
    errorSettingsBtn.hidden = !needsSettings;
    errorBanner.hidden = false;
  }

  document.getElementById("error-dismiss").addEventListener("click", clearError);
  errorSettingsBtn.addEventListener("click", () => {
    clearError();
    openSettingsModal();
  });

  async function apiFetch(path, options = {}) {
    clearError();
    const headers = new Headers(options.headers || {});
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    let response;
    try {
      response = await fetch(path, { ...options, headers });
    } catch (err) {
      showError("network_error", `Failed to reach DevPilot API: ${err.message}`);
      throw err;
    }

    const traceId = response.headers.get("X-Trace-Id") || "";
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (!response.ok) {
      const code = (data && data.error) || `http_${response.status}`;
      let detail = response.statusText || "Request failed";
      if (data && typeof data.detail === "string") {
        detail = data.detail;
      } else if (data && Array.isArray(data.detail)) {
        detail = data.detail
          .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`)
          .join("; ");
      }
      if (response.status === 503) {
        detail += " (Click Open Settings to configure a Gemini, OpenAI, or Ollama key.)";
      }
      showError(code, detail);
      const err = new Error(detail);
      err.code = code;
      throw err;
    }

    return { data, traceId };
  }

  function confidencePill(confidence) {
    const cls =
      confidence === "high"
        ? "pill pill-ok"
        : confidence === "medium"
        ? "pill pill-warn"
        : "pill pill-err";
    return el("span", { class: cls, text: `confidence: ${confidence}` });
  }

  function traceJumpButton(traceId) {
    if (!traceId) return null;
    return el("button", {
      type: "button",
      class: "pill pill-link mono",
      text: `Trace ${traceId.slice(0, 10)}`,
      onClick: () => {
        activateTab(document.getElementById("tab-traces"), { focus: false });
        loadTraces(traceId);
      },
    });
  }

  function renderStringList(title, items) {
    if (!items || items.length === 0) return null;
    return el(
      "div",
      { class: "stack-sm" },
      el("h3", { text: title }),
      el("ul", { class: "clean-list" }, ...items.map((item) => el("li", { text: item })))
    );
  }

  function renderMetricItem(label, value) {
    return el(
      "div",
      { class: "metric-item" },
      el("span", { class: "metric-val", text: String(value) }),
      el("span", { class: "metric-lbl", text: label })
    );
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  // XSS-safe DOM-only Markdown renderer (createElement + textContent only)
  function appendInlineMarkdown(parent, text) {
    const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let lastIndex = 0;
    let match;
    while ((match = tokenRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("`") && token.endsWith("`")) {
        parent.append(el("code", { class: "md-code-inline", text: token.slice(1, -1) }));
      } else if (token.startsWith("**") && token.endsWith("**")) {
        parent.append(el("strong", { text: token.slice(2, -2) }));
      }
      lastIndex = tokenRe.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.append(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderMarkdownBox(rawText) {
    const box = el("div", { class: "answer-box md-body" });
    const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;

    while (i < lines.length) {
      const trimmed = lines[i].trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      if (trimmed.startsWith("```")) {
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        box.append(el("pre", { class: "code-block", text: codeLines.join("\n") }));
        continue;
      }

      if (/^[-*_]{3,}$/.test(trimmed)) {
        box.append(el("hr", { class: "md-hr" }));
        i += 1;
        continue;
      }

      const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const h = el(level <= 2 ? "h3" : "h4", {
          class: level <= 2 ? "md-h3" : "md-h4",
        });
        appendInlineMarkdown(h, headingMatch[2]);
        box.append(h);
        i += 1;
        continue;
      }

      if (/^([-*]|\d+\.)\s+/.test(trimmed)) {
        const isOrdered = /^\d+\.\s+/.test(trimmed);
        const listEl = el(isOrdered ? "ol" : "ul", { class: "md-list" });
        while (i < lines.length) {
          const itemMatch = /^(?:[-*]|\d+\.)\s+(.+)$/.exec(lines[i].trim());
          if (!itemMatch) break;
          const li = el("li");
          appendInlineMarkdown(li, itemMatch[1]);
          listEl.append(li);
          i += 1;
        }
        box.append(listEl);
        continue;
      }

      const paraLines = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        if (
          !t ||
          t.startsWith("```") ||
          /^#{1,4}\s+/.test(t) ||
          /^[-*_]{3,}$/.test(t) ||
          /^([-*]|\d+\.)\s+/.test(t)
        ) {
          break;
        }
        paraLines.push(t);
        i += 1;
      }
      const p = el("p", { class: "md-p" });
      appendInlineMarkdown(p, paraLines.join(" "));
      box.append(p);
    }

    return box;
  }

  function makeCopyButton(textToCopy) {
    const btn = el("button", {
      type: "button",
      class: "btn btn-ghost btn-sm",
      text: "Copy",
      onClick: async () => {
        try {
          await navigator.clipboard.writeText(textToCopy);
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1500);
        } catch {
          btn.textContent = "Copy failed";
        }
      },
    });
    return btn;
  }

  // Sidebar Navigation (ARIA vertical tablist)
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(selectedTab, { focus = true } = {}) {
    const targetPanelId = selectedTab.dataset.panel;
    for (const tab of tabs) {
      const isSelected = tab === selectedTab;
      tab.setAttribute("aria-selected", String(isSelected));
      tab.tabIndex = isSelected ? 0 : -1;
    }
    for (const panel of panels) {
      panel.hidden = panel.id !== targetPanelId;
    }
    if (focus) {
      selectedTab.focus();
    }
    saveUiState({ activeTabId: selectedTab.id });
    if (targetPanelId === "panel-traces") {
      loadTraces();
    }
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => activateTab(tab, { focus: false }));
    tab.addEventListener("keydown", (event) => {
      const idx = tabs.indexOf(tab);
      let nextIdx = null;
      if (event.key === "ArrowDown" || event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowUp" || event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        event.preventDefault();
        activateTab(tabs[nextIdx], { focus: true });
      }
    });
  }

  function launchInvestigation(promptText) {
    const invTab = document.getElementById("tab-investigate");
    const invQuestion = document.getElementById("inv-question");
    activateTab(invTab, { focus: false });
    invQuestion.value = promptText;
    saveUiState({ invQuestion: promptText });
    invForm.requestSubmit();
  }

  // Sidebar: Health & Project Switcher
  const workspaceSelect = document.getElementById("workspace-select");
  const healthPill = document.getElementById("health-pill");
  const healthDot = document.getElementById("health-dot");
  const healthModel = document.getElementById("health-model");
  const healthSub = document.getElementById("health-sub");
  const setupCallout = document.getElementById("setup-callout");
  let latestWorkspacesData = null;

  healthPill.addEventListener("click", () => openSettingsModal());
  document.getElementById("setup-callout-btn").addEventListener("click", () => openSettingsModal());

  async function loadHealth() {
    try {
      const { data } = await apiFetch("/health");
      healthDot.className = "status-dot online";
      healthModel.textContent = data.model;
      healthSub.textContent = `${data.provider} · connected`;
    } catch {
      healthDot.className = "status-dot offline";
      healthModel.textContent = "Offline";
      healthSub.textContent = "Cannot reach API";
    }
  }

  function renderWorkspaceOptions(data) {
    latestWorkspacesData = data;
    if (!data.workspaces.length) {
      workspaceSelect.replaceChildren(el("option", { value: "", text: "No projects found" }));
      return;
    }
    workspaceSelect.replaceChildren(
      ...data.workspaces.map((ws) => {
        const label = ws.is_git_repo ? `${ws.name} (git)` : ws.name;
        const opt = el("option", { value: ws.path, text: label });
        opt.selected = Boolean(ws.active);
        return opt;
      })
    );
    renderWorkspaceDialogList(data);
  }

  function updateConvBadge(cid) {
    const badge = document.getElementById("inv-conv-badge");
    if (cid) {
      badge.textContent = `session ${cid}`;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  }

  async function switchWorkspace(workspacePathOrName, displayName = null) {
    workspaceSelect.disabled = true;
    try {
      const { data } = await apiFetch("/api/v1/workspaces/select", {
        method: "POST",
        body: JSON.stringify({ workspace: workspacePathOrName }),
      });
      renderWorkspaceOptions(data);
      invConvInput.value = "";
      updateConvBadge("");
      invStatus.textContent = `Switched to ${displayName || workspacePathOrName}`;
      saveUiState({ invConversationId: "", lastInvestigate: null });
      invResult.replaceChildren(
        el(
          "div",
          { class: "empty-hero" },
          el("h3", { text: `Ready to investigate ${displayName || "this project"}` }),
          el("p", { class: "muted", text: "Ask a question below to inspect files, search code, or review git diffs." })
        )
      );
      await Promise.all([loadHealth(), loadOverview()]);
    } catch {
      await loadWorkspaces();
    } finally {
      workspaceSelect.disabled = false;
    }
  }

  async function loadWorkspaces() {
    try {
      const { data } = await apiFetch("/api/v1/workspaces");
      renderWorkspaceOptions(data);
    } catch {
      workspaceSelect.replaceChildren(el("option", { value: "", text: "Unavailable" }));
    }
  }

  workspaceSelect.addEventListener("change", async () => {
    const selected = workspaceSelect.value;
    if (!selected) return;
    const label = workspaceSelect.options[workspaceSelect.selectedIndex]?.textContent || selected;
    await switchWorkspace(selected, label);
  });

  // Open Folder Modal
  const workspaceDialog = document.getElementById("workspace-dialog");
  const wsBrowseBtn = document.getElementById("ws-browse-btn");
  const wsBrowseStatus = document.getElementById("ws-browse-status");
  const wsOpenForm = document.getElementById("ws-open-form");
  const wsPathInput = document.getElementById("ws-path-input");
  const wsOpenSubmit = document.getElementById("ws-open-submit");
  const wsDialogList = document.getElementById("ws-dialog-list");

  function attachBackdropCloseFallback(dialogEl) {
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dialogEl.addEventListener("click", (event) => {
        if (event.target !== dialogEl) return;
        const rect = dialogEl.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) dialogEl.close();
      });
    }
  }

  attachBackdropCloseFallback(workspaceDialog);

  function renderWorkspaceDialogList(data) {
    if (!data || !data.workspaces.length) {
      wsDialogList.replaceChildren(el("p", { class: "muted", text: "No projects listed yet." }));
      return;
    }
    wsDialogList.replaceChildren(
      ...data.workspaces.map((ws) =>
        el(
          "button",
          {
            type: "button",
            class: "ws-dialog-item",
            "aria-current": ws.active ? "true" : null,
            onClick: async () => {
              workspaceDialog.close();
              if (!ws.active) {
                await switchWorkspace(ws.path, ws.name);
              }
            },
          },
          el(
            "div",
            { class: "ws-dialog-row" },
            el("strong", { class: "mono", text: ws.name }),
            el(
              "div",
              { class: "pill-row" },
              ws.is_git_repo ? el("span", { class: "pill pill-indigo mono", text: "git" }) : null,
              ws.custom ? el("span", { class: "pill mono", text: "opened" }) : null,
              ws.active ? el("span", { class: "pill pill-ok mono", text: "active" }) : null
            )
          ),
          el("span", { class: "muted mono path-line", text: ws.path })
        )
      )
    );
  }

  document.getElementById("open-folder-btn").addEventListener("click", async () => {
    wsBrowseStatus.textContent = "";
    wsPathInput.value = "";
    if (!latestWorkspacesData) {
      await loadWorkspaces();
    } else {
      renderWorkspaceDialogList(latestWorkspacesData);
    }
    workspaceDialog.showModal();
  });

  document.getElementById("workspace-close-btn").addEventListener("click", () => {
    workspaceDialog.close();
  });

  wsBrowseBtn.addEventListener("click", async () => {
    wsBrowseBtn.disabled = true;
    wsBrowseStatus.textContent = "Waiting for OS folder picker...";
    try {
      const { data } = await apiFetch("/api/v1/workspaces/browse", { method: "POST" });
      if (data.cancelled) {
        wsBrowseStatus.textContent = "Cancelled";
        return;
      }
      if (data.workspace_list) {
        renderWorkspaceOptions(data.workspace_list);
        invConvInput.value = "";
        updateConvBadge("");
        saveUiState({ invConversationId: "", lastInvestigate: null });
        workspaceDialog.close();
        await Promise.all([loadHealth(), loadOverview()]);
      }
    } catch {
      wsBrowseStatus.textContent = "Use path input below";
    } finally {
      wsBrowseBtn.disabled = false;
    }
  });

  wsOpenForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const folderPath = wsPathInput.value.trim();
    if (!folderPath) return;
    wsOpenSubmit.disabled = true;
    try {
      const { data } = await apiFetch("/api/v1/workspaces/open", {
        method: "POST",
        body: JSON.stringify({ path: folderPath }),
      });
      renderWorkspaceOptions(data);
      invConvInput.value = "";
      updateConvBadge("");
      saveUiState({ invConversationId: "", lastInvestigate: null });
      workspaceDialog.close();
      await Promise.all([loadHealth(), loadOverview()]);
    } catch {
      // Error banner already shown
    } finally {
      wsOpenSubmit.disabled = false;
    }
  });

  // Overview & Dedicated Code Explorer
  let currentKeyFiles = [];
  let selectedFilePath = null;

  const exFilter = document.getElementById("ex-filter");
  const exFileList = document.getElementById("ex-file-list");
  const exCurrentPath = document.getElementById("ex-current-path");
  const exCode = document.getElementById("ex-code");
  const exReviewBtn = document.getElementById("ex-review-btn");

  document.getElementById("ov-refresh").addEventListener("click", () => loadOverview());
  document.getElementById("ov-open-explorer").addEventListener("click", () => {
    activateTab(document.getElementById("tab-explorer"), { focus: false });
  });
  document.getElementById("ov-view-traces").addEventListener("click", () => {
    activateTab(document.getElementById("tab-traces"), { focus: false });
  });

  document.getElementById("ov-quick-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = document.getElementById("ov-quick-input");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    launchInvestigation(q);
  });

  exReviewBtn.addEventListener("click", () => {
    if (!selectedFilePath) return;
    launchInvestigation(
      `Read ${selectedFilePath} and explain its responsibilities, edge cases, and concrete improvements.`
    );
  });

  let filterTimer = null;
  exFilter.addEventListener("input", () => {
    clearTimeout(filterTimer);
    filterTimer = setTimeout(async () => {
      const term = exFilter.value.trim();
      if (!term) {
        renderFileList(currentKeyFiles);
        return;
      }
      const pattern = term.includes("*") ? term : `*${term}*`;
      try {
        const { data } = await apiFetch(
          `/api/v1/workspaces/files?pattern=${encodeURIComponent(pattern)}`
        );
        renderFileList(data.files.slice(0, 80));
      } catch {
        // Error banner already handled
      }
    }, 180);
  });

  function renderFileList(files) {
    if (!files.length) {
      exFileList.replaceChildren(el("p", { class: "muted", text: "No matching files." }));
      return;
    }
    exFileList.replaceChildren(
      ...files.map((item) =>
        el(
          "button",
          {
            type: "button",
            role: "listitem",
            class: "file-item",
            "aria-current": item.path === selectedFilePath ? "true" : null,
            onClick: () => loadFilePreview(item.path),
          },
          el("span", { class: "file-name", text: item.path }),
          el("span", { class: "muted", text: formatBytes(item.size_bytes) })
        )
      )
    );
  }

  async function loadFilePreview(path) {
    selectedFilePath = path;
    exCurrentPath.textContent = path;
    exReviewBtn.disabled = false;
    for (const btn of exFileList.querySelectorAll(".file-item")) {
      const nameEl = btn.querySelector(".file-name");
      if (nameEl && nameEl.textContent === path) {
        btn.setAttribute("aria-current", "true");
      } else {
        btn.removeAttribute("aria-current");
      }
    }

    exCode.replaceChildren(el("p", { class: "muted", text: `Loading ${path}...` }));
    try {
      const { data } = await apiFetch(
        `/api/v1/workspaces/file?path=${encodeURIComponent(path)}&start_line=1&end_line=250`
      );
      if (!data.lines.length) {
        exCode.replaceChildren(el("p", { class: "muted", text: "(empty file)" }));
        return;
      }
      const rows = data.lines.map((line) =>
        el(
          "div",
          { class: "code-line" },
          el("span", { class: "line-num", text: String(line.line_number) }),
          el("span", { class: "line-text", text: line.text })
        )
      );
      if (data.truncated) {
        rows.push(
          el("p", {
            class: "muted",
            text: `... truncated at line ${data.end_line} of ${data.total_lines}`,
          })
        );
      }
      exCode.replaceChildren(...rows);
    } catch {
      exCode.replaceChildren(el("p", { class: "muted", text: "Unable to preview this file." }));
    }
  }

  async function loadOverview() {
    try {
      const [{ data: report }, traceResp] = await Promise.all([
        apiFetch("/api/v1/workspaces/report"),
        apiFetch("/api/v1/traces?limit=5").catch(() => ({ data: null })),
      ]);
      renderOverview(report, traceResp.data);
    } catch {
      // Error banner already displayed
    }
  }

  function renderOverview(report, traceSummary) {
    document.getElementById("ov-name").textContent = report.workspace_name;
    document.getElementById("ov-path").textContent = report.workspace_path;
    document.getElementById("ov-summary").textContent = report.summary;

    const branchEl = document.getElementById("ov-branch");
    if (report.git_branch) {
      branchEl.textContent = report.git_branch;
      branchEl.hidden = false;
    } else {
      branchEl.hidden = true;
    }

    document.getElementById("ov-stats").replaceChildren(
      renderMetricItem("Total Files", report.stats.total_files),
      renderMetricItem("Source Files", report.stats.source_files),
      renderMetricItem("Tests", report.stats.test_files),
      renderMetricItem("Docs", report.stats.doc_files)
    );

    document.getElementById("ov-techs").replaceChildren(
      ...(report.technologies.length
        ? report.technologies.map((t) => el("span", { class: "pill pill-indigo mono", text: t }))
        : [el("span", { class: "muted", text: "None detected" })])
    );

    document.getElementById("ov-integrations").replaceChildren(
      ...(report.integrations.length
        ? report.integrations.map((i) => el("span", { class: "pill pill-ok mono", text: i }))
        : [el("span", { class: "muted", text: "None detected" })])
    );

    document.getElementById("ov-prompts").replaceChildren(
      ...report.suggested_prompts.map((prompt) =>
        el("button", {
          type: "button",
          class: "prompt-chip",
          text: prompt,
          onClick: () => launchInvestigation(prompt),
        })
      )
    );

    // Findings
    document.getElementById("ov-findings-count").textContent = String(report.findings.length);
    const findingsEl = document.getElementById("ov-findings");
    if (!report.findings.length) {
      findingsEl.replaceChildren(el("p", { class: "empty-state", text: "No issues detected." }));
    } else {
      findingsEl.replaceChildren(
        ...report.findings.map((finding) =>
          el(
            "div",
            { class: "finding-row" },
            el(
              "div",
              { class: "finding-main" },
              el(
                "div",
                { class: "finding-title-line" },
                el("span", {
                  class: finding.severity === "warning" ? "pill pill-warn" : "pill",
                  text: finding.severity,
                }),
                el("strong", { text: finding.title })
              ),
              el("p", { class: "muted", text: finding.detail }),
              finding.file_path
                ? el("button", {
                    type: "button",
                    class: "link-btn mono",
                    text: finding.file_path,
                    onClick: () => {
                      activateTab(document.getElementById("tab-explorer"), { focus: false });
                      loadFilePreview(finding.file_path);
                    },
                  })
                : null
            ),
            el("button", {
              type: "button",
              class: "btn btn-secondary btn-sm",
              text: "Investigate",
              onClick: () => launchInvestigation(finding.suggested_prompt),
            })
          )
        )
      );
    }

    // Populate Code Explorer files
    currentKeyFiles = report.key_files;
    exFilter.value = "";
    selectedFilePath = null;
    exCurrentPath.textContent = "Select a file";
    exReviewBtn.disabled = true;
    renderFileList(currentKeyFiles);
    if (currentKeyFiles.length > 0) {
      loadFilePreview(currentKeyFiles[0].path);
    } else {
      exCode.replaceChildren(el("p", { class: "empty-state", text: "No readable files found." }));
    }

    // Setup callout & sidebar dot
    setupCallout.hidden = Boolean(report.runtime.api_key_configured);
    if (!report.runtime.api_key_configured) {
      healthDot.className = "status-dot warn";
      healthSub.textContent = "API key needed";
    }

    document.getElementById("sys-model-dl").replaceChildren(
      el("dt", { text: "Provider" }),
      el("dd", { text: report.runtime.provider }),
      el("dt", { text: "Model" }),
      el("dd", { text: report.runtime.model }),
      el("dt", { text: "Key" }),
      el("dd", { text: report.runtime.api_key_configured ? "Configured" : "Not set" }),
      el("dt", { text: "Budget" }),
      el("dd", { text: `${report.runtime.max_steps} steps · ${report.runtime.max_tool_calls_per_run} tools` })
    );

    const policyLabel = report.runtime.allowed_tools
      ? `Allowlist: ${report.runtime.allowed_tools.join(", ")}`
      : "Read-only tools (zero shell execution)";
    document.getElementById("sys-security-list").replaceChildren(
      el("li", { text: "Path-jail active (blocks traversal & system roots)" }),
      el("li", { text: "Blocks .env, *.key, *.pem & .git/*" }),
      el("li", { text: policyLabel })
    );

    // Recent traces
    const recentEl = document.getElementById("sys-recent-traces");
    if (!traceSummary || !traceSummary.traces.length) {
      recentEl.replaceChildren(el("p", { class: "empty-state", text: "No API traces yet." }));
    } else {
      recentEl.replaceChildren(
        ...traceSummary.traces.slice(0, 4).map((t) =>
          el(
            "button",
            {
              type: "button",
              class: "mini-trace-row",
              onClick: () => {
                activateTab(document.getElementById("tab-traces"), { focus: false });
                loadTraces(t.trace_id);
              },
            },
            el("span", { class: "mono", text: t.endpoint }),
            el("span", {
              class: t.status === "ok" ? "pill pill-ok mono" : "pill pill-err mono",
              text: `${t.duration_ms} ms`,
            })
          )
        )
      );
    }
  }

  // Investigate (Chat-First SSE Streaming)
  const invForm = document.getElementById("investigate-form");
  const invConvInput = document.getElementById("inv-conversation-id");
  const invResult = document.getElementById("inv-result");
  const invSpinner = document.getElementById("inv-spinner");
  const invStatus = document.getElementById("inv-status");
  const invSubmit = document.getElementById("inv-submit");
  const invToolsSummary = document.getElementById("inv-tools-summary");

  function syncToolsSummary() {
    const all = invForm.querySelectorAll('input[name="allowed_tools"]').length;
    const checked = invForm.querySelectorAll('input[name="allowed_tools"]:checked').length;
    invToolsSummary.textContent = `Tools (${checked}/${all})`;
  }

  for (const box of invForm.querySelectorAll('input[name="allowed_tools"]')) {
    box.addEventListener("change", syncToolsSummary);
  }

  document.getElementById("inv-new-conv").addEventListener("click", () => {
    invConvInput.value = "";
    updateConvBadge("");
    invStatus.textContent = "New session started";
    saveUiState({ invConversationId: "", lastInvestigate: null });
    invResult.replaceChildren(
      el(
        "div",
        { class: "empty-hero" },
        el("h3", { text: "What would you like to investigate?" }),
        el("p", { class: "muted", text: "DevPilot reads real files in your active project, runs read-only git diffs, and cites exact paths." })
      )
    );
  });

  document.getElementById("inv-question").addEventListener("input", (event) => {
    saveUiState({ invQuestion: event.target.value });
  });
  document.getElementById("inv-max-steps").addEventListener("change", (event) => {
    saveUiState({ invMaxSteps: event.target.value });
  });
  document.getElementById("inv-question").addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      invForm.requestSubmit();
    }
  });

  function renderLiveToolCard(event) {
    const statusPill = el("span", {
      class: event.ok ? "pill pill-ok mono" : "pill pill-err mono",
      text: event.ok ? "OK" : "BLOCKED",
    });
    return el(
      "details",
      { class: "trace-step" },
      el(
        "summary",
        {},
        el("span", { class: "pill mono", text: `step ${event.step}` }),
        el("strong", { class: "mono", text: event.tool_name }),
        statusPill,
        el("span", { class: "muted mono", text: `${event.duration_ms} ms` })
      ),
      el(
        "div",
        { class: "trace-step-body" },
        el("pre", { class: "code-block", text: event.result_preview || "" })
      )
    );
  }

  invForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = document.getElementById("inv-question").value.trim();
    if (!question) return;

    const checkedTools = Array.from(
      invForm.querySelectorAll('input[name="allowed_tools"]:checked')
    ).map((box) => box.value);
    const allToolsCount = invForm.querySelectorAll('input[name="allowed_tools"]').length;

    const payload = {
      question,
      conversation_id: invConvInput.value.trim() || null,
      max_steps: Number(document.getElementById("inv-max-steps").value),
      allowed_tools: checkedTools.length === allToolsCount ? null : checkedTools,
    };

    clearError();
    invSubmit.disabled = true;
    invSpinner.hidden = false;
    invStatus.textContent = "Connecting...";

    const liveBanner = el(
      "div",
      { class: "pill-row" },
      el("span", { class: "pill pill-indigo mono", text: "Starting investigation..." })
    );
    const liveFeed = el("div", { class: "live-stream-feed" });
    invResult.replaceChildren(liveBanner, liveFeed);

    try {
      const response = await fetch("/api/v1/investigate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const traceId = response.headers.get("X-Trace-Id") || "";
      if (!response.ok || !response.body) {
        let detail = response.statusText || "Stream failed";
        try {
          const errJson = await response.json();
          if (errJson && errJson.detail) detail = String(errJson.detail);
        } catch {
          // Ignore parse failure
        }
        showError(`http_${response.status}`, detail);
        liveBanner.replaceChildren(
          el("span", { class: "pill pill-err mono", text: "Investigation failed" })
        );
        invStatus.textContent = "Failed";
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const dataLine = frame
            .split("\n")
            .find((line) => line.startsWith("data:"));
          if (!dataLine) continue;
          const rawJson = dataLine.slice(5).trim();
          if (!rawJson) continue;
          const evt = JSON.parse(rawJson);

          if (evt.type === "step_start") {
            invStatus.textContent = `Step ${evt.step} of ${evt.max_steps}...`;
            liveBanner.replaceChildren(
              el("span", {
                class: "pill pill-indigo mono",
                text: `Step ${evt.step} / ${evt.max_steps} running...`,
              }),
              traceJumpButton(traceId)
            );
          } else if (evt.type === "tool_result") {
            liveFeed.append(renderLiveToolCard(evt));
          } else if (evt.type === "final") {
            invConvInput.value = evt.response.conversation_id;
            updateConvBadge(evt.response.conversation_id);
            invStatus.textContent = `Done (${evt.response.steps_used} steps)`;
            saveUiState({
              invConversationId: evt.response.conversation_id,
              lastInvestigate: { data: evt.response, traceId },
            });
            renderInvestigateResult(evt.response, traceId);
          } else if (evt.type === "error") {
            let detail = evt.detail || "Investigation failed.";
            if (evt.error === "llm_not_configured") {
              detail += " (Click Open Settings to add an API key.)";
            }
            showError(evt.error || "stream_error", detail);
            liveBanner.replaceChildren(
              el("span", { class: "pill pill-err mono", text: "Investigation failed" }),
              traceJumpButton(traceId)
            );
            invStatus.textContent = "Failed";
          }
        }
      }
    } catch (err) {
      showError("stream_error", `Investigation stream failed: ${err.message}`);
      liveBanner.replaceChildren(
        el("span", { class: "pill pill-err mono", text: "Investigation failed" })
      );
      invStatus.textContent = "Failed";
    } finally {
      invSubmit.disabled = false;
      invSpinner.hidden = true;
    }
  });

  function renderInvestigateResult(data, traceId) {
    const badges = el(
      "div",
      { class: "pill-row" },
      confidencePill(data.confidence),
      el("span", {
        class: data.stopped_reason === "completed" ? "pill pill-ok mono" : "pill pill-warn mono",
        text: `${data.stopped_reason} (${data.steps_used} steps)`,
      }),
      el("span", { class: "pill mono", text: `${data.provider}/${data.model}` }),
      traceJumpButton(traceId)
    );

    const traceNodes = [];
    if (data.tool_trace && data.tool_trace.length > 0) {
      const list = el("div", { class: "stack-sm" });
      for (const step of data.tool_trace) {
        const statusPill = el("span", {
          class: step.ok ? "pill pill-ok mono" : "pill pill-err mono",
          text: step.ok ? "OK" : "BLOCKED",
        });
        list.append(
          el(
            "details",
            { class: "trace-step" },
            el(
              "summary",
              {},
              el("span", { class: "pill mono", text: `step ${step.step}` }),
              el("strong", { class: "mono", text: step.tool_name }),
              statusPill,
              el("span", { class: "muted mono", text: `${step.duration_ms} ms` })
            ),
            el(
              "div",
              { class: "trace-step-body" },
              el("span", { class: "muted", text: "Arguments" }),
              el("pre", { class: "code-block", text: JSON.stringify(step.arguments, null, 2) }),
              el("span", { class: "muted", text: "Result preview" }),
              el("pre", { class: "code-block", text: step.result_preview })
            )
          )
        );
      }
      traceNodes.push(el("div", { class: "stack-sm" }, el("h3", { text: "Tool Trace" }), list));
    }

    invResult.replaceChildren(
      el("div", { class: "answer-header" }, badges, makeCopyButton(data.answer)),
      renderMarkdownBox(data.answer),
      renderStringList("Key Points", data.key_points),
      renderStringList("Suggested Next Actions", data.suggested_next_actions),
      ...traceNodes
    );
  }

  // Ask & RAG
  const askForm = document.getElementById("ask-form");
  const askResult = document.getElementById("ask-result");
  const askSpinner = document.getElementById("ask-spinner");
  const askStatus = document.getElementById("ask-status");
  const askSubmit = document.getElementById("ask-submit");

  document.getElementById("ask-question").addEventListener("input", (event) => {
    saveUiState({ askQuestion: event.target.value });
  });
  document.getElementById("ask-context").addEventListener("input", (event) => {
    saveUiState({ askContext: event.target.value });
  });
  document.getElementById("ask-use-rag").addEventListener("change", (event) => {
    saveUiState({ askUseRag: event.target.checked });
  });
  document.getElementById("ask-question").addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      askForm.requestSubmit();
    }
  });

  askForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = document.getElementById("ask-question").value.trim();
    if (!question) return;

    const payload = {
      question,
      project_context: document.getElementById("ask-context").value.trim() || null,
      use_rag: document.getElementById("ask-use-rag").checked,
      top_k: Number(document.getElementById("ask-top-k").value) || 4,
    };

    askSubmit.disabled = true;
    askSpinner.hidden = false;
    askStatus.textContent = "Asking...";
    try {
      const { data, traceId } = await apiFetch("/api/v1/ask", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      askStatus.textContent = "Done";
      saveUiState({ lastAsk: { data, traceId } });
      renderAskResult(data, traceId);
    } catch {
      askStatus.textContent = "Failed";
    } finally {
      askSubmit.disabled = false;
      askSpinner.hidden = true;
    }
  });

  function renderAskResult(data, traceId) {
    const badges = el(
      "div",
      { class: "pill-row" },
      confidencePill(data.confidence),
      el("span", { class: "pill mono", text: `${data.provider}/${data.model}` }),
      traceJumpButton(traceId)
    );

    let citationsNode = null;
    if (data.citations && data.citations.length > 0) {
      const list = el("div", { class: "stack-sm" });
      for (const cite of data.citations) {
        list.append(
          el(
            "div",
            { class: "hit-card" },
            el("span", {
              class: "mono",
              text: `${cite.source_path}:${cite.start_line}-${cite.end_line}`,
            }),
            el("span", { class: "muted mono", text: `cosine ${cite.score.toFixed(4)}` })
          )
        );
      }
      citationsNode = el("div", { class: "stack-sm" }, el("h3", { text: "Citations" }), list);
    }

    askResult.replaceChildren(
      el("div", { class: "answer-header" }, badges, makeCopyButton(data.answer)),
      renderMarkdownBox(data.answer),
      renderStringList("Key Points", data.key_points),
      renderStringList("Suggested Next Actions", data.suggested_next_actions),
      citationsNode
    );
  }

  // Inline Ingest & Semantic Search
  document.getElementById("ingest-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const out = document.getElementById("ingest-result");
    const btn = document.getElementById("ingest-submit");
    btn.disabled = true;
    out.textContent = "Indexing...";
    try {
      const dir = document.getElementById("ingest-dir").value.trim();
      const { data } = await apiFetch("/api/v1/ingest", {
        method: "POST",
        body: JSON.stringify({ directory: dir }),
      });
      out.textContent = `Indexed ${data.files_indexed} files (${data.chunks_indexed} chunks, ${data.skipped_files} skipped).`;
    } catch {
      out.textContent = "Indexing failed.";
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("search-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const container = document.getElementById("search-results");
    const btn = document.getElementById("search-submit");
    btn.disabled = true;
    container.replaceChildren(el("p", { class: "muted", text: "Searching..." }));
    try {
      const query = document.getElementById("search-query").value.trim();
      const topK = Number(document.getElementById("ask-top-k").value) || 4;
      const { data } = await apiFetch("/api/v1/search", {
        method: "POST",
        body: JSON.stringify({ query, top_k: topK }),
      });
      if (!data.results.length) {
        container.replaceChildren(el("p", { class: "muted", text: "No chunks indexed yet." }));
        return;
      }
      container.replaceChildren(
        ...data.results.map((hit) =>
          el(
            "div",
            { class: "hit-card" },
            el(
              "div",
              { class: "pill-row" },
              el("strong", {
                class: "mono",
                text: `${hit.source_path}:${hit.start_line}-${hit.end_line}`,
              }),
              el("span", { class: "pill mono", text: `score ${hit.score.toFixed(4)}` })
            ),
            el("pre", { class: "code-block", text: hit.content.slice(0, 320) })
          )
        )
      );
    } catch {
      container.replaceChildren();
    } finally {
      btn.disabled = false;
    }
  });

  // Traces
  document.getElementById("traces-refresh").addEventListener("click", () => loadTraces());

  async function loadTraces(selectTraceId = null) {
    const kpis = document.getElementById("traces-kpis");
    const counts = document.getElementById("traces-tool-counts");
    const tbody = document.getElementById("traces-tbody");

    try {
      const { data } = await apiFetch("/api/v1/traces?limit=50");
      const totalTools = Object.values(data.tool_call_counts).reduce((a, b) => a + b, 0);
      kpis.replaceChildren(
        renderMetricItem("Total Requests", data.total_requests),
        renderMetricItem("Errors", data.error_count),
        renderMetricItem("Avg Duration", `${data.avg_duration_ms} ms`),
        renderMetricItem("Tool Calls", totalTools)
      );

      counts.replaceChildren(
        ...Object.entries(data.tool_call_counts).map(([name, total]) => {
          const errs = data.tool_error_counts[name] || 0;
          const label = errs > 0 ? `${name}: ${total} (${errs} err)` : `${name}: ${total}`;
          return el("span", { class: errs > 0 ? "pill pill-warn mono" : "pill mono", text: label });
        })
      );

      if (!data.traces.length) {
        tbody.replaceChildren(
          el("tr", {}, el("td", { colspan: "5", class: "muted", text: "No traces recorded yet." }))
        );
        return;
      }

      tbody.replaceChildren(
        ...data.traces.map((t) =>
          el(
            "tr",
            {
              class: "clickable-row",
              onClick: () => loadTraceDetail(t.trace_id),
            },
            el("td", { class: "mono", text: t.trace_id.slice(0, 10) }),
            el("td", { class: "mono", text: t.endpoint }),
            el(
              "td",
              {},
              el("span", {
                class: t.status === "ok" ? "pill pill-ok mono" : "pill pill-err mono",
                text: t.status,
              })
            ),
            el("td", { class: "mono", text: `${t.duration_ms} ms` }),
            el("td", { class: "mono", text: `${t.tool_calls_total} (${t.tool_calls_failed} err)` })
          )
        )
      );

      if (selectTraceId) {
        await loadTraceDetail(selectTraceId);
      }
    } catch {
      // Error banner already displayed
    }
  }

  async function loadTraceDetail(traceId) {
    const detailEl = document.getElementById("trace-detail");
    detailEl.replaceChildren(el("p", { class: "muted", text: "Loading trace..." }));
    try {
      const { data } = await apiFetch(`/api/v1/traces/${encodeURIComponent(traceId)}`);
      const meta = el(
        "div",
        { class: "pill-row" },
        el("span", { class: "pill mono", text: data.trace_id }),
        el("span", { class: "pill mono", text: data.endpoint }),
        el("span", {
          class: data.status === "ok" ? "pill pill-ok mono" : "pill pill-err mono",
          text: `${data.status} · ${data.duration_ms} ms`,
        }),
        data.error_code
          ? el("span", { class: "pill pill-err mono", text: data.error_code })
          : null
      );

      const spansList = el("div", { class: "stack-sm" });
      if (!data.spans.length) {
        spansList.append(el("p", { class: "muted", text: "No inner spans recorded for this request." }));
      } else {
        for (const span of data.spans) {
          spansList.append(
            el(
              "div",
              { class: "hit-card" },
              el(
                "div",
                { class: "pill-row" },
                el("span", { class: "pill mono", text: span.kind }),
                el("strong", { class: "mono", text: span.name }),
                el("span", {
                  class: span.ok ? "pill pill-ok mono" : "pill pill-err mono",
                  text: span.ok ? "ok" : "error",
                }),
                el("span", { class: "muted mono", text: `${span.duration_ms} ms` })
              ),
              span.detail ? el("span", { class: "muted mono", text: span.detail }) : null
            )
          );
        }
      }

      detailEl.replaceChildren(meta, spansList);
    } catch {
      detailEl.replaceChildren(el("p", { class: "muted", text: "Unable to load trace." }));
    }
  }

  // Evaluations
  const evalForm = document.getElementById("eval-form");
  const evalSubmit = document.getElementById("eval-submit");
  const evalSpinner = document.getElementById("eval-spinner");

  evalForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const mode = document.getElementById("eval-mode").value;
    evalSubmit.disabled = true;
    evalSpinner.hidden = false;
    try {
      const { data } = await apiFetch("/api/v1/evals/run", {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      renderEvalReport(data);
    } catch {
      // Error banner already displayed
    } finally {
      evalSubmit.disabled = false;
      evalSpinner.hidden = true;
    }
  });

  function renderEvalReport(report) {
    const kpis = document.getElementById("eval-kpis");
    const tables = document.getElementById("eval-tables");
    const catBody = document.getElementById("eval-cat-tbody");
    const casesBody = document.getElementById("eval-cases-tbody");

    kpis.replaceChildren(
      renderMetricItem("Pass Rate", `${(report.pass_rate * 100).toFixed(1)}%`),
      renderMetricItem("Passed / Total", `${report.passed_cases} / ${report.total_cases}`),
      renderMetricItem("Duration", `${report.duration_ms.toFixed(1)} ms`),
      renderMetricItem("Mode", report.mode)
    );

    const catRows = [];
    for (const [category, metrics] of Object.entries(report.category_metrics)) {
      for (const [metricName, value] of Object.entries(metrics)) {
        catRows.push(
          el(
            "tr",
            {},
            el("td", { class: "mono", text: category }),
            el("td", { class: "mono", text: metricName }),
            el("td", { class: "mono", text: value.toFixed(4) })
          )
        );
      }
    }
    catBody.replaceChildren(...catRows);

    casesBody.replaceChildren(
      ...report.results.map((item) => {
        const metricsText = Object.entries(item.metrics)
          .map(([k, v]) => `${k}=${v.toFixed(2)}`)
          .join(", ");
        const notesText = item.reasons.length ? item.reasons.join("; ") : "ok";
        return el(
          "tr",
          {},
          el("td", { class: "mono", text: item.case_id }),
          el("td", { class: "mono", text: item.category }),
          el(
            "td",
            {},
            el("span", {
              class: item.passed ? "pill pill-ok mono" : "pill pill-err mono",
              text: item.passed ? "PASS" : "FAIL",
            })
          ),
          el("td", { class: "mono", text: metricsText }),
          el("td", { text: notesText })
        );
      })
    );

    tables.hidden = false;
  }

  // Settings Modal
  const settingsDialog = document.getElementById("settings-dialog");
  const settingsForm = document.getElementById("settings-form");
  const setProvider = document.getElementById("set-provider");
  const setModel = document.getElementById("set-model");
  const setBaseUrl = document.getElementById("set-base-url");
  const setApiKey = document.getElementById("set-api-key");
  const setKeyHint = document.getElementById("set-key-hint");
  const setClearKey = document.getElementById("set-clear-key");
  const setPersistEnv = document.getElementById("set-persist-env");
  const setMaxSteps = document.getElementById("set-max-steps");
  const settingsStatus = document.getElementById("settings-status");
  const settingsSaveBtn = document.getElementById("settings-save-btn");

  async function openSettingsModal() {
    settingsStatus.textContent = "";
    setApiKey.value = "";
    setClearKey.checked = false;
    try {
      const { data } = await apiFetch("/api/v1/settings");
      setProvider.value = data.llm_provider;
      setModel.value = data.llm_model;
      setBaseUrl.value = data.llm_base_url || "";
      setMaxSteps.value = String(data.agent_max_steps);
      setKeyHint.textContent = data.has_api_key
        ? `Current key: ${data.api_key_masked}`
        : "No API key currently configured.";
    } catch {
      setKeyHint.textContent = "Unable to load current settings.";
    }
    settingsDialog.showModal();
  }

  document.getElementById("open-settings-btn").addEventListener("click", openSettingsModal);
  document.getElementById("ov-open-settings").addEventListener("click", openSettingsModal);
  document.getElementById("settings-close-btn").addEventListener("click", () => settingsDialog.close());

  const PROVIDER_PRESETS = {
    gemini: { provider: "gemini", model: "gemini-3.5-flash-lite", baseUrl: "" },
    openai: { provider: "openai", model: "gpt-4o-mini", baseUrl: "" },
    ollama: {
      provider: "openai-compatible",
      model: "qwen2.5-coder:7b",
      baseUrl: "http://localhost:11434/v1",
    },
  };

  for (const presetBtn of document.querySelectorAll(".preset-btn")) {
    presetBtn.addEventListener("click", () => {
      const preset = PROVIDER_PRESETS[presetBtn.dataset.preset];
      if (!preset) return;
      setProvider.value = preset.provider;
      setModel.value = preset.model;
      setBaseUrl.value = preset.baseUrl;
      settingsStatus.textContent = `Preset applied (${preset.model})`;
    });
  }

  attachBackdropCloseFallback(settingsDialog);

  settingsForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    settingsSaveBtn.disabled = true;
    settingsStatus.textContent = "Saving...";
    try {
      const payload = {
        llm_provider: setProvider.value,
        llm_model: setModel.value.trim(),
        llm_base_url: setBaseUrl.value.trim() || null,
        agent_max_steps: Number(setMaxSteps.value) || 5,
        clear_api_key: setClearKey.checked,
        persist_to_env: setPersistEnv.checked,
      };
      if (setApiKey.value.trim()) {
        payload.llm_api_key = setApiKey.value.trim();
      }
      await apiFetch("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      setApiKey.value = "";
      settingsDialog.close();
      await Promise.all([loadHealth(), loadOverview()]);
    } catch {
      settingsStatus.textContent = "Save failed";
    } finally {
      settingsSaveBtn.disabled = false;
    }
  });

  // Restore saved browser session state
  function restoreSessionState() {
    if (typeof uiState.invQuestion === "string") {
      document.getElementById("inv-question").value = uiState.invQuestion;
    }
    if (typeof uiState.invConversationId === "string" && uiState.invConversationId) {
      invConvInput.value = uiState.invConversationId;
      updateConvBadge(uiState.invConversationId);
    }
    if (typeof uiState.invMaxSteps === "string") {
      document.getElementById("inv-max-steps").value = uiState.invMaxSteps;
    }
    if (uiState.lastInvestigate && uiState.lastInvestigate.data) {
      renderInvestigateResult(uiState.lastInvestigate.data, uiState.lastInvestigate.traceId || "");
    }
    if (typeof uiState.askQuestion === "string") {
      document.getElementById("ask-question").value = uiState.askQuestion;
    }
    if (typeof uiState.askContext === "string") {
      document.getElementById("ask-context").value = uiState.askContext;
    }
    if (typeof uiState.askUseRag === "boolean") {
      document.getElementById("ask-use-rag").checked = uiState.askUseRag;
    }
    if (uiState.lastAsk && uiState.lastAsk.data) {
      renderAskResult(uiState.lastAsk.data, uiState.lastAsk.traceId || "");
    }
    if (typeof uiState.activeTabId === "string") {
      const savedTab = document.getElementById(uiState.activeTabId);
      if (savedTab && savedTab.getAttribute("role") === "tab") {
        activateTab(savedTab, { focus: false });
      }
    }
  }

  syncToolsSummary();
  restoreSessionState();
  Promise.all([loadHealth(), loadWorkspaces(), loadOverview()]);
})();
