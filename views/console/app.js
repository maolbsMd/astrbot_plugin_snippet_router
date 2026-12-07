(function initSnippetRouterConsole() {
  "use strict";

  const bridge = window.AstrBotPluginView;
  const $ = (id) => document.getElementById(id);

  const state = {
    serverConfig: null,
    draftConfig: null,
    activeProfileId: null,
    serverDirty: false,
    profiles: [],
    options: { providers: [], personas: [], tools: [] },
    runtime: { backend: "jev", agent_count: 0, breaker_open: false, cache_sessions: 0 },
    activeTab: "agents",
    agentQuery: "",
    editingAgentIndex: null,
    drawerDraft: null,
    drawerToolQuery: "",
    saving: false,
  };

  function deepClone(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function escapeText(value) {
    return value === null || value === undefined ? "" : String(value);
  }

  function showToast(message, kind = "ok") {
    const stack = $("toastStack");
    const toast = document.createElement("div");
    toast.className = `toast ${kind}`;
    toast.textContent = escapeText(message);
    stack.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 180ms cubic-bezier(0.23, 1, 0.32, 1)";
      setTimeout(() => toast.remove(), 200);
    }, 3200);
  }

  function syncThemeFromContext(ctx) {
    if (!ctx || typeof ctx !== "object") return;
    if (typeof ctx.isDark === "boolean") {
      document.documentElement.setAttribute("data-theme", ctx.isDark ? "dark" : "light");
    }
  }

  function formatTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function hasLocalEdits() {
    if (!state.serverConfig || !state.draftConfig) return false;
    return JSON.stringify(state.serverConfig) !== JSON.stringify(state.draftConfig);
  }

  function updateRangeFill(input) {
    if (!input) return;
    const min = Number(input.min || 0);
    const max = Number(input.max || 100);
    const val = Number(input.value || 0);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    input.style.setProperty("--range-pct", `${Math.min(100, Math.max(0, pct))}%`);
  }

  function bindStateFromServer(payload) {
    state.serverConfig = deepClone(payload.config || {});
    state.draftConfig = deepClone(payload.config || {});
    state.activeProfileId = payload.active_profile_id || null;
    state.serverDirty = Boolean(payload.dirty);
    state.profiles = Array.isArray(payload.profiles) ? payload.profiles : [];
    state.options = payload.options || { providers: [], personas: [], tools: [] };
    state.runtime = payload.runtime || { backend: "jev", agent_count: 0, breaker_open: false, cache_sessions: 0 };
    renderAll();
  }

  async function refreshState(silent = false) {
    try {
      const data = await bridge.apiGet("state");
      bindStateFromServer(data);
      if (!silent) showToast("已同步最新配置与模型列表");
    } catch (err) {
      showToast(`加载失败: ${err.message || err}`, "error");
    }
  }

  async function saveLiveConfig() {
    if (state.saving || !state.draftConfig) return;
    state.saving = true;
    const btn = $("btnSaveApply");
    btn.disabled = true;
    try {
      const syncActive = Boolean(state.activeProfileId && $("chkSyncActiveProfile").checked);
      const data = await bridge.apiPost("config/save", {
        config: state.draftConfig,
        sync_active_profile: syncActive,
      });
      bindStateFromServer(data);
      showToast(syncActive ? "已保存并同步更新当前方案" : "配置已保存并热重载生效");
    } catch (err) {
      showToast(`保存失败: ${err.message || err}`, "error");
    } finally {
      state.saving = false;
      btn.disabled = false;
    }
  }

  function renderHeader() {
    const active = state.profiles.find((p) => p.id === state.activeProfileId) || null;
    const profileBadge = $("activeProfileBadge");
    if (active) {
      profileBadge.textContent = `方案: ${active.name}`;
      profileBadge.className = "chip chip-accent";
    } else {
      profileBadge.textContent = "未绑定方案";
      profileBadge.className = "chip chip-muted";
    }

    const dirty = hasLocalEdits() || state.serverDirty;
    const dirtyBadge = $("dirtyBadge");
    if (hasLocalEdits()) {
      dirtyBadge.textContent = "有未保存更改";
      dirtyBadge.classList.remove("hidden");
    } else if (state.serverDirty) {
      dirtyBadge.textContent = "相对方案已改动";
      dirtyBadge.classList.remove("hidden");
    } else {
      dirtyBadge.classList.add("hidden");
    }

    const syncLabel = $("syncProfileLabel");
    syncLabel.classList.toggle("hidden", !state.activeProfileId);

    const rt = state.runtime || {};
    const backendLabel = (state.draftConfig?.decision_backend || rt.backend) === "gemini"
      ? "Gemini Decision 1"
      : "TypeSafe Jev";
    const routeCount = Array.isArray(state.draftConfig?.agents) ? state.draftConfig.agents.length : 0;
    const breakerText = rt.breaker_open ? "熔断保护中" : "路由正常";
    $("runtimeSubtitle").textContent = `${backendLabel} · ${routeCount} 条路由 · ${breakerText} · 活跃会话缓存 ${rt.cache_sessions ?? 0}`;
    $("tabAgentsCount").textContent = String(routeCount);
  }

  function renderProfiles() {
    const list = $("profileList");
    list.innerHTML = "";
    if (!state.profiles.length) {
      const empty = document.createElement("div");
      empty.className = "profile-empty";
      empty.textContent = "还没有保存的配置方案。点右上角「新建」或「存为方案」，即可把当前路由与参数存档。";
      list.appendChild(empty);
      return;
    }

    const localDirty = hasLocalEdits();
    state.profiles.forEach((prof) => {
      const isActive = prof.id === state.activeProfileId;
      const card = document.createElement("div");
      card.className = `profile-card${isActive ? " active" : ""}`;

      const head = document.createElement("div");
      head.className = "profile-card-head";
      const nameEl = document.createElement("div");
      nameEl.className = "profile-name";
      nameEl.textContent = prof.name;
      nameEl.title = prof.name;
      head.appendChild(nameEl);

      if (isActive) {
        const badge = document.createElement("span");
        badge.className = "chip chip-ok";
        badge.textContent = "当前";
        head.appendChild(badge);
      }
      card.appendChild(head);

      if (prof.description) {
        const descEl = document.createElement("p");
        descEl.className = "profile-desc";
        descEl.textContent = prof.description;
        card.appendChild(descEl);
      }

      const meta = document.createElement("div");
      meta.className = "profile-meta";
      const leftMeta = document.createElement("span");
      leftMeta.textContent = `${prof.decision_backend === "gemini" ? "Gemini" : "Jev"} · ${prof.agent_count} 路由`;
      const rightMeta = document.createElement("span");
      rightMeta.textContent = formatTime(prof.updated_at);
      meta.append(leftMeta, rightMeta);
      card.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "profile-card-actions";

      const primaryBtn = document.createElement("button");
      primaryBtn.type = "button";
      if (isActive && (localDirty || state.serverDirty)) {
        primaryBtn.className = "btn btn-primary btn-sm";
        primaryBtn.textContent = "覆盖保存";
        primaryBtn.addEventListener("click", () => overwriteProfile(prof));
      } else {
        primaryBtn.className = isActive ? "btn btn-ghost btn-sm" : "btn btn-secondary btn-sm";
        primaryBtn.textContent = isActive ? "已启用" : "切换应用";
        primaryBtn.disabled = isActive && !localDirty;
        primaryBtn.addEventListener("click", () => requestApplyProfile(prof));
      }
      actions.appendChild(primaryBtn);

      const opGroup = document.createElement("div");
      opGroup.className = "profile-btn-group";

      opGroup.appendChild(makeMiniBtn("复制", () => duplicateProfile(prof)));
      opGroup.appendChild(makeMiniBtn("重命名", () => openRenameModal(prof)));
      opGroup.appendChild(makeMiniBtn("导出", () => openExportModal(prof.id)));
      opGroup.appendChild(makeMiniBtn("删除", () => openDeleteConfirm(prof), true));

      actions.appendChild(opGroup);
      card.appendChild(actions);
      list.appendChild(card);
    });
  }

  function makeMiniBtn(label, onClick, isDanger = false) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `btn btn-ghost btn-sm${isDanger ? " danger" : ""}`;
    if (isDanger) btn.style.color = "var(--danger)";
    btn.textContent = label;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick();
    });
    return btn;
  }

  function describeToolsSummary(agent) {
    const mode = agent.tool_filter_mode === "blacklist" ? "blacklist" : "whitelist";
    const tools = Array.isArray(agent.tools) ? agent.tools : [];
    const hasWildcard = tools.includes("*");
    if (mode === "whitelist") {
      if (hasWildcard) return "工具: 全部放行";
      return tools.length ? `白名单: ${tools.length} 个` : "工具: 全部禁用";
    }
    if (hasWildcard) return "黑名单: 禁用全部";
    return tools.length ? `黑名单排除: ${tools.length} 个` : "黑名单: 全部放行";
  }

  function renderAgents() {
    const container = $("agentList");
    container.innerHTML = "";
    const agents = Array.isArray(state.draftConfig?.agents) ? state.draftConfig.agents : [];
    const q = state.agentQuery.trim().toLowerCase();

    const indexed = agents
      .map((agent, index) => ({ agent, index }))
      .filter(({ agent }) => {
        if (!q) return true;
        return [agent.name, agent.desc, agent.provider_id, agent.persona_id]
          .some((field) => escapeText(field).toLowerCase().includes(q));
      });

    if (!indexed.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = agents.length
        ? "没有匹配的路由规则，换个关键词试试。"
        : "还没有配置任何子代理路由。点击右上角「新增路由」添加第一条吧。";
      container.appendChild(empty);
      return;
    }

    indexed.forEach(({ agent, index }) => {
      const card = document.createElement("div");
      card.className = "agent-card";
      card.addEventListener("click", () => openAgentDrawer(index));

      const top = document.createElement("div");
      top.className = "agent-card-top";

      const idEl = document.createElement("span");
      idEl.className = "agent-id";
      idEl.textContent = agent.name || "(未命名路由)";
      top.appendChild(idEl);

      const ops = document.createElement("div");
      ops.className = "agent-card-ops";

      const upBtn = makeIconBtn("上移", "M18 15l-6-6-6 6", () => moveAgent(index, -1));
      upBtn.disabled = index === 0;
      const downBtn = makeIconBtn("下移", "M6 9l6 6 6-6", () => moveAgent(index, 1));
      downBtn.disabled = index === agents.length - 1;
      const dupBtn = makeMiniBtn("复制", () => duplicateAgent(index));
      const delBtn = makeIconBtn("删除", "M3 6h18 M8 6V4h8v2 M19 6l-1 14H6L5 6", () => deleteAgent(index), true);

      ops.append(upBtn, downBtn, dupBtn, delBtn);
      top.appendChild(ops);
      card.appendChild(top);

      const desc = document.createElement("p");
      desc.className = "agent-desc";
      desc.textContent = agent.desc || "暂无意图描述（点击卡片补充，描述越互斥路由越准）";
      card.appendChild(desc);

      const tags = document.createElement("div");
      tags.className = "agent-tags";

      const provChip = document.createElement("span");
      provChip.className = agent.provider_id ? "chip chip-accent" : "chip chip-muted";
      provChip.textContent = agent.provider_id ? `模型: ${agent.provider_id}` : "模型: 沿用默认";
      tags.appendChild(provChip);

      if (agent.persona_id) {
        const perChip = document.createElement("span");
        perChip.className = agent.replace_global_persona ? "chip chip-warn" : "chip chip-muted";
        perChip.textContent = `${agent.replace_global_persona ? "替换" : "追加"}: ${agent.persona_id}`;
        tags.appendChild(perChip);
      } else if (agent.system_prompt) {
        const snpChip = document.createElement("span");
        snpChip.className = "chip chip-muted";
        snpChip.textContent = "附带追加指令";
        tags.appendChild(snpChip);
      }

      const toolChip = document.createElement("span");
      toolChip.className = "chip chip-muted";
      toolChip.textContent = describeToolsSummary(agent);
      tags.appendChild(toolChip);

      card.appendChild(tags);
      container.appendChild(card);
    });
  }

  function makeIconBtn(title, pathD, onClick, danger = false) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `btn-icon${danger ? " danger" : ""}`;
    btn.title = title;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.75");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    pathD.split(" M").forEach((seg, i) => {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", i === 0 ? seg : `M${seg}`);
      svg.appendChild(p);
    });
    btn.appendChild(svg);
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick();
    });
    return btn;
  }

  function renderBackend() {
    const cfg = state.draftConfig;
    if (!cfg) return;
    const backend = cfg.decision_backend === "gemini" ? "gemini" : "jev";
    document.querySelectorAll("[data-backend]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.backend === backend);
    });
    $("geminiFields").classList.toggle("hidden", backend !== "gemini");
    $("jevFields").classList.toggle("hidden", backend !== "jev");

    $("inpGeminiKey").value = cfg.gemini_api_key || "";
    $("inpGeminiModel").value = cfg.gemini_model || "gemini-decision-1";
    $("inpGeminiUrl").value = cfg.gemini_api_url || "";
    $("chkGeminiMultimodal").checked = Boolean(cfg.gemini_multimodal);
    $("rngMediaMaxMb").value = String(cfg.media_max_mb ?? 10);
    $("valMediaMaxMb").textContent = `${Number(cfg.media_max_mb ?? 10).toFixed(1)} MB`;
    updateRangeFill($("rngMediaMaxMb"));

    $("inpTypesafeKey").value = cfg.typesafe_api_key || "";
    $("inpJevModel").value = cfg.jev_model || "jev-latest";
    $("inpJevUrl").value = cfg.api_url || "";

    $("rngMinConfidence").value = String(cfg.min_confidence ?? 0.55);
    $("valMinConfidence").textContent = Number(cfg.min_confidence ?? 0.55).toFixed(2);
    updateRangeFill($("rngMinConfidence"));

    $("rngTimeout").value = String(cfg.jev_timeout ?? 3.0);
    $("valTimeout").textContent = `${Number(cfg.jev_timeout ?? 3.0).toFixed(1)} s`;
    updateRangeFill($("rngTimeout"));

    $("rngMaxConcurrency").value = String(cfg.max_concurrency ?? 4);
    $("valMaxConcurrency").textContent = String(cfg.max_concurrency ?? 4);
    updateRangeFill($("rngMaxConcurrency"));

    $("inpHistoryRounds").value = String(cfg.history_rounds ?? 2);
    $("chkSkipCommands").checked = Boolean(cfg.skip_commands);
    $("chkOnlyWakeInGroup").checked = Boolean(cfg.only_wake_in_group);
    $("chkShareContext").checked = Boolean(cfg.share_context_with_jev);
    $("chkAllowHttp").checked = Boolean(cfg.allow_insecure_http);
  }

  function populateProviderSelect(selectEl, currentValue, emptyLabel) {
    selectEl.innerHTML = "";
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = emptyLabel;
    selectEl.appendChild(emptyOpt);

    const seen = new Set([""]);
    (state.options.providers || []).forEach((item) => {
      if (!item.id || seen.has(item.id)) return;
      seen.add(item.id);
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.model ? `${item.id} (${item.model})` : item.id;
      selectEl.appendChild(opt);
    });

    const cur = escapeText(currentValue).trim();
    if (cur && !seen.has(cur)) {
      const opt = document.createElement("option");
      opt.value = cur;
      opt.textContent = `${cur} (已配置/未在列表)`;
      selectEl.appendChild(opt);
    }
    selectEl.value = cur;
  }

  function renderCacheAndPolicies() {
    const cfg = state.draftConfig;
    if (!cfg) return;
    $("inpDefaultCacheTtl").value = String(cfg.default_cache_ttl_sec ?? 300);
    $("rngRecentWindow").value = String(cfg.recent_route_window ?? 4);
    $("valRecentWindow").textContent = `${cfg.recent_route_window ?? 4} 轮`;
    updateRangeFill($("rngRecentWindow"));

    const ttlContainer = $("ttlOverrideList");
    ttlContainer.innerHTML = "";
    const ttlRows = Array.isArray(cfg.provider_cache_ttl) ? cfg.provider_cache_ttl : [];
    if (!ttlRows.length) {
      const hint = document.createElement("p");
      hint.className = "field-hint";
      hint.textContent = "暂无单独覆写；全部模型将使用上方默认缓存寿命。";
      ttlContainer.appendChild(hint);
    } else {
      ttlRows.forEach((row, idx) => {
        const div = document.createElement("div");
        div.className = "kv-row";

        const sel = document.createElement("select");
        populateProviderSelect(sel, row.provider_id || "", "选择要覆写的 Provider...");
        sel.addEventListener("change", () => {
          cfg.provider_cache_ttl[idx].provider_id = sel.value;
          renderHeader();
        });

        const ttlInp = document.createElement("input");
        ttlInp.type = "number";
        ttlInp.min = "0";
        ttlInp.max = "86400";
        ttlInp.step = "60";
        ttlInp.value = String(row.ttl_sec ?? 14400);
        ttlInp.addEventListener("input", () => {
          cfg.provider_cache_ttl[idx].ttl_sec = Number(ttlInp.value || 0);
          renderHeader();
        });

        const del = makeIconBtn("移除", "M18 6L6 18 M6 6l12 12", () => {
          cfg.provider_cache_ttl.splice(idx, 1);
          renderCacheAndPolicies();
          renderHeader();
        }, true);

        div.append(sel, ttlInp, del);
        ttlContainer.appendChild(div);
      });
    }

    const polContainer = $("policyList");
    polContainer.innerHTML = "";
    const policies = Array.isArray(cfg.custom_policies) ? cfg.custom_policies : [];
    if (!policies.length) {
      const hint = document.createElement("p");
      hint.className = "field-hint";
      hint.textContent = "暂无自定义策略。可在连续追问或跨话题切换时添加路由权衡规则。";
      polContainer.appendChild(hint);
    } else {
      policies.forEach((text, idx) => {
        const row = document.createElement("div");
        row.className = "policy-row";

        const num = document.createElement("div");
        num.className = "policy-index";
        num.textContent = `${idx + 1}.`;

        const ta = document.createElement("textarea");
        ta.rows = 2;
        ta.value = text;
        ta.placeholder = "例如：若最近两轮在同一路由且 cache_alive=true，短追问优先沿用原路由";
        ta.addEventListener("input", () => {
          cfg.custom_policies[idx] = ta.value;
          renderHeader();
        });

        const ops = document.createElement("div");
        ops.className = "policy-ops";
        const up = makeIconBtn("上移", "M18 15l-6-6-6 6", () => {
          if (idx === 0) return;
          [policies[idx - 1], policies[idx]] = [policies[idx], policies[idx - 1]];
          renderCacheAndPolicies();
          renderHeader();
        });
        up.disabled = idx === 0;
        const down = makeIconBtn("下移", "M6 9l6 6 6-6", () => {
          if (idx >= policies.length - 1) return;
          [policies[idx + 1], policies[idx]] = [policies[idx], policies[idx + 1]];
          renderCacheAndPolicies();
          renderHeader();
        });
        down.disabled = idx === policies.length - 1;
        const del = makeIconBtn("删除", "M3 6h18 M8 6V4h8v2 M19 6l-1 14H6L5 6", () => {
          policies.splice(idx, 1);
          renderCacheAndPolicies();
          renderHeader();
        }, true);

        ops.append(up, down, del);
        row.append(num, ta, ops);
        polContainer.appendChild(row);
      });
    }
  }

  function renderAll() {
    renderHeader();
    renderProfiles();
    renderAgents();
    renderBackend();
    renderCacheAndPolicies();
  }

  function moveAgent(index, delta) {
    const agents = state.draftConfig?.agents;
    if (!Array.isArray(agents)) return;
    const next = index + delta;
    if (next < 0 || next >= agents.length) return;
    [agents[index], agents[next]] = [agents[next], agents[index]];
    renderAll();
  }

  function duplicateAgent(index) {
    const agents = state.draftConfig?.agents;
    if (!Array.isArray(agents) || !agents[index]) return;
    const copy = deepClone(agents[index]);
    const existing = new Set(agents.map((a) => a.name));
    let candidate = `${copy.name}_copy`;
    let n = 2;
    while (existing.has(candidate)) {
      candidate = `${copy.name}_copy_${n}`;
      n += 1;
    }
    copy.name = candidate;
    agents.splice(index + 1, 0, copy);
    renderAll();
  }

  function deleteAgent(index) {
    const agents = state.draftConfig?.agents;
    if (!Array.isArray(agents) || !agents[index]) return;
    const targetName = agents[index].name || "(未命名)";
    openConfirmModal("删除路由代理", `确定移除路由「${targetName}」吗？（保存后生效）`, () => {
      agents.splice(index, 1);
      renderAll();
    });
  }

  function openAgentDrawer(index) {
    const agents = state.draftConfig?.agents || [];
    state.editingAgentIndex = index;
    state.drawerDraft = index === null
      ? {
          __template_key: "agent",
          name: "",
          desc: "",
          persona_id: "",
          replace_global_persona: false,
          provider_id: "",
          fallback_provider_ids: [],
          system_prompt: "",
          tool_filter_mode: "whitelist",
          tools: ["*"],
        }
      : deepClone(agents[index]);
    state.drawerToolQuery = "";
    $("drvToolSearch").value = "";
    $("drawerTitle").textContent = index === null ? "新增路由代理" : `编辑路由 · ${state.drawerDraft.name}`;
    populateDrawerFields();
    $("drawerBackdrop").classList.remove("hidden");
    $("agentDrawer").classList.remove("hidden");
    $("drvName").focus();
  }

  function closeAgentDrawer() {
    $("drawerBackdrop").classList.add("hidden");
    $("agentDrawer").classList.add("hidden");
    state.editingAgentIndex = null;
    state.drawerDraft = null;
  }

  function populateDrawerFields() {
    const d = state.drawerDraft;
    if (!d) return;

    $("drvName").value = d.name || "";
    $("drvDesc").value = d.desc || "";
    $("drvSystemPrompt").value = d.system_prompt || "";
    $("drvReplacePersona").checked = Boolean(d.replace_global_persona);
    $("drvReplaceWarn").classList.toggle("hidden", !d.replace_global_persona);

    populateProviderSelect($("drvProvider"), d.provider_id || "", "沿用当前会话默认模型");

    const perSel = $("drvPersona");
    perSel.innerHTML = "";
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = "沿用会话人设（不额外注入分片）";
    perSel.appendChild(emptyOpt);

    const seenPersonas = new Set([""]);
    (state.options.personas || []).forEach((p) => {
      if (!p.id || seenPersonas.has(p.id)) return;
      seenPersonas.add(p.id);
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name || p.id;
      perSel.appendChild(opt);
    });
    const curPid = escapeText(d.persona_id).trim();
    if (curPid && !seenPersonas.has(curPid)) {
      const opt = document.createElement("option");
      opt.value = curPid;
      opt.textContent = `${curPid} (已配置/未在列表)`;
      perSel.appendChild(opt);
    }
    perSel.value = curPid;
    updatePersonaPreview();

    renderDrawerFallbacks();
    renderDrawerToolControls();
  }

  function updatePersonaPreview() {
    const pid = $("drvPersona").value;
    const match = (state.options.personas || []).find((p) => p.id === pid);
    $("drvPersonaPreview").textContent = match?.preview
      ? `摘要: ${match.preview}`
      : pid ? "未加载到该人设摘要" : "与当前全局人设同名时将自动去重跳过";
  }

  function renderDrawerFallbacks() {
    const d = state.drawerDraft;
    const container = $("drvFallbacks");
    container.innerHTML = "";
    const selected = Array.isArray(d.fallback_provider_ids) ? d.fallback_provider_ids : [];
    const selectedSet = new Set(selected);

    const allIds = [];
    const seen = new Set();
    (state.options.providers || []).forEach((p) => {
      if (p.id && !seen.has(p.id)) {
        seen.add(p.id);
        allIds.push({ id: p.id, label: p.model ? `${p.id} (${p.model})` : p.id });
      }
    });
    selected.forEach((id) => {
      if (id && !seen.has(id)) {
        seen.add(id);
        allIds.push({ id, label: `${id} (已配置)` });
      }
    });

    if (!allIds.length) {
      const empty = document.createElement("span");
      empty.className = "field-hint";
      empty.textContent = "AstrBot 尚未加载可用模型 Provider";
      container.appendChild(empty);
      return;
    }

    allIds.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pick-chip${selectedSet.has(item.id) ? " selected" : ""}`;
      btn.textContent = item.label;
      btn.addEventListener("click", () => {
        const list = d.fallback_provider_ids || [];
        const idx = list.indexOf(item.id);
        if (idx === -1) list.push(item.id);
        else list.splice(idx, 1);
        d.fallback_provider_ids = list;
        renderDrawerFallbacks();
      });
      container.appendChild(btn);
    });
  }

  function renderDrawerToolControls() {
    const d = state.drawerDraft;
    const mode = d.tool_filter_mode === "blacklist" ? "blacklist" : "whitelist";
    document.querySelectorAll("[data-tool-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.toolMode === mode);
    });
    $("drvToolHint").textContent = mode === "whitelist"
      ? "白名单：只放行所选工具；选 * 为全部放行，全部不选则禁用全部工具"
      : "黑名单：排除所选工具并放行其余工具；不选为全部放行，选 * 则禁用全部工具";

    const picker = $("drvToolsPicker");
    picker.innerHTML = "";
    const selected = Array.isArray(d.tools) ? d.tools : [];
    const selectedSet = new Set(selected);
    const q = state.drawerToolQuery.trim().toLowerCase();

    const catalog = Array.isArray(state.options.tools) ? [...state.options.tools] : [];
    const known = new Set(catalog.map((t) => t.name));
    selected.forEach((name) => {
      if (name && !known.has(name)) {
        known.add(name);
        catalog.push({ name, label: `${name} (已配置)` });
      }
    });

    const filtered = catalog.filter((item) => {
      if (!q) return true;
      return item.name.toLowerCase().includes(q) || (item.label || "").toLowerCase().includes(q);
    });

    if (!filtered.length) {
      const hint = document.createElement("span");
      hint.className = "field-hint";
      hint.textContent = "没有匹配的工具";
      picker.appendChild(hint);
      return;
    }

    filtered.forEach((item) => {
      const isWild = item.name === "*";
      const isSel = selectedSet.has(item.name);
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `pick-chip${isWild ? " wildcard" : ""}${isSel ? " selected" : ""}`;
      chip.textContent = item.label || item.name;
      chip.addEventListener("click", () => {
        let next = [...(d.tools || [])];
        if (isWild) {
          next = isSel ? [] : ["*"];
        } else {
          next = next.filter((x) => x !== "*");
          const pos = next.indexOf(item.name);
          if (pos === -1) next.push(item.name);
          else next.splice(pos, 1);
        }
        d.tools = next;
        renderDrawerToolControls();
      });
      picker.appendChild(chip);
    });
  }

  function commitAgentDrawer() {
    const d = state.drawerDraft;
    if (!d) return;
    const name = $("drvName").value.trim();
    if (!name) {
      showToast("代理唯一标识 (name) 不能为空", "warn");
      $("drvName").focus();
      return;
    }
    const agents = state.draftConfig.agents || [];
    const duplicateIdx = agents.findIndex((a, idx) => a.name === name && idx !== state.editingAgentIndex);
    if (duplicateIdx !== -1) {
      showToast(`代理唯一标识 "${name}" 已存在，请换一个名称`, "warn");
      $("drvName").focus();
      return;
    }

    const updated = {
      __template_key: "agent",
      name,
      desc: $("drvDesc").value.trim(),
      persona_id: $("drvPersona").value.trim(),
      replace_global_persona: $("drvReplacePersona").checked,
      provider_id: $("drvProvider").value.trim(),
      fallback_provider_ids: [...(d.fallback_provider_ids || [])],
      system_prompt: $("drvSystemPrompt").value.trim(),
      tool_filter_mode: d.tool_filter_mode === "blacklist" ? "blacklist" : "whitelist",
      tools: [...(d.tools || [])],
    };

    if (state.editingAgentIndex === null) {
      agents.push(updated);
    } else {
      agents[state.editingAgentIndex] = updated;
    }
    state.draftConfig.agents = agents;
    closeAgentDrawer();
    renderAll();
    showToast(`已更新路由 "${name}"（别忘了点右上角「保存并生效」）`);
  }

  /* In-DOM Modal Helpers (No alert/confirm/prompt inside sandboxed iframe) */
  function openModal(title, bodyBuilder, footerButtons) {
    $("modalTitle").textContent = title;
    const body = $("modalBody");
    const footer = $("modalFooter");
    body.innerHTML = "";
    footer.innerHTML = "";
    bodyBuilder(body);
    footerButtons.forEach((btnSpec) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `btn ${btnSpec.className || "btn-secondary"}`;
      btn.textContent = btnSpec.label;
      btn.addEventListener("click", () => btnSpec.onClick(btn));
      footer.appendChild(btn);
    });
    $("modalBackdrop").classList.remove("hidden");
    $("modalDialog").classList.remove("hidden");
  }

  function closeModal() {
    $("modalBackdrop").classList.add("hidden");
    $("modalDialog").classList.add("hidden");
  }

  function openConfirmModal(title, message, onConfirm, confirmLabel = "确认", danger = true) {
    openModal(
      title,
      (body) => {
        const p = document.createElement("p");
        p.style.margin = "0";
        p.style.color = "var(--text-secondary)";
        p.textContent = message;
        body.appendChild(p);
      },
      [
        { label: "取消", className: "btn-ghost", onClick: closeModal },
        {
          label: confirmLabel,
          className: danger ? "btn-danger" : "btn-primary",
          onClick: async () => {
            closeModal();
            await onConfirm();
          },
        },
      ],
    );
  }

  function openSaveProfileModal() {
    const active = state.profiles.find((p) => p.id === state.activeProfileId) || null;
    let nameInput;
    let descInput;
    let secInput;
    let overwriteCheck;

    openModal(
      "保存配置方案",
      (body) => {
        const wrap = document.createElement("div");
        wrap.className = "modal-stack";

        if (active) {
          const owLabel = document.createElement("label");
          owLabel.className = "inline-check";
          overwriteCheck = document.createElement("input");
          overwriteCheck.type = "checkbox";
          const owSpan = document.createElement("span");
          owSpan.textContent = `覆盖更新当前方案「${active.name}」（不勾选则另存为新方案）`;
          owLabel.append(overwriteCheck, owSpan);
          wrap.appendChild(owLabel);

          overwriteCheck.addEventListener("change", () => {
            if (overwriteCheck.checked) {
              nameInput.value = active.name;
              descInput.value = active.description || "";
              secInput.checked = Boolean(active.include_secrets);
            }
          });
        }

        const f1 = document.createElement("div");
        f1.className = "field";
        const l1 = document.createElement("label");
        l1.className = "field-label";
        l1.textContent = "方案名称";
        nameInput = document.createElement("input");
        nameInput.type = "text";
        nameInput.placeholder = "例如: QQ 日常牧奈 / 高精度推理模式";
        f1.append(l1, nameInput);

        const f2 = document.createElement("div");
        f2.className = "field";
        const l2 = document.createElement("label");
        l2.className = "field-label";
        l2.textContent = "备注说明（可选）";
        descInput = document.createElement("textarea");
        descInput.rows = 2;
        descInput.placeholder = "记录这套路由适合的场景或底模...";
        f2.append(l2, descInput);

        const secLabel = document.createElement("label");
        secLabel.className = "switch-row compact";
        const secText = document.createElement("div");
        secText.innerHTML = '<div class="field-label">在方案中保存 API Key</div><div class="field-hint">默认关闭：切换不带密钥的方案时会保留当前实时密钥</div>';
        secInput = document.createElement("input");
        secInput.type = "checkbox";
        secInput.className = "ios-switch";
        secLabel.append(secText, secInput);

        wrap.append(f1, f2, secLabel);
        body.appendChild(wrap);
        setTimeout(() => nameInput.focus(), 20);
      },
      [
        { label: "取消", className: "btn-ghost", onClick: closeModal },
        {
          label: "保存方案并应用",
          className: "btn-primary",
          onClick: async (btn) => {
            const name = nameInput.value.trim();
            if (!name) {
              showToast("请输入方案名称", "warn");
              nameInput.focus();
              return;
            }
            btn.disabled = true;
            try {
              const targetId = overwriteCheck?.checked && active ? active.id : null;
              const res = await bridge.apiPost("profiles/save", {
                id: targetId,
                name,
                description: descInput.value.trim(),
                include_secrets: secInput.checked,
                config: state.draftConfig,
                apply_now: true,
              });
              closeModal();
              bindStateFromServer(res.state);
              showToast(`方案「${name}」已保存并启用`);
            } catch (err) {
              showToast(`保存失败: ${err.message || err}`, "error");
              btn.disabled = false;
            }
          },
        },
      ],
    );
  }

  async function overwriteProfile(prof) {
    try {
      const res = await bridge.apiPost("profiles/save", {
        id: prof.id,
        name: prof.name,
        description: prof.description || "",
        include_secrets: Boolean(prof.include_secrets),
        config: state.draftConfig,
        apply_now: true,
      });
      bindStateFromServer(res.state);
      showToast(`已覆盖保存方案「${prof.name}」`);
    } catch (err) {
      showToast(`覆盖失败: ${err.message || err}`, "error");
    }
  }

  async function applyProfile(prof) {
    try {
      const data = await bridge.apiPost("profiles/apply", { id: prof.id });
      bindStateFromServer(data);
      showToast(`已切换并生效方案「${prof.name}」`);
    } catch (err) {
      showToast(`切换失败: ${err.message || err}`, "error");
    }
  }

  function requestApplyProfile(prof) {
    if (hasLocalEdits()) {
      openConfirmModal(
        "放弃未保存修改？",
        `当前页面有未保存的编辑。确定放弃这些改动并切换到方案「${prof.name}」吗？`,
        () => applyProfile(prof),
        "丢弃并切换",
      );
      return;
    }
    applyProfile(prof);
  }

  async function duplicateProfile(prof) {
    try {
      const res = await bridge.apiPost("profiles/duplicate", { id: prof.id });
      bindStateFromServer(res.state);
      showToast(`已复制生成「${res.profile.name}」`);
    } catch (err) {
      showToast(`复制失败: ${err.message || err}`, "error");
    }
  }

  function openRenameModal(prof) {
    let nameInput;
    let descInput;
    openModal(
      "重命名配置方案",
      (body) => {
        const wrap = document.createElement("div");
        wrap.className = "modal-stack";

        const f1 = document.createElement("div");
        f1.className = "field";
        const l1 = document.createElement("label");
        l1.className = "field-label";
        l1.textContent = "方案名称";
        nameInput = document.createElement("input");
        nameInput.type = "text";
        nameInput.value = prof.name;
        f1.append(l1, nameInput);

        const f2 = document.createElement("div");
        f2.className = "field";
        const l2 = document.createElement("label");
        l2.className = "field-label";
        l2.textContent = "备注说明";
        descInput = document.createElement("textarea");
        descInput.rows = 2;
        descInput.value = prof.description || "";
        f2.append(l2, descInput);

        wrap.append(f1, f2);
        body.appendChild(wrap);
        setTimeout(() => nameInput.focus(), 20);
      },
      [
        { label: "取消", className: "btn-ghost", onClick: closeModal },
        {
          label: "保存",
          className: "btn-primary",
          onClick: async (btn) => {
            const name = nameInput.value.trim();
            if (!name) {
              showToast("方案名称不能为空", "warn");
              return;
            }
            btn.disabled = true;
            try {
              const data = await bridge.apiPost("profiles/rename", {
                id: prof.id,
                name,
                description: descInput.value.trim(),
              });
              closeModal();
              bindStateFromServer(data);
              showToast("已更新方案信息");
            } catch (err) {
              showToast(`重命名失败: ${err.message || err}`, "error");
              btn.disabled = false;
            }
          },
        },
      ],
    );
  }

  function openDeleteConfirm(prof) {
    openConfirmModal(
      "删除配置方案",
      `确定删除方案「${prof.name}」吗？该操作不会修改 AstrBot 当前正在运行的实时配置。`,
      async () => {
        try {
          const data = await bridge.apiPost("profiles/delete", { id: prof.id });
          bindStateFromServer(data);
          showToast(`已删除方案「${prof.name}」`);
        } catch (err) {
          showToast(`删除失败: ${err.message || err}`, "error");
        }
      },
      "确认删除",
    );
  }

  async function openExportModal(profileId) {
    let payload;
    try {
      payload = await bridge.apiGet("profiles/export", {
        id: profileId || "",
        include_secrets: "false",
      });
    } catch (err) {
      showToast(`导出失败: ${err.message || err}`, "error");
      return;
    }

    let textArea;
    let secCheck;
    const renderPayload = async (incSecrets) => {
      const fresh = await bridge.apiGet("profiles/export", {
        id: profileId || "",
        include_secrets: incSecrets ? "true" : "false",
      });
      payload = fresh;
      textArea.value = JSON.stringify(fresh, null, 2);
    };

    openModal(
      "导出配置 JSON",
      (body) => {
        const wrap = document.createElement("div");
        wrap.className = "modal-stack";

        const secLabel = document.createElement("label");
        secLabel.className = "inline-check";
        secCheck = document.createElement("input");
        secCheck.type = "checkbox";
        const span = document.createElement("span");
        span.textContent = "导出包含 API Key（默认脱敏剔除，分享他人请勿勾选）";
        secLabel.append(secCheck, span);
        secCheck.addEventListener("change", () => renderPayload(secCheck.checked));

        textArea = document.createElement("textarea");
        textArea.className = "code-area";
        textArea.readOnly = true;
        textArea.value = JSON.stringify(payload, null, 2);

        wrap.append(secLabel, textArea);
        body.appendChild(wrap);
      },
      [
        { label: "关闭", className: "btn-ghost", onClick: closeModal },
        {
          label: "复制 JSON",
          className: "btn-secondary",
          onClick: async () => {
            try {
              await navigator.clipboard.writeText(textArea.value);
              showToast("已复制到剪贴板");
            } catch {
              textArea.select();
              showToast("剪贴板受限，请按 Ctrl+C 复制选中文本", "warn");
            }
          },
        },
        {
          label: "下载 .json 文件",
          className: "btn-primary",
          onClick: () => {
            const safeName = (payload?.name || "snippet_router_profile")
              .replace(/[\\/:*?"<>|]/g, "_")
              .trim();
            const blob = new Blob([textArea.value], { type: "application/json;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `${safeName}.json`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 500);
          },
        },
      ],
    );
  }

  function openImportModal() {
    let textArea;
    let nameInput;
    let applyCheck;
    let fileInput;

    openModal(
      "导入配置方案 (JSON)",
      (body) => {
        const wrap = document.createElement("div");
        wrap.className = "modal-stack";

        const fileRow = document.createElement("div");
        fileRow.className = "field";
        const fl = document.createElement("label");
        fl.className = "field-label";
        fl.textContent = "从 .json 文件载入（或直接在下方粘贴 JSON）";
        fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = ".json,application/json";
        fileInput.addEventListener("change", async () => {
          const f = fileInput.files?.[0];
          if (!f) return;
          textArea.value = await f.text();
        });
        fileRow.append(fl, fileInput);

        const nameRow = document.createElement("div");
        nameRow.className = "field";
        const nl = document.createElement("label");
        nl.className = "field-label";
        nl.textContent = "自定义方案名（留空则读取 JSON 内置名称）";
        nameInput = document.createElement("input");
        nameInput.type = "text";
        nameInput.placeholder = "例如: Amadeus 方案";
        nameRow.append(nl, nameInput);

        textArea = document.createElement("textarea");
        textArea.className = "code-area";
        textArea.placeholder = "粘贴导出的配置方案 JSON 或 AstrBot 插件配置文件 JSON...";

        const applyLabel = document.createElement("label");
        applyLabel.className = "inline-check";
        applyCheck = document.createElement("input");
        applyCheck.type = "checkbox";
        applyCheck.checked = true;
        const applySpan = document.createElement("span");
        applySpan.textContent = "导入后立即切换为当前生效配置";
        applyLabel.append(applyCheck, applySpan);

        wrap.append(fileRow, nameRow, textArea, applyLabel);
        body.appendChild(wrap);
      },
      [
        { label: "取消", className: "btn-ghost", onClick: closeModal },
        {
          label: "导入方案",
          className: "btn-primary",
          onClick: async (btn) => {
            let parsed;
            try {
              parsed = JSON.parse(textArea.value.trim());
            } catch {
              showToast("JSON 格式不正确，请检查语法", "error");
              return;
            }
            btn.disabled = true;
            try {
              const res = await bridge.apiPost("profiles/import", {
                payload: parsed,
                name: nameInput.value.trim(),
                include_secrets: Boolean(parsed?.include_secrets),
                apply_now: applyCheck.checked,
              });
              closeModal();
              bindStateFromServer(res.state);
              showToast(`已导入方案「${res.profile.name}」`);
            } catch (err) {
              showToast(`导入失败: ${err.message || err}`, "error");
              btn.disabled = false;
            }
          },
        },
      ],
    );
  }

  function wireEventListeners() {
    document.querySelectorAll(".seg-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.tab;
        state.activeTab = target;
        document.querySelectorAll(".seg-tab").forEach((t) => {
          const active = t.dataset.tab === target;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `panel-${target}`);
        });
      });
    });

    $("btnRefresh").addEventListener("click", () => refreshState(false));
    $("btnSaveApply").addEventListener("click", saveLiveConfig);
    $("btnSaveAsProfile").addEventListener("click", openSaveProfileModal);
    $("btnNewProfile").addEventListener("click", openSaveProfileModal);
    $("btnImportProfile").addEventListener("click", openImportModal);
    $("btnExportLive").addEventListener("click", () => openExportModal(""));
    $("btnAddAgent").addEventListener("click", () => openAgentDrawer(null));

    $("agentSearchInput").addEventListener("input", (e) => {
      state.agentQuery = e.target.value;
      renderAgents();
    });

    /* Backend tab bindings */
    document.querySelectorAll("[data-backend]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.draftConfig) return;
        state.draftConfig.decision_backend = btn.dataset.backend;
        renderBackend();
        renderHeader();
      });
    });

    document.querySelectorAll(".toggle-secret").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = $(btn.dataset.target);
        if (target) target.type = target.type === "password" ? "text" : "password";
      });
    });

    const bindInput = (id, key, transform = (v) => v) => {
      $(id).addEventListener("input", (e) => {
        if (!state.draftConfig) return;
        state.draftConfig[key] = transform(e.target.value);
        renderHeader();
      });
    };
    const bindCheck = (id, key) => {
      $(id).addEventListener("change", (e) => {
        if (!state.draftConfig) return;
        state.draftConfig[key] = Boolean(e.target.checked);
        renderHeader();
      });
    };

    bindInput("inpGeminiKey", "gemini_api_key", (v) => v.trim());
    bindInput("inpGeminiModel", "gemini_model", (v) => v.trim());
    bindInput("inpGeminiUrl", "gemini_api_url", (v) => v.trim());
    bindCheck("chkGeminiMultimodal", "gemini_multimodal");

    $("rngMediaMaxMb").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.draftConfig.media_max_mb = val;
      $("valMediaMaxMb").textContent = `${val.toFixed(1)} MB`;
      updateRangeFill(e.target);
      renderHeader();
    });

    bindInput("inpTypesafeKey", "typesafe_api_key", (v) => v.trim());
    bindInput("inpJevModel", "jev_model", (v) => v.trim());
    bindInput("inpJevUrl", "api_url", (v) => v.trim());

    $("rngMinConfidence").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.draftConfig.min_confidence = val;
      $("valMinConfidence").textContent = val.toFixed(2);
      updateRangeFill(e.target);
      renderHeader();
    });

    $("rngTimeout").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.draftConfig.jev_timeout = val;
      $("valTimeout").textContent = `${val.toFixed(1)} s`;
      updateRangeFill(e.target);
      renderHeader();
    });

    $("rngMaxConcurrency").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.draftConfig.max_concurrency = val;
      $("valMaxConcurrency").textContent = String(val);
      updateRangeFill(e.target);
      renderHeader();
    });

    bindInput("inpHistoryRounds", "history_rounds", (v) => Number(v || 0));
    bindCheck("chkSkipCommands", "skip_commands");
    bindCheck("chkOnlyWakeInGroup", "only_wake_in_group");
    bindCheck("chkShareContext", "share_context_with_jev");
    bindCheck("chkAllowHttp", "allow_insecure_http");

    /* Cache & policies bindings */
    bindInput("inpDefaultCacheTtl", "default_cache_ttl_sec", (v) => Number(v || 0));
    document.querySelectorAll("[data-ttl-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.ttlPreset);
        state.draftConfig.default_cache_ttl_sec = val;
        $("inpDefaultCacheTtl").value = String(val);
        renderHeader();
      });
    });

    $("rngRecentWindow").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.draftConfig.recent_route_window = val;
      $("valRecentWindow").textContent = `${val} 轮`;
      updateRangeFill(e.target);
      renderHeader();
    });

    $("btnAddTtlRow").addEventListener("click", () => {
      if (!state.draftConfig) return;
      state.draftConfig.provider_cache_ttl = state.draftConfig.provider_cache_ttl || [];
      state.draftConfig.provider_cache_ttl.push({
        __template_key: "provider_ttl",
        provider_id: "",
        ttl_sec: 14400,
      });
      renderCacheAndPolicies();
      renderHeader();
    });

    $("btnAddPolicyRow").addEventListener("click", () => {
      if (!state.draftConfig) return;
      state.draftConfig.custom_policies = state.draftConfig.custom_policies || [];
      state.draftConfig.custom_policies.push("");
      renderCacheAndPolicies();
      renderHeader();
    });

    /* Drawer bindings */
    $("btnCloseDrawer").addEventListener("click", closeAgentDrawer);
    $("btnDrawerCancel").addEventListener("click", closeAgentDrawer);
    $("drawerBackdrop").addEventListener("click", closeAgentDrawer);
    $("btnDrawerSave").addEventListener("click", commitAgentDrawer);

    $("drvPersona").addEventListener("change", updatePersonaPreview);
    $("drvReplacePersona").addEventListener("change", (e) => {
      $("drvReplaceWarn").classList.toggle("hidden", !e.target.checked);
    });

    document.querySelectorAll("[data-tool-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.drawerDraft) return;
        state.drawerDraft.tool_filter_mode = btn.dataset.toolMode;
        renderDrawerToolControls();
      });
    });

    $("drvToolSearch").addEventListener("input", (e) => {
      state.drawerToolQuery = e.target.value;
      renderDrawerToolControls();
    });

    /* Modal bindings */
    $("btnCloseModal").addEventListener("click", closeModal);
    $("modalBackdrop").addEventListener("click", closeModal);

    /* Keyboard shortcuts */
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        saveLiveConfig();
      } else if (e.key === "Escape") {
        if (!$("modalDialog").classList.contains("hidden")) closeModal();
        else if (!$("agentDrawer").classList.contains("hidden")) closeAgentDrawer();
      }
    });
  }

  async function bootstrap() {
    wireEventListeners();
    if (!bridge) {
      showToast("未检测到 AstrBot 插件视图桥接 SDK", "error");
      return;
    }
    bridge.onContext(syncThemeFromContext);
    try {
      const ctx = await Promise.race([
        bridge.ready(),
        new Promise((resolve) => setTimeout(() => resolve(bridge.getContext()), 1500)),
      ]);
      syncThemeFromContext(ctx);
    } catch {
      // Ignore context wait fallback
    }
    await refreshState(true);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})();
