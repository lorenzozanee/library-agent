(() => {
  const $ = (id) => document.getElementById(id);
  const THEME_STORAGE_KEY = "zagent_theme_v1";

  const state = {
    configured: false,
    authenticated: false,
    payload: null,
    savingKeys: new Set(),
    toastTimer: null,
  };

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function showToast(msg, durationMs = 3200) {
    const el = $("settingToast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, durationMs);
  }

  function getActiveTheme() {
    return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  }

  function syncThemeButtons(theme) {
    const isDark = theme === "dark";
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.setAttribute("aria-pressed", isDark ? "true" : "false");
      const ico = btn.querySelector(".theme-toggle-ico");
      const lbl = btn.querySelector(".theme-toggle-label");
      if (ico) ico.textContent = isDark ? "☀️" : "🌙";
      if (lbl) lbl.textContent = isDark ? "日间" : "夜间";
    });
  }

  function initThemeToggle() {
    syncThemeButtons(getActiveTheme());
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = getActiveTheme() === "dark" ? "light" : "dark";
        if (next === "dark") {
          document.documentElement.dataset.theme = "dark";
        } else {
          delete document.documentElement.dataset.theme;
        }
        try {
          localStorage.setItem(THEME_STORAGE_KEY, next);
        } catch {}
        syncThemeButtons(next);
      });
    });
    window.addEventListener("storage", (e) => {
      if (e.key === THEME_STORAGE_KEY) {
        const next = e.newValue === "dark" ? "dark" : "light";
        if (next === "dark") document.documentElement.dataset.theme = "dark";
        else delete document.documentElement.dataset.theme;
        syncThemeButtons(next);
      }
    });
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = null;
    }
    if (!res.ok) {
      const msg = (data && data.detail) || `HTTP ${res.status}`;
      const err = new Error(String(msg));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function renderAuthView() {
    $("loadingGate")?.classList.add("hidden");
    $("authGate")?.classList.toggle("hidden", state.authenticated);
    $("settingsPanel")?.classList.toggle("hidden", !state.authenticated);
    $("btnLogout")?.classList.toggle("hidden", !state.authenticated);
    $("linkOurPortal")?.classList.toggle("hidden", !state.authenticated);

    if (!state.authenticated) {
      $("gateUnconfigured")?.classList.toggle("hidden", state.configured);
      $("authForm")?.classList.toggle("hidden", !state.configured);
    }
  }

  function renderSettings() {
    const payload = state.payload;
    if (!payload) return;
    const metaEl = $("settingsMetaText");
    if (metaEl) {
      const ts = payload.updated_at ? payload.updated_at.replace("T", " ").slice(0, 19) : "默认配置";
      metaEl.textContent = `配置版本 v${payload.version || 1} · 最近更新：${ts}`;
    }

    const groupsContainer = $("settingsGroups");
    if (!groupsContainer) return;

    const groupMap = new Map();
    for (const item of payload.items || []) {
      const gk = item.group || "general";
      if (!groupMap.has(gk)) {
        groupMap.set(gk, { label: item.group_label || gk, items: [] });
      }
      groupMap.get(gk).items.push(item);
    }

    const htmlParts = [];
    for (const [, grp] of groupMap) {
      const enabledCount = grp.items.filter((i) => i.value).length;
      const rowsHtml = grp.items
        .map((item) => {
          const checked = Boolean(item.value);
          const disabled = state.savingKeys.has(item.key);
          const safeKey = escapeHtml(item.key);
          return `
            <div class="setting-row" data-setting-row="${safeKey}">
              <div class="setting-info">
                <div class="setting-title-line">
                  <span class="setting-title">${escapeHtml(item.label)}</span>
                  <span class="setting-key-pill mono">${safeKey}</span>
                </div>
                <p class="setting-desc">${escapeHtml(item.description)}</p>
              </div>
              <div class="setting-ctrl">
                <span class="switch-state-label ${checked ? "is-on" : "is-off"}">${checked ? "已开启" : "已关闭"}</span>
                <label class="toggle-switch" aria-label="${escapeHtml(item.label)}">
                  <input
                    type="checkbox"
                    data-setting-key="${safeKey}"
                    ${checked ? "checked" : ""}
                    ${disabled ? "disabled" : ""}
                  />
                  <span class="toggle-slider"></span>
                </label>
              </div>
            </div>
          `;
        })
        .join("");

      htmlParts.push(`
        <article class="setting-group">
          <div class="setting-group-head">
            <h2>${escapeHtml(grp.label)}</h2>
            <span class="setting-group-cnt mono">${enabledCount} / ${grp.items.length} 开启</span>
          </div>
          ${rowsHtml}
        </article>
      `);
    }

    groupsContainer.innerHTML = htmlParts.join("");
    groupsContainer.querySelectorAll("input[data-setting-key]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const key = inp.dataset.settingKey;
        const nextVal = Boolean(inp.checked);
        handleToggleSetting(key, nextVal, inp);
      });
    });
  }

  async function loadAdminSettings() {
    try {
      const data = await apiJson("/api/settings/admin");
      state.payload = data;
      renderSettings();
    } catch (err) {
      if (err.status === 401 || err.status === 503) {
        state.authenticated = false;
        state.payload = null;
        renderAuthView();
        showToast("授权会话已失效，请重新验证内部操作口令");
        return;
      }
      showToast(`加载全局设置失败：${err.message}`);
    }
  }

  async function handleToggleSetting(key, nextVal, inputEl) {
    if (!key || state.savingKeys.has(key)) return;
    state.savingKeys.add(key);
    if (inputEl) inputEl.disabled = true;
    try {
      const updated = await apiJson("/api/settings/admin", {
        method: "PUT",
        body: JSON.stringify({ settings: { [key]: nextVal } }),
      });
      state.payload = updated;
      showToast(`全局开关已${nextVal ? "开启" : "关闭"}，全站在线页面即将同步生效`);
    } catch (err) {
      if (err.status === 401 || err.status === 503) {
        state.authenticated = false;
        state.payload = null;
        renderAuthView();
        showToast("授权已失效，请重新验证口令");
        return;
      }
      showToast(`保存失败：${err.message}`);
    } finally {
      state.savingKeys.delete(key);
      if (state.authenticated) renderSettings();
    }
  }

  async function handleResetDefaults() {
    const btn = $("btnResetDefaults");
    if (btn) btn.disabled = true;
    try {
      const updated = await apiJson("/api/settings/admin/reset", {
        method: "POST",
        body: "{}",
      });
      state.payload = updated;
      renderSettings();
      showToast("已恢复全部全局开关为默认开启状态");
    } catch (err) {
      if (err.status === 401 || err.status === 503) {
        state.authenticated = false;
        state.payload = null;
        renderAuthView();
        showToast("授权已失效，请重新验证口令");
        return;
      }
      showToast(`重置失败：${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function handleLoginSubmit(e) {
    e.preventDefault();
    const input = $("tokenInput");
    const errEl = $("authError");
    const submitBtn = $("btnLoginSubmit");
    const rawToken = (input?.value || "").trim();
    if (!rawToken) {
      if (errEl) {
        errEl.textContent = "请输入内部唯一操作口令";
        errEl.classList.remove("hidden");
      }
      input?.focus();
      return;
    }
    if (errEl) errEl.classList.add("hidden");
    if (submitBtn) submitBtn.disabled = true;
    try {
      await apiJson("/api/our/auth/login", {
        method: "POST",
        body: JSON.stringify({ token: rawToken }),
      });
      if (input) input.value = "";
      state.authenticated = true;
      renderAuthView();
      await loadAdminSettings();
      showToast("口令验证通过，本设备已持久解锁全局设置");
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message || "操作口令不正确，请核对后重试";
        errEl.classList.remove("hidden");
      }
      input?.focus();
      input?.select();
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  }

  async function handleLogout() {
    try {
      await apiJson("/api/our/auth/logout", { method: "POST", body: "{}" });
    } catch {}
    state.authenticated = false;
    state.payload = null;
    renderAuthView();
    showToast("已退出授权并锁定全局设置");
  }

  async function init() {
    initThemeToggle();

    $("authForm")?.addEventListener("submit", handleLoginSubmit);
    $("btnLogout")?.addEventListener("click", handleLogout);
    $("btnRefreshSettings")?.addEventListener("click", loadAdminSettings);
    $("btnResetDefaults")?.addEventListener("click", handleResetDefaults);

    const eyeBtn = $("btnToggleTokenVis");
    const tokInp = $("tokenInput");
    if (eyeBtn && tokInp) {
      eyeBtn.addEventListener("click", () => {
        const show = tokInp.type === "password";
        tokInp.type = show ? "text" : "password";
        eyeBtn.textContent = show ? "隐藏" : "显示";
        eyeBtn.setAttribute("aria-pressed", show ? "true" : "false");
      });
    }

    try {
      const st = await apiJson("/api/our/auth/status");
      state.configured = Boolean(st?.configured);
      state.authenticated = Boolean(st?.authenticated);
    } catch {
      state.configured = false;
      state.authenticated = false;
    }
    renderAuthView();
    if (state.authenticated) {
      await loadAdminSettings();
    } else if (state.configured) {
      $("tokenInput")?.focus();
    }
  }

  init();
})();
