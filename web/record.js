(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const THEME_STORAGE_KEY = "zagent_theme_v1";
  const PLAYBACK_RATES = [0.75, 1.0, 1.25, 1.5, 2.0];

  const state = {
    items: [],
    canManage: false,
    recordingEnabled: true,
    activeId: null,
    activeRec: null,
    searchQuery: "",
    toastTimer: null,
    primaryAngle: "screen", // "screen" | "camera"
    layoutMode: "pip",      // "pip" | "split"
    pipMinimized: false,
    rateIndex: 1,
    isSeeking: false,
    isReparenting: false,
    initialQueryConsumed: false,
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
    const el = $("recordToast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function formatBytes(bytes) {
    const n = Math.max(0, Number(bytes) || 0);
    if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${n} B`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    return String(iso).replace("T", " ").slice(0, 19);
  }

  function endedReasonLabel(reason) {
    if (reason === "auto_10min") return "10 分钟自动终止";
    if (reason === "track_ended") return "共享停止自动保存";
    return "手动结束";
  }

  function pacingBadge(durationSec, endedReason) {
    const d = Number(durationSec) || 0;
    if (endedReason === "auto_10min" || d >= 599) {
      return { text: "达 10 分钟上限自动终止", cls: "is-cap" };
    }
    if (d >= 300 && d <= 370) {
      return { text: "5–6 分钟理想答辩节奏", cls: "is-ideal" };
    }
    if (d > 370) {
      return { text: "超出 6 分钟建议节奏", cls: "is-over" };
    }
    return { text: "不足 5 分钟（可补充细节）", cls: "is-short" };
  }

  // Theme Toggle
  function getActiveTheme() {
    return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  }

  function syncThemeButtons(theme) {
    const isDark = theme === "dark";
    const label = isDark ? "当前为夜间模式，点击切换日间模式" : "当前为日间模式，点击切换夜间模式";
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.setAttribute("aria-pressed", isDark ? "true" : "false");
      btn.setAttribute("aria-label", label);
      btn.setAttribute("title", label);
      const ico = btn.querySelector(".theme-toggle-ico");
      if (ico) ico.textContent = isDark ? "☀️" : "🌙";
    });
  }

  function initThemeToggle() {
    syncThemeButtons(getActiveTheme());
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = getActiveTheme() === "dark" ? "light" : "dark";
        if (next === "dark") document.documentElement.dataset.theme = "dark";
        else delete document.documentElement.dataset.theme;
        try { localStorage.setItem(THEME_STORAGE_KEY, next); } catch (_) {}
        syncThemeButtons(next);
      });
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
    try { data = text ? JSON.parse(text) : null; } catch (_) {}
    if (!res.ok) {
      const err = new Error((data && data.detail) || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  // ---------------------------------------------------------------------------
  // Dual-Angle Layout & Sync Playback Controller
  // ---------------------------------------------------------------------------
  const mainVideo = $("recordPlayer");
  const camVideo = $("cameraPlayer");
  const paneScreen = $("paneScreen");
  const paneCamera = $("paneCamera");
  const videoStage = $("videoStage");
  const splitSlot = $("splitSecondarySlot");
  const theaterShell = $("theaterShell");
  const btnRestorePip = $("btnRestorePip");

  function hasDualAngle() {
    return Boolean(state.activeRec && state.activeRec.has_camera && state.activeRec.camera_video_url);
  }

  function getEffectiveDuration() {
    if (mainVideo && Number.isFinite(mainVideo.duration) && mainVideo.duration > 0) {
      return mainVideo.duration;
    }
    return Number(state.activeRec?.duration_sec || 0);
  }

  function applyDualLayout() {
    const dual = hasDualAngle();
    const wasPlaying = Boolean(mainVideo && !mainVideo.paused && !mainVideo.ended);
    state.isReparenting = true;

    theaterShell.setAttribute("data-has-cam", dual ? "1" : "0");
    theaterShell.setAttribute("data-primary", dual ? state.primaryAngle : "screen");
    theaterShell.classList.toggle("layout-split", dual && state.layoutMode === "split");
    theaterShell.classList.toggle("layout-pip", !dual || state.layoutMode === "pip");

    $("playerDualPill")?.classList.toggle("hidden", !dual);
    $("btnSwapAngle")?.classList.toggle("hidden", !dual);
    $("btnToggleLayout")?.classList.toggle("hidden", !dual);
    $("btnDownloadCam")?.classList.toggle("hidden", !dual);

    if (!dual) {
      if (paneScreen.parentElement !== videoStage) videoStage.appendChild(paneScreen);
      paneScreen.className = "video-pane pane-screen is-primary-pane";
      paneCamera.className = "video-pane pane-camera hidden";
      splitSlot.classList.add("hidden");
      btnRestorePip.classList.add("hidden");
      state.isReparenting = false;
      if (wasPlaying) mainVideo.play().catch(() => {});
      return;
    }

    const primaryPane = state.primaryAngle === "camera" ? paneCamera : paneScreen;
    const secondaryPane = state.primaryAngle === "camera" ? paneScreen : paneCamera;

    if (primaryPane.parentElement !== videoStage) {
      videoStage.insertBefore(primaryPane, btnRestorePip);
    }
    primaryPane.className = `video-pane ${primaryPane === paneScreen ? "pane-screen" : "pane-camera"} is-primary-pane`;

    if (state.layoutMode === "split") {
      splitSlot.classList.remove("hidden");
      btnRestorePip.classList.add("hidden");
      if (secondaryPane.parentElement !== splitSlot) {
        splitSlot.appendChild(secondaryPane);
      }
      secondaryPane.className = `video-pane ${secondaryPane === paneScreen ? "pane-screen" : "pane-camera"} is-split-pane`;
      $("btnToggleLayout").textContent = "◱ 画中画";
    } else {
      splitSlot.classList.add("hidden");
      if (secondaryPane.parentElement !== videoStage) {
        videoStage.insertBefore(secondaryPane, btnRestorePip);
      }
      const baseCls = `video-pane ${secondaryPane === paneScreen ? "pane-screen" : "pane-camera"} is-pip-pane`;
      secondaryPane.className = state.pipMinimized ? `${baseCls} hidden` : baseCls;
      btnRestorePip.classList.toggle("hidden", !state.pipMinimized);
      $("btnToggleLayout").textContent = "◫ 分屏";
    }

    $("btnSwapAngle").textContent = state.primaryAngle === "screen"
      ? "⇄ 切摄像头为主"
      : "⇄ 切屏幕为主";

    state.isReparenting = false;
    if (wasPlaying) {
      mainVideo.play().catch(() => {});
      syncCameraToMain(true);
      camVideo.play().catch(() => {});
    }
  }

  function swapPrimaryAngle() {
    if (!hasDualAngle()) return;
    state.primaryAngle = state.primaryAngle === "screen" ? "camera" : "screen";
    state.pipMinimized = false;
    applyDualLayout();
  }

  function toggleLayoutMode() {
    if (!hasDualAngle()) return;
    state.layoutMode = state.layoutMode === "pip" ? "split" : "pip";
    state.pipMinimized = false;
    applyDualLayout();
  }

  function togglePlayPause() {
    if (!mainVideo || !state.activeRec) return;
    if (mainVideo.paused || mainVideo.ended) {
      mainVideo.play().catch(() => {});
    } else {
      mainVideo.pause();
    }
  }

  function syncCameraToMain(forceSeek = false) {
    if (!hasDualAngle() || !camVideo || !mainVideo) return;
    const target = mainVideo.currentTime || 0;
    const diff = Math.abs((camVideo.currentTime || 0) - target);
    if (forceSeek || diff > 0.28) {
      try {
        if (Number.isFinite(camVideo.duration) && camVideo.duration > 0) {
          camVideo.currentTime = Math.min(target, Math.max(0, camVideo.duration - 0.05));
        } else {
          camVideo.currentTime = target;
        }
      } catch (_) {}
    }
    if (camVideo.playbackRate !== mainVideo.playbackRate) {
      camVideo.playbackRate = mainVideo.playbackRate;
    }
    if (!mainVideo.paused && !mainVideo.ended && camVideo.paused) {
      camVideo.play().catch(() => {});
    }
  }

  function updateControlBarUI() {
    if (!mainVideo) return;
    const isPlaying = !mainVideo.paused && !mainVideo.ended;
    $("btnSyncPlay").textContent = isPlaying ? "⏸" : "▶";
    const dur = getEffectiveDuration();
    const cur = mainVideo.currentTime || 0;
    $("scTimeText").textContent = `${formatDuration(cur)} / ${formatDuration(dur)}`;
    if (!state.isSeeking) {
      const pct = dur > 0 ? Math.min(1000, Math.max(0, Math.round((cur / dur) * 1000))) : 0;
      $("scSeekBar").value = String(pct);
    }
    $("btnSyncMute").textContent = mainVideo.muted ? "🔇" : "🔊";
    $("btnSyncRate").textContent = `${PLAYBACK_RATES[state.rateIndex].toFixed(2).replace(/\.00$/, ".0")}×`;
  }

  // Bind master/slave video sync events
  mainVideo.addEventListener("play", () => {
    updateControlBarUI();
    if (hasDualAngle()) {
      syncCameraToMain(true);
      camVideo.play().catch(() => {});
    }
  });
  mainVideo.addEventListener("pause", () => {
    if (state.isReparenting) return;
    updateControlBarUI();
    if (hasDualAngle()) {
      try { camVideo.pause(); } catch (_) {}
    }
  });
  mainVideo.addEventListener("ended", () => {
    updateControlBarUI();
    if (hasDualAngle()) {
      try { camVideo.pause(); } catch (_) {}
    }
  });
  mainVideo.addEventListener("seeked", () => {
    syncCameraToMain(true);
    updateControlBarUI();
  });
  mainVideo.addEventListener("ratechange", () => {
    if (hasDualAngle()) camVideo.playbackRate = mainVideo.playbackRate;
    updateControlBarUI();
  });
  mainVideo.addEventListener("loadedmetadata", () => {
    updateControlBarUI();
  });
  mainVideo.addEventListener("timeupdate", () => {
    updateControlBarUI();
    syncActiveChapter();
    if (hasDualAngle() && !mainVideo.paused) {
      syncCameraToMain(false);
    }
  });
  camVideo.addEventListener("loadedmetadata", () => {
    syncCameraToMain(true);
    if (!mainVideo.paused && !mainVideo.ended) {
      camVideo.play().catch(() => {});
    }
  });

  // Click primary pane to play/pause; click secondary (PiP or Split) pane to swap main angle!
  [paneScreen, paneCamera].forEach((pane) => {
    pane.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      if (pane.classList.contains("is-primary-pane")) {
        togglePlayPause();
      } else if (hasDualAngle()) {
        swapPrimaryAngle();
      }
    });
  });

  document.querySelectorAll("[data-swap-angle]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      swapPrimaryAngle();
    });
  });

  document.querySelectorAll("[data-toggle-pip]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.pipMinimized = true;
      applyDualLayout();
    });
  });

  btnRestorePip?.addEventListener("click", () => {
    state.pipMinimized = false;
    applyDualLayout();
  });

  $("btnSyncPlay")?.addEventListener("click", togglePlayPause);
  $("btnSwapAngle")?.addEventListener("click", swapPrimaryAngle);
  $("btnToggleLayout")?.addEventListener("click", toggleLayoutMode);
  $("btnSyncMute")?.addEventListener("click", () => {
    mainVideo.muted = !mainVideo.muted;
    updateControlBarUI();
  });
  $("btnSyncRate")?.addEventListener("click", () => {
    state.rateIndex = (state.rateIndex + 1) % PLAYBACK_RATES.length;
    const rate = PLAYBACK_RATES[state.rateIndex];
    mainVideo.playbackRate = rate;
    if (hasDualAngle()) camVideo.playbackRate = rate;
    updateControlBarUI();
  });
  $("btnStageFullscreen")?.addEventListener("click", () => {
    const col = document.querySelector(".theater-main-col");
    if (!col) return;
    if (!document.fullscreenElement) {
      // Ensure PiP mode in fullscreen so both angles stay visible together!
      if (hasDualAngle() && state.layoutMode === "split") {
        state.layoutMode = "pip";
        applyDualLayout();
      }
      col.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  });

  const seekBar = $("scSeekBar");
  seekBar?.addEventListener("input", () => {
    state.isSeeking = true;
    const dur = getEffectiveDuration();
    const target = (Number(seekBar.value) / 1000) * dur;
    $("scTimeText").textContent = `${formatDuration(target)} / ${formatDuration(dur)}`;
  });
  seekBar?.addEventListener("change", () => {
    const dur = getEffectiveDuration();
    const target = (Number(seekBar.value) / 1000) * dur;
    mainVideo.currentTime = target;
    syncCameraToMain(true);
    state.isSeeking = false;
    updateControlBarUI();
  });
  ["pointerup", "touchend", "blur"].forEach((evtName) => {
    seekBar?.addEventListener(evtName, () => {
      if (state.isSeeking) {
        state.isSeeking = false;
        updateControlBarUI();
      }
    });
  });

  // ---------------------------------------------------------------------------
  // Selection, Chapters & List Rendering
  // ---------------------------------------------------------------------------
  function selectRecording(recordId, autoPlay = false) {
    const rec = state.items.find((r) => r.record_id === recordId);
    const card = $("playerCard");
    if (!rec || !card) {
      if (card) card.classList.add("hidden");
      state.activeId = null;
      state.activeRec = null;
      return;
    }

    const changed = state.activeId !== rec.record_id;
    state.activeId = rec.record_id;
    state.activeRec = rec;
    card.classList.remove("hidden");

    $("playerTitle").textContent = rec.title || rec.record_id;
    const pace = pacingBadge(rec.duration_sec, rec.ended_reason);
    const pill = $("playerPacePill");
    pill.textContent = pace.text;
    pill.className = `pace-pill ${pace.cls}`;

    const isAudioOnly = String(rec.mime_type || "").startsWith("audio/");
    $("audioOnlyCover")?.classList.toggle("hidden", !isAudioOnly);
    const screenTagEl = $("paneScreenTag");
    if (screenTagEl) screenTagEl.textContent = isAudioOnly ? "纯语音录制" : "屏幕演示";
    const fmt = (rec.ext || ".webm").replace(".", "").toUpperCase();
    const audioStr = rec.has_audio ? "含语音" : "无语音";
    const camStr = isAudioOnly
      ? "纯语音录制"
      : rec.has_camera
      ? "双视角（屏幕 + 摄像头）"
      : "单视角视频";
    const sizeBytes = rec.total_size_bytes || rec.file_size_bytes || 0;
    $("playerMeta").textContent = `${formatTimestamp(rec.created_at)} · 时长 ${formatDuration(rec.duration_sec)} · ${formatBytes(sizeBytes)} (${fmt}) · ${camStr} · ${audioStr} · ${endedReasonLabel(rec.ended_reason)}`;

    const dlBtn = $("btnDownloadActive");
    dlBtn.href = rec.download_url;
    dlBtn.setAttribute("download", `${rec.record_id}${rec.ext || ".webm"}`);

    const dlCamBtn = $("btnDownloadCam");
    if (rec.has_camera && rec.camera_download_url) {
      dlCamBtn.href = rec.camera_download_url;
      dlCamBtn.setAttribute("download", `${rec.record_id}_cam${rec.camera_ext || ".webm"}`);
    }

    $("btnRenameActive").classList.toggle("hidden", !state.canManage);
    $("btnDeleteActive").classList.toggle("hidden", !state.canManage);

    if (changed) {
      state.primaryAngle = "screen";
      state.pipMinimized = false;
      mainVideo.pause();
      camVideo.pause();
      mainVideo.src = rec.video_url;
      mainVideo.playbackRate = PLAYBACK_RATES[state.rateIndex];
      mainVideo.load();
      if (rec.has_camera && rec.camera_video_url) {
        camVideo.src = rec.camera_video_url;
        camVideo.muted = true;
        camVideo.playbackRate = PLAYBACK_RATES[state.rateIndex];
        camVideo.load();
      } else {
        camVideo.removeAttribute("src");
        camVideo.load();
      }
    }

    applyDualLayout();
    updateControlBarUI();

    if (autoPlay) {
      mainVideo.play().catch(() => {});
    }

    // Render slide jump chapters
    const chBar = $("chaptersBar");
    const chList = $("chaptersList");
    const events = Array.isArray(rec.slide_events) ? rec.slide_events : [];
    if (events.length > 0) {
      chBar.classList.remove("hidden");
      chList.innerHTML = events
        .map((ev, idx) => {
          const sNum = String(ev.slide).padStart(2, "0");
          const tStr = formatDuration(ev.t);
          return `<button type="button" class="chapter-chip" data-seek="${Number(ev.t) || 0}" data-ch-idx="${idx}"><span>Slide ${sNum}</span><span class="chapter-time">${tStr}</span></button>`;
        })
        .join("");
      chList.querySelectorAll(".chapter-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          const t = Number(btn.getAttribute("data-seek") || 0);
          mainVideo.currentTime = t;
          syncCameraToMain(true);
          mainVideo.play().catch(() => {});
        });
      });
    } else {
      chBar.classList.add("hidden");
      chList.innerHTML = "";
    }

    renderList();
  }

  function syncActiveChapter() {
    const chList = $("chaptersList");
    if (!mainVideo || !chList) return;
    const chips = Array.from(chList.querySelectorAll(".chapter-chip"));
    if (!chips.length) return;
    const now = mainVideo.currentTime || 0;
    let activeIdx = 0;
    chips.forEach((chip, i) => {
      const t = Number(chip.getAttribute("data-seek") || 0);
      if (t <= now + 0.4) activeIdx = i;
    });
    chips.forEach((chip, i) => chip.classList.toggle("is-active", i === activeIdx));
  }

  function getFilteredItems() {
    const q = state.searchQuery.trim().toLowerCase();
    if (!q) return state.items;
    return state.items.filter((rec) => {
      const hay = [
        rec.title,
        rec.record_id,
        rec.created_at,
        endedReasonLabel(rec.ended_reason),
        rec.has_camera ? "摄像头 双视角" : "单视角",
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });
  }

  function renderList() {
    const listEl = $("recordList");
    const filtered = getFilteredItems();
    $("resultCountLabel").textContent = `共 ${filtered.length} 条录制`;

    if (!filtered.length) {
      if (state.items.length === 0) {
        listEl.innerHTML = `
          <div class="empty-state">
            <strong>还没有保存任何模拟答辩录像</strong>
            <span>前往答辩演示页 <code>/presentation</code>，点击右下角翻页箭头左侧的「计时录屏」按钮即可同步开始计时与屏幕/声音/摄像头录制（满 10 分钟自动终止并归档至此处）。</span>
            <a href="/presentation" class="ghost-btn is-primary">前往 /presentation 开始排练 ↗</a>
          </div>
        `;
      } else {
        listEl.innerHTML = `
          <div class="empty-state">
            <strong>没有匹配「${escapeHtml(state.searchQuery)}」的录制记录</strong>
          </div>
        `;
      }
      return;
    }

    listEl.innerHTML = filtered
      .map((rec) => {
        const isPlaying = rec.record_id === state.activeId;
        const pace = pacingBadge(rec.duration_sec, rec.ended_reason);
        const fmt = (rec.ext || ".webm").replace(".", "").toUpperCase();
        const slideCount = Array.isArray(rec.slide_events) ? rec.slide_events.length : 0;
        const totalSize = rec.total_size_bytes || rec.file_size_bytes || 0;
        return `
          <article class="record-card${isPlaying ? " is-playing" : ""}" data-rec-id="${escapeHtml(rec.record_id)}">
            <div class="rc-head">
              <div class="rc-title">${escapeHtml(rec.title || rec.record_id)}</div>
              <div class="rc-duration">${formatDuration(rec.duration_sec)}</div>
            </div>
            <div class="rc-tags">
              <span class="pace-pill ${pace.cls}">${escapeHtml(pace.text)}</span>
              ${String(rec.mime_type || "").startsWith("audio/") ? `<span class="rc-tag">🎙 纯语音</span>` : rec.has_camera ? `<span class="rc-tag is-cam">📹 双视角可切换</span>` : `<span class="rc-tag">🖥 单视角</span>`}
              <span class="rc-tag">${rec.has_audio ? "🔊 含声音" : "🔇 静音"}</span>
              <span class="rc-tag">${formatBytes(totalSize)} · ${escapeHtml(fmt)}</span>
              <span class="rc-tag">${escapeHtml(endedReasonLabel(rec.ended_reason))}</span>
              ${slideCount > 0 ? `<span class="rc-tag">${slideCount} 个翻页锚点</span>` : ""}
            </div>
            <div class="rc-foot">
              <span class="rc-time mono">${escapeHtml(formatTimestamp(rec.created_at))}</span>
              <div class="rc-btns">
                <button type="button" class="mini-btn is-play" data-action="play" data-id="${escapeHtml(rec.record_id)}">${isPlaying ? "▶ 播放中" : "▶ 播放"}</button>
                <a href="${escapeHtml(rec.download_url)}" class="mini-btn" download="${escapeHtml(rec.record_id + (rec.ext || ".webm"))}" data-stop-card="1">⬇ 下载</a>
                ${state.canManage ? `<button type="button" class="mini-btn" data-action="rename" data-id="${escapeHtml(rec.record_id)}">重命名</button><button type="button" class="mini-btn" data-action="delete" data-id="${escapeHtml(rec.record_id)}">删除</button>` : ""}
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    listEl.querySelectorAll(".record-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest("[data-stop-card], [data-action]")) return;
        const id = card.getAttribute("data-rec-id");
        if (id) {
          selectRecording(id, true);
          $("playerCard")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    });

    listEl.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const act = btn.getAttribute("data-action");
        const id = btn.getAttribute("data-id");
        if (!id) return;
        if (act === "play") {
          selectRecording(id, true);
          $("playerCard")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } else if (act === "rename") {
          handleRename(id);
        } else if (act === "delete") {
          handleDelete(id);
        }
      });
    });
  }

  async function handleRename(recordId) {
    const rec = state.items.find((r) => r.record_id === recordId);
    if (!rec) return;
    const nextTitle = window.prompt("请输入新的录制标题：", rec.title || "");
    if (nextTitle === null) return;
    const trimmed = nextTitle.trim();
    if (!trimmed) {
      showToast("标题不能为空");
      return;
    }
    try {
      await apiJson(`/api/records/${encodeURIComponent(recordId)}`, {
        method: "PATCH",
        body: JSON.stringify({ title: trimmed }),
      });
      showToast("标题已更新");
      await loadRecordings();
    } catch (err) {
      showToast(`重命名失败：${err.message}`);
    }
  }

  async function handleDelete(recordId) {
    const rec = state.items.find((r) => r.record_id === recordId);
    if (!rec) return;
    if (!window.confirm(`确定永久删除录制「${rec.title || rec.record_id}」吗？此操作不可撤销。`)) {
      return;
    }
    try {
      await apiJson(`/api/records/${encodeURIComponent(recordId)}`, { method: "DELETE" });
      showToast("已删除该录制视频");
      if (state.activeId === recordId) {
        mainVideo.pause();
        camVideo.pause();
        mainVideo.removeAttribute("src");
        camVideo.removeAttribute("src");
        mainVideo.load();
        camVideo.load();
        state.activeId = null;
        state.activeRec = null;
      }
      await loadRecordings();
    } catch (err) {
      showToast(`删除失败：${err.message}`);
    }
  }

  async function loadRecordings() {
    try {
      const data = await apiJson("/api/records");
      state.items = Array.isArray(data.items) ? data.items : [];
      state.canManage = Boolean(data.can_manage);
      state.recordingEnabled = data.recording_enabled !== false;

      $("kpiCount").textContent = String(data.count || 0);
      $("kpiCountSub").textContent = `上限 ${data.max_count || 50} 条 · 按时间倒序`;
      $("kpiDuration").textContent = formatDuration(data.total_duration_sec || 0);
      $("kpiStorage").textContent = formatBytes(data.total_bytes || 0);
      $("kpiStorageSub").textContent = `服务端配额 ${formatBytes(data.max_total_bytes || 0)}`;

      $("recordingDisabledBanner").classList.toggle("hidden", state.recordingEnabled);
      $("manageLockHint").classList.toggle("hidden", state.canManage || state.items.length === 0);

      const params = new URLSearchParams(window.location.search);
      const queryId = !state.initialQueryConsumed ? params.get("id") : null;
      state.initialQueryConsumed = true;
      if (queryId && state.items.some((r) => r.record_id === queryId)) {
        selectRecording(queryId, false);
      } else if (state.activeId && state.items.some((r) => r.record_id === state.activeId)) {
        selectRecording(state.activeId, false);
      } else if (state.items.length > 0) {
        selectRecording(state.items[0].record_id, false);
      } else {
        selectRecording(null, false);
        renderList();
      }
    } catch (err) {
      $("recordList").innerHTML = `<div class="empty-state"><strong>加载录制列表失败</strong><span>${escapeHtml(err.message)}</span></div>`;
    }
  }

  initThemeToggle();
  $("btnRefreshRecords")?.addEventListener("click", () => loadRecordings());
  $("recordSearchInput")?.addEventListener("input", (e) => {
    state.searchQuery = e.target.value || "";
    renderList();
  });
  $("btnRenameActive")?.addEventListener("click", () => {
    if (state.activeId) handleRename(state.activeId);
  });
  $("btnDeleteActive")?.addEventListener("click", () => {
    if (state.activeId) handleDelete(state.activeId);
  });

  loadRecordings();
})();
