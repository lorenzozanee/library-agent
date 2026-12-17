(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const shell = document.getElementById("deckShell");
  const slides = Array.from(document.querySelectorAll(".slide"));
  const total = slides.length;
  const counterEl = document.getElementById("slideCounter");
  const progressFill = document.getElementById("progressFill");
  const dotsWrap = document.getElementById("slideDots");
  const btnPrev = document.getElementById("btnPrev");
  const btnNext = document.getElementById("btnNext");
  const btnNotes = document.getElementById("btnNotes");
  const btnFullscreen = document.getElementById("btnFullscreen");
  const notesDrawer = document.getElementById("notesDrawer");
  const notesSlideLabel = document.getElementById("notesSlideLabel");
  const notesBody = document.getElementById("notesBody");
  const btnCloseNotes = document.getElementById("btnCloseNotes");
  const endgameVideo = document.getElementById("endgameVideo");
  const liveDemoOverlay = document.getElementById("liveDemoOverlay");
  const liveDemoStage = document.getElementById("liveDemoStage");
  const liveDemoVideo = document.getElementById("liveDemoVideo");
  const btnPlayLiveDemoHero = document.getElementById("btnPlayLiveDemoHero");
  const btnPlayLiveDemoBar = document.getElementById("btnPlayLiveDemoBar");
  const btnDemoTogglePlay = document.getElementById("btnDemoTogglePlay");
  const btnDemoClose = document.getElementById("btnDemoClose");

  let currentIndex = 0;

  function isLiveDemoOpen() {
    return Boolean(liveDemoOverlay && liveDemoOverlay.classList.contains("is-open"));
  }

  function syncShellDarkChrome() {
    const isDark = Boolean(
      (slides[currentIndex] && slides[currentIndex].classList.contains("slide-dark")) ||
      isLiveDemoOpen()
    );
    shell.classList.toggle("is-dark-slide", isDark);
  }

  function syncDemoPlayButtonLabel() {
    if (!btnDemoTogglePlay || !liveDemoVideo) return;
    btnDemoTogglePlay.textContent = liveDemoVideo.paused ? "▶ 继续播放" : "⏸ 暂停";
  }

  function openLiveDemoVideo() {
    if (!liveDemoOverlay || !liveDemoVideo) return;
    liveDemoOverlay.classList.add("is-open");
    liveDemoOverlay.setAttribute("aria-hidden", "false");
    syncShellDarkChrome();
    if (liveDemoVideo.ended) {
      try { liveDemoVideo.currentTime = 0; } catch (_) {}
    }
    const p = liveDemoVideo.play();
    if (p && typeof p.catch === "function") {
      p.catch(() => {});
    }
    syncDemoPlayButtonLabel();
  }

  function closeLiveDemoVideo() {
    if (!liveDemoOverlay) return;
    const wasOpen = isLiveDemoOpen();
    if (liveDemoVideo && !liveDemoVideo.paused) {
      try { liveDemoVideo.pause(); } catch (_) {}
    }
    if (!wasOpen) return;
    liveDemoOverlay.classList.remove("is-open");
    liveDemoOverlay.setAttribute("aria-hidden", "true");
    syncDemoPlayButtonLabel();
    syncShellDarkChrome();
  }

  function toggleLiveDemoPlay() {
    if (!liveDemoVideo) return;
    if (liveDemoVideo.paused || liveDemoVideo.ended) {
      if (liveDemoVideo.ended) {
        try { liveDemoVideo.currentTime = 0; } catch (_) {}
      }
      const p = liveDemoVideo.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    } else {
      liveDemoVideo.pause();
    }
    syncDemoPlayButtonLabel();
  }

  btnPlayLiveDemoHero?.addEventListener("click", (e) => {
    e.currentTarget.blur();
    openLiveDemoVideo();
  });
  btnPlayLiveDemoBar?.addEventListener("click", (e) => {
    e.currentTarget.blur();
    openLiveDemoVideo();
  });
  btnDemoTogglePlay?.addEventListener("click", (e) => {
    e.currentTarget.blur();
    toggleLiveDemoPlay();
  });
  btnDemoClose?.addEventListener("click", () => closeLiveDemoVideo());
  liveDemoStage?.addEventListener("click", (e) => {
    if (e.target === liveDemoStage) closeLiveDemoVideo();
  });
  liveDemoVideo?.addEventListener("play", syncDemoPlayButtonLabel);
  liveDemoVideo?.addEventListener("pause", syncDemoPlayButtonLabel);
  liveDemoVideo?.addEventListener("ended", syncDemoPlayButtonLabel);

  // ---------------------------------------------------------------------------
  // 1. Slide Navigation & Hash Sync
  // ---------------------------------------------------------------------------
  function buildDots() {
    dotsWrap.innerHTML = "";
    slides.forEach((_, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "dock-dot";
      btn.setAttribute("aria-label", `跳转到第 ${idx + 1} 页`);
      btn.addEventListener("click", () => goTo(idx));
      dotsWrap.appendChild(btn);
    });
  }

  function updateNotes() {
    const active = slides[currentIndex];
    const num = String(currentIndex + 1).padStart(2, "0");
    notesSlideLabel.textContent = `Slide ${num} / ${String(total).padStart(2, "0")} · 口播提词`;
    notesBody.textContent = active ? (active.getAttribute("data-note") || "") : "";
  }

  function goTo(index, opts) {
    closeLiveDemoVideo();
    const next = Math.max(0, Math.min(total - 1, index));
    const prev = currentIndex;
    currentIndex = next;

    slides.forEach((el, idx) => {
      el.classList.remove("is-active", "is-prev");
      if (idx === currentIndex) {
        el.classList.add("is-active");
      } else if (idx < currentIndex) {
        el.classList.add("is-prev");
      }
    });

    syncShellDarkChrome();

    const num = String(currentIndex + 1).padStart(2, "0");
    const tot = String(total).padStart(2, "0");
    counterEl.textContent = `${num} / ${tot}`;
    progressFill.style.width = `${((currentIndex + 1) / total) * 100}%`;

    Array.from(dotsWrap.children).forEach((dot, idx) => {
      dot.classList.toggle("is-active", idx === currentIndex);
    });

    const slideNum = slides[currentIndex].getAttribute("data-slide");

    if (endgameVideo && prev !== currentIndex && slideNum !== "10") {
      try { endgameVideo.pause(); } catch (_) {}
    }

    if (slideNum === "2") {
      startArchSimulation();
    } else {
      stopArchSimulation();
    }

    if (slideNum === "3") {
      startOsdAutoSweep();
    } else {
      stopOsdAutoSweep();
    }

    if (slideNum === "5") {
      startRoiAutoCycle();
    } else {
      stopRoiAutoCycle();
    }

    if (slideNum === "6") {
      renderBenchmarkBars(currentBenchMetric);
    }

    if (slideNum === "7") {
      startAnomAutoCycle();
    } else {
      stopAnomAutoCycle();
    }

    if (slideNum === "8") {
      requestAnimationFrame(() => drawRoleToolConnectors(currentRole));
      startRoleAutoCycle();
    } else {
      stopRoleAutoCycle();
    }

    updateNotes();

    if (typeof recordSlideTransition === "function") {
      recordSlideTransition(currentIndex + 1);
    }

    if (!opts || !opts.skipHash) {
      const targetHash = `#slide-${currentIndex + 1}`;
      if (window.location.hash !== targetHash) {
        history.replaceState(null, "", targetHash);
      }
    }
  }

  function nextSlide() { goTo(currentIndex + 1); }
  function prevSlide() { goTo(currentIndex - 1); }

  function toggleNotes(force) {
    const open = typeof force === "boolean" ? force : !notesDrawer.classList.contains("is-open");
    notesDrawer.classList.toggle("is-open", open);
    notesDrawer.setAttribute("aria-hidden", open ? "false" : "true");
  }

  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }

  btnPrev.addEventListener("click", prevSlide);
  btnNext.addEventListener("click", nextSlide);
  btnNotes.addEventListener("click", () => toggleNotes());
  btnCloseNotes.addEventListener("click", () => toggleNotes(false));
  btnFullscreen.addEventListener("click", toggleFullscreen);

  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea") return;

    if (e.key === " " && isLiveDemoOpen()) {
      e.preventDefault();
      toggleLiveDemoPlay();
      return;
    }

    if (e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && tag !== "button")) {
      e.preventDefault();
      nextSlide();
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      prevSlide();
    } else if (e.key === "Home") {
      e.preventDefault();
      goTo(0);
    } else if (e.key === "End") {
      e.preventDefault();
      goTo(total - 1);
    } else if (e.key === "n" || e.key === "N") {
      toggleNotes();
    } else if (e.key === "f" || e.key === "F") {
      toggleFullscreen();
    } else if (e.key === "Escape") {
      if (isLiveDemoOpen()) {
        closeLiveDemoVideo();
        return;
      }
      toggleNotes(false);
      closeHttpGuideModal();
    }
  });

  // Touch swipe support
  let touchStartX = null;
  document.addEventListener("touchstart", (e) => {
    if (e.target.closest("#osdSlider")) return;
    touchStartX = e.changedTouches[0].clientX;
  }, { passive: true });

  document.addEventListener("touchend", (e) => {
    if (touchStartX === null) return;
    const dx = e.changedTouches[0].clientX - touchStartX;
    touchStartX = null;
    if (Math.abs(dx) > 55) {
      if (dx < 0) nextSlide();
      else prevSlide();
    }
  }, { passive: true });

  // ---------------------------------------------------------------------------
  // 2. Slide 02 · Live 5-Layer Architecture Flow + Auto-Follow Layer Detail
  // ---------------------------------------------------------------------------
  const archLayersInfo = {
    "1": {
      kicker: "L1 · 感知采集层（M1 抓拍裁剪 · M2 视觉引擎）",
      title: "复用既有 NVR 监控，零新增硬件全馆单卡承载",
      pills: ["M1 定时抽帧 + 按需单座裁剪", "M2 整图 + 4 路高分切片 YOLO11", "Stage-2 无监督背景残差", "临时证据图缓存"]
    },
    "2": {
      kicker: "L2 · 数据与状态融合层（M3 防抖聚合 · M4 预约同步）",
      title: "四表分层存储 + 字段级分权写入，找座毫秒级直读",
      pills: ["① 历史时序库", "② 实时快照库（含 booked_slots）", "③ 静态标签与馆规库", "气象日照定时缓存"]
    },
    "3": {
      kicker: "L3 · 确定性状态机与工具层（M5 异常状态机 · M6 提醒网关）",
      title: "高频判定零 LLM 幻觉，7 大纯 Python 工具角色隔离",
      pills: ["M5 五类异常 + 同区聚类防风暴", "M6 单次幂等提醒与误报致歉", "④ 物理隔离双工单库", "T1–T7 强类型工具集"]
    },
    "4": {
      kicker: "L4 · 智能体规划与中台审核层（M7 调度智能体 · 致远一号）",
      title: "原生 openai SDK 薄外壳，独立无历史中台防越狱",
      pills: ["M7 角色白名单物理隔离", "流式 SSE 多步轨迹可视", "无历史 temp=0 独立报修审核", "随时可迁移校园通用智能体"]
    },
    "5": {
      kicker: "L5 · 交互与人工核验层（双端人机协同）",
      title: "温和引导优先，100% 人工终审权与可撤回复核",
      pills: ["读者端自然语言找座与报修", "信息中心单向只读通知", "馆员工单确认/忽略/误报驳回与撤回", "误报自动致歉与样本回流"]
    }
  };

  const archSvg = document.getElementById("archSvg");
  const archEdgesLayer = document.getElementById("archEdgesLayer");
  const archPacketsLayer = document.getElementById("archPacketsLayer");
  const archDetailKicker = document.getElementById("archDetailKicker");
  const archDetailTitle = document.getElementById("archDetailTitle");
  const archDetailPills = document.getElementById("archDetailPills");
  const sevenModStrip = document.getElementById("sevenModStrip");

  let selectedArchLayer = "1";
  let manualLayerLockUntil = 0;

  function setArchLayer(layerKey, opts) {
    const info = archLayersInfo[String(layerKey)];
    if (!info) return;
    selectedArchLayer = String(layerKey);
    if (opts && opts.manual) {
      manualLayerLockUntil = performance.now() + 9000;
    }

    if (archSvg) {
      archSvg.querySelectorAll(".arch-layer-group").forEach((g) => {
        g.classList.toggle("is-selected", g.getAttribute("data-layer") === selectedArchLayer);
      });
    }
    if (sevenModStrip) {
      sevenModStrip.querySelectorAll(".sm-pill").forEach((pill) => {
        const match = opts && opts.nodeId
          ? pill.getAttribute("data-node") === opts.nodeId
          : pill.getAttribute("data-layer") === selectedArchLayer;
        pill.classList.toggle("is-active", match);
      });
    }
    if (archDetailKicker) archDetailKicker.textContent = info.kicker;
    if (archDetailTitle) archDetailTitle.textContent = info.title;
    if (archDetailPills) {
      archDetailPills.innerHTML = "";
      info.pills.forEach((p) => {
        const sp = document.createElement("span");
        sp.textContent = p;
        archDetailPills.appendChild(sp);
      });
    }
  }

  // Exact node bounding geometry extracted from SVG <rect> elements
  const archNodeMap = {};
  const archEdgeEls = {}; // key "A->B" => SVGPathElement

  function initArchGraph() {
    if (!archSvg || !archEdgesLayer) return;

    archSvg.querySelectorAll(".arch-node").forEach((g) => {
      const id = g.getAttribute("data-id");
      const r = g.querySelector("rect");
      if (!id || !r) return;
      const x = parseFloat(r.getAttribute("x"));
      const y = parseFloat(r.getAttribute("y"));
      const w = parseFloat(r.getAttribute("width"));
      const h = parseFloat(r.getAttribute("height"));
      archNodeMap[id] = {
        id,
        el: g,
        layer: g.getAttribute("data-layer") || "1",
        x, y, w, h,
        cx: x + w / 2,
        cy: y + h / 2
      };
      g.addEventListener("click", (e) => {
        e.stopPropagation();
        setArchLayer(archNodeMap[id].layer, { manual: true, nodeId: id });
        flashSpotlight(id);
      });
    });

    archSvg.querySelectorAll(".arch-layer-group").forEach((g) => {
      g.addEventListener("click", () => {
        setArchLayer(g.getAttribute("data-layer"), { manual: true });
      });
    });

    if (sevenModStrip) {
      sevenModStrip.addEventListener("click", (e) => {
        const btn = e.target.closest(".sm-pill");
        if (!btn) return;
        const lyr = btn.getAttribute("data-layer");
        const nid = btn.getAttribute("data-node");
        setArchLayer(lyr, { manual: true, nodeId: nid });
        if (nid) flashSpotlight(nid);
      });
    }

    function anchor(id, side, offsetRatio) {
      const n = archNodeMap[id];
      const off = offsetRatio || 0;
      if (side === "right") return [n.x + n.w, n.cy + off * n.h];
      if (side === "left") return [n.x, n.cy + off * n.h];
      if (side === "top") return [n.cx + off * n.w, n.y];
      return [n.cx + off * n.w, n.y + n.h];
    }

    function makeCurve(p1, p2, c1, c2) {
      return `M ${p1[0].toFixed(1)} ${p1[1].toFixed(1)} C ${c1[0].toFixed(1)} ${c1[1].toFixed(1)}, ${c2[0].toFixed(1)} ${c2[1].toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
    }

    function addEdge(from, to, d, opts) {
      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("class", "arch-edge" + (opts && opts.dashed ? " is-dashed" : ""));
      path.setAttribute("marker-end", "url(#arr-muted)");
      archEdgesLayer.appendChild(path);
      archEdgeEls[`${from}->${to}`] = path;
      if (opts && opts.bi) {
        // Store reverse lookup referencing same visual path with reverse flag
        archEdgeEls[`${to}->${from}`] = { path, reverse: true };
      }
    }

    function straightOrElbow(from, fSide, to, tSide, opts) {
      const p1 = anchor(from, fSide, opts && opts.fOff);
      const p2 = anchor(to, tSide, opts && opts.tOff);
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      let c1, c2;
      if ((fSide === "right" || fSide === "left") && (tSide === "left" || tSide === "right")) {
        const bend = Math.max(18, Math.abs(dx) * 0.45);
        c1 = [p1[0] + (fSide === "right" ? bend : -bend), p1[1]];
        c2 = [p2[0] + (tSide === "left" ? -bend : bend), p2[1]];
      } else {
        const bend = Math.max(18, Math.abs(dy) * 0.48);
        c1 = [p1[0], p1[1] + (fSide === "bottom" ? bend : -bend)];
        c2 = [p2[0], p2[1] + (tSide === "top" ? -bend : bend)];
      }
      addEdge(from, to, makeCurve(p1, p2, c1, c2), opts);
    }

    // L1 internal
    straightOrElbow("CAM", "right", "CAP", "left");
    straightOrElbow("CAP", "right", "DET", "left");
    // CAP -> IMG clean overhead arc
    const pCapTop = anchor("CAP", "top", 0.12);
    const pImgTop = anchor("IMG", "top", -0.1);
    addEdge("CAP", "IMG", `M ${pCapTop[0]} ${pCapTop[1]} C ${pCapTop[0]} 18, ${pImgTop[0]} 18, ${pImgTop[0]} ${pImgTop[1]}`);

    // L1 -> L2
    const pDetBot = anchor("DET", "bottom", 0.28);
    const pHisTop = anchor("HIS", "top", 0);
    addEdge("DET", "HIS", `M ${pDetBot[0]} ${pDetBot[1]} C ${pDetBot[0]} 106, ${pHisTop[0]} 106, ${pHisTop[0]} ${pHisTop[1]}`);

    // L2 internal
    straightOrElbow("HIS", "left", "AGG", "right");
    straightOrElbow("AGG", "left", "CUR", "right");
    straightOrElbow("JWB", "right", "SYNC", "left");
    straightOrElbow("SYNC", "right", "CUR", "left");

    // L2 -> L3
    const pCurRule = anchor("CUR", "bottom", -0.35);
    const pRuleTop = anchor("RULE", "top", 0.2);
    addEdge("CUR", "RULE", `M ${pCurRule[0]} ${pCurRule[1]} C ${pCurRule[0]} 236, ${pRuleTop[0]} 236, ${pRuleTop[0]} ${pRuleTop[1]}`);

    // RULE -.-> CAP (left-edge feedback loop for Anomaly 5 / evidence crop)
    const pRuleLeft = anchor("RULE", "left", 0);
    const pCapBot = anchor("CAP", "bottom", -0.25);
    addEdge(
      "RULE", "CAP",
      `M ${pRuleLeft[0]} ${pRuleLeft[1]} C 14 ${pRuleLeft[1]}, 14 96, ${pCapBot[0]} 96 L ${pCapBot[0]} ${pCapBot[1]}`,
      { dashed: true }
    );

    // IMG -> T5 (right-to-mid clean drop along x=806 then into T5? Better: drop via x=678? Actually route x=798 -> y=244 -> x=240 -> T5)
    const pImgBot = anchor("IMG", "bottom", 0.25);
    const pT5Top = anchor("T5", "top", 0.2);
    addEdge(
      "IMG", "T5",
      `M ${pImgBot[0]} ${pImgBot[1]} C ${pImgBot[0]} 100, 270 100, 270 246 C 270 330, ${pT5Top[0]} 330, ${pT5Top[0]} ${pT5Top[1]}`,
      { dashed: true }
    );

    // RULE -> T4, RULE -> T5
    straightOrElbow("RULE", "bottom", "T4", "top", { fOff: -0.28 });
    straightOrElbow("RULE", "bottom", "T5", "top", { fOff: 0.12 });

    // T5 -> LOG, T7 -> LOG
    const pT5R = anchor("T5", "top", 0.35);
    const pLogL = anchor("LOG", "left", 0.15);
    addEdge("T5", "LOG", `M ${pT5R[0]} ${pT5R[1]} C ${pT5R[0]} 332, 470 306, ${pLogL[0]} ${pLogL[1]}`);
    straightOrElbow("T7", "top", "LOG", "bottom", { tOff: -0.25 });

    // Data reads into tools
    straightOrElbow("CUR", "bottom", "T1", "top", { fOff: -0.1, tOff: -0.2, bi: true });
    straightOrElbow("ENV", "bottom", "T1", "top", { fOff: -0.15, tOff: 0.15, bi: true });
    straightOrElbow("WTH", "bottom", "T3", "top", { fOff: -0.2, tOff: 0.05, bi: true });
    straightOrElbow("HIS", "bottom", "T2", "top", { fOff: -0.1, tOff: 0.15, bi: true });
    straightOrElbow("LOG", "bottom", "T2", "top", { fOff: -0.05, tOff: -0.15, bi: true });
    straightOrElbow("CUR", "bottom", "T6", "top", { fOff: 0.35, tOff: -0.2, bi: true });
    straightOrElbow("LOG", "bottom", "T6", "top", { fOff: 0.3, tOff: 0.15, bi: true });

    // L4 AGENT <-> Tools
    straightOrElbow("AGENT", "top", "T1", "bottom", { fOff: -0.15, bi: true });
    straightOrElbow("AGENT", "top", "T3", "bottom", { fOff: 0.15, bi: true });
    straightOrElbow("AGENT", "top", "T7", "bottom", { fOff: 0.38, bi: true });
    straightOrElbow("AGENT", "top", "T2", "bottom", { fOff: 0.45, bi: true });
    straightOrElbow("AGENT", "top", "T6", "bottom", { fOff: 0.48, bi: true });

    // T7 -.-> MOD (independent moderation)
    straightOrElbow("T7", "bottom", "MOD", "top", { fOff: 0.2, tOff: -0.15, dashed: true, bi: true });

    // L5 <-> L4
    straightOrElbow("USER", "top", "AGENT", "bottom", { fOff: 0.1, tOff: -0.25, bi: true });
    straightOrElbow("ADMIN", "top", "AGENT", "bottom", { fOff: -0.22, tOff: 0.25, bi: true });

    // T4 -> USER (direct one-way reminder left lane)
    const pT4Bot = anchor("T4", "bottom", 0);
    const pUserTopL = anchor("USER", "top", -0.36);
    addEdge("T4", "USER", `M ${pT4Bot[0]} ${pT4Bot[1]} C ${pT4Bot[0]} 490, ${pUserTopL[0]} 490, ${pUserTopL[0]} ${pUserTopL[1]}`);

    // ADMIN -> LOG (human review right lane)
    const pAdminRight = anchor("ADMIN", "right", 0);
    const pLogRight = anchor("LOG", "right", 0);
    addEdge(
      "ADMIN", "LOG",
      `M ${pAdminRight[0]} ${pAdminRight[1]} C 808 ${pAdminRight[1]}, 808 ${pLogRight[1]}, ${pLogRight[0]} ${pLogRight[1]}`,
      { bi: true }
    );
  }

  let spotlightTimer = null;
  function flashSpotlight(nodeId) {
    Object.values(archNodeMap).forEach((n) => n.el.classList.remove("is-spotlight"));
    const n = archNodeMap[nodeId];
    if (!n) return;
    n.el.classList.add("is-spotlight");
    clearTimeout(spotlightTimer);
    spotlightTimer = setTimeout(() => n.el.classList.remove("is-spotlight"), 2600);
  }

  // Concurrent randomized multi-stream packet runners
  const VISION_ROUTES = [
    ["CAM", "CAP", "DET", "HIS", "AGG", "CUR", "RULE"],
    ["CAM", "CAP", "DET", "HIS", "AGG", "CUR", "RULE", "T4", "USER"],
    ["CAM", "CAP", "DET", "HIS", "AGG", "CUR", "RULE", "CAP", "IMG", "T5", "LOG", "ADMIN"]
  ];

  const READER_ROUTES = [
    ["USER", "AGENT", "T1", "CUR", "T1", "AGENT", "USER"],
    ["USER", "AGENT", "T3", "WTH", "T3", "AGENT", "T1", "ENV", "T1", "AGENT", "USER"],
    ["USER", "AGENT", "T7", "MOD", "T7", "LOG"]
  ];

  const OPS_ROUTES = [
    ["JWB", "SYNC", "CUR", "RULE"],
    ["ADMIN", "AGENT", "T6", "CUR", "T6", "AGENT", "ADMIN"],
    ["ADMIN", "AGENT", "T2", "HIS", "T2", "AGENT", "ADMIN"],
    ["ADMIN", "LOG"]
  ];

  function createPacketRunner(cfg) {
    const g = document.createElementNS(SVG_NS, "g");
    const halo = document.createElementNS(SVG_NS, "circle");
    halo.setAttribute("r", "9.5");
    halo.setAttribute("fill", cfg.color);
    halo.setAttribute("opacity", "0.22");
    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("r", "4.8");
    dot.setAttribute("fill", cfg.color);
    dot.setAttribute("stroke", "#FFFFFF");
    dot.setAttribute("stroke-width", "1.6");
    dot.setAttribute("filter", "url(#pkt-glow)");
    g.appendChild(halo);
    g.appendChild(dot);
    g.style.display = "none";
    if (archPacketsLayer) archPacketsLayer.appendChild(g);

    return {
      cfg,
      g,
      route: [],
      segIdx: 0,
      segStart: 0,
      segDuration: cfg.stepMs,
      cooldownUntil: 0,
      lastRouteIdx: -1,
      activeEdgeEl: null,
      activeNodeEl: null
    };
  }

  let runners = [];
  let archRafId = null;

  function pickNextRoute(runner) {
    const list = runner.cfg.routes;
    let idx = Math.floor(Math.random() * list.length);
    if (list.length > 1 && idx === runner.lastRouteIdx) {
      idx = (idx + 1) % list.length;
    }
    runner.lastRouteIdx = idx;
    runner.route = list[idx];
    runner.segIdx = 0;
  }

  function clearRunnerHighlights(runner) {
    if (runner.activeEdgeEl) {
      runner.activeEdgeEl.classList.remove(`is-lit-${runner.cfg.cls}`);
      runner.activeEdgeEl = null;
    }
    if (runner.activeNodeEl) {
      runner.activeNodeEl.classList.remove(`is-hit-${runner.cfg.cls}`);
      runner.activeNodeEl = null;
    }
  }

  function stepArchSimulation(now) {
    runners.forEach((runner) => {
      if (now < runner.cooldownUntil) {
        runner.g.style.display = "none";
        clearRunnerHighlights(runner);
        return;
      }

      if (!runner.route.length) {
        pickNextRoute(runner);
        runner.segStart = now;
      }

      const fromId = runner.route[runner.segIdx];
      const toId = runner.route[runner.segIdx + 1];
      const entry = archEdgeEls[`${fromId}->${toId}`];

      if (!entry) {
        runner.route = [];
        runner.cooldownUntil = now + 500;
        return;
      }

      const pathEl = entry.path || entry;
      const reverse = Boolean(entry.reverse);
      const totalLen = pathEl.getTotalLength();
      const dur = Math.max(420, Math.min(1050, (totalLen / 160) * runner.cfg.stepMs));
      const t = (now - runner.segStart) / dur;

      if (t >= 1) {
        // Reached destination node
        const destNode = archNodeMap[toId];
        if (destNode) {
          if (runner.activeNodeEl && runner.activeNodeEl !== destNode.el) {
            runner.activeNodeEl.classList.remove(`is-hit-${runner.cfg.cls}`);
          }
          destNode.el.classList.add(`is-hit-${runner.cfg.cls}`);
          runner.activeNodeEl = destNode.el;

          // Vision stream auto-drives the bottom-right layer detail card!
          if (runner.cfg.drivesDetail && now >= manualLayerLockUntil) {
            setArchLayer(destNode.layer, { manual: false });
          }
        }

        runner.segIdx += 1;
        runner.segStart = now;
        if (runner.segIdx >= runner.route.length - 1) {
          runner.route = [];
          runner.cooldownUntil = now + runner.cfg.pauseMs + Math.random() * 500;
        }
        return;
      }

      // Move smoothly along SVG path
      const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      const dist = reverse ? totalLen * (1 - eased) : totalLen * eased;
      const pt = pathEl.getPointAtLength(dist);
      runner.g.style.display = "";
      runner.g.setAttribute("transform", `translate(${pt.x.toFixed(1)}, ${pt.y.toFixed(1)})`);

      // Highlight source node at start of first segment
      if (runner.segIdx === 0 && t < 0.25) {
        const srcNode = archNodeMap[fromId];
        if (srcNode) {
          srcNode.el.classList.add(`is-hit-${runner.cfg.cls}`);
          runner.activeNodeEl = srcNode.el;
          if (runner.cfg.drivesDetail && now >= manualLayerLockUntil) {
            setArchLayer(srcNode.layer, { manual: false });
          }
        }
      }

      if (runner.activeEdgeEl !== pathEl) {
        if (runner.activeEdgeEl) {
          runner.activeEdgeEl.classList.remove(`is-lit-${runner.cfg.cls}`);
        }
        pathEl.classList.add(`is-lit-${runner.cfg.cls}`);
        runner.activeEdgeEl = pathEl;
      }
    });

    archRafId = requestAnimationFrame(stepArchSimulation);
  }

  function startArchSimulation() {
    if (!archSvg || archRafId !== null) return;
    if (!runners.length) {
      runners = [
        createPacketRunner({ color: "#A6192E", cls: "red", routes: VISION_ROUTES, stepMs: 740, pauseMs: 700, drivesDetail: true }),
        createPacketRunner({ color: "#1A56DB", cls: "blue", routes: READER_ROUTES, stepMs: 680, pauseMs: 850, drivesDetail: false }),
        createPacketRunner({ color: "#0E9F6E", cls: "green", routes: OPS_ROUTES, stepMs: 780, pauseMs: 1100, drivesDetail: false })
      ];
      const now = performance.now();
      runners[0].cooldownUntil = now + 80;
      runners[1].cooldownUntil = now + 350;
      runners[2].cooldownUntil = now + 750;
    }
    archRafId = requestAnimationFrame(stepArchSimulation);
  }

  function stopArchSimulation() {
    if (archRafId !== null) {
      cancelAnimationFrame(archRafId);
      archRafId = null;
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Slide 03 · Auto Right-to-Left OSD Watermark Wipe Loop + Manual Drag
  // ---------------------------------------------------------------------------
  const osdSlider = document.getElementById("osdSlider");
  const osdBeforeWrap = document.getElementById("osdBeforeWrap");
  const osdHandle = document.getElementById("osdHandle");

  let osdRafId = null;
  let osdManualPauseUntil = 0;
  let osdCycleStart = 0;

  function setOsdSliderPct(pct) {
    if (!osdBeforeWrap || !osdHandle) return;
    const clamped = Math.max(3, Math.min(97, pct));
    osdBeforeWrap.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    osdHandle.style.left = `${clamped}%`;
    osdHandle.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function stepOsdAutoSweep(now) {
    if (now >= osdManualPauseUntil) {
      // Total loop: 0.7s hold right (watermarked) -> 2.4s smooth right-to-left wipe -> 1.1s hold left (clean) -> quick reset
      const HOLD_RIGHT = 700;
      const SWEEP = 2400;
      const HOLD_LEFT = 1100;
      const RESET = 320;
      const CYCLE = HOLD_RIGHT + SWEEP + HOLD_LEFT + RESET;
      if (!osdCycleStart) osdCycleStart = now;
      const elapsed = (now - osdCycleStart) % CYCLE;

      if (elapsed < HOLD_RIGHT) {
        setOsdSliderPct(96);
      } else if (elapsed < HOLD_RIGHT + SWEEP) {
        const p = (elapsed - HOLD_RIGHT) / SWEEP;
        const eased = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
        setOsdSliderPct(96 - eased * 92);
      } else if (elapsed < HOLD_RIGHT + SWEEP + HOLD_LEFT) {
        setOsdSliderPct(4);
      } else {
        const p = (elapsed - HOLD_RIGHT - SWEEP - HOLD_LEFT) / RESET;
        setOsdSliderPct(4 + p * 92);
      }
    }
    osdRafId = requestAnimationFrame(stepOsdAutoSweep);
  }

  function startOsdAutoSweep() {
    if (!osdSlider || osdRafId !== null) return;
    osdCycleStart = performance.now();
    osdRafId = requestAnimationFrame(stepOsdAutoSweep);
  }

  function stopOsdAutoSweep() {
    if (osdRafId !== null) {
      cancelAnimationFrame(osdRafId);
      osdRafId = null;
    }
  }

  if (osdSlider && osdBeforeWrap && osdHandle) {
    let dragging = false;

    function updateFromClientX(clientX) {
      const rect = osdSlider.getBoundingClientRect();
      if (!rect.width) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setOsdSliderPct(pct);
    }

    osdSlider.addEventListener("pointerdown", (e) => {
      dragging = true;
      osdManualPauseUntil = performance.now() + 4500;
      osdSlider.setPointerCapture?.(e.pointerId);
      updateFromClientX(e.clientX);
    });
    osdSlider.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      osdManualPauseUntil = performance.now() + 4500;
      updateFromClientX(e.clientX);
    });
    const endDrag = () => {
      dragging = false;
      osdManualPauseUntil = performance.now() + 3500;
      osdCycleStart = performance.now() + 3500;
    };
    osdSlider.addEventListener("pointerup", endDrag);
    osdSlider.addEventListener("pointercancel", endDrag);
    osdHandle.addEventListener("keydown", (e) => {
      const cur = Number(osdHandle.getAttribute("aria-valuenow") || "50");
      if (e.key === "ArrowLeft") {
        e.stopPropagation();
        osdManualPauseUntil = performance.now() + 4000;
        setOsdSliderPct(cur - 5);
      }
      if (e.key === "ArrowRight") {
        e.stopPropagation();
        osdManualPauseUntil = performance.now() + 4000;
        setOsdSliderPct(cur + 5);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 4. Slide 05 · ROI Evolution Auto-Cycle (v1 -> 6x -> v9 -> XFT, 5s each)
  // ---------------------------------------------------------------------------
  const roiPhotoTabs = document.getElementById("roiPhotoTabs");
  const roiPhotoImg = document.getElementById("roiPhotoImg");
  const roiPhotoCap = document.getElementById("roiPhotoCap");
  const roiTabList = roiPhotoTabs ? Array.from(roiPhotoTabs.querySelectorAll(".stage-tab")) : [];
  let roiCurrentIdx = 0;
  let roiCycleTimer = null;
  let roiManualLocked = false;

  function activateRoiTab(idx) {
    if (!roiTabList.length || !roiPhotoImg || !roiPhotoCap) return;
    roiCurrentIdx = ((idx % roiTabList.length) + roiTabList.length) % roiTabList.length;
    roiTabList.forEach((el, i) => {
      el.classList.remove("is-active");
      if (i === roiCurrentIdx) {
        // Force reflow so the 5s progress hairline restarts cleanly while auto-cycling
        void el.offsetWidth;
        el.classList.add("is-active");
        roiPhotoImg.src = el.getAttribute("data-img") || "";
        roiPhotoCap.textContent = el.getAttribute("data-cap") || "";
      }
    });
  }

  function scheduleNextRoiStep() {
    clearTimeout(roiCycleTimer);
    if (roiManualLocked) return;
    roiCycleTimer = setTimeout(() => {
      if (roiManualLocked) return;
      activateRoiTab(roiCurrentIdx + 1);
      scheduleNextRoiStep();
    }, 5000);
  }

  function startRoiAutoCycle() {
    if (!roiTabList.length) return;
    if (roiManualLocked) return;
    activateRoiTab(0);
    scheduleNextRoiStep();
  }

  function stopRoiAutoCycle() {
    clearTimeout(roiCycleTimer);
    roiCycleTimer = null;
  }

  if (roiPhotoTabs) {
    roiPhotoTabs.addEventListener("click", (e) => {
      const tab = e.target.closest(".stage-tab");
      if (!tab) return;
      const idx = roiTabList.indexOf(tab);
      if (idx === -1) return;
      roiManualLocked = true;
      stopRoiAutoCycle();
      roiPhotoTabs.classList.add("is-manual-locked");
      activateRoiTab(idx);
    });
  }

  // ---------------------------------------------------------------------------
  // 5. Slide 06 · 7-Model Benchmark Bars (18,025 Human GT Samples)
  // ---------------------------------------------------------------------------
  const benchData = [
    { key: "n", label: "YOLO11n", ft: false, all: 90.12, core: 93.30, full: 93.16, speed: 189.8 },
    { key: "s", label: "YOLO11s", ft: false, all: 91.16, core: 95.30, full: 95.20, speed: 364.5 },
    { key: "m", label: "YOLO11m", ft: false, all: 91.44, core: 95.48, full: 95.36, speed: 779.8 },
    { key: "l", label: "YOLO11l", ft: false, all: 91.73, core: 96.15, full: 96.04, speed: 879.1 },
    { key: "x", label: "YOLO11x", ft: false, all: 92.72, core: 97.58, full: 97.46, speed: 1985.4 },
    { key: "sft", label: "sft", ft: true, all: 93.58, core: 96.93, full: 97.01, speed: 433.6 },
    { key: "xft", label: "xft", ft: true, all: 94.65, core: 97.63, full: 97.70, speed: 1709.1 }
  ];

  let currentBenchMetric = "all";
  const benchBars = document.getElementById("benchBars");
  const benchMetricTabs = document.getElementById("benchMetricTabs");

  function renderBenchmarkBars(metric) {
    if (!benchBars) return;
    currentBenchMetric = metric;
    benchBars.innerHTML = "";
    const isSpeed = metric === "speed";

    benchData.forEach((item) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      if (item.key === "sft") row.classList.add("is-sft");
      if (item.key === "xft") row.classList.add("is-xft");

      const nameEl = document.createElement("div");
      nameEl.className = "bar-name";
      nameEl.textContent = item.label;
      if (item.ft) {
        const tag = document.createElement("span");
        tag.className = "bar-ft-tag";
        tag.textContent = "微调";
        nameEl.appendChild(tag);
      }

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = "0%";
      track.appendChild(fill);

      const valEl = document.createElement("div");
      valEl.className = "bar-val";
      valEl.textContent = isSpeed ? `${Math.round(item.speed)} ms` : `${item[metric].toFixed(1)}%`;

      row.appendChild(nameEl);
      row.appendChild(track);
      row.appendChild(valEl);
      benchBars.appendChild(row);

      let pct = 0;
      if (isSpeed) {
        pct = Math.max(10, (item.speed / 2100) * 100);
      } else {
        pct = Math.max(18, ((item[metric] - 84) / 16) * 100);
      }
      requestAnimationFrame(() => {
        fill.style.width = `${Math.min(100, pct)}%`;
      });
    });
  }

  if (benchMetricTabs) {
    benchMetricTabs.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      benchMetricTabs.querySelectorAll(".seg-btn").forEach((el) => {
        el.classList.toggle("is-active", el === btn);
      });
      renderBenchmarkBars(btn.getAttribute("data-metric") || "all");
    });
  }

  // ---------------------------------------------------------------------------
  // 6. Slide 07 · 5-Anomaly Auto-Cycle (1 -> 5, 4s each) + HITL Track Sync
  // ---------------------------------------------------------------------------
  const anomConfigs = {
    "1": {
      text: "当前聚焦：异常 1 · 人占座与新约霸座冲突 — 无冲突时仅计入态势大屏低优提示不打扰；一旦发生他人新约冲突（vision_state_since < reservation_created_at）直接高优推送馆员核验。",
      steps: [3, 4]
    },
    "2": {
      text: "当前聚焦：异常 2 · 物品占座（无约留物） — 空闲座位仅遗留物品持续满 15 分钟（且不在异常 5 冷却窗内）直接附单座原图推送馆员终审；若期间发生新预约立即升级高优冲突。",
      steps: [3, 4]
    },
    "3": {
      text: "当前聚焦：异常 3 · 预约未使用（签完空座） — 按交集时长 now - max(unoccupied_since, booking_status_since) ≥ 45 分钟发单次温和提醒，宽限期回座自动消警，超时转馆员（PARTIAL 座降级提示现场确认）。",
      steps: [1, 2, 3, 4]
    },
    "4": {
      text: "当前聚焦：异常 4 · 长时间离座（签完留物） — 已签到且桌面仅物品合并连续无人满 45 分钟，发单次只读温和提醒；宽限期回座或点暂离自动消警，超时交棒馆员，绝不自动扣分。",
      steps: [1, 2, 3, 4]
    },
    "5": {
      text: "当前聚焦：异常 5 · 离开未暂离 / 遗留物品 — 捕获释座或跨人换单（user_hash 排除本人续约）后桌面留物，经延迟复核确认后立即发双义提醒，若有新预约同步通知并建协助暂存工单。",
      steps: [1, 2, 3, 4]
    }
  };

  const anomSelector = document.getElementById("anomSelector");
  const anomDetailBar = document.getElementById("anomDetailBar");
  const hitlTrack = document.getElementById("hitlTrack");
  const anomChipList = anomSelector ? Array.from(anomSelector.querySelectorAll(".anom-chip")) : [];
  let anomCurrentIdx = 0;
  let anomCycleTimer = null;

  function activateAnomByIdx(idx) {
    if (!anomChipList.length) return;
    anomCurrentIdx = ((idx % anomChipList.length) + anomChipList.length) % anomChipList.length;
    const chip = anomChipList[anomCurrentIdx];
    const code = chip.getAttribute("data-anom") || "1";
    const cfg = anomConfigs[code];

    anomChipList.forEach((el, i) => {
      el.classList.remove("is-active");
      if (i === anomCurrentIdx) {
        void el.offsetWidth;
        el.classList.add("is-active");
      }
    });

    if (anomDetailBar && cfg) {
      anomDetailBar.textContent = cfg.text;
    }

    if (hitlTrack && cfg) {
      hitlTrack.querySelectorAll(".ht-step").forEach((stepEl) => {
        const s = Number(stepEl.getAttribute("data-step") || "0");
        stepEl.classList.toggle("is-dim", !cfg.steps.includes(s));
      });
    }
  }

  function scheduleNextAnom() {
    clearTimeout(anomCycleTimer);
    anomCycleTimer = setTimeout(() => {
      activateAnomByIdx(anomCurrentIdx + 1);
      scheduleNextAnom();
    }, 4000);
  }

  function startAnomAutoCycle() {
    if (!anomChipList.length) return;
    activateAnomByIdx(0);
    scheduleNextAnom();
  }

  function stopAnomAutoCycle() {
    clearTimeout(anomCycleTimer);
    anomCycleTimer = null;
  }

  if (anomSelector) {
    anomSelector.addEventListener("click", (e) => {
      const chip = e.target.closest(".anom-chip");
      if (!chip) return;
      const idx = anomChipList.indexOf(chip);
      if (idx === -1) return;
      activateAnomByIdx(idx);
      scheduleNextAnom();
    });
  }

  // ---------------------------------------------------------------------------
  // 7. Slide 08 · 3-Role x 7-Tool Physical Isolation + Solid/Dashed SVG Links
  // ---------------------------------------------------------------------------
  const agentMatrixLayout = document.getElementById("agentMatrixLayout");
  const roleToolSvg = document.getElementById("roleToolSvg");
  const roleSelector = document.getElementById("roleSelector");
  const toolsGrid = document.getElementById("toolsGrid");

  const ROLE_TOOL_LINKS = [
    { role: "reader", tool: "T1" },
    { role: "reader", tool: "T3" },
    { role: "reader", tool: "T7" },
    { role: "librarian", tool: "T1" },
    { role: "librarian", tool: "T3" },
    { role: "librarian", tool: "T2" },
    { role: "librarian", tool: "T6" },
    { role: "system", tool: "T2" },
    { role: "system", tool: "T6" },
    { role: "system", tool: "T4" },
    { role: "system", tool: "T5" }
  ];

  const ALL_ROLES = ["reader", "librarian", "system"];
  let currentRole = "reader";
  let roleCycleTimer = null;
  let roleManualLocked = false;

  function drawRoleToolConnectors(activeRole) {
    if (!agentMatrixLayout || !roleToolSvg || !roleSelector || !toolsGrid) return;
    const base = agentMatrixLayout.getBoundingClientRect();
    if (!base.width || !base.height) return;

    roleToolSvg.setAttribute("viewBox", `0 0 ${base.width.toFixed(1)} ${base.height.toFixed(1)}`);
    roleToolSvg.innerHTML = "";

    const roleRects = {};
    roleSelector.querySelectorAll(".role-card").forEach((el) => {
      const r = el.getBoundingClientRect();
      roleRects[el.getAttribute("data-role")] = {
        x: r.right - base.left,
        cy: r.top - base.top + r.height / 2,
        h: r.height
      };
    });

    const toolRects = {};
    toolsGrid.querySelectorAll(".tool-box").forEach((el) => {
      const r = el.getBoundingClientRect();
      toolRects[el.getAttribute("data-tool")] = {
        x: r.left - base.left,
        cy: r.top - base.top + r.height / 2
      };
    });

    // Draw inactive (dashed) connections first, then active (solid) on top so solid lines stay razor-sharp
    const ordered = [
      ...ROLE_TOOL_LINKS.filter((l) => l.role !== activeRole),
      ...ROLE_TOOL_LINKS.filter((l) => l.role === activeRole)
    ];

    // Slight vertical fan-out on each role's right edge so outgoing curves separate gracefully
    const roleFans = { reader: ["T1", "T3", "T7"], librarian: ["T1", "T3", "T2", "T6"], system: ["T2", "T6", "T4", "T5"] };

    ordered.forEach((link) => {
      const rr = roleRects[link.role];
      const tr = toolRects[link.tool];
      if (!rr || !tr) return;

      const fan = roleFans[link.role] || [];
      const fanIdx = fan.indexOf(link.tool);
      const fanOffset = fan.length > 1
        ? ((fanIdx / (fan.length - 1)) - 0.5) * Math.min(44, rr.h * 0.36)
        : 0;

      const x1 = rr.x;
      const y1 = rr.cy + fanOffset;
      const x2 = tr.x;
      const y2 = tr.cy;
      const dx = Math.max(32, (x2 - x1) * 0.52);

      const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
      const isActive = link.role === activeRole;

      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute("d", d);
      path.setAttribute("class", `rt-link c-${link.role}` + (isActive ? " is-solid" : ""));
      roleToolSvg.appendChild(path);

      // Clean anchor dots at both ends for active solid lines (and tiny subtle dots for dashed)
      [[x1, y1], [x2, y2]].forEach(([cx, cy]) => {
        const c = document.createElementNS(SVG_NS, "circle");
        c.setAttribute("cx", cx.toFixed(1));
        c.setAttribute("cy", cy.toFixed(1));
        c.setAttribute("r", isActive ? "3.8" : "2.3");
        c.setAttribute("class", `rt-dot c-${link.role}` + (isActive ? " is-solid" : ""));
        roleToolSvg.appendChild(c);
      });
    });
  }

  function selectRole(role) {
    currentRole = role;
    if (!roleSelector || !toolsGrid) return;
    roleSelector.querySelectorAll(".role-card").forEach((el) => {
      el.classList.remove("is-active");
      if (el.getAttribute("data-role") === role) {
        void el.offsetWidth;
        el.classList.add("is-active");
      }
    });
    toolsGrid.querySelectorAll(".tool-box").forEach((box) => {
      const roles = (box.getAttribute("data-roles") || "").split(",");
      box.classList.toggle("is-on", roles.includes(role));
    });
    drawRoleToolConnectors(role);
  }

  function scheduleNextRole() {
    clearTimeout(roleCycleTimer);
    if (roleManualLocked) return;
    roleCycleTimer = setTimeout(() => {
      if (roleManualLocked) return;
      const idx = ALL_ROLES.indexOf(currentRole);
      const next = ALL_ROLES[(idx + 1) % ALL_ROLES.length] || "reader";
      selectRole(next);
      scheduleNextRole();
    }, 5000);
  }

  function startRoleAutoCycle() {
    if (roleManualLocked) return;
    selectRole("reader");
    scheduleNextRole();
  }

  function stopRoleAutoCycle() {
    clearTimeout(roleCycleTimer);
    roleCycleTimer = null;
  }

  if (roleSelector && toolsGrid) {
    roleSelector.addEventListener("click", (e) => {
      const card = e.target.closest(".role-card");
      if (!card) return;
      roleManualLocked = true;
      stopRoleAutoCycle();
      roleSelector.classList.add("is-manual-locked");
      selectRole(card.getAttribute("data-role") || "reader");
    });
  }

  window.addEventListener("resize", () => {
    if (slides[currentIndex] && slides[currentIndex].getAttribute("data-slide") === "8") {
      drawRoleToolConnectors(currentRole);
    }
  });

  // ---------------------------------------------------------------------------
  // 8. Top-Right Rehearsal Timer + Screen/Audio/(Optional Camera) Recorder
  //    Synced live with /setting switches; auto-stops at 10:00 (600s)
  // ---------------------------------------------------------------------------
  const MAX_RECORD_SEC = 600;
  const CHUNK_FLUSH_INTERVAL_MS = 15000;

  const timerHudEl = document.getElementById("rehearsalTimer");
  const timerClockEl = document.getElementById("timerClock");
  const timerBadgeEl = document.getElementById("timerBadge");
  const btnRecordTimer = document.getElementById("btnRecordTimer");
  const recBtnTextEl = document.getElementById("recBtnText");
  const recToastEl = document.getElementById("recToast");
  const recHttpGuideEl = document.getElementById("recHttpGuide");
  const recOriginCodeEl = document.getElementById("recOriginCode");
  const recOriginCopyTextEl = document.getElementById("recOriginCopyText");
  const btnCloseRecGuide = document.getElementById("btnCloseRecGuide");
  const btnCopyOrigin = document.getElementById("btnCopyOrigin");
  const btnTimerOnlyFallback = document.getElementById("btnTimerOnlyFallback");

  const recSettings = {
    enabled: false, // fail-closed until /api/settings/public returns
    screenEnabled: true,
    audioEnabled: true,
    cameraEnabled: true,
    loaded: false,
  };

  function wantsAnyMediaCapture() {
    return Boolean(recSettings.screenEnabled || recSettings.audioEnabled || recSettings.cameraEnabled);
  }

  const recState = {
    active: false,
    mode: "idle", // "idle" | "starting" | "recording" | "timer_only" | "uploading"
    stopping: false,
    startedAtMs: 0,
    elapsedSec: 0,
    tickInterval: null,
    autoStopTimeout: null,
    sessionId: null,
    uploadToken: null,
    chunkSizeBytes: 5 * 1024 * 1024,
    hasAudio: false,
    hasCamera: false,
    displayStream: null,
    userStream: null,
    audioCtx: null,
    screenRecorder: null,
    cameraRecorder: null,
    tracks: {
      screen: { pending: [], pendingBytes: 0, nextIndex: 0, lastFlushMs: 0 },
      camera: { pending: [], pendingBytes: 0, nextIndex: 0, lastFlushMs: 0 },
    },
    uploadChain: Promise.resolve(),
    uploadFailed: false,
    uploadError: "",
    slideEvents: [],
    toastTimer: null,
  };

  function fmtClock(sec) {
    const s = Math.max(0, Math.min(MAX_RECORD_SEC, Math.floor(Number(sec) || 0)));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function showRecToast(text, opts) {
    if (!recToastEl) return;
    const ms = (opts && opts.durationMs !== undefined) ? opts.durationMs : 4500;
    recToastEl.textContent = "";
    const span = document.createElement("span");
    span.textContent = text;
    recToastEl.appendChild(span);
    if (opts && opts.linkHref && opts.linkText) {
      const a = document.createElement("a");
      a.href = opts.linkHref;
      a.textContent = opts.linkText;
      if (opts.linkDownload) {
        a.setAttribute("download", opts.linkDownload);
      } else {
        a.target = "_blank";
        a.rel = "noopener";
      }
      recToastEl.appendChild(a);
    }
    recToastEl.classList.add("is-open");
    clearTimeout(recState.toastTimer);
    if (ms > 0) {
      recState.toastTimer = setTimeout(() => {
        recToastEl.classList.remove("is-open");
      }, ms);
    }
  }

  function recordSlideTransition(slideNum) {
    if (!recState.active || recState.slideEvents.length >= 240) return;
    const t = Math.round(((Date.now() - recState.startedAtMs) / 1000) * 10) / 10;
    const clampedT = Math.max(0, Math.min(MAX_RECORD_SEC, t));
    const last = recState.slideEvents[recState.slideEvents.length - 1];
    if (last && last.slide === slideNum && Math.abs(clampedT - last.t) < 0.8) return;
    recState.slideEvents.push({ t: clampedT, slide: slideNum });
  }

  function updateTimerHudVisual() {
    if (!timerHudEl || !timerClockEl || !timerBadgeEl || !btnRecordTimer || !recBtnTextEl) return;
    const sec = recState.elapsedSec;
    timerClockEl.textContent = fmtClock(sec);

    timerHudEl.classList.remove(
      "is-recording",
      "is-timer-only",
      "is-uploading",
      "is-target-zone",
      "is-overtime",
      "is-final-countdown"
    );

    if (recState.mode === "starting") {
      timerBadgeEl.textContent = "授权中...";
      btnRecordTimer.classList.remove("is-active");
      btnRecordTimer.setAttribute("aria-pressed", "false");
      btnRecordTimer.disabled = true;
      recBtnTextEl.textContent = "授权中...";
    } else if (recState.mode === "recording") {
      timerHudEl.classList.add("is-recording");
      timerBadgeEl.textContent = recState.hasCamera ? "REC · 双视角" : "REC";
      btnRecordTimer.classList.add("is-active");
      btnRecordTimer.setAttribute("aria-pressed", "true");
      btnRecordTimer.disabled = false;
      recBtnTextEl.textContent = "停止录制";
    } else if (recState.mode === "timer_only") {
      timerHudEl.classList.add("is-timer-only");
      timerBadgeEl.textContent = "仅计时";
      btnRecordTimer.classList.add("is-active");
      btnRecordTimer.setAttribute("aria-pressed", "true");
      btnRecordTimer.disabled = false;
      recBtnTextEl.textContent = "停止计时";
    } else if (recState.mode === "uploading") {
      timerHudEl.classList.add("is-uploading");
      timerBadgeEl.textContent = "保存中...";
      btnRecordTimer.classList.remove("is-active");
      btnRecordTimer.setAttribute("aria-pressed", "false");
      btnRecordTimer.disabled = true;
      recBtnTextEl.textContent = "保存中...";
    } else {
      const wantAny = wantsAnyMediaCapture();
      let idleBadge = "待机";
      let idleBtn = "计时录屏";
      let idleTitle = "开启计时器（满 10 分钟自动终止）";
      if (!wantAny) {
        idleBadge = "仅计时";
        idleBtn = "开始计时";
        idleTitle = "开启右上角排练计时器（满 10 分钟自动终止，不弹录屏或权限弹窗）";
      } else if (recSettings.screenEnabled && recSettings.cameraEnabled) {
        idleBadge = "待机 · 双视角";
        idleBtn = "双视角录屏";
        idleTitle = recSettings.audioEnabled
          ? "开启计时器并同步录制屏幕、声音与摄像头双视角（满 10 分钟自动终止）"
          : "开启计时器并同步录制屏幕与摄像头双视角（无声音，满 10 分钟自动终止）";
      } else if (recSettings.screenEnabled) {
        idleBadge = recSettings.audioEnabled ? "待机 · 录屏" : "待机 · 静音录屏";
        idleBtn = "计时录屏";
        idleTitle = recSettings.audioEnabled
          ? "开启计时器并同步录制屏幕与声音（满 10 分钟自动终止）"
          : "开启计时器并同步录制屏幕画面（已关闭声音录制，满 10 分钟自动终止）";
      } else if (recSettings.cameraEnabled) {
        idleBadge = "待机 · 摄像头";
        idleBtn = "摄像头录制";
        idleTitle = recSettings.audioEnabled
          ? "开启计时器并同步录制摄像头与声音（满 10 分钟自动终止）"
          : "开启计时器并同步录制摄像头画面（满 10 分钟自动终止）";
      } else {
        idleBadge = "待机 · 语音";
        idleBtn = "语音计时";
        idleTitle = "开启计时器并同步录制麦克风语音（满 10 分钟自动终止）";
      }
      timerBadgeEl.textContent = idleBadge;
      btnRecordTimer.classList.remove("is-active");
      btnRecordTimer.setAttribute("aria-pressed", "false");
      btnRecordTimer.disabled = false;
      recBtnTextEl.textContent = idleBtn;
      btnRecordTimer.title = idleTitle;
    }

    if (recState.active) {
      if (sec >= 570) timerHudEl.classList.add("is-final-countdown");
      else if (sec >= 360) timerHudEl.classList.add("is-overtime");
      else if (sec >= 300) timerHudEl.classList.add("is-target-zone");
    }
  }

  function applyRehearsalSettingVisibility() {
    if (!timerHudEl || !btnRecordTimer) return;
    const show = Boolean(recSettings.enabled);
    timerHudEl.classList.toggle("is-setting-hidden", !show);
    btnRecordTimer.classList.toggle("is-setting-hidden", !show);
    if (!show) {
      closeHttpGuideModal();
      if (recState.active && !recState.stopping) {
        stopRehearsal("manual");
      }
    }
    updateTimerHudVisual();
  }

  async function syncPresentationSettings() {
    try {
      const res = await fetch("/api/settings/public", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      const s = (data && data.settings) || {};
      recSettings.enabled = s.show_presentation_timer_recorder !== false;
      recSettings.screenEnabled = s.enable_presentation_screen_recording !== false;
      recSettings.audioEnabled = s.enable_presentation_audio_recording !== false;
      recSettings.cameraEnabled = s.enable_presentation_camera_recording !== false;
      recSettings.loaded = true;
      applyRehearsalSettingVisibility();
    } catch (_) {}
  }

  function pickSupportedMime(includeAudio, audioOnly) {
    if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
      return "";
    }
    const candidates = audioOnly
      ? [
          "audio/webm;codecs=opus",
          "audio/webm",
          "audio/mp4",
        ]
      : includeAudio
      ? [
          "video/webm;codecs=vp9,opus",
          "video/webm;codecs=vp8,opus",
          "video/webm",
          "video/mp4",
        ]
      : [
          "video/webm;codecs=vp9",
          "video/webm;codecs=vp8",
          "video/webm",
          "video/mp4",
        ];
    for (const c of candidates) {
      try {
        if (MediaRecorder.isTypeSupported(c)) return c;
      } catch (_) {}
    }
    return "";
  }

  function resetTrackBuffers() {
    const now = Date.now();
    recState.tracks.screen = { pending: [], pendingBytes: 0, nextIndex: 0, lastFlushMs: now };
    recState.tracks.camera = { pending: [], pendingBytes: 0, nextIndex: 0, lastFlushMs: now };
    recState.uploadChain = Promise.resolve();
    recState.uploadFailed = false;
    recState.uploadError = "";
  }

  async function uploadChunkWithRetry(url, tok, slice) {
    const backoffs = [600, 1500];
    for (let attempt = 0; attempt <= backoffs.length; attempt++) {
      try {
        const res = await fetch(url, {
          method: "POST",
          credentials: "same-origin",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Record-Upload-Token": tok,
          },
          body: slice,
        });
        if (res.ok) return;
        let detail = `HTTP ${res.status}`;
        try {
          const j = await res.json();
          if (j && j.detail) detail = j.detail;
        } catch (_) {}
        // Retry only on transient 429/5xx errors; fail fast on 400/401/403/404/413
        const retryable = res.status === 429 || res.status >= 500;
        if (!retryable || attempt === backoffs.length) {
          throw new Error(detail);
        }
      } catch (err) {
        if (attempt === backoffs.length) throw err;
      }
      await new Promise((r) => setTimeout(r, backoffs[attempt]));
    }
  }

  function enqueueTrackFlush(trackName, force) {
    const t = recState.tracks[trackName];
    if (!t || t.pendingBytes <= 0 || !recState.sessionId || !recState.uploadToken) return;
    const now = Date.now();
    if (!force && t.pendingBytes < recState.chunkSizeBytes && (now - t.lastFlushMs) < CHUNK_FLUSH_INTERVAL_MS) {
      return;
    }

    const blobs = t.pending;
    t.pending = [];
    t.pendingBytes = 0;
    t.lastFlushMs = now;

    const merged = new Blob(blobs);
    const maxChunk = Math.max(512 * 1024, recState.chunkSizeBytes);

    for (let offset = 0; offset < merged.size; offset += maxChunk) {
      const slice = merged.slice(offset, Math.min(offset + maxChunk, merged.size));
      const chunkIndex = t.nextIndex++;
      const sid = recState.sessionId;
      const tok = recState.uploadToken;
      recState.uploadChain = recState.uploadChain.then(async () => {
        if (recState.uploadFailed) return;
        const url = `/api/records/sessions/${encodeURIComponent(sid)}/chunk?index=${chunkIndex}&track=${trackName}`;
        await uploadChunkWithRetry(url, tok, slice);
      }).catch((err) => {
        if (!recState.uploadFailed) {
          recState.uploadFailed = true;
          recState.uploadError = (err && err.message) || "分片上传中断";
          showRecToast(`录制上传异常：${recState.uploadError}`, { durationMs: 7000 });
        }
        console.error(`[record] chunk upload failed (${trackName}#${chunkIndex}):`, err);
      });
    }
  }

  function releaseMediaResources() {
    if (recState.displayStream) {
      recState.displayStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      recState.displayStream = null;
    }
    if (recState.userStream) {
      recState.userStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      recState.userStream = null;
    }
    if (recState.audioCtx) {
      try { recState.audioCtx.close(); } catch (_) {}
      recState.audioCtx = null;
    }
    recState.screenRecorder = null;
    recState.cameraRecorder = null;
  }

  function startClockLoop() {
    recState.startedAtMs = Date.now();
    recState.elapsedSec = 0;
    recState.slideEvents = [{ t: 0, slide: currentIndex + 1 }];
    clearInterval(recState.tickInterval);
    clearTimeout(recState.autoStopTimeout);

    recState.tickInterval = setInterval(() => {
      if (!recState.active) return;
      const sec = (Date.now() - recState.startedAtMs) / 1000;
      recState.elapsedSec = Math.min(MAX_RECORD_SEC, sec);
      updateTimerHudVisual();
      if (sec >= MAX_RECORD_SEC && !recState.stopping) {
        stopRehearsal("auto_10min");
      }
    }, 250);

    recState.autoStopTimeout = setTimeout(() => {
      if (recState.active && !recState.stopping) {
        stopRehearsal("auto_10min");
      }
    }, MAX_RECORD_SEC * 1000 + 80);
  }

  function openHttpGuideModal() {
    if (!recHttpGuideEl) return;
    const origin = window.location.origin;
    if (recOriginCodeEl) recOriginCodeEl.textContent = origin;
    if (recOriginCopyTextEl) recOriginCopyTextEl.textContent = origin;
    recHttpGuideEl.classList.add("is-open");
    recHttpGuideEl.setAttribute("aria-hidden", "false");
  }

  function closeHttpGuideModal() {
    if (!recHttpGuideEl) return;
    recHttpGuideEl.classList.remove("is-open");
    recHttpGuideEl.setAttribute("aria-hidden", "true");
  }

  function startTimerOnlyMode() {
    closeHttpGuideModal();
    if (!recSettings.enabled || recState.active || recState.mode !== "idle") return;
    recState.active = true;
    recState.stopping = false;
    recState.mode = "timer_only";
    recState.hasCamera = false;
    recState.hasAudio = false;
    startClockLoop();
    updateTimerHudVisual();
    showRecToast("已开启右上角计时器（满 10 分钟自动停止，切换页面计时不断）");
  }

  async function startRehearsalRecording() {
    if (!recSettings.enabled || recState.active || recState.stopping || recState.mode !== "idle") return;

    const wantScreen = Boolean(recSettings.screenEnabled);
    const wantAudio = Boolean(recSettings.audioEnabled);
    let wantCamera = Boolean(recSettings.cameraEnabled);

    // If all 3 capture switches are OFF in /setting, run pure timer directly with ZERO popups!
    if (!wantScreen && !wantAudio && !wantCamera) {
      startTimerOnlyMode();
      return;
    }

    // Detect non-secure-context (e.g., plain HTTP on private LAN IP without Chrome flag)
    const needDisplay = wantScreen;
    const hasCaptureApi = Boolean(
      window.isSecureContext &&
      navigator.mediaDevices &&
      typeof MediaRecorder !== "undefined" &&
      (needDisplay
        ? typeof navigator.mediaDevices.getDisplayMedia === "function"
        : typeof navigator.mediaDevices.getUserMedia === "function")
    );
    if (!hasCaptureApi) {
      openHttpGuideModal();
      return;
    }

    recState.mode = "starting";
    updateTimerHudVisual();

    let displayStream = null;
    let userStream = null;
    let audioCtx = null;

    // 1. Optional screen capture
    if (wantScreen) {
      try {
        displayStream = await navigator.mediaDevices.getDisplayMedia({
          video: { frameRate: { ideal: 24, max: 30 } },
          audio: wantAudio,
        });
      } catch (err) {
        recState.mode = "idle";
        updateTimerHudVisual();
        if (err && (err.name === "NotAllowedError" || err.name === "AbortError")) {
          showRecToast("已取消屏幕共享，未开始计时与录制");
        } else {
          showRecToast(`无法启动屏幕录制：${(err && err.message) || "权限被拒绝"}`);
        }
        return;
      }
    }

    // 2. Optional camera and/or microphone capture
    let gotCamera = false;
    let gotMic = false;
    const audioConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };
    const camConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 24, max: 30 },
    };

    if ((wantCamera || wantAudio) && navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") {
      if (wantCamera) {
        try {
          userStream = await navigator.mediaDevices.getUserMedia({
            video: camConstraints,
            audio: wantAudio ? audioConstraints : false,
          });
          gotCamera = userStream.getVideoTracks().length > 0;
          gotMic = userStream.getAudioTracks().length > 0;
        } catch (err) {
          wantCamera = false;
          if (!wantScreen && !wantAudio) {
            recState.mode = "idle";
            updateTimerHudVisual();
            showRecToast(`无法开启摄像头录制：${(err && err.message) || "权限被拒绝"}`);
            return;
          }
        }
      }
      if (!userStream && wantAudio) {
        try {
          userStream = await navigator.mediaDevices.getUserMedia({
            video: false,
            audio: audioConstraints,
          });
          gotMic = userStream.getAudioTracks().length > 0;
        } catch (err) {
          userStream = null;
          if (!wantScreen && !gotCamera) {
            recState.mode = "idle";
            updateTimerHudVisual();
            showRecToast(`无法开启麦克风录制：${(err && err.message) || "权限被拒绝"}`);
            return;
          }
        }
      }
    }

    // 3. Assemble primary stream (Screen+Audio OR Camera+Audio OR Audio-Only) and optional secondary camera stream
    const screenVideoTracks = displayStream ? displayStream.getVideoTracks() : [];
    const displayAudioTracks = (displayStream && wantAudio) ? displayStream.getAudioTracks() : [];
    const micAudioTracks = (userStream && wantAudio) ? userStream.getAudioTracks() : [];
    const camVideoTracks = (userStream && gotCamera) ? userStream.getVideoTracks() : [];

    let finalAudioTracks = [];
    if (wantAudio) {
      if (displayAudioTracks.length > 0 && micAudioTracks.length > 0) {
        try {
          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          audioCtx = new AudioCtx();
          if (audioCtx.state === "suspended") {
            await audioCtx.resume();
          }
          const dest = audioCtx.createMediaStreamDestination();
          audioCtx.createMediaStreamSource(new MediaStream(displayAudioTracks)).connect(dest);
          audioCtx.createMediaStreamSource(new MediaStream(micAudioTracks)).connect(dest);
          finalAudioTracks = dest.stream.getAudioTracks();
        } catch (_) {
          if (audioCtx) {
            try { audioCtx.close(); } catch (__) {}
            audioCtx = null;
          }
          finalAudioTracks = micAudioTracks;
        }
      } else if (micAudioTracks.length > 0) {
        finalAudioTracks = micAudioTracks;
      } else if (displayAudioTracks.length > 0) {
        finalAudioTracks = displayAudioTracks;
      }
    }

    const hasAudio = finalAudioTracks.length > 0;
    const isDualAngle = Boolean(wantScreen && screenVideoTracks.length > 0 && camVideoTracks.length > 0);
    const isAudioOnly = Boolean(!wantScreen && camVideoTracks.length === 0 && hasAudio);

    let primaryVideoTracks = [];
    if (wantScreen && screenVideoTracks.length > 0) {
      primaryVideoTracks = screenVideoTracks;
    } else if (camVideoTracks.length > 0) {
      primaryVideoTracks = camVideoTracks;
    }

    const primaryWatchTrack = primaryVideoTracks[0] || finalAudioTracks[0] || null;
    if (!primaryWatchTrack || primaryWatchTrack.readyState === "ended") {
      if (displayStream) displayStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      if (userStream) userStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      if (audioCtx) { try { audioCtx.close(); } catch (_) {} }
      recState.mode = "idle";
      updateTimerHudVisual();
      showRecToast("采集流已结束，未开始录制");
      return;
    }

    const primaryCombined = new MediaStream([...primaryVideoTracks, ...finalAudioTracks]);
    const primaryMime = pickSupportedMime(hasAudio, isAudioOnly);
    const camMime = isDualAngle ? pickSupportedMime(false, false) : "";

    // 4. Create chunked upload session on server
    let sess = null;
    try {
      const createRes = await fetch("/api/records/sessions", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mime_type: primaryMime || (isAudioOnly ? "audio/webm" : "video/webm"),
          camera_mime_type: isDualAngle ? (camMime || "video/webm") : null,
          has_audio: hasAudio,
          has_camera: isDualAngle,
        }),
      });
      const createData = await createRes.json().catch(() => null);
      if (!createRes.ok) {
        throw new Error((createData && createData.detail) || `HTTP ${createRes.status}`);
      }
      sess = createData;
    } catch (err) {
      if (displayStream) displayStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      if (userStream) userStream.getTracks().forEach((tr) => { try { tr.stop(); } catch (_) {} });
      if (audioCtx) { try { audioCtx.close(); } catch (_) {} }
      recState.mode = "idle";
      updateTimerHudVisual();
      showRecToast(`无法创建录制任务：${(err && err.message) || "服务异常"}`);
      return;
    }

    // 5. Initialize MediaRecorder(s)
    resetTrackBuffers();
    recState.sessionId = sess.record_id;
    recState.uploadToken = sess.upload_token;
    recState.chunkSizeBytes = Number(sess.chunk_size_bytes) || (5 * 1024 * 1024);
    recState.displayStream = displayStream;
    recState.userStream = userStream;
    recState.audioCtx = audioCtx;
    recState.hasAudio = hasAudio;
    recState.hasCamera = Boolean(sess.has_camera && isDualAngle);

    const screenOpts = isAudioOnly ? { audioBitsPerSecond: 128_000 } : { videoBitsPerSecond: 2_500_000 };
    if (!isAudioOnly && hasAudio) screenOpts.audioBitsPerSecond = 128_000;
    if (primaryMime) screenOpts.mimeType = primaryMime;

    let screenRecorder = null;
    let cameraRecorder = null;
    try {
      try {
        screenRecorder = new MediaRecorder(primaryCombined, screenOpts);
      } catch (_) {
        screenRecorder = new MediaRecorder(primaryCombined);
      }

      screenRecorder.ondataavailable = (ev) => {
        if (!ev.data || ev.data.size === 0) return;
        const tb = recState.tracks.screen;
        tb.pending.push(ev.data);
        tb.pendingBytes += ev.data.size;
        enqueueTrackFlush("screen", false);
      };

      if (recState.hasCamera && userStream) {
        const camOnlyStream = new MediaStream(userStream.getVideoTracks());
        const camOpts = { videoBitsPerSecond: 900_000 };
        if (camMime) camOpts.mimeType = camMime;
        try {
          cameraRecorder = new MediaRecorder(camOnlyStream, camOpts);
        } catch (_) {
          try {
            cameraRecorder = new MediaRecorder(camOnlyStream);
          } catch (_) {
            recState.hasCamera = false;
            cameraRecorder = null;
          }
        }
        if (cameraRecorder) {
          cameraRecorder.ondataavailable = (ev) => {
            if (!ev.data || ev.data.size === 0) return;
            const tb = recState.tracks.camera;
            tb.pending.push(ev.data);
            tb.pendingBytes += ev.data.size;
            enqueueTrackFlush("camera", false);
          };
        }
      }

      if (primaryWatchTrack.readyState === "ended") {
        throw new Error("采集流已中断");
      }

      screenRecorder.start(5000);
      if (cameraRecorder) {
        try {
          cameraRecorder.start(5000);
        } catch (_) {
          recState.hasCamera = false;
          cameraRecorder = null;
        }
      }
    } catch (err) {
      if (screenRecorder && screenRecorder.state !== "inactive") {
        try { screenRecorder.stop(); } catch (_) {}
      }
      if (cameraRecorder && cameraRecorder.state !== "inactive") {
        try { cameraRecorder.stop(); } catch (_) {}
      }
      const abortSid = recState.sessionId;
      const abortTok = recState.uploadToken;
      recState.sessionId = null;
      recState.uploadToken = null;
      releaseMediaResources();
      if (abortSid && abortTok) {
        fetch(`/api/records/sessions/${encodeURIComponent(abortSid)}`, {
          method: "DELETE",
          credentials: "same-origin",
          headers: { "X-Record-Upload-Token": abortTok },
        }).catch(() => {});
      }
      recState.mode = "idle";
      updateTimerHudVisual();
      showRecToast(`启动录制失败：${(err && err.message) || "浏览器编码器异常"}`);
      return;
    }

    recState.screenRecorder = screenRecorder;
    recState.cameraRecorder = cameraRecorder;

    // Auto-stop cleanly if user clicks browser's native "Stop sharing" button
    primaryWatchTrack.addEventListener("ended", () => {
      if (recState.active && !recState.stopping) {
        stopRehearsal("track_ended");
      }
    });

    // Begin clock!
    recState.active = true;
    recState.stopping = false;
    recState.mode = "recording";
    startClockLoop();
    updateTimerHudVisual();

    if (recState.hasCamera) {
      showRecToast(
        hasAudio
          ? "已开始计时 + 屏幕/声音/摄像头双视角录制（满 10 分钟自动终止）"
          : "已开始计时 + 屏幕/摄像头双视角录制（静音，满 10 分钟自动终止）"
      );
    } else if (isAudioOnly) {
      showRecToast("已开始计时 + 纯语音排练录制（满 10 分钟自动终止）");
    } else if (!wantScreen && gotCamera) {
      showRecToast(
        hasAudio
          ? "已开始计时 + 摄像头与声音录制（满 10 分钟自动终止）"
          : "已开始计时 + 摄像头画面录制（满 10 分钟自动终止）"
      );
    } else if (recSettings.cameraEnabled && !gotCamera) {
      showRecToast("未检测到可用摄像头，已自动切换为屏幕录制（满 10 分钟自动终止）");
    } else if (wantAudio && !gotMic && !hasAudio) {
      showRecToast("未获取到麦克风权限，已开始计时与纯画面录制（满 10 分钟自动终止）");
    } else {
      showRecToast(
        hasAudio
          ? "已开始计时 + 屏幕与声音录制（满 10 分钟自动终止）"
          : "已开始计时 + 屏幕画面录制（已关闭声音，满 10 分钟自动终止）"
      );
    }
  }

  function stopOneRecorder(recorder) {
    return new Promise((resolve) => {
      if (!recorder || recorder.state === "inactive") {
        resolve();
        return;
      }
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(guardTimer);
        resolve();
      };
      const guardTimer = setTimeout(done, 6000);
      recorder.addEventListener("stop", done, { once: true });
      recorder.addEventListener("error", done, { once: true });
      try {
        recorder.stop();
      } catch (_) {
        done();
      }
    });
  }

  async function stopRehearsal(reason) {
    if (!recState.active || recState.stopping) return;
    recState.stopping = true;
    recState.active = false;

    clearInterval(recState.tickInterval);
    clearTimeout(recState.autoStopTimeout);
    recState.tickInterval = null;
    recState.autoStopTimeout = null;

    const finalDuration = Math.min(
      MAX_RECORD_SEC,
      Math.max(0.1, Math.round(((Date.now() - recState.startedAtMs) / 1000) * 10) / 10)
    );
    recState.elapsedSec = finalDuration;

    if (recState.mode === "timer_only") {
      recState.mode = "idle";
      recState.stopping = false;
      updateTimerHudVisual();
      const msg = reason === "auto_10min"
        ? `已达 10:00 自动停止计时`
        : `计时已停止（本次用时 ${fmtClock(finalDuration)}）`;
      showRecToast(msg, { durationMs: 5000 });
      return;
    }

    recState.mode = "uploading";
    updateTimerHudVisual();
    showRecToast("正在完成录制并保存至 /record，请稍候...", { durationMs: 0 });

    const screenRec = recState.screenRecorder;
    const camRec = recState.cameraRecorder;
    await Promise.all([stopOneRecorder(screenRec), stopOneRecorder(camRec)]);

    // Flush final buffered chunks for both tracks
    enqueueTrackFlush("screen", true);
    if (recState.hasCamera) {
      enqueueTrackFlush("camera", true);
    }
    await recState.uploadChain;

    releaseMediaResources();

    const sid = recState.sessionId;
    const tok = recState.uploadToken;
    recState.sessionId = null;
    recState.uploadToken = null;

    let savedRecord = null;
    let finishErr = "";
    if (!recState.uploadFailed && sid && tok) {
      try {
        const finRes = await fetch(`/api/records/sessions/${encodeURIComponent(sid)}/finish`, {
          method: "POST",
          credentials: "same-origin",
          headers: {
            "Content-Type": "application/json",
            "X-Record-Upload-Token": tok,
          },
          body: JSON.stringify({
            duration_sec: finalDuration,
            ended_reason: reason || "manual",
            has_audio: recState.hasAudio,
            slide_events: recState.slideEvents.slice(0, 240),
          }),
        });
        const finData = await finRes.json().catch(() => null);
        if (!finRes.ok) {
          throw new Error((finData && finData.detail) || `HTTP ${finRes.status}`);
        }
        savedRecord = finData && finData.recording;
      } catch (err) {
        finishErr = (err && err.message) || "归档失败";
      }
    }

    recState.mode = "idle";
    recState.stopping = false;
    updateTimerHudVisual();

    if (savedRecord && savedRecord.record_id) {
      const prefix = reason === "auto_10min" ? "已达 10 分钟上限自动终止并保存" : "排练录像已保存";
      const recLink = `/record?id=${encodeURIComponent(savedRecord.record_id)}`;
      showRecToast(`${prefix}（${fmtClock(finalDuration)}）`, {
        linkHref: recLink,
        linkText: "前往 /record 回放 ↗",
        durationMs: 9000,
      });
    } else {
      if (sid && tok) {
        fetch(`/api/records/sessions/${encodeURIComponent(sid)}`, {
          method: "DELETE",
          credentials: "same-origin",
          headers: { "X-Record-Upload-Token": tok },
        }).catch(() => {});
      }
      const errDetail = recState.uploadError || finishErr || "未捕获到有效视频帧";
      showRecToast(`录制保存失败：${errDetail}`, { durationMs: 7500 });
    }
  }

  btnRecordTimer?.addEventListener("click", () => {
    if (recState.stopping || recState.mode === "uploading") return;
    if (recState.active) {
      stopRehearsal("manual");
    } else {
      startRehearsalRecording();
    }
  });

  btnCloseRecGuide?.addEventListener("click", closeHttpGuideModal);
  recHttpGuideEl?.addEventListener("click", (e) => {
    if (e.target === recHttpGuideEl) closeHttpGuideModal();
  });
  btnCopyOrigin?.addEventListener("click", () => {
    const origin = window.location.origin;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(origin).then(
        () => showRecToast(`已复制 ${origin}`),
        () => showRecToast(`请手动复制：${origin}`)
      );
    } else {
      showRecToast(`请手动复制：${origin}`);
    }
  });
  btnTimerOnlyFallback?.addEventListener("click", startTimerOnlyMode);

  window.addEventListener("beforeunload", (e) => {
    if (recState.active || recState.mode === "uploading") {
      e.preventDefault();
      e.returnValue = "正在录制答辩视频，确定离开当前页面吗？";
    }
  });

  syncPresentationSettings();
  setInterval(() => {
    if (!document.hidden) syncPresentationSettings();
  }, 5000);

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------
  function syncFromHash() {
    const hashMatch = (window.location.hash || "").match(/^#slide-(\d+)$/);
    if (!hashMatch) return false;
    goTo(Number(hashMatch[1]) - 1, { skipHash: true });
    return true;
  }

  window.addEventListener("hashchange", syncFromHash);

  initArchGraph();
  setArchLayer("1", { manual: false });
  buildDots();
  renderBenchmarkBars("all");
  selectRole("reader");
  if (!syncFromHash()) {
    goTo(0, { skipHash: true });
  }
})();
