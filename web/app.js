(() => {
  const state = {
    meta: null,
    snap: null,
    playing: false,
    playTimer: null,
    reqSeq: 0,
    modalReqSeq: 0,
    modalOpen: false,
    ticketFilter: "PENDING_VERIFY",
    chatHistory: { reader: [], librarian: [] },
    streaming: { reader: false, librarian: false },
    highlightedSeat: null,
    updatingRules: false,
    thresholdDirty: false,
  };

  const $ = (id) => document.getElementById(id);

  // Serialize state-mutating replay requests so server `_lock` always observes exact client order
  let replayMutationChain = Promise.resolve();
  function enqueueReplayMutation(fn) {
    const run = replayMutationChain.then(fn, fn);
    replayMutationChain = run.catch(() => {});
    return run;
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    if (!res.ok) {
      let detail = "";
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") {
          detail = body.detail;
        } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
          detail = body.detail[0].msg;
        }
      } catch {
        // Ignore non-JSON error body
      }
      throw new Error(detail ? `HTTP ${res.status}: ${detail}` : `HTTP ${res.status}`);
    }
    return res.json();
  }

  function fmtTime(iso) {
    if (!iso) return "--:--";
    return iso.slice(11, 19);
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSafeMarkdown(md) {
    const escaped = escapeHtml(md || "");
    const lines = escaped.split(/\r?\n/);
    const out = [];
    let listTag = null; // "ul" | "ol" | null
    const inline = (t) =>
      t
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    const closeList = () => {
      if (listTag) {
        out.push(`</${listTag}>`);
        listTag = null;
      }
    };

    let i = 0;
    while (i < lines.length) {
      const line = lines[i].trim();
      if (!line) {
        closeList();
        i++;
        continue;
      }
      if (/^---+$/.test(line)) {
        closeList();
        out.push("<hr/>");
        i++;
        continue;
      }
      // Markdown pipe table block fallback
      if (
        line.startsWith("|") &&
        line.endsWith("|") &&
        i + 1 < lines.length &&
        /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())
      ) {
        closeList();
        const parseCells = (row) =>
          row
            .slice(1, -1)
            .split("|")
            .map((c) => inline(c.trim()));
        const headers = parseCells(line);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|")) {
          bodyRows.push(parseCells(lines[i].trim()));
          i++;
        }
        out.push(
          `<div class="md-table-wrap"><table><thead><tr>${headers
            .map((h) => `<th>${h}</th>`)
            .join("")}</tr></thead><tbody>${bodyRows
            .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
            .join("")}</tbody></table></div>`
        );
        continue;
      }
      const ulMatch = line.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (listTag !== "ul") {
          closeList();
          out.push("<ul>");
          listTag = "ul";
        }
        out.push(`<li>${inline(ulMatch[1])}</li>`);
        i++;
        continue;
      }
      const olMatch = line.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (listTag !== "ol") {
          closeList();
          out.push("<ol>");
          listTag = "ol";
        }
        out.push(`<li>${inline(olMatch[1])}</li>`);
        i++;
        continue;
      }
      closeList();
      const hMatch = line.match(/^#{1,4}\s+(.*)$/);
      if (hMatch) {
        out.push(`<p><strong>${inline(hMatch[1])}</strong></p>`);
      } else {
        out.push(`<p>${inline(line)}</p>`);
      }
      i++;
    }
    closeList();
    return out.join("");
  }

  const MODEL_ORDER = ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo11s_ft", "yolo11x_ft"];
  const MODEL_SHORT = {
    yolo11n: "11n",
    yolo11s: "11s",
    yolo11m: "11m",
    yolo11l: "11l",
    yolo11x: "11x",
    yolo11s_ft: "11s-FT",
    yolo11x_ft: "11x-FT",
  };
  const MODEL_DISPLAY = {
    yolo11n: "YOLO11N",
    yolo11s: "YOLO11S",
    yolo11m: "YOLO11M",
    yolo11l: "YOLO11L",
    yolo11x: "YOLO11X",
    yolo11s_ft: "YOLO11S-FT",
    yolo11x_ft: "YOLO11X-FT",
  };

  function renderModelSwitch(availableModels, activeModel) {
    const sw = $("modelSwitch");
    if (!sw) return;
    const avail = Array.isArray(availableModels) && availableModels.length ? availableModels : [];
    const ordered = MODEL_ORDER.filter((m) => avail.includes(m));
    const key = ordered.join(",");
    if (sw.dataset.renderedModels !== key) {
      sw.dataset.renderedModels = key;
      sw.innerHTML = ordered
        .map((m) => {
          const isFt = m.endsWith("_ft");
          return `<button class="seg-btn${isFt ? " is-ft" : ""}" data-model="${escapeHtml(m)}">${escapeHtml(MODEL_SHORT[m] || m)}</button>`;
        })
        .join("");
      sw.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchVisionModel(btn.dataset.model));
      });
    }
    sw.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.model === activeModel);
    });
  }

  // ==================== Render Header & KPIs ====================
  function renderHeaderAndKpi() {
    const snap = state.snap;
    if (!snap) return;
    $("clockText").textContent = snap.timestamp.replace("T", " ");
    $("frameTag").textContent = `#${String(snap.frame_index).padStart(3, "0")}/${snap.total_frames}`;
    $("welcomeClock").textContent = snap.timestamp.slice(11, 16);
    $("frameSlider").value = String(snap.pos);

    renderModelSwitch(snap.available_models, snap.active_model);

    document.querySelectorAll("#highlightsStrip .hl-chip").forEach((chip) => {
      chip.classList.toggle("active", Number(chip.dataset.pos) === snap.pos);
    });

    const sum = snap.summary;
    const bc = sum.booking_counts;
    const vc = sum.vision_counts;
    const totalBooked = bc.CHECKED_IN + bc.TEMP_LEAVE + bc.RESERVED_UNCHECKED;
    $("kpiOccupancy").textContent = `${(sum.occupancy_rate * 100).toFixed(1)}%`;
    $("kpiBookingBreak").textContent =
      `预约 ${totalBooked}（签到 ${bc.CHECKED_IN} · 暂离 ${bc.TEMP_LEAVE} · 未签 ${bc.RESERVED_UNCHECKED}）· 空闲 ${bc.FREE}`;

    const acc = snap.vision_accuracy;
    const fAcc = snap.current_frame_accuracy;
    if (acc && typeof acc.accuracy === "number") {
      $("kpiAccuracy").textContent = `${(acc.accuracy * 100).toFixed(1)}%`;
      const coreNote = typeof acc.core_accuracy === "number"
        ? `核心区 ${(acc.core_accuracy * 100).toFixed(1)}%`
        : `F1 ${(acc.macro_f1 * 100).toFixed(1)}%`;
      const frameNote = fAcc
        ? ` · 本帧 ${fAcc.matched}/${fAcc.total}(${(fAcc.accuracy * 100).toFixed(0)}%)`
        : "";
      $("kpiVisionBreak").textContent =
        `监控 ${sum.monitored_seats}座 · ${coreNote}${frameNote}`;
    } else {
      $("kpiAccuracy").textContent = `${sum.monitored_seats} 座`;
      $("kpiVisionBreak").textContent = `有人 ${vc["1"] || 0} · 仅物 ${vc["2"] || 0} · 空座 ${vc["0"] || 0}`;
    }

    $("kpiPending").textContent = String(sum.pending_verify_tickets);
    $("kpiGrace").textContent = `宽限观察中 ${sum.in_grace_tickets} · 绝不自动扣分`;
    $("kpiReminders").textContent = String(sum.total_reminders_sent);
    const activeLabel = MODEL_DISPLAY[snap.active_model] || snap.active_model.toUpperCase();
    $("kpiModelSpeed").textContent = `单次幂等 · ${activeLabel} (${snap.model_avg_ms || "--"}ms/帧)`;

    $("ticketCountBadge").textContent = String(sum.pending_verify_tickets);
    $("inboxCountBadge").textContent = String(sum.total_reminders_sent);

    renderThresholdControls();

    // Render multi-model accuracy comparison strip (5 baselines + fine-tuned models side-by-side)
    const bench = $("modelBenchStrip");
    if (bench && snap.all_models_accuracy) {
      bench.innerHTML = MODEL_ORDER
        .filter((m) => (snap.available_models || []).includes(m))
        .map((m) => {
          const info = snap.all_models_accuracy[m] || {};
          const accText = typeof info.accuracy === "number" ? `${(info.accuracy * 100).toFixed(1)}%` : "--";
          const valText = typeof info.val_accuracy === "number" ? `留出${(info.val_accuracy * 100).toFixed(0)}%` : "";
          const coreText = typeof info.core_accuracy === "number" ? `核心${(info.core_accuracy * 100).toFixed(0)}%` : "";
          const subTag = valText || coreText;
          const msText = info.avg_ms_per_frame ? `${info.avg_ms_per_frame}ms` : "--";
          const isFt = m.endsWith("_ft");
          const disp = MODEL_DISPLAY[m] || m.toUpperCase();
          return `<button class="bench-pill ${m === snap.active_model ? "active" : ""} ${isFt ? "is-ft" : ""}" data-switch-model="${escapeHtml(m)}">
            <strong>${escapeHtml(disp)} · ${escapeHtml(accText)}</strong>
            <span>${subTag ? escapeHtml(subTag) + " · " : ""}${escapeHtml(msText)}</span>
          </button>`;
        })
        .join("");
      bench.querySelectorAll("button[data-switch-model]").forEach((btn) => {
        btn.addEventListener("click", () => switchVisionModel(btn.dataset.switchModel));
      });
    }
  }

  // ==================== Custom Rule Threshold Controls ====================
  function getActiveThresholds() {
    return (
      state.snap?.rule_thresholds ||
      state.meta?.rule_thresholds || { t1_min: 10, t2_min: 15, absence_min: 45, t3_min: 45, t4_min: 45 }
    );
  }

  function getDefaultThresholds() {
    return (
      state.snap?.default_rule_thresholds ||
      state.meta?.default_rule_thresholds || { t1_min: 10, t2_min: 15, absence_min: 45, t3_min: 45, t4_min: 45 }
    );
  }

  function setThresholdFeedback(text, kind = "") {
    const el = $("thresholdFeedback");
    if (!el) return;
    el.textContent = text;
    el.className = `threshold-feedback${kind ? " is-" + kind : ""}`;
  }

  function syncThresholdInputs(force = false) {
    const th = getActiveThresholds();
    const inp1 = $("inputT1Min");
    const inp2 = $("inputT2Min");
    const inpAbs = $("inputAbsenceMin");
    if (!inp1 || !inp2 || !inpAbs) return;
    if (!force && state.thresholdDirty) return;
    inp1.value = String(th.t1_min);
    inp2.value = String(th.t2_min);
    inpAbs.value = String(th.absence_min ?? th.t3_min);
    state.thresholdDirty = false;
  }

  function renderThresholdControls() {
    const th = getActiveThresholds();
    const def = getDefaultThresholds();
    const absMin = th.absence_min ?? th.t3_min;
    const defAbs = def.absence_min ?? def.t3_min;
    const isCustom = th.t1_min !== def.t1_min || th.t2_min !== def.t2_min || absMin !== defAbs;

    const summaryEl = $("thresholdSummaryText");
    if (summaryEl) {
      summaryEl.textContent = `人占座 ${th.t1_min}m · 物品占座 ${th.t2_min}m · 未用/久离 ${absMin}m`;
    }
    const customTag = $("thresholdCustomTag");
    if (customTag) {
      customTag.classList.toggle("hidden", !isCustom);
    }
    syncThresholdInputs(false);
  }

  function parseThresholdInt(raw, label, lo, hi) {
    const s = String(raw ?? "").trim();
    if (!/^\d+$/.test(s)) {
      throw new Error(`${label}需填写 ${lo}~${hi} 的整数（分钟）`);
    }
    const n = Number(s);
    if (!Number.isInteger(n) || n < lo || n > hi) {
      throw new Error(`${label}须在 ${lo}~${hi} 分钟之间`);
    }
    return n;
  }

  function setThresholdControlsDisabled(disabled) {
    ["btnApplyThresholds", "btnResetThresholds", "inputT1Min", "inputT2Min", "inputAbsenceMin"].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = disabled;
    });
  }

  function applyRuleThresholds(t1Min, t2Min, absenceMin, isReset = false) {
    if (state.updatingRules) return;
    state.updatingRules = true;
    setThresholdControlsDisabled(true);
    stopPlay();
    const seq = ++state.reqSeq;
    enqueueReplayMutation(async () => {
      try {
        const snap = await apiJson("/api/replay/rules", {
          method: "POST",
          body: JSON.stringify({
            t1_min: t1Min,
            t2_min: t2Min,
            absence_min: absenceMin,
          }),
        });
        if (seq !== state.reqSeq) return;
        state.snap = snap;
        state.thresholdDirty = false;
        renderAll();
        syncThresholdInputs(true);
        if (state.modalOpen && state.highlightedSeat) {
          openSeatModal(state.highlightedSeat);
        }
        setThresholdFeedback(
          isReset
            ? `已恢复默认阈值（${t1Min}/${t2Min}/${absenceMin}分）`
            : `已应用新阈值（${t1Min}/${t2Min}/${absenceMin}分）并重算`,
          "ok"
        );
      } catch (err) {
        console.error("Rule thresholds update failed:", err);
        if (seq === state.reqSeq) {
          setThresholdFeedback(`更新失败：${err.message}`, "error");
        }
      } finally {
        state.updatingRules = false;
        setThresholdControlsDisabled(false);
      }
    });
  }

  // ==================== Render Camera + Canvas Overlay ====================
  function drawCameraOverlay() {
    const snap = state.snap;
    if (!snap || !state.meta) return;

    const canvas = $("cameraCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const showRoi = $("chkRoi").checked;
    const showBbox = $("chkBbox").checked;

    if (showBbox && Array.isArray(snap.detections)) {
      ctx.lineWidth = 1.5;
      for (const det of snap.detections) {
        const [x1, y1, x2, y2] = det.bbox;
        ctx.strokeStyle = det.category === "person" ? "rgba(34,197,94,0.85)" : "rgba(245,158,11,0.9)";
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
    }

    if (showRoi && state.meta.roi_config) {
      const seatById = Object.fromEntries(snap.seats.map((s) => [s.seat_id, s]));
      const drawPoly = (poly) => {
        ctx.beginPath();
        ctx.moveTo(poly[0][0], poly[0][1]);
        for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0], poly[i][1]);
        ctx.closePath();
      };

      // Draw highlighted seat last so its border and label stay on top
      const entries = Object.entries(state.meta.roi_config.seats).sort(([a], [b]) => {
        const ah = a === state.highlightedSeat ? 1 : 0;
        const bh = b === state.highlightedSeat ? 1 : 0;
        return ah - bh;
      });

      for (const [sid, spec] of entries) {
        const st = seatById[sid];
        if (!st) continue;
        const deskPolys = Array.isArray(spec.desk_polys) && spec.desk_polys.length
          ? spec.desk_polys
          : spec.desk_poly ? [spec.desk_poly] : [];
        const personPolys = Array.isArray(spec.person_polys) && spec.person_polys.length
          ? spec.person_polys
          : spec.seat_poly ? [spec.seat_poly] : [];
        const primaryPoly = deskPolys[0] || personPolys[0];
        if (!primaryPoly || primaryPoly.length < 3) continue;

        let stroke = "#94a3b8";
        let fill = "rgba(148,163,184,0.14)";
        if (st.anomaly_code && st.anomaly_code !== 0) {
          stroke = "#ef4444";
          fill = "rgba(239,68,68,0.28)";
        } else if (st.vision_state === 1) {
          stroke = "#10b981";
          fill = "rgba(16,185,129,0.22)";
        } else if (st.vision_state === 2) {
          stroke = "#f59e0b";
          fill = "rgba(245,158,11,0.30)";
        } else if (spec.person_only) {
          stroke = "#fb923c";
          fill = "rgba(251,146,60,0.12)";
        }

        const isHighlighted = state.highlightedSeat === sid;
        // Draw person_polys[0] outline (skip duplicate desk_polys[0] entry in person_polys[1])
        const pList = deskPolys.length ? personPolys.slice(0, 1) : personPolys;
        for (const pp of pList) {
          if (!pp || pp.length < 3) continue;
          drawPoly(pp);
          if (spec.person_only || !deskPolys.length) {
            ctx.fillStyle = fill;
            ctx.fill();
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = isHighlighted ? 3.2 : 1.5;
            ctx.strokeStyle = isHighlighted ? "#9e1b32" : stroke;
            ctx.stroke();
            ctx.setLineDash([]);
          } else if (isHighlighted || (st.anomaly_code && st.anomaly_code !== 0)) {
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = isHighlighted ? 2.6 : 1.4;
            ctx.strokeStyle = isHighlighted ? "#9e1b32" : "rgba(239,68,68,0.85)";
            ctx.stroke();
            ctx.setLineDash([]);
          } else {
            ctx.setLineDash([3, 3]);
            ctx.lineWidth = 0.8;
            ctx.strokeStyle = "rgba(56,189,248,0.38)";
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }

        // Draw desk_polys[0] filled + solid; desk_polys[1] (chair-bag sub-poly) thin dashed outline only
        deskPolys.forEach((dp, idx) => {
          if (!dp || dp.length < 3) return;
          drawPoly(dp);
          if (idx === 0) {
            ctx.fillStyle = fill;
            ctx.fill();
            ctx.lineWidth = isHighlighted ? 3.5 : 1.6;
            ctx.strokeStyle = isHighlighted ? "#9e1b32" : stroke;
            ctx.stroke();
          } else {
            ctx.setLineDash([3, 3]);
            ctx.lineWidth = isHighlighted ? 2.2 : 1.0;
            ctx.strokeStyle = isHighlighted ? "#9e1b32" : "rgba(245,158,11,0.55)";
            ctx.stroke();
            ctx.setLineDash([]);
          }
        });

        // Draw head_poly dashed magenta when highlighted
        if (isHighlighted && Array.isArray(spec.head_poly) && spec.head_poly.length >= 3) {
          drawPoly(spec.head_poly);
          ctx.setLineDash([3, 2]);
          ctx.lineWidth = 2.0;
          ctx.strokeStyle = "#ec4899";
          ctx.stroke();
          ctx.setLineDash([]);
        }

        const cx = primaryPoly.reduce((a, p) => a + p[0], 0) / primaryPoly.length;
        const cy = primaryPoly.reduce((a, p) => a + p[1], 0) / primaryPoly.length;
        const isFar = (spec.depth_rank || 0) <= 44;
        const shortId = sid.split("-").pop() + (!isFar && spec.person_only ? "P" : "");
        ctx.font = isFar ? "bold 8.5px ui-monospace, monospace" : "bold 11px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.lineWidth = isFar ? 2.2 : 2.8;
        ctx.strokeStyle = "rgba(15,23,42,0.88)";
        ctx.strokeText(shortId, cx, cy + 3);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(shortId, cx, cy + 3);
      }
    }
  }

  function renderCamera() {
    const snap = state.snap;
    if (!snap || !state.meta) return;

    const img = $("cameraImg");
    const targetSrc = snap.image_url;
    if (!img.src.endsWith(targetSrc)) {
      img.onload = () => {
        if (state.snap && state.snap.image_url === targetSrc) {
          drawCameraOverlay();
        }
      };
      img.src = targetSrc;
      if (img.complete && img.naturalWidth > 0) {
        drawCameraOverlay();
      }
    } else {
      drawCameraOverlay();
    }
  }

  const BOOKING_LABEL = {
    FREE: "空闲",
    RESERVED_UNCHECKED: "已约未签",
    CHECKED_IN: "已签到",
    TEMP_LEAVE: "合法暂离",
  };
  const VISION_LABEL = {
    "-1": "不确定",
    "0": "无人",
    "1": "有人",
    "2": "仅物品",
  };
  const ANOMALY_LABEL = {
    0: "正常",
    1: "人占座",
    2: "物品占座",
    3: "预约未使用",
    4: "长时间离座",
    5: "物品遗留",
  };

  function fmtBooking(status) {
    return BOOKING_LABEL[status] || String(status ?? "-");
  }

  function fmtVision(v) {
    if (v === null || v === undefined) return "未入镜";
    return VISION_LABEL[String(v)] || String(v);
  }

  function fmtAnomaly(code) {
    return ANOMALY_LABEL[Number(code)] || String(code ?? "-");
  }

  const COVERAGE_DESC = {
    FULL: "FULL 全可见（人+桌面物品）",
    PARTIAL: "PARTIAL 仅判人（高隔板/远景遮挡桌面）",
    BLIND: "BLIND 视角盲区（立柱/墙体遮挡，仅走预约态）",
    NO_CAMERA: "NO_CAMERA 无监控覆盖（未入镜头，仅走预约态）",
  };

  // ==================== Render 108-Seat Floorplan ====================
  function renderFloorplan() {
    const snap = state.snap;
    if (!snap) return;
    const grid = $("floorplanGrid");
    grid.innerHTML = "";

    const aisle = document.createElement("div");
    aisle.className = "fp-aisle-label";
    aisle.textContent = "中央主过道";
    grid.appendChild(aisle);

    const covCounts = { FULL: 0, PARTIAL: 0, BLIND: 0, NO_CAMERA: 0 };
    for (const s of snap.seats) {
      const pos = s.profile.layout_pos;
      const cell = document.createElement("button");
      const col = pos.x + 1; // 1..6 left, 8..9 right
      const row = pos.y + 1;
      const cov = s.vision_coverage || "NO_CAMERA";
      if (cov in covCounts) covCounts[cov]++;
      const hasAnom = s.anomaly_code !== 0;

      cell.className = [
        "seat-cell",
        `st-${s.booking_status}`,
        `cov-${cov}`,
        hasAnom ? "has-anomaly" : "",
        state.highlightedSeat === s.seat_id ? "highlight-pulse" : "",
      ]
        .filter(Boolean)
        .join(" ");
      cell.style.gridColumn = String(col);
      cell.style.gridRow = String(row);
      cell.textContent = s.seat_id.split("-").pop();
      const userTag = s.user_hash ? ` | 预约者:${s.user_hash}` : "";
      cell.title = `${s.seat_id} | ${fmtBooking(s.booking_status)}${userTag} | 视觉:${fmtVision(s.vision_state)} | 异常:${fmtAnomaly(s.anomaly_code)} | ${COVERAGE_DESC[cov] || cov}`;
      cell.addEventListener("click", () => openSeatModal(s.seat_id));
      grid.appendChild(cell);
    }

    const covLegend = $("coverageLegend");
    if (covLegend) {
      covLegend.innerHTML = `
        <span><i class="cov-ico cov-ico-full"></i> FULL 全可见(${covCounts.FULL})</span>
        <span><i class="cov-ico cov-ico-partial"></i> PARTIAL 仅判人(${covCounts.PARTIAL})</span>
        <span><i class="cov-ico cov-ico-blind">×</i> BLIND 盲区(${covCounts.BLIND})</span>
        <span><i class="cov-ico cov-ico-nocam">⊘</i> NO_CAMERA 无监控(${covCounts.NO_CAMERA})</span>
      `;
    }
  }

  // ==================== Render Librarian Tickets ====================
  function renderTickets() {
    const snap = state.snap;
    if (!snap) return;
    const list = $("ticketList");
    const prevScrollTop = list.scrollTop;
    const filter = state.ticketFilter;

    const filtered = snap.tickets.filter((tk) => {
      if (filter === "ALL") return true;
      if (filter === "CLOSED") {
        return ["AUTO_RESOLVED", "CONFIRMED", "IGNORED", "FALSE_POSITIVE"].includes(tk.status);
      }
      return tk.status === filter;
    });

    if (!filtered.length) {
      list.innerHTML = `<div class="empty-state">当前筛选条件下暂无工单（可快进或点击顶部高光节点体验全天预警闭环）</div>`;
      return;
    }

    const statusLabel = {
      PENDING_VERIFY: "待馆员核验",
      IN_GRACE: "宽限观察中",
      AUTO_RESOLVED: "宽限期自动消警",
      CONFIRMED: "馆员已确认处置",
      IGNORED: "馆员已忽略",
      FALSE_POSITIVE: "已标定误报回流",
    };

    list.innerHTML = filtered
      .map((tk) => {
        const canReview = tk.status === "PENDING_VERIFY" || tk.status === "IN_GRACE";
        const safeRef =
          typeof tk.evidence_img_ref === "string" &&
          /^\/api\/evidence\/\d+\/[A-Za-z0-9_-]+\.jpg$/.test(tk.evidence_img_ref)
            ? escapeHtml(tk.evidence_img_ref)
            : "";
        const safeSeat = escapeHtml(tk.seat_id);
        const safeTid = escapeHtml(tk.ticket_id);
        const safeEp = escapeHtml(tk.episode_id);
        const safeStatus = escapeHtml(tk.status);
        const safePrio = escapeHtml(tk.priority);
        const evidenceHtml = safeRef
          ? `<img class="evidence-thumb" src="${safeRef}" alt="${safeSeat} 局部原图" data-evidence-url="${safeRef}" />`
          : `<div class="evidence-thumb"></div>`;
        const actionsHtml = canReview
          ? `
            <div class="ticket-actions">
              <button class="act-btn confirm" data-tid="${safeTid}" data-ep="${safeEp}" data-dec="CONFIRMED">确认异常并处置</button>
              <button class="act-btn ignore" data-tid="${safeTid}" data-ep="${safeEp}" data-dec="IGNORED">忽略</button>
              <button class="act-btn fp" data-tid="${safeTid}" data-ep="${safeEp}" data-dec="FALSE_POSITIVE">误报驳回</button>
              <button class="act-btn" data-inspect="${safeSeat}">看轨迹</button>
            </div>`
          : `
            <div class="ticket-meta">
              终审/结案说明：${escapeHtml(tk.reviewer_note || tk.reviewer_decision || "已闭环")}（${escapeHtml(fmtTime(tk.closed_at))}）
            </div>`;

        const startedStr = fmtTime(tk.anomaly_started_at || tk.created_at);
        const createdStr = fmtTime(tk.created_at);
        const timeRangeMeta =
          startedStr !== createdStr
            ? `始于 ${escapeHtml(startedStr)}（触发 ${escapeHtml(createdStr)}）`
            : `触发 ${escapeHtml(createdStr)}`;
        const userMeta = tk.user_hash ? ` | 预约者 ${escapeHtml(tk.user_hash)}` : "";

        return `
          <div class="ticket-card prio-${safePrio}">
            <div class="ticket-head">
              <span class="ticket-seat mono">${safeSeat} · ${escapeHtml(tk.anomaly_title)}</span>
              <span class="status-tag status-${safeStatus}">${escapeHtml(statusLabel[tk.status] || tk.status)}</span>
            </div>
            <div class="ticket-body">
              ${evidenceHtml}
              <div>
                <div class="ticket-summary">${escapeHtml(tk.summary)}</div>
                <div class="ticket-meta mono">
                  ${safeTid} | ${timeRangeMeta} | 持续 ${escapeHtml(tk.duration_min)}min | 置信 ${(Number(tk.confidence || 0) * 100).toFixed(0)}%${userMeta}
                </div>
              </div>
            </div>
            ${actionsHtml}
          </div>`;
      })
      .join("");

    list.querySelectorAll("img[data-evidence-url]").forEach((img) => {
      img.addEventListener("click", () => {
        window.open(img.dataset.evidenceUrl, "_blank", "noopener,noreferrer");
      });
    });

    list.querySelectorAll("button[data-tid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled || state.updatingRules) return;
        const tid = btn.dataset.tid;
        const ep = btn.dataset.ep;
        const dec = btn.dataset.dec;
        const noteMap = {
          CONFIRMED: "馆员人工核验确认异常并跟进现场处置",
          IGNORED: "馆员核验后暂不处置",
          FALSE_POSITIVE: "馆员标定为视觉误报，已加入负样本回流",
        };
        const siblingBtns = btn.closest(".ticket-actions")?.querySelectorAll("button") || [btn];
        siblingBtns.forEach((b) => (b.disabled = true));
        const seq = ++state.reqSeq;
        enqueueReplayMutation(async () => {
          try {
            const resp = await apiJson(`/api/tickets/${encodeURIComponent(tid)}/review`, {
              method: "POST",
              body: JSON.stringify({ decision: dec, note: noteMap[dec], episode_id: ep }),
            });
            if (seq === state.reqSeq) {
              state.snap = resp.snapshot;
              renderAll();
            }
          } catch (err) {
            console.error("Ticket review failed:", err);
            siblingBtns.forEach((b) => (b.disabled = false));
          }
        });
      });
    });

    list.querySelectorAll("button[data-inspect]").forEach((btn) => {
      btn.addEventListener("click", () => openSeatModal(btn.dataset.inspect));
    });
    list.scrollTop = prevScrollTop;
  }

  // ==================== Render Simulated Reader Info Center ====================
  function renderInbox() {
    const snap = state.snap;
    if (!snap) return;
    const box = $("inboxList");
    if (!snap.messages.length) {
      box.innerHTML = `<div class="empty-state">截至当前时刻（${escapeHtml(fmtTime(snap.timestamp))}）尚未触发读者温和提醒；可跳转至 11:27 或 14:45 查看真实提醒记录。</div>`;
      return;
    }
    box.innerHTML = snap.messages
      .map((m) => {
        const resolved = Boolean(m.auto_resolved_at);
        const roleTag = m.recipient_role === "NEW_READER" ? "新预约读者提示" : "单向温和提醒";
        return `
          <div class="inbox-card ${resolved ? "resolved" : ""}">
            <div class="inbox-title">${escapeHtml(m.title)}</div>
            <div>${escapeHtml(m.content)}</div>
            <div class="inbox-meta mono">
              <span>${escapeHtml(m.seat_id)} · ${escapeHtml(m.recipient_token)} · ${escapeHtml(roleTag)}</span>
              <span>发送 ${escapeHtml(fmtTime(m.sent_at))}</span>
            </div>
            ${
              resolved
                ? `<div class="ticket-meta" style="color:#059669;font-weight:600">✓ ${escapeHtml(m.auto_resolve_reason)}（${escapeHtml(fmtTime(m.auto_resolved_at))}）</div>`
                : m.grace_deadline
                ? `<div class="ticket-meta">宽限期至 ${escapeHtml(fmtTime(m.grace_deadline))} · 回座或刷闸机暂离将自动消警</div>`
                : ""
            }
          </div>`;
      })
      .join("");
  }

  function renderAll() {
    renderHeaderAndKpi();
    renderCamera();
    renderFloorplan();
    renderTickets();
    renderInbox();
  }

  // ==================== Seat Detail Modal ====================
  function closeSeatModal() {
    state.modalOpen = false;
    state.modalReqSeq++;
    $("seatModal").classList.add("hidden");
    if (state.highlightedSeat !== null) {
      state.highlightedSeat = null;
      drawCameraOverlay();
      renderFloorplan();
    }
  }

  async function openSeatModal(seatId) {
    state.highlightedSeat = seatId;
    state.modalOpen = true;
    const reqSeq = ++state.modalReqSeq;
    drawCameraOverlay();
    renderFloorplan();

    try {
      const detail = await apiJson(`/api/seats/${encodeURIComponent(seatId)}?window_min=240`);
      if (reqSeq !== state.modalReqSeq || !state.modalOpen) return;
      if (detail.error || !detail.profile) {
        $("modalSeatTitle").textContent = seatId;
        $("modalSeatSub").textContent = "查询受限";
        $("modalBody").innerHTML = `<div class="panel-meta">${escapeHtml(detail.error || "暂无座位详情")}</div>`;
        $("seatModal").classList.remove("hidden");
        return;
      }
      const p = detail.profile;
      const rt = detail.realtime_state;
      $("modalSeatTitle").textContent = seatId;
      $("modalSeatSub").textContent = `${p.sub_zone} · ${p.desk_type} · ${COVERAGE_DESC[p.vision_coverage] || p.vision_coverage}`;

      const slotsHtml = rt.booked_slots.length
        ? rt.booked_slots
            .map((sl) => {
              const uTag = sl.user_hash ? ` · ${escapeHtml(sl.user_hash)}` : "";
              return `<div class="kv-item"><span class="mono">${escapeHtml(sl.reservation_token)}${uTag}</span><strong class="mono">${escapeHtml(fmtTime(sl.start))} ~ ${escapeHtml(fmtTime(sl.end))}</strong></div>`;
            })
            .join("")
        : `<div class="panel-meta">当前因果时刻下，今日后续暂无已约时段</div>`;

      const allHist = detail.recent_history || [];
      const startIdx = Math.max(0, allHist.length - 8);
      const histRows = [];
      for (let i = allHist.length - 1; i >= startIdx; i--) {
        const h = allHist[i];
        const prev = i > 0 ? allHist[i - 1] : null;
        const currUser = h.user_hash || null;
        const prevUser = prev ? (prev.user_hash || null) : null;

        const userChanged = Boolean(prev && currUser !== prevUser);
        const bookingChanged = Boolean(prev && h.booking_status !== prev.booking_status);
        const currVis = h.vision_state ?? null;
        const prevVis = prev ? (prev.vision_state ?? null) : null;
        const visionChanged = Boolean(prev && currVis !== prevVis);
        const anomCode = Number(h.anomaly_code ?? 0);
        const prevAnom = prev ? Number(prev.anomaly_code ?? 0) : 0;
        const anomalyChanged = Boolean(prev && anomCode !== prevAnom);
        const anyChanged = userChanged || bookingChanged || visionChanged || anomalyChanged;

        let userHtml = "";
        if (userChanged) {
          const fromU = prevUser || "无预约";
          const toU = currUser || "无预约";
          const tokHint = h.reservation_token ? ` (${h.reservation_token})` : "";
          const label = !prevUser
            ? `新约 ${currUser}`
            : !currUser
            ? `释放 ${prevUser}→无`
            : `换人 ${prevUser}→${currUser}`;
          userHtml = `<span class="hist-user is-changed" title="预约者变更：${escapeHtml(fromU)} → ${escapeHtml(toU)}${escapeHtml(tokHint)}">${escapeHtml(label)}</span>`;
        } else if (!prev && currUser) {
          userHtml = `<span class="hist-user" title="初始帧预约者">${escapeHtml(currUser)}</span>`;
        }

        const bkText = bookingChanged
          ? `${fmtBooking(prev.booking_status)}→${fmtBooking(h.booking_status)}`
          : fmtBooking(h.booking_status);
        const bkCls = bookingChanged ? "hist-tag is-changed-booking" : "hist-tag";

        const visText = visionChanged
          ? `视觉:${fmtVision(prev.vision_state)}→${fmtVision(h.vision_state)}`
          : `视觉:${fmtVision(h.vision_state)}`;
        const visCls = visionChanged ? "hist-tag is-changed-vision" : "hist-tag";

        const anomText = anomalyChanged
          ? `${fmtAnomaly(prevAnom)}→${fmtAnomaly(anomCode)}`
          : fmtAnomaly(anomCode);
        const anomCls = anomalyChanged
          ? anomCode === 0
            ? "hist-tag is-changed-anomaly-clear"
            : "hist-tag is-changed-anomaly"
          : anomCode !== 0
          ? "hist-tag is-active-anomaly"
          : "hist-tag";

        histRows.push(
          `<div class="hist-row${anyChanged ? " has-change" : ""} mono">
            <span class="hist-time">#${escapeHtml(String(h.frame_index).padStart(3, "0"))} ${escapeHtml(fmtTime(h.timestamp))}</span>
            ${userHtml}
            <span class="hist-tags">
              <span class="${bkCls}">${escapeHtml(bkText)}</span>
              <span class="${visCls}">${escapeHtml(visText)}</span>
              <span class="${anomCls}">${escapeHtml(anomText)}</span>
            </span>
          </div>`
        );
      }
      const histHtml = histRows.join("");

      const curUserText = rt.user_hash
        ? `${escapeHtml(rt.user_hash)}（${escapeHtml(rt.reservation_token || "-")}）`
        : "当前无预约";
      const sinceText = rt.booking_status_since ? ` · 自 ${escapeHtml(fmtTime(rt.booking_status_since))}` : "";
      const visionText =
        rt.vision_state !== null && rt.vision_state !== undefined
          ? `${escapeHtml(fmtVision(rt.vision_state))} (conf ${(Number(rt.vision_confidence || 0) * 100).toFixed(0)}%)`
          : `未入镜（${escapeHtml(p.vision_coverage)}）`;

      $("modalBody").innerHTML = `
        <div class="detail-kv">
          <div class="kv-item"><span>当前预约态</span><strong class="mono">${escapeHtml(fmtBooking(rt.booking_status))} (${escapeHtml(rt.booking_status)})${sinceText}</strong></div>
          <div class="kv-item"><span>当前预约者（不可逆脱敏）</span><strong class="mono">${curUserText}</strong></div>
          <div class="kv-item"><span>防抖后视觉态 / 异常态</span><strong class="mono">${visionText} · ${escapeHtml(fmtAnomaly(rt.anomaly_code))}</strong></div>
          <div class="kv-item"><span>环境与供电</span><strong>${escapeHtml(p.window_proximity)} · ${p.near_pillar ? "紧邻立柱" : "无柱"} · ${p.is_aisle ? "临过道" : "内侧"} · ${p.has_power ? "有插座" : "无插座"}</strong></div>
        </div>
        <div>
          <strong style="font-size:13px">当日可见预约排期（booked_slots · 严格无未来泄露）</strong>
          <div class="detail-kv" style="margin-top:6px">${slotsHtml}</div>
        </div>
        <div>
          <strong style="font-size:13px">近期状态轨迹（最多最近 8 帧）</strong>
          <div style="margin-top:6px">${histHtml || '<span class="panel-meta">暂无轨迹</span>'}</div>
        </div>
      `;
      $("seatModal").classList.remove("hidden");
    } catch (err) {
      console.error("openSeatModal failed:", err);
      if (reqSeq === state.modalReqSeq) closeSeatModal();
    }
  }

  // ==================== SSE Agent Chat ====================
  async function sendAgentMessage(role, text) {
    if (!text.trim() || state.streaming[role]) return;
    state.streaming[role] = true;

    const feed = $(role === "reader" ? "readerChatFeed" : "librarianChatFeed");
    const userEl = document.createElement("div");
    userEl.className = "msg-user";
    userEl.textContent = text;
    feed.appendChild(userEl);

    const agentEl = document.createElement("div");
    agentEl.className = "msg-agent";
    const traceEl = document.createElement("div");
    traceEl.className = "trace-box";
    const cardsEl = document.createElement("div");
    const ansEl = document.createElement("div");
    ansEl.className = "agent-answer";
    ansEl.textContent = "正在规划并调用工具...";
    agentEl.append(traceEl, cardsEl, ansEl);
    feed.appendChild(agentEl);
    feed.scrollTop = feed.scrollHeight;

    let fullAnswer = "";
    try {
      const res = await fetch(`/api/agent/${role}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          history: state.chatHistory[role].slice(-12).map((m) => ({
            role: m.role,
            content: String(m.content || "").slice(0, 2000),
          })),
        }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      let answerStarted = false;

      const handleChunk = (chunk) => {
        const line = chunk.trim();
        if (!line.startsWith("data:")) return;
        let evt;
        try {
          evt = JSON.parse(line.slice(5).trim());
        } catch {
          return;
        }
        if (evt.type === "intent") {
          const toolsList = (evt.data.allowed_tools || []).join(", ");
          traceEl.insertAdjacentHTML(
            "beforeend",
            `<div class="trace-step"><span class="trace-badge tb-intent">INTENT</span><span>角色白名单 [${escapeHtml(toolsList)}] · 时刻 ${escapeHtml(fmtTime(evt.data.as_of))}</span></div>`
          );
        } else if (evt.type === "tool_call") {
          traceEl.insertAdjacentHTML(
            "beforeend",
            `<div class="trace-step"><span class="trace-badge tb-call">TOOL #${escapeHtml(evt.data.step)}</span><span class="mono">${escapeHtml(evt.data.name)}(${escapeHtml(JSON.stringify(evt.data.arguments))})</span></div>`
          );
        } else if (evt.type === "tool_result") {
          traceEl.insertAdjacentHTML(
            "beforeend",
            `<div class="trace-step"><span class="trace-badge tb-res">RESULT</span><span>${escapeHtml(evt.data.summary)}</span></div>`
          );
        } else if (evt.type === "fallback") {
          traceEl.insertAdjacentHTML(
            "beforeend",
            `<div class="trace-step"><span class="trace-badge tb-fb">FALLBACK</span><span>${escapeHtml(evt.data.reason)}</span></div>`
          );
        } else if (evt.type === "cards" && Array.isArray(evt.data.seats)) {
          cardsEl.className = "seat-cards-row";
          cardsEl.innerHTML = evt.data.seats
            .map(
              (r) => `
              <div class="rec-card">
                <div class="rec-card-top">
                  <span class="rec-seat-id">${escapeHtml(r.seat_id)}</span>
                  <span class="rec-score">匹配 ${escapeHtml(r.score)}</span>
                </div>
                <div class="rec-tags">
                  ${(r.tags || []).map((t) => `<span class="rec-tag">${escapeHtml(t)}</span>`).join("")}
                </div>
                <div class="rec-foot">
                  <span class="mono">可用 ${escapeHtml(r.available_window)}</span>
                  <button class="link-btn" data-locate="${escapeHtml(r.seat_id)}">查看平面位置</button>
                </div>
              </div>`
            )
            .join("");
          cardsEl.querySelectorAll("button[data-locate]").forEach((b) => {
            b.addEventListener("click", () => openSeatModal(b.dataset.locate));
          });
        } else if (evt.type === "delta") {
          if (!answerStarted) {
            ansEl.innerHTML = "";
            answerStarted = true;
          }
          fullAnswer += evt.data.text || "";
          ansEl.innerHTML = renderSafeMarkdown(fullAnswer);
        } else if (evt.type === "done") {
          traceEl.insertAdjacentHTML(
            "beforeend",
            `<div class="trace-step"><span class="trace-badge tb-res">DONE</span><span>耗时 ${escapeHtml(evt.data.elapsed_ms)} ms · ${escapeHtml(evt.data.model || "")}${evt.data.used_fallback ? " (确定性兜底)" : ""}</span></div>`
          );
        }
        feed.scrollTop = feed.scrollHeight;
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split(/\r?\n\r?\n/);
        buf = parts.pop() || "";
        for (const chunk of parts) handleChunk(chunk);
      }
      if (buf.trim()) handleChunk(buf);

      state.chatHistory[role].push({ role: "user", content: text });
      if (fullAnswer) state.chatHistory[role].push({ role: "assistant", content: fullAnswer });
    } catch (err) {
      ansEl.textContent = `请求失败：${err.message}`;
    } finally {
      state.streaming[role] = false;
    }
  }

  // ==================== Playback Controls ====================
  function stopPlay() {
    state.playing = false;
    if (state.playTimer) clearTimeout(state.playTimer);
    state.playTimer = null;
    $("btnPlay").textContent = "▶ 播放全天";
  }

  function scheduleNextTick() {
    if (!state.playing || !state.snap) return;
    if (state.snap.pos >= state.snap.total_frames - 1) {
      stopPlay();
      return;
    }
    const seq = ++state.reqSeq;
    enqueueReplayMutation(async () => {
      if (!state.playing || seq !== state.reqSeq) return;
      try {
        const snap = await apiJson("/api/replay/step", {
          method: "POST",
          body: JSON.stringify({ delta: 1 }),
        });
        if (!state.playing || seq !== state.reqSeq) return;
        state.snap = snap;
        renderAll();
        const ms = Number($("speedSelect").value) || 600;
        state.playTimer = setTimeout(scheduleNextTick, ms);
      } catch (err) {
        console.error("Playback step failed:", err);
        stopPlay();
      }
    });
  }

  function jumpTo(pos) {
    stopPlay();
    const seq = ++state.reqSeq;
    enqueueReplayMutation(async () => {
      if (seq !== state.reqSeq) return;
      try {
        const snap = await apiJson("/api/replay/jump", {
          method: "POST",
          body: JSON.stringify({ pos }),
        });
        if (seq !== state.reqSeq) return;
        state.snap = snap;
        renderAll();
        if (state.modalOpen && state.highlightedSeat) {
          openSeatModal(state.highlightedSeat);
        }
      } catch (err) {
        console.error("Jump failed:", err);
      }
    });
  }

  function switchVisionModel(modelName) {
    stopPlay();
    const seq = ++state.reqSeq;
    enqueueReplayMutation(async () => {
      if (seq !== state.reqSeq) return;
      try {
        const snap = await apiJson("/api/replay/model", {
          method: "POST",
          body: JSON.stringify({ model: modelName }),
        });
        if (seq !== state.reqSeq) return;
        state.snap = snap;
        renderAll();
        if (state.modalOpen && state.highlightedSeat) {
          openSeatModal(state.highlightedSeat);
        }
      } catch (err) {
        console.error("Model switch failed:", err);
      }
    });
  }

  // ==================== Bootstrap & Event Wiring ====================
  async function init() {
    state.meta = await apiJson("/api/meta");
    $("frameSlider").max = String(state.meta.total_frames - 1);

    const hlStrip = $("highlightsStrip");
    hlStrip.innerHTML = state.meta.highlights
      .map(
        (h) =>
          `<button class="hl-chip" data-pos="${h.pos}" title="${escapeHtml(h.desc)}">${escapeHtml(h.label)}</button>`
      )
      .join("");
    hlStrip.querySelectorAll(".hl-chip").forEach((btn) => {
      btn.addEventListener("click", () => jumpTo(Number(btn.dataset.pos)));
    });

    // Start at highlight 14:45 (afternoon busy peak) so judges immediately see rich activity,
    // or frame 0 if unavailable
    const pmHl = state.meta.highlights.find((h) => h.id === "pm_peak");
    state.snap = await apiJson("/api/replay/jump", {
      method: "POST",
      body: JSON.stringify({ pos: pmHl ? pmHl.pos : 0 }),
    });
    renderAll();

    // Wire controls
    $("btnPlay").addEventListener("click", () => {
      if (state.playing) {
        stopPlay();
      } else {
        state.playing = true;
        $("btnPlay").textContent = "⏸ 暂停";
        scheduleNextTick();
      }
    });
    $("btnPrev").addEventListener("click", () => jumpTo(Math.max(0, state.snap.pos - 1)));
    $("btnNext").addEventListener("click", () => jumpTo(Math.min(state.snap.total_frames - 1, state.snap.pos + 1)));
    $("frameSlider").addEventListener("input", () => stopPlay());
    $("frameSlider").addEventListener("change", (e) => jumpTo(Number(e.target.value)));

    $("chkRoi").addEventListener("change", renderCamera);
    $("chkBbox").addEventListener("change", renderCamera);

    // Desktop view switch
    const ws = document.querySelector(".workspace");
    document.querySelectorAll("#desktopViewSwitch .view-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#desktopViewSwitch .view-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ws.dataset.activeView = btn.dataset.view;
      });
    });

    // Mobile bottom nav
    document.querySelectorAll("#mobileBottomNav .mnav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#mobileBottomNav .mnav-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ws.dataset.mobileTab = btn.dataset.mtab;
      });
    });

    // Librarian sub-tabs
    document.querySelectorAll("#librarianTabs .mini-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#librarianTabs .mini-tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        $("ltabTickets").classList.toggle("active", btn.dataset.ltab === "tickets");
        $("ltabOps").classList.toggle("active", btn.dataset.ltab === "ops");
      });
    });

    // Ticket filters
    document.querySelectorAll("#ticketFilterBar .filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ticketFilterBar .filter-chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ticketFilter = btn.dataset.filter;
        renderTickets();
      });
    });

    // Custom rule thresholds panel
    const btnToggleTh = $("btnToggleThresholds");
    const thForm = $("thresholdForm");
    if (btnToggleTh && thForm) {
      btnToggleTh.addEventListener("click", () => {
        const willOpen = thForm.classList.contains("hidden");
        thForm.classList.toggle("hidden", !willOpen);
        btnToggleTh.setAttribute("aria-expanded", String(willOpen));
        btnToggleTh.textContent = willOpen ? "收起 ▴" : "自定义 ▾";
        if (willOpen) {
          syncThresholdInputs(false);
        }
      });

      ["inputT1Min", "inputT2Min", "inputAbsenceMin"].forEach((id) => {
        $(id)?.addEventListener("input", () => {
          state.thresholdDirty = true;
          setThresholdFeedback("已修改，点击「应用并重算」生效");
        });
      });

      thForm.addEventListener("submit", (e) => {
        e.preventDefault();
        try {
          const t1 = parseThresholdInt($("inputT1Min")?.value, "人占座", 5, 120);
          const t2 = parseThresholdInt($("inputT2Min")?.value, "物品占座", 5, 120);
          const absMin = parseThresholdInt($("inputAbsenceMin")?.value, "预约未使用/长时间离座", 5, 240);
          applyRuleThresholds(t1, t2, absMin, false);
        } catch (err) {
          setThresholdFeedback(err.message, "error");
        }
      });

      $("btnResetThresholds")?.addEventListener("click", () => {
        const def = getDefaultThresholds();
        const defAbs = def.absence_min ?? def.t3_min;
        applyRuleThresholds(def.t1_min, def.t2_min, defAbs, true);
      });
    }

    // Chat forms & quick prompts
    $("readerChatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = $("readerInput");
      const val = inp.value;
      inp.value = "";
      sendAgentMessage("reader", val);
    });
    $("librarianChatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = $("librarianInput");
      const val = inp.value;
      inp.value = "";
      sendAgentMessage("librarian", val);
    });
    document.querySelectorAll(".quick-prompts").forEach((grp) => {
      const role = grp.dataset.role;
      grp.querySelectorAll(".prompt-chip").forEach((chip) => {
        chip.addEventListener("click", () => sendAgentMessage(role, chip.dataset.q));
      });
    });

    // Dynamic sticky offset so .panel-librarian never collides with wrapped .topbar
    const topbarEl = document.querySelector(".topbar");
    if (topbarEl) {
      const syncTopbarH = () => {
        document.documentElement.style.setProperty("--topbar-h", `${Math.ceil(topbarEl.getBoundingClientRect().height)}px`);
      };
      syncTopbarH();
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(syncTopbarH).observe(topbarEl);
      }
    }

    // Modal close
    $("btnCloseModal").addEventListener("click", closeSeatModal);
    $("seatModal").addEventListener("click", (e) => {
      if (e.target === $("seatModal")) closeSeatModal();
    });
  }

  init().catch((err) => console.error("Init failed:", err));
})();
