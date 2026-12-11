(() => {
  const TOUR_STORAGE_KEY = "zagent_onboarding_tour_v1";
  const TOUR_PROGRESS_KEY = "zagent_onboarding_tour_v1_progress";
  const POPOVER_MARGIN = 12;
  const SPOTLIGHT_PAD = 7;

  let bridge = null;
  let rootEl = null;
  let scrimFullEl = null;
  let scrimTopEl = null;
  let scrimRightEl = null;
  let scrimBottomEl = null;
  let scrimLeftEl = null;
  let spotlightEl = null;
  let targetTagEl = null;
  let popoverEl = null;

  let active = false;
  let currentIdx = 0;
  let steps = [];
  let completedStepIds = new Set();
  let savedView = null;
  let repositionRaf = 0;
  let scrollSettleTimer = null;
  let autoAdvanceTimer = null;
  let stepAbortCtrl = null;
  let modalObserver = null;
  let keyListenerBound = false;
  let resizeScrollBound = false;
  let triggerBtnEl = null;
  let activeSubHighlightEls = [];
  let activeFocusEls = [];
  let duckTimer = null;
  let ducked = false;
  let duckListenAbort = null;

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRichText(s) {
    return escapeHtml(s).replace(/`([^`]+)`/g, '<mark class="tour-kw">$1</mark>');
  }

  function isMobileViewport() {
    return window.innerWidth < 1024;
  }

  function isNarrowSheetViewport() {
    return window.innerWidth < 768;
  }

  function isTypingTarget(el) {
    if (!el) return false;
    const tag = (el.tagName || "").toUpperCase();
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
  }

  function readTourStorage() {
    try {
      return window.localStorage?.getItem(TOUR_STORAGE_KEY) || "";
    } catch {
      return "";
    }
  }

  function writeTourStorage(val) {
    try {
      window.localStorage?.setItem(TOUR_STORAGE_KEY, val);
    } catch {
      // Ignore private mode / quota errors
    }
  }

  function hasForceQueryParam() {
    try {
      const sp = new URLSearchParams(window.location.search || "");
      return sp.get("tour") === "1";
    } catch {
      return false;
    }
  }

  // In-progress snapshot: lets a user leave the page (e.g. open /our) and resume
  // exactly where they were instead of restarting the whole tour from step 1.
  function saveProgress() {
    if (!active || !steps.length) return;
    try {
      window.localStorage?.setItem(
        TOUR_PROGRESS_KEY,
        JSON.stringify({
          idx: currentIdx,
          done: Array.from(completedStepIds),
          total: steps.length,
          saved_at: Date.now(),
        })
      );
    } catch {
      // Ignore private mode / quota errors
    }
  }

  function readProgress() {
    try {
      const raw = window.localStorage?.getItem(TOUR_PROGRESS_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed.idx !== "number") return null;
      const ageMs = Date.now() - Number(parsed.saved_at || 0);
      // Stale snapshots (>12h) are ignored so the tour does not resurrect days later
      if (!Number.isFinite(ageMs) || ageMs > 12 * 60 * 60 * 1000) {
        clearProgress();
        return null;
      }
      return {
        idx: Math.max(0, Number(parsed.idx) || 0),
        done: Array.isArray(parsed.done) ? parsed.done.map(String) : [],
      };
    } catch {
      return null;
    }
  }

  function clearProgress() {
    try {
      window.localStorage?.removeItem(TOUR_PROGRESS_KEY);
    } catch {
      // Ignore storage errors
    }
  }

  function settingOn(key, fallback = true) {
    if (!bridge || typeof bridge.getSiteSetting !== "function") return fallback;
    return Boolean(bridge.getSiteSetting(key, fallback));
  }

  function getEnabledStepIds() {
    const raw = bridge?.getSiteSetting?.("visible_tour_steps", null);
    if (!Array.isArray(raw) || raw.length === 0) return null;
    return new Set(raw.map(String));
  }

  function isElementVisible(el) {
    if (!el) return false;
    if (el.classList.contains("setting-hidden") || el.classList.contains("hidden")) return false;
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 4 && rect.height > 4;
  }

  function clearSubHighlights() {
    activeSubHighlightEls.forEach((el) => el.classList.remove("tour-sub-highlight"));
    activeSubHighlightEls = [];
    clearFocusHighlight();
  }

  function clearFocusHighlight() {
    activeFocusEls.forEach((el) => el.classList.remove("tour-sub-focus"));
    activeFocusEls = [];
  }

  function applySubHighlights(step) {
    clearSubHighlights();
    const selectors = step?.subTargets || [];
    const seen = new Set();
    selectors.forEach((sel) => {
      try {
        document.querySelectorAll(sel).forEach((el) => {
          if (!seen.has(el) && isElementVisible(el)) {
            seen.add(el);
            el.classList.add("tour-sub-highlight");
            activeSubHighlightEls.push(el);
          }
        });
      } catch {
        // Ignore invalid selector
      }
    });
  }

  function highlightFocusSelector(selector, { scroll = false } = {}) {
    clearFocusHighlight();
    if (!selector) return;
    try {
      const els = Array.from(document.querySelectorAll(selector)).filter(isElementVisible);
      els.forEach((el) => {
        el.classList.add("tour-sub-focus");
        activeFocusEls.push(el);
      });
      if (scroll && els[0]) {
        els[0].scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
      }
    } catch {
      // Ignore invalid selector
    }
  }

  function buildSteps() {
    const mobile = isMobileViewport();
    const showFeedback = settingOn("show_feedback_entry", true);
    const showHighlights = settingOn("show_timeline_highlights", true);
    const showImgSrc = settingOn("show_image_source_switch", true);
    const showBench = settingOn("show_model_bench_strip", true);
    const showGt = settingOn("show_gt_comparison", true);
    const showThresholds = settingOn("show_threshold_controls", true);
    const showLocate = settingOn("show_locate_seat_btn", true);
    const showRealEnv = settingOn("show_real_env_assumption", true);

    const step4Items = [
      {
        label: "自适应局部放大",
        desc: "点击或悬停`实景画面`任意座位，系统按景深自动放大细节，再次点击或按 `Esc` 复原。",
        focusSelector: "#cameraStage",
      },
      {
        label: "ROI 与目标检测框开关",
        desc: "勾选/取消右上角 `ROI 区域` 或 `目标检测框`，直观分辨有人 / 仅物品 / 空座 / 异常预警。",
        focusSelector: ".panel-camera .toggle-group",
      },
    ];
    if (showImgSrc || showBench) {
      const parts = [];
      if (showImgSrc) parts.push("切换 `原始去水印 / AI 修复版` 画面源");
      if (showBench) parts.push("底部横向对比各档位`真值评测准确率`与速度");
      step4Items.push({
        label: "多版本与评测辅助",
        desc: `支持${parts.join("，并在")}。`,
        focusSelector: showBench ? "#modelBenchStrip" : "#imageSourceSwitch",
      });
    }

    const step5Items = [
      {
        label: "108 座双区实时融合",
        desc: "左侧为`西侧 6 人长桌（025–108）`，右侧为`东侧靠窗卡座（001–024）`，同步展示预约态与覆盖分级。",
        focusSelector: "#floorplanGrid",
      },
      {
        label: "点击任意座位查轨迹",
        desc: "点击高亮区中任意一个`座位格子`，弹出当日可见预约排期（`booked_slots`）与近期逐帧变化。",
        focusSelector: "#floorplanGrid .seat-cell",
      },
    ];
    if (showGt) {
      step5Items.push({
        label: "真值对错圆点",
        desc: "监控座右下角`绿/红圆点`实时对照当前视觉档位与人工真值是否一致。",
        focusSelector: "#coverageLegend",
      });
    }

    const step6Items = [];
    if (showThresholds) {
      step6Items.push({
        label: "自定义预警阈值",
        desc: "点击 `自定义 ▾` 动态调整人占座、物品占座及未用/久离分钟数，应用后即时重算全天工单。",
        focusSelector: "#thresholdBox",
      });
    }
    step6Items.push(
      {
        label: showLocate ? "证据原图 & 定位座位" : "单座证据原图",
        desc: showLocate
          ? "每张工单附带单座证据原图；点击 `定位座位` 会高亮平面图并自动放大实景画面对应 ROI。"
          : "每张工单附带清晰单座局部证据原图，辅助馆员核验桌面物品与在座状态。",
        focusSelector: "#ticketList .ticket-card:first-child",
      },
      {
        label: "可撤回人机协同终审",
        desc: "支持 `确认异常并处置` / `忽略` / `误报驳回` 且均可撤回；误报驳回会自动向已获提醒读者补发温和致歉。",
        focusSelector: "#ticketFilterBar",
      }
    );

    const step8Items = [
      {
        label: "自然语言多条件找座",
        desc: "点击上方`找座快捷提问`或输入时段、连坐时长、插座、靠窗避柱等需求，实时流式推荐匹配座位。",
        focusSelector: ".panel-reader-chat .quick-prompts",
      },
      {
        label: "仿交我办实时选座图",
        desc: "推荐卡片出现后，点 `前往预约 · 选座图` 可查看全绿/绿黄/全黄的实时排期平面图（一期只读不代下单）。",
        focusSelector: "#readerChatFeed",
      },
      {
        label: "设施/环境异常报修",
        desc: "点击橙色 `报修 019 号座插座故障` 或描述故障，经中台审核后自动派发馆员工单。",
        focusSelector: ".prompt-chip-report",
      },
    ];
    if (showRealEnv) {
      step8Items.push({
        label: "真实环境假设演示",
        desc: "点击右上角 `真实环境假设` 按钮，可悬浮播放一期真实场景下的 AI 找座流程短片。",
        focusSelector: "#btnRealEnvAssumption",
      });
    }

    const allSteps = [
      {
        id: "welcome",
        stepLabel: "",
        badge: "交互式实操引导",
        title: "欢迎体验 · 跟着高亮控件亲手操作全站功能",
        summary:
          "接下来会依次高亮页面上的真实按钮与面板，你可以直接点击、缩放、提问并查看实时反馈；悬停或点击引导窗内的功能卡片还能精准定位对应控件。",
        target: null,
        subTargets: [],
        view: null,
        prefer: "center",
        actionPrompt: "点击下方「开始动手体验」进入第 1 个高亮实操环节",
        targetTag: "",
        autoAdvanceMs: 0,
        items: [
          {
            label: "馆员全景监控台（/staff）",
            desc: "切换`视觉档位`、操控`因果时间轴`、体验`实景放大`、点击 `108 座平面图`、核验`工单`与`运维问答`。",
          },
          {
            label: "读者找座与信息中心（/reader）",
            desc: "自然语言`智能找座`、展开`仿交我办选座图`、`设施报修`派单与`单向温和提醒`。",
          },
          {
            label: "随时退出与重看",
            desc: "每一步均支持直接实操或点 `下一步 →` 跳过；按 `Esc` 退出，随时点顶栏 `?` 重新打开。",
          },
        ],
      },
      {
        id: "model-switch",
        stepLabel: "视觉档位",
        badge: "实操 1 · 视觉档位",
        title: "切换视觉模型档位",
        summary:
          "顶栏内置多档位实时视觉感知切换器（基础档 + 领域微调档），点击即可实时对比画面检测框与识别精度。",
        target: "#modelSwitch",
        subTargets: ["#modelSwitch .seg-btn:not(.active)"],
        view: { mode: "staff", mobileTab: "camera" },
        prefer: "bottom",
        targetTag: "👆 点击任意档位按钮试试",
        actionPrompt: "请直接点击上方高亮区内的任意视觉档位（如 n / s / x / sft / xft）",
        doneText: "已实时切换视觉档位！正在带你进入下一步...",
        autoAdvanceMs: 1100,
        items: [
          {
            label: "多档位即时对比",
            desc: "`n / s / m / l / x` 为通用档位，绿色 `sft / xft` 为领域微调档位，点击即可无刷新切换。",
            focusSelector: "#modelSwitch",
          },
          {
            label: "联动全局精度 KPI",
            desc: "切换后顶部`视觉感知精度`、画面目标框及底部评测条会立即同步更新。",
            focusSelector: "#kpiRibbon",
          },
        ],
        bindAction: (signal, onDone) => {
          const el = document.getElementById("modelSwitch");
          if (!el) return;
          el.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".seg-btn")) {
                onDone("已切换视觉档位！");
              }
            },
            { signal }
          );
        },
      },
      {
        id: "timeline",
        stepLabel: "因果回放",
        badge: "实操 2 · 因果回放",
        title: "操控全天实景时间轴与高光剧本",
        summary:
          "基于 2026-10-29 主馆 C200 东区 175 帧全天实景（每 5 分钟一帧），严格因果推演、零未来数据泄露。",
        target: ".timeline-bar",
        subTargets: showHighlights
          ? ["#btnPlay", "#highlightsStrip"]
          : ["#btnPlay", "#frameSlider"],
        view: { mode: "staff", mobileTab: "camera" },
        prefer: "bottom",
        targetTag: showHighlights ? "👆 点高光节点或播放/拖动进度条" : "👆 点播放或拖动时间轴",
        actionPrompt: showHighlights
          ? "请点击右侧任意高光剧本（如「14:45 下午高峰」），或点击「▶ 播放全天」/ 拖动进度条"
          : "请点击「▶ 播放全天」、切帧按钮或拖动时间轴进度条",
        doneText: "已触发全天因果时间轴！画面与四维 KPI 已同步更新",
        autoAdvanceMs: 1200,
        items: [
          {
            label: "播放与倍速控制",
            desc: "点击 `▶ 播放全天`、`◀ / ▶` 逐帧切换或调节 `1x / 2x / 4x` 倍速与拖动进度条。",
            focusSelector: ".playback-group",
          },
          ...(showHighlights
            ? [
                {
                  label: "典型异常高光直达",
                  desc: "点击 `08:05 清晨开馆`、`11:27 留物`、`14:45 下午高峰` 等胶囊一键跳转关键场景。",
                  focusSelector: "#highlightsStrip",
                },
              ]
            : []),
        ],
        bindAction: (signal, onDone) => {
          const bar = document.querySelector(".timeline-bar");
          if (!bar) return;
          bar.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".hl-chip, #btnPlay, #btnPrev, #btnNext")) {
                onDone("已切换实景时刻！");
              }
            },
            { signal }
          );
          document.getElementById("frameSlider")?.addEventListener(
            "change",
            () => onDone("已定位至新时刻！"),
            { signal }
          );
        },
      },
      {
        id: "camera",
        stepLabel: "实景感知",
        badge: "实操 3 · 实景感知",
        title: "实景画面自适应放大与叠加层",
        summary:
          "实时叠加全区座位 ROI、检测框与异常告警，并支持按景深对远近排座位自适应局部放大核验。",
        target: ".panel-camera",
        subTargets: [
          ...(showImgSrc ? ["#imageSourceSwitch"] : []),
          ".panel-camera .chip-toggle",
          "#cameraStage",
        ],
        view: { mode: "staff", mobileTab: "camera" },
        prefer: "right",
        targetTag: "👆 点击画面放大，或点右上角开关",
        actionPrompt: "请直接点击高亮实景画面中的任意座位放大细节，或切换右上角 ROI / 检测框开关",
        doneText: "很棒！你可以继续缩放观察，看完点击「下一步 →」",
        autoAdvanceMs: 0,
        items: step4Items,
        bindAction: (signal, onDone) => {
          document.getElementById("cameraStage")?.addEventListener(
            "click",
            () => onDone("已触发实景自适应局部放大！"),
            { signal }
          );
          ["chkRoi", "chkBbox"].forEach((id) => {
            document.getElementById(id)?.addEventListener(
              "change",
              () => onDone("已切换画面叠加层显示！"),
              { signal }
            );
          });
          document.getElementById("imageSourceSwitch")?.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".seg-btn")) onDone("已切换画面源版本！");
            },
            { signal }
          );
        },
      },
      {
        id: "floorplan",
        stepLabel: "108 座平面图",
        badge: "实操 4 · 108 座平面图",
        title: "点击 108 座实时态势平面图查轨迹",
        summary:
          "将实景视觉感知与交我办预约态融合渲染到 108 座平面图，点任意座位可下钻完整当日排期与逐帧轨迹。",
        target: ".panel-floorplan",
        subTargets: ["#floorplanGrid"],
        view: { mode: "staff", mobileTab: "camera" },
        prefer: "right",
        targetTag: "👆 点击任意一个座位格子",
        actionPrompt: "请在高亮平面图中任意点击一个座位，查看它的当日排期与状态轨迹",
        doneText: "已打开单座详情弹窗！浏览完可直接点「下一步 →」",
        autoAdvanceMs: 0,
        items: step5Items,
        bindAction: (signal, onDone) => {
          document.getElementById("floorplanGrid")?.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".seat-cell, [data-seat-id]")) {
                onDone("已打开单座排期与轨迹弹窗！");
              }
            },
            { signal }
          );
        },
      },
      {
        id: "tickets",
        stepLabel: "馆员工单终审",
        badge: "实操 5 · 馆员工单终审",
        title: "馆员预警核验工单（人机协同）",
        summary:
          "智能体只负责感知预警与证据留存，绝不自动扣分或强行释座；最终核验处置权 100% 归管理员。",
        target: ".panel-librarian",
        subTargets: [
          ...(showThresholds ? ["#btnToggleThresholds"] : []),
          "#ticketFilterBar",
          "#ticketList .ticket-card:first-child",
        ],
        view: { mode: "staff", mobileTab: "librarian", librarianTab: "tickets" },
        prefer: "left",
        targetTag: "👆 试试筛工单、调阈值或点「定位座位」",
        actionPrompt: showThresholds
          ? "请点击筛选标签（如「全部」）、展开「自定义」阈值，或点击工单「定位座位 / 看轨迹」"
          : "请点击筛选标签（如「全部」/「宽限观察」），或点击工单上的「定位座位 / 看轨迹」",
        doneText: "已体验馆员核验工作流！准备好后点击「下一步 →」",
        autoAdvanceMs: 0,
        items: step6Items,
        bindAction: (signal, onDone) => {
          const panel = document.getElementById("ltabTickets");
          if (!panel) return;
          panel.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.("button[data-locate]")) {
                // "定位座位" scrolls the floorplan & auto-zooms the camera: get out of the way
                duck({ text: "已为你让开视线，请看平面图高亮与实景自动放大效果", holdMs: 6000 });
                onDone("已定位座位！请注意平面图高亮与实景画面自适应放大");
                return;
              }
              if (
                e.target?.closest?.(
                  ".filter-chip, #btnToggleThresholds, .ticket-card button, .ticket-thumb"
                )
              ) {
                onDone("已操作馆员核验工作台！");
              }
            },
            { signal }
          );
        },
      },
      {
        id: "ops-qa",
        stepLabel: "馆员运维助手",
        badge: "实操 6 · 馆员运维助手",
        title: "馆员智能运维自然语言问答",
        summary:
          "已为你切换至「智能运维问答」页签。馆员专属智能体仅挂载只读运维工具，实时流式展示多步工具调用。",
        target: ".panel-librarian",
        subTargets: ["#ltabOps .quick-prompts", "#librarianChatForm"],
        view: { mode: "staff", mobileTab: "librarian", librarianTab: "ops" },
        prefer: "left",
        targetTag: "👆 点一个快捷提问试试 AI 运维问答",
        actionPrompt: "请点击高亮区上方任意一个快捷提问（如「当前态势与待核验汇总」），观察实时流式分析",
        doneText: "馆员智能体已开始响应！看完流式回答后点「下一步 →」",
        autoAdvanceMs: 0,
        items: [
          {
            label: "一键盘点空间运维",
            desc: "点击 `当前态势与待核验汇总`、`今日占座热点统计` 或 `查 LC2-E-097 轨迹` 立即体验。",
            focusSelector: "#ltabOps .quick-prompts",
          },
          {
            label: "透明轨迹 & 随时打断",
            desc: "可视化每一步 `INTENT / TOOL / RESULT`，生成中可随时点 `暂停` 或输入新问题打断续问。",
            focusSelector: "#librarianChatForm",
          },
        ],
        bindAction: (signal, onDone) => {
          const ops = document.getElementById("ltabOps");
          if (!ops) return;
          ops.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".prompt-chip")) {
                onDone("已向馆员智能体提问！");
              }
            },
            { signal }
          );
          document.getElementById("librarianChatForm")?.addEventListener(
            "submit",
            () => onDone("已发送自然语言运维问题！"),
            { signal }
          );
        },
      },
      {
        id: "our-workbench",
        stepLabel: "内部自进化工作台",
        badge: "实操 7 · 自进化闭环",
        title: "内部自进化工作台（/our）与双通道反馈闭环",
        summary:
          "馆员对工单的「误报驳回」与全站「提建议 / 报 Bug」都会持久化留存，汇总到内部自进化工作台供团队复盘与版本演进。",
        target: ".librarian-internal-foot",
        subTargets: ["#btnOpenOurPortal"],
        view: { mode: "staff", mobileTab: "librarian", librarianTab: "tickets" },
        prefer: "top",
        targetTag: "👆 这里是自进化闭环入口",
        actionPrompt:
          "馆员工作台底栏提供「内部自进化工作台 (/our)」低调入口，普通读者端不展示；引导期间点击会在新标签页打开，不影响当前进度",
        doneText: "已了解自进化闭环入口！点击「下一步 →」继续",
        autoAdvanceMs: 0,
        items: [
          {
            label: "双通道反馈持久化",
            desc: "馆员 `误报驳回`（含证据原图快照与补充截图）与全站 `提建议 / 报 Bug` 分别写入 `false_positive_reports/` 与 `user_feedback/`。",
            focusSelector: "#btnOpenOurPortal",
          },
          {
            label: "只读直入 + 口令解锁写操作",
            desc: "`/our` 免登录可浏览四大板块历史与证据灯箱；撰写处理建议与流转状态需验证内部操作口令。",
          },
          {
            label: "部署前自进化门禁",
            desc: "每次部署前自动检查两通道 `PENDING` 队列，`PENDING > 0` 时物理阻断发版，确保反馈不积压。",
          },
        ],
        bindAction: (signal, onDone) => {
          const foot = document.querySelector(".librarian-internal-foot");
          if (!foot) return;
          foot.addEventListener(
            "click",
            (e) => {
              const link = e.target?.closest?.("#btnOpenOurPortal");
              if (!link) return;
              // Open the workbench in a new tab so the guided tour keeps its progress
              e.preventDefault();
              const href = link.getAttribute("href") || "/our";
              window.open(href, "_blank", "noopener");
              onDone("已在「新标签页」打开内部自进化工作台，本页引导进度保持不变！");
            },
            { signal }
          );
        },
      },
      {
        id: "reader-chat",
        stepLabel: "读者智能找座",
        badge: "实操 8 · 读者智能找座",
        title: "读者自然语言找座、选座图与报修",
        summary:
          "已为你切至读者视角（/reader）。支持多条件找座推荐、展开仿交我办实时选座平面图及设施故障报修。",
        target: ".panel-reader-chat",
        subTargets: [
          ".panel-reader-chat .quick-prompts",
          ...(showRealEnv ? ["#btnRealEnvAssumption"] : []),
          "#readerChatForm",
        ],
        view: { mode: "reader", mobileTab: "reader" },
        prefer: "right",
        targetTag: "👆 点任意找座/报修标签体验 AI 推荐",
        actionPrompt:
          "请点击高亮区上方任意快捷提问（找座或报修），推荐卡片出现后还可点「前往预约 · 选座图」查看实时平面图",
        doneText: "已触发读者助手！可以点推荐卡片「前往预约 · 选座图」，体验完点「下一步 →」",
        autoAdvanceMs: 0,
        items: step8Items,
        bindAction: (signal, onDone) => {
          const panel = document.querySelector(".panel-reader-chat");
          if (!panel) return;
          panel.addEventListener(
            "click",
            (e) => {
              if (e.target?.closest?.(".booking-cta")) {
                onDone("已展开仿交我办实时选座平面图！");
              } else if (e.target?.closest?.(".prompt-chip")) {
                onDone("读者助手已开始规划！卡片出现后可点「前往预约 · 选座图」");
              } else if (e.target?.closest?.("#btnRealEnvAssumption")) {
                onDone("已打开「真实环境假设」流程演示视频！");
              }
            },
            { signal }
          );
          document.getElementById("readerChatForm")?.addEventListener(
            "submit",
            () => onDone("已发送读者找座/报修需求！"),
            { signal }
          );
        },
      },
      {
        id: "inbox",
        stepLabel: "信息中心",
        badge: "实操 9 · 信息中心",
        title: "模拟「交我办·信息中心」单向提醒",
        summary:
          "向读者推送温和、单向只读的异常提醒，杜绝远程“续命”漏洞，同时兼顾误报自动致歉的人文体验。",
        target: ".panel-inbox",
        subTargets: ["#inboxList", ".inbox-notice"],
        view: { mode: "reader", mobileTab: "inbox" },
        prefer: "left",
        targetTag: "👆 滑动或点击浏览单向提醒记录",
        actionPrompt: "可以在右侧滑动或点击浏览温和提醒与自动消警状态，看完点击「下一步 →」",
        doneText: "已浏览信息中心通知机制！点击「下一步 →」看最后一站",
        autoAdvanceMs: 0,
        items: [
          {
            label: "单次幂等 · 自动消警",
            desc: "同一异常仅发 `1 次`温和提醒；读者宽限期内回座或刷闸机暂离/签退自动消警，超时才转馆员核验。",
            focusSelector: "#inboxList",
          },
          {
            label: "试运营误报致歉闭环",
            desc: "若工单经馆员判定为 `误报驳回`，系统会自动补发一条`试运营温和致歉通知`。",
            focusSelector: ".inbox-notice",
          },
        ],
        bindAction: (signal, onDone) => {
          const inbox = document.getElementById("inboxList");
          if (!inbox) return;
          inbox.addEventListener("scroll", () => onDone("已浏览通知列表！"), {
            signal,
            passive: true,
          });
          inbox.addEventListener("click", () => onDone("已查看信息中心通知！"), { signal });
        },
      },
      {
        id: "utilities",
        stepLabel: "个性化与反馈",
        badge: "实操 10 · 个性化与反馈",
        title: showFeedback ? "日夜间模式切换 & 自进化反馈入口" : "日夜间模式 & 随时重看引导",
        summary: mobile
          ? "顶栏工具区可随时切换日夜间视觉主题、重看引导教程" +
            (showFeedback ? "，或附带截图提交建议与 Bug 推动系统自进化。" : "。")
          : "顶栏右侧汇总了日夜间模式、引导重看入口「?」" +
            (showFeedback ? "以及「提建议 / 报 Bug」全站自进化反馈通道。" : "。"),
        target: "#topUtilityGroup",
        subTargets: [
          "#btnThemeToggle",
          "#btnStartTour",
          ...(showFeedback ? ["#btnOpenFeedback"] : []),
        ],
        view: { mode: "staff", mobileTab: "camera" },
        prefer: "bottom",
        targetTag: "👆 点击月亮/太阳试试切换日夜间主题",
        actionPrompt: showFeedback
          ? "请点击高亮区里的日/夜间图标体验主题切换（也可以了解「提建议 / 报 Bug」入口）"
          : "请点击高亮区里的日/夜间图标体验主题切换，然后点击「完成引导 ✓」",
        doneText: "主题切换丝滑生效！全站功能已全部上手，点击「完成引导 ✓」开始探索吧",
        autoAdvanceMs: 0,
        items: [
          {
            label: "日间 / 夜间模式",
            desc: "点击 `🌙 / ☀️` 同步切换全站面板、平面图与弹窗主题。",
            focusSelector: "#btnThemeToggle",
          },
          {
            label: "「?」随时重看本教程",
            desc: "随时点击顶栏 `?` 按钮即可再次打开这套高亮实操引导。",
            focusSelector: "#btnStartTour",
          },
          ...(showFeedback
            ? [
                {
                  label: "「提建议 / 报 Bug」自进化通道",
                  desc: "点击 `提建议 / 报 Bug` 支持粘贴或上传截图反馈建议，纳入系统版本自进化闭环。",
                  focusSelector: "#btnOpenFeedback",
                },
              ]
            : []),
        ],
        bindAction: (signal, onDone) => {
          document.getElementById("btnThemeToggle")?.addEventListener(
            "click",
            () => onDone("已切换日/夜间模式！"),
            { signal }
          );
          document.getElementById("btnOpenFeedback")?.addEventListener(
            "click",
            () => onDone("已打开系统自进化反馈窗口！"),
            { signal }
          );
        },
      },
    ];

    // Respect /setting "新手引导教程" multi-select: keep only enabled steps and renumber hands-on badges
    const enabledIds = getEnabledStepIds();
    const showOurEntry = settingOn("show_our_portal_entry", true);
    const kept = allSteps.filter((s) => {
      // The /our step only makes sense while its low-key entry is actually rendered
      if (s.id === "our-workbench" && !showOurEntry) return false;
      return enabledIds ? enabledIds.has(s.id) : true;
    });
    const finalSteps = kept.length ? kept : allSteps.slice(0, 1);
    let handsOnNo = 0;
    finalSteps.forEach((s) => {
      if (s.stepLabel) {
        handsOnNo += 1;
        s.badge = `实操 ${handsOnNo} · ${s.stepLabel}`;
      }
    });
    return finalSteps;
  }

  function ensureDom() {
    if (rootEl) return;
    rootEl = document.createElement("div");
    rootEl.id = "zagentTourRoot";
    rootEl.className = "tour-root hidden";
    rootEl.innerHTML = `
      <div class="tour-scrim-full hidden" id="tourScrimFull" aria-hidden="true"></div>
      <div class="tour-scrim tour-scrim-top hidden" id="tourScrimTop" aria-hidden="true"></div>
      <div class="tour-scrim tour-scrim-right hidden" id="tourScrimRight" aria-hidden="true"></div>
      <div class="tour-scrim tour-scrim-bottom hidden" id="tourScrimBottom" aria-hidden="true"></div>
      <div class="tour-scrim tour-scrim-left hidden" id="tourScrimLeft" aria-hidden="true"></div>
      <div class="tour-spotlight hidden" id="tourSpotlight" aria-hidden="true">
        <span class="tour-target-tag hidden" id="tourTargetTag"></span>
      </div>
      <section class="tour-popover" id="tourPopover" role="dialog" aria-modal="false" aria-labelledby="tourStepTitle" tabindex="-1">
        <div class="tour-duck-hint" id="tourDuckHint">
          <span class="tour-duck-ico" aria-hidden="true">👀</span>
          <span class="tour-duck-text" id="tourDuckText">已为你让开视线，请查看定位效果</span>
          <button type="button" class="tour-duck-btn" id="tourBtnUnduck">继续引导 →</button>
        </div>        <div class="tour-pop-head">
          <div class="tour-pop-meta">
            <span class="tour-step-badge" id="tourStepBadge">交互式实操引导</span>
            <span class="tour-step-counter mono" id="tourStepCounter">1 / 10</span>
          </div>
          <button type="button" class="tour-close-btn" id="tourBtnClose" aria-label="关闭新手引导" title="关闭引导 (Esc)">✕</button>
        </div>
        <div class="tour-action-banner" id="tourActionBanner">
          <span class="tour-action-ico" id="tourActionIco" aria-hidden="true">👆</span>
          <span class="tour-action-text" id="tourActionText"></span>
        </div>
        <div class="tour-pop-body" id="tourPopBody">
          <h3 class="tour-pop-title" id="tourStepTitle"></h3>
          <p class="tour-pop-summary" id="tourStepSummary"></p>
          <ul class="tour-feature-list" id="tourFeatureList"></ul>
        </div>
        <div class="tour-pop-bottom">
          <div class="tour-dots" id="tourDots" role="tablist" aria-label="引导步骤快捷导航"></div>
          <div class="tour-pop-foot">
            <button type="button" class="tour-skip-btn" id="tourBtnSkip">跳过引导</button>
            <div class="tour-nav-group">
              <button type="button" class="tour-btn-secondary" id="tourBtnPrev">上一步</button>
              <button type="button" class="tour-btn-primary" id="tourBtnNext">开始动手体验 →</button>
            </div>
          </div>
        </div>
      </section>
    `;
    document.body.appendChild(rootEl);

    scrimFullEl = rootEl.querySelector("#tourScrimFull");
    scrimTopEl = rootEl.querySelector("#tourScrimTop");
    scrimRightEl = rootEl.querySelector("#tourScrimRight");
    scrimBottomEl = rootEl.querySelector("#tourScrimBottom");
    scrimLeftEl = rootEl.querySelector("#tourScrimLeft");
    spotlightEl = rootEl.querySelector("#tourSpotlight");
    targetTagEl = rootEl.querySelector("#tourTargetTag");
    popoverEl = rootEl.querySelector("#tourPopover");

    const nudgeTarget = () => {
      if (!active || !spotlightEl || spotlightEl.classList.contains("hidden")) return;
      spotlightEl.classList.remove("is-nudge");
      void spotlightEl.offsetWidth;
      spotlightEl.classList.add("is-nudge");
      const banner = rootEl.querySelector("#tourActionBanner");
      if (banner) {
        banner.classList.remove("is-nudge");
        void banner.offsetWidth;
        banner.classList.add("is-nudge");
      }
    };
    [scrimTopEl, scrimRightEl, scrimBottomEl, scrimLeftEl].forEach((el) => {
      el.addEventListener("click", nudgeTarget);
    });

    // Hovering or clicking a feature item inside the guide window intensely highlights that exact control on the page
    const featureList = rootEl.querySelector("#tourFeatureList");
    featureList.addEventListener("pointerenter", (e) => {
      const li = e.target?.closest?.("li[data-focus-sel]");
      if (!li) return;
      featureList.querySelectorAll("li.is-focused").forEach((el) => el.classList.remove("is-focused"));
      li.classList.add("is-focused");
      highlightFocusSelector(li.dataset.focusSel, { scroll: false });
    }, true);
    featureList.addEventListener("pointerleave", () => {
      featureList.querySelectorAll("li.is-focused").forEach((el) => el.classList.remove("is-focused"));
      clearFocusHighlight();
    });
    featureList.addEventListener("click", (e) => {
      const li = e.target?.closest?.("li[data-focus-sel]");
      if (!li) return;
      featureList.querySelectorAll("li.is-focused").forEach((el) => el.classList.remove("is-focused"));
      li.classList.add("is-focused");
      highlightFocusSelector(li.dataset.focusSel, { scroll: true });
    });

    rootEl.querySelector("#tourBtnClose").addEventListener("click", () => close("skipped"));
    rootEl.querySelector("#tourBtnSkip").addEventListener("click", () => close("skipped"));
    rootEl.querySelector("#tourBtnUnduck")?.addEventListener("click", () => unduck());
    rootEl.querySelector("#tourBtnPrev").addEventListener("click", () => goTo(currentIdx - 1));
    rootEl.querySelector("#tourBtnNext").addEventListener("click", () => {
      if (currentIdx >= steps.length - 1) {
        close("completed");
      } else {
        goTo(currentIdx + 1);
      }
    });

    rootEl.querySelector("#tourDots").addEventListener("click", (e) => {
      const btn = e.target?.closest?.("button[data-tour-idx]");
      if (!btn) return;
      const idx = Number(btn.dataset.tourIdx);
      if (Number.isInteger(idx) && idx >= 0 && idx < steps.length) {
        goTo(idx);
      }
    });
  }

  function clearStepActionBinding() {
    if (stepAbortCtrl) {
      stepAbortCtrl.abort();
      stepAbortCtrl = null;
    }
    if (autoAdvanceTimer) {
      clearTimeout(autoAdvanceTimer);
      autoAdvanceTimer = null;
    }
    const prevStep = steps[currentIdx];
    if (prevStep && typeof prevStep.onExit === "function") {
      try {
        prevStep.onExit();
      } catch {
        // Ignore cleanup errors from a step
      }
    }
    unduck({ silent: true });
  }

  /**
   * Temporarily step the guide aside so the user can actually watch a live effect
   * (e.g. "定位座位" scrolls the floorplan & auto-zooms the camera under the popover).
   */
  function duck({ text = "", holdMs = 0 } = {}) {
    if (!active || !popoverEl) return;
    if (duckTimer) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    ducked = true;
    popoverEl.classList.add("is-ducked");
    // Inline left/top/max-height from the previous placement would override the ducked CSS
    popoverEl.style.left = "";
    popoverEl.style.top = "";
    popoverEl.style.right = "";
    popoverEl.style.bottom = "";
    popoverEl.style.maxHeight = "";
    // Clear the dimming layers so the live effect (floorplan pulse + camera auto-zoom) is seen in full colour
    scrimFullEl?.classList.add("hidden");
    hideFourPanelScrims();
    spotlightEl?.classList.add("hidden");
    targetTagEl?.classList.add("hidden");
    clearSubHighlights();
    const textEl = rootEl?.querySelector("#tourDuckText");
    if (textEl && text) textEl.textContent = text;
    if (holdMs > 0) {
      duckTimer = setTimeout(() => unduck(), holdMs);
    }
  }

  function unduck({ silent = false } = {}) {
    if (duckTimer) {
      clearTimeout(duckTimer);
      duckTimer = null;
    }
    if (!ducked) return;
    ducked = false;
    popoverEl?.classList.remove("is-ducked");
    if (!silent) {
      applySubHighlights(steps[currentIdx]);
      positionStepVisuals(steps[currentIdx]);
    }
  }

  function isDucked() {
    return ducked;
  }

  function syncModalCompactMode() {
    if (!active || !popoverEl) return;
    const subOverlayOpen = Boolean(bridge?.isAnyBlockingModalOpen?.());
    popoverEl.classList.toggle("is-modal-compact", subOverlayOpen);
    if (!subOverlayOpen) {
      scheduleReposition();
    } else {
      popoverEl.classList.remove("is-centered", "is-sheet");
      popoverEl.style.left = "";
      popoverEl.style.top = "";
      popoverEl.style.right = "14px";
      const nav = document.getElementById("mobileBottomNav");
      const navVisible = nav && window.getComputedStyle(nav).display !== "none";
      popoverEl.style.bottom = `${navVisible ? nav.offsetHeight + 10 : 14}px`;
      popoverEl.style.maxHeight = "";
    }
  }

  function startModalObserver() {
    if (modalObserver) return;
    const ids = ["seatModal", "bookingMapModal", "fpRejectModal", "userFeedbackModal", "realEnvFloat"];
    modalObserver = new MutationObserver(() => {
      if (active) syncModalCompactMode();
    });
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) modalObserver.observe(el, { attributes: true, attributeFilter: ["class"] });
    });
  }

  function stopModalObserver() {
    if (modalObserver) {
      modalObserver.disconnect();
      modalObserver = null;
    }
  }

  function getSafeBounds() {
    const topbar = document.querySelector(".topbar");
    const topbarPos = topbar ? window.getComputedStyle(topbar).position : "static";
    const safeTop =
      topbar && topbarPos === "sticky"
        ? Math.ceil(topbar.getBoundingClientRect().bottom) + 8
        : 10;

    const nav = document.getElementById("mobileBottomNav");
    const navVisible = nav && window.getComputedStyle(nav).display !== "none";
    const safeBottom = window.innerHeight - (navVisible ? nav.offsetHeight + 10 : 12);
    return { safeTop, safeBottom };
  }

  function scrollTargetIntoSafeView(target) {
    if (!target) {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    if (target.closest(".topbar")) {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    const { safeTop, safeBottom } = getSafeBounds();
    const rect = target.getBoundingClientRect();
    const visibleHeight = Math.max(120, safeBottom - safeTop);
    const needsScroll =
      rect.top < safeTop - 4 ||
      rect.bottom > safeBottom + 4 ||
      rect.height > visibleHeight * 0.85;
    if (!needsScroll) return;

    const targetAbsTop = window.scrollY + rect.top;
    const desiredTop = Math.max(0, Math.round(targetAbsTop - safeTop - 10));
    if (Math.abs(desiredTop - window.scrollY) > 6) {
      window.scrollTo({ top: desiredTop, behavior: "smooth" });
    }
  }

  function setFourPanelScrims(left, top, width, height) {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const right = Math.min(vw, left + width);
    const bottom = Math.min(vh, top + height);

    scrimFullEl.classList.add("hidden");
    [scrimTopEl, scrimRightEl, scrimBottomEl, scrimLeftEl].forEach((el) => el.classList.remove("hidden"));

    scrimTopEl.style.top = "0px";
    scrimTopEl.style.left = "0px";
    scrimTopEl.style.width = `${vw}px`;
    scrimTopEl.style.height = `${Math.max(0, Math.round(top))}px`;

    scrimBottomEl.style.top = `${Math.max(0, Math.round(bottom))}px`;
    scrimBottomEl.style.left = "0px";
    scrimBottomEl.style.width = `${vw}px`;
    scrimBottomEl.style.height = `${Math.max(0, Math.round(vh - bottom))}px`;

    scrimLeftEl.style.top = `${Math.max(0, Math.round(top))}px`;
    scrimLeftEl.style.left = "0px";
    scrimLeftEl.style.width = `${Math.max(0, Math.round(left))}px`;
    scrimLeftEl.style.height = `${Math.max(0, Math.round(bottom - top))}px`;

    scrimRightEl.style.top = `${Math.max(0, Math.round(top))}px`;
    scrimRightEl.style.left = `${Math.max(0, Math.round(right))}px`;
    scrimRightEl.style.width = `${Math.max(0, Math.round(vw - right))}px`;
    scrimRightEl.style.height = `${Math.max(0, Math.round(bottom - top))}px`;
  }

  function hideFourPanelScrims() {
    [scrimTopEl, scrimRightEl, scrimBottomEl, scrimLeftEl].forEach((el) => el.classList.add("hidden"));
  }

  function positionStepVisuals(step) {
    if (!active || !popoverEl || !spotlightEl) return;
    if (ducked) return;

    if (bridge?.isAnyBlockingModalOpen?.()) {
      syncModalCompactMode();
      return;
    }

    const target = step?.target ? document.querySelector(step.target) : null;
    const hasVisibleTarget = Boolean(target && isElementVisible(target));
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const { safeTop } = getSafeBounds();

    popoverEl.classList.remove("is-centered", "is-sheet", "is-modal-compact");
    popoverEl.style.left = "";
    popoverEl.style.top = "";
    popoverEl.style.right = "";
    popoverEl.style.bottom = "";
    popoverEl.style.maxHeight = "";

    if (!hasVisibleTarget) {
      hideFourPanelScrims();
      scrimFullEl.classList.remove("hidden");
      spotlightEl.classList.add("hidden");
      popoverEl.classList.add("is-centered");
      const maxH = Math.max(240, vh - POPOVER_MARGIN * 2);
      popoverEl.style.maxHeight = `${maxH}px`;
      return;
    }

    const raw = target.getBoundingClientRect();
    const isTopbarTarget = Boolean(target.closest(".topbar"));
    const clampTop = isTopbarTarget ? 4 : Math.max(4, safeTop - 6);
    const clampBottom = vh - 6;

    const visTop = Math.max(clampTop, raw.top - SPOTLIGHT_PAD);
    const visBottom = Math.min(clampBottom, raw.bottom + SPOTLIGHT_PAD);
    const visLeft = Math.max(4, raw.left - SPOTLIGHT_PAD);
    const visRight = Math.min(vw - 4, raw.right + SPOTLIGHT_PAD);

    const spotW = Math.max(28, visRight - visLeft);
    const spotH = Math.max(28, visBottom - visTop);

    setFourPanelScrims(visLeft, visTop, spotW, spotH);

    spotlightEl.classList.remove("hidden");
    spotlightEl.style.left = `${Math.round(visLeft)}px`;
    spotlightEl.style.top = `${Math.round(visTop)}px`;
    spotlightEl.style.width = `${Math.round(spotW)}px`;
    spotlightEl.style.height = `${Math.round(spotH)}px`;

    const isDone = completedStepIds.has(step.id);
    if (step.targetTag) {
      targetTagEl.classList.remove("hidden");
      targetTagEl.textContent = isDone ? "✓ 已完成实操" : step.targetTag;
      targetTagEl.classList.toggle("is-done", isDone);
      targetTagEl.classList.toggle("is-below", visTop < 36);
    } else {
      targetTagEl.classList.add("hidden");
    }

    if (isNarrowSheetViewport()) {
      popoverEl.classList.add("is-sheet");
      const nav = document.getElementById("mobileBottomNav");
      const navVisible = nav && window.getComputedStyle(nav).display !== "none";
      const bottomOffset = navVisible ? nav.offsetHeight + 10 : POPOVER_MARGIN;
      const sheetMaxH = Math.max(210, Math.min(Math.round(vh * 0.48), vh - bottomOffset - 60));
      popoverEl.style.left = `${POPOVER_MARGIN}px`;
      popoverEl.style.right = `${POPOVER_MARGIN}px`;
      popoverEl.style.bottom = `${bottomOffset}px`;
      popoverEl.style.maxHeight = `${sheetMaxH}px`;
      return;
    }

    const gap = 16;
    const popMaxH = Math.max(240, vh - POPOVER_MARGIN * 2);
    popoverEl.style.maxHeight = `${popMaxH}px`;

    const popRect = popoverEl.getBoundingClientRect();
    const pw = Math.min(popRect.width || 400, vw - POPOVER_MARGIN * 2);
    const ph = Math.min(popRect.height || 340, popMaxH);

    const spaceBottom = vh - POPOVER_MARGIN - (visBottom + gap);
    const spaceTop = visTop - gap - POPOVER_MARGIN;
    const spaceRight = vw - POPOVER_MARGIN - (visRight + gap);
    const spaceLeft = visLeft - gap - POPOVER_MARGIN;

    const orderMap = {
      bottom: ["bottom", "top", "right", "left"],
      top: ["top", "bottom", "right", "left"],
      right: ["right", "left", "bottom", "top"],
      left: ["left", "right", "bottom", "top"],
    };
    const candidates = orderMap[step.prefer || "bottom"] || ["bottom", "right", "left", "top"];

    const fits = {
      bottom: spaceBottom >= ph,
      top: spaceTop >= ph,
      right: spaceRight >= pw,
      left: spaceLeft >= pw,
    };

    let chosen = candidates.find((side) => fits[side]) || null;
    if (!chosen) {
      const scored = [
        { side: "right", ratio: spaceRight / Math.max(1, pw) },
        { side: "left", ratio: spaceLeft / Math.max(1, pw) },
        { side: "bottom", ratio: spaceBottom / Math.max(1, ph) },
        { side: "top", ratio: spaceTop / Math.max(1, ph) },
      ].sort((a, b) => b.ratio - a.ratio);
      chosen = scored[0].ratio >= 0.72 ? scored[0].side : "corner";
    }

    let left = 0;
    let top = 0;
    const spotCenterX = visLeft + spotW / 2;
    const spotCenterY = visTop + spotH / 2;

    if (chosen === "bottom") {
      top = visBottom + gap + (visTop < 36 ? 22 : 0);
      left = spotCenterX - pw / 2;
    } else if (chosen === "top") {
      top = visTop - gap - ph;
      left = spotCenterX - pw / 2;
    } else if (chosen === "right") {
      left = visRight + gap;
      top = Math.max(safeTop, Math.min(spotCenterY - ph / 2, vh - POPOVER_MARGIN - ph));
    } else if (chosen === "left") {
      left = visLeft - gap - pw;
      top = Math.max(safeTop, Math.min(spotCenterY - ph / 2, vh - POPOVER_MARGIN - ph));
    } else {
      left = vw - pw - POPOVER_MARGIN - 6;
      top = vh - ph - POPOVER_MARGIN - 6;
    }

    left = Math.max(POPOVER_MARGIN, Math.min(left, vw - pw - POPOVER_MARGIN));
    top = Math.max(POPOVER_MARGIN, Math.min(top, vh - ph - POPOVER_MARGIN));

    popoverEl.style.left = `${Math.round(left)}px`;
    popoverEl.style.top = `${Math.round(top)}px`;
  }

  function updateActionBanner(step, customDoneMsg = null) {
    const banner = rootEl.querySelector("#tourActionBanner");
    const ico = rootEl.querySelector("#tourActionIco");
    const txt = rootEl.querySelector("#tourActionText");
    const nextBtn = rootEl.querySelector("#tourBtnNext");
    if (!banner || !ico || !txt) return;

    const isWelcome = !step.target;
    const isDone = completedStepIds.has(step.id);

    banner.classList.toggle("hidden", isWelcome);
    banner.classList.toggle("is-done", isDone);
    if (!isWelcome) {
      ico.textContent = isDone ? "✓" : "👆";
      txt.textContent = isDone ? customDoneMsg || step.doneText || "已完成实操！" : step.actionPrompt || "";
    }

    if (spotlightEl) {
      spotlightEl.classList.toggle("is-done", isDone);
    }
    if (targetTagEl && step.targetTag) {
      targetTagEl.textContent = isDone ? "✓ 已完成实操" : step.targetTag;
      targetTagEl.classList.toggle("is-done", isDone);
    }
    if (nextBtn) {
      nextBtn.classList.toggle("is-ready-pulse", isDone && currentIdx < steps.length - 1);
    }
  }

  function renderStepContent(step, idx) {
    rootEl.querySelector("#tourStepBadge").textContent = step.badge || "交互引导";
    rootEl.querySelector("#tourStepCounter").textContent = `${idx + 1} / ${steps.length}`;
    rootEl.querySelector("#tourStepTitle").textContent = step.title || "";
    rootEl.querySelector("#tourStepSummary").textContent = step.summary || "";

    const listEl = rootEl.querySelector("#tourFeatureList");
    listEl.innerHTML = (step.items || [])
      .map((it) => {
        const focusAttr = it.focusSelector
          ? ` data-focus-sel="${escapeHtml(it.focusSelector)}" title="悬停或点击高亮页面中对应的真实控件"`
          : "";
        const focusBadge = it.focusSelector
          ? '<span class="tour-item-locate" aria-hidden="true">定位高亮</span>'
          : "";
        return `<li class="tour-feature-item${it.focusSelector ? " has-focus" : ""}"${focusAttr}>
          <div class="tour-item-head">
            <strong class="tour-item-pill">${escapeHtml(it.label)}</strong>
            ${focusBadge}
          </div>
          <span class="tour-item-desc">${formatRichText(it.desc)}</span>
        </li>`;
      })
      .join("");

    const dotsEl = rootEl.querySelector("#tourDots");
    dotsEl.innerHTML = steps
      .map(
        (s, i) =>
          `<button type="button" class="tour-dot${i === idx ? " active" : ""}${
            completedStepIds.has(s.id) ? " is-done" : ""
          }" data-tour-idx="${i}" role="tab" aria-selected="${
            i === idx ? "true" : "false"
          }" aria-label="第 ${i + 1} 步：${escapeHtml(s.title)}" title="${i + 1}. ${escapeHtml(
            s.title
          )}"></button>`
      )
      .join("");

    const prevBtn = rootEl.querySelector("#tourBtnPrev");
    const nextBtn = rootEl.querySelector("#tourBtnNext");
    const skipBtn = rootEl.querySelector("#tourBtnSkip");

    prevBtn.disabled = idx === 0;
    prevBtn.classList.toggle("is-disabled", idx === 0);

    const isFirst = idx === 0;
    const isLast = idx === steps.length - 1;
    nextBtn.textContent = isFirst ? "开始动手体验 →" : isLast ? "完成引导 ✓" : "下一步 →";
    skipBtn.classList.toggle("hidden", isLast);

    // Summary on the welcome step should reflect the real number of remaining hands-on steps
    if (isFirst) {
      const handsOnCount = steps.filter((s) => s.stepLabel).length;
      const summaryEl = rootEl.querySelector("#tourStepSummary");
      if (summaryEl) {
        summaryEl.textContent = `接下来 ${handsOnCount} 个实操环节会依次高亮页面上的真实按钮与面板，你可以直接点击、缩放、提问并查看实时反馈；悬停或点击引导窗内的功能卡片还能精准定位对应控件。`;
      }
    }

    updateActionBanner(step);
  }

  function bindCurrentStepAction(step, idx) {
    clearStepActionBinding();
    if (typeof step.bindAction !== "function") return;

    stepAbortCtrl = new AbortController();
    const { signal } = stepAbortCtrl;

    step.bindAction(signal, (customMsg) => {
      if (!active || currentIdx !== idx) return;
      const firstTimeForStep = !completedStepIds.has(step.id);
      completedStepIds.add(step.id);
      updateActionBanner(step, customMsg || step.doneText);
      saveProgress();

      const dot = rootEl.querySelector(`button[data-tour-idx="${idx}"]`);
      if (dot) dot.classList.add("is-done");

      if (firstTimeForStep && step.autoAdvanceMs > 0 && idx < steps.length - 1) {
        if (autoAdvanceTimer) clearTimeout(autoAdvanceTimer);
        autoAdvanceTimer = setTimeout(() => {
          if (active && currentIdx === idx) {
            goTo(idx + 1);
          }
        }, step.autoAdvanceMs);
      } else {
        requestAnimationFrame(() => syncModalCompactMode());
      }
    });
  }

  function scheduleReposition() {
    if (!active) return;
    if (repositionRaf) cancelAnimationFrame(repositionRaf);
    repositionRaf = requestAnimationFrame(() => {
      repositionRaf = 0;
      if (!active) return;
      positionStepVisuals(steps[currentIdx]);
    });
  }

  function goTo(idx) {
    if (!active || !steps.length) return;
    const clamped = Math.max(0, Math.min(steps.length - 1, idx));
    const prevIdx = currentIdx;
    currentIdx = clamped;
    const step = steps[currentIdx];

    clearStepActionBinding();
    clearSubHighlights();

    if (clamped !== prevIdx && typeof bridge?.cleanupStepOverlays === "function") {
      bridge.cleanupStepOverlays();
    }

    if (step.view && typeof bridge?.switchView === "function") {
      bridge.switchView(step.view);
    }

    renderStepContent(step, currentIdx);
    const bodyEl = rootEl.querySelector("#tourPopBody");
    if (bodyEl) bodyEl.scrollTop = 0;

    if (scrollSettleTimer) {
      clearTimeout(scrollSettleTimer);
      scrollSettleTimer = null;
    }

    bindCurrentStepAction(step, currentIdx);
    saveProgress();

    requestAnimationFrame(() => {
      if (!active) return;
      applySubHighlights(step);
      const target = step.target ? document.querySelector(step.target) : null;
      if (target && isElementVisible(target)) {
        scrollTargetIntoSafeView(target);
      } else if (!step.target) {
        window.scrollTo({ top: 0, behavior: "auto" });
      }
      positionStepVisuals(step);
      scrollSettleTimer = setTimeout(() => {
        if (!active) return;
        applySubHighlights(steps[currentIdx]);
        positionStepVisuals(steps[currentIdx]);
      }, 340);
    });
  }

  function onTourKeydown(e) {
    if (!active) return;
    if (e.isComposing || e.keyCode === 229) return;
    if (isTypingTarget(document.activeElement)) return;

    if (e.key === "ArrowRight") {
      e.preventDefault();
      if (currentIdx >= steps.length - 1) close("completed");
      else goTo(currentIdx + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (currentIdx > 0) goTo(currentIdx - 1);
    }
  }

  function bindGlobalListeners() {
    if (!keyListenerBound) {
      document.addEventListener("keydown", onTourKeydown);
      keyListenerBound = true;
    }
    if (!resizeScrollBound) {
      window.addEventListener("resize", scheduleReposition);
      window.addEventListener("scroll", scheduleReposition, { passive: true });
      // Leaving the page mid-tour (typing a URL, closing the tab, same-tab navigation)
      // must not lose progress: snapshot the current step so a return resumes it.
      window.addEventListener("pagehide", saveProgress);
      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "hidden") saveProgress();
      });
      resizeScrollBound = true;
    }
    if (!duckListenAbort) {
      duckListenAbort = new AbortController();
      // Any "定位座位" anywhere in the page ducks the guide so the pulse highlight
      // and camera auto-zoom are fully visible while the tour is running.
      document.addEventListener(
        "click",
        (e) => {
          if (!active) return;
          if (e.target?.closest?.("button[data-locate]")) {
            duck({
              text: "已为你让开视线，请看平面图高亮与实景自动放大效果",
              holdMs: 6000,
            });
          }
        },
        { signal: duckListenAbort.signal, capture: true }
      );
      // Opening any live overlay (seat detail / booking map / feedback …) also steps the guide aside
      document.addEventListener(
        "click",
        (e) => {
          if (!active) return;
          if (e.target?.closest?.("button[data-inspect]")) {
            duck({ text: "已为你让开视线，请查看单座详情与状态轨迹", holdMs: 8000 });
          }
        },
        { signal: duckListenAbort.signal, capture: true }
      );
    }
  }

  function start({ force = false } = {}) {
    if (!bridge) return false;
    if (active) return true;
    if (!force && readTourStorage()) return false;
    if (!force && bridge.isAnyBlockingModalOpen?.()) return false;

    ensureDom();
    bindGlobalListeners();
    startModalObserver();

    savedView = {
      mode: bridge.getPageMode?.() || "staff",
      mobileTab: bridge.getMobileTab?.() || "reader",
      librarianTab: bridge.getLibrarianTab?.() || "tickets",
      scrollY: window.scrollY || 0,
    };

    bridge.prepareForTour?.();
    steps = buildSteps();
    completedStepIds = new Set();
    if (!steps.length) return false;

    // Resume from a saved snapshot (e.g. the user opened /our in the same tab and came back).
    // Progress is cleared on completion/skip, so a fresh run always starts at step 1.
    const resume = readProgress();
    let startIdx = 0;
    if (resume) {
      startIdx = Math.min(resume.idx, steps.length - 1);
      resume.done.forEach((id) => {
        if (steps.some((s) => s.id === id)) completedStepIds.add(id);
      });
    }

    active = true;
    currentIdx = startIdx;
    rootEl.classList.remove("hidden");
    if (triggerBtnEl) triggerBtnEl.setAttribute("aria-expanded", "true");

    goTo(startIdx);
    saveProgress();
    if (startIdx > 0 && typeof bridge?.showToast === "function") {
      bridge.showToast(`已为你恢复到第 ${startIdx + 1} 步，继续上次的引导进度`, 3000);
    }
    popoverEl?.focus?.({ preventScroll: true });
    return true;
  }

  function close(reason = "skipped") {
    if (!active) return;
    active = false;
    clearStepActionBinding();
    clearSubHighlights();
    stopModalObserver();
    if (duckListenAbort) {
      duckListenAbort.abort();
      duckListenAbort = null;
    }
    if (scrollSettleTimer) {
      clearTimeout(scrollSettleTimer);
      scrollSettleTimer = null;
    }
    if (repositionRaf) {
      cancelAnimationFrame(repositionRaf);
      repositionRaf = 0;
    }

    bridge?.cleanupStepOverlays?.();
    writeTourStorage(reason === "completed" ? "completed" : "skipped");
    clearProgress();
    rootEl?.classList.add("hidden");
    spotlightEl?.classList.add("hidden");
    scrimFullEl?.classList.add("hidden");
    hideFourPanelScrims();
    if (triggerBtnEl) triggerBtnEl.setAttribute("aria-expanded", "false");

    if (savedView && typeof bridge?.switchView === "function") {
      bridge.switchView({
        mode: savedView.mode,
        mobileTab: savedView.mobileTab,
        librarianTab: savedView.librarianTab,
      });
      const restoreY = savedView.scrollY || 0;
      requestAnimationFrame(() => {
        window.scrollTo({ top: restoreY, behavior: "auto" });
      });
    }
    savedView = null;

    if (typeof bridge?.showToast === "function") {
      bridge.showToast(
        reason === "completed"
          ? "实操引导已完成！随时可点击顶栏「?」重新体验"
          : "已跳过引导，随时可点击顶栏「?」重新打开",
        2800
      );
    }
    triggerBtnEl?.focus?.({ preventScroll: true });
  }

  function init(controller) {
    bridge = controller;
    triggerBtnEl = document.getElementById("btnStartTour");
    if (triggerBtnEl && triggerBtnEl.dataset.tourBound !== "1") {
      triggerBtnEl.dataset.tourBound = "1";
      triggerBtnEl.addEventListener("click", () => {
        if (active) close("skipped");
        else start({ force: true });
      });
    }

    const forceByUrl = hasForceQueryParam();
    const shouldAutoStart = forceByUrl || !readTourStorage();
    if (shouldAutoStart) {
      setTimeout(() => {
        if (!active) {
          start({ force: forceByUrl });
        }
      }, 420);
    }
  }

  window.ZagentTour = {
    init,
    start,
    close,
    goTo,
    isOpen: () => active,
    getStepCount: () => steps.length,
    getCurrentIndex: () => currentIdx,
    isStepDone: (id) => completedStepIds.has(id),
    hasProgress: () => Boolean(readProgress()),
    clearProgress,
    STORAGE_KEY: TOUR_STORAGE_KEY,
    PROGRESS_KEY: TOUR_PROGRESS_KEY,
  };
})();
