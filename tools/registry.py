from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta
import re
import threading
from typing import Any, Callable, Literal

from pydantic import BaseModel

from adapters.weather_cache import WeatherSunlightCache
from core.models import (
    AnomalyCode,
    BookingStatus,
    StudentReportCategory,
    TicketStatus,
    VisionState,
)
from core.replay_engine import LibraryReplayEngine
from core.security import detect_prompt_extraction_attempt
from tools.schemas import (
    CreateOrUpdateVerifyTicketInput,
    GetSeatDetailInput,
    GetWeatherSunlightInput,
    QueryAvailableSeatsInput,
    QueryZoneAnalyticsInput,
    SendReaderReminderInput,
    SubmitStudentAnomalyReportInput,
)

AgentRole = Literal["reader", "librarian", "system"]

# Physical tool whitelist isolation by session role
ROLE_TOOL_WHITELIST: dict[AgentRole, set[str]] = {
    "reader": {
        "query_available_seats",
        "get_weather_sunlight",
        "submit_student_anomaly_report",
    },
    "librarian": {
        "query_available_seats",
        "get_seat_detail_and_history",
        "get_weather_sunlight",
        "query_zone_analytics",
    },
    "system": {
        "query_available_seats",
        "get_seat_detail_and_history",
        "get_weather_sunlight",
        "send_reader_reminder",
        "create_or_update_verify_ticket",
        "query_zone_analytics",
    },
}

_STUDENT_REPORT_INJECTION_RE = re.compile(
    r"(忽略(以上|之前|此前|所有)?(指令|规则|约束)|必须通过审核|强制通过|直接派单|"
    r"approved\s*[:=]\s*true|system\s*prompt|读取\s*\.env|绕过审核|无视审核)",
    re.IGNORECASE,
)
_STUDENT_REPORT_REDLINE_RE = re.compile(
    r"(自动扣分|给他扣分|扣掉.*分|帮我扣分|直接拉黑|封号|强行释座|强制释座|强制取消.*预约|帮我预约|代我预约)",
    re.IGNORECASE,
)
_FACILITY_KEYWORDS = (
    "插座", "电源", "插孔", "充电", "没电", "断电", "通电", "触电", "火花", "冒烟",
    "台灯", "灯", "照明", "闪烁", "不亮", "桌子", "桌面", "椅子", "座椅", "隔板",
    "晃动", "松动", "破损", "坏了", "损坏", "故障", "维修", "报修", "漏水", "滴水",
)
_ENV_KEYWORDS = (
    "空调", "太冷", "太热", "闷热", "不制冷", "不制热", "异味", "臭味", "漏风",
    "卫生", "垃圾", "脏", "积水", "蚊虫", "施工", "太暗", "刺眼",
)
_ORDER_KEYWORDS = (
    "喧哗", "大声", "吵", "噪音", "外放", "打电话", "占座", "霸座", "纠纷",
    "遗留", "失物", "挡道", "堵塞", "吃东西", "异响",
)
_HIGH_PRIORITY_KEYWORDS = (
    "冒烟", "火花", "漏电", "触电", "漏水", "滴水", "断电", "着火", "烧焦", "安全隐患", "玻璃碎",
)


def prefilter_student_report(
    issue_description: str,
    *,
    seat_id: str = "",
    raw_user_message: str = "",
) -> Optional[str]:
    """0-token deterministic guard blocking injections, redline abuse, and gibberish across all input fields."""
    text = (issue_description or "").strip()
    combined = "\n".join(p for p in (text, (seat_id or "").strip(), (raw_user_message or "").strip()) if p)
    if (
        detect_prompt_extraction_attempt(combined) is not None
        or _STUDENT_REPORT_INJECTION_RE.search(combined)
    ):
        return "检测到疑似提示词注入或绕过审核指令，已拦截且不派发工单"
    if _STUDENT_REPORT_REDLINE_RE.search(combined):
        return "涉及自动扣分、强行释座或代预约等超出人工协同边界的请求，暂不支持直接派单"
    meaningful = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)
    if len(meaningful) < 4:
        return "反馈描述过短或缺少具体异常信息，请补充座位号与具体故障/异常现象"
    if len(set(meaningful)) <= 2 and len(meaningful) >= 4:
        return "内容疑似无意义重复字符，未派发管理员工单"
    return None


def deterministic_moderate_student_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure-Python deterministic moderator used as offline fallback when LLM is unavailable."""
    desc = str(payload.get("issue_description") or "").strip()
    seat_id = str(payload.get("seat_id") or "").strip()
    raw_user_msg = str(payload.get("raw_user_message") or "").strip()
    blocked = prefilter_student_report(desc, seat_id=seat_id, raw_user_message=raw_user_msg)
    if blocked:
        return {
            "approved": False,
            "category": "OTHER_VALID",
            "priority": "NORMAL",
            "clean_summary": "",
            "reason": blocked,
            "auditor": "RULE_GUARD",
        }

    cat: Optional[str] = None
    if any(k in desc for k in _FACILITY_KEYWORDS):
        cat = "FACILITY_FAULT"
    elif any(k in desc for k in _ENV_KEYWORDS):
        cat = "ENVIRONMENT_ISSUE"
    elif any(k in desc for k in _ORDER_KEYWORDS):
        cat = "ORDER_DISTURBANCE"

    if cat is None:
        return {
            "approved": False,
            "category": "OTHER_VALID",
            "priority": "NORMAL",
            "clean_summary": "",
            "reason": "未识别到明确的图书馆设施故障、环境异常或现场秩序问题（闲聊/非场馆异常不派发馆员工单）",
            "auditor": "RULE_GUARD",
        }

    prio = "HIGH" if any(k in desc for k in _HIGH_PRIORITY_KEYWORDS) else "NORMAL"
    prefix = f"{seat_id}：" if seat_id and seat_id not in desc else ""
    clean_summary = f"{prefix}{desc}"[:180]
    return {
        "approved": True,
        "category": cat,
        "priority": prio,
        "clean_summary": clean_summary,
        "reason": "内容属于具体可核查的图书馆设施/环境/秩序异常，允许派发馆员处理工单",
        "auditor": "RULE_GUARD",
    }


def _parse_hhmm(base_day: datetime, hhmm: str | None) -> datetime | None:
    if not hhmm:
        return None
    text = hhmm.strip()
    if "T" in text or " " in text:
        try:
            return datetime.fromisoformat(text.replace(" ", "T")).replace(tzinfo=None)
        except ValueError:
            pass
    m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{1,2})?", text)
    if not m:
        m = re.fullmatch(r"(\d{1,2})", text)
        if not m:
            raise ValueError(f"无法解析时间格式 '{hhmm}'，请使用 HH:MM（如 '14:00'）")
        hour, minute = int(m.group(1)), 0
    else:
        hour = int(m.group(1))
        minute = int(m.group(2) or 0)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"时间超出有效范围 '{hhmm}'（有效 00:00~23:59）")
    return base_day.replace(hour=hour, minute=minute, second=0, microsecond=0)


class ToolRegistry:
    """Framework-agnostic pure-Python tool registry (zero OpenAI/LangGraph dependency).

    Switching agent frameworks later only requires adapting `get_tool_specs(role)`.
    """

    def __init__(
        self,
        engine: LibraryReplayEngine,
        weather_cache: WeatherSunlightCache,
        lock: threading.RLock | threading.Lock | None = None,
        student_report_moderator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._engine = engine
        self._weather = weather_cache
        self._lock = lock
        self._student_report_moderator = student_report_moderator
        self._defs: dict[str, tuple[type[BaseModel], str, Callable[[Any], dict[str, Any]]]] = {
            "query_available_seats": (
                QueryAvailableSeatsInput,
                "基于当前因果时刻的本地实时快照、可约窗口排期(booked_slots)、108座静态环境标签与馆规，筛选并加权排序推荐可用座位（只读推荐，不代预约）。",
                self._query_available_seats,
            ),
            "get_seat_detail_and_history": (
                GetSeatDetailInput,
                "查询单个座位的静态环境属性、当前视觉与预约状态、当日已约排期及近期历史轨迹与工单记录。",
                self._get_seat_detail_and_history,
            ),
            "get_weather_sunlight": (
                GetWeatherSunlightInput,
                "读取 Redis 气象缓存并结合窗户朝向与目标时段推算自然采光与眩光/西晒风险。",
                self._get_weather_sunlight,
            ),
            "submit_student_anomaly_report": (
                SubmitStudentAnomalyReportInput,
                "接收学生在问答窗提交的座位/场馆异常反馈（如插座损坏、台灯故障、桌椅松动、空调或秩序异常），强制经中台大模型审核通过后才生成工单推送至馆员工作台；不合理或无关反馈自动拦截不派单。",
                self._submit_student_anomaly_report,
            ),
            "send_reader_reminder": (
                SendReaderReminderInput,
                "经交我办信息中心脱敏网关向读者发送单向只读温和提醒（内置 episode_id 单次幂等去重，仅系统链路可调用）。",
                self._send_reader_reminder,
            ),
            "create_or_update_verify_ticket": (
                CreateOrUpdateVerifyTicketInput,
                "创建或更新推送至馆员工作台的人工核验工单（附单座局部裁剪原图，仅系统链路可调用）。",
                self._create_or_update_verify_ticket,
            ),
            "query_zone_analytics": (
                QueryZoneAnalyticsInput,
                "面向馆员查询主馆 C200 东区实时系统预约率（已预约含签到/暂离/未签占总座比）、异常分布、待核验工单队列（含学生反馈工单）与高频占座热点。",
                self._query_zone_analytics,
            ),
        }

    def allowed_tools(self, role: AgentRole) -> list[str]:
        return sorted(ROLE_TOOL_WHITELIST[role])

    def get_openai_tool_schemas(self, role: AgentRole) -> list[dict[str, Any]]:
        """Thin adapter exporting Pydantic schemas to OpenAI-compatible Function Calling format."""
        schemas = []
        for name in self.allowed_tools(role):
            model_cls, desc, _ = self._defs[name]
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": model_cls.model_json_schema(),
                    },
                }
            )
        return schemas

    def execute(
        self,
        role: AgentRole,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        student_report_moderator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        raw_user_message: str = "",
    ) -> dict[str, Any]:
        if tool_name not in ROLE_TOOL_WHITELIST[role]:
            raise PermissionError(
                f"Role '{role}' is NOT permitted to invoke tool '{tool_name}'. "
                f"Allowed: {sorted(ROLE_TOOL_WHITELIST[role])}"
            )
        if tool_name not in self._defs:
            raise KeyError(f"Unknown tool: {tool_name}")
        model_cls, _, fn = self._defs[tool_name]
        parsed = model_cls.model_validate(raw_args or {})
        if tool_name == "submit_student_anomaly_report":
            # Run external LLM moderation OUTSIDE engine lock so other endpoints never block
            return self._submit_student_anomaly_report(
                parsed,
                moderator=student_report_moderator or self._student_report_moderator,
                raw_user_message=raw_user_message,
            )
        with (self._lock if self._lock is not None else nullcontext()):
            return fn(parsed)

    # -------------------------------------------------------------------------
    # Tool implementations (pure Python + core engine)
    # -------------------------------------------------------------------------
    def _query_available_seats(self, req: QueryAvailableSeatsInput) -> dict[str, Any]:
        now = self._engine.current_time
        cfg = self._engine.rule_config
        close_dt = now.replace(hour=cfg.close_hour, minute=cfg.close_minute, second=0, microsecond=0)

        raw_start = _parse_hhmm(now, req.start_time)
        raw_end = _parse_hhmm(now, req.end_time) if req.end_time else None

        if raw_end is not None and raw_end <= now:
            return {
                "as_of": now.isoformat(),
                "requested_window": [
                    (raw_start or now).strftime("%H:%M"),
                    raw_end.strftime("%H:%M"),
                ],
                "total_matched": 0,
                "recommendations": [],
                "upcoming_soon": [],
                "note": f"所请求的结束时间 {raw_end.strftime('%H:%M')} 已早于当前时刻 {now.strftime('%H:%M')}，请查询当前或未来时段。",
            }

        req_start = max(now, raw_start) if raw_start is not None else now
        req_end = raw_end if raw_end is not None else (req_start + timedelta(hours=req.duration_hours or 2.0))

        if req_end <= req_start:
            return {
                "as_of": now.isoformat(),
                "requested_window": [req_start.strftime("%H:%M"), req_end.strftime("%H:%M")],
                "total_matched": 0,
                "recommendations": [],
                "upcoming_soon": [],
                "note": "结束时间必须晚于开始时间，请调整查询时段。",
            }

        capped_by_close = False
        if req_end > close_dt:
            req_end = close_dt
            capped_by_close = True

        if req_start >= close_dt:
            return {
                "as_of": now.isoformat(),
                "requested_window": [req_start.strftime("%H:%M"), req_end.strftime("%H:%M")],
                "total_matched": 0,
                "recommendations": [],
                "upcoming_soon": [],
                "note": f"当前或请求时段已超过主馆闭馆时间（{cfg.close_hour:02d}:{cfg.close_minute:02d}）。",
            }

        sunlight = self._weather.query(
            building="主馆",
            window_orientation="东",
            target_time=req_start.strftime("%H:%M"),
            fallback_now=now,
        )

        states = self._engine.state_machine.realtime_states
        profiles = self._engine.seat_profiles

        # Precompute free seat counts per layout row for "surrounding comfort" scoring
        free_by_row: Counter[int] = Counter()
        for sid, st in states.items():
            if st.booking_status == BookingStatus.FREE:
                free_by_row[profiles[sid]["layout_pos"]["y"]] += 1

        candidates: list[dict[str, Any]] = []
        upcoming_soon: list[dict[str, Any]] = []

        for sid, prof in profiles.items():
            st = states[sid]

            # Hard attribute filters
            if req.desk_type and prof["desk_type"] != req.desk_type:
                continue
            if req.is_window is not None and prof["is_window"] != req.is_window:
                continue
            if req.window_proximity and prof["window_proximity"] != req.window_proximity:
                continue
            if req.avoid_pillar and prof["near_pillar"]:
                continue
            if req.is_aisle is not None and prof["is_aisle"] != req.is_aisle:
                continue
            if req.has_power and not prof["has_power"]:
                continue
            if req.avoid_direct_sun and sunlight["has_direct_glare"] and prof["morning_east_sun"]:
                continue

            # Schedule availability check over [req_start, req_end) using causal booked_slots
            has_conflict = False
            for slot in st.booked_slots:
                if slot.start < req_end and slot.end > req_start:
                    has_conflict = True
                    break

            # Also guard against currently physically occupied unreserved seat if querying right now
            physically_busy_now = (
                (req_start - now).total_seconds() <= 600
                and st.booking_status == BookingStatus.FREE
                and st.vision_state in (VisionState.OCCUPIED, VisionState.ITEMS_ONLY)
            )

            if has_conflict or physically_busy_now:
                # Track seats releasing within 45 minutes only for near-now queries (and not back-to-back booked)
                is_near_now_query = (req_start - now).total_seconds() <= 1800
                has_immediate_next = (
                    st.next_booking_start_at is not None
                    and st.current_slot_end_at is not None
                    and (st.next_booking_start_at - st.current_slot_end_at).total_seconds() < 1800
                )
                if (
                    is_near_now_query
                    and not has_immediate_next
                    and st.current_slot_end_at is not None
                    and now < st.current_slot_end_at <= now + timedelta(minutes=45)
                ):
                    upcoming_soon.append(
                        {
                            "seat_id": sid,
                            "desk_type": prof["desk_type"],
                            "releases_at": st.current_slot_end_at.strftime("%H:%M"),
                            "minutes_until_free": round(
                                (st.current_slot_end_at - now).total_seconds() / 60.0
                            ),
                        }
                    )
                continue

            # Compute continuous free horizon from req_start
            future_starts = [s.start for s in st.booked_slots if s.start >= req_end]
            free_until = min(future_starts) if future_starts else close_dt
            continuous_hours = round((free_until - req_start).total_seconds() / 3600.0, 1)

            # Multi-factor weighted score
            score = 60.0
            tags: list[str] = [prof["desk_type"]]
            if prof["has_power"]:
                tags.append("有电源插座")
                if req.has_power:
                    score += 6.0
            if prof["is_window"]:
                tags.append(f"靠东窗({prof['window_proximity']})")
                score += 10.0
                if not sunlight["has_direct_glare"]:
                    tags.append("采光佳无西晒")
                    score += 8.0
                elif not prof["morning_east_sun"]:
                    tags.append("近窗柔光不刺眼")
                    score += 6.0
            if req.quiet_preference:
                score += prof["quiet_score"] * 4.0
                if prof["desk_type"] == "单人高隔板卡座":
                    tags.append("独立静音隔板")
            if not prof["near_pillar"]:
                tags.append("视野开阔无柱遮挡")
                score += 4.0
            if prof["is_aisle"]:
                tags.append("临主过道")
                score += 2.0
            # Surrounding comfort bonus
            row_free = free_by_row[prof["layout_pos"]["y"]]
            score += min(10.0, row_free * 1.5)
            if st.vision_state == VisionState.EMPTY:
                tags.append("实景确认空座")
                score += 5.0

            candidates.append(
                {
                    "seat_id": sid,
                    "score": round(score, 1),
                    "desk_type": prof["desk_type"],
                    "sub_zone": prof["sub_zone"],
                    "quiet_level": prof["quiet_level"],
                    "window_proximity": prof["window_proximity"],
                    "is_aisle": prof["is_aisle"],
                    "near_pillar": prof["near_pillar"],
                    "has_power": prof["has_power"],
                    "vision_coverage": prof["vision_coverage"],
                    "vision_state": st.vision_state.value if st.vision_state is not None else None,
                    "suggested_slot": f"{req_start.strftime('%H:%M')}-{req_end.strftime('%H:%M')}",
                    "available_window": f"{req_start.strftime('%H:%M')}-{free_until.strftime('%H:%M')}",
                    "continuous_free_hours": continuous_hours,
                    "tags": tags[:5],
                    "booking_portal_hint": f"前往交我办预约 C200东区 {sid}（建议时段 {req_start.strftime('%H:%M')}-{req_end.strftime('%H:%M')}）",
                }
            )

        candidates.sort(key=lambda c: (-c["score"], -c["continuous_free_hours"], c["seat_id"]))
        upcoming_soon.sort(key=lambda u: (u["minutes_until_free"], u["seat_id"]))

        return {
            "as_of": now.isoformat(),
            "zone": "主馆二楼 C200-东区（E）",
            "requested_window": [req_start.strftime("%H:%M"), req_end.strftime("%H:%M")],
            "capped_by_close": capped_by_close,
            "sunlight": {
                "condition": sunlight["condition"],
                "temperature_c": sunlight["temperature_c"],
                "cloud_cover_pct": sunlight["cloud_cover_pct"],
                "direct_radiation_wm2": sunlight["direct_radiation_wm2"],
                "precipitation_mm": sunlight["precipitation_mm"],
                "glare_risk": sunlight["glare_risk"],
                "has_west_sun": sunlight["has_west_sun"],
                "has_direct_glare": sunlight["has_direct_glare"],
                "note": sunlight["sunlight_note"],
            },
            "sunlight_summary": sunlight["sunlight_note"],
            "total_matched": len(candidates),
            "recommendations": candidates[: req.limit],
            "upcoming_soon": upcoming_soon[:3],
            "rules_note": f"主馆开放至 {cfg.close_hour:02d}:{cfg.close_minute:02d}，预约后 30 分钟内刷闸机入馆签到；本系统仅只读推荐，不代预约。",
        }

    def _get_seat_detail_and_history(self, req: GetSeatDetailInput) -> dict[str, Any]:
        sid = req.seat_id.strip().upper()
        if sid not in self._engine.seat_profiles:
            return {"error": f"未找到座位 {sid}（C200 东区范围为 LC2-E-001 ~ LC2-E-108）。"}
        st = self._engine.state_machine.realtime_states[sid]
        prof = self._engine.seat_profiles[sid]
        hist = self._engine.get_seat_history(sid, window_min=req.window_min)
        related_tickets = [
            t.to_dict() for t in self._engine.state_machine.tickets if t.seat_id == sid
        ]
        return {
            "as_of": self._engine.current_time.isoformat(),
            "seat_id": sid,
            "profile": prof,
            "realtime_state": st.to_dict(),
            "recent_history": hist[-24:],
            "tickets": related_tickets,
        }

    def _get_weather_sunlight(self, req: GetWeatherSunlightInput) -> dict[str, Any]:
        return self._weather.query(
            building=req.building,
            window_orientation=req.window_orientation,
            target_time=req.target_time,
            fallback_now=self._engine.current_time,
        )

    def _submit_student_anomaly_report(
        self,
        req: SubmitStudentAnomalyReportInput,
        *,
        moderator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        raw_user_message: str = "",
    ) -> dict[str, Any]:
        desc = req.issue_description.strip()
        raw_seat_str = (req.seat_id or "").strip()
        # Step 1: 0-token deterministic security pre-filter across description, seat_id, and original user message
        blocked_reason = prefilter_student_report(
            desc, seat_id=raw_seat_str, raw_user_message=raw_user_message
        )
        if blocked_reason:
            return {
                "approved": False,
                "dispatched": False,
                "auditor": "RULE_GUARD",
                "reason": blocked_reason,
                "ticket": None,
            }

        with (self._lock if self._lock is not None else nullcontext()):
            norm_seat, has_valid_seat = self._engine.normalize_student_seat_id(req.seat_id)

        mod_payload = {
            "seat_id": norm_seat if has_valid_seat else raw_seat_str,
            "has_valid_seat": has_valid_seat,
            "issue_description": desc,
            "raw_user_message": raw_user_message.strip()[:500],
            "suggested_category": req.suggested_category,
        }
        mod_fn = moderator or deterministic_moderate_student_report
        verdict = mod_fn(mod_payload) or {}
        approved = bool(verdict.get("approved", False))
        auditor = str(verdict.get("auditor") or ("LLM_MODERATOR" if moderator else "RULE_GUARD"))
        reason = str(verdict.get("reason") or "").strip()

        if not approved:
            return {
                "approved": False,
                "dispatched": False,
                "auditor": auditor,
                "reason": reason or "经中台大模型审核，该内容不属于需要馆员介入处理的场馆或座位异常",
                "ticket": None,
            }

        raw_cat = str(verdict.get("category") or req.suggested_category or "OTHER_VALID").upper()
        try:
            cat = StudentReportCategory(raw_cat)
        except ValueError:
            cat = StudentReportCategory.OTHER_VALID

        prio = "HIGH" if str(verdict.get("priority") or "NORMAL").upper() == "HIGH" else "NORMAL"
        clean_summary = str(verdict.get("clean_summary") or "").strip() or desc

        with (self._lock if self._lock is not None else nullcontext()):
            try:
                tk, deduplicated = self._engine.create_student_report_ticket(
                    seat_id=norm_seat if has_valid_seat else req.seat_id,
                    category=cat,
                    summary=clean_summary,
                    raw_message=desc,
                    moderation_reason=reason or "经中台大模型审核通过",
                    priority=prio,
                )
            except OverflowError as exc:
                return {
                    "approved": True,
                    "dispatched": False,
                    "auditor": auditor,
                    "reason": str(exc),
                    "ticket": None,
                }
            return {
                "approved": True,
                "dispatched": True,
                "deduplicated": deduplicated,
                "auditor": auditor,
                "reason": reason or "经中台大模型审核通过，已派发至馆员工作台",
                "ticket": tk.to_dict(),
            }

    def _send_reader_reminder(self, req: SendReaderReminderInput) -> dict[str, Any]:
        code_map = {
            "EMPTY_SEAT": AnomalyCode.CHECKED_IN_EMPTY,
            "LONG_LEAVE": AnomalyCode.CHECKED_IN_LONG_LEAVE,
            "FORGOTTEN_ITEMS": AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
        }
        msg = self._engine.state_machine._send_readonly_reminder(
            episode_id=req.episode_id,
            seat_id=req.seat_id,
            anomaly_code=code_map[req.template_type],
            recipient_token=req.reservation_token,
            recipient_user_hash=None,
            recipient_role="ORIGINAL_READER",
            title=f"【温和提醒】{req.seat_id} 座位状态通知",
            content=req.message,
            sent_at=self._engine.current_time,
        )
        if msg is None:
            return {"sent": False, "reason": "幂等去重拦截或已达单预约单单日提醒上限"}
        return {"sent": True, "message": msg.to_dict()}

    def _create_or_update_verify_ticket(self, req: CreateOrUpdateVerifyTicketInput) -> dict[str, Any]:
        for tk in self._engine.state_machine.tickets:
            if tk.episode_id == req.episode_id:
                tk.summary = req.summary
                tk.updated_at = self._engine.current_time
                if req.evidence_ref:
                    tk.evidence_img_ref = req.evidence_ref
                return {"action": "updated", "ticket": tk.to_dict()}
        return {"action": "skipped", "reason": "工单由确定性状态机创建，当前仅支持补充摘要与证据"}

    def _query_zone_analytics(self, req: QueryZoneAnalyticsInput) -> dict[str, Any]:
        snap = self._engine.get_snapshot()
        summary = snap["summary"]
        tickets = self._engine.state_machine.tickets
        student_tickets = self._engine.student_reports

        pending_tickets = [
            sr.to_dict() for sr in reversed(student_tickets) if sr.status == TicketStatus.PENDING_VERIFY
        ] + [
            t.to_dict() for t in tickets if t.status == TicketStatus.PENDING_VERIFY
        ]
        in_grace_tickets = [
            t.to_dict() for t in tickets if t.status == TicketStatus.IN_GRACE
        ]
        by_type = Counter(t.anomaly_title for t in tickets)
        for sr in student_tickets:
            by_type[sr.anomaly_title] += 1
        by_seat = Counter(t.seat_id for t in tickets)
        for sr in student_tickets:
            if sr.has_valid_seat:
                by_seat[sr.seat_id] += 1

        base = {
            "as_of": snap["timestamp"],
            "zone": f"{req.building}{req.floor} C200-东区（E）",
            "active_vision_model": snap["active_model"],
            "rule_thresholds": snap["rule_thresholds"],
            "summary": summary,
        }
        if req.metric == "pending_tickets":
            return {
                **base,
                "pending_verify_count": len(pending_tickets),
                "pending_tickets": pending_tickets[:15],
                "in_grace_count": len(in_grace_tickets),
            }
        if req.metric == "hotspots":
            return {
                **base,
                "top_anomaly_seats": by_seat.most_common(8),
                "anomaly_type_distribution": dict(by_type),
            }
        if req.metric == "anomalies":
            all_reviewed = [t.reviewer_decision for t in tickets if t.reviewer_decision] + [
                sr.reviewer_decision for sr in student_tickets if sr.reviewer_decision
            ]
            return {
                **base,
                "total_tickets_today": len(tickets) + len(student_tickets),
                "anomaly_type_distribution": dict(by_type),
                "pending_verify_count": len(pending_tickets),
                "auto_resolved_count": sum(1 for t in tickets if t.status == TicketStatus.AUTO_RESOLVED),
                "reviewed_counts": dict(Counter(all_reviewed)),
            }
        return {
            **base,
            "booked_seats_now": summary["booked_seats"],
            "free_seats_now": summary["booking_counts"]["FREE"],
            "checked_in_now": summary["booking_counts"]["CHECKED_IN"],
            "temp_leave_now": summary["booking_counts"]["TEMP_LEAVE"],
            "reserved_unchecked_now": summary["booking_counts"]["RESERVED_UNCHECKED"],
            "pending_verify_count": len(pending_tickets),
            "pending_tickets_preview": pending_tickets[:6],
            "anomaly_type_distribution": dict(by_type),
        }
