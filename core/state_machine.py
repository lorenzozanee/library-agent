from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from core.config import RuleConfig
from core.models import (
    AnomalyCode,
    BookingSnapshot,
    BookingStatus,
    DebouncedVisionSnapshot,
    ReaderReminderMessage,
    SeatRealtimeState,
    TicketStatus,
    VerifyTicket,
    VisionCoverage,
    VisionState,
)


@dataclass
class _PendingAnomaly5:
    prev_token: Optional[str]
    prev_user_hash: Optional[str]
    new_token: Optional[str]
    new_user_hash: Optional[str]
    detected_at: datetime


class AnomalyStateMachine:
    """Deterministic 5-anomaly state machine with strict Human-in-the-Loop boundaries.

    Responsibilities:
    - Evaluates anomalies 1~5 + new-booking squatter conflict.
    - Enforces PARTIAL (`person_only`) degraded rules and BLIND/NO_CAMERA exclusion.
    - Enforces `episode_id` single-reminder idempotency + per-booking daily cap.
    - Auto-resolves IN_GRACE tickets when reader returns or enters TEMP_LEAVE/FREE.
    - Escalates unreturned grace tickets to librarian `PENDING_VERIFY` queue.
    - NEVER auto-deducts credit points or auto-cancels reservations.
    """

    def __init__(self, config: RuleConfig) -> None:
        self._config = config
        self._states: dict[str, SeatRealtimeState] = {}
        self._tickets: dict[str, VerifyTicket] = {}
        self._tickets_order: list[str] = []
        self._episode_tickets: dict[str, str] = {}
        self._last_legit_end: dict[str, datetime] = {}
        self._messages: list[ReaderReminderMessage] = []
        self._reminded_episodes: set[str] = set()
        self._apologized_episodes: set[str] = set()
        self._booking_reminder_counts: dict[str, int] = {}
        self._anomaly5_cooldown_until: dict[str, datetime] = {}
        self._pending_anomaly5: dict[str, _PendingAnomaly5] = {}
        # Suppression maps installed by human reviews (cleared on booking/state change or revocation)
        self._suppressed_ep34_sessions: dict[str, tuple[Optional[str], Optional[datetime], str]] = {}
        self._suppressed_ep34_episodes: dict[str, tuple[Optional[str], Optional[datetime], str]] = {}
        self._suppressed_unreserved_vision: dict[str, tuple[VisionState, datetime, str]] = {}
        self._ticket_seq = 0
        self._msg_seq = 0

    def reset(self) -> None:
        self._states.clear()
        self._tickets.clear()
        self._tickets_order.clear()
        self._episode_tickets.clear()
        self._last_legit_end.clear()
        self._messages.clear()
        self._reminded_episodes.clear()
        self._apologized_episodes.clear()
        self._booking_reminder_counts.clear()
        self._anomaly5_cooldown_until.clear()
        self._pending_anomaly5.clear()
        self._suppressed_ep34_sessions.clear()
        self._suppressed_ep34_episodes.clear()
        self._suppressed_unreserved_vision.clear()
        self._ticket_seq = 0
        self._msg_seq = 0

    def _reached(self, elapsed_sec: float, threshold_min: int) -> bool:
        return elapsed_sec >= max(0, threshold_min * 60 - self._config.timing_tolerance_sec)

    def _next_ticket_id(self) -> str:
        self._ticket_seq += 1
        return f"TK-{self._ticket_seq:04d}"

    def _next_msg_id(self) -> str:
        self._msg_seq += 1
        return f"MSG-{self._msg_seq:04d}"

    def _evidence_ref(self, frame_index: int, seat_id: str) -> str:
        return f"/api/evidence/{frame_index}/{seat_id}.jpg"

    def _format_ep34_summary(self, tk: VerifyTicket) -> str:
        dur = tk.duration_min
        if tk.reminder_sent_at is not None and tk.grace_deadline is not None:
            if tk.status == TicketStatus.IN_GRACE:
                return (
                    f"已签到但持续未见在座约 {dur:.0f} 分钟，已通过信息中心发送单次温和只读提醒，"
                    f"宽限期至 {tk.grace_deadline.strftime('%H:%M')}。"
                )
            return (
                f"已签到但持续未见在座约 {dur:.0f} 分钟，已通过信息中心发送单次温和只读提醒，"
                f"宽限期（{self._config.grace_period_min}分钟）已满仍未归，已转馆员人工终审。"
            )
        return (
            f"已签到持续未见在座约 {dur:.0f} 分钟（已达单日提醒上限），直接推送馆员人工核验。"
        )

    @staticmethod
    def _format_ep2_summary(dur_min: float, booking_status: BookingStatus) -> str:
        if booking_status == BookingStatus.RESERVED_UNCHECKED:
            return (
                f"桌面持续遗留物品约 {dur_min:.0f} 分钟（当前有待签到预约尚未入馆），"
                "请馆员人工核验后决定处置。"
            )
        return f"未预约状态下桌面持续遗留物品约 {dur_min:.0f} 分钟，请馆员人工核验后决定处置。"

    @staticmethod
    def _format_ep1c_summary(dur_min: float) -> str:
        return (
            f"该座在本次新预约下单前已被占用，当前持续占用约 {dur_min:.0f} 分钟，"
            "存在霸座冲突，请馆员人工核验协调。"
        )

    def _unreserved_eff_start(
        self, seat_id: str, vision: DebouncedVisionSnapshot, at: datetime
    ) -> datetime:
        last_end = self._last_legit_end.get(seat_id)
        if last_end is not None and last_end <= at:
            return max(vision.vision_state_since, last_end)
        return vision.vision_state_since

    def _send_readonly_reminder(
        self,
        *,
        episode_id: str,
        seat_id: str,
        anomaly_code: AnomalyCode,
        recipient_token: str,
        recipient_user_hash: Optional[str],
        recipient_role: str,
        title: str,
        content: str,
        sent_at: datetime,
        grace_deadline: Optional[datetime] = None,
    ) -> Optional[ReaderReminderMessage]:
        dedup_key = f"{episode_id}:{recipient_role}"
        if dedup_key in self._reminded_episodes:
            return None
        if recipient_role == "ORIGINAL_READER":
            count = self._booking_reminder_counts.get(recipient_token, 0)
            if count >= self._config.max_reminders_per_booking_day:
                return None
            self._booking_reminder_counts[recipient_token] = count + 1

        self._reminded_episodes.add(dedup_key)
        msg = ReaderReminderMessage(
            message_id=self._next_msg_id(),
            episode_id=episode_id,
            seat_id=seat_id,
            anomaly_code=anomaly_code,
            recipient_token=recipient_token,
            recipient_user_hash=recipient_user_hash,
            recipient_role=recipient_role,
            channel="JWB_INFO_CENTER_READONLY",
            message_kind="REMINDER",
            title=title,
            content=content,
            sent_at=sent_at,
            grace_deadline=grace_deadline,
        )
        self._messages.append(msg)
        return msg

    def _send_false_positive_apology(
        self,
        *,
        ticket: VerifyTicket,
        sent_at: datetime,
    ) -> list[ReaderReminderMessage]:
        """Send idempotent apology notices to readers who received a reminder for a false-positive ticket."""
        sent_reminders = [
            m
            for m in self._messages
            if m.episode_id == ticket.episode_id and m.message_kind == "REMINDER"
        ]
        if not sent_reminders:
            return []

        apologies: list[ReaderReminderMessage] = []
        seen_recipients: set[tuple[str, str]] = set()
        for rem in sent_reminders:
            if rem.auto_resolved_at is None:
                rem.auto_resolved_at = sent_at
                rem.auto_resolve_reason = "经馆员人工核验为系统误报，已撤销并发送致歉通知"
            rkey = (rem.recipient_token, rem.recipient_role)
            if rkey in seen_recipients:
                continue
            seen_recipients.add(rkey)
            dedup_key = f"{ticket.episode_id}:{rem.recipient_role}:APOLOGY"
            if dedup_key in self._apologized_episodes:
                continue
            self._apologized_episodes.add(dedup_key)
            if rem.recipient_role == "NEW_READER":
                content = (
                    f"非常抱歉打扰您！经馆员人工核验，此前关于座位 {ticket.seat_id} 桌面遗留物品的提示属于系统误判，"
                    "您可放心正常入座。当前座位智能感知系统正处于开发和试运营阶段，我们已记录本次误报并持续优化，感谢您的理解与支持！"
                )
            else:
                content = (
                    f"非常抱歉打扰您！经馆员人工核验，此前关于您预约座位 {ticket.seat_id} 的异常状态提醒属于系统误判，"
                    "相关记录已立即撤销，不会对您的预约与信用产生任何影响。当前座位智能感知系统正处于开发和试运营阶段，"
                    "我们已记录本次误报并持续优化，感谢您的理解与支持！"
                )
            apology = ReaderReminderMessage(
                message_id=self._next_msg_id(),
                episode_id=ticket.episode_id,
                seat_id=ticket.seat_id,
                anomaly_code=ticket.anomaly_code,
                recipient_token=rem.recipient_token,
                recipient_user_hash=rem.recipient_user_hash,
                recipient_role=rem.recipient_role,
                channel="JWB_INFO_CENTER_READONLY",
                message_kind="APOLOGY",
                title=f"【致歉通知】{ticket.seat_id} 误报提醒说明",
                content=content,
                sent_at=sent_at,
            )
            self._messages.append(apology)
            apologies.append(apology)
        return apologies

    def _get_active_ticket(self, seat_id: str) -> Optional[VerifyTicket]:
        st = self._states.get(seat_id)
        if not st or not st.active_ticket_id:
            return None
        tk = self._tickets.get(st.active_ticket_id)
        if tk and tk.status in (
            TicketStatus.PENDING_REMINDER,
            TicketStatus.IN_GRACE,
            TicketStatus.PENDING_VERIFY,
        ):
            return tk
        return None

    def _auto_resolve_ticket(self, ticket: VerifyTicket, at: datetime, reason: str) -> None:
        ticket.status = TicketStatus.AUTO_RESOLVED
        ticket.updated_at = at
        ticket.closed_at = at
        ticket.reviewer_note = reason
        for m in self._messages:
            if m.episode_id == ticket.episode_id and m.auto_resolved_at is None:
                m.auto_resolved_at = at
                m.auto_resolve_reason = reason

    def _close_active_if_superseded(
        self, seat_id: str, new_episode_id: str, at: datetime, reason: str
    ) -> None:
        """Close any currently active ticket before opening a different episode on the same seat."""
        existing = self._get_active_ticket(seat_id)
        if existing is not None and existing.episode_id != new_episode_id:
            self._auto_resolve_ticket(existing, at, reason)
            st = self._states.get(seat_id)
            if st and st.active_ticket_id == existing.ticket_id:
                st.active_ticket_id = None

    def _compute_ep34_metrics(
        self,
        seat_id: str,
        coverage: VisionCoverage,
        booking: BookingSnapshot,
        vision: DebouncedVisionSnapshot,
        at: datetime,
    ) -> tuple[datetime, float, AnomalyCode, int, str, str]:
        unocc_start = vision.unoccupied_since or vision.vision_state_since
        eff_start = (
            max(unocc_start, booking.booking_status_since)
            if booking.booking_status_since is not None
            else unocc_start
        )
        elapsed = max(0.0, (at - eff_start).total_seconds())
        is_partial = coverage == VisionCoverage.PARTIAL
        if vision.vision_state == VisionState.ITEMS_ONLY and not is_partial:
            code = AnomalyCode.CHECKED_IN_LONG_LEAVE
            threshold = self._config.t4_min
            title = "长时间离座（签完留物）"
            reminder_body = (
                f"系统检测到您预约的 {seat_id} 已离座约 {elapsed/60:.0f} 分钟且桌面留有物品。"
                f"如暂时离开请在交我办办理暂离，或于 {self._config.grace_period_min} 分钟内返回座位。"
            )
        else:
            code = AnomalyCode.CHECKED_IN_EMPTY
            threshold = self._config.t3_min
            title = (
                "已签到长时间未见在座（高隔板遮挡，桌面是否留物需现场确认）"
                if is_partial
                else "预约未使用（签完空座）"
            )
            reminder_body = (
                f"系统检测到您已签到的 {seat_id} 已约 {elapsed/60:.0f} 分钟未见在座。"
                f"如仍需使用请于 {self._config.grace_period_min} 分钟内返回，或办理暂离/签退释放座位。"
            )
        return eff_start, elapsed, code, threshold, title, reminder_body

    def step_seat(
        self,
        *,
        seat_id: str,
        at: datetime,
        frame_index: int,
        coverage: VisionCoverage,
        booking: BookingSnapshot,
        vision: Optional[DebouncedVisionSnapshot],
        allow_absence_alert: bool = True,
        depth_rank: int = 100,
    ) -> SeatRealtimeState:
        prev = self._states.get(seat_id)
        prev_booking_status = prev.booking_status if prev else None
        prev_res_token = prev.reservation_token if prev else None
        prev_user_hash = prev.user_hash if prev else None
        prev_vision_state = prev.vision_state if prev else None

        state = SeatRealtimeState(
            seat_id=seat_id,
            updated_at=at,
            vision_coverage=coverage,
            vision_state=vision.vision_state if vision else None,
            vision_state_since=vision.vision_state_since if vision else None,
            unoccupied_since=vision.unoccupied_since if vision else None,
            vision_confidence=vision.confidence if vision else 0.0,
            booking_status=booking.booking_status,
            booking_status_since=booking.booking_status_since,
            reservation_token=booking.reservation_token,
            user_hash=booking.user_hash,
            reservation_created_at=booking.reservation_created_at,
            current_slot_end_at=booking.current_slot_end_at,
            next_booking_start_at=booking.next_booking_start_at,
            booked_slots=list(booking.booked_slots),
            prev_booking_status=prev_booking_status,
            prev_reservation_token=prev_res_token,
            prev_user_hash=prev_user_hash,
            prev_vision_state=prev_vision_state,
            active_ticket_id=prev.active_ticket_id if prev else None,
            camera_health_alert=vision.health_alert if vision else False,
        )
        self._states[seat_id] = state

        # Track the most recent end of legitimate occupancy so unreserved timers
        # (Anomaly 1/2/EP1C) never count prior CHECKED_IN / TEMP_LEAVE time,
        # while ignoring RESERVED_UNCHECKED -> FREE timeout releases.
        if (
            prev_booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
            and booking.booking_status in (BookingStatus.FREE, BookingStatus.RESERVED_UNCHECKED)
        ):
            if booking.booking_status == BookingStatus.FREE and booking.booking_status_since is not None:
                self._last_legit_end[seat_id] = booking.booking_status_since
            else:
                self._last_legit_end[seat_id] = at
        elif (
            booking.booking_status == BookingStatus.FREE
            and booking.booking_status_since is not None
            and (
                prev_booking_status is None
                or (
                    prev_booking_status == BookingStatus.FREE
                    and booking.booking_status_since != (prev.booking_status_since if prev else None)
                )
            )
        ):
            prev_end = self._last_legit_end.get(seat_id)
            if prev_end is None or booking.booking_status_since > prev_end:
                self._last_legit_end[seat_id] = booking.booking_status_since

        # Unmonitored seats (BLIND / NO_CAMERA) never trigger visual anomalies
        if coverage in (VisionCoverage.BLIND, VisionCoverage.NO_CAMERA) or vision is None:
            return state

        active_ticket = self._get_active_ticket(seat_id)

        # Maintain / expire review suppression states strictly against live booking & vision transitions
        sup_sess = self._suppressed_ep34_sessions.get(seat_id)
        if sup_sess is not None and (
            booking.booking_status != BookingStatus.CHECKED_IN
            or booking.reservation_token != sup_sess[0]
            or booking.booking_status_since != sup_sess[1]
        ):
            self._suppressed_ep34_sessions.pop(seat_id, None)

        sup_ep = self._suppressed_ep34_episodes.get(seat_id)
        if sup_ep is not None and (
            booking.booking_status != BookingStatus.CHECKED_IN
            or booking.reservation_token != sup_ep[0]
            or booking.booking_status_since != sup_ep[1]
            or (
                vision.vision_state == VisionState.OCCUPIED
                and vision.confidence >= 0.35
                and not vision.health_alert
            )
        ):
            self._suppressed_ep34_episodes.pop(seat_id, None)

        sup_uv = self._suppressed_unreserved_vision.get(seat_id)
        if sup_uv is not None:
            if booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE):
                self._suppressed_unreserved_vision.pop(seat_id, None)
            elif vision.vision_state != VisionState.UNCERTAIN and not vision.health_alert:
                if vision.vision_state != sup_uv[0] or vision.vision_state_since != sup_uv[1]:
                    self._suppressed_unreserved_vision.pop(seat_id, None)

        # Pause new visual anomaly triggers on persistent UNCERTAIN (-1),
        # while still honoring booking-side auto-resolution of existing tickets.
        if vision.vision_state == VisionState.UNCERTAIN or vision.health_alert:
            self._pending_anomaly5.pop(seat_id, None)
            if active_ticket is not None:
                token_changed = bool(
                    active_ticket.reservation_token
                    and booking.reservation_token != active_ticket.reservation_token
                )
                if active_ticket.anomaly_code in (
                    AnomalyCode.CHECKED_IN_EMPTY,
                    AnomalyCode.CHECKED_IN_LONG_LEAVE,
                ) and (booking.booking_status != BookingStatus.CHECKED_IN or token_changed):
                    self._auto_resolve_ticket(
                        active_ticket,
                        at,
                        f"预约状态已变更为 {booking.booking_status.value}，自动消警",
                    )
                    state.active_ticket_id = None
                elif active_ticket.anomaly_code in (
                    AnomalyCode.UNRESERVED_ITEMS,
                    AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
                ) and booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE):
                    self._auto_resolve_ticket(active_ticket, at, "座位已被签到或暂离，自动消警")
                    state.active_ticket_id = None
                elif active_ticket.anomaly_code == AnomalyCode.UNRESERVED_PERSON and (
                    booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE, BookingStatus.FREE)
                    or token_changed
                ):
                    self._auto_resolve_ticket(active_ticket, at, "占座冲突已解除或预约已变更")
                    state.active_ticket_id = None
                else:
                    state.anomaly_code = active_ticket.anomaly_code
            return state

        # ---------------------------------------------------------------------
        # 1) Manage existing IN_GRACE ticket (auto-resolve or escalate)
        # ---------------------------------------------------------------------
        if active_ticket and active_ticket.status == TicketStatus.IN_GRACE:
            token_changed = bool(
                active_ticket.reservation_token
                and booking.reservation_token != active_ticket.reservation_token
            )
            rechecked_in = bool(
                booking.booking_status_since is not None
                and booking.booking_status_since > active_ticket.created_at
            )
            if vision.vision_state == VisionState.OCCUPIED and vision.confidence >= 0.35:
                self._auto_resolve_ticket(active_ticket, at, "读者已在宽限期内回到座位（视觉检出有人）")
                state.active_ticket_id = None
                active_ticket = None
            elif booking.booking_status != BookingStatus.CHECKED_IN or token_changed or rechecked_in:
                reason = (
                    f"读者已在宽限期内变更状态为 {booking.booking_status.value}"
                    if not (token_changed or rechecked_in)
                    else "原预约已释放、重新签到或切换为新预约，宽限工单自动消警"
                )
                self._auto_resolve_ticket(active_ticket, at, reason)
                state.active_ticket_id = None
                active_ticket = None
                # Do NOT early-return so same-frame Anomaly 5 / EP1C can still evaluate!
            else:
                if vision.vision_state != VisionState.OCCUPIED:
                    _, elapsed, live_code, _, live_title, _ = self._compute_ep34_metrics(
                        seat_id, coverage, booking, vision, at
                    )
                    orig_start = active_ticket.anomaly_started_at
                    if orig_start is not None:
                        elapsed = max(elapsed, (at - orig_start).total_seconds())
                    active_ticket.anomaly_code = live_code
                    active_ticket.anomaly_title = live_title
                    active_ticket.duration_min = max(active_ticket.duration_min, elapsed / 60.0)
                    active_ticket.confidence = vision.confidence
                    active_ticket.frame_index = frame_index
                    active_ticket.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                active_ticket.updated_at = at
                if (
                    active_ticket.reminder_sent_at is not None
                    and self._reached(
                        (at - active_ticket.reminder_sent_at).total_seconds(),
                        self._config.grace_period_min,
                    )
                ):
                    active_ticket.status = TicketStatus.PENDING_VERIFY
                active_ticket.summary = self._format_ep34_summary(active_ticket)
                state.anomaly_code = active_ticket.anomaly_code
                return state

        # Auto-resolve or live-sync open PENDING_VERIFY whenever visual/booking state shifts
        if active_ticket and active_ticket.status == TicketStatus.PENDING_VERIFY:
            token_changed = bool(
                active_ticket.reservation_token
                and booking.reservation_token != active_ticket.reservation_token
            )
            if active_ticket.anomaly_code in (
                AnomalyCode.CHECKED_IN_EMPTY,
                AnomalyCode.CHECKED_IN_LONG_LEAVE,
            ):
                rechecked_in = bool(
                    booking.booking_status_since is not None
                    and booking.booking_status_since > active_ticket.created_at
                )
                returned = vision.vision_state == VisionState.OCCUPIED and vision.confidence >= 0.35
                if (
                    returned
                    or booking.booking_status != BookingStatus.CHECKED_IN
                    or token_changed
                    or rechecked_in
                ):
                    reason = (
                        "视觉实时检出读者已回座，自动消警"
                        if returned
                        else (
                            "预约已切换或重新签到，旧工单自动消警"
                            if (token_changed or rechecked_in)
                            else f"预约状态已变更为 {booking.booking_status.value}，自动消警"
                        )
                    )
                    self._auto_resolve_ticket(active_ticket, at, reason)
                    state.active_ticket_id = None
                    active_ticket = None
                elif vision.vision_state == VisionState.OCCUPIED:
                    # Low-confidence single-frame flicker (<0.35): keep ticket & badge alive
                    active_ticket.updated_at = at
                    state.anomaly_code = active_ticket.anomaly_code
                    return state
                else:
                    # Live-refresh open EP34 ticket (also preserves original eff_start after <0.35 flicker)
                    _, elapsed, live_code, _, live_title, _ = self._compute_ep34_metrics(
                        seat_id, coverage, booking, vision, at
                    )
                    orig_start = active_ticket.anomaly_started_at
                    if orig_start is not None:
                        elapsed = max(elapsed, (at - orig_start).total_seconds())
                    active_ticket.anomaly_code = live_code
                    active_ticket.anomaly_title = live_title
                    active_ticket.duration_min = max(active_ticket.duration_min, elapsed / 60.0)
                    active_ticket.summary = self._format_ep34_summary(active_ticket)
                    active_ticket.updated_at = at
                    active_ticket.frame_index = frame_index
                    active_ticket.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                    active_ticket.confidence = vision.confidence
                    state.anomaly_code = active_ticket.anomaly_code
                    return state
            elif active_ticket.anomaly_code == AnomalyCode.UNRESERVED_ITEMS:
                if (
                    vision.vision_state != VisionState.ITEMS_ONLY
                    or booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
                ):
                    self._auto_resolve_ticket(active_ticket, at, "桌面物品已清理或座位状态已变更")
                    state.active_ticket_id = None
                    active_ticket = None
                else:
                    eff_start = active_ticket.anomaly_started_at or vision.vision_state_since
                    dur_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
                    active_ticket.duration_min = dur_min
                    active_ticket.summary = self._format_ep2_summary(dur_min, booking.booking_status)
                    active_ticket.updated_at = at
                    active_ticket.frame_index = frame_index
                    active_ticket.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                    active_ticket.confidence = vision.confidence
                    state.anomaly_code = active_ticket.anomaly_code
                    if booking.booking_status == BookingStatus.FREE:
                        return state
            elif active_ticket.anomaly_code == AnomalyCode.UNRESERVED_PERSON:
                if (
                    vision.vision_state == VisionState.EMPTY
                    or booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE, BookingStatus.FREE)
                    or token_changed
                ):
                    self._auto_resolve_ticket(active_ticket, at, "占座冲突已解除或预约已变更")
                    state.active_ticket_id = None
                    active_ticket = None
                elif booking.booking_status == BookingStatus.RESERVED_UNCHECKED:
                    eff_start = active_ticket.anomaly_started_at or vision.vision_state_since
                    dur_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
                    active_ticket.duration_min = dur_min
                    active_ticket.summary = self._format_ep1c_summary(dur_min)
                    active_ticket.updated_at = at
                    active_ticket.frame_index = frame_index
                    active_ticket.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                    active_ticket.confidence = vision.confidence
                    state.anomaly_code = active_ticket.anomaly_code
                    return state
            elif active_ticket.anomaly_code == AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE:
                if (
                    vision.vision_state == VisionState.EMPTY
                    or booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
                ):
                    reason = (
                        "桌面遗留物品已取走，座位恢复空置"
                        if vision.vision_state == VisionState.EMPTY
                        else "座位已被签到或暂离，自动消警"
                    )
                    self._auto_resolve_ticket(active_ticket, at, reason)
                    state.active_ticket_id = None
                    active_ticket = None
                else:
                    eff_start = active_ticket.anomaly_started_at or active_ticket.created_at
                    active_ticket.frame_index = frame_index
                    active_ticket.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                    active_ticket.updated_at = at
                    active_ticket.confidence = vision.confidence
                    active_ticket.duration_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
                    state.anomaly_code = active_ticket.anomaly_code

        # ---------------------------------------------------------------------
        # 2) Anomaly 5: Left without temp-leave / forgotten items (FULL only)
        # ---------------------------------------------------------------------
        if coverage == VisionCoverage.FULL:
            released_or_switched = (
                prev_booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
                and (
                    booking.booking_status == BookingStatus.FREE
                    or (
                        booking.reservation_token != prev_res_token
                        and booking.user_hash != prev_user_hash
                    )
                )
            )
            trigger_a5_ctx: Optional[_PendingAnomaly5] = None

            # Check pending next-frame recheck first (guard against same reader re-checking in)
            if seat_id in self._pending_anomaly5:
                pending = self._pending_anomaly5.pop(seat_id)
                same_user_rechecked = (
                    booking.booking_status == BookingStatus.CHECKED_IN
                    and booking.user_hash is not None
                    and booking.user_hash == pending.prev_user_hash
                )
                if vision.raw_state == VisionState.ITEMS_ONLY and not same_user_rechecked:
                    trigger_a5_ctx = pending

            if released_or_switched and vision.raw_state == VisionState.ITEMS_ONLY:
                ctx = _PendingAnomaly5(
                    prev_token=prev_res_token,
                    prev_user_hash=prev_user_hash,
                    new_token=booking.reservation_token,
                    new_user_hash=booking.user_hash,
                    detected_at=at,
                )
                if (
                    self._config.anomaly5_recheck_mode == "high_conf_single"
                    and vision.confidence >= self._config.anomaly5_high_conf_threshold
                ):
                    trigger_a5_ctx = ctx
                else:
                    self._pending_anomaly5[seat_id] = ctx

            if trigger_a5_ctx is not None:
                episode_id = f"EP5-{seat_id}-{trigger_a5_ctx.prev_token or 'NA'}-{int(at.timestamp())}"
                self._close_active_if_superseded(seat_id, episode_id, at, "已转为释放留物工单（Anomaly 5）")
                cooldown_until = at + timedelta(minutes=self._config.anomaly5_to_2_cooldown_min)
                self._anomaly5_cooldown_until[seat_id] = cooldown_until

                if trigger_a5_ctx.prev_token:
                    self._send_readonly_reminder(
                        episode_id=episode_id,
                        seat_id=seat_id,
                        anomaly_code=AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
                        recipient_token=trigger_a5_ctx.prev_token,
                        recipient_user_hash=trigger_a5_ctx.prev_user_hash,
                        recipient_role="ORIGINAL_READER",
                        title=f"【温馨提醒】{seat_id} 预约已结束但桌面仍有物品",
                        content=(
                            f"系统检测到您在 {seat_id} 的座位预约已释放/变更，但桌面仍有物品。"
                            "如系忘记办理暂离或遗落个人物品，请尽快返回处理。"
                        ),
                        sent_at=at,
                    )

                has_new_reader = (
                    trigger_a5_ctx.new_token is not None
                    and trigger_a5_ctx.new_user_hash != trigger_a5_ctx.prev_user_hash
                )
                if has_new_reader and trigger_a5_ctx.new_token:
                    self._send_readonly_reminder(
                        episode_id=episode_id,
                        seat_id=seat_id,
                        anomaly_code=AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
                        recipient_token=trigger_a5_ctx.new_token,
                        recipient_user_hash=trigger_a5_ctx.new_user_hash,
                        recipient_role="NEW_READER",
                        title=f"【入座提示】{seat_id} 桌面可能有前序读者遗留物品",
                        content=(
                            f"您预约的 {seat_id} 桌面检测到前序读者遗留物品，系统已提醒原读者，"
                            "并已同步馆员协助暂存，如有不便请联系值班馆员。"
                        ),
                        sent_at=at,
                    )
                    tk = VerifyTicket(
                        ticket_id=self._next_ticket_id(),
                        episode_id=episode_id,
                        seat_id=seat_id,
                        anomaly_code=AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
                        anomaly_title="离开未暂离 / 遗留物品（新读者已预约需协助暂存）",
                        status=TicketStatus.PENDING_VERIFY,
                        created_at=at,
                        updated_at=at,
                        anomaly_started_at=at,
                        frame_index=frame_index,
                        reservation_token=trigger_a5_ctx.prev_token,
                        user_hash=trigger_a5_ctx.prev_user_hash,
                        duration_min=0.0,
                        confidence=vision.confidence,
                        priority="HIGH",
                        summary=f"前序预约释放后桌面仍有物品，且已被新读者预约，请馆员人工核验并协助暂存。",
                        rule_basis="prev∈{CHECKED_IN,TEMP_LEAVE} -> 释放/换人 + 视觉检出仅物品(2)",
                        reminder_sent_at=at,
                        evidence_img_ref=self._evidence_ref(frame_index, seat_id),
                    )
                    self._tickets[tk.ticket_id] = tk
                    self._tickets_order.append(tk.ticket_id)
                    self._episode_tickets[tk.episode_id] = tk.ticket_id
                    state.active_ticket_id = tk.ticket_id

                state.anomaly_code = AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE
                return state

        # ---------------------------------------------------------------------
        # 3) New-booking squatter conflict (Anomaly 1 HIGH escalation)
        # ---------------------------------------------------------------------
        allowed_squatter_states = (
            (VisionState.OCCUPIED,)
            if coverage == VisionCoverage.PARTIAL
            else (VisionState.OCCUPIED, VisionState.ITEMS_ONLY)
        )
        a5_cooldown_until = self._anomaly5_cooldown_until.get(seat_id)
        in_a5_items_cooldown = vision.vision_state == VisionState.ITEMS_ONLY and (
            seat_id in self._pending_anomaly5
            or (
                active_ticket is not None
                and active_ticket.anomaly_code == AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE
            )
            or (a5_cooldown_until is not None and at < a5_cooldown_until)
        )
        if (
            not in_a5_items_cooldown
            and booking.booking_status == BookingStatus.RESERVED_UNCHECKED
            and vision.vision_state in allowed_squatter_states
            and booking.reservation_created_at is not None
            and vision.vision_state_since < booking.reservation_created_at
        ):
            eff_start = self._unreserved_eff_start(seat_id, vision, at)
            episode_id = (
                f"EP1C-{seat_id}-{booking.reservation_token or 'NA'}-{int(eff_start.timestamp())}"
            )
            if episode_id in self._episode_tickets:
                existing = self._tickets[self._episode_tickets[episode_id]]
                if existing.status in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY):
                    dur_min = max(0.0, (at - (existing.anomaly_started_at or eff_start)).total_seconds() / 60.0)
                    existing.duration_min = dur_min
                    existing.summary = self._format_ep1c_summary(dur_min)
                    existing.updated_at = at
                    existing.frame_index = frame_index
                    existing.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                    existing.confidence = vision.confidence
                    state.anomaly_code = existing.anomaly_code
                    state.active_ticket_id = existing.ticket_id
                return state

            sup_uv_now = self._suppressed_unreserved_vision.get(seat_id)
            if (
                sup_uv_now is not None
                and vision.vision_state == sup_uv_now[0]
                and vision.vision_state_since == sup_uv_now[1]
            ):
                return state

            self._close_active_if_superseded(seat_id, episode_id, at, "升级为新预约霸座冲突工单")
            state.anomaly_code = AnomalyCode.UNRESERVED_PERSON
            dur_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
            tk = VerifyTicket(
                ticket_id=self._next_ticket_id(),
                episode_id=episode_id,
                seat_id=seat_id,
                anomaly_code=AnomalyCode.UNRESERVED_PERSON,
                anomaly_title="新预约霸座冲突（预约前已被占用）",
                status=TicketStatus.PENDING_VERIFY,
                created_at=at,
                updated_at=at,
                anomaly_started_at=eff_start,
                frame_index=frame_index,
                reservation_token=booking.reservation_token,
                user_hash=booking.user_hash,
                duration_min=dur_min,
                confidence=vision.confidence,
                priority="HIGH",
                is_partial_degraded=(coverage == VisionCoverage.PARTIAL),
                summary=self._format_ep1c_summary(dur_min),
                rule_basis="RESERVED_UNCHECKED + vision∈{1,2} + vision_state_since < reservation_created_at",
                evidence_img_ref=self._evidence_ref(frame_index, seat_id),
            )
            self._tickets[tk.ticket_id] = tk
            self._tickets_order.append(tk.ticket_id)
            self._episode_tickets[tk.episode_id] = tk.ticket_id
            state.active_ticket_id = tk.ticket_id
            return state

        # ---------------------------------------------------------------------
        # 4) Legitimate TEMP_LEAVE -> Normal (timeout handled by JWB -> Anomaly 5)
        # ---------------------------------------------------------------------
        if booking.booking_status == BookingStatus.TEMP_LEAVE:
            state.anomaly_code = AnomalyCode.NORMAL
            return state

        # ---------------------------------------------------------------------
        # 5) Anomaly 1 (unreserved person) & Anomaly 2 (unreserved items)
        # ---------------------------------------------------------------------
        if booking.booking_status == BookingStatus.FREE:
            sup_uv_now = self._suppressed_unreserved_vision.get(seat_id)
            if (
                sup_uv_now is not None
                and vision.vision_state == sup_uv_now[0]
                and vision.vision_state_since == sup_uv_now[1]
            ):
                return state

            if vision.vision_state == VisionState.OCCUPIED:
                eff_start = self._unreserved_eff_start(seat_id, vision, at)
                elapsed = max(0.0, (at - eff_start).total_seconds())
                if active_ticket is None and self._reached(elapsed, self._config.t1_min):
                    # Low-priority dashboard notice only (do not spam librarian queue without conflict)
                    state.anomaly_code = AnomalyCode.UNRESERVED_PERSON
                    state.low_priority_notice = True
                return state

            if (
                vision.vision_state == VisionState.ITEMS_ONLY
                and coverage == VisionCoverage.FULL
            ):
                if (
                    active_ticket is not None
                    and active_ticket.anomaly_code == AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE
                ):
                    return state
                if seat_id in self._pending_anomaly5:
                    return state
                cooldown_until = self._anomaly5_cooldown_until.get(seat_id)
                if cooldown_until is not None and at < cooldown_until:
                    return state
                eff_start = self._unreserved_eff_start(seat_id, vision, at)
                elapsed = max(0.0, (at - eff_start).total_seconds())
                if self._reached(elapsed, self._config.t2_min):
                    episode_id = f"EP2-{seat_id}-{int(eff_start.timestamp())}"
                    if episode_id in self._episode_tickets:
                        existing = self._tickets[self._episode_tickets[episode_id]]
                        if existing.status in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY):
                            dur_min = max(
                                0.0,
                                (at - (existing.anomaly_started_at or eff_start)).total_seconds() / 60.0,
                            )
                            existing.duration_min = dur_min
                            existing.summary = self._format_ep2_summary(dur_min, booking.booking_status)
                            existing.updated_at = at
                            existing.frame_index = frame_index
                            existing.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                            existing.confidence = vision.confidence
                            state.anomaly_code = existing.anomaly_code
                            state.active_ticket_id = existing.ticket_id
                        return state

                    self._close_active_if_superseded(seat_id, episode_id, at, "转为无约物品占座工单")
                    state.anomaly_code = AnomalyCode.UNRESERVED_ITEMS
                    dur_min = elapsed / 60.0
                    tk = VerifyTicket(
                        ticket_id=self._next_ticket_id(),
                        episode_id=episode_id,
                        seat_id=seat_id,
                        anomaly_code=AnomalyCode.UNRESERVED_ITEMS,
                        anomaly_title="物品占座（无约留物）",
                        status=TicketStatus.PENDING_VERIFY,
                        created_at=at,
                        updated_at=at,
                        anomaly_started_at=eff_start,
                        frame_index=frame_index,
                        duration_min=dur_min,
                        confidence=vision.confidence,
                        priority="NORMAL",
                        summary=self._format_ep2_summary(dur_min, booking.booking_status),
                        rule_basis=f"FREE + vision==2 交集持续 >= {self._config.t2_min}min",
                        evidence_img_ref=self._evidence_ref(frame_index, seat_id),
                    )
                    self._tickets[tk.ticket_id] = tk
                    self._tickets_order.append(tk.ticket_id)
                    self._episode_tickets[tk.episode_id] = tk.ticket_id
                    state.active_ticket_id = tk.ticket_id
                return state
            return state

        # ---------------------------------------------------------------------
        # 6) Anomaly 3 (checked-in empty) & Anomaly 4 (checked-in items leave)
        #    Evaluated uniformly across all monitored seats when `allow_absence_alert` is True.
        # ---------------------------------------------------------------------
        if booking.booking_status == BookingStatus.CHECKED_IN and allow_absence_alert:
            if vision.vision_state in (VisionState.EMPTY, VisionState.ITEMS_ONLY):
                eff_start, elapsed, code, threshold, title, reminder_body = self._compute_ep34_metrics(
                    seat_id, coverage, booking, vision, at
                )
                is_partial = coverage == VisionCoverage.PARTIAL
                episode_id = (
                    f"EP34-{seat_id}-{booking.reservation_token or 'NA'}-{int(eff_start.timestamp())}"
                )
                # Always live-refresh an already open EP34 ticket regardless of threshold toggle
                if episode_id in self._episode_tickets:
                    existing = self._tickets[self._episode_tickets[episode_id]]
                    if existing.status in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY):
                        existing.anomaly_code = code
                        existing.anomaly_title = title
                        existing.duration_min = max(existing.duration_min, elapsed / 60.0)
                        existing.summary = self._format_ep34_summary(existing)
                        existing.updated_at = at
                        existing.frame_index = frame_index
                        existing.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
                        existing.confidence = vision.confidence
                        state.anomaly_code = existing.anomaly_code
                        state.active_ticket_id = existing.ticket_id
                    return state

                if seat_id in self._suppressed_ep34_sessions or seat_id in self._suppressed_ep34_episodes:
                    return state

                if self._reached(elapsed, threshold):
                    self._close_active_if_superseded(seat_id, episode_id, at, "转为签后长时间未见在座工单")
                    state.anomaly_code = code
                    dur_min = elapsed / 60.0
                    grace_dl = at + timedelta(minutes=self._config.grace_period_min)
                    sent_msg: Optional[ReaderReminderMessage] = None
                    if booking.reservation_token:
                        sent_msg = self._send_readonly_reminder(
                            episode_id=episode_id,
                            seat_id=seat_id,
                            anomaly_code=code,
                            recipient_token=booking.reservation_token,
                            recipient_user_hash=booking.user_hash,
                            recipient_role="ORIGINAL_READER",
                            title=f"【温和提醒】{seat_id} 座位使用状态确认",
                            content=reminder_body,
                            sent_at=at,
                            grace_deadline=grace_dl,
                        )

                    # If reminder sent -> IN_GRACE; if daily cap exceeded -> straight to librarian
                    tk_status = TicketStatus.IN_GRACE if sent_msg is not None else TicketStatus.PENDING_VERIFY

                    tk = VerifyTicket(
                        ticket_id=self._next_ticket_id(),
                        episode_id=episode_id,
                        seat_id=seat_id,
                        anomaly_code=code,
                        anomaly_title=title,
                        status=tk_status,
                        created_at=at,
                        updated_at=at,
                        anomaly_started_at=eff_start,
                        frame_index=frame_index,
                        reservation_token=booking.reservation_token,
                        user_hash=booking.user_hash,
                        duration_min=dur_min,
                        confidence=vision.confidence,
                        priority="NORMAL",
                        is_partial_degraded=is_partial,
                        summary="",
                        rule_basis=f"CHECKED_IN + 交集无人时长 >= {threshold}min",
                        reminder_sent_at=sent_msg.sent_at if sent_msg else None,
                        grace_deadline=grace_dl if sent_msg else None,
                        evidence_img_ref=self._evidence_ref(frame_index, seat_id),
                    )
                    tk.summary = self._format_ep34_summary(tk)
                    self._tickets[tk.ticket_id] = tk
                    self._tickets_order.append(tk.ticket_id)
                    self._episode_tickets[tk.episode_id] = tk.ticket_id
                    state.active_ticket_id = tk.ticket_id
            return state

        return state

    def review_ticket(
        self, ticket_id: str, decision: str, note: str = "", reviewed_at: Optional[datetime] = None
    ) -> VerifyTicket:
        """Librarian Human-in-the-Loop final decision (CONFIRMED | IGNORED | FALSE_POSITIVE)."""
        if ticket_id not in self._tickets:
            raise KeyError(f"Unknown ticket_id: {ticket_id}")
        valid = {
            "CONFIRMED": TicketStatus.CONFIRMED,
            "IGNORED": TicketStatus.IGNORED,
            "FALSE_POSITIVE": TicketStatus.FALSE_POSITIVE,
        }
        if decision not in valid:
            raise ValueError(f"Invalid decision {decision}; expected one of {list(valid)}")
        tk = self._tickets[ticket_id]
        if tk.status not in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY):
            raise ValueError(f"Ticket {ticket_id} is already closed with status {tk.status.value}")
        now = reviewed_at or datetime.now()
        tk.status = valid[decision]
        tk.reviewer_decision = decision
        tk.reviewer_note = note
        tk.updated_at = now
        tk.closed_at = now
        st = self._states.get(tk.seat_id)
        if st and st.active_ticket_id == ticket_id:
            st.active_ticket_id = None
            st.anomaly_code = AnomalyCode.NORMAL
        if tk.anomaly_code in (AnomalyCode.CHECKED_IN_EMPTY, AnomalyCode.CHECKED_IN_LONG_LEAVE):
            sup_tok = st.reservation_token if st is not None else tk.reservation_token
            sup_bk_since = st.booking_status_since if st is not None else None
            if decision == "FALSE_POSITIVE":
                self._suppressed_ep34_sessions[tk.seat_id] = (sup_tok, sup_bk_since, ticket_id)
                self._suppressed_ep34_episodes.pop(tk.seat_id, None)
            else:
                self._suppressed_ep34_episodes[tk.seat_id] = (sup_tok, sup_bk_since, ticket_id)
        elif tk.anomaly_code in (
            AnomalyCode.UNRESERVED_ITEMS,
            AnomalyCode.UNRESERVED_PERSON,
            AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
        ):
            if (
                st is not None
                and st.vision_state in (VisionState.OCCUPIED, VisionState.ITEMS_ONLY)
                and st.vision_state_since is not None
            ):
                self._suppressed_unreserved_vision[tk.seat_id] = (
                    st.vision_state,
                    st.vision_state_since,
                    ticket_id,
                )
        if decision == "FALSE_POSITIVE":
            self._send_false_positive_apology(ticket=tk, sent_at=now)
        return tk

    def revoke_ticket_review(
        self,
        ticket_id: str,
        *,
        at: datetime,
        frame_index: int,
        coverage: VisionCoverage,
        booking: BookingSnapshot,
        vision: Optional[DebouncedVisionSnapshot],
        allow_absence_alert: bool = True,
        resolved_in_between_reason: Optional[str] = None,
    ) -> VerifyTicket:
        """Revoke a manual librarian decision (CONFIRMED | IGNORED | FALSE_POSITIVE)
        and re-evaluate the ticket strictly against the live seat state at `at`.
        """
        if ticket_id not in self._tickets:
            raise KeyError(f"Unknown ticket_id: {ticket_id}")
        tk = self._tickets[ticket_id]
        if tk.status not in (
            TicketStatus.CONFIRMED,
            TicketStatus.IGNORED,
            TicketStatus.FALSE_POSITIVE,
        ):
            raise ValueError(
                f"Ticket {ticket_id} cannot be revoked in status {tk.status.value}"
            )

        was_false_positive = tk.status == TicketStatus.FALSE_POSITIVE
        seat_id = tk.seat_id
        for sup_map in (
            self._suppressed_ep34_sessions,
            self._suppressed_ep34_episodes,
            self._suppressed_unreserved_vision,
        ):
            sup_entry = sup_map.get(seat_id)
            if sup_entry is not None and sup_entry[2] == ticket_id:
                sup_map.pop(seat_id, None)
        st = self._states.get(seat_id)
        existing_active = self._get_active_ticket(seat_id)

        def _archive_resolved(reason: str) -> VerifyTicket:
            tk.status = TicketStatus.AUTO_RESOLVED
            tk.reviewer_decision = None
            tk.reviewer_note = reason
            tk.updated_at = at
            tk.closed_at = at
            if was_false_positive:
                for m in self._messages:
                    if (
                        m.episode_id == tk.episode_id
                        and m.message_kind == "REMINDER"
                        and m.auto_resolve_reason
                        and "误报" in m.auto_resolve_reason
                    ):
                        m.auto_resolved_at = at
                        m.auto_resolve_reason = reason
            return tk

        def _restore_active(new_status: TicketStatus) -> VerifyTicket:
            tk.status = new_status
            tk.reviewer_decision = None
            tk.reviewer_note = ""
            tk.closed_at = None
            tk.updated_at = at
            if st is not None:
                st.active_ticket_id = tk.ticket_id
                st.anomaly_code = tk.anomaly_code
            if was_false_positive:
                for m in self._messages:
                    if (
                        m.episode_id == tk.episode_id
                        and m.message_kind == "REMINDER"
                        and m.auto_resolve_reason
                        and "误报" in m.auto_resolve_reason
                    ):
                        m.auto_resolved_at = None
                        m.auto_resolve_reason = None
            return tk

        if resolved_in_between_reason:
            return _archive_resolved(resolved_in_between_reason)

        if existing_active is not None and existing_active.ticket_id != ticket_id:
            return _archive_resolved("撤回人工终审后按当前时刻复核：该座已存在更新的活跃工单，旧单自动归档")

        if coverage in (VisionCoverage.BLIND, VisionCoverage.NO_CAMERA) or vision is None:
            return _archive_resolved("撤回人工终审后按当前时刻复核：当前座位无有效视觉监控，自动消警")

        token_changed = bool(
            tk.reservation_token and booking.reservation_token != tk.reservation_token
        )

        # UNCERTAIN / health_alert frame: honor booking-side resolution, otherwise keep active
        if vision.vision_state == VisionState.UNCERTAIN or vision.health_alert:
            if tk.anomaly_code in (
                AnomalyCode.CHECKED_IN_EMPTY,
                AnomalyCode.CHECKED_IN_LONG_LEAVE,
            ) and (booking.booking_status != BookingStatus.CHECKED_IN or token_changed):
                return _archive_resolved(
                    f"撤回人工终审后按当前时刻复核：预约状态已变更为 {booking.booking_status.value}，自动消警"
                )
            if tk.anomaly_code in (
                AnomalyCode.UNRESERVED_ITEMS,
                AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE,
            ) and booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE):
                return _archive_resolved("撤回人工终审后按当前时刻复核：座位已被签到或暂离，自动消警")
            if tk.anomaly_code == AnomalyCode.UNRESERVED_PERSON and (
                booking.booking_status
                in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE, BookingStatus.FREE)
                or token_changed
            ):
                return _archive_resolved("撤回人工终审后按当前时刻复核：占座冲突已解除或预约已变更，自动消警")
            still_in_grace = (
                tk.reminder_sent_at is not None
                and tk.anomaly_code in (AnomalyCode.CHECKED_IN_EMPTY, AnomalyCode.CHECKED_IN_LONG_LEAVE)
                and not self._reached(
                    max(0.0, (at - tk.reminder_sent_at).total_seconds()),
                    self._config.grace_period_min,
                )
            )
            target_st = TicketStatus.IN_GRACE if still_in_grace else TicketStatus.PENDING_VERIFY
            tk.status = target_st
            if tk.anomaly_code in (AnomalyCode.CHECKED_IN_EMPTY, AnomalyCode.CHECKED_IN_LONG_LEAVE):
                tk.summary = self._format_ep34_summary(tk)
            return _restore_active(target_st)

        # Evaluate real live state at revocation time `at`
        if tk.anomaly_code in (AnomalyCode.CHECKED_IN_EMPTY, AnomalyCode.CHECKED_IN_LONG_LEAVE):
            rechecked_in = bool(
                booking.booking_status_since is not None
                and booking.booking_status_since > tk.created_at
            )
            returned = vision.vision_state == VisionState.OCCUPIED and vision.confidence >= 0.35
            if (
                not allow_absence_alert
                or returned
                or booking.booking_status != BookingStatus.CHECKED_IN
                or token_changed
                or rechecked_in
            ):
                reason = (
                    "撤回人工终审后按当前时刻复核：视觉检出读者已在座，自动消警"
                    if returned
                    else (
                        "撤回人工终审后按当前时刻复核：预约已切换或重新签到，自动消警"
                        if (token_changed or rechecked_in)
                        else f"撤回人工终审后按当前时刻复核：预约状态已变更为 {booking.booking_status.value}，自动消警"
                    )
                )
                return _archive_resolved(reason)

            still_in_grace = (
                tk.reminder_sent_at is not None
                and not self._reached(
                    max(0.0, (at - tk.reminder_sent_at).total_seconds()),
                    self._config.grace_period_min,
                )
            )
            target_status = TicketStatus.IN_GRACE if still_in_grace else TicketStatus.PENDING_VERIFY
            if vision.vision_state in (VisionState.EMPTY, VisionState.ITEMS_ONLY):
                _, elapsed, live_code, _, live_title, _ = self._compute_ep34_metrics(
                    seat_id, coverage, booking, vision, at
                )
                if tk.anomaly_started_at is not None:
                    elapsed = max(elapsed, max(0.0, (at - tk.anomaly_started_at).total_seconds()))
                tk.anomaly_code = live_code
                tk.anomaly_title = live_title
                tk.duration_min = max(tk.duration_min, elapsed / 60.0)
                tk.confidence = vision.confidence
                tk.frame_index = frame_index
                tk.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
            tk.status = target_status
            tk.summary = self._format_ep34_summary(tk)
            return _restore_active(target_status)

        if tk.anomaly_code == AnomalyCode.UNRESERVED_ITEMS:
            if (
                coverage != VisionCoverage.FULL
                or vision.vision_state != VisionState.ITEMS_ONLY
                or booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
            ):
                return _archive_resolved("撤回人工终审后按当前时刻复核：桌面物品已清理或座位状态已变更，自动消警")
            eff_start = tk.anomaly_started_at or vision.vision_state_since
            dur_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
            tk.duration_min = dur_min
            tk.summary = self._format_ep2_summary(dur_min, booking.booking_status)
            tk.frame_index = frame_index
            tk.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
            tk.confidence = vision.confidence
            return _restore_active(TicketStatus.PENDING_VERIFY)

        if tk.anomaly_code == AnomalyCode.UNRESERVED_PERSON:
            allowed_states = (
                (VisionState.OCCUPIED,)
                if coverage == VisionCoverage.PARTIAL
                else (VisionState.OCCUPIED, VisionState.ITEMS_ONLY)
            )
            if (
                booking.booking_status != BookingStatus.RESERVED_UNCHECKED
                or token_changed
                or vision.vision_state not in allowed_states
            ):
                return _archive_resolved("撤回人工终审后按当前时刻复核：占座冲突已解除或预约已变更，自动消警")
            eff_start = tk.anomaly_started_at or vision.vision_state_since
            dur_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
            tk.duration_min = dur_min
            tk.summary = self._format_ep1c_summary(dur_min)
            tk.frame_index = frame_index
            tk.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
            tk.confidence = vision.confidence
            return _restore_active(TicketStatus.PENDING_VERIFY)

        if tk.anomaly_code == AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE:
            if (
                coverage != VisionCoverage.FULL
                or vision.vision_state == VisionState.EMPTY
                or booking.booking_status in (BookingStatus.CHECKED_IN, BookingStatus.TEMP_LEAVE)
            ):
                reason = (
                    "撤回人工终审后按当前时刻复核：桌面遗留物品已取走，座位恢复空置"
                    if vision.vision_state == VisionState.EMPTY
                    else "撤回人工终审后按当前时刻复核：座位已被签到或暂离，自动消警"
                )
                return _archive_resolved(reason)
            eff_start = tk.anomaly_started_at or tk.created_at
            tk.duration_min = max(0.0, (at - eff_start).total_seconds() / 60.0)
            tk.frame_index = frame_index
            tk.evidence_img_ref = self._evidence_ref(frame_index, seat_id)
            tk.confidence = vision.confidence
            return _restore_active(TicketStatus.PENDING_VERIFY)

        return _archive_resolved("撤回人工终审后按当前时刻复核：当前已无对应异常，自动消警")

    @property
    def realtime_states(self) -> dict[str, SeatRealtimeState]:
        return self._states

    @property
    def tickets(self) -> list[VerifyTicket]:
        return [self._tickets[tid] for tid in self._tickets_order]

    @property
    def messages(self) -> list[ReaderReminderMessage]:
        return list(self._messages)
