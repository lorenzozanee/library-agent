from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class VisionState(int, Enum):
    EMPTY = 0
    OCCUPIED = 1
    ITEMS_ONLY = 2
    UNCERTAIN = -1


class VisionCoverage(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"  # e.g., back-facing high-partition cubicles: person-only
    BLIND = "BLIND"
    NO_CAMERA = "NO_CAMERA"


class BookingStatus(str, Enum):
    FREE = "FREE"
    RESERVED_UNCHECKED = "RESERVED_UNCHECKED"
    CHECKED_IN = "CHECKED_IN"
    TEMP_LEAVE = "TEMP_LEAVE"


class AnomalyCode(int, Enum):
    NORMAL = 0
    UNRESERVED_PERSON = 1       # Includes new-booking squatter conflict
    UNRESERVED_ITEMS = 2
    CHECKED_IN_EMPTY = 3
    CHECKED_IN_LONG_LEAVE = 4
    LEFT_WITHOUT_TEMP_LEAVE = 5


class TicketStatus(str, Enum):
    PENDING_REMINDER = "PENDING_REMINDER"
    IN_GRACE = "IN_GRACE"
    PENDING_VERIFY = "PENDING_VERIFY"
    AUTO_RESOLVED = "AUTO_RESOLVED"
    CONFIRMED = "CONFIRMED"
    IGNORED = "IGNORED"
    FALSE_POSITIVE = "FALSE_POSITIVE"


class StudentReportCategory(str, Enum):
    FACILITY_FAULT = "FACILITY_FAULT"
    ENVIRONMENT_ISSUE = "ENVIRONMENT_ISSUE"
    ORDER_DISTURBANCE = "ORDER_DISTURBANCE"
    OTHER_VALID = "OTHER_VALID"


STUDENT_REPORT_CATEGORY_LABELS: dict[StudentReportCategory, str] = {
    StudentReportCategory.FACILITY_FAULT: "设施报修",
    StudentReportCategory.ENVIRONMENT_ISSUE: "环境异常",
    StudentReportCategory.ORDER_DISTURBANCE: "现场秩序",
    StudentReportCategory.OTHER_VALID: "其他异常",
}


@dataclass(frozen=True)
class BookedSlot:
    start: datetime
    end: datetime
    reservation_token: str
    user_hash: Optional[str] = None

    def to_dict(self) -> dict[str, Optional[str]]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "reservation_token": self.reservation_token,
            "user_hash": self.user_hash,
        }


@dataclass(frozen=True)
class BookingSnapshot:
    seat_id: str
    as_of: datetime
    booking_status: BookingStatus
    booking_status_since: Optional[datetime] = None
    reservation_token: Optional[str] = None
    user_hash: Optional[str] = None
    reservation_created_at: Optional[datetime] = None
    current_slot_end_at: Optional[datetime] = None
    next_booking_start_at: Optional[datetime] = None
    booked_slots: list[BookedSlot] = field(default_factory=list)


@dataclass(frozen=True)
class VisionSample:
    seat_id: str
    captured_at: datetime
    raw_state: VisionState
    confidence: float
    item_labels: tuple[str, ...] = ()


@dataclass
class DebouncedVisionSnapshot:
    seat_id: str
    updated_at: datetime
    raw_state: VisionState
    vision_state: VisionState
    vision_state_since: datetime
    unoccupied_since: Optional[datetime]
    confidence: float
    health_alert: bool = False
    item_labels: list[str] = field(default_factory=list)


@dataclass
class SeatRealtimeState:
    seat_id: str
    updated_at: datetime
    vision_coverage: VisionCoverage
    vision_state: Optional[VisionState] = None
    vision_state_since: Optional[datetime] = None
    unoccupied_since: Optional[datetime] = None
    vision_confidence: float = 0.0
    booking_status: BookingStatus = BookingStatus.FREE
    booking_status_since: Optional[datetime] = None
    reservation_token: Optional[str] = None
    user_hash: Optional[str] = None
    reservation_created_at: Optional[datetime] = None
    current_slot_end_at: Optional[datetime] = None
    next_booking_start_at: Optional[datetime] = None
    booked_slots: list[BookedSlot] = field(default_factory=list)
    prev_booking_status: Optional[BookingStatus] = None
    prev_reservation_token: Optional[str] = None
    prev_user_hash: Optional[str] = None
    prev_vision_state: Optional[VisionState] = None
    anomaly_code: AnomalyCode = AnomalyCode.NORMAL
    active_ticket_id: Optional[str] = None
    low_priority_notice: bool = False
    camera_health_alert: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat_id": self.seat_id,
            "updated_at": self.updated_at.isoformat(),
            "vision_coverage": self.vision_coverage.value,
            "vision_state": self.vision_state.value if self.vision_state is not None else None,
            "vision_state_since": self.vision_state_since.isoformat() if self.vision_state_since else None,
            "unoccupied_since": self.unoccupied_since.isoformat() if self.unoccupied_since else None,
            "vision_confidence": round(self.vision_confidence, 4),
            "booking_status": self.booking_status.value,
            "booking_status_since": self.booking_status_since.isoformat() if self.booking_status_since else None,
            "reservation_token": self.reservation_token,
            "user_hash": self.user_hash,
            "reservation_created_at": self.reservation_created_at.isoformat() if self.reservation_created_at else None,
            "current_slot_end_at": self.current_slot_end_at.isoformat() if self.current_slot_end_at else None,
            "next_booking_start_at": self.next_booking_start_at.isoformat() if self.next_booking_start_at else None,
            "booked_slots": [s.to_dict() for s in self.booked_slots],
            "anomaly_code": self.anomaly_code.value,
            "anomaly_name": self.anomaly_code.name,
            "active_ticket_id": self.active_ticket_id,
            "low_priority_notice": self.low_priority_notice,
            "camera_health_alert": self.camera_health_alert,
        }


@dataclass
class VerifyTicket:
    ticket_id: str
    episode_id: str
    seat_id: str
    anomaly_code: AnomalyCode
    anomaly_title: str
    status: TicketStatus
    created_at: datetime
    updated_at: datetime
    frame_index: int
    anomaly_started_at: Optional[datetime] = None
    reservation_token: Optional[str] = None
    user_hash: Optional[str] = None
    duration_min: float = 0.0
    confidence: float = 0.0
    priority: str = "NORMAL"  # NORMAL | HIGH
    is_partial_degraded: bool = False
    summary: str = ""
    rule_basis: str = ""
    reminder_sent_at: Optional[datetime] = None
    grace_deadline: Optional[datetime] = None
    evidence_img_ref: Optional[str] = None
    reviewer_decision: Optional[str] = None
    reviewer_note: str = ""
    closed_at: Optional[datetime] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "VISION_RULE",
            "ticket_id": self.ticket_id,
            "episode_id": self.episode_id,
            "seat_id": self.seat_id,
            "anomaly_code": self.anomaly_code.value,
            "anomaly_title": self.anomaly_title,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "anomaly_started_at": (
                self.anomaly_started_at.isoformat()
                if self.anomaly_started_at
                else self.created_at.isoformat()
            ),
            "frame_index": self.frame_index,
            "reservation_token": self.reservation_token,
            "user_hash": self.user_hash,
            "duration_min": round(self.duration_min, 1),
            "confidence": round(self.confidence, 4),
            "priority": self.priority,
            "is_partial_degraded": self.is_partial_degraded,
            "summary": self.summary,
            "rule_basis": self.rule_basis,
            "reminder_sent_at": self.reminder_sent_at.isoformat() if self.reminder_sent_at else None,
            "grace_deadline": self.grace_deadline.isoformat() if self.grace_deadline else None,
            "evidence_img_ref": self.evidence_img_ref,
            "reviewer_decision": self.reviewer_decision,
            "reviewer_note": self.reviewer_note,
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
            "has_valid_seat": True,
        }


@dataclass
class StudentReportTicket:
    """Scenario-agnostic librarian ticket created from an LLM-moderated student chat report."""

    ticket_id: str
    episode_id: str
    seat_id: str
    has_valid_seat: bool
    category: StudentReportCategory
    summary: str
    raw_message: str
    moderation_reason: str
    created_at: datetime
    updated_at: datetime
    status: TicketStatus = TicketStatus.PENDING_VERIFY
    priority: str = "NORMAL"  # NORMAL | HIGH
    zone: str = "主馆二楼 C200-东区（E）"
    reviewer_decision: Optional[str] = None
    reviewer_note: str = ""
    closed_at: Optional[datetime] = None

    @property
    def category_label(self) -> str:
        return STUDENT_REPORT_CATEGORY_LABELS.get(self.category, "其他异常")

    @property
    def anomaly_title(self) -> str:
        return f"学生反馈 · {self.category_label}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "STUDENT_REPORT",
            "ticket_id": self.ticket_id,
            "episode_id": self.episode_id,
            "seat_id": self.seat_id,
            "has_valid_seat": self.has_valid_seat,
            "zone": self.zone,
            "category": self.category.value,
            "category_label": self.category_label,
            "anomaly_code": 0,
            "anomaly_title": self.anomaly_title,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "anomaly_started_at": self.created_at.isoformat(),
            "frame_index": 0,
            "reservation_token": None,
            "user_hash": None,
            "duration_min": 0.0,
            "confidence": 1.0,
            "priority": self.priority,
            "is_partial_degraded": False,
            "summary": self.summary,
            "raw_message": self.raw_message,
            "moderation_reason": self.moderation_reason,
            "rule_basis": "学生自然语言反馈 · 经中台大模型审核通过",
            "reminder_sent_at": None,
            "grace_deadline": None,
            "evidence_img_ref": None,
            "reviewer_decision": self.reviewer_decision,
            "reviewer_note": self.reviewer_note,
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
        }


@dataclass
class ReaderReminderMessage:
    message_id: str
    episode_id: str
    seat_id: str
    anomaly_code: AnomalyCode
    recipient_token: str
    recipient_user_hash: Optional[str]
    recipient_role: str  # "ORIGINAL_READER" | "NEW_READER"
    channel: str  # "JWB_INFO_CENTER_READONLY"
    title: str
    content: str
    sent_at: datetime
    message_kind: str = "REMINDER"  # "REMINDER" | "APOLOGY"
    grace_deadline: Optional[datetime] = None
    auto_resolved_at: Optional[datetime] = None
    auto_resolve_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "episode_id": self.episode_id,
            "seat_id": self.seat_id,
            "anomaly_code": self.anomaly_code.value,
            "recipient_token": self.recipient_token,
            "recipient_user_hash": self.recipient_user_hash,
            "recipient_role": self.recipient_role,
            "channel": self.channel,
            "message_kind": self.message_kind,
            "title": self.title,
            "content": self.content,
            "sent_at": self.sent_at.isoformat(),
            "grace_deadline": self.grace_deadline.isoformat() if self.grace_deadline else None,
            "auto_resolved_at": self.auto_resolved_at.isoformat() if self.auto_resolved_at else None,
            "auto_resolve_reason": self.auto_resolve_reason,
        }
