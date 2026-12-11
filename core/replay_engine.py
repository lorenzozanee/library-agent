from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from adapters.base import BookingAdapter
from adapters.c200_replay.booking_adapter import C200ReplayBookingAdapter
from core.config import RuleConfig
from core.debouncer import SeatVisionDebouncer
from core.feedback_store import FalsePositiveFeedbackStore, ImageAttachmentInput, TrustLevel
from core.models import (
    AnomalyCode,
    BookingSnapshot,
    BookingStatus,
    DebouncedVisionSnapshot,
    SeatRealtimeState,
    StudentReportCategory,
    StudentReportTicket,
    TicketStatus,
    VerifyTicket,
    VisionCoverage,
    VisionSample,
    VisionState,
)
from core.state_machine import AnomalyStateMachine

# Shared threshold bounds (minutes) imported by API schema validation
T1_MIN_BOUNDS = (5, 120)
T2_MIN_BOUNDS = (5, 120)
ABSENCE_MIN_BOUNDS = (5, 240)
MAX_PENDING_STUDENT_REPORTS = 20
MAX_TOTAL_STUDENT_REPORTS = 50

IMAGE_SOURCE_LABELS: dict[str, str] = {
    "clean": "原始去水印",
    "ai_restore": "AI 修复版",
}

_EVIDENCE_REF_RE = re.compile(
    r"^/api/evidence/(\d+)/([A-Za-z0-9_-]+)\.jpg(?:\?source=(clean|ai_restore))?$"
)


def parse_evidence_ref(ref: Optional[str]) -> Optional[tuple[int, str]]:
    if not isinstance(ref, str):
        return None
    m = _EVIDENCE_REF_RE.match(ref.strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


@dataclass
class FrameHistoryEntry:
    frame_index: int
    timestamp: str
    vision_state: Optional[int]
    booking_status: str
    anomaly_code: int
    confidence: float
    user_hash: Optional[str] = None
    reservation_token: Optional[str] = None


class LibraryReplayEngine:
    """Scenario-agnostic causal replay & live state engine.

    Supports instant model switching (e.g., yolo11n <-> yolo11s), deterministic
    stepping or jumping to any frame index without future leakage, on-demand
    unmasked single-seat evidence cropping, and persistent librarian reviews.
    """

    def __init__(
        self,
        *,
        repo_root: Path,
        booking_adapter: BookingAdapter,
        seat_profiles: list[dict[str, Any]],
        roi_config: dict[str, Any],
        vision_models: dict[str, dict[str, Any]],
        rule_config: RuleConfig,
        default_model: str = "yolo11s",
        accuracy_report: dict[str, Any] | None = None,
        vision_sources: dict[str, dict[str, dict[str, Any]]] | None = None,
        accuracy_reports: dict[str, dict[str, Any]] | None = None,
        default_image_source: str = "clean",
        feedback_store: Optional[FalsePositiveFeedbackStore] = None,
        seat_gt_frames: Optional[dict[str, dict[str, int]]] = None,
        initial_pos: int = 0,
    ) -> None:
        self._repo_root = repo_root
        self._booking_adapter = booking_adapter
        self._seat_profiles = {p["seat_id"]: p for p in seat_profiles}
        self._seat_ids = sorted(self._seat_profiles.keys())
        self._roi_config = roi_config
        self._roi_seats = roi_config["seats"]
        if vision_sources:
            self._vision_sources = {
                src: dict(models) for src, models in vision_sources.items() if models
            }
        else:
            self._vision_sources = {"clean": dict(vision_models)}
        self._default_image_source = (
            default_image_source
            if default_image_source in self._vision_sources
            else next(iter(self._vision_sources))
        )
        self._active_image_source = self._default_image_source
        self._vision_models = self._vision_sources[self._active_image_source]
        self._default_rule_config = rule_config
        self._rule_config = rule_config
        if accuracy_reports is not None:
            self._accuracy_reports = {k: (v or {}) for k, v in accuracy_reports.items()}
        else:
            self._accuracy_reports = {self._active_image_source: accuracy_report or {}}
        self._accuracy_report = self._accuracy_reports.get(self._active_image_source, {})
        self._feedback_store = feedback_store
        self._seat_gt_frames: dict[str, dict[str, int]] = seat_gt_frames or {}

        self._default_model = (
            default_model
            if default_model in self._vision_models
            else next(iter(self._vision_models))
        )
        self._active_model = self._default_model
        self._debouncer = SeatVisionDebouncer(rule_config)
        self._sm = AnomalyStateMachine(rule_config)

        self._current_pos = -1  # 0-based index into frames list
        self._seat_history: dict[str, list[FrameHistoryEntry]] = {sid: [] for sid in self._seat_ids}
        self._last_debounced: dict[str, Optional[DebouncedVisionSnapshot]] = {}
        self._last_bookings: dict[str, BookingSnapshot] = {}
        # Persist human librarian reviews causally by (image_source, model, threshold_sig, episode_id) -> (decision, note, frame_index, reviewed_at)
        self._saved_reviews: dict[
            tuple[str, str, tuple[int, int, int, int], str], tuple[str, str, int, datetime]
        ] = {}
        # Student-reported facility/environment/order tickets (independent of video timeline resets)
        self._student_reports: list[StudentReportTicket] = []
        self._student_report_seq: int = 0

        # Bootstrap directly to initial_pos (default frame 0)
        self.jump_to(initial_pos)

    def clone_for_session(
        self, *, initial_pos: int | None = None, default_model: str | None = None
    ) -> LibraryReplayEngine:
        """Create a lightweight per-device engine sharing immutable vision/booking/ROI data."""
        pos = self._current_pos if initial_pos is None else initial_pos
        default_models = self._vision_sources[self._default_image_source]
        chosen_model = (
            default_model
            if default_model and default_model in default_models
            else self._default_model
        )
        return LibraryReplayEngine(
            repo_root=self._repo_root,
            booking_adapter=self._booking_adapter,
            seat_profiles=list(self._seat_profiles.values()),
            roi_config=self._roi_config,
            vision_models=default_models,
            vision_sources=self._vision_sources,
            accuracy_reports=self._accuracy_reports,
            default_image_source=self._default_image_source,
            rule_config=self._default_rule_config,
            default_model=chosen_model,
            accuracy_report=self._accuracy_reports.get(self._default_image_source),
            feedback_store=self._feedback_store,
            seat_gt_frames=self._seat_gt_frames,
            initial_pos=max(0, pos),
        )

    @classmethod
    def for_c200_demo(cls, repo_root: Path) -> LibraryReplayEngine:
        cleaned_dir = repo_root / "data/cleaned"
        booking_adapter = C200ReplayBookingAdapter.from_cleaned_dir(cleaned_dir)
        seat_profiles = json.loads((cleaned_dir / "c200_seat_profiles.json").read_text(encoding="utf-8"))
        roi_config = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))

        model_names = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo11s_ft", "yolo11x_ft")
        vision_sources: dict[str, dict[str, dict[str, Any]]] = {}
        accuracy_reports: dict[str, dict[str, Any]] = {}

        clean_models: dict[str, dict[str, Any]] = {}
        for m in model_names:
            p = cleaned_dir / f"c200_vision_{m}.json"
            if p.exists():
                clean_models[m] = json.loads(p.read_text(encoding="utf-8"))
        if clean_models:
            vision_sources["clean"] = clean_models
            acc_path = cleaned_dir / "c200_vision_accuracy.json"
            accuracy_reports["clean"] = json.loads(acc_path.read_text(encoding="utf-8")) if acc_path.exists() else {}

        ai_models: dict[str, dict[str, Any]] = {}
        for m in model_names:
            p = cleaned_dir / f"c200_vision_ai_restore_{m}.json"
            if p.exists():
                ai_models[m] = json.loads(p.read_text(encoding="utf-8"))
        if ai_models:
            vision_sources["ai_restore"] = ai_models
            ai_acc_path = cleaned_dir / "c200_vision_accuracy_ai_restore.json"
            accuracy_reports["ai_restore"] = (
                json.loads(ai_acc_path.read_text(encoding="utf-8")) if ai_acc_path.exists() else {}
            )

        if not vision_sources:
            raise FileNotFoundError(f"No c200_vision_*.json found in {cleaned_dir}")

        default_src = "clean" if "clean" in vision_sources else next(iter(vision_sources))
        default_models = vision_sources[default_src]
        default_m = next(
            (m for m in ("yolo11x_ft", "yolo11x", "yolo11s_ft", "yolo11s") if m in default_models),
            next(iter(default_models)),
        )
        seat_gt_frames = cls._load_c200_seat_gt(cleaned_dir, roi_config["seats"])
        return cls(
            repo_root=repo_root,
            booking_adapter=booking_adapter,
            seat_profiles=seat_profiles,
            roi_config=roi_config,
            vision_models=default_models,
            vision_sources=vision_sources,
            accuracy_reports=accuracy_reports,
            default_image_source=default_src,
            rule_config=RuleConfig.c200_5min_replay(),
            default_model=default_m,
            accuracy_report=accuracy_reports.get(default_src),
            feedback_store=FalsePositiveFeedbackStore(
                repo_root / "data/evolution/false_positive_reports"
            ),
            seat_gt_frames=seat_gt_frames,
        )

    @staticmethod
    def _load_c200_seat_gt(
        cleaned_dir: Path, roi_seats: dict[str, Any]
    ) -> dict[str, dict[str, int]]:
        """Load per-frame sanitized seat ground truth (prefer full 175-frame bundle)."""

        def _sanitize(raw_map: dict[str, Any]) -> dict[str, int]:
            out: dict[str, int] = {}
            for sid, val in raw_map.items():
                if sid not in roi_seats:
                    continue
                iv = int(val)
                if roi_seats[sid].get("person_only") and iv == 2:
                    iv = 0
                out[sid] = iv
            return out

        all_gt_path = cleaned_dir / "c200_seat_gt_all.json"
        if all_gt_path.exists():
            try:
                raw = json.loads(all_gt_path.read_text(encoding="utf-8"))
                raw_frames = raw.get("frames") if isinstance(raw, dict) else None
                if isinstance(raw_frames, dict) and raw_frames:
                    return {str(int(k)): _sanitize(v) for k, v in raw_frames.items() if isinstance(v, dict)}
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        frames_map: dict[str, dict[str, int]] = {}
        seat_gt_dir = cleaned_dir.parent / "pic_clean_labeled" / "seat_gt"
        if seat_gt_dir.exists():
            for fp in sorted(seat_gt_dir.glob("frame_*.json")):
                try:
                    rec = json.loads(fp.read_text(encoding="utf-8"))
                    fidx = str(int(rec["frame_index"]))
                    if isinstance(rec.get("seat_states"), dict):
                        frames_map[fidx] = _sanitize(rec["seat_states"])
                except (OSError, json.JSONDecodeError, KeyError, ValueError):
                    continue

        bench_path = cleaned_dir / "c200_ground_truth.json"
        if bench_path.exists():
            try:
                bench = json.loads(bench_path.read_text(encoding="utf-8")).get("frames") or {}
                if isinstance(bench, dict):
                    for k, v in bench.items():
                        if isinstance(v, dict):
                            frames_map[str(int(k))] = _sanitize(v)
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        return frames_map

    @property
    def active_image_source(self) -> str:
        return self._active_image_source

    @property
    def available_image_sources(self) -> list[str]:
        return list(self._vision_sources.keys())

    @property
    def active_model(self) -> str:
        return self._active_model

    @property
    def available_models(self) -> list[str]:
        return list(self._vision_models.keys())

    @property
    def frames(self) -> list[dict[str, Any]]:
        return self._vision_models[self._active_model]["frames"]

    @property
    def total_frames(self) -> int:
        return len(self.frames)

    @property
    def current_pos(self) -> int:
        return self._current_pos

    @property
    def current_frame(self) -> dict[str, Any]:
        return self.frames[max(0, self._current_pos)]

    @property
    def current_time(self) -> datetime:
        return datetime.fromisoformat(self.current_frame["timestamp"])

    @property
    def seat_profiles(self) -> dict[str, dict[str, Any]]:
        return self._seat_profiles

    @property
    def roi_config(self) -> dict[str, Any]:
        return self._roi_config

    @property
    def rule_config(self) -> RuleConfig:
        return self._rule_config

    @property
    def default_rule_config(self) -> RuleConfig:
        return self._default_rule_config

    @staticmethod
    def serialize_rule_thresholds(cfg: RuleConfig) -> dict[str, int]:
        return {
            "t1_min": cfg.t1_min,
            "t2_min": cfg.t2_min,
            "t3_min": cfg.t3_min,
            "t4_min": cfg.t4_min,
            "absence_min": cfg.t3_min,
            "grace_period_min": cfg.grace_period_min,
            "sample_interval_min": cfg.sample_interval_min,
        }

    def _rule_threshold_sig(self) -> tuple[int, int, int, int]:
        c = self._rule_config
        return (c.t1_min, c.t2_min, c.t3_min, c.t4_min)

    @property
    def state_machine(self) -> AnomalyStateMachine:
        return self._sm

    @property
    def feedback_store(self) -> Optional[FalsePositiveFeedbackStore]:
        return self._feedback_store

    @property
    def student_reports(self) -> list[StudentReportTicket]:
        return self._student_reports

    def normalize_student_seat_id(self, raw_seat_id: Optional[str]) -> tuple[str, bool]:
        """Resolve a student-mentioned seat ID (e.g. '19', '019', 'LC2-E-019') against known profiles."""
        if not raw_seat_id:
            return "C200-东区", False
        s = re.sub(r"\s+", "", raw_seat_id.strip()).upper()
        if s in self._seat_profiles:
            return s, True
        m = re.fullmatch(r"(?:LC2-E-|E-)?0*(\d{1,3})(?:号座|号位|座位|号)?", s)
        if m:
            num = int(m.group(1))
            cand = f"LC2-E-{num:03d}"
            if cand in self._seat_profiles:
                return cand, True
        return "C200-东区", False

    def create_student_report_ticket(
        self,
        *,
        seat_id: Optional[str],
        category: StudentReportCategory,
        summary: str,
        raw_message: str,
        moderation_reason: str,
        priority: str = "NORMAL",
        zone: str = "主馆二楼 C200-东区（E）",
    ) -> tuple[StudentReportTicket, bool]:
        """Create (or deduplicate) a librarian ticket from an LLM-approved student chat report."""
        norm_seat, has_valid_seat = self.normalize_student_seat_id(seat_id)
        clean_summary = (summary or raw_message or "").strip()[:240]
        clean_raw = (raw_message or "").strip()[:500]
        clean_reason = (moderation_reason or "").strip()[:240]
        prio = "HIGH" if str(priority).upper() == "HIGH" else "NORMAL"

        for existing in reversed(self._student_reports):
            if (
                existing.status == TicketStatus.PENDING_VERIFY
                and existing.seat_id == norm_seat
                and existing.category == category
                and (
                    existing.summary[:36] == clean_summary[:36]
                    or existing.raw_message.strip() == clean_raw
                )
            ):
                return existing, True

        pending_cnt = sum(1 for r in self._student_reports if r.status == TicketStatus.PENDING_VERIFY)
        if pending_cnt >= MAX_PENDING_STUDENT_REPORTS:
            raise OverflowError(
                f"当前会话待处理学生反馈工单已达上限（{MAX_PENDING_STUDENT_REPORTS} 条），请待管理员处理后再提交"
            )
        if len(self._student_reports) >= MAX_TOTAL_STUDENT_REPORTS:
            raise OverflowError(
                f"当前会话累计学生反馈工单已达上限（{MAX_TOTAL_STUDENT_REPORTS} 条）"
            )

        self._student_report_seq += 1
        now = self.current_time
        tk = StudentReportTicket(
            ticket_id=f"SR-{self._student_report_seq:04d}",
            episode_id=f"SR-EP-{self._student_report_seq:04d}",
            seat_id=norm_seat,
            has_valid_seat=has_valid_seat,
            category=category,
            summary=clean_summary,
            raw_message=clean_raw,
            moderation_reason=clean_reason,
            created_at=now,
            updated_at=now,
            status=TicketStatus.PENDING_VERIFY,
            priority=prio,
            zone=zone,
        )
        self._student_reports.append(tk)
        return tk, False

    def _apply_frame(self, pos: int) -> None:
        frame = self.frames[pos]
        at = datetime.fromisoformat(frame["timestamp"])
        frame_index = int(frame["frame_index"])
        booking_map = self._booking_adapter.get_all_booking_states(at)
        vision_map = frame["seat_states"]

        for sid in self._seat_ids:
            prof = self._seat_profiles[sid]
            cov = VisionCoverage(prof["vision_coverage"])
            booking = booking_map[sid]

            debounced = None
            if sid in vision_map and cov in (VisionCoverage.FULL, VisionCoverage.PARTIAL):
                raw_v = vision_map[sid]
                sample = VisionSample(
                    seat_id=sid,
                    captured_at=at,
                    raw_state=VisionState(int(raw_v["vision_state"])),
                    confidence=float(raw_v["confidence"]),
                    item_labels=tuple(raw_v.get("item_labels", ())),
                )
                debounced = self._debouncer.update(sample, cov)

            roi_spec = self._roi_seats.get(sid)
            depth_rank = int(roi_spec.get("depth_rank", 0)) if roi_spec else 0
            # All monitored seats (FULL: -1/0/1/2, PARTIAL: -1/0/1) follow unified rules
            allow_absence_alert = bool(
                roi_spec and cov in (VisionCoverage.FULL, VisionCoverage.PARTIAL)
            )
            self._last_debounced[sid] = debounced
            self._last_bookings[sid] = booking
            st = self._sm.step_seat(
                seat_id=sid,
                at=at,
                frame_index=frame_index,
                coverage=cov,
                booking=booking,
                vision=debounced,
                allow_absence_alert=allow_absence_alert,
                depth_rank=depth_rank,
            )
            self._seat_history[sid].append(
                FrameHistoryEntry(
                    frame_index=frame_index,
                    timestamp=frame["timestamp"],
                    vision_state=st.vision_state.value if st.vision_state is not None else None,
                    booking_status=st.booking_status.value,
                    anomaly_code=st.anomaly_code.value,
                    confidence=round(st.vision_confidence, 4),
                    user_hash=st.user_hash,
                    reservation_token=st.reservation_token,
                )
            )
        self._current_pos = pos

        # Re-apply saved human reviews causally only once replay reaches reviewed_frame_index
        if self._saved_reviews:
            rule_sig = self._rule_threshold_sig()
            for tk in self._sm.tickets:
                saved = self._saved_reviews.get(
                    (self._active_image_source, self._active_model, rule_sig, tk.episode_id)
                )
                if (
                    saved
                    and frame_index >= saved[2]
                    and tk.status in (TicketStatus.PENDING_VERIFY, TicketStatus.IN_GRACE)
                ):
                    self._sm.review_ticket(tk.ticket_id, saved[0], saved[1], reviewed_at=saved[3])
                    hist = self._seat_history.get(tk.seat_id)
                    if hist and hist[-1].frame_index == frame_index:
                        st_after = self._sm.realtime_states.get(tk.seat_id)
                        if st_after is not None:
                            hist[-1].anomaly_code = st_after.anomaly_code.value

    def reset(self) -> None:
        self._debouncer.reset()
        self._sm.reset()
        self._seat_history = {sid: [] for sid in self._seat_ids}
        self._last_debounced.clear()
        self._last_bookings.clear()
        self._current_pos = -1

    def jump_to(self, target_pos: int) -> dict[str, Any]:
        target_pos = max(0, min(self.total_frames - 1, target_pos))
        if target_pos < self._current_pos or self._current_pos < 0:
            self.reset()
            for p in range(0, target_pos + 1):
                self._apply_frame(p)
        elif target_pos > self._current_pos:
            for p in range(self._current_pos + 1, target_pos + 1):
                self._apply_frame(p)
        return self.get_snapshot()

    def step(self, delta: int = 1) -> dict[str, Any]:
        return self.jump_to(self._current_pos + delta)

    def switch_model(self, model_name: str) -> dict[str, Any]:
        if model_name not in self._vision_models:
            raise ValueError(f"Unsupported model {model_name}; available={self.available_models}")
        if model_name == self._active_model:
            return self.get_snapshot()
        pos = max(0, self._current_pos)
        self._active_model = model_name
        self.reset()
        return self.jump_to(pos)

    def switch_image_source(self, source_name: str) -> dict[str, Any]:
        if source_name not in self._vision_sources:
            raise ValueError(
                f"Unsupported image_source {source_name}; available={self.available_image_sources}"
            )
        if source_name == self._active_image_source:
            return self.get_snapshot()
        pos = max(0, self._current_pos)
        self._active_image_source = source_name
        self._vision_models = self._vision_sources[source_name]
        self._accuracy_report = self._accuracy_reports.get(source_name, {})
        if self._active_model not in self._vision_models:
            self._active_model = next(
                (m for m in ("yolo11x_ft", "yolo11x", "yolo11s_ft", "yolo11s") if m in self._vision_models),
                next(iter(self._vision_models)),
            )
        self.reset()
        return self.jump_to(pos)

    def update_rule_thresholds(
        self,
        *,
        t1_min: int,
        t2_min: int,
        absence_min: int,
    ) -> dict[str, Any]:
        for name, val, (lo, hi) in (
            ("t1_min", t1_min, T1_MIN_BOUNDS),
            ("t2_min", t2_min, T2_MIN_BOUNDS),
            ("absence_min", absence_min, ABSENCE_MIN_BOUNDS),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise ValueError(f"{name} must be an integer between {lo} and {hi} minutes")

        cur = self._rule_config
        if (
            cur.t1_min == t1_min
            and cur.t2_min == t2_min
            and cur.t3_min == absence_min
            and cur.t4_min == absence_min
        ):
            return self.get_snapshot()

        pos = max(0, self._current_pos)
        self._rule_config = replace(
            cur,
            t1_min=t1_min,
            t2_min=t2_min,
            t3_min=absence_min,
            t4_min=absence_min,
        )
        self._debouncer = SeatVisionDebouncer(self._rule_config)
        self._sm = AnomalyStateMachine(self._rule_config)
        self._current_pos = -1
        return self.jump_to(pos)

    def _check_resolved_between_frames(
        self, tk: VerifyTicket, start_frame: int, end_frame: int
    ) -> Optional[str]:
        """Inspect seat history strictly after `start_frame` up to `end_frame` so
        cross-frame revocation matches causal replay if the episode resolved in between.
        """
        if end_frame <= start_frame:
            return None
        hist = self._seat_history.get(tk.seat_id, [])
        for entry in hist:
            if entry.frame_index <= start_frame or entry.frame_index > end_frame:
                continue
            token_changed = bool(
                tk.reservation_token and entry.reservation_token != tk.reservation_token
            )
            if tk.anomaly_code in (AnomalyCode.CHECKED_IN_EMPTY, AnomalyCode.CHECKED_IN_LONG_LEAVE):
                if entry.vision_state == VisionState.OCCUPIED.value and entry.confidence >= 0.35:
                    return f"撤回人工终审后复核：期间（#{entry.frame_index:03d}）视觉已检出读者回座，自动消警"
                if entry.booking_status != BookingStatus.CHECKED_IN.value or token_changed:
                    return f"撤回人工终审后复核：期间（#{entry.frame_index:03d}）预约已变更或释放，自动消警"
            elif tk.anomaly_code == AnomalyCode.UNRESERVED_ITEMS:
                if (
                    entry.vision_state not in (VisionState.ITEMS_ONLY.value, VisionState.UNCERTAIN.value)
                    or entry.booking_status in (BookingStatus.CHECKED_IN.value, BookingStatus.TEMP_LEAVE.value)
                ):
                    return f"撤回人工终审后复核：期间（#{entry.frame_index:03d}）桌面物品已清理或座位已签入，自动消警"
            elif tk.anomaly_code == AnomalyCode.UNRESERVED_PERSON:
                if (
                    entry.vision_state == VisionState.EMPTY.value
                    or entry.booking_status
                    in (BookingStatus.CHECKED_IN.value, BookingStatus.TEMP_LEAVE.value, BookingStatus.FREE.value)
                    or token_changed
                ):
                    return f"撤回人工终审后复核：期间（#{entry.frame_index:03d}）占座冲突已解除或预约变更，自动消警"
            elif tk.anomaly_code == AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE:
                if (
                    entry.vision_state == VisionState.EMPTY.value
                    or entry.booking_status in (BookingStatus.CHECKED_IN.value, BookingStatus.TEMP_LEAVE.value)
                ):
                    return f"撤回人工终审后复核：期间（#{entry.frame_index:03d}）遗留物品已清理或座位已签入，自动消警"
        return None

    def review_ticket(
        self,
        ticket_id: str,
        decision: str,
        note: str = "",
        expected_episode_id: Optional[str] = None,
        attachments: Optional[Sequence[ImageAttachmentInput]] = None,
        trust_level: TrustLevel = "EXTERNAL",
    ) -> VerifyTicket | StudentReportTicket:
        clean_note = (note or "").strip()
        student_tk = next((t for t in self._student_reports if t.ticket_id == ticket_id), None)
        if student_tk is not None:
            if expected_episode_id is not None and student_tk.episode_id != expected_episode_id:
                raise ValueError(
                    f"Ticket {ticket_id} episode mismatch (stale ticket after replay/rule update)"
                )
            if student_tk.status != TicketStatus.PENDING_VERIFY:
                raise ValueError(
                    f"Ticket {ticket_id} is already closed with status {student_tk.status.value}"
                )
            if decision == "FALSE_POSITIVE":
                raise ValueError("学生反馈工单无需标定视觉误报，请选择「确认异常并处置」或「忽略」")
            if decision not in ("CONFIRMED", "IGNORED"):
                raise ValueError(f"Invalid decision {decision}; expected one of ['CONFIRMED', 'IGNORED']")
            now = self.current_time
            student_tk.status = TicketStatus(decision)
            student_tk.reviewer_decision = decision
            student_tk.reviewer_note = clean_note
            student_tk.updated_at = now
            student_tk.closed_at = now
            return student_tk

        if decision == "FALSE_POSITIVE" and not clean_note:
            raise ValueError("误报驳回必须填写驳回原因")
        matched = next((t for t in self._sm.tickets if t.ticket_id == ticket_id), None)
        if matched is None:
            raise KeyError(f"Unknown ticket_id: {ticket_id}")
        if expected_episode_id is not None and matched.episode_id != expected_episode_id:
            raise ValueError(
                f"Ticket {ticket_id} episode mismatch (stale ticket after replay/rule update)"
            )
        if matched.status not in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY):
            raise ValueError(
                f"Ticket {ticket_id} is already closed with status {matched.status.value}"
            )
        if decision not in ("CONFIRMED", "IGNORED", "FALSE_POSITIVE"):
            raise ValueError(
                f"Invalid decision {decision}; expected one of ['CONFIRMED', 'IGNORED', 'FALSE_POSITIVE']"
            )

        cur_frame_idx = int(self.current_frame["frame_index"])
        cur_time = self.current_time
        review_key = (
            self._active_image_source,
            self._active_model,
            self._rule_threshold_sig(),
            matched.episode_id,
        )
        prev_saved = self._saved_reviews.get(review_key)

        st_before = self._sm.realtime_states.get(matched.seat_id)
        seat_snap_before = st_before.to_dict() if st_before is not None else {}

        # Persist false-positive report BEFORE mutating in-memory ticket/apology state
        if decision == "FALSE_POSITIVE" and self._feedback_store is not None:
            ticket_payload = matched.to_dict()
            ticket_payload["status"] = TicketStatus.FALSE_POSITIVE.value
            ticket_payload["reviewer_decision"] = "FALSE_POSITIVE"
            ticket_payload["reviewer_note"] = clean_note
            ticket_payload["updated_at"] = cur_time.isoformat()
            ticket_payload["closed_at"] = cur_time.isoformat()
            parsed_ev = parse_evidence_ref(matched.evidence_img_ref)
            ev_frame_idx, ev_seat_id = parsed_ev if parsed_ev is not None else (cur_frame_idx, matched.seat_id)
            evidence_bytes: Optional[bytes] = None
            try:
                evidence_bytes = self.crop_seat_evidence_jpg(
                    ev_frame_idx, ev_seat_id, image_source=self._active_image_source
                )
            except (KeyError, FileNotFoundError, RuntimeError):
                evidence_bytes = None
            self._feedback_store.record_false_positive(
                ticket=ticket_payload,
                reject_reason=clean_note,
                active_model=self._active_model,
                image_source=self._active_image_source,
                rule_thresholds=self.serialize_rule_thresholds(self._rule_config),
                replay_timestamp=self.current_frame["timestamp"],
                frame_index=cur_frame_idx,
                seat_snapshot=seat_snap_before,
                evidence_image_bytes=evidence_bytes,
                attachments=attachments,
                trust_level=trust_level,
            )
        elif (
            decision != "FALSE_POSITIVE"
            and prev_saved is not None
            and prev_saved[0] == "FALSE_POSITIVE"
            and self._feedback_store is not None
        ):
            self._feedback_store.delete_for_ticket(
                episode_id=matched.episode_id,
                active_model=self._active_model,
                image_source=self._active_image_source,
                rule_thresholds=self.serialize_rule_thresholds(self._rule_config),
            )

        tk = self._sm.review_ticket(ticket_id, decision, clean_note, reviewed_at=cur_time)
        self._saved_reviews[review_key] = (
            decision,
            clean_note,
            cur_frame_idx,
            cur_time,
        )
        hist = self._seat_history.get(tk.seat_id)
        if hist and hist[-1].frame_index == cur_frame_idx:
            st_after = self._sm.realtime_states.get(tk.seat_id)
            if st_after is not None:
                hist[-1].anomaly_code = st_after.anomaly_code.value
        return tk

    def revoke_ticket_review(
        self,
        ticket_id: str,
        expected_episode_id: Optional[str] = None,
    ) -> tuple[VerifyTicket | StudentReportTicket, int]:
        student_tk = next((t for t in self._student_reports if t.ticket_id == ticket_id), None)
        if student_tk is not None:
            if expected_episode_id is not None and student_tk.episode_id != expected_episode_id:
                raise ValueError(
                    f"Ticket {ticket_id} episode mismatch (stale ticket after replay/rule update)"
                )
            if student_tk.status not in (TicketStatus.CONFIRMED, TicketStatus.IGNORED):
                raise ValueError(
                    f"Ticket {ticket_id} with status {student_tk.status.value} cannot be revoked"
                )
            student_tk.status = TicketStatus.PENDING_VERIFY
            student_tk.reviewer_decision = None
            student_tk.reviewer_note = ""
            student_tk.closed_at = None
            student_tk.updated_at = self.current_time
            return student_tk, 0

        matched = next((t for t in self._sm.tickets if t.ticket_id == ticket_id), None)
        if matched is None:
            raise KeyError(f"Unknown ticket_id: {ticket_id}")
        if expected_episode_id is not None and matched.episode_id != expected_episode_id:
            raise ValueError(
                f"Ticket {ticket_id} episode mismatch (stale ticket after replay/rule update)"
            )
        was_false_positive = matched.status == TicketStatus.FALSE_POSITIVE
        sid = matched.seat_id
        prof = self._seat_profiles[sid]
        cov = VisionCoverage(prof["vision_coverage"])
        roi_spec = self._roi_seats.get(sid)
        allow_absence_alert = bool(
            roi_spec and cov in (VisionCoverage.FULL, VisionCoverage.PARTIAL)
        )
        cur_frame_idx = int(self.current_frame["frame_index"])
        cur_time = self.current_time
        booking = self._last_bookings.get(sid) or self._booking_adapter.get_all_booking_states(cur_time)[sid]
        debounced = self._last_debounced.get(sid)

        review_key = (
            self._active_image_source,
            self._active_model,
            self._rule_threshold_sig(),
            matched.episode_id,
        )
        prev_saved = self._saved_reviews.get(review_key)
        reviewed_fidx = prev_saved[2] if prev_saved is not None else matched.frame_index
        in_between_reason = self._check_resolved_between_frames(matched, reviewed_fidx, cur_frame_idx)

        tk = self._sm.revoke_ticket_review(
            ticket_id,
            at=cur_time,
            frame_index=cur_frame_idx,
            coverage=cov,
            booking=booking,
            vision=debounced,
            allow_absence_alert=allow_absence_alert,
            resolved_in_between_reason=in_between_reason,
        )
        self._saved_reviews.pop(review_key, None)
        deleted_reports = 0
        if was_false_positive and self._feedback_store is not None:
            deleted_reports = self._feedback_store.delete_for_ticket(
                episode_id=tk.episode_id,
                active_model=self._active_model,
                image_source=self._active_image_source,
                rule_thresholds=self.serialize_rule_thresholds(self._rule_config),
            )
        hist = self._seat_history.get(sid)
        if hist and hist[-1].frame_index == cur_frame_idx:
            st_after = self._sm.realtime_states.get(sid)
            if st_after is not None:
                hist[-1].anomaly_code = st_after.anomaly_code.value
        return tk, deleted_reports

    def get_seat_history(self, seat_id: str, window_min: int = 120) -> list[dict[str, Any]]:
        entries = self._seat_history.get(seat_id, [])
        if not entries:
            return []
        cutoff = self.current_time.timestamp() - window_min * 60
        out = []
        for e in entries:
            if datetime.fromisoformat(e.timestamp).timestamp() >= cutoff:
                out.append(
                    {
                        "frame_index": e.frame_index,
                        "timestamp": e.timestamp,
                        "vision_state": e.vision_state,
                        "booking_status": e.booking_status,
                        "anomaly_code": e.anomaly_code,
                        "confidence": e.confidence,
                        "user_hash": e.user_hash,
                        "reservation_token": e.reservation_token,
                    }
                )
        return out

    def get_frame_image_path(
        self, frame_index: int, image_source: Optional[str] = None
    ) -> Path:
        src = image_source or self._active_image_source
        if src not in self._vision_sources:
            raise KeyError(f"Unsupported image_source: {src}")
        src_models = self._vision_sources[src]
        model_key = self._active_model if self._active_model in src_models else next(iter(src_models))
        frames = src_models[model_key]["frames"]
        if frame_index < 1 or frame_index > len(frames):
            raise KeyError(f"Frame index out of range: {frame_index}")
        cf = Path(frames[frame_index - 1]["clean_file"])
        return cf if cf.is_absolute() else (self._repo_root / cf)

    def crop_seat_evidence_jpg(
        self, frame_index: int, seat_id: str, image_source: Optional[str] = None
    ) -> bytes:
        """Crop unmasked single-seat evidence image around ROI polygon (no blur).

        Strictly rejects out-of-range frame indices or non-monitored seat IDs so
        full-room surveillance images are never exposed as seat evidence.
        """
        spec = self._roi_seats.get(seat_id)
        if spec is None:
            raise KeyError(f"Seat has no monitored camera ROI: {seat_id}")

        img_path = self.get_frame_image_path(frame_index, image_source=image_source)
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Frame image not found: {img_path}")

        h, w = img.shape[:2]
        person_polys = spec.get("person_polys") or [spec["seat_poly"]]
        desk_polys = spec.get("desk_polys") or ([spec["desk_poly"]] if spec.get("desk_poly") else [])
        pts_list = [pt for poly in (person_polys + desk_polys) for pt in poly]
        pts = np.array(pts_list, dtype=np.int32)
        x1 = max(0, int(pts[:, 0].min()) - 28)
        y1 = max(0, int(pts[:, 1].min()) - 28)
        x2 = min(w, int(pts[:, 0].max()) + 28)
        y2 = min(h, int(pts[:, 1].max()) + 28)
        crop = img[y1:y2, x1:x2].copy()
        for pp in person_polys:
            local_p = np.array(pp, dtype=np.int32)
            local_p[:, 0] -= x1
            local_p[:, 1] -= y1
            cv2.polylines(crop, [local_p], True, (60, 220, 90), 2)
        for dp in desk_polys:
            local_d = np.array(dp, dtype=np.int32)
            local_d[:, 0] -= x1
            local_d[:, 1] -= y1
            cv2.polylines(crop, [local_d], True, (0, 215, 255), 2)

        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("Failed to encode evidence crop")
        return buf.tobytes()

    def get_snapshot(self) -> dict[str, Any]:
        frame = self.current_frame
        states = self._sm.realtime_states
        seats_list = []
        booking_counts = {"FREE": 0, "RESERVED_UNCHECKED": 0, "CHECKED_IN": 0, "TEMP_LEAVE": 0}
        vision_counts = {"0": 0, "1": 0, "2": 0, "-1": 0}
        anomaly_counts: dict[str, int] = {}

        frame_gt_map = self._seat_gt_frames.get(str(frame["frame_index"])) or {}

        for sid in self._seat_ids:
            st = states[sid]
            prof = self._seat_profiles[sid]
            booking_counts[st.booking_status.value] = booking_counts.get(st.booking_status.value, 0) + 1
            if st.vision_state is not None:
                vision_counts[str(st.vision_state.value)] = vision_counts.get(str(st.vision_state.value), 0) + 1
            if st.anomaly_code.value != 0:
                k = str(st.anomaly_code.value)
                anomaly_counts[k] = anomaly_counts.get(k, 0) + 1

            merged = st.to_dict()
            gt_val = frame_gt_map.get(sid)
            merged["ground_truth_state"] = gt_val
            if gt_val is None:
                merged["vision_gt_match"] = None
            else:
                merged["vision_gt_match"] = bool(
                    st.vision_state is not None and st.vision_state.value == gt_val
                )
            merged["profile"] = {
                "desk_type": prof["desk_type"],
                "sub_zone": prof["sub_zone"],
                "quiet_level": prof["quiet_level"],
                "is_window": prof["is_window"],
                "window_proximity": prof["window_proximity"],
                "window_orientation": prof["window_orientation"],
                "has_power": prof["has_power"],
                "is_aisle": prof["is_aisle"],
                "near_pillar": prof["near_pillar"],
                "layout_pos": prof["layout_pos"],
            }
            seats_list.append(merged)

        tickets = []
        for sr in reversed(self._student_reports):
            tickets.append(sr.to_dict())
        for t in reversed(self._sm.tickets):
            td = t.to_dict()
            ref = td.get("evidence_img_ref")
            if isinstance(ref, str) and ref.startswith("/api/evidence/") and "?source=" not in ref:
                td["evidence_img_ref"] = f"{ref}?source={self._active_image_source}"
            tickets.append(td)
        pending_verify_count = sum(
            1 for t in self._sm.tickets if t.status == TicketStatus.PENDING_VERIFY
        ) + sum(1 for sr in self._student_reports if sr.status == TicketStatus.PENDING_VERIFY)
        in_grace_count = sum(1 for t in self._sm.tickets if t.status == TicketStatus.IN_GRACE)

        model_acc_raw = (self._accuracy_report.get("models") or {}).get(self._active_model)
        frame_acc = None
        if model_acc_raw and str(frame["frame_index"]) in (model_acc_raw.get("per_frame") or {}):
            frame_acc = model_acc_raw["per_frame"][str(frame["frame_index"])]
        model_acc = (
            {k: v for k, v in model_acc_raw.items() if k != "per_frame"}
            if isinstance(model_acc_raw, dict)
            else model_acc_raw
        )

        total_seats = len(self._seat_ids)
        booked_seats = (
            booking_counts["CHECKED_IN"]
            + booking_counts["TEMP_LEAVE"]
            + booking_counts["RESERVED_UNCHECKED"]
        )

        return {
            "active_image_source": self._active_image_source,
            "available_image_sources": self.available_image_sources,
            "image_source_labels": {
                src: IMAGE_SOURCE_LABELS.get(src, src) for src in self.available_image_sources
            },
            "active_model": self._active_model,
            "available_models": self.available_models,
            "model_avg_ms": self._vision_models[self._active_model].get("avg_ms_per_frame"),
            "vision_accuracy": model_acc,
            "current_frame_accuracy": frame_acc,
            "all_models_accuracy": {
                m: {
                    "accuracy": v.get("accuracy"),
                    "val_accuracy": v.get("val_accuracy"),
                    "core_accuracy": v.get("core_accuracy"),
                    "macro_f1": v.get("macro_f1"),
                    "person_recall": v.get("person_recall"),
                    "avg_ms_per_frame": self._vision_models[m].get("avg_ms_per_frame") if m in self._vision_models else None,
                }
                for m, v in (self._accuracy_report.get("models") or {}).items()
            },
            "pos": self._current_pos,
            "total_frames": self.total_frames,
            "frame_index": frame["frame_index"],
            "timestamp": frame["timestamp"],
            "image_url": f"/api/frames/{frame['frame_index']}.jpg?source={self._active_image_source}",
            "rule_thresholds": self.serialize_rule_thresholds(self._rule_config),
            "default_rule_thresholds": self.serialize_rule_thresholds(self._default_rule_config),
            "detections": frame["detections"],
            "summary": {
                "total_seats": total_seats,
                "monitored_seats": len(self._roi_seats),
                "booked_seats": booked_seats,
                "booking_counts": booking_counts,
                "vision_counts": vision_counts,
                "anomaly_counts": anomaly_counts,
                "occupancy_rate": round(booked_seats / max(1, total_seats), 6),
                "pending_verify_tickets": pending_verify_count,
                "in_grace_tickets": in_grace_count,
                "total_reminders_sent": len(self._sm.messages),
            },
            "seats": seats_list,
            "tickets": tickets,
            "messages": [m.to_dict() for m in reversed(self._sm.messages)],
        }
