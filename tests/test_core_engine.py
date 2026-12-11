from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from pathlib import Path

from core.config import RuleConfig
from core.debouncer import SeatVisionDebouncer
from core.models import (
    AnomalyCode,
    BookingSnapshot,
    BookingStatus,
    TicketStatus,
    VisionCoverage,
    VisionSample,
    VisionState,
)
from core.replay_engine import LibraryReplayEngine
from core.state_machine import AnomalyStateMachine

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCoreDebouncerAndStateMachine(unittest.TestCase):
    def test_bidirectional_debounce_backtrack_and_merged_unoccupied(self) -> None:
        cfg = RuleConfig.production_1min()
        db = SeatVisionDebouncer(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        # Bootstrap OCCUPIED at 10:00
        s0 = db.update(VisionSample("S1", t0, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        self.assertEqual(s0.vision_state, VisionState.OCCUPIED)
        self.assertIsNone(s0.unoccupied_since)

        # Single transient EMPTY at 10:05 -> must stay OCCUPIED
        s1 = db.update(VisionSample("S1", t0 + timedelta(minutes=5), VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        self.assertEqual(s1.vision_state, VisionState.OCCUPIED)

        # Second consecutive EMPTY at 10:10 -> switches to EMPTY and backtracks since to 10:05!
        s2 = db.update(VisionSample("S1", t0 + timedelta(minutes=10), VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        self.assertEqual(s2.vision_state, VisionState.EMPTY)
        self.assertEqual(s2.vision_state_since, t0 + timedelta(minutes=5))
        self.assertEqual(s2.unoccupied_since, t0 + timedelta(minutes=5))

        # Single passerby OCCUPIED at 10:15 -> must NOT reset EMPTY timer!
        s3 = db.update(VisionSample("S1", t0 + timedelta(minutes=15), VisionState.OCCUPIED, 0.8), VisionCoverage.FULL)
        self.assertEqual(s3.vision_state, VisionState.EMPTY)
        self.assertEqual(s3.unoccupied_since, t0 + timedelta(minutes=5))

        # Switches 0 -> 2 (ITEMS_ONLY) at 10:20, 10:25 -> merged unoccupied_since MUST STAY 10:05!
        db.update(VisionSample("S1", t0 + timedelta(minutes=20), VisionState.ITEMS_ONLY, 0.85), VisionCoverage.FULL)
        s5 = db.update(VisionSample("S1", t0 + timedelta(minutes=25), VisionState.ITEMS_ONLY, 0.85), VisionCoverage.FULL)
        self.assertEqual(s5.vision_state, VisionState.ITEMS_ONLY)
        self.assertEqual(s5.unoccupied_since, t0 + timedelta(minutes=5))

    def test_intersection_duration_prevents_immediate_false_alarm_on_checkin(self) -> None:
        """Seat empty for 60 min before check-in at 10:00 must NOT alarm at 10:05."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)

        t_empty = datetime(2026, 10, 29, 9, 0, 0)
        v0 = db.update(VisionSample("S1", t_empty, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S1",
            at=t_empty,
            frame_index=1,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t_empty, BookingStatus.FREE),
            vision=v0,
        )

        # User checks in at 10:00, still empty at 10:05 (only 5 min since check-in, NOT 65 min!)
        t_ci = datetime(2026, 10, 29, 10, 0, 0)
        t_check = datetime(2026, 10, 29, 10, 5, 0)
        v1 = db.update(VisionSample("S1", t_check, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        st = sm.step_seat(
            seat_id="S1",
            at=t_check,
            frame_index=13,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t_check, BookingStatus.CHECKED_IN, t_ci, "R1", "U1"),
            vision=v1,
        )
        self.assertEqual(st.anomaly_code, AnomalyCode.NORMAL)
        self.assertEqual(len(sm.messages), 0)

        # At 10:44:50 (44m50s, within 15s tolerance of 45m) -> triggers Anomaly 3 + 1 reminder + IN_GRACE
        t_45 = datetime(2026, 10, 29, 10, 44, 50)
        v2 = db.update(VisionSample("S1", t_45, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        st2 = sm.step_seat(
            seat_id="S1",
            at=t_45,
            frame_index=21,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t_45, BookingStatus.CHECKED_IN, t_ci, "R1", "U1"),
            vision=v2,
        )
        self.assertEqual(st2.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)
        self.assertEqual(len(sm.messages), 1)
        self.assertEqual(sm.tickets[0].status, TicketStatus.IN_GRACE)

        # At 10:55 (grace 10 min passed, still empty) -> escalates to PENDING_VERIFY without 2nd reminder
        t_55 = datetime(2026, 10, 29, 10, 55, 0)
        v3 = db.update(VisionSample("S1", t_55, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S1",
            at=t_55,
            frame_index=23,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t_55, BookingStatus.CHECKED_IN, t_ci, "R1", "U1"),
            vision=v3,
        )
        self.assertEqual(len(sm.messages), 1)  # Strict single-reminder idempotency!
        self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)

        # Librarian final review -> CONFIRMED
        reviewed = sm.review_ticket(sm.tickets[0].ticket_id, "CONFIRMED", "现场核验确为空座")
        self.assertEqual(reviewed.status, TicketStatus.CONFIRMED)

    def test_partial_seat_policy_and_degraded_anomaly3(self) -> None:
        """PARTIAL seats never emit ITEMS_ONLY(2) or trigger Anomaly 2/4/5, and degrade Anomaly 3 copy."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)

        t0 = datetime(2026, 10, 29, 10, 0, 0)
        # Raw ITEMS_ONLY on PARTIAL must map to EMPTY(0)
        v0 = db.update(VisionSample("P1", t0, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.PARTIAL)
        self.assertEqual(v0.vision_state, VisionState.EMPTY)
        sm.step_seat(
            seat_id="P1",
            at=t0,
            frame_index=1,
            coverage=VisionCoverage.PARTIAL,
            booking=BookingSnapshot("P1", t0, BookingStatus.CHECKED_IN, t0, "RP1", "UP1"),
            vision=v0,
        )

        t1 = t0 + timedelta(minutes=45)
        v1 = db.update(VisionSample("P1", t1, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.PARTIAL)
        st = sm.step_seat(
            seat_id="P1",
            at=t1,
            frame_index=10,
            coverage=VisionCoverage.PARTIAL,
            booking=BookingSnapshot("P1", t1, BookingStatus.CHECKED_IN, t0, "RP1", "UP1"),
            vision=v1,
        )
        self.assertEqual(st.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)
        self.assertTrue(sm.tickets[0].is_partial_degraded)
        self.assertIn("高隔板遮挡", sm.tickets[0].anomaly_title)

    def test_anomaly5_release_new_reader_and_cooldown_prevents_dup_anomaly2(self) -> None:
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)

        t0 = datetime(2026, 10, 29, 11, 20, 0)
        v0 = db.update(VisionSample("LC2-E-097", t0, VisionState.ITEMS_ONLY, 0.85), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="LC2-E-097",
            at=t0,
            frame_index=40,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("LC2-E-097", t0, BookingStatus.CHECKED_IN, t0 - timedelta(minutes=30), "R_OLD", "U_OLD"),
            vision=v0,
        )

        # At 11:25: original booking released and new reader booked, items still present -> Anomaly 5!
        t1 = datetime(2026, 10, 29, 11, 25, 0)
        v1 = db.update(VisionSample("LC2-E-097", t1, VisionState.ITEMS_ONLY, 0.88), VisionCoverage.FULL)
        st1 = sm.step_seat(
            seat_id="LC2-E-097",
            at=t1,
            frame_index=41,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("LC2-E-097", t1, BookingStatus.RESERVED_UNCHECKED, t1, "R_NEW", "U_NEW", t1),
            vision=v1,
        )
        self.assertEqual(st1.anomaly_code, AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE)
        self.assertEqual(len(sm.messages), 2)  # 1 to ORIGINAL_READER + 1 to NEW_READER
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(sm.tickets[0].priority, "HIGH")

        # 20 min later (within 30-min cooldown) seat FREE & still items -> must NOT duplicate Anomaly 2
        t2 = datetime(2026, 10, 29, 11, 45, 0)
        v2 = db.update(VisionSample("LC2-E-097", t2, VisionState.ITEMS_ONLY, 0.88), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="LC2-E-097",
            at=t2,
            frame_index=45,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("LC2-E-097", t2, BookingStatus.FREE, t1),
            vision=v2,
        )
        self.assertEqual(len(sm.tickets), 1)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11s.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_c200_full_day_replay_and_model_switch(self) -> None:
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        self.assertEqual(engine.total_frames, 175)
        for m in ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"):
            self.assertIn(m, engine.available_models)

        snap_end = engine.jump_to(174)
        self.assertEqual(snap_end["frame_index"], 175)
        self.assertEqual(snap_end["summary"]["total_seats"], 108)
        self.assertEqual(snap_end["summary"]["monitored_seats"], 103)
        bc = snap_end["summary"]["booking_counts"]
        self.assertEqual(bc["FREE"] + bc["RESERVED_UNCHECKED"] + bc["CHECKED_IN"] + bc["TEMP_LEAVE"], 108)
        self.assertGreater(snap_end["summary"]["total_reminders_sent"], 0)
        self.assertGreater(len(snap_end["tickets"]), 0)

        # Switch across models at same frame cleanly
        snap_n = engine.switch_model("yolo11n")
        self.assertEqual(snap_n["active_model"], "yolo11n")
        self.assertEqual(snap_n["frame_index"], 175)
        snap_m = engine.switch_model("yolo11m")
        self.assertEqual(snap_m["active_model"], "yolo11m")

        # Verify on-demand single-seat unmasked evidence JPEG crop works (incl. newly expanded 101/102)
        jpg_bytes = engine.crop_seat_evidence_jpg(41, "LC2-E-097")
        self.assertTrue(jpg_bytes.startswith(b"\xff\xd8"))
        jpg_101 = engine.crop_seat_evidence_jpg(41, "LC2-E-101")
        self.assertTrue(jpg_101.startswith(b"\xff\xd8"))
        # Out-of-ROI blind / no-camera seats must raise KeyError (never expose full-room frame)
        with self.assertRaises(KeyError):
            engine.crop_seat_evidence_jpg(41, "LC2-E-001")
        with self.assertRaises(KeyError):
            engine.crop_seat_evidence_jpg(41, "LC2-E-005")
        with self.assertRaises(KeyError):
            engine.crop_seat_evidence_jpg(41, "LC2-E-103")

    def test_far_field_absence_alert_gating_prevents_false_code3(self) -> None:
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)
        v0 = db.update(VisionSample("FAR1", t0, VisionState.EMPTY, 1.0), VisionCoverage.PARTIAL)
        sm.step_seat(
            seat_id="FAR1", at=t0, frame_index=1, coverage=VisionCoverage.PARTIAL,
            booking=BookingSnapshot("FAR1", t0, BookingStatus.CHECKED_IN, t0, "R1", "U1"),
            vision=v0, allow_absence_alert=False,
        )
        t50 = t0 + timedelta(minutes=50)
        v1 = db.update(VisionSample("FAR1", t50, VisionState.EMPTY, 1.0), VisionCoverage.PARTIAL)
        st = sm.step_seat(
            seat_id="FAR1", at=t50, frame_index=11, coverage=VisionCoverage.PARTIAL,
            booking=BookingSnapshot("FAR1", t50, BookingStatus.CHECKED_IN, t0, "R1", "U1"),
            vision=v1, allow_absence_alert=False,
        )
        self.assertEqual(st.anomaly_code, AnomalyCode.NORMAL)
        self.assertEqual(len(sm.tickets), 0)

    def test_c200_5min_realtime_no_debounce_and_live_ticket_updates(self) -> None:
        """5-min C200 config updates immediately (debounce=1) and live-updates/auto-resolves active tickets."""
        cfg = RuleConfig.c200_5min_replay()
        self.assertEqual(cfg.debounce_window_frames, 1)
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        # Single frame transition 1 -> 0 takes effect immediately (no 5-10 min debounce lag)
        v0 = db.update(VisionSample("S1", t0, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        self.assertEqual(v0.vision_state, VisionState.OCCUPIED)
        v1 = db.update(VisionSample("S1", t0 + timedelta(minutes=5), VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        self.assertEqual(v1.vision_state, VisionState.EMPTY)

        # Build up to IN_GRACE at +50m, verify duration grows at +55m & +60m (no freeze at 45m)
        b_ci = lambda at: BookingSnapshot("S1", at, BookingStatus.CHECKED_IN, t0, "R1", "U1")
        sm.step_seat(seat_id="S1", at=t0 + timedelta(minutes=5), frame_index=2, coverage=VisionCoverage.FULL, booking=b_ci(t0 + timedelta(minutes=5)), vision=v1)
        for m, fidx in ((50, 11), (55, 12), (60, 13), (65, 14)):
            tm = t0 + timedelta(minutes=m)
            vm = db.update(VisionSample("S1", tm, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
            sm.step_seat(seat_id="S1", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL, booking=b_ci(tm), vision=vm)
            if m == 55:
                self.assertEqual(sm.tickets[0].status, TicketStatus.IN_GRACE)
                self.assertAlmostEqual(sm.tickets[0].duration_min, 50.0, delta=0.5)
            elif m == 60:
                self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)
                self.assertAlmostEqual(sm.tickets[0].duration_min, 55.0, delta=0.5)
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)
        self.assertEqual(sm.tickets[0].frame_index, 14)
        self.assertEqual(sm.tickets[0].evidence_img_ref, "/api/evidence/14/S1.jpg")

        # Low-conf 0.20 noise flicker must NOT prematurely auto-resolve active absence ticket,
        # and resumed EMPTY after flicker must keep live-refreshing the same ticket (no freeze/dup)!
        t67 = t0 + timedelta(minutes=67)
        v_noise = db.update(VisionSample("S1", t67, VisionState.OCCUPIED, 0.20), VisionCoverage.FULL)
        st_noise = sm.step_seat(seat_id="S1", at=t67, frame_index=15, coverage=VisionCoverage.FULL, booking=b_ci(t67), vision=v_noise)
        self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)
        self.assertEqual(st_noise.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)

        t69 = t0 + timedelta(minutes=69)
        v_resume = db.update(VisionSample("S1", t69, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        st_resume = sm.step_seat(seat_id="S1", at=t69, frame_index=16, coverage=VisionCoverage.FULL, booking=b_ci(t69), vision=v_resume)
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)
        self.assertEqual(sm.tickets[0].frame_index, 16)
        self.assertEqual(st_resume.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)
        self.assertAlmostEqual(sm.tickets[0].duration_min, 64.0, delta=0.5)

        # Real reader return (conf 0.92) immediately auto-resolves without waiting for a 2nd frame!
        t70 = t0 + timedelta(minutes=70)
        v_ret = db.update(VisionSample("S1", t70, VisionState.OCCUPIED, 0.92), VisionCoverage.FULL)
        self.assertEqual(v_ret.vision_state, VisionState.OCCUPIED)
        sm.step_seat(seat_id="S1", at=t70, frame_index=17, coverage=VisionCoverage.FULL, booking=b_ci(t70), vision=v_ret)
        self.assertEqual(sm.tickets[0].status, TicketStatus.AUTO_RESOLVED)

        # Reviewing an already AUTO_RESOLVED ticket must raise ValueError (mapped to HTTP 409)
        with self.assertRaises(ValueError):
            sm.review_ticket(sm.tickets[0].ticket_id, "CONFIRMED", "重复核验应被拒绝")

    def test_reviewed_ticket_does_not_respawn_on_next_frame(self) -> None:
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        v0 = db.update(VisionSample("S1", t0, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
        sm.step_seat(seat_id="S1", at=t0, frame_index=1, coverage=VisionCoverage.FULL, booking=BookingSnapshot("S1", t0, BookingStatus.FREE), vision=v0)

        t1 = t0 + timedelta(minutes=15)
        v1 = db.update(VisionSample("S1", t1, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
        sm.step_seat(seat_id="S1", at=t1, frame_index=4, coverage=VisionCoverage.FULL, booking=BookingSnapshot("S1", t1, BookingStatus.FREE), vision=v1)
        self.assertEqual(len(sm.tickets), 1)

        sm.review_ticket(sm.tickets[0].ticket_id, "CONFIRMED", "已现场确认")
        # Next frame: same items still there -> must NOT respawn a duplicate ticket!
        t2 = t1 + timedelta(minutes=5)
        v2 = db.update(VisionSample("S1", t2, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
        sm.step_seat(seat_id="S1", at=t2, frame_index=5, coverage=VisionCoverage.FULL, booking=BookingSnapshot("S1", t2, BookingStatus.FREE), vision=v2)
        self.assertEqual(len(sm.tickets), 1)

    def test_anomaly3_to_4_toggle_does_not_duplicate_or_orphan_ticket(self) -> None:
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)
        b_ci = lambda at: BookingSnapshot("S1", at, BookingStatus.CHECKED_IN, t0, "R1", "U1")

        v0 = db.update(VisionSample("S1", t0, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.step_seat(seat_id="S1", at=t0, frame_index=1, coverage=VisionCoverage.FULL, booking=b_ci(t0), vision=v0)

        # 45 min EMPTY -> Anomaly 3 IN_GRACE, 1 reminder
        t45 = t0 + timedelta(minutes=45)
        v1 = db.update(VisionSample("S1", t45, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.step_seat(seat_id="S1", at=t45, frame_index=10, coverage=VisionCoverage.FULL, booking=b_ci(t45), vision=v1)
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(len(sm.messages), 1)

        # Escalates to PENDING_VERIFY at +10min, then desktop toggles 0 -> 2 (ITEMS_ONLY)
        for m in (55, 60, 65):
            tm = t0 + timedelta(minutes=m)
            vm = db.update(VisionSample("S1", tm, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
            sm.step_seat(seat_id="S1", at=tm, frame_index=10 + m // 5, coverage=VisionCoverage.FULL, booking=b_ci(tm), vision=vm)

        # Must still be 1 ticket and 1 reminder (no duplicate Anomaly 4, no orphan!)
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(len(sm.messages), 1)
        self.assertEqual(sm.tickets[0].status, TicketStatus.PENDING_VERIFY)

    def test_anomaly5_next_frame_does_not_spawn_dup_squatter_ticket(self) -> None:
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 11, 20, 0)

        v0 = db.update(VisionSample("S1", t0, VisionState.ITEMS_ONLY, 0.85), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S1", at=t0, frame_index=40, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t0, BookingStatus.CHECKED_IN, t0 - timedelta(minutes=30), "R_OLD", "U_OLD"),
            vision=v0,
        )
        t1 = t0 + timedelta(minutes=5)
        v1 = db.update(VisionSample("S1", t1, VisionState.ITEMS_ONLY, 0.88), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S1", at=t1, frame_index=41, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t1, BookingStatus.RESERVED_UNCHECKED, t1, "R_NEW", "U_NEW", t1),
            vision=v1,
        )
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(sm.tickets[0].anomaly_code, AnomalyCode.LEFT_WITHOUT_TEMP_LEAVE)

        # Frame N+1: new reader still RESERVED_UNCHECKED, items still on desk -> must NOT add squatter ticket
        t2 = t1 + timedelta(minutes=5)
        v2 = db.update(VisionSample("S1", t2, VisionState.ITEMS_ONLY, 0.88), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S1", at=t2, frame_index=42, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S1", t2, BookingStatus.RESERVED_UNCHECKED, t1, "R_NEW", "U_NEW", t1),
            vision=v2,
        )
        self.assertEqual(len(sm.tickets), 1)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11s.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_jump_back_preserves_causal_review_and_ticket_ids(self) -> None:
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        review_pos = -1
        target = None
        snap_at = None
        for pos in range(engine.total_frames):
            snap = engine.jump_to(pos)
            pending = [t for t in snap["tickets"] if t["status"] == "PENDING_VERIFY"]
            if pending:
                review_pos = pos
                target = pending[0]
                snap_at = snap
                break
        self.assertIsNotNone(target, "Expected at least one PENDING_VERIFY ticket across full day")
        assert target is not None and snap_at is not None
        count_before = len(snap_at["tickets"])

        engine.review_ticket(target["ticket_id"], "CONFIRMED", "现场确认")
        # Jump backwards before review frame -> must NOT prematurely apply review
        snap_prev = engine.jump_to(max(0, review_pos - 1))
        for tk in snap_prev["tickets"]:
            if tk["episode_id"] == target["episode_id"]:
                self.assertNotEqual(tk["status"], "CONFIRMED")

        # Jump back to review frame -> review re-applied cleanly, exact same ticket count & ID
        snap_again = engine.jump_to(review_pos)
        self.assertEqual(len(snap_again["tickets"]), count_before)
        matched = [t for t in snap_again["tickets"] if t["episode_id"] == target["episode_id"]]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["status"], "CONFIRMED")
        self.assertEqual(matched[0]["ticket_id"], target["ticket_id"])

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_full_day_replay_zero_orphaned_active_tickets_invariant(self) -> None:
        """Across all 5 models & 175 frames, every open ticket matches active_ticket_id & anomaly_code."""
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        for m in engine.available_models:
            engine.switch_model(m)
            for pos in range(engine.total_frames):
                snap = engine.jump_to(pos)
                seat_by_id = {s["seat_id"]: s for s in snap["seats"]}
                open_by_seat: dict[str, list[dict]] = {}
                for tk in snap["tickets"]:
                    if tk["status"] in ("IN_GRACE", "PENDING_VERIFY", "PENDING_REMINDER"):
                        open_by_seat.setdefault(tk["seat_id"], []).append(tk)
                for sid, tks in open_by_seat.items():
                    self.assertEqual(len(tks), 1, f"{m} pos={pos} {sid} multiple open tickets")
                    self.assertEqual(
                        seat_by_id[sid]["active_ticket_id"],
                        tks[0]["ticket_id"],
                        f"{m} pos={pos} {sid} orphaned open ticket",
                    )
                    self.assertEqual(
                        seat_by_id[sid]["anomaly_code"],
                        tks[0]["anomaly_code"],
                        f"{m} pos={pos} {sid} anomaly_code mismatch with open ticket {tks[0]['ticket_id']}",
                    )

    def test_unreserved_duration_intersects_free_since_and_syncs_summary(self) -> None:
        """Anomaly 1/2/EP1C must NOT count prior CHECKED_IN/TEMP_LEAVE time, and live summaries must sync."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)

        # Case 1: Legitimate TEMP_LEAVE with items for 40 min -> released to FREE at 13:55
        # At 14:00 (only 5 min unreserved!), must NOT trigger Anomaly 2 with 45 min!
        t0 = datetime(2026, 10, 29, 13, 15, 0)
        v0 = db.update(VisionSample("S93", t0, VisionState.ITEMS_ONLY, 0.65), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S93", at=t0, frame_index=62, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S93", t0, BookingStatus.TEMP_LEAVE, t0, "R93", "U93"),
            vision=v0,
        )
        t_rel = datetime(2026, 10, 29, 13, 55, 0)
        t_5m = datetime(2026, 10, 29, 14, 0, 0)
        v1 = db.update(VisionSample("S93", t_5m, VisionState.ITEMS_ONLY, 0.65), VisionCoverage.FULL)
        st1 = sm.step_seat(
            seat_id="S93", at=t_5m, frame_index=71, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S93", t_5m, BookingStatus.FREE, t_rel),
            vision=v1,
        )
        self.assertEqual(st1.anomaly_code, AnomalyCode.NORMAL)
        self.assertEqual(len(sm.tickets), 0)

        # Case 2: True unreserved items starting at 12:30 -> triggers at 12:45 (15m),
        # and at 13:10 both duration_min (40m) and summary ("约 40 分钟") must stay in sync.
        t_u0 = datetime(2026, 10, 29, 12, 30, 0)
        v_u0 = db.update(VisionSample("S95", t_u0, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S95", at=t_u0, frame_index=54, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S95", t_u0, BookingStatus.FREE, datetime(2026, 10, 29, 12, 0, 0)),
            vision=v_u0,
        )
        t_u15 = datetime(2026, 10, 29, 12, 45, 0)
        v_u15 = db.update(VisionSample("S95", t_u15, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S95", at=t_u15, frame_index=57, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S95", t_u15, BookingStatus.FREE, datetime(2026, 10, 29, 12, 0, 0)),
            vision=v_u15,
        )
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(sm.tickets[0].anomaly_started_at, t_u0)
        self.assertIn("15 分钟", sm.tickets[0].summary)

        t_u40 = datetime(2026, 10, 29, 13, 10, 0)
        v_u40 = db.update(VisionSample("S95", t_u40, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S95", at=t_u40, frame_index=62, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S95", t_u40, BookingStatus.FREE, datetime(2026, 10, 29, 12, 0, 0)),
            vision=v_u40,
        )
        self.assertAlmostEqual(sm.tickets[0].duration_min, 40.0, delta=0.1)
        self.assertIn("40 分钟", sm.tickets[0].summary)

        # Case 3: CHECKED_IN person until 12:35 -> FREE -> new booking at 12:58:
        # EP1C duration must start from 12:35 (25m), NOT from 11:45 (75m)!
        t_c0 = datetime(2026, 10, 29, 11, 45, 0)
        v_c0 = db.update(VisionSample("S107", t_c0, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S107", at=t_c0, frame_index=45, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S107", t_c0, BookingStatus.CHECKED_IN, t_c0, "R_OLD", "U_OLD"),
            vision=v_c0,
        )
        t_c_rel = datetime(2026, 10, 29, 12, 35, 0)
        t_c_free = datetime(2026, 10, 29, 12, 38, 0)
        v_c1 = db.update(VisionSample("S107", t_c_free, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        st_free = sm.step_seat(
            seat_id="S107", at=t_c_free, frame_index=55, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S107", t_c_free, BookingStatus.FREE, t_c_rel),
            vision=v_c1,
        )
        self.assertEqual(st_free.anomaly_code, AnomalyCode.NORMAL)  # Only 3 min since FREE

        t_c_new = datetime(2026, 10, 29, 13, 0, 0)
        v_c2 = db.update(VisionSample("S107", t_c_new, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S107", at=t_c_new, frame_index=60, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot(
                "S107", t_c_new, BookingStatus.RESERVED_UNCHECKED,
                datetime(2026, 10, 29, 12, 59, 0), "R_NEW", "U_NEW",
                datetime(2026, 10, 29, 12, 58, 0),
            ),
            vision=v_c2,
        )
        ep1c = [t for t in sm.tickets if t.seat_id == "S107"][0]
        self.assertEqual(ep1c.anomaly_started_at, t_c_rel)
        self.assertAlmostEqual(ep1c.duration_min, 25.0, delta=0.1)
        self.assertIn("25 分钟", ep1c.summary)

    def test_unchecked_booking_timeout_release_does_not_reset_or_respawn_ep2(self) -> None:
        """RESERVED_UNCHECKED -> FREE timeout must NOT reset unreserved timer or respawn reviewed EP2."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)

        t0 = datetime(2026, 10, 29, 12, 30, 0)
        t_free_orig = datetime(2026, 10, 29, 12, 0, 0)
        for m, fidx in ((0, 54), (15, 57)):
            tm = t0 + timedelta(minutes=m)
            vm = db.update(VisionSample("S95B", tm, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S95B", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S95B", tm, BookingStatus.FREE, t_free_orig),
                vision=vm,
            )
        self.assertEqual(len(sm.tickets), 1)
        # Librarian reviews & ignores the EP2 ticket at 12:45
        sm.review_ticket(sm.tickets[0].ticket_id, "IGNORED", "已核验暂不处置")

        # 13:20~13:50: an unchecked reservation starts and times out back to FREE at 13:50:53
        t_res = datetime(2026, 10, 29, 13, 25, 0)
        v_res = db.update(VisionSample("S95B", t_res, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S95B", at=t_res, frame_index=64, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot(
                "S95B", t_res, BookingStatus.RESERVED_UNCHECKED,
                datetime(2026, 10, 29, 13, 20, 0), "R_UNCHECKED", "U_X",
                datetime(2026, 10, 29, 10, 19, 0),
            ),
            vision=v_res,
        )
        t_timeout = datetime(2026, 10, 29, 13, 50, 53)
        for m, fidx in ((0, 70), (20, 74)):
            tm = datetime(2026, 10, 29, 13, 55, 0) + timedelta(minutes=m)
            vm = db.update(VisionSample("S95B", tm, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S95B", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S95B", tm, BookingStatus.FREE, t_timeout),
                vision=vm,
            )
        # Same continuous item episode -> must NOT respawn a duplicate EP2 ticket!
        self.assertEqual(len(sm.tickets), 1)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11s.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_seat_history_includes_anonymized_reserver_info(self) -> None:
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        engine.jump_to(40)  # 11:22:52 where LC2-E-095 is CHECKED_IN by U_b588761fc3
        hist = engine.get_seat_history("LC2-E-095", window_min=120)
        self.assertTrue(any(h.get("user_hash") == "U_b588761fc3" and h.get("reservation_token") for h in hist))

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_update_rule_thresholds_replays_causally_and_preserves_invariants(self) -> None:
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        snap_def = engine.jump_to(174)
        self.assertEqual(snap_def["rule_thresholds"]["t1_min"], 10)
        self.assertEqual(snap_def["rule_thresholds"]["t2_min"], 15)
        self.assertEqual(snap_def["rule_thresholds"]["t3_min"], 45)
        self.assertEqual(snap_def["rule_thresholds"]["t4_min"], 45)
        self.assertEqual(snap_def["rule_thresholds"]["absence_min"], 45)
        def_ep_ids = [t["episode_id"] for t in snap_def["tickets"]]

        # Review an open ticket under default thresholds if any exists
        open_def = [t for t in snap_def["tickets"] if t["status"] in ("PENDING_VERIFY", "IN_GRACE")]
        reviewed_ep = None
        if open_def:
            reviewed_ep = open_def[0]["episode_id"]
            engine.review_ticket(open_def[0]["ticket_id"], "CONFIRMED", "默认阈值下核验")

        # Tighten thresholds: t1=5, t2=10, absence=20 (T3=T4=20)
        snap_tight = engine.update_rule_thresholds(t1_min=5, t2_min=10, absence_min=20)
        self.assertEqual(snap_tight["pos"], 174)
        self.assertEqual(snap_tight["rule_thresholds"]["t1_min"], 5)
        self.assertEqual(snap_tight["rule_thresholds"]["t2_min"], 10)
        self.assertEqual(snap_tight["rule_thresholds"]["t3_min"], 20)
        self.assertEqual(snap_tight["rule_thresholds"]["t4_min"], 20)
        self.assertEqual(snap_tight["rule_thresholds"]["absence_min"], 20)
        self.assertGreater(len(snap_tight["tickets"]), len(snap_def["tickets"]))

        # Review made under default thresholds must NOT leak into tight thresholds
        if reviewed_ep is not None:
            for tk in snap_tight["tickets"]:
                if tk["episode_id"] == reviewed_ep:
                    self.assertNotEqual(tk["status"], "CONFIRMED")

        # Verify zero-orphan invariant AND count low-priority Anomaly 1 seat-frames under tight t1=5
        tight_a1_frames = 0
        for pos in range(engine.total_frames):
            s = engine.jump_to(pos)
            tight_a1_frames += sum(1 for x in s["seats"] if x["anomaly_code"] == 1)
            seat_by_id = {x["seat_id"]: x for x in s["seats"]}
            open_by_seat: dict[str, list[dict]] = {}
            for tk in s["tickets"]:
                if tk["status"] in ("IN_GRACE", "PENDING_VERIFY", "PENDING_REMINDER"):
                    open_by_seat.setdefault(tk["seat_id"], []).append(tk)
            for sid, tks in open_by_seat.items():
                self.assertEqual(len(tks), 1)
                self.assertEqual(seat_by_id[sid]["active_ticket_id"], tks[0]["ticket_id"])
                self.assertEqual(seat_by_id[sid]["anomaly_code"], tks[0]["anomaly_code"])

        # Loosen thresholds: t1=30, t2=40, absence=90 -> fewer tickets AND fewer Anomaly 1 seat-frames
        snap_loose = engine.update_rule_thresholds(t1_min=30, t2_min=40, absence_min=90)
        self.assertEqual(snap_loose["rule_thresholds"]["t3_min"], 90)
        self.assertEqual(snap_loose["rule_thresholds"]["t4_min"], 90)
        self.assertLess(len(snap_loose["tickets"]), len(snap_tight["tickets"]))
        loose_a1_frames = sum(
            sum(1 for x in engine.jump_to(pos)["seats"] if x["anomaly_code"] == 1)
            for pos in range(engine.total_frames)
        )
        self.assertLess(loose_a1_frames, tight_a1_frames)

        # Restore defaults -> exact episode set restored (and default review preserved)
        snap_restored = engine.update_rule_thresholds(t1_min=10, t2_min=15, absence_min=45)
        self.assertEqual([t["episode_id"] for t in snap_restored["tickets"]], def_ep_ids)
        if reviewed_ep is not None:
            matched = [t for t in snap_restored["tickets"] if t["episode_id"] == reviewed_ep]
            self.assertEqual(matched[0]["status"], "CONFIRMED")

        # Invalid ranges / bools rejected
        for bad_kwargs in (
            {"t1_min": 4, "t2_min": 15, "absence_min": 45},
            {"t1_min": 10, "t2_min": 121, "absence_min": 45},
            {"t1_min": 10, "t2_min": 15, "absence_min": 241},
            {"t1_min": True, "t2_min": 15, "absence_min": 45},
        ):
            with self.assertRaises(ValueError):
                engine.update_rule_thresholds(**bad_kwargs)

    def test_custom_thresholds_exact_synthetic_boundaries_for_t1_t2_and_t3_t4(self) -> None:
        """Deterministic synthetic check that custom t1_min, t2_min, and unified t3=t4 trigger at exact minutes."""
        from dataclasses import replace

        cfg = replace(RuleConfig.production_1min(), t1_min=7, t2_min=12, t3_min=25, t4_min=25, debounce_window_frames=1)
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        # 1) t1_min = 7: FREE + OCCUPIED -> normal at +6m, UNRESERVED_PERSON at +7m
        for m, fidx, exp in ((0, 1, AnomalyCode.NORMAL), (6, 2, AnomalyCode.NORMAL), (7, 3, AnomalyCode.UNRESERVED_PERSON)):
            tm = t0 + timedelta(minutes=m)
            v = db.update(VisionSample("S_T1", tm, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
            st = sm.step_seat(
                seat_id="S_T1", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_T1", tm, BookingStatus.FREE), vision=v,
            )
            self.assertEqual(st.anomaly_code, exp)

        # 2) t2_min = 12: FREE + ITEMS_ONLY -> normal at +11m, UNRESERVED_ITEMS at +12m
        for m, fidx, exp in ((0, 1, AnomalyCode.NORMAL), (11, 2, AnomalyCode.NORMAL), (12, 3, AnomalyCode.UNRESERVED_ITEMS)):
            tm = t0 + timedelta(minutes=m)
            v = db.update(VisionSample("S_T2", tm, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
            st = sm.step_seat(
                seat_id="S_T2", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_T2", tm, BookingStatus.FREE), vision=v,
            )
            self.assertEqual(st.anomaly_code, exp)

        # 3) Unified t3=t4=25: both EMPTY (Anomaly 3) and ITEMS_ONLY (Anomaly 4) trigger at exact +25m
        for sid, vstate, exp_code in (
            ("S_T3", VisionState.EMPTY, AnomalyCode.CHECKED_IN_EMPTY),
            ("S_T4", VisionState.ITEMS_ONLY, AnomalyCode.CHECKED_IN_LONG_LEAVE),
        ):
            for m, fidx, exp in ((0, 1, AnomalyCode.NORMAL), (24, 2, AnomalyCode.NORMAL), (25, 3, exp_code)):
                tm = t0 + timedelta(minutes=m)
                v = db.update(VisionSample(sid, tm, vstate, 0.9), VisionCoverage.FULL)
                st = sm.step_seat(
                    seat_id=sid, at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                    booking=BookingSnapshot(sid, tm, BookingStatus.CHECKED_IN, t0, f"R_{sid}", f"U_{sid}"),
                    vision=v,
                )
                self.assertEqual(st.anomaly_code, exp)

    def test_false_positive_sends_idempotent_apology_only_when_reminded(self) -> None:
        """Req 6: False-positive rejection sends apology mentioning trial/dev stage iff reader was reminded."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        # Case A: EP34 reminded -> IN_GRACE -> PENDING_VERIFY -> FALSE_POSITIVE -> apology sent
        for mins, fidx in ((0, 1), (45, 10), (55, 12)):
            tm = t0 + timedelta(minutes=mins)
            v = db.update(VisionSample("S_AP1", tm, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S_AP1", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_AP1", tm, BookingStatus.CHECKED_IN, t0, "R_AP1", "U_AP1"),
                vision=v,
            )
        tk_ep34 = sm.tickets[0]
        self.assertEqual(tk_ep34.status, TicketStatus.PENDING_VERIFY)
        self.assertEqual(len(sm.messages), 1)
        self.assertEqual(sm.messages[0].message_kind, "REMINDER")

        t_rev = t0 + timedelta(minutes=56)
        sm.review_ticket(tk_ep34.ticket_id, "FALSE_POSITIVE", "读者低头伏案被隔板遮挡", reviewed_at=t_rev)
        apologies = [m for m in sm.messages if m.message_kind == "APOLOGY"]
        self.assertEqual(len(apologies), 1)
        self.assertEqual(apologies[0].recipient_token, "R_AP1")
        self.assertIn("开发和试运营阶段", apologies[0].content)
        self.assertIn("致歉", apologies[0].title)
        self.assertIsNotNone(sm.messages[0].auto_resolved_at)

        # Revoke and re-reject FALSE_POSITIVE -> apology must remain idempotent (still 1)
        v_still = db.update(VisionSample("S_AP1", t_rev, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.revoke_ticket_review(
            tk_ep34.ticket_id,
            at=t_rev,
            frame_index=12,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S_AP1", t_rev, BookingStatus.CHECKED_IN, t0, "R_AP1", "U_AP1"),
            vision=v_still,
        )
        self.assertEqual(tk_ep34.status, TicketStatus.PENDING_VERIFY)
        sm.review_ticket(tk_ep34.ticket_id, "FALSE_POSITIVE", "再次确认误报", reviewed_at=t_rev + timedelta(minutes=1))
        self.assertEqual(len([m for m in sm.messages if m.message_kind == "APOLOGY"]), 1)

        # Case B: EP2 (unreserved items) never reminded a student -> FALSE_POSITIVE sends NO apology
        for mins, fidx in ((0, 1), (15, 4)):
            tm = t0 + timedelta(minutes=mins)
            v = db.update(VisionSample("S_AP2", tm, VisionState.ITEMS_ONLY, 0.8), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S_AP2", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_AP2", tm, BookingStatus.FREE),
                vision=v,
            )
        tk_ep2 = [t for t in sm.tickets if t.seat_id == "S_AP2"][0]
        msg_cnt_before = len(sm.messages)
        sm.review_ticket(tk_ep2.ticket_id, "FALSE_POSITIVE", "桌面固定灯具误检", reviewed_at=t0 + timedelta(minutes=16))
        self.assertEqual(len(sm.messages), msg_cnt_before)

    def test_revoke_ticket_review_evaluates_live_state_active_vs_resolved(self) -> None:
        """Req 5: Revoking CONFIRMED/IGNORED/FALSE_POSITIVE checks live state at revoke time."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)

        # Open an EP34 ticket on S_REV1
        for mins, fidx in ((0, 1), (45, 10), (55, 12)):
            tm = t0 + timedelta(minutes=mins)
            v = db.update(VisionSample("S_REV1", tm, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S_REV1", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_REV1", tm, BookingStatus.CHECKED_IN, t0, "R_REV1", "U_REV1"),
                vision=v,
            )
        tk = sm.tickets[0]
        sm.review_ticket(tk.ticket_id, "CONFIRMED", "已处置", reviewed_at=t0 + timedelta(minutes=55))
        self.assertEqual(tk.status, TicketStatus.CONFIRMED)
        self.assertEqual(sm.realtime_states["S_REV1"].anomaly_code, AnomalyCode.NORMAL)

        # Revoke at +60m while seat is STILL empty -> restored to PENDING_VERIFY with updated duration/frame
        t60 = t0 + timedelta(minutes=60)
        v60 = db.update(VisionSample("S_REV1", t60, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        b60 = BookingSnapshot("S_REV1", t60, BookingStatus.CHECKED_IN, t0, "R_REV1", "U_REV1")
        sm.step_seat(seat_id="S_REV1", at=t60, frame_index=13, coverage=VisionCoverage.FULL, booking=b60, vision=v60)
        rev1 = sm.revoke_ticket_review(
            tk.ticket_id, at=t60, frame_index=13, coverage=VisionCoverage.FULL, booking=b60, vision=v60
        )
        self.assertEqual(rev1.status, TicketStatus.PENDING_VERIFY)
        self.assertEqual(rev1.frame_index, 13)
        self.assertAlmostEqual(rev1.duration_min, 60.0, delta=0.5)
        self.assertEqual(sm.realtime_states["S_REV1"].active_ticket_id, tk.ticket_id)
        self.assertEqual(sm.realtime_states["S_REV1"].anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)

        # Ignore it, then reader returns at +65m -> revoke must transition to AUTO_RESOLVED (not false PENDING_VERIFY)
        sm.review_ticket(tk.ticket_id, "IGNORED", "暂不处理", reviewed_at=t60)
        t65 = t0 + timedelta(minutes=65)
        v65 = db.update(VisionSample("S_REV1", t65, VisionState.OCCUPIED, 0.92), VisionCoverage.FULL)
        b65 = BookingSnapshot("S_REV1", t65, BookingStatus.CHECKED_IN, t0, "R_REV1", "U_REV1")
        sm.step_seat(seat_id="S_REV1", at=t65, frame_index=14, coverage=VisionCoverage.FULL, booking=b65, vision=v65)
        rev2 = sm.revoke_ticket_review(
            tk.ticket_id, at=t65, frame_index=14, coverage=VisionCoverage.FULL, booking=b65, vision=v65
        )
        self.assertEqual(rev2.status, TicketStatus.AUTO_RESOLVED)
        self.assertIsNone(sm.realtime_states["S_REV1"].active_ticket_id)
        self.assertEqual(sm.realtime_states["S_REV1"].anomaly_code, AnomalyCode.NORMAL)

        # AUTO_RESOLVED ticket cannot be revoked
        with self.assertRaises(ValueError):
            sm.revoke_ticket_review(
                tk.ticket_id, at=t65, frame_index=14, coverage=VisionCoverage.FULL, booking=b65, vision=v65
            )

    def test_feedback_store_record_delete_and_resolve(self) -> None:
        """Req 4 & 5: Persistent server false-positive store records, lists, resolves, and deletes on revoke."""
        import tempfile
        from core.feedback_store import FalsePositiveFeedbackStore

        with tempfile.TemporaryDirectory() as td:
            store = FalsePositiveFeedbackStore(Path(td))
            rec = store.record_false_positive(
                ticket={"ticket_id": "TK-0003", "episode_id": "EP2-LC2-E-007-1", "seat_id": "LC2-E-007"},
                reject_reason="007 桌面发光条是固定桌面照灯，不是物品",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T11:53:18",
                frame_index=46,
            )
            self.assertEqual(rec["evolution_status"], "PENDING")
            pending = store.list_reports(status="PENDING")
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["reject_reason"], "007 桌面发光条是固定桌面照灯，不是物品")

            updated = store.update_evolution_status(
                rec["report_id"], "RESOLVED", resolution="已剔除 suitcase 灯条误检类", report_file="evolution_report_20261209.html"
            )
            self.assertEqual(updated["evolution_status"], "RESOLVED")
            self.assertEqual(len(store.list_reports(status="PENDING")), 0)
            self.assertEqual(len(store.list_reports(status="RESOLVED")), 1)

            deleted = store.delete_for_ticket(
                episode_id="EP2-LC2-E-007-1",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
            )
            self.assertEqual(deleted, 1)
            self.assertEqual(len(store.list_reports(status="ALL")), 0)

    def test_feedback_store_evidence_photo_lifecycle_and_evolution_report(self) -> None:
        """Evidence photo snapshot persists with FP record, cleans up on delete, and embeds in HTML + opens Chrome."""
        import tempfile
        from unittest.mock import patch
        from core.evolution_report import EvolutionReportItem, open_html_in_chrome, write_evolution_report
        from core.feedback_store import FalsePositiveFeedbackStore

        fake_jpg_1 = b"\xff\xd8\xff\xe0MOCK_JPEG_BEFORE\xff\xd9"
        fake_jpg_2 = b"\xff\xd8\xff\xe0MOCK_JPEG_AFTER\xff\xd9"
        with tempfile.TemporaryDirectory() as td:
            store_dir = Path(td) / "fp"
            report_dir = Path(td) / "reports"
            store = FalsePositiveFeedbackStore(store_dir)
            rec = store.record_false_positive(
                ticket={"ticket_id": "TK-0001", "episode_id": "EP3-LC2-E-009-1", "seat_id": "LC2-E-009"},
                reject_reason="ROI <偏左> 需要重标",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T09:06:09",
                frame_index=13,
                evidence_image_bytes=fake_jpg_1,
            )
            self.assertTrue(rec["evidence_image_file"].endswith("_evidence.jpg"))
            self.assertEqual(store.read_evidence_image_bytes(rec["report_id"]), fake_jpg_1)
            self.assertEqual(len(list(store_dir.glob("*.jpg"))), 1)

            # Overwriting same (model, thresholds, episode_id) deletes old photo (no orphan .jpg)
            rec2 = store.record_false_positive(
                ticket={"ticket_id": "TK-0001", "episode_id": "EP3-LC2-E-009-1", "seat_id": "LC2-E-009"},
                reject_reason="ROI <偏左> 需要重标（二次提交）",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T09:06:09",
                frame_index=13,
                evidence_image_bytes=fake_jpg_2,
            )
            self.assertEqual(len(list(store_dir.glob("*.jpg"))), 1)
            self.assertEqual(store.read_evidence_image_bytes(rec2["report_id"]), fake_jpg_2)

            from core.evolution_report import EvolutionKpi

            item = EvolutionReportItem(
                ticket_id="TK-0001",
                report_id=rec2["report_id"],
                seat_id="LC2-E-009",
                frame_index=13,
                replay_timestamp="2026-10-29T09:06:09",
                reject_reason=rec2["reject_reason"],
                status="RESOLVED",
                root_cause_and_fix="已右移 ROI 框",
                verification_lines=["vs=1", "ticket=NONE"],
                evidence_image_bytes=fake_jpg_1,
                after_image_bytes=b"\x89PNG\r\n\x1a\nMOCK_PNG",
            )
            item_no_photo = EvolutionReportItem(
                ticket_id="TK-0002",
                report_id="FP-NO-IMG",
                seat_id="LC2-E-010",
                frame_index=14,
                replay_timestamp="2026-10-29T09:11:08",
                reject_reason="无图占位测试",
                status="NEEDS_HUMAN",
                root_cause_and_fix="待人工确认",
            )
            with patch("core.evolution_report.open_html_in_chrome", return_value=True) as mock_open:
                out_html = write_evolution_report(
                    title="自进化测试报告",
                    items=[item, item_no_photo],
                    kpis=[EvolutionKpi("unsafe", "1", color="red;background:url(x)")],
                    report_dir=report_dir,
                    auto_open=True,
                )
                mock_open.assert_called_once_with(out_html, browser="Google Chrome")

            with patch("core.evolution_report.open_html_in_chrome", return_value=True) as mock_no_open:
                write_evolution_report(
                    title="不自动打开测试",
                    items=[item_no_photo],
                    report_dir=report_dir,
                    output_path=report_dir / "no_open.html",
                    auto_open=False,
                )
                mock_no_open.assert_not_called()

            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("data:image/jpeg;base64,", html_text)
            self.assertIn("data:image/png;base64,", html_text)
            self.assertIn("无工单照片", html_text)
            self.assertNotIn("background:url", html_text)
            self.assertIn("ROI &lt;偏左&gt; 需要重标", html_text)

            # macOS primary Chrome path
            with patch("core.evolution_report.sys.platform", "darwin"), patch(
                "core.evolution_report.subprocess.run"
            ) as mock_run:
                mock_run.return_value.returncode = 0
                self.assertTrue(open_html_in_chrome(out_html))
                cmd = mock_run.call_args[0][0]
                self.assertEqual(cmd[:3], ["open", "-a", "Google Chrome"])
                self.assertEqual(cmd[3], str(out_html.resolve()))

            # macOS Chrome failure falls back to default `open`
            with patch("core.evolution_report.sys.platform", "darwin"), patch(
                "core.evolution_report.subprocess.run"
            ) as mock_run:
                mock_run.side_effect = [
                    type("R", (), {"returncode": 1})(),
                    type("R", (), {"returncode": 0})(),
                ]
                self.assertTrue(open_html_in_chrome(out_html))
                self.assertEqual(mock_run.call_count, 2)
                self.assertEqual(mock_run.call_args_list[1][0][0], ["open", str(out_html.resolve())])

            # Non-macOS falls back to webbrowser.open
            with patch("core.evolution_report.sys.platform", "linux"), patch(
                "core.evolution_report.webbrowser.open", return_value=True
            ) as mock_wb:
                self.assertTrue(open_html_in_chrome(out_html))
                mock_wb.assert_called_once_with(out_html.resolve().as_uri())

            deleted = store.delete_for_ticket(episode_id="EP3-LC2-E-009-1")
            self.assertEqual(deleted, 1)
            self.assertEqual(list(store_dir.glob("*.jpg")), [])
            self.assertEqual(list(store_dir.glob("*.json")), [])

    def test_user_feedback_store_and_image_attachments_lifecycle(self) -> None:
        """Generic UserFeedbackStore + FP supplementary images validate magic bytes, persist, and clean up."""
        import base64
        import tempfile
        from core.feedback_store import (
            FalsePositiveFeedbackStore,
            ImageAttachmentInput,
            MAX_IMAGE_ATTACHMENTS,
            UserFeedbackStore,
            decode_image_data_url,
        )

        png_bytes = b"\x89PNG\r\n\x1a\nFAKE_PNG_BODY"
        webp_bytes = b"RIFF\x12\x00\x00\x00WEBPFAKE_WEBP"
        gif_bytes = b"GIF89aFAKE_GIF"
        jpg_bytes = b"\xff\xd8\xff\xe0FAKE_JPG\xff\xd9"

        png_data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        decoded = decode_image_data_url(png_data_url, "../../evil/shot.png")
        self.assertEqual(decoded.data, png_bytes)
        self.assertEqual(decoded.original_name, "shot.png")

        # Reject SVG and non-image bytes
        svg_url = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")
        with self.assertRaises(ValueError):
            decode_image_data_url(svg_url, "x.svg")
        bad_url = "data:image/png;base64," + base64.b64encode(b"NOT_AN_IMAGE").decode("ascii")
        with self.assertRaises(ValueError):
            decode_image_data_url(bad_url, "fake.png")

        with tempfile.TemporaryDirectory() as td:
            fp_dir = Path(td) / "fp"
            fb_dir = Path(td) / "fb"

            # 1) FalsePositiveFeedbackStore with supplementary images
            fp_store = FalsePositiveFeedbackStore(fp_dir)
            fp_rec = fp_store.record_false_positive(
                ticket={"ticket_id": "TK-0099", "episode_id": "EP2-LC2-E-011-1", "seat_id": "LC2-E-011"},
                reject_reason="现场实拍确认是固定支架",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T14:45:27",
                frame_index=80,
                evidence_image_bytes=jpg_bytes,
                attachments=[
                    ImageAttachmentInput(data=png_bytes, original_name="markup.png"),
                    ImageAttachmentInput(data=webp_bytes, original_name="photo.webp"),
                ],
            )
            self.assertEqual(len(fp_rec["attachments"]), 2)
            _, raw1, mime1 = fp_store.read_attachment(fp_rec["report_id"], 1)
            self.assertEqual(raw1, png_bytes)
            self.assertEqual(mime1, "image/png")
            _, raw2, mime2 = fp_store.read_attachment(fp_rec["report_id"], 2)
            self.assertEqual(raw2, webp_bytes)
            self.assertEqual(mime2, "image/webp")

            # Deleting ticket removes evidence jpg AND both supplementary attachments
            self.assertEqual(fp_store.delete_for_ticket(episode_id="EP2-LC2-E-011-1"), 1)
            self.assertEqual(list(fp_dir.iterdir()), [])

            # 2) UserFeedbackStore full lifecycle
            fb_store = UserFeedbackStore(fb_dir)
            with self.assertRaises(ValueError):
                fb_store.record_feedback(category="BUG", description="   ")
            with self.assertRaises(ValueError):
                fb_store.record_feedback(
                    category="BUG",
                    description="too many images",
                    attachments=[ImageAttachmentInput(data=png_bytes)] * (MAX_IMAGE_ATTACHMENTS + 1),
                )

            rec_bug = fb_store.record_feedback(
                category="BUG",
                description="移动端顶栏按钮偶发换行，请检查 390px 宽度。",
                reporter_role="reader",
                contact="张同学",
                context={"page_route": "/reader", "viewport": "390x844"},
                attachments=[
                    ImageAttachmentInput(data=png_bytes, original_name="mobile_bug.png"),
                    ImageAttachmentInput(data=gif_bytes, original_name="repro.gif"),
                ],
            )
            self.assertTrue(rec_bug["feedback_id"].startswith("FB-"))
            self.assertEqual(rec_bug["evolution_status"], "PENDING")
            self.assertTrue(rec_bug["title"].startswith("移动端顶栏按钮偶发换行"))
            self.assertEqual(len(rec_bug["attachments"]), 2)

            rec_feat = fb_store.record_feedback(
                category="FEATURE",
                title="希望支持导出座位热力图",
                description="馆员端希望能一键导出今日占座热力图。",
                reporter_role="librarian",
            )
            self.assertEqual(len(fb_store.list_feedback(status="PENDING")), 2)
            self.assertEqual(len(fb_store.list_feedback(status="PENDING", category="BUG")), 1)
            self.assertEqual(len(fb_store.list_feedback(status="PENDING", category="FEATURE")), 1)

            _, fraw, fmime = fb_store.read_attachment(rec_bug["feedback_id"], 1)
            self.assertEqual(fraw, png_bytes)
            self.assertEqual(fmime, "image/png")

            upd = fb_store.update_evolution_status(
                rec_feat["feedback_id"],
                "NEEDS_HUMAN",
                resolution="热力图导出涉及新增报表范围，交由人工确认是否纳入本期",
                report_file="evolution_report_20261209.html",
            )
            self.assertEqual(upd["evolution_status"], "NEEDS_HUMAN")
            self.assertEqual(len(fb_store.list_feedback(status="PENDING")), 1)
            self.assertEqual(len(fb_store.list_feedback(status="NEEDS_HUMAN")), 1)

            self.assertTrue(fb_store.delete_feedback(rec_bug["feedback_id"]))
            self.assertIsNone(fb_store.get_feedback(rec_bug["feedback_id"]))
            self.assertEqual(len(list(fb_dir.glob("*.png"))), 0)
            self.assertEqual(len(list(fb_dir.glob("*.gif"))), 0)

            # 3) Edge cases: uppercase DATA: scheme, oversized image, invalid base64,
            # same timestamp collision safety, mid-write OSError rollback preserving old record
            from unittest.mock import patch
            from core.feedback_store import MAX_IMAGE_BYTES

            upper_url = "DATA:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
            self.assertEqual(decode_image_data_url(upper_url, "u.png").data, png_bytes)
            with self.assertRaises(ValueError):
                decode_image_data_url("data:image/png;base64,!!!bad_b64!!!")
            oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * MAX_IMAGE_BYTES)
            with self.assertRaises(ValueError):
                fb_store.record_feedback(
                    category="BUG",
                    description="oversized",
                    attachments=[ImageAttachmentInput(data=oversized)],
                )

            same_ts = datetime.fromisoformat("2026-10-29T15:00:00+08:00")
            c1 = fb_store.record_feedback(category="UX", description="重复时间戳提交", submitted_at=same_ts)
            c2 = fb_store.record_feedback(category="UX", description="重复时间戳提交", submitted_at=same_ts)
            self.assertNotEqual(c1["feedback_id"], c2["feedback_id"])
            self.assertEqual(fb_store.count_summary()["pending"], 2)

            # Atomic FP overwrite: failed write preserves old record AND leaves no orphan files
            fp_old = fp_store.record_false_positive(
                ticket={"ticket_id": "TK-0100", "episode_id": "EP2-LC2-E-012-1", "seat_id": "LC2-E-012"},
                reject_reason="初次误报",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T14:45:27",
                frame_index=80,
                evidence_image_bytes=jpg_bytes,
                attachments=[ImageAttachmentInput(data=png_bytes, original_name="old.png")],
            )
            files_before_fail = sorted(p.name for p in fp_dir.iterdir())

            import core.feedback_store as fs_mod

            orig_write = fs_mod._atomic_write_bytes
            call_count = {"n": 0}

            def _fail_on_json(path: Path, data: bytes) -> None:
                call_count["n"] += 1
                if path.suffix == ".json":
                    raise OSError("simulated disk full")
                orig_write(path, data)

            with patch.object(fs_mod, "_atomic_write_bytes", side_effect=_fail_on_json):
                with self.assertRaises(OSError):
                    fp_store.record_false_positive(
                        ticket={"ticket_id": "TK-0100", "episode_id": "EP2-LC2-E-012-1", "seat_id": "LC2-E-012"},
                        reject_reason="覆盖失败测试",
                        active_model="yolo11x",
                        rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                        replay_timestamp="2026-10-29T14:45:27",
                        frame_index=80,
                        evidence_image_bytes=jpg_bytes,
                        attachments=[ImageAttachmentInput(data=webp_bytes, original_name="new.webp")],
                    )
            self.assertEqual(sorted(p.name for p in fp_dir.iterdir()), files_before_fail)
            self.assertIsNotNone(fp_store.get_report(fp_old["report_id"]))

            # Successful overwrite replaces old record AND deletes old supplementary attachment
            fp_new = fp_store.record_false_positive(
                ticket={"ticket_id": "TK-0100", "episode_id": "EP2-LC2-E-012-1", "seat_id": "LC2-E-012"},
                reject_reason="覆盖成功测试",
                active_model="yolo11x",
                rule_thresholds={"t1_min": 10, "t2_min": 15, "t3_min": 45, "t4_min": 45},
                replay_timestamp="2026-10-29T14:45:27",
                frame_index=80,
                evidence_image_bytes=jpg_bytes,
                attachments=[ImageAttachmentInput(data=webp_bytes, original_name="new.webp")],
            )
            self.assertNotEqual(fp_old["report_id"], fp_new["report_id"])
            self.assertEqual(len(list(fp_dir.glob("*.png"))), 0)
            self.assertEqual(len(list(fp_dir.glob("*.webp"))), 1)
            self.assertEqual(len(list(fp_dir.glob("*.json"))), 1)

            # 4) Dual-channel HTML evolution report embeds FP extra_images + Feedback screenshots & escapes XSS
            from core.evolution_report import (
                EvolutionReportItem,
                FeedbackEvolutionReportItem,
                render_evolution_report_html,
            )

            dual_html = render_evolution_report_html(
                title="双通道自进化测试报告",
                items=[
                    EvolutionReportItem(
                        ticket_id="TK-0100",
                        report_id=fp_new["report_id"],
                        seat_id="LC2-E-012",
                        frame_index=80,
                        replay_timestamp="2026-10-29T14:45:27",
                        reject_reason="附现场补充图",
                        status="RESOLVED",
                        root_cause_and_fix="已微调 ROI",
                        evidence_image_bytes=jpg_bytes,
                        extra_images=[(webp_bytes, "馆员实拍图")],
                        trust_level="INTERNAL",
                    )
                ],
                feedback_items=[
                    FeedbackEvolutionReportItem(
                        feedback_id=c1["feedback_id"],
                        category="FEATURE",
                        title="新增 <script>alert(1)</script> 快捷键",
                        description="希望支持方向键切帧",
                        submitted_at="2026-10-29T15:00:00+08:00",
                        status="NEEDS_HUMAN",
                        analysis_and_action="涉及全局快捷键冲突评估，交由人工决定",
                        reporter_role="librarian",
                        contact="王馆员",
                        context_summary="/staff · 1440x900 · yolo11x",
                        verification_lines=["pytest 35/35", "PC/Mobile 截图通过"],
                        attachments=[(png_bytes, "桌面截图"), (gif_bytes, "录屏动图"), (b"<svg/>", "恶意SVG应过滤")],
                        after_images=[(jpg_bytes, "实现后效果图")],
                        trust_level="EXTERNAL",
                    )
                ],
            )
            self.assertIn("一、馆员工单误报驳回排查", dual_html)
            self.assertIn("二、用户建议 / Bug 反馈排查", dual_html)
            self.assertIn("内部通道", dual_html)
            self.assertIn("外部访客", dual_html)
            self.assertIn("馆员实拍图", dual_html)
            self.assertIn("实现后效果图", dual_html)
            self.assertIn("pytest 35/35", dual_html)
            self.assertIn("data:image/webp;base64,", dual_html)
            self.assertIn("data:image/gif;base64,", dual_html)
            self.assertNotIn("恶意SVG应过滤", dual_html)
            self.assertNotIn("<script>alert(1)</script>", dual_html)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", dual_html)

            # Feedback-only report (with invalid image falling back to placeholder) + write_evolution_report passthrough
            from core.evolution_report import write_evolution_report

            fb_only_item = FeedbackEvolutionReportItem(
                feedback_id=c2["feedback_id"],
                category="BUG",
                title="仅反馈模式无图测试",
                description="检查无图占位与非法字节过滤",
                submitted_at="2026-10-29T15:05:00+08:00",
                status="REJECTED",
                analysis_and_action="违背人工终审边界，退回人工确认",
                attachments=[(b"NOT_IMAGE", "坏图")],
            )
            fb_only_path = write_evolution_report(
                title="仅建议反馈报告",
                feedback_items=[fb_only_item],
                report_dir=Path(td) / "rep",
                auto_open=False,
            )
            fb_only_html = fb_only_path.read_text(encoding="utf-8")
            self.assertIn("本次排查建议 / Bug 反馈", fb_only_html)
            self.assertIn("无附带截图", fb_only_html)
            self.assertNotIn("一、馆员工单误报驳回排查", fb_only_html)

            # Empty dual queue
            empty_html = render_evolution_report_html(title="空队列报告")
            self.assertIn("本次排查自进化队列", empty_html)
            self.assertIn("本次检查未发现待处理的误报工单或用户建议/Bug 反馈。", empty_html)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_seat_007_lamp_no_false_positive_and_far_absence_enabled(self) -> None:
        """Req 1 & 2: LC2-E-007 lamp has no false ticket; LC2-E-005/006 are BLIND; far seats still trigger anomaly 3."""
        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        snap46 = engine.jump_to(45)
        st007 = next(s for s in snap46["seats"] if s["seat_id"] == "LC2-E-007")
        self.assertEqual(st007["vision_state"], 0)
        self.assertEqual(st007["anomaly_code"], 0)
        self.assertEqual([t for t in snap46["tickets"] if t["seat_id"] == "LC2-E-007"], [])

        for blind_sid in ("LC2-E-005", "LC2-E-006"):
            st_blind = next(s for s in snap46["seats"] if s["seat_id"] == blind_sid)
            self.assertEqual(st_blind["vision_coverage"], "BLIND")
            self.assertEqual(st_blind["anomaly_code"], 0)
            self.assertEqual([t for t in snap46["tickets"] if t["seat_id"] == blind_sid], [])

        # Table 4 North mid_far_fg_head rescue: 062 (F080) & 063 (F147) detect seated readers with no false ticket
        snap80 = engine.jump_to(79)
        st062 = next(s for s in snap80["seats"] if s["seat_id"] == "LC2-E-062")
        self.assertEqual(st062["vision_state"], 1)
        self.assertEqual(st062["anomaly_code"], 0)
        self.assertEqual([t for t in snap80["tickets"] if t["seat_id"] == "LC2-E-062"], [])

        snap147 = engine.jump_to(146)
        st063 = next(s for s in snap147["seats"] if s["seat_id"] == "LC2-E-063")
        self.assertEqual(st063["vision_state"], 1)
        self.assertEqual(st063["anomaly_code"], 0)
        self.assertEqual([t for t in snap147["tickets"] if t["seat_id"] == "LC2-E-063"], [])

        # Round-3 evolution regressions: 072(F145) & 003(F080) zero active tickets; 027(F080) detects reader
        snap145 = engine.jump_to(144)
        st072 = next(s for s in snap145["seats"] if s["seat_id"] == "LC2-E-072")
        self.assertEqual(st072["vision_state"], 1)
        self.assertEqual(
            [t for t in snap145["tickets"] if t["seat_id"] == "LC2-E-072" and t["status"] in ("PENDING_VERIFY", "IN_GRACE")],
            [],
        )
        snap80_chk = engine.jump_to(79)
        st003 = next(s for s in snap80_chk["seats"] if s["seat_id"] == "LC2-E-003")
        self.assertEqual(st003["vision_state"], 1)
        self.assertEqual(
            [t for t in snap80_chk["tickets"] if t["seat_id"] == "LC2-E-003" and t["status"] in ("PENDING_VERIFY", "IN_GRACE")],
            [],
        )
        st027 = next(s for s in snap80_chk["seats"] if s["seat_id"] == "LC2-E-027")
        self.assertEqual(st027["vision_state"], 1)

        engine.switch_model("yolo11s")
        # F162 LC2-E-030 has a real seated reader (GT=1); v8 ROI rescues it with zero false ticket
        snap162 = engine.jump_to(161)
        st030_occ = next(s for s in snap162["seats"] if s["seat_id"] == "LC2-E-030")
        self.assertEqual(st030_occ["booking_status"], "CHECKED_IN")
        self.assertEqual(st030_occ["vision_state"], 1)
        self.assertEqual(st030_occ["anomaly_code"], 0)
        # F96 LC2-E-030 is genuinely empty while CHECKED_IN (GT=0); far seat still triggers anomaly 3
        snap96 = engine.jump_to(95)
        st030_empty = next(s for s in snap96["seats"] if s["seat_id"] == "LC2-E-030")
        self.assertEqual(st030_empty["booking_status"], "CHECKED_IN")
        self.assertEqual(st030_empty["vision_state"], 0)
        self.assertEqual(st030_empty["anomaly_code"], AnomalyCode.CHECKED_IN_EMPTY.value)

    def test_far_head_score_mid_far_fg_head_clipping_and_modes(self) -> None:
        """Unit test for _far_head_score: bright saturation clipping, symmetric lum/chroma, bg_lab=None, far_dark_head."""
        import numpy as np
        from adapters.c200_replay.run_yolo_baseline import FixedCameraResidualContext

        mask = np.ones((4, 4), dtype=bool)
        bg_gray = np.full((4, 4), 255.0, dtype=np.float32)
        cur_gray = np.full((4, 4), 255.0, dtype=np.float32)
        bg_lab = np.full((4, 4, 3), 128.0, dtype=np.float32)
        cur_lab = np.full((4, 4, 3), 128.0, dtype=np.float32)

        # Saturated white (255 * 1.25 clipped to 255) must NOT trigger false foreground
        score_sat = FixedCameraResidualContext._far_head_score(
            cur_gray[mask], cur_lab, mask, bg_gray, bg_lab,
            cur_ref_l=125.0, bg_ref_l=100.0, is_right_far=False, head_mode="mid_far_fg_head",
        )
        self.assertEqual(score_sat, 0.0)

        # Symmetric brightening (light shirt over dark empty chair) triggers mid_far_fg_head but NOT far_dark_head
        bg_dark = np.full((4, 4), 60.0, dtype=np.float32)
        cur_bright = np.full((4, 4), 160.0, dtype=np.float32)
        self.assertEqual(
            FixedCameraResidualContext._far_head_score(
                cur_bright[mask], cur_lab, mask, bg_dark, None,
                cur_ref_l=100.0, bg_ref_l=100.0, is_right_far=False, head_mode="mid_far_fg_head",
            ),
            1.0,
        )
        self.assertEqual(
            FixedCameraResidualContext._far_head_score(
                cur_bright[mask], cur_lab, mask, bg_dark, None,
                cur_ref_l=100.0, bg_ref_l=100.0, is_right_far=False, head_mode="far_dark_head",
            ),
            0.0,
        )

        # Dark-on-dark jet-black clothing rescue for right-far dark-backdrop cubicles (e.g. 003)
        bg_dim = np.full((4, 4), 22.0, dtype=np.float32)
        cur_jet_black = np.full((4, 4), 6.0, dtype=np.float32)
        cur_still_dim = np.full((4, 4), 18.0, dtype=np.float32)
        self.assertEqual(
            FixedCameraResidualContext._far_head_score(
                cur_jet_black[mask], cur_lab, mask, bg_dim, bg_lab,
                cur_ref_l=100.0, bg_ref_l=100.0, is_right_far=True, head_mode="far_dark_head",
            ),
            1.0,
        )
        self.assertEqual(
            FixedCameraResidualContext._far_head_score(
                cur_still_dim[mask], cur_lab, mask, bg_dim, bg_lab,
                cur_ref_l=100.0, bg_ref_l=100.0, is_right_far=True, head_mode="far_dark_head",
            ),
            0.0,
        )

        # Pure LAB chroma shift > 18 triggers mid_far_fg_head even with identical luminance
        cur_lab_chroma = bg_lab.copy()
        cur_lab_chroma[:, :, 1] = 150.0  # delta = 22 > 18
        self.assertEqual(
            FixedCameraResidualContext._far_head_score(
                cur_gray[mask], cur_lab_chroma, mask, bg_gray, bg_lab,
                cur_ref_l=100.0, bg_ref_l=100.0, is_right_far=False, head_mode="mid_far_fg_head",
            ),
            1.0,
        )

    def test_full_mid_far_fg_head_rescues_empty_and_preserves_items_only(self) -> None:
        """FULL seat with mid_far_fg_head rescues EMPTY -> OCCUPIED but NEVER overwrites ITEMS_ONLY."""
        import tempfile
        import cv2
        import numpy as np
        from adapters.c200_replay.run_yolo_baseline import FixedCameraResidualContext
        from adapters.c200_replay.roi_config import build_c200_roi_config

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bg = np.full((64, 64, 3), 60, dtype=np.uint8)
            bg[4:20, 4:20] = 180  # constant reference pillar
            bg_path = td_path / "bg.jpg"
            cv2.imwrite(str(bg_path), bg)

            cur = bg.copy()
            cur[24:48, 24:48] = 220  # bright seated reader torso in head_poly
            manifest = {"frames": [{"clean_file": str(bg_path)}, {"clean_file": str(bg_path)}]}
            roi_seats = {
                "S_FULL": {
                    "person_only": False,
                    "zone_group": "left_table_4_south",
                    "depth_rank": 36,
                    "anchor_mode": "lower",
                    "head_mode": "mid_far_fg_head",
                    "head_poly": [[24, 24], [48, 24], [48, 48], [24, 48]],
                    "head_ref_poly": [[4, 4], [20, 4], [20, 20], [4, 20]],
                    "person_polys": [[[20, 20], [52, 20], [52, 52], [20, 52]]],
                    "desk_polys": [[[24, 40], [48, 40], [48, 52], [24, 52]]],
                }
            }
            ctx = FixedCameraResidualContext(manifest, roi_seats, td_path)

            # Case 1: EMPTY (0) -> rescued to OCCUPIED (1)
            states_empty = {"S_FULL": {"vision_state": 0, "confidence": 0.9, "person_count": 0, "item_labels": []}}
            ctx.refine_seat_states(cur, [], states_empty)
            self.assertEqual(states_empty["S_FULL"]["vision_state"], 1)
            self.assertEqual(states_empty["S_FULL"]["item_labels"], ["mid_far_fg_head_residual"])

            # Case 2: ITEMS_ONLY (2) -> MUST stay ITEMS_ONLY (2), never overwritten to OCCUPIED (1)
            states_items = {"S_FULL": {"vision_state": 2, "confidence": 0.72, "person_count": 0, "item_labels": ["laptop"]}}
            ctx.refine_seat_states(cur, [], states_items)
            self.assertEqual(states_items["S_FULL"]["vision_state"], 2)
            self.assertEqual(states_items["S_FULL"]["item_labels"], ["laptop"])

        # Geometric invariant: Table 1 South head_poly must have 0% overlap with Table 2 North & Table 1 North head_poly
        cfg = build_c200_roi_config()["seats"]
        def _union_mask(zg: str) -> np.ndarray:
            m = np.zeros((720, 1280), dtype=np.uint8)
            for spec in cfg.values():
                if spec.get("zone_group") == zg and spec.get("head_poly"):
                    cv2.fillPoly(m, [np.array(spec["head_poly"], dtype=np.int32)], 1)
            return m.astype(bool)

        t1s = _union_mask("left_table_1_south")
        t1n = _union_mask("left_table_1_north")
        t2n = _union_mask("left_table_2_north")
        self.assertEqual(int((t1s & t2n).sum()), 0)
        self.assertEqual(int((t1s & t1n).sum()), 0)

        # Calibrated LC2-E-052 head_poly must have 0px overlap with adjacent rows (044/045/057) & neighbors (051/053)
        def _seat_head_mask(sid: str) -> np.ndarray:
            m = np.zeros((720, 1280), dtype=np.uint8)
            cv2.fillPoly(m, [np.array(cfg[sid]["head_poly"], dtype=np.int32)], 1)
            return m.astype(bool)

        m052 = _seat_head_mask("LC2-E-052")
        for nbr in ("LC2-E-057", "LC2-E-044", "LC2-E-045", "LC2-E-051", "LC2-E-053"):
            self.assertEqual(int((m052 & _seat_head_mask(nbr)).sum()), 0, f"052 overlaps {nbr}")
        for a, b in (
            ("LC2-E-029", "LC2-E-032"),
            ("LC2-E-029", "LC2-E-030"),
            ("LC2-E-029", "LC2-E-028"),
            ("LC2-E-032", "LC2-E-041"),
            ("LC2-E-032", "LC2-E-040"),
            ("LC2-E-027", "LC2-E-034"),
            ("LC2-E-027", "LC2-E-028"),
            ("LC2-E-027", "LC2-E-026"),
            ("LC2-E-034", "LC2-E-039"),
        ):
            self.assertEqual(int((_seat_head_mask(a) & _seat_head_mask(b)).sum()), 0, f"{a} overlaps {b}")

    def test_c200_local_head_roi_false_positive_regressions(self) -> None:
        """Verify calibrated local head_poly prevents FP tickets on 027@F80, 029@F55, and 052@F47."""
        repo_root = Path(__file__).resolve().parents[1]
        if not (repo_root / "data/cleaned/c200_vision_yolo11x.json").exists():
            self.skipTest("C200 cleaned vision cache unavailable")
        from core.replay_engine import LibraryReplayEngine

        eng = LibraryReplayEngine.for_c200_demo(repo_root)
        active_statuses = {"OPEN", "REMINDED", "PENDING_REVIEW"}
        for src in ("clean", "ai_restore"):
            eng.switch_image_source(src)
            eng.switch_model("yolo11x")
            for sid, fidx in (("LC2-E-027", 80), ("LC2-E-029", 55), ("LC2-E-052", 47)):
                snap = eng.jump_to(fidx)
                active = [
                    t for t in snap["tickets"]
                    if t["seat_id"] == sid and t["status"] in active_statuses
                ]
                self.assertEqual(active, [], f"Unexpected active ticket on {sid}@F{fidx} ({src})")

    def test_anomaly5_false_positive_apologizes_to_both_readers_idempotently(self) -> None:
        """Req 6 (Anomaly 5): False-positive rejection apologizes to both original and new readers."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 11, 20, 0)
        v0 = db.update(VisionSample("S_A5", t0, VisionState.OCCUPIED, 0.9), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S_A5", at=t0, frame_index=1, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S_A5", t0, BookingStatus.CHECKED_IN, t0, "R_OLD", "U_OLD"),
            vision=v0,
        )
        t1 = t0 + timedelta(minutes=5)
        v1 = db.update(VisionSample("S_A5", t1, VisionState.ITEMS_ONLY, 0.9), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="S_A5", at=t1, frame_index=2, coverage=VisionCoverage.FULL,
            booking=BookingSnapshot("S_A5", t1, BookingStatus.RESERVED_UNCHECKED, t1, "R_NEW", "U_NEW", t1),
            vision=v1,
        )
        self.assertEqual(len(sm.tickets), 1)
        self.assertEqual(len(sm.messages), 2)
        sm.review_ticket(sm.tickets[0].ticket_id, "FALSE_POSITIVE", "桌面无遗留物", reviewed_at=t1)
        apologies = [m for m in sm.messages if m.message_kind == "APOLOGY"]
        self.assertEqual(len(apologies), 2)
        self.assertEqual({m.recipient_role for m in apologies}, {"ORIGINAL_READER", "NEW_READER"})
        for ap in apologies:
            self.assertIn("开发和试运营阶段", ap.content)

    def test_cross_frame_revoke_detects_intermediate_resolution(self) -> None:
        """P1-1 fix: Revoking a reviewed ticket after an intermediate return frame auto-resolves it."""
        cfg = RuleConfig.c200_5min_replay()
        db = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 10, 0, 0)
        for mins, fidx in ((0, 1), (45, 10), (55, 12)):
            tm = t0 + timedelta(minutes=mins)
            v = db.update(VisionSample("S_MID", tm, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
            sm.step_seat(
                seat_id="S_MID", at=tm, frame_index=fidx, coverage=VisionCoverage.FULL,
                booking=BookingSnapshot("S_MID", tm, BookingStatus.CHECKED_IN, t0, "R_MID", "U_MID"),
                vision=v,
            )
        tk = sm.tickets[0]
        sm.review_ticket(tk.ticket_id, "IGNORED", "暂不处置", reviewed_at=t0 + timedelta(minutes=55))
        t65 = t0 + timedelta(minutes=65)
        v65 = db.update(VisionSample("S_MID", t65, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        b65 = BookingSnapshot("S_MID", t65, BookingStatus.CHECKED_IN, t0, "R_MID", "U_MID")
        res = sm.revoke_ticket_review(
            tk.ticket_id,
            at=t65,
            frame_index=14,
            coverage=VisionCoverage.FULL,
            booking=b65,
            vision=v65,
            resolved_in_between_reason="撤回人工终审后复核：期间（#013）视觉已检出读者回座，自动消警",
        )
        self.assertEqual(res.status, TicketStatus.AUTO_RESOLVED)

    def test_evolution_internal_guidance_summary_and_report(self) -> None:
        """Internal handling guidance persists, guards closed items, aggregates summary, and renders in HTML."""
        import json as _json
        import tempfile
        from core.evolution_report import (
            EvolutionReportItem,
            FeedbackEvolutionReportItem,
            render_evolution_report_html,
        )
        from core.feedback_store import (
            FalsePositiveFeedbackStore,
            MAX_GUIDANCE_LEN,
            UserFeedbackStore,
        )

        with tempfile.TemporaryDirectory() as td:
            fp_dir = Path(td) / "fp"
            fb_dir = Path(td) / "fb"
            fp_store = FalsePositiveFeedbackStore(fp_dir)
            fb_store = UserFeedbackStore(fb_dir)

            # 1) Legacy record without internal_guidance (or null/non-string) loads cleanly
            fp_dir.mkdir(parents=True, exist_ok=True)
            legacy_path = fp_dir / "20261029_090000_000001_TK-OLD_11111111.json"
            legacy_path.write_text(
                _json.dumps(
                    {
                        "report_id": "FP-LEGACY-1",
                        "reported_at": "2026-10-29T09:00:00+08:00",
                        "trust_level": "EXTERNAL",
                        "evolution_status": "PENDING",
                        "evolution_resolution": "",
                        "internal_guidance": None,
                        "internal_guidance_updated_at": 12345,
                        "reject_reason": "旧记录兼容测试",
                        "ticket": {"ticket_id": "TK-OLD", "seat_id": "LC2-E-010"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            loaded_legacy = fp_store.get_report("FP-LEGACY-1")
            self.assertIsNotNone(loaded_legacy)
            self.assertEqual(loaded_legacy["internal_guidance"], "")
            self.assertIsNone(loaded_legacy["internal_guidance_updated_at"])

            # 2) Edit & clear guidance on PENDING / NEEDS_HUMAN, reject on RESOLVED / REJECTED
            exact_2000 = "A" * MAX_GUIDANCE_LEN
            self.assertEqual(
                len(fp_store.update_internal_guidance("FP-LEGACY-1", exact_2000)["internal_guidance"]),
                MAX_GUIDANCE_LEN,
            )
            upd_fp = fp_store.update_internal_guidance("FP-LEGACY-1", "  优先检查局部 ROI，不调全局阈值  ")
            self.assertEqual(upd_fp["internal_guidance"], "优先检查局部 ROI，不调全局阈值")
            self.assertIsNotNone(upd_fp["internal_guidance_updated_at"])

            with self.assertRaises(ValueError):
                fp_store.update_internal_guidance("FP-LEGACY-1", "x" * (MAX_GUIDANCE_LEN + 1))
            with self.assertRaises(ValueError):
                fp_store.update_internal_guidance("FP-LEGACY-1", 123)  # type: ignore[arg-type]

            with self.assertRaises(KeyError):
                fp_store.update_internal_guidance("FP-NONEXISTENT", "test")

            fb_bug = fb_store.record_feedback(category="BUG", description="按钮对齐错位")
            fb_feat = fb_store.record_feedback(category="FEATURE", description="希望支持导出 CSV")
            fb_ux = fb_store.record_feedback(category="UX", description="移动端字号太小")

            fb_store.update_evolution_status(
                fb_feat["feedback_id"],
                "NEEDS_HUMAN",
                resolution="需确认导出字段范围",
            )
            upd_feat = fb_store.update_internal_guidance(
                fb_feat["feedback_id"],
                "仅导出工单号、座位号、异常类型与状态四列",
            )
            self.assertEqual(upd_feat["internal_guidance"], "仅导出工单号、座位号、异常类型与状态四列")

            # Verify NEEDS_HUMAN with guidance counts in with_guidance (and NOT in pending)
            mid_sum = fb_store.count_summary()
            self.assertEqual(mid_sum["pending"], 2)
            self.assertEqual(mid_sum["by_status"]["NEEDS_HUMAN"], 1)
            self.assertEqual(mid_sum["with_guidance"], 1)
            self.assertEqual(mid_sum["by_category"]["FEATURE"]["pending"], 0)
            self.assertEqual(mid_sum["by_category"]["FEATURE"]["with_guidance"], 1)

            # Status update with internal_guidance=None preserves existing guidance
            kept = fb_store.update_evolution_status(
                fb_feat["feedback_id"], "NEEDS_HUMAN", resolution="等待补充说明"
            )
            self.assertEqual(kept["internal_guidance"], "仅导出工单号、座位号、异常类型与状态四列")

            # Status update clearing guidance via whitespace resets timestamp
            cleared_st = fb_store.update_evolution_status(
                fb_feat["feedback_id"], "NEEDS_HUMAN", resolution="清空建议", internal_guidance="   "
            )
            self.assertEqual(cleared_st["internal_guidance"], "")
            self.assertIsNone(cleared_st["internal_guidance_updated_at"])

            # Over-length or closed-target internal_guidance via update_evolution_status is rejected
            with self.assertRaises(ValueError):
                fb_store.update_evolution_status(
                    fb_feat["feedback_id"], "PENDING", internal_guidance="z" * (MAX_GUIDANCE_LEN + 1)
                )
            with self.assertRaises(ValueError):
                fb_store.update_evolution_status(
                    fb_feat["feedback_id"], "RESOLVED", internal_guidance="不应允许在关闭时覆写"
                )
            with self.assertRaises(ValueError):
                fb_store.update_evolution_status(
                    fb_feat["feedback_id"], "REJECTED", internal_guidance="不应允许在驳回时覆写"
                )

            # Re-open NEEDS_HUMAN -> PENDING while updating guidance atomically
            reopened = fb_store.update_evolution_status(
                fb_feat["feedback_id"],
                "PENDING",
                resolution="已人工拍板，退回待处理队列",
                internal_guidance="拍板方案：导出 4 列 CSV",
            )
            self.assertEqual(reopened["evolution_status"], "PENDING")
            self.assertEqual(reopened["internal_guidance"], "拍板方案：导出 4 列 CSV")

            # Mark UX item RESOLVED (after attaching guidance) -> guidance kept historically, excluded from active count, & editing blocked
            fb_store.update_internal_guidance(fb_ux["feedback_id"], "优先放大至 14px")
            fb_store.update_evolution_status(fb_ux["feedback_id"], "RESOLVED", resolution="已调大字号")
            ux_after = fb_store.get_feedback(fb_ux["feedback_id"])
            self.assertIsNotNone(ux_after)
            self.assertEqual(ux_after["internal_guidance"], "优先放大至 14px")
            with self.assertRaises(ValueError):
                fb_store.update_internal_guidance(fb_ux["feedback_id"], "已关闭不应再编辑")

            # Mark BUG item REJECTED -> editing guidance must also be blocked
            fb_store.update_evolution_status(fb_bug["feedback_id"], "REJECTED", resolution="误操作")
            with self.assertRaises(ValueError):
                fb_store.update_internal_guidance(fb_bug["feedback_id"], "已驳回不应编辑")

            # Summary breakdown (UX RESOLVED excluded from with_guidance; FEATURE PENDING included)
            fp_sum = fp_store.count_summary()
            self.assertEqual(fp_sum["pending"], 1)
            self.assertEqual(fp_sum["total"], 1)
            self.assertEqual(fp_sum["with_guidance"], 1)
            self.assertEqual(fp_sum["by_status"]["PENDING"], 1)

            fb_sum = fb_store.count_summary()
            self.assertEqual(fb_sum["total"], 3)
            self.assertEqual(fb_sum["pending"], 1)
            self.assertEqual(fb_sum["with_guidance"], 1)
            self.assertEqual(fb_sum["by_status"]["RESOLVED"], 1)
            self.assertEqual(fb_sum["by_status"]["REJECTED"], 1)
            self.assertEqual(fb_sum["by_category"]["BUG"]["by_status"]["REJECTED"], 1)
            self.assertEqual(fb_sum["by_category"]["FEATURE"]["with_guidance"], 1)
            self.assertEqual(fb_sum["by_category"]["UX"]["with_guidance"], 0)
            self.assertEqual(fb_sum["by_category"]["UX"]["by_status"]["RESOLVED"], 1)

            # Clearing guidance clears timestamp and decrements with_guidance
            cleared = fp_store.update_internal_guidance("FP-LEGACY-1", "   ")
            self.assertEqual(cleared["internal_guidance"], "")
            self.assertIsNone(cleared["internal_guidance_updated_at"])
            self.assertEqual(fp_store.count_summary()["with_guidance"], 0)

            # 3) HTML report renders internal_guidance with XSS escaping and omits block when blank
            report_html = render_evolution_report_html(
                title="内部处理建议报告测试",
                items=[
                    EvolutionReportItem(
                        ticket_id="TK-OLD",
                        report_id="FP-LEGACY-1",
                        seat_id="LC2-E-010",
                        frame_index=12,
                        replay_timestamp="2026-10-29T09:00:00",
                        reject_reason="桌灯反光",
                        status="RESOLVED",
                        root_cause_and_fix="已按内部建议仅收窄局部掩膜",
                        internal_guidance="只调局部掩膜 <img src=x onerror=alert(1)>",
                    )
                ],
                feedback_items=[
                    FeedbackEvolutionReportItem(
                        feedback_id=fb_feat["feedback_id"],
                        category="FEATURE",
                        title="导出 CSV",
                        description="希望支持导出 CSV",
                        submitted_at="2026-10-29T10:00:00+08:00",
                        status="RESOLVED",
                        analysis_and_action="已按团队拍板导出 4 列 CSV",
                        internal_guidance="拍板方案：导出 4 列 CSV",
                    )
                ],
            )
            self.assertIn("内部处理建议", report_html)
            self.assertIn("拍板方案：导出 4 列 CSV", report_html)
            self.assertNotIn("<img src=x onerror=alert(1)>", report_html)
            self.assertIn("&lt;img src=x onerror=alert(1)&gt;", report_html)

            blank_guid_html = render_evolution_report_html(
                title="无内部建议测试",
                feedback_items=[
                    FeedbackEvolutionReportItem(
                        feedback_id=fb_bug["feedback_id"],
                        category="BUG",
                        title="空白建议测试",
                        description="测试不渲染 guidance-box",
                        submitted_at="2026-10-29T10:05:00+08:00",
                        status="REJECTED",
                        analysis_and_action="无效反馈",
                        internal_guidance="   ",
                    )
                ],
            )
            self.assertNotIn('<div class="guidance-box">', blank_guid_html)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_booking_occupancy_rate_matches_booked_seats_without_double_rounding(self) -> None:
        """occupancy_rate must equal booked_seats / total_seats (CHECKED_IN + TEMP_LEAVE + RESERVED_UNCHECKED) with no 1-decimal double-rounding drift."""
        from tools.registry import ToolRegistry

        engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        for pos in range(engine.total_frames):
            snap = engine.jump_to(pos)
            summary = snap["summary"]
            bc = summary["booking_counts"]
            total = summary["total_seats"]
            expected_booked = bc["CHECKED_IN"] + bc["TEMP_LEAVE"] + bc["RESERVED_UNCHECKED"]
            self.assertEqual(summary["booked_seats"], expected_booked)
            self.assertEqual(expected_booked + bc["FREE"], total)
            self.assertAlmostEqual(summary["occupancy_rate"], expected_booked / total, places=6)
            # Ensure 1-decimal percentage formatting matches exact integer ratio (no double-rounding drift)
            exact_pct = f"{(expected_booked / total) * 100:.1f}"
            from_rate_pct = f"{summary['occupancy_rate'] * 100:.1f}"
            self.assertEqual(from_rate_pct, exact_pct, f"rounding drift at pos={pos}")

        # Verify 19:03:26 (pos=130): 96 booked (82+8+6) / 108 = 88.9%, FREE=12
        snap_130 = engine.jump_to(130)
        s130 = snap_130["summary"]
        self.assertEqual(s130["booked_seats"], 96)
        self.assertEqual(s130["booking_counts"]["FREE"], 12)
        self.assertEqual(f"{s130['occupancy_rate'] * 100:.1f}%", "88.9%")

        # Verify ToolRegistry query_zone_analytics exposes consistent booked_seats_now & reserved_unchecked_now
        from adapters.weather_cache import WeatherSunlightCache
        from agent.orchestrator import SeatAgentOrchestrator

        reg = ToolRegistry(engine, WeatherSunlightCache())
        for metric in ("overview", "occupancy"):
            analytics = reg.execute("librarian", "query_zone_analytics", {"metric": metric})
            self.assertEqual(analytics["booked_seats_now"], 96)
            self.assertEqual(analytics["reserved_unchecked_now"], 6)
            self.assertEqual(analytics["checked_in_now"], 82)
            self.assertEqual(analytics["temp_leave_now"], 8)
            self.assertEqual(analytics["free_seats_now"], 12)
        orch = SeatAgentOrchestrator(reg, REPO_ROOT)
        self.assertIn("当前预约率 88.9%", orch._summarize_tool_result("query_zone_analytics", analytics))
        # Defensive check for None summary/occupancy_rate
        self.assertIn("当前预约率 0.0%", orch._summarize_tool_result("query_zone_analytics", {"summary": {"occupancy_rate": None}}))

    def test_fixed_camera_v9_per_seat_residual_and_edge_cases(self) -> None:
        """Verify head_poly_agg='max', desk_poly_agg='max', person_veto non-reversal, person_max_bbox_h, and None/malformed polygon safety."""
        import tempfile
        import cv2
        import numpy as np
        from adapters.c200_replay.run_yolo_baseline import (
            FixedCameraResidualContext,
            map_detections_to_seats,
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bg = np.full((120, 120, 3), 200, dtype=np.uint8)
            bg_path = td_path / "bg.jpg"
            cv2.imwrite(str(bg_path), bg)

            # 1) head_poly_agg='max' detects localized dark head in 1 of 3 sub-windows without union dilution
            cur_head = bg.copy()
            cur_head[20:40, 20:40] = 30
            manifest = {"frames": [{"clean_file": str(bg_path)}, {"clean_file": str(bg_path)}]}
            roi_seats = {
                "S_MAX_HEAD": {
                    "seat_id": "S_MAX_HEAD",
                    "person_only": False,
                    "zone_group": "left_table_6_north",
                    "depth_rank": 64,
                    "anchor_mode": "upper",
                    "head_mode": "mid_far_fg_head",
                    "head_polys": [
                        [[20, 20], [40, 20], [40, 40], [20, 40]],
                        [[45, 20], [65, 20], [65, 40], [45, 40]],
                        [[70, 20], [90, 20], [90, 40], [70, 40]],
                        [],  # malformed polygon must be ignored without cv2.error
                    ],
                    "head_poly_agg": "max",
                    "head_ref_poly": [[2, 2], [15, 2], [15, 15], [2, 15]],
                    "head_thr": 0.70,
                    "head_rescue_from_items": True,
                    "head_use_bg0": None,  # explicit None must fall back to True cleanly
                    "person_polys": [[[15, 15], [95, 15], [95, 95], [15, 95]]],
                    "desk_polys": [[[15, 60], [95, 60], [95, 95], [15, 95]]],
                    "desk_residual": True,
                    "desk_residual_polys": [
                        [[20, 65], [50, 65], [50, 90], [20, 90]],
                        [[60, 65], [90, 65], [90, 90], [60, 90]],
                    ],
                    "desk_poly_agg": "max",
                    "desk_residual_thr": 0.40,
                    "desk_use_bg0": None,
                    "person_overlap_min": None,
                },
                "S_VETO": {
                    "seat_id": "S_VETO",
                    "person_only": False,
                    "zone_group": "left_table_5_south",
                    "depth_rank": 50,
                    "anchor_mode": "lower",
                    "person_polys": [[[10, 10], [50, 10], [50, 50], [10, 50]]],
                    "desk_polys": [[[10, 35], [50, 35], [50, 50], [10, 50]]],
                    "person_max_bbox_h": 60.0,
                    "person_veto_conf": 0.40,
                    "person_veto_fg": 0.15,
                    "person_veto_poly": [[12, 12], [48, 12], [48, 34], [12, 34]],
                    "head_mode": "mid_far_fg_head",
                    "head_poly": [[12, 12], [48, 12], [48, 34], [12, 34]],
                    "head_ref_poly": [[2, 2], [10, 2], [10, 10], [2, 10]],
                    "head_thr": 0.0,  # would re-rescue if Stage (0) vetoed_person_seats guard were missing
                },
            }
            ctx = FixedCameraResidualContext(manifest, roi_seats, td_path)

            # head_poly_agg='max' rescues ITEMS_ONLY -> OCCUPIED when 1/3 sub-window has dark head
            st1 = {"S_MAX_HEAD": {"vision_state": 2, "confidence": 0.8, "person_count": 0, "item_labels": ["laptop"]}}
            ctx.refine_seat_states(cur_head, [], st1)
            self.assertEqual(st1["S_MAX_HEAD"]["vision_state"], 1)

            # desk_poly_agg='max' rescues EMPTY -> ITEMS_ONLY when only 1 of 2 desk sub-windows has an item
            cur_item = bg.copy()
            cur_item[68:88, 64:86] = 20
            st2 = {"S_MAX_HEAD": {"vision_state": 0, "confidence": 1.0, "person_count": 0, "item_labels": []}}
            ctx.refine_seat_states(cur_item, [], st2)
            self.assertEqual(st2["S_MAX_HEAD"]["vision_state"], 2)

            # person_veto demotes weak person on bare background & is NOT undone by Stage B2 in same frame;
            # synthetic *_residual labels are stripped instead of promoting to ITEMS_ONLY
            st_veto = {
                "S_VETO": {
                    "vision_state": 1,
                    "confidence": 0.25,
                    "person_count": 1,
                    "item_labels": ["head_crown_residual"],
                }
            }
            ctx.refine_seat_states(bg, [], st_veto)
            self.assertEqual(st_veto["S_VETO"]["vision_state"], 0)
            self.assertEqual(st_veto["S_VETO"]["item_labels"], [])

            # person_max_bbox_h filters out tall walking passerby while keeping normal seated person
            tall_walker = [{"category": "person", "label": "person", "conf": 0.9, "bbox": [15, 5, 45, 95]}]
            m_tall = map_detections_to_seats(tall_walker, {"S_VETO": roi_seats["S_VETO"]})
            self.assertEqual(m_tall["S_VETO"]["vision_state"], 0)
            seated = [{"category": "person", "label": "person", "conf": 0.9, "bbox": [15, 10, 45, 50]}]
            m_seated = map_detections_to_seats(seated, {"S_VETO": roi_seats["S_VETO"]})
            self.assertEqual(m_seated["S_VETO"]["vision_state"], 1)

    def test_false_positive_review_suppresses_next_frame_retrigger_and_honors_revoke(self) -> None:
        """Dismissing an EP34 ticket as FALSE_POSITIVE must not re-trigger on subsequent frames
        even after <0.35 flicker eff_start drift or brief 1-frame flickers in the same CHECKED_IN session,
        while cleanly clearing on booking session change or manual revocation.
        """
        cfg = RuleConfig.c200_5min_replay()
        deb = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 12, 0, 0)

        def step(mins: int, raw_v: VisionState, conf: float, bk_status: BookingStatus, token: str, bk_since: datetime) -> SeatRealtimeState:
            at = t0 + timedelta(minutes=mins)
            snap_v = deb.update(
                VisionSample(seat_id="LC2-E-030", captured_at=at, raw_state=raw_v, confidence=conf),
                VisionCoverage.PARTIAL,
            )
            bk = BookingSnapshot(
                seat_id="LC2-E-030",
                as_of=at,
                booking_status=bk_status,
                booking_status_since=bk_since,
                reservation_token=token,
                user_hash="U_test_fp",
            )
            return sm.step_seat(
                seat_id="LC2-E-030",
                at=at,
                frame_index=mins // 5 + 1,
                coverage=VisionCoverage.PARTIAL,
                booking=bk,
                vision=snap_v,
                allow_absence_alert=True,
            )

        # 1) Continuous empty until EP34 opens (45m) and escalates to PENDING_VERIFY (55m)
        for m in range(0, 60, 5):
            st = step(m, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_1", t0)
        self.assertEqual(st.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)
        tk1 = sm.tickets[0]
        self.assertEqual(tk1.status, TicketStatus.PENDING_VERIFY)

        # 2) Low-confidence <0.35 flicker shifts debouncer.unoccupied_since forward to t0+65m,
        #    then stays EMPTY until t0+115m (>= 45m from shifted unoccupied_since!)
        step(60, VisionState.OCCUPIED, 0.20, BookingStatus.CHECKED_IN, "R_1", t0)
        for m in range(65, 120, 5):
            st = step(m, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_1", t0)
        self.assertEqual(st.active_ticket_id, tk1.ticket_id)

        # 3) Librarian dismisses tk1 as FALSE_POSITIVE at t0+115m
        sm.review_ticket(tk1.ticket_id, "FALSE_POSITIVE", "读者实际在座", reviewed_at=t0 + timedelta(minutes=115))
        self.assertEqual(sm.realtime_states["LC2-E-030"].anomaly_code, AnomalyCode.NORMAL)

        # 4) VERY NEXT FRAME (t0+120m): without suppression, shifted unoccupied_since (t0+65m) would
        #    immediately spawn a duplicate EP34 ticket (55m >= 45m)! Must stay NORMAL and 1 ticket total.
        st_next = step(120, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_1", t0)
        self.assertEqual(st_next.anomaly_code, AnomalyCode.NORMAL)
        self.assertIsNone(st_next.active_ticket_id)
        self.assertEqual(len(sm.tickets), 1)

        # 5) Even a brief 1-frame OCCUPIED flicker followed by 60m EMPTY in the SAME CHECKED_IN session stays suppressed
        step(125, VisionState.OCCUPIED, 0.65, BookingStatus.CHECKED_IN, "R_1", t0)
        for m in range(130, 195, 5):
            st_flick = step(m, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_1", t0)
            self.assertEqual(st_flick.anomaly_code, AnomalyCode.NORMAL)
        self.assertEqual(len(sm.tickets), 1)

        # 6) New booking session (TEMP_LEAVE -> new CHECKED_IN R_2) clears suppression and allows genuine future EP34
        t_new = t0 + timedelta(minutes=200)
        step(195, VisionState.EMPTY, 1.0, BookingStatus.TEMP_LEAVE, "R_1", t0 + timedelta(minutes=195))
        for m in range(200, 250, 5):
            st_new = step(m, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_2", t_new)
        self.assertEqual(st_new.anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)
        self.assertEqual(len(sm.tickets), 2)

        # 7) Revoking a FALSE_POSITIVE clears suppression and restores active ticket immediately
        tk2 = sm.tickets[1]
        sm.review_ticket(tk2.ticket_id, "FALSE_POSITIVE", "误判测试", reviewed_at=t0 + timedelta(minutes=245))
        self.assertEqual(sm.realtime_states["LC2-E-030"].anomaly_code, AnomalyCode.NORMAL)
        st_sup = step(250, VisionState.EMPTY, 1.0, BookingStatus.CHECKED_IN, "R_2", t_new)
        self.assertEqual(st_sup.anomaly_code, AnomalyCode.NORMAL)
        revoked = sm.revoke_ticket_review(
            tk2.ticket_id,
            at=t0 + timedelta(minutes=250),
            frame_index=51,
            coverage=VisionCoverage.PARTIAL,
            booking=BookingSnapshot(
                seat_id="LC2-E-030",
                as_of=t0 + timedelta(minutes=250),
                booking_status=BookingStatus.CHECKED_IN,
                booking_status_since=t_new,
                reservation_token="R_2",
                user_hash="U_test_fp",
            ),
            vision=deb.update(
                VisionSample(seat_id="LC2-E-030", captured_at=t0 + timedelta(minutes=250), raw_state=VisionState.EMPTY, confidence=1.0),
                VisionCoverage.PARTIAL,
            ),
        )
        self.assertIn(revoked.status, (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY))
        self.assertEqual(sm.realtime_states["LC2-E-030"].anomaly_code, AnomalyCode.CHECKED_IN_EMPTY)

    def test_false_positive_ep2_suppresses_cross_episode_ep1c_for_same_items(self) -> None:
        """Dismissing EP2 (FREE + ITEMS_ONLY) as FALSE_POSITIVE suppresses immediate EP1C on RESERVED_UNCHECKED
        while the same continuous ITEMS_ONLY span persists, and expires once vision returns to EMPTY.
        """
        cfg = RuleConfig.c200_5min_replay()
        deb = SeatVisionDebouncer(cfg)
        sm = AnomalyStateMachine(cfg)
        t0 = datetime(2026, 10, 29, 13, 0, 0)

        for m in range(0, 20, 5):
            at = t0 + timedelta(minutes=m)
            v = deb.update(VisionSample("LC2-E-095", at, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
            st = sm.step_seat(
                seat_id="LC2-E-095",
                at=at,
                frame_index=m // 5 + 1,
                coverage=VisionCoverage.FULL,
                booking=BookingSnapshot(
                    seat_id="LC2-E-095",
                    as_of=at,
                    booking_status=BookingStatus.FREE,
                    booking_status_since=t0,
                ),
                vision=v,
            )
        self.assertEqual(st.anomaly_code, AnomalyCode.UNRESERVED_ITEMS)
        tk = sm.tickets[0]
        sm.review_ticket(tk.ticket_id, "FALSE_POSITIVE", "固定设施误检", reviewed_at=t0 + timedelta(minutes=15))

        # Next frame: someone reserves the seat (RESERVED_UNCHECKED) while same ITEMS_ONLY continues -> must stay NORMAL
        at_next = t0 + timedelta(minutes=20)
        v_next = deb.update(VisionSample("LC2-E-095", at_next, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
        st_next = sm.step_seat(
            seat_id="LC2-E-095",
            at=at_next,
            frame_index=5,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot(
                seat_id="LC2-E-095",
                as_of=at_next,
                booking_status=BookingStatus.RESERVED_UNCHECKED,
                booking_status_since=at_next,
                reservation_token="R_NEW",
                user_hash="U_new",
                reservation_created_at=t0 + timedelta(minutes=18),
            ),
            vision=v_next,
        )
        self.assertEqual(st_next.anomaly_code, AnomalyCode.NORMAL)
        self.assertEqual(len(sm.tickets), 1)

        # Once desk clears to EMPTY and a brand-new item appears later, EP2 triggers normally again
        at_clr = t0 + timedelta(minutes=25)
        v_clr = deb.update(VisionSample("LC2-E-095", at_clr, VisionState.EMPTY, 1.0), VisionCoverage.FULL)
        sm.step_seat(
            seat_id="LC2-E-095",
            at=at_clr,
            frame_index=6,
            coverage=VisionCoverage.FULL,
            booking=BookingSnapshot(
                seat_id="LC2-E-095",
                as_of=at_clr,
                booking_status=BookingStatus.FREE,
                booking_status_since=at_clr,
            ),
            vision=v_clr,
        )
        for m in range(30, 50, 5):
            at = t0 + timedelta(minutes=m)
            v = deb.update(VisionSample("LC2-E-095", at, VisionState.ITEMS_ONLY, 0.7), VisionCoverage.FULL)
            st_new = sm.step_seat(
                seat_id="LC2-E-095",
                at=at,
                frame_index=m // 5 + 1,
                coverage=VisionCoverage.FULL,
                booking=BookingSnapshot(
                    seat_id="LC2-E-095",
                    as_of=at,
                    booking_status=BookingStatus.FREE,
                    booking_status_since=at_clr,
                ),
                vision=v,
            )
        self.assertEqual(st_new.anomaly_code, AnomalyCode.UNRESERVED_ITEMS)
        self.assertEqual(len(sm.tickets), 2)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_c200_false_positive_suppresses_same_session_retrigger_and_causal_replay(self) -> None:
        """On real C200 clean/yolo11x, dismissing TK-0010 (LC2-E-030 @ F55) as FALSE_POSITIVE suppresses
        duplicate same-session EP34 (TK-0018 @ F71) across step-forward AND backward-jump causal replay,
        while revocation restores normal anomaly detection.
        """
        eng = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        eng.switch_image_source("clean")
        eng.switch_model("yolo11x")
        eng._feedback_store = None

        eng.jump_to(54)  # F055 where LC2-E-030 opens EP34
        tk = next(
            (t for t in eng.state_machine.tickets if t.seat_id == "LC2-E-030" and t.status in (TicketStatus.IN_GRACE, TicketStatus.PENDING_VERIFY)),
            None,
        )
        self.assertIsNotNone(tk)
        eng.review_ticket(tk.ticket_id, "FALSE_POSITIVE", "读者伏案遮挡")

        # Step forward past F061 flicker and F071..F080 (previously re-triggered TK-0018!)
        for pos in range(55, 80):
            eng.jump_to(pos)
            st = eng.state_machine.realtime_states["LC2-E-030"]
            self.assertEqual(st.anomaly_code, AnomalyCode.NORMAL, f"re-triggered at pos={pos}")
            self.assertIsNone(st.active_ticket_id)

        # Jump backward before F055 -> must be causally open again at F055-1 -> then re-suppressed from F055..F080
        eng.jump_to(53)
        eng.jump_to(79)
        st_replay = eng.state_machine.realtime_states["LC2-E-030"]
        self.assertEqual(st_replay.anomaly_code, AnomalyCode.NORMAL)
        self.assertIsNone(st_replay.active_ticket_id)


if __name__ == "__main__":
    unittest.main()
