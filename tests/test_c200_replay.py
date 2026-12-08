from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from adapters.c200_replay.booking_adapter import (
    C200ReplayBookingAdapter,
    CleanedGateEvent,
    CleanedReservation,
)
from adapters.c200_replay.clean_excel import clean_c200_excels
from core.models import BookingStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_RES_XLSX = REPO_ROOT / "data/数据支撑/2026-10-29-C200东区座位预约记录.xlsx"
REAL_GATE_XLSX = REPO_ROOT / "data/数据支撑/2026-10-29-主馆闸机记录.xlsx"


class TestC200CausalReplay(unittest.TestCase):
    def test_causal_no_future_leakage_and_gate_state_transitions(self) -> None:
        """Verify strict causal truncation: never peek at future submit, gate, or early real_end."""
        res_early_cancel = CleanedReservation(
            reservation_token="R_001",
            seat_id="LC2-E-004",
            user_hash="U_aaa",
            submit_time=datetime(2026, 10, 28, 22, 0, 0),
            start_time=datetime(2026, 10, 29, 8, 1, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 1, 0),
            real_end_time=datetime(2026, 10, 29, 8, 8, 56),
        )
        res_main = CleanedReservation(
            reservation_token="R_002",
            seat_id="LC2-E-004",
            user_hash="U_aaa",
            submit_time=datetime(2026, 10, 29, 8, 10, 0),
            start_time=datetime(2026, 10, 29, 9, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 30, 0),
            real_end_time=datetime(2026, 10, 29, 17, 35, 25),
        )
        gates = [
            CleanedGateEvent("U_aaa", "IN", datetime(2026, 10, 29, 9, 1, 0)),
            CleanedGateEvent("U_aaa", "OUT", datetime(2026, 10, 29, 11, 59, 0)),
            CleanedGateEvent("U_aaa", "IN", datetime(2026, 10, 29, 12, 45, 0)),
            CleanedGateEvent("U_aaa", "OUT", datetime(2026, 10, 29, 17, 35, 0)),
        ]
        adapter = C200ReplayBookingAdapter([res_early_cancel, res_main], gates)

        # At 08:05: R_001 is active and NOT YET ended; R_002 isn't submitted yet!
        s_0805 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 8, 5, 0))
        self.assertEqual(s_0805.booking_status, BookingStatus.RESERVED_UNCHECKED)
        self.assertEqual(s_0805.reservation_token, "R_001")
        # Must expose scheduled_end (22:01), NEVER leak real_end (08:08:56)
        self.assertEqual(s_0805.current_slot_end_at, datetime(2026, 10, 29, 22, 1, 0))
        self.assertEqual([slot.reservation_token for slot in s_0805.booked_slots], ["R_001"])

        # At 08:09: R_001 has ended, R_002 still not submitted -> FREE
        s_0809 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 8, 9, 0))
        self.assertEqual(s_0809.booking_status, BookingStatus.FREE)
        self.assertEqual(s_0809.booked_slots, [])

        # At 08:30: R_002 submitted at 08:10, starts at 09:00 -> FREE now, visible in booked_slots
        s_0830 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 8, 30, 0))
        self.assertEqual(s_0830.booking_status, BookingStatus.FREE)
        self.assertEqual(s_0830.next_booking_start_at, datetime(2026, 10, 29, 9, 0, 0))
        self.assertEqual(len(s_0830.booked_slots), 1)
        self.assertEqual(s_0830.booked_slots[0].end, datetime(2026, 10, 29, 22, 30, 0))

        # At 09:00: R_002 started, gate IN is at 09:01 (in future!) -> RESERVED_UNCHECKED
        s_0900 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 9, 0, 0))
        self.assertEqual(s_0900.booking_status, BookingStatus.RESERVED_UNCHECKED)

        # At 09:05: gate IN at 09:01 observed -> CHECKED_IN since 09:01
        s_0905 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 9, 5, 0))
        self.assertEqual(s_0905.booking_status, BookingStatus.CHECKED_IN)
        self.assertEqual(s_0905.booking_status_since, datetime(2026, 10, 29, 9, 1, 0))

        # At 12:15: left at 11:59 for lunch, reservation still active -> TEMP_LEAVE since 11:59
        s_1215 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 12, 15, 0))
        self.assertEqual(s_1215.booking_status, BookingStatus.TEMP_LEAVE)
        self.assertEqual(s_1215.booking_status_since, datetime(2026, 10, 29, 11, 59, 0))

        # At 13:00: re-entered at 12:45 -> CHECKED_IN since 12:45
        s_1300 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 13, 0, 0))
        self.assertEqual(s_1300.booking_status, BookingStatus.CHECKED_IN)
        self.assertEqual(s_1300.booking_status_since, datetime(2026, 10, 29, 12, 45, 0))

        # At 17:36: real_end (17:35:25) passed -> FREE
        s_1736 = adapter.get_seat_booking_state("LC2-E-004", datetime(2026, 10, 29, 17, 36, 0))
        self.assertEqual(s_1736.booking_status, BookingStatus.FREE)

    def test_earlier_morning_exit_does_not_misclassify_afternoon_booking_as_temp_leave(self) -> None:
        """User entered 08:00 & exited 10:00; for a 14:00 booking, 14:10 must be RESERVED_UNCHECKED."""
        res_pm = CleanedReservation(
            reservation_token="R_pm",
            seat_id="LC2-E-010",
            user_hash="U_bbb",
            submit_time=datetime(2026, 10, 29, 13, 0, 0),
            start_time=datetime(2026, 10, 29, 14, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 18, 0, 0),
            real_end_time=datetime(2026, 10, 29, 18, 0, 0),
        )
        gates = [
            CleanedGateEvent("U_bbb", "IN", datetime(2026, 10, 29, 8, 0, 0)),
            CleanedGateEvent("U_bbb", "OUT", datetime(2026, 10, 29, 10, 0, 0)),
        ]
        adapter = C200ReplayBookingAdapter([res_pm], gates)
        snap = adapter.get_seat_booking_state("LC2-E-010", datetime(2026, 10, 29, 14, 10, 0))
        self.assertEqual(snap.booking_status, BookingStatus.RESERVED_UNCHECKED)
        self.assertEqual(snap.booking_status_since, datetime(2026, 10, 29, 14, 0, 0))

    def test_pre_entry_before_reservation_start_marks_checked_in_at_start(self) -> None:
        """User enters at 07:55 for an 08:01 reservation -> CHECKED_IN starting at 08:01."""
        res = CleanedReservation(
            reservation_token="R_early",
            seat_id="LC2-E-005",
            user_hash="U_ccc",
            submit_time=datetime(2026, 10, 28, 22, 0, 0),
            start_time=datetime(2026, 10, 29, 8, 1, 0),
            scheduled_end_time=datetime(2026, 10, 29, 13, 52, 0),
            real_end_time=datetime(2026, 10, 29, 13, 52, 0),
        )
        gates = [CleanedGateEvent("U_ccc", "IN", datetime(2026, 10, 29, 7, 55, 0))]
        adapter = C200ReplayBookingAdapter([res], gates)
        snap = adapter.get_seat_booking_state("LC2-E-005", datetime(2026, 10, 29, 8, 5, 0))
        self.assertEqual(snap.booking_status, BookingStatus.CHECKED_IN)
        self.assertEqual(snap.booking_status_since, datetime(2026, 10, 29, 8, 1, 0))

    def test_pre_start_cancellation_does_not_pollute_free_since(self) -> None:
        """Canceled future booking (real_end <= start) must not overwrite FREE booking_status_since."""
        morning_res = CleanedReservation(
            reservation_token="R_morn",
            seat_id="LC2-E-061",
            user_hash="U_morn",
            submit_time=datetime(2026, 10, 28, 22, 0, 0),
            start_time=datetime(2026, 10, 29, 9, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 15, 0, 0),
            real_end_time=datetime(2026, 10, 29, 14, 25, 0),
        )
        canceled_evening = CleanedReservation(
            reservation_token="R_cancel",
            seat_id="LC2-E-061",
            user_hash="U_eve",
            submit_time=datetime(2026, 10, 29, 18, 0, 0),
            start_time=datetime(2026, 10, 29, 19, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 0, 0),
            real_end_time=datetime(2026, 10, 29, 18, 47, 17),
        )
        adapter = C200ReplayBookingAdapter([morning_res, canceled_evening], [])
        snap = adapter.get_seat_booking_state("LC2-E-061", datetime(2026, 10, 29, 18, 50, 0))
        self.assertEqual(snap.booking_status, BookingStatus.FREE)
        self.assertEqual(snap.booking_status_since, datetime(2026, 10, 29, 14, 25, 0))

    def test_consecutive_gate_in_does_not_reset_checked_in_since(self) -> None:
        """Missed exit scan resulting in IN -> IN must keep original CHECKED_IN since timestamp."""
        res = CleanedReservation(
            reservation_token="R_024",
            seat_id="LC2-E-024",
            user_hash="U_024",
            submit_time=datetime(2026, 10, 28, 22, 0, 0),
            start_time=datetime(2026, 10, 29, 9, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 0, 0),
            real_end_time=datetime(2026, 10, 29, 22, 0, 0),
        )
        gates = [
            CleanedGateEvent("U_024", "IN", datetime(2026, 10, 29, 9, 13, 55)),
            CleanedGateEvent("U_024", "IN", datetime(2026, 10, 29, 12, 40, 15)),
            CleanedGateEvent("U_024", "IN", datetime(2026, 10, 29, 17, 58, 16)),
        ]
        adapter = C200ReplayBookingAdapter([res], gates)
        snap = adapter.get_seat_booking_state("LC2-E-024", datetime(2026, 10, 29, 18, 5, 0))
        self.assertEqual(snap.booking_status, BookingStatus.CHECKED_IN)
        self.assertEqual(snap.booking_status_since, datetime(2026, 10, 29, 9, 13, 55))

    def test_pre_start_checkin_then_immediate_exit_is_temp_leave(self) -> None:
        """Swiping IN then OUT within 10min before start_time (after submit) counts as TEMP_LEAVE."""
        res = CleanedReservation(
            reservation_token="R_159",
            seat_id="LC2-E-055",
            user_hash="U_dinner",
            submit_time=datetime(2026, 10, 29, 17, 28, 3),
            start_time=datetime(2026, 10, 29, 17, 29, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 30, 0),
            real_end_time=datetime(2026, 10, 29, 21, 8, 50),
        )
        gates = [
            CleanedGateEvent("U_dinner", "IN", datetime(2026, 10, 29, 17, 28, 26)),
            CleanedGateEvent("U_dinner", "OUT", datetime(2026, 10, 29, 17, 28, 46)),
            CleanedGateEvent("U_dinner", "IN", datetime(2026, 10, 29, 18, 20, 22)),
        ]
        adapter = C200ReplayBookingAdapter([res], gates)
        snap_out = adapter.get_seat_booking_state("LC2-E-055", datetime(2026, 10, 29, 17, 45, 0))
        self.assertEqual(snap_out.booking_status, BookingStatus.TEMP_LEAVE)
        self.assertEqual(snap_out.booking_status_since, datetime(2026, 10, 29, 17, 28, 46))
        self.assertEqual(snap_out.booked_slots[0].user_hash, "U_dinner")

        snap_back = adapter.get_seat_booking_state("LC2-E-055", datetime(2026, 10, 29, 18, 25, 0))
        self.assertEqual(snap_back.booking_status, BookingStatus.CHECKED_IN)
        self.assertEqual(snap_back.booking_status_since, datetime(2026, 10, 29, 18, 20, 22))

    def test_earlier_in_out_outside_10min_pre_window_stays_reserved_unchecked(self) -> None:
        """IN->OUT earlier than 10 min before start_time must NOT be misclassified as TEMP_LEAVE."""
        res = CleanedReservation(
            reservation_token="R_pm2",
            seat_id="LC2-E-056",
            user_hash="U_early_exit",
            submit_time=datetime(2026, 10, 29, 8, 0, 0),
            start_time=datetime(2026, 10, 29, 19, 0, 0),
            scheduled_end_time=datetime(2026, 10, 29, 22, 0, 0),
            real_end_time=datetime(2026, 10, 29, 22, 0, 0),
        )
        gates = [
            CleanedGateEvent("U_early_exit", "IN", datetime(2026, 10, 29, 10, 0, 0)),
            CleanedGateEvent("U_early_exit", "OUT", datetime(2026, 10, 29, 15, 0, 0)),
        ]
        adapter = C200ReplayBookingAdapter([res], gates)
        snap = adapter.get_seat_booking_state("LC2-E-056", datetime(2026, 10, 29, 19, 10, 0))
        self.assertEqual(snap.booking_status, BookingStatus.RESERVED_UNCHECKED)
        self.assertEqual(snap.booking_status_since, datetime(2026, 10, 29, 19, 0, 0))

    @unittest.skipUnless(
        REAL_RES_XLSX.exists() and REAL_GATE_XLSX.exists(),
        "Real C200 Excel files not present locally",
    )
    def test_real_c200_excel_cleaning_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            summary = clean_c200_excels(REAL_RES_XLSX, REAL_GATE_XLSX, tmp_path)

            self.assertEqual(summary["cleaned_reservation_rows"], 317)
            self.assertEqual(summary["unique_seats"], 108)
            self.assertEqual(summary["unique_reservation_users"], 225)
            self.assertEqual(summary["cleaned_gate_rows"], 719)
            self.assertEqual(summary["matched_gate_users"], 219)
            self.assertEqual(summary["excluded_same_name_false_positive_gate_rows"], 23)
            self.assertTrue(summary["pii_stripped"])

            res_data = json.loads((tmp_path / "c200_reservations.json").read_text(encoding="utf-8"))
            gate_data = json.loads((tmp_path / "c200_gate_events.json").read_text(encoding="utf-8"))
            for forbidden_key in ("申请人姓名", "申请人学工号", "姓名", "学工号", "所属部门"):
                self.assertNotIn(forbidden_key, res_data[0])
                self.assertNotIn(forbidden_key, gate_data[0])

            adapter = C200ReplayBookingAdapter.from_cleaned_dir(tmp_path)
            self.assertEqual(len(adapter.list_seats()), 108)

            # Verify real case LC2-E-003 (13:45 IN, 17:53 OUT dinner, 19:09 IN, 22:14 OUT)
            self.assertEqual(
                adapter.get_seat_booking_state("LC2-E-003", datetime(2026, 10, 29, 13, 35, 0)).booking_status,
                BookingStatus.RESERVED_UNCHECKED,
            )
            self.assertEqual(
                adapter.get_seat_booking_state("LC2-E-003", datetime(2026, 10, 29, 14, 0, 0)).booking_status,
                BookingStatus.CHECKED_IN,
            )
            self.assertEqual(
                adapter.get_seat_booking_state("LC2-E-003", datetime(2026, 10, 29, 18, 15, 0)).booking_status,
                BookingStatus.TEMP_LEAVE,
            )
            self.assertEqual(
                adapter.get_seat_booking_state("LC2-E-003", datetime(2026, 10, 29, 19, 30, 0)).booking_status,
                BookingStatus.CHECKED_IN,
            )
            self.assertEqual(
                adapter.get_seat_booking_state("LC2-E-003", datetime(2026, 10, 29, 22, 20, 0)).booking_status,
                BookingStatus.FREE,
            )

            snap_1445 = adapter.get_all_booking_states(datetime(2026, 10, 29, 14, 45, 0))
            checked_in_count = sum(
                1 for s in snap_1445.values() if s.booking_status == BookingStatus.CHECKED_IN
            )
            self.assertGreater(checked_in_count, 50)


if __name__ == "__main__":
    unittest.main()
