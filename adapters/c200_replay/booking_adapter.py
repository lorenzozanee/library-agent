from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from adapters.base import BookingAdapter
from core.models import BookedSlot, BookingSnapshot, BookingStatus


def _to_naive_local(dt: datetime | str) -> datetime:
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt)
    else:
        parsed = dt
    if parsed.tzinfo is not None:
        return parsed.replace(tzinfo=None)
    return parsed


@dataclass(frozen=True)
class CleanedReservation:
    reservation_token: str
    seat_id: str
    user_hash: str
    submit_time: datetime
    start_time: datetime
    scheduled_end_time: datetime
    real_end_time: datetime


@dataclass(frozen=True)
class CleanedGateEvent:
    user_hash: str
    direction: str  # "IN" or "OUT"
    event_time: datetime
    device_name: str = ""


class C200ReplayBookingAdapter(BookingAdapter):
    """Strict causal (no-future-leakage) replay adapter for C200 cleaned logs.

    At query time `at`, this adapter guarantees:
    1. Reservations with `submit_time > at` are invisible.
    2. For reservations with `real_end_time > at`, `real_end_time` is hidden;
       only `scheduled_end_time` is exposed (no peeking into early releases).
    3. Gate events with `event_time > at` are invisible.
    """

    def __init__(
        self,
        reservations: Iterable[CleanedReservation],
        gate_events: Iterable[CleanedGateEvent],
        seats: Iterable[str] | None = None,
    ) -> None:
        self._reservations_by_seat: dict[str, list[CleanedReservation]] = defaultdict(list)
        all_seats: set[str] = set(seats or ())
        for r in reservations:
            self._reservations_by_seat[r.seat_id].append(r)
            all_seats.add(r.seat_id)
        for seat_id in self._reservations_by_seat:
            self._reservations_by_seat[seat_id].sort(
                key=lambda r: (r.start_time, r.submit_time, r.reservation_token)
            )
        self._seats = sorted(all_seats)

        self._gates_by_user: dict[str, list[CleanedGateEvent]] = defaultdict(list)
        for g in gate_events:
            self._gates_by_user[g.user_hash].append(g)
        for user_hash in self._gates_by_user:
            self._gates_by_user[user_hash].sort(key=lambda g: (g.event_time, g.direction))

    @classmethod
    def from_cleaned_dir(cls, cleaned_dir: Path) -> C200ReplayBookingAdapter:
        res_raw = json.loads((cleaned_dir / "c200_reservations.json").read_text(encoding="utf-8"))
        gate_raw = json.loads((cleaned_dir / "c200_gate_events.json").read_text(encoding="utf-8"))

        reservations = [
            CleanedReservation(
                reservation_token=item["reservation_token"],
                seat_id=item["seat_id"],
                user_hash=item["user_hash"],
                submit_time=_to_naive_local(item["submit_time"]),
                start_time=_to_naive_local(item["start_time"]),
                scheduled_end_time=_to_naive_local(item["scheduled_end_time"]),
                real_end_time=_to_naive_local(item["real_end_time"]),
            )
            for item in res_raw
        ]
        gate_events = [
            CleanedGateEvent(
                user_hash=item["user_hash"],
                direction=item["direction"],
                event_time=_to_naive_local(item["event_time"]),
                device_name=item.get("device_name", ""),
            )
            for item in gate_raw
        ]
        return cls(reservations=reservations, gate_events=gate_events)

    def list_seats(self) -> list[str]:
        return list(self._seats)

    def _deduce_status_from_gates(
        self, reservation: CleanedReservation, at: datetime
    ) -> tuple[BookingStatus, datetime]:
        """Deduce RESERVED_UNCHECKED / CHECKED_IN / TEMP_LEAVE using only events <= at."""
        events = [
            ev for ev in self._gates_by_user.get(reservation.user_hash, ()) if ev.event_time <= at
        ]
        # Determine whether the reader was already inside the library when reservation started.
        # Also detect the rare pre-start check-in + immediate exit pattern:
        # e.g., reader submits at 17:28:03 for 17:29:00 start, swipes IN at 17:28:26 to check in,
        # and swipes OUT at 17:28:46 for a meal TEMP_LEAVE before start_time.
        inside_at_start = False
        pre_window_start = max(
            reservation.submit_time,
            reservation.start_time - timedelta(minutes=10),
        )
        saw_pre_window_in = False
        last_pre_window_out: datetime | None = None
        for ev in events:
            if ev.event_time <= reservation.start_time:
                inside_at_start = ev.direction == "IN"
                if ev.event_time >= pre_window_start:
                    if ev.direction == "IN":
                        saw_pre_window_in = True
                        last_pre_window_out = None
                    elif ev.direction == "OUT" and saw_pre_window_in:
                        if last_pre_window_out is None:
                            last_pre_window_out = ev.event_time
            else:
                break

        if inside_at_start:
            checked_in = True
            status = BookingStatus.CHECKED_IN
            since = reservation.start_time
        elif saw_pre_window_in and last_pre_window_out is not None:
            checked_in = True
            status = BookingStatus.TEMP_LEAVE
            since = last_pre_window_out
        else:
            checked_in = False
            status = BookingStatus.RESERVED_UNCHECKED
            since = reservation.start_time

        for ev in events:
            if ev.event_time <= reservation.start_time:
                continue
            if ev.direction == "IN":
                # Do not reset CHECKED_IN timestamp on consecutive IN->IN (e.g. missed exit scan).
                if status != BookingStatus.CHECKED_IN:
                    checked_in = True
                    status = BookingStatus.CHECKED_IN
                    since = ev.event_time
            elif ev.direction == "OUT" and checked_in:
                if status != BookingStatus.TEMP_LEAVE:
                    status = BookingStatus.TEMP_LEAVE
                    since = ev.event_time

        return status, since

    def get_seat_booking_state(self, seat_id: str, at: datetime) -> BookingSnapshot:
        now = _to_naive_local(at)
        seat_reservations = self._reservations_by_seat.get(seat_id, ())

        # Causal filter: only reservations already submitted AND not yet ended/canceled by `now`.
        # Checking both `real_end_time` and `scheduled_end_time` also bounds JWB's ~10-57s batch
        # release skew so a slot ends no later than its scheduled end.
        visible_unreleased = [
            r
            for r in seat_reservations
            if r.submit_time <= now and r.real_end_time > now and r.scheduled_end_time > now
        ]

        # Expose only scheduled intervals (never leak future real_end_time).
        booked_slots = [
            BookedSlot(
                start=r.start_time,
                end=r.scheduled_end_time,
                reservation_token=r.reservation_token,
                user_hash=r.user_hash,
            )
            for r in visible_unreleased
        ]

        active_candidates = [r for r in visible_unreleased if r.start_time <= now]
        future_candidates = [r for r in visible_unreleased if r.start_time > now]
        next_booking_start = future_candidates[0].start_time if future_candidates else None

        if not active_candidates:
            # Find the latest release time <= now as FREE since timestamp (if any).
            # Exclude pre-start cancellations (`real_end_time <= start_time`) that never took effect.
            ended_before = [
                min(r.real_end_time, r.scheduled_end_time)
                for r in seat_reservations
                if (
                    r.submit_time <= now
                    and r.real_end_time > r.start_time
                    and min(r.real_end_time, r.scheduled_end_time) <= now
                )
            ]
            free_since = max(ended_before) if ended_before else None
            return BookingSnapshot(
                seat_id=seat_id,
                as_of=now,
                booking_status=BookingStatus.FREE,
                booking_status_since=free_since,
                next_booking_start_at=next_booking_start,
                booked_slots=booked_slots,
            )

        # If a rare boundary overlap exists, pick the latest submitted / started active booking.
        active = max(active_candidates, key=lambda r: (r.start_time, r.submit_time))
        status, status_since = self._deduce_status_from_gates(active, now)

        return BookingSnapshot(
            seat_id=seat_id,
            as_of=now,
            booking_status=status,
            booking_status_since=status_since,
            reservation_token=active.reservation_token,
            user_hash=active.user_hash,
            reservation_created_at=active.submit_time,
            current_slot_end_at=active.scheduled_end_time,  # Causal: never expose future real_end_time
            next_booking_start_at=next_booking_start,
            booked_slots=booked_slots,
        )

    def get_all_booking_states(self, at: datetime) -> dict[str, BookingSnapshot]:
        return {seat_id: self.get_seat_booking_state(seat_id, at) for seat_id in self._seats}
