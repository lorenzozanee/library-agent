from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.config import RuleConfig
from core.models import DebouncedVisionSnapshot, VisionCoverage, VisionSample, VisionState


@dataclass
class _SeatDebounceMemory:
    confirmed_state: Optional[VisionState] = None
    confirmed_since: Optional[datetime] = None
    unoccupied_since: Optional[datetime] = None
    pending_state: Optional[VisionState] = None
    pending_first_at: Optional[datetime] = None
    pending_count: int = 0
    uncertain_since: Optional[datetime] = None
    recent: deque[VisionSample] = field(default_factory=lambda: deque(maxlen=5))


class SeatVisionDebouncer:
    """Bidirectional sliding-window debouncer with backtrack timestamps.

    Guarantees:
    - Enforces PARTIAL `person_only`: raw ITEMS_ONLY (2) is mapped to EMPTY (0).
    - Bidirectional debounce prevents both 1->2 single-frame flicker and 2->1
      passerby occlusion resetting long-running occupancy timers.
    - Backtracks `vision_state_since` to the FIRST frame of a confirmed transition
      so no occupancy duration is lost.
    - Tracks `unoccupied_since` across combined {EMPTY(0), ITEMS_ONLY(2)} so
      0 <-> 2 desktop fluctuations never reset a CHECKED_IN leave timer.
    - Absorbs single-frame UNCERTAIN (-1); raises `health_alert` after >= uncertain_health_min.
    """

    def __init__(self, config: RuleConfig) -> None:
        self._config = config
        self._memory: dict[str, _SeatDebounceMemory] = {}

    def reset(self) -> None:
        self._memory.clear()

    def update(
        self, sample: VisionSample, coverage: VisionCoverage
    ) -> DebouncedVisionSnapshot:
        effective_raw = sample.raw_state
        if coverage == VisionCoverage.PARTIAL and effective_raw == VisionState.ITEMS_ONLY:
            effective_raw = VisionState.EMPTY

        mem = self._memory.setdefault(sample.seat_id, _SeatDebounceMemory())
        mem.recent.append(
            VisionSample(
                seat_id=sample.seat_id,
                captured_at=sample.captured_at,
                raw_state=effective_raw,
                confidence=sample.confidence,
                item_labels=sample.item_labels,
            )
        )

        # Handle UNCERTAIN (-1): absorb transient single frames; flag persistent occlusion.
        if effective_raw == VisionState.UNCERTAIN:
            if mem.uncertain_since is None:
                mem.uncertain_since = sample.captured_at
            uncertain_sec = (sample.captured_at - mem.uncertain_since).total_seconds()
            health_alert = uncertain_sec >= max(
                0, self._config.uncertain_health_min * 60 - self._config.timing_tolerance_sec
            )
            if mem.confirmed_state is None or health_alert:
                mem.confirmed_state = VisionState.UNCERTAIN
                mem.confirmed_since = mem.uncertain_since
                mem.unoccupied_since = None
                mem.pending_state = None
                mem.pending_first_at = None
                mem.pending_count = 0
            return DebouncedVisionSnapshot(
                seat_id=sample.seat_id,
                updated_at=sample.captured_at,
                raw_state=effective_raw,
                vision_state=VisionState.UNCERTAIN if health_alert else mem.confirmed_state,
                vision_state_since=mem.confirmed_since or sample.captured_at,
                unoccupied_since=mem.unoccupied_since,
                confidence=sample.confidence,
                health_alert=health_alert,
                item_labels=list(sample.item_labels),
            )

        # Non-uncertain frame clears uncertain streak
        mem.uncertain_since = None

        # Bootstrap on very first valid observation
        if mem.confirmed_state is None or mem.confirmed_state == VisionState.UNCERTAIN:
            mem.confirmed_state = effective_raw
            mem.confirmed_since = sample.captured_at
            mem.unoccupied_since = (
                sample.captured_at
                if effective_raw in (VisionState.EMPTY, VisionState.ITEMS_ONLY)
                else None
            )
            mem.pending_state = None
            mem.pending_first_at = None
            mem.pending_count = 0
        elif effective_raw == mem.confirmed_state:
            # Stable observation clears any transient pending transition
            mem.pending_state = None
            mem.pending_first_at = None
            mem.pending_count = 0
            if effective_raw in (VisionState.EMPTY, VisionState.ITEMS_ONLY):
                if mem.unoccupied_since is None:
                    mem.unoccupied_since = mem.confirmed_since
            else:
                mem.unoccupied_since = None
        else:
            # Candidate transition: require `debounce_window_frames` consecutive matching frames
            if mem.pending_state == effective_raw:
                mem.pending_count += 1
            else:
                mem.pending_state = effective_raw
                mem.pending_first_at = sample.captured_at
                mem.pending_count = 1

            needed = max(1, self._config.debounce_window_frames)
            if mem.pending_count >= needed:
                prev_confirmed = mem.confirmed_state
                first_at = mem.pending_first_at or sample.captured_at
                mem.confirmed_state = effective_raw
                mem.confirmed_since = first_at
                mem.pending_state = None
                mem.pending_first_at = None
                mem.pending_count = 0

                if effective_raw == VisionState.OCCUPIED:
                    mem.unoccupied_since = None
                else:
                    # Preserve merged unoccupied_since across 0 <-> 2 transitions!
                    if prev_confirmed not in (VisionState.EMPTY, VisionState.ITEMS_ONLY):
                        mem.unoccupied_since = first_at
                    elif mem.unoccupied_since is None:
                        mem.unoccupied_since = first_at

        return DebouncedVisionSnapshot(
            seat_id=sample.seat_id,
            updated_at=sample.captured_at,
            raw_state=effective_raw,
            vision_state=mem.confirmed_state,
            vision_state_since=mem.confirmed_since or sample.captured_at,
            unoccupied_since=mem.unoccupied_since,
            confidence=sample.confidence,
            health_alert=False,
            item_labels=list(sample.item_labels),
        )
