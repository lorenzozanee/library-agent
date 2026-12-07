from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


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


@dataclass(frozen=True)
class BookedSlot:
    start: datetime
    end: datetime
    reservation_token: str

    def to_dict(self) -> dict[str, str]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "reservation_token": self.reservation_token,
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
