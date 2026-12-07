from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from core.models import BookingSnapshot


class BookingAdapter(ABC):
    """Generic read-only booking & schedule provider interface.

    Both the C200 offline causal replay adapter and any future live JWB API
    adapter implement this contract so core/tools/agent remain scenario-agnostic.
    """

    @abstractmethod
    def list_seats(self) -> list[str]:
        """Return all managed seat IDs in deterministic order."""

    @abstractmethod
    def get_seat_booking_state(self, seat_id: str, at: datetime) -> BookingSnapshot:
        """Return causal booking snapshot for one seat at timestamp `at`."""

    @abstractmethod
    def get_all_booking_states(self, at: datetime) -> dict[str, BookingSnapshot]:
        """Return causal booking snapshots for all seats at timestamp `at`."""
