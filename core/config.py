from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RecheckMode = Literal["delayed_probe", "next_frame", "high_conf_single"]


@dataclass(frozen=True)
class RuleConfig:
    """Scenario-agnostic rule & timing configuration for the core engine."""

    sample_interval_min: int = 1
    timing_tolerance_sec: int = 0
    debounce_window_frames: int = 2
    t1_min: int = 10  # Unreserved person occupancy threshold
    t2_min: int = 15  # Unreserved items-only occupancy threshold
    t3_min: int = 45  # Checked-in empty seat threshold
    t4_min: int = 45  # Checked-in items-only leave threshold
    grace_period_min: int = 10
    anomaly5_recheck_mode: RecheckMode = "delayed_probe"
    anomaly5_high_conf_threshold: float = 0.75
    anomaly5_to_2_cooldown_min: int = 30
    max_reminders_per_booking_day: int = 2
    uncertain_health_min: int = 5
    open_hour: int = 8
    close_hour: int = 22
    close_minute: int = 30
    max_continuous_hours: int = 14

    @classmethod
    def production_1min(cls) -> RuleConfig:
        return cls()

    @classmethod
    def c200_5min_replay(cls) -> RuleConfig:
        return cls(
            sample_interval_min=5,
            timing_tolerance_sec=15,
            debounce_window_frames=1,  # 5-min sparse frames update in real time without 5-10min lag
            t1_min=10,
            t2_min=15,
            t3_min=45,
            t4_min=45,
            grace_period_min=10,
            anomaly5_recheck_mode="high_conf_single",
            anomaly5_high_conf_threshold=0.75,
            anomaly5_to_2_cooldown_min=30,
            max_reminders_per_booking_day=2,
            uncertain_health_min=10,
        )
