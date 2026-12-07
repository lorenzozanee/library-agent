from __future__ import annotations

import os
import threading
import unittest
from pathlib import Path

from dotenv import load_dotenv

from adapters.weather_cache import WeatherSunlightCache
from agent.orchestrator import SeatAgentOrchestrator
from core.replay_engine import LibraryReplayEngine
from tools.registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (REPO_ROOT / "data/cleaned/c200_vision_yolo11s.json").exists(),
    "Real C200 cleaned files not present",
)
class TestToolsAndAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        cls.engine.jump_to(79)  # Frame 080: 14:45:27 peak afternoon
        cls.weather = WeatherSunlightCache()
        cls.registry = ToolRegistry(cls.engine, cls.weather)

    def test_role_whitelist_blocks_reader_from_write_or_admin_tools(self) -> None:
        self.assertEqual(
            self.registry.allowed_tools("reader"),
            ["get_weather_sunlight", "query_available_seats"],
        )
        with self.assertRaises(PermissionError):
            self.registry.execute(
                "reader",
                "send_reader_reminder",
                {
                    "episode_id": "EPX",
                    "reservation_token": "R1",
                    "seat_id": "LC2-E-001",
                    "template_type": "EMPTY_SEAT",
                    "message": "hack",
                },
            )
        with self.assertRaises(PermissionError):
            self.registry.execute("reader", "query_zone_analytics", {"metric": "overview"})

    def test_query_available_seats_future_window_and_filters(self) -> None:
        res = self.registry.execute(
            "reader",
            "query_available_seats",
            {
                "start_time": "15:00",
                "duration_hours": 3.0,
                "desk_type": "单人高隔板卡座",
                "is_window": True,
                "avoid_pillar": True,
                "limit": 3,
            },
        )
        self.assertEqual(res["requested_window"], ["15:00", "18:00"])
        for rec in res["recommendations"]:
            self.assertEqual(rec["desk_type"], "单人高隔板卡座")
            self.assertFalse(rec["near_pillar"])
            self.assertGreaterEqual(rec["continuous_free_hours"], 3.0)

    def test_librarian_analytics_and_seat_detail(self) -> None:
        an = self.registry.execute("librarian", "query_zone_analytics", {"metric": "pending_tickets"})
        self.assertIn("pending_verify_count", an)
        self.assertIn("pending_tickets", an)

        detail = self.registry.execute(
            "librarian", "get_seat_detail_and_history", {"seat_id": "LC2-E-097", "window_min": 300}
        )
        self.assertEqual(detail["seat_id"], "LC2-E-097")
        self.assertGreater(len(detail["recent_history"]), 0)

    def test_live_sjtu_deepseek_chat_tool_calling_smoke(self) -> None:
        load_dotenv(REPO_ROOT / ".env", override=False)
        if not os.environ.get("LLM_API_KEY"):
            self.skipTest("LLM_API_KEY not configured")
        orch = SeatAgentOrchestrator(self.registry, repo_root=REPO_ROOT)
        events = list(
            orch.stream_chat(
                role="reader",
                user_message="帮我找一个现在开始能连坐2小时、靠窗、避开柱子的安静单人座位",
                current_time_iso=self.engine.current_time.isoformat(),
            )
        )
        event_types = [e["type"] for e in events]
        self.assertIn("intent", event_types)
        self.assertIn("tool_call", event_types)
        self.assertIn("delta", event_types)
        self.assertIn("done", event_types)
        done_evt = [e for e in events if e["type"] == "done"][-1]
        self.assertFalse(done_evt["data"]["used_fallback"], f"Live LLM fell back unexpectedly: {events}")

    def test_query_available_seats_past_or_inverted_window_and_bad_time(self) -> None:
        # Jump to 20:00 evening peak and query past window 14:00~17:00
        lock = threading.RLock()
        eng = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        eng.jump_to(142)  # ~20:00
        reg = ToolRegistry(eng, self.weather, lock=lock)

        res_past = reg.execute(
            "reader",
            "query_available_seats",
            {"start_time": "14:00", "end_time": "17:00", "limit": 3},
        )
        self.assertEqual(res_past["total_matched"], 0)
        self.assertEqual(res_past["recommendations"], [])
        self.assertIn("早于当前时刻", res_past["note"])

        with self.assertRaises(ValueError):
            reg.execute("reader", "query_available_seats", {"start_time": "25:99"})

    def test_concurrent_replay_and_tool_execution_thread_safety(self) -> None:
        lock = threading.RLock()
        eng = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
        reg = ToolRegistry(eng, self.weather, lock=lock)
        errors: list[Exception] = []

        def playback_worker() -> None:
            try:
                for pos in [10, 40, 80, 120, 40, 80]:
                    with lock:
                        eng.jump_to(pos)
            except Exception as exc:
                errors.append(exc)

        def query_worker() -> None:
            try:
                for _ in range(15):
                    reg.execute("reader", "query_available_seats", {"duration_hours": 2.0, "limit": 3})
                    reg.execute("librarian", "query_zone_analytics", {"metric": "overview"})
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=playback_worker)
        t2 = threading.Thread(target=query_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
