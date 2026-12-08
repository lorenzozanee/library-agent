from __future__ import annotations

import os
import threading
import unittest
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from adapters.weather_cache import WeatherSunlightCache
from agent.orchestrator import SeatAgentOrchestrator
from core.replay_engine import LibraryReplayEngine
from tools.registry import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (REPO_ROOT / "data/cleaned/c200_vision_yolo11s.json").exists()
    and (REPO_ROOT / "data/cleaned/c200_weather_hourly.json").exists(),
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

    def test_real_20261029_hourly_weather_and_sunlight_inference(self) -> None:
        self.assertEqual(len(self.weather.hourly_records), 24)

        # 08:00: low direct radiation (0 W/m²) -> gentle morning light, no glare
        w08 = self.weather.query(window_orientation="东", target_time="08:15")
        self.assertEqual(w08["target_hour"], 8)
        self.assertAlmostEqual(w08["temperature_c"], 18.1, places=1)
        self.assertFalse(w08["has_direct_glare"])

        # 10:00: strong direct radiation (404 W/m²) -> east morning glare True
        w10 = self.weather.query(window_orientation="东", target_time="10:00")
        self.assertEqual(w10["target_hour"], 10)
        self.assertGreaterEqual(w10["direct_radiation_wm2"], 300.0)
        self.assertTrue(w10["has_direct_glare"])
        self.assertFalse(w10["has_west_sun"])

        # 14:00: overcast (100% cloud cover, 0 W/m² direct) -> no glare even on west window
        w14_east = self.weather.query(window_orientation="东", target_time="14:30")
        self.assertEqual(w14_east["cloud_cover_pct"], 100)
        self.assertFalse(w14_east["has_direct_glare"])
        self.assertIn("漫射", w14_east["sunlight_note"])

        w14_west = self.weather.query(window_orientation="西", target_time="14:30")
        self.assertFalse(w14_west["has_west_sun"])
        self.assertFalse(w14_west["has_direct_glare"])

        # 13:00: direct radiation 273 W/m² -> west window DOES have west sun glare
        w13_west = self.weather.query(window_orientation="西", target_time="13:15")
        self.assertTrue(w13_west["has_west_sun"])
        self.assertTrue(w13_west["has_direct_glare"])

        # 22:00: after sunset (17:08) with real drizzle (0.2 mm) -> indoor lighting + umbrella hint
        w22 = self.weather.query(window_orientation="东", target_time="22:05")
        self.assertEqual(w22["condition"], "毛毛雨")
        self.assertGreater(w22["precipitation_mm"], 0.0)
        self.assertFalse(w22["has_direct_glare"])
        self.assertIn("日落后", w22["glare_risk"])
        self.assertIn("备伞", w22["sunlight_note"])

        # Pre-sunrise (05:00) vs pre-sunset (17:00) exact minute boundary checks
        w05 = self.weather.query(window_orientation="朝东", target_time="05:00")
        self.assertEqual(w05["window_orientation"], "东")
        self.assertIn("日出前", w05["glare_risk"])
        self.assertIn("日出前", w05["sunlight_note"])

        w1700 = self.weather.query(window_orientation="东向", target_time="17:00")
        self.assertNotIn("日落后", w1700["glare_risk"])
        w1710 = self.weather.query(window_orientation="东", target_time="17:10")
        self.assertIn("日落后", w1710["glare_risk"])

        # Parsing safety: int (incl. 0), ISO timestamps, fallback_now, and invalid inputs
        fb = datetime(2026, 10, 29, 9, 30, 0)
        self.assertEqual(self.weather.query(target_time=0, fallback_now=fb)["target_hour"], 0)
        self.assertEqual(self.weather.query(target_time=10, fallback_now=fb)["target_hour"], 10)
        self.assertEqual(self.weather.query(target_time="9", fallback_now=fb)["target_hour"], 9)
        self.assertEqual(
            self.weather.query(target_time="2026-10-29T10:30:00", fallback_now=fb)["target_hour"], 10
        )
        self.assertEqual(
            self.weather.query(target_time="2026-10-29 14:15", fallback_now=fb)["target_hour"], 14
        )
        self.assertEqual(self.weather.query(target_time=None, fallback_now=fb)["target_hour"], 9)
        self.assertEqual(self.weather.query(target_time="114:00", fallback_now=fb)["target_hour"], 9)
        self.assertEqual(self.weather.query(target_time="25:00", fallback_now=fb)["target_hour"], 9)
        self.assertEqual(self.weather.query(target_time="invalid", fallback_now=fb)["target_hour"], 9)

    def test_api_replay_rules_endpoint_and_analytics_sync(self) -> None:
        from fastapi.testclient import TestClient
        import api.app as api_app

        client = TestClient(api_app.app)
        meta = client.get("/api/meta")
        self.assertEqual(meta.status_code, 200)
        meta_json = meta.json()
        self.assertEqual(meta_json["default_rule_thresholds"]["t1_min"], 10)
        self.assertEqual(meta_json["default_rule_thresholds"]["t2_min"], 15)
        self.assertEqual(meta_json["default_rule_thresholds"]["absence_min"], 45)

        try:
            # Jump to afternoon peak (pos=79, 14:45) so threshold changes measurably affect live tickets/reminders
            r_jump = client.post("/api/replay/jump", json={"pos": 79})
            self.assertEqual(r_jump.status_code, 200)
            snap_def_peak = r_jump.json()
            def_reminders = snap_def_peak["summary"]["total_reminders_sent"]

            r_ok = client.post(
                "/api/replay/rules",
                json={"t1_min": 5, "t2_min": 10, "absence_min": 20},
            )
            self.assertEqual(r_ok.status_code, 200)
            snap = r_ok.json()
            self.assertEqual(snap["pos"], 79)
            self.assertEqual(snap["rule_thresholds"]["t1_min"], 5)
            self.assertEqual(snap["rule_thresholds"]["t2_min"], 10)
            self.assertEqual(snap["rule_thresholds"]["t3_min"], 20)
            self.assertEqual(snap["rule_thresholds"]["t4_min"], 20)
            self.assertEqual(snap["rule_thresholds"]["absence_min"], 20)
            self.assertGreater(snap["summary"]["total_reminders_sent"], def_reminders)

            an = api_app._registry.execute("librarian", "query_zone_analytics", {"metric": "overview"})
            self.assertEqual(an["rule_thresholds"]["absence_min"], 20)

            # Stale episode_id on review must return 409 Conflict (blocks cross-threshold mis-review)
            open_tks = [t for t in snap["tickets"] if t["status"] in ("PENDING_VERIFY", "IN_GRACE")]
            self.assertTrue(open_tks)
            r_stale = client.post(
                f"/api/tickets/{open_tks[0]['ticket_id']}/review",
                json={"decision": "CONFIRMED", "note": "stale", "episode_id": "EP-STALE-MISMATCH"},
            )
            self.assertEqual(r_stale.status_code, 409)

            r_bad_low = client.post(
                "/api/replay/rules",
                json={"t1_min": 1, "t2_min": 15, "absence_min": 45},
            )
            self.assertEqual(r_bad_low.status_code, 422)

            r_bad_high = client.post(
                "/api/replay/rules",
                json={"t1_min": 10, "t2_min": 15, "absence_min": 300},
            )
            self.assertEqual(r_bad_high.status_code, 422)
        finally:
            r_restore = client.post(
                "/api/replay/rules",
                json={"t1_min": 10, "t2_min": 15, "absence_min": 45},
            )
            self.assertEqual(r_restore.status_code, 200)


if __name__ == "__main__":
    unittest.main()
