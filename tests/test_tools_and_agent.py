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

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_api_false_positive_reason_revoke_evolution_and_portal_routes(self) -> None:
        import tempfile
        from fastapi.testclient import TestClient
        import api.app as api_app
        from core.feedback_store import FalsePositiveFeedbackStore

        client = TestClient(api_app.app)
        orig_store = api_app._engine._feedback_store
        orig_pos = api_app._engine.current_pos
        with tempfile.TemporaryDirectory() as td:
            api_app._engine._feedback_store = FalsePositiveFeedbackStore(Path(td))
            try:
                # Root path redirects to /staff; /staff and /reader serve HTML
                r_root = client.get("/", follow_redirects=False)
                self.assertEqual(r_root.status_code, 302)
                self.assertEqual(r_root.headers.get("location"), "/staff")
                for route in ("/staff", "/reader"):
                    r = client.get(route)
                    self.assertEqual(r.status_code, 200)
                    self.assertIn("text/html", r.headers.get("content-type", ""))

                # Reader query includes suggested_slot for booking map
                recs = api_app._registry.execute(
                    "reader",
                    "query_available_seats",
                    {"start_time": "14:45", "duration_hours": 3.0, "limit": 3},
                )
                self.assertTrue(recs["recommendations"])
                self.assertIn("suggested_slot", recs["recommendations"][0])

                # Jump to 14:45 peak and test FALSE_POSITIVE reason requirement + persistence + revoke deletion
                snap = client.post("/api/replay/jump", json={"pos": 79}).json()
                open_tks = [t for t in snap["tickets"] if t["status"] == "PENDING_VERIFY"]
                self.assertTrue(open_tks)
                target = open_tks[0]

                # Empty reason must fail 400
                r_empty = client.post(
                    f"/api/tickets/{target['ticket_id']}/review",
                    json={"decision": "FALSE_POSITIVE", "note": "   ", "episode_id": target["episode_id"]},
                )
                self.assertEqual(r_empty.status_code, 400)

                # Valid FALSE_POSITIVE stores report in server evolution queue
                r_fp = client.post(
                    f"/api/tickets/{target['ticket_id']}/review",
                    json={
                        "decision": "FALSE_POSITIVE",
                        "note": "馆员现场核验为固定设施误检",
                        "episode_id": target["episode_id"],
                    },
                )
                self.assertEqual(r_fp.status_code, 200)
                self.assertEqual(r_fp.json()["ticket"]["status"], "FALSE_POSITIVE")

                r_list = client.get("/api/evolution/false-positives?status=PENDING")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(r_list.json()["count"], 1)
                report_rec = r_list.json()["reports"][0]
                report_id = report_rec["report_id"]
                self.assertTrue(report_rec.get("evidence_image_file"))

                # Evidence photo snapshot endpoint serves exact saved file and falls back when absent
                saved_img_path = Path(td) / report_rec["evidence_image_file"]
                self.assertTrue(saved_img_path.is_file())
                saved_bytes = saved_img_path.read_bytes()
                self.assertTrue(saved_bytes.startswith(b"\xff\xd8"))
                r_img = client.get(f"/api/evolution/false-positives/{report_id}/evidence.jpg")
                self.assertEqual(r_img.status_code, 200)
                self.assertEqual(r_img.headers.get("content-type"), "image/jpeg")
                self.assertEqual(r_img.content, saved_bytes)

                # Mutate saved snapshot to prove snapshot file is served directly (not live crop)
                sentinel_jpg = b"\xff\xd8\xff\xe0SNAPSHOT_SENTINEL\xff\xd9"
                saved_img_path.write_bytes(sentinel_jpg)
                r_img_snap = client.get(f"/api/evolution/false-positives/{report_id}/evidence.jpg")
                self.assertEqual(r_img_snap.status_code, 200)
                self.assertEqual(r_img_snap.content, sentinel_jpg)

                # Removing snapshot file exercises dynamic crop fallback for legacy records
                saved_img_path.unlink()
                r_img_fallback = client.get(f"/api/evolution/false-positives/{report_id}/evidence.jpg")
                self.assertEqual(r_img_fallback.status_code, 200)
                self.assertEqual(r_img_fallback.content, saved_bytes)

                # Resolve endpoint works
                r_res = client.post(
                    f"/api/evolution/false-positives/{report_id}/resolve",
                    json={"status": "RESOLVED", "resolution": "已优化"},
                )
                self.assertEqual(r_res.status_code, 200)
                self.assertEqual(r_res.json()["report"]["evolution_status"], "RESOLVED")

                # Revoking FALSE_POSITIVE restores ticket at current frame AND deletes persisted report & photo
                r_rev = client.post(
                    f"/api/tickets/{target['ticket_id']}/revoke",
                    json={"episode_id": target["episode_id"]},
                )
                self.assertEqual(r_rev.status_code, 200)
                self.assertEqual(r_rev.json()["deleted_false_positive_reports"], 1)
                self.assertEqual(r_rev.json()["ticket"]["status"], "PENDING_VERIFY")

                r_list_after = client.get("/api/evolution/false-positives?status=ALL")
                self.assertEqual(r_list_after.json()["count"], 0)
                r_img_after = client.get(f"/api/evolution/false-positives/{report_id}/evidence.jpg")
                self.assertEqual(r_img_after.status_code, 404)
                self.assertEqual(list(Path(td).glob("*.jpg")), [])
            finally:
                api_app._engine._feedback_store = orig_store
                api_app._engine.jump_to(orig_pos)

    @unittest.skipUnless(
        (REPO_ROOT / "data/cleaned/c200_vision_yolo11x.json").exists(),
        "Real C200 cleaned vision files not present",
    )
    def test_api_user_feedback_and_fp_rejection_attachments(self) -> None:
        import base64
        import tempfile
        from fastapi.testclient import TestClient
        import api.app as api_app
        from core.feedback_store import FalsePositiveFeedbackStore, UserFeedbackStore

        png_bytes = b"\x89PNG\r\n\x1a\nAPI_TEST_SHOT"
        png_data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        svg_data_url = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")

        client = TestClient(api_app.app)
        orig_fp = api_app._engine._feedback_store
        orig_fb = api_app._user_feedback_store
        orig_pos = api_app._engine.current_pos

        with tempfile.TemporaryDirectory() as td:
            fp_dir = Path(td) / "fp"
            fb_dir = Path(td) / "fb"
            api_app._engine._feedback_store = FalsePositiveFeedbackStore(fp_dir)
            api_app._user_feedback_store = UserFeedbackStore(fb_dir)
            api_app._feedback_rate_limiter.reset()
            try:
                # 1) User feedback API: reject SVG with 400
                r_bad = client.post(
                    "/api/evolution/feedback",
                    json={
                        "category": "BUG",
                        "description": "SVG 拦截测试",
                        "attachments": [{"filename": "x.svg", "data_url": svg_data_url}],
                    },
                )
                self.assertEqual(r_bad.status_code, 400)

                # Valid user feedback with screenshot
                r_create = client.post(
                    "/api/evolution/feedback",
                    json={
                        "category": "FEATURE",
                        "title": "增加快捷键切帧",
                        "description": "希望用键盘左右方向键直接切换时间轴上一帧/下一帧。",
                        "reporter_role": "librarian",
                        "contact": "李馆员",
                        "page_route": "/staff",
                        "active_view": "command",
                        "viewport": "1440x900",
                        "attachments": [{"filename": "shot.png", "data_url": png_data_url}],
                    },
                )
                self.assertEqual(r_create.status_code, 200)
                fb = r_create.json()["feedback"]
                fb_id = fb["feedback_id"]
                self.assertEqual(fb["evolution_status"], "PENDING")
                self.assertEqual(fb["context"]["page_route"], "/staff")
                self.assertEqual(len(fb["attachments"]), 1)

                r_att = client.get(f"/api/evolution/feedback/{fb_id}/attachments/1")
                self.assertEqual(r_att.status_code, 200)
                self.assertEqual(r_att.headers.get("content-type"), "image/png")
                self.assertEqual(r_att.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(r_att.content, png_bytes)

                # 2) Ticket FALSE_POSITIVE with supplementary screenshot
                snap = client.post("/api/replay/jump", json={"pos": 79}).json()
                open_tks = [t for t in snap["tickets"] if t["status"] == "PENDING_VERIFY"]
                self.assertTrue(open_tks)
                target = open_tks[0]

                r_fp = client.post(
                    f"/api/tickets/{target['ticket_id']}/review",
                    json={
                        "decision": "FALSE_POSITIVE",
                        "note": "附现场圈注截图，确认为误检",
                        "episode_id": target["episode_id"],
                        "attachments": [{"filename": "現場.png", "data_url": png_data_url}],
                    },
                )
                self.assertEqual(r_fp.status_code, 200)
                fp_list = client.get("/api/evolution/false-positives?status=PENDING").json()
                self.assertEqual(fp_list["count"], 1)
                fp_id = fp_list["reports"][0]["report_id"]
                self.assertEqual(len(fp_list["reports"][0]["attachments"]), 1)

                r_fp_att = client.get(f"/api/evolution/false-positives/{fp_id}/attachments/1")
                self.assertEqual(r_fp_att.status_code, 200)
                self.assertEqual(r_fp_att.headers.get("content-type"), "image/png")
                self.assertEqual(r_fp_att.content, png_bytes)

                # Summary aggregates both channels
                r_sum = client.get("/api/evolution/summary")
                self.assertEqual(r_sum.status_code, 200)
                self.assertEqual(r_sum.json()["false_positives"]["pending"], 1)
                self.assertEqual(r_sum.json()["user_feedback"]["pending"], 1)
                self.assertEqual(r_sum.json()["total_pending"], 2)

                # Resolve feedback
                r_res = client.post(
                    f"/api/evolution/feedback/{fb_id}/resolve",
                    json={"status": "RESOLVED", "resolution": "已实现方向键切帧"},
                )
                self.assertEqual(r_res.status_code, 200)
                self.assertEqual(r_res.json()["feedback"]["evolution_status"], "RESOLVED")

                # Edge checks: whitespace description (400), attachment out of range (404),
                # resolve unknown id (404), feedback filter query, oversized Content-Length (413)
                r_blank = client.post(
                    "/api/evolution/feedback",
                    json={"category": "BUG", "description": "   "},
                )
                self.assertEqual(r_blank.status_code, 400)
                self.assertEqual(client.get(f"/api/evolution/feedback/{fb_id}/attachments/0").status_code, 404)
                self.assertEqual(client.get(f"/api/evolution/feedback/{fb_id}/attachments/5").status_code, 404)
                self.assertEqual(client.get(f"/api/evolution/feedback/{fb_id}/attachments/2").status_code, 404)
                self.assertEqual(
                    client.post(
                        "/api/evolution/feedback/FB-NOT-EXIST/resolve",
                        json={"status": "REJECTED", "resolution": "x"},
                    ).status_code,
                    404,
                )
                r_filter = client.get("/api/evolution/feedback?status=RESOLVED&category=FEATURE")
                self.assertEqual(r_filter.status_code, 200)
                self.assertEqual(r_filter.json()["count"], 1)
                r_413 = client.post(
                    "/api/evolution/feedback",
                    content=b"{}",
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(api_app.MAX_REQUEST_BODY_BYTES + 1),
                    },
                )
                self.assertEqual(r_413.status_code, 413)

                # Anti-abuse: per-IP sliding-window rate limit (429) & pending queue cap (429)
                api_app._feedback_rate_limiter.reset()
                for i in range(api_app.FEEDBACK_MAX_PER_WINDOW):
                    r_ok = client.post(
                        "/api/evolution/feedback",
                        json={"category": "UX", "description": f"限流测试第 {i + 1} 条"},
                    )
                    self.assertEqual(r_ok.status_code, 200)
                r_429 = client.post(
                    "/api/evolution/feedback",
                    json={"category": "UX", "description": "触发限流"},
                )
                self.assertEqual(r_429.status_code, 429)
                self.assertIn("提交过于频繁", r_429.json()["detail"])
                self.assertTrue(int(r_429.headers.get("retry-after", "0")) >= 1)

                # Pending queue cap check (does NOT consume user's personal rate quota)
                api_app._feedback_rate_limiter.reset()
                orig_cap = api_app.FEEDBACK_MAX_PENDING_QUEUE
                try:
                    api_app.FEEDBACK_MAX_PENDING_QUEUE = 5
                    r_cap = client.post(
                        "/api/evolution/feedback",
                        json={"category": "UX", "description": "触发队列上限"},
                    )
                    self.assertEqual(r_cap.status_code, 429)
                    self.assertIn("待排查反馈队列已满", r_cap.json()["detail"])
                finally:
                    api_app.FEEDBACK_MAX_PENDING_QUEUE = orig_cap

                # Unit checks for _extract_client_ip (spoofed XFF ignored on direct, rightmost used on local proxy)
                from types import SimpleNamespace

                def _mock_req(host: str, headers: dict[str, str]):
                    return SimpleNamespace(
                        client=SimpleNamespace(host=host),
                        headers={k.lower(): v for k, v in headers.items()},
                    )

                self.assertEqual(
                    api_app._extract_client_ip(_mock_req("202.120.1.9", {"x-forwarded-for": "1.2.3.4", "x-real-ip": "5.6.7.8"})),
                    "202.120.1.9",
                )
                self.assertEqual(
                    api_app._extract_client_ip(_mock_req("127.0.0.1", {"x-forwarded-for": "9.9.9.9, 10.1.2.3"})),
                    "10.1.2.3",
                )
                self.assertEqual(
                    api_app._extract_client_ip(_mock_req("::ffff:127.0.0.1", {"x-real-ip": "10.1.2.4"})),
                    "10.1.2.4",
                )

                # Unit checks for _FeedbackRateLimiter (10m recovery, 24h cap, IP isolation, bounded max_keys)
                from fastapi import HTTPException

                lim = api_app._FeedbackRateLimiter(window_sec=60, max_per_window=2, day_sec=3600, max_per_day=3, max_keys=2)
                lim.check_and_record("ip1", now_ts=100.0)
                lim.check_and_record("ip1", now_ts=110.0)
                with self.assertRaises(HTTPException) as cm_win:
                    lim.check_and_record("ip1", now_ts=120.0)
                self.assertEqual(cm_win.exception.status_code, 429)
                self.assertIn("Retry-After", cm_win.exception.headers)
                # Different IP unaffected
                lim.check_and_record("ip2", now_ts=120.0)
                # Window slides past 100.0 + 60 -> 3rd hit allowed, 4th hits 24h cap
                lim.check_and_record("ip1", now_ts=161.0)
                with self.assertRaises(HTTPException) as cm_day:
                    lim.check_and_record("ip1", now_ts=250.0)
                self.assertEqual(cm_day.exception.status_code, 429)
                self.assertIn("今日反馈提交已达上限", cm_day.exception.detail)
                # Bounded max_keys eviction
                lim.check_and_record("ip3", now_ts=260.0)
                self.assertLessEqual(len(lim._hits), 2)

                # Internal fixed token checks:
                # 1) Fake token STILL succeeds (200 OK), tagged EXTERNAL, subject to rate limit, never stored on disk
                # 2) Valid token succeeds (200 OK), tagged INTERNAL, bypasses rate limit & queue cap, never stored on disk
                # 3) Unset env token treats any provided token as EXTERNAL
                import json
                import os
                from unittest.mock import patch

                secret_tok = "zagent_fixed_test_secret_token_2026"
                with patch.dict(os.environ, {"EVOLUTION_INTERNAL_TOKEN": secret_tok}):
                    api_app._feedback_rate_limiter.reset()
                    r_fake = client.post(
                        "/api/evolution/feedback",
                        json={
                            "category": "FEATURE",
                            "description": "输入假口令也应正常完成提交并走多层审核",
                            "internal_token": "fake-wrong-token",
                        },
                    )
                    self.assertEqual(r_fake.status_code, 200)
                    fake_rec = r_fake.json()["feedback"]
                    self.assertEqual(fake_rec["trust_level"], "EXTERNAL")
                    self.assertNotIn("fake-wrong-token", json.dumps(fake_rec, ensure_ascii=False))

                    # Oversized (>256 chars) & null fake token must NOT 422-block or echo plaintext
                    huge_fake = "x" * 320
                    r_huge_fake = client.post(
                        "/api/evolution/feedback",
                        json={
                            "category": "UX",
                            "description": "超长假口令不阻断且不回显",
                            "internal_token": huge_fake,
                        },
                    )
                    self.assertEqual(r_huge_fake.status_code, 200)
                    self.assertEqual(r_huge_fake.json()["feedback"]["trust_level"], "EXTERNAL")
                    self.assertNotIn(huge_fake, r_huge_fake.text)

                    r_null_tok = client.post(
                        "/api/evolution/feedback",
                        json={
                            "category": "UX",
                            "description": "null 口令正常降级",
                            "internal_token": None,
                        },
                    )
                    self.assertEqual(r_null_tok.status_code, 200)
                    self.assertEqual(r_null_tok.json()["feedback"]["trust_level"], "EXTERNAL")

                    # Exhaust remaining public rate limit + set tiny queue cap, then verify INTERNAL token still passes
                    for idx in range(api_app.FEEDBACK_MAX_PER_WINDOW - 3):
                        self.assertEqual(
                            client.post(
                                "/api/evolution/feedback",
                                json={"category": "UX", "description": f"占满配额 {idx}"},
                            ).status_code,
                            200,
                        )
                    self.assertEqual(
                        client.post(
                            "/api/evolution/feedback",
                            json={"category": "UX", "description": "假口令仍受限流", "internal_token": "wrong"},
                        ).status_code,
                        429,
                    )
                    orig_cap2 = api_app.FEEDBACK_MAX_PENDING_QUEUE
                    try:
                        api_app.FEEDBACK_MAX_PENDING_QUEUE = 1
                        r_int = client.post(
                            "/api/evolution/feedback",
                            json={
                                "category": "FEATURE",
                                "description": "内部成员提交直通（含首尾空白容错）",
                                "internal_token": f"  {secret_tok}  ",
                            },
                        )
                        self.assertEqual(r_int.status_code, 200)
                        int_rec = r_int.json()["feedback"]
                        self.assertEqual(int_rec["trust_level"], "INTERNAL")
                        self.assertNotIn(secret_tok, json.dumps(int_rec, ensure_ascii=False))
                    finally:
                        api_app.FEEDBACK_MAX_PENDING_QUEUE = orig_cap2

                    # Ticket FALSE_POSITIVE with fake token still succeeds as EXTERNAL, then valid token marks INTERNAL
                    r_rev_pre = client.post(
                        f"/api/tickets/{target['ticket_id']}/revoke",
                        json={"episode_id": target["episode_id"]},
                    )
                    self.assertEqual(r_rev_pre.status_code, 200)
                    r_fp_fake = client.post(
                        f"/api/tickets/{target['ticket_id']}/review",
                        json={
                            "decision": "FALSE_POSITIVE",
                            "note": "外部访客输入假口令仍照常提交",
                            "episode_id": target["episode_id"],
                            "internal_token": "fake-fp-token",
                        },
                    )
                    self.assertEqual(r_fp_fake.status_code, 200)
                    self.assertEqual(r_fp_fake.json().get("trust_level"), "EXTERNAL")
                    fp_fake_rec = client.get("/api/evolution/false-positives?status=PENDING").json()["reports"][0]
                    self.assertEqual(fp_fake_rec["trust_level"], "EXTERNAL")
                    self.assertNotIn("fake-fp-token", json.dumps(fp_fake_rec, ensure_ascii=False))

                    self.assertEqual(
                        client.post(
                            f"/api/tickets/{target['ticket_id']}/revoke",
                            json={"episode_id": target["episode_id"]},
                        ).status_code,
                        200,
                    )
                    r_fp_int = client.post(
                        f"/api/tickets/{target['ticket_id']}/review",
                        json={
                            "decision": "FALSE_POSITIVE",
                            "note": "内部成员标定误报",
                            "episode_id": target["episode_id"],
                            "internal_token": secret_tok,
                        },
                    )
                    self.assertEqual(r_fp_int.status_code, 200)
                    self.assertEqual(r_fp_int.json().get("trust_level"), "INTERNAL")
                    fp_int_rec = client.get("/api/evolution/false-positives?status=PENDING").json()["reports"][0]
                    self.assertEqual(fp_int_rec["trust_level"], "INTERNAL")
                    self.assertNotIn(secret_tok, json.dumps(fp_int_rec, ensure_ascii=False))
                    fp_id = fp_int_rec["report_id"]

                # Unset or empty env var safely downgrades any provided token to EXTERNAL
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("EVOLUTION_INTERNAL_TOKEN", None)
                    self.assertEqual(api_app._resolve_trust_level(secret_tok), "EXTERNAL")
                with patch.dict(os.environ, {"EVOLUTION_INTERNAL_TOKEN": ""}):
                    self.assertEqual(api_app._resolve_trust_level(secret_tok), "EXTERNAL")

                # Revoking ticket removes supplementary screenshot too
                r_rev = client.post(
                    f"/api/tickets/{target['ticket_id']}/revoke",
                    json={"episode_id": target["episode_id"]},
                )
                self.assertEqual(r_rev.status_code, 200)
                self.assertEqual(client.get(f"/api/evolution/false-positives/{fp_id}/attachments/1").status_code, 404)
                self.assertEqual(list(fp_dir.iterdir()), [])
            finally:
                api_app._engine._feedback_store = orig_fp
                api_app._user_feedback_store = orig_fb
                api_app._feedback_rate_limiter.reset()
                api_app._engine.jump_to(orig_pos)


if __name__ == "__main__":
    unittest.main()
