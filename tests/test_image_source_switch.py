from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from adapters.c200_replay.booking_adapter import C200ReplayBookingAdapter
from adapters.c200_replay.run_yolo_baseline import (
    resolve_source_manifest,
    vision_output_filename,
)
from core.config import RuleConfig
from core.feedback_store import FalsePositiveFeedbackStore
from core.replay_engine import LibraryReplayEngine, parse_evidence_ref

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDualImageSourceSwitch(unittest.TestCase):
    def test_manifest_and_filename_helpers(self) -> None:
        manifest = {
            "frames": [
                {"frame_index": 1, "timestamp": "2026-10-29T08:05:43", "clean_file": "data/pic_clean/a.jpg"},
            ]
        }
        self.assertIs(resolve_source_manifest(manifest, "clean"), manifest)
        ai_m = resolve_source_manifest(manifest, "ai_restore")
        self.assertEqual(ai_m["frames"][0]["clean_file"], "data/pic_clean_ai_restore/a.jpg")
        # Original manifest is not mutated
        self.assertEqual(manifest["frames"][0]["clean_file"], "data/pic_clean/a.jpg")
        self.assertEqual(vision_output_filename("yolo11x", "clean"), "c200_vision_yolo11x.json")
        self.assertEqual(
            vision_output_filename("yolo11x", "ai_restore"),
            "c200_vision_ai_restore_yolo11x.json",
        )
        with self.assertRaises(ValueError):
            resolve_source_manifest(manifest, "unknown")

    def test_parse_evidence_ref_with_and_without_source(self) -> None:
        self.assertEqual(parse_evidence_ref("/api/evidence/42/LC2-E-097.jpg"), (42, "LC2-E-097"))
        self.assertEqual(
            parse_evidence_ref("/api/evidence/42/LC2-E-097.jpg?source=clean"),
            (42, "LC2-E-097"),
        )
        self.assertEqual(
            parse_evidence_ref("/api/evidence/42/LC2-E-097.jpg?source=ai_restore"),
            (42, "LC2-E-097"),
        )
        self.assertIsNone(parse_evidence_ref("/api/evidence/42/LC2-E-097.jpg?source=evil"))
        self.assertIsNone(parse_evidence_ref("/api/frames/42.jpg?source=clean"))

    def test_engine_switches_image_source_and_isolates_reviews_and_evidence(self) -> None:
        cleaned_dir = REPO_ROOT / "data/cleaned"
        booking_adapter = C200ReplayBookingAdapter.from_cleaned_dir(cleaned_dir)
        seat_profiles = json.loads((cleaned_dir / "c200_seat_profiles.json").read_text(encoding="utf-8"))
        roi_config = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
        vis_clean = json.loads((cleaned_dir / "c200_vision_yolo11x.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            clean_img = tmp / "clean_001.jpg"
            ai_img = tmp / "ai_001.jpg"
            # Distinct solid colors so we can assert which source image was cropped
            cv2.imwrite(str(clean_img), np.full((720, 1280, 3), (30, 40, 200), dtype=np.uint8))
            cv2.imwrite(str(ai_img), np.full((720, 1280, 3), (200, 40, 30), dtype=np.uint8))

            # Build 4-frame synthetic dual-source models where LC2-E-097 (FREE) has sustained
            # ITEMS_ONLY (>=15 min) on BOTH sources so we can test review & FP-store isolation
            clean_frames = []
            ai_frames = []
            for f in vis_clean["frames"][:5]:
                fc = json.loads(json.dumps(f))
                fa = json.loads(json.dumps(f))
                fc["clean_file"] = str(clean_img)
                fa["clean_file"] = str(ai_img)
                if "LC2-E-097" in fc["seat_states"]:
                    fc["seat_states"]["LC2-E-097"] = {
                        "vision_state": 2,
                        "confidence": 0.88,
                        "person_count": 0,
                        "item_labels": ["backpack"],
                    }
                    fa["seat_states"]["LC2-E-097"] = {
                        "vision_state": 2,
                        "confidence": 0.91,
                        "person_count": 0,
                        "item_labels": ["backpack"],
                    }
                if "LC2-E-098" in fa["seat_states"]:
                    fa["seat_states"]["LC2-E-098"] = {
                        "vision_state": 2,
                        "confidence": 0.93,
                        "person_count": 0,
                        "item_labels": ["laptop"],
                    }
                clean_frames.append(fc)
                ai_frames.append(fa)

            m_clean_x = {**vis_clean, "frames": clean_frames, "avg_ms_per_frame": 111.1}
            m_clean_s = {**vis_clean, "frames": clean_frames, "avg_ms_per_frame": 55.5}
            m_ai_x = {**vis_clean, "frames": ai_frames, "avg_ms_per_frame": 222.2}
            acc_clean = {"models": {"yolo11x": {"accuracy": 0.90, "core_accuracy": 0.95, "macro_f1": 0.85}}}
            acc_ai = {"models": {"yolo11x": {"accuracy": 0.94, "core_accuracy": 0.97, "macro_f1": 0.89}}}

            store = FalsePositiveFeedbackStore(tmp / "fp_store")
            engine = LibraryReplayEngine(
                repo_root=REPO_ROOT,
                booking_adapter=booking_adapter,
                seat_profiles=seat_profiles,
                roi_config=roi_config,
                vision_models={"yolo11s": m_clean_s, "yolo11x": m_clean_x},
                vision_sources={
                    "clean": {"yolo11s": m_clean_s, "yolo11x": m_clean_x},
                    "ai_restore": {"yolo11x": m_ai_x},
                },
                accuracy_reports={"clean": acc_clean, "ai_restore": acc_ai},
                default_image_source="clean",
                rule_config=RuleConfig.c200_5min_replay(),
                default_model="yolo11s",
                feedback_store=store,
            )

            snap_c = engine.jump_to(4)
            self.assertEqual(snap_c["active_image_source"], "clean")
            self.assertEqual(snap_c["active_model"], "yolo11s")
            self.assertEqual(snap_c["available_image_sources"], ["clean", "ai_restore"])
            self.assertEqual(snap_c["image_url"], "/api/frames/5.jpg?source=clean")
            tk_clean = next(t for t in snap_c["tickets"] if t["seat_id"] == "LC2-E-097")
            self.assertTrue(tk_clean["evidence_img_ref"].endswith("?source=clean"))

            # Switch to yolo11x on clean and submit FALSE_POSITIVE review
            snap_cx = engine.switch_model("yolo11x")
            tk_cx = next(t for t in snap_cx["tickets"] if t["seat_id"] == "LC2-E-097")
            engine.review_ticket(tk_cx["ticket_id"], "FALSE_POSITIVE", "原始版误报测试")
            self.assertEqual(len(store.list_reports(status="ALL")), 1)
            self.assertEqual(store.list_reports(status="ALL")[0]["context"]["image_source"], "clean")

            # Switch to ai_restore: ticket on ai_restore MUST NOT inherit clean's FALSE_POSITIVE review!
            snap_a = engine.switch_image_source("ai_restore")
            self.assertEqual(snap_a["active_image_source"], "ai_restore")
            self.assertEqual(snap_a["pos"], 4)
            self.assertEqual(snap_a["image_url"], "/api/frames/5.jpg?source=ai_restore")
            self.assertEqual(snap_a["vision_accuracy"]["accuracy"], 0.94)
            s098 = next(s for s in snap_a["seats"] if s["seat_id"] == "LC2-E-098")
            self.assertEqual(s098["vision_state"], 2)
            tk_ai = next(t for t in snap_a["tickets"] if t["seat_id"] == "LC2-E-097")
            self.assertEqual(tk_ai["status"], "PENDING_VERIFY")
            self.assertTrue(tk_ai["evidence_img_ref"].endswith("?source=ai_restore"))

            # Review & revoke FALSE_POSITIVE on ai_restore MUST NOT delete clean's FP report
            engine.review_ticket(tk_ai["ticket_id"], "FALSE_POSITIVE", "AI版误报测试")
            self.assertEqual(len(store.list_reports(status="ALL")), 2)
            _, deleted = engine.revoke_ticket_review(tk_ai["ticket_id"])
            self.assertEqual(deleted, 1)
            remaining = store.list_reports(status="ALL")
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["context"]["image_source"], "clean")

            # Graceful model fallback: switch back to clean -> yolo11s -> ai_restore (only has yolo11x)
            engine.switch_image_source("clean")
            engine.switch_model("yolo11s")
            snap_fb = engine.switch_image_source("ai_restore")
            self.assertEqual(snap_fb["active_model"], "yolo11x")

            # Verify evidence crops read from the requested source image
            crop_c = cv2.imdecode(
                np.frombuffer(engine.crop_seat_evidence_jpg(1, "LC2-E-097", image_source="clean"), np.uint8),
                cv2.IMREAD_COLOR,
            )
            crop_a = cv2.imdecode(
                np.frombuffer(engine.crop_seat_evidence_jpg(1, "LC2-E-097", image_source="ai_restore"), np.uint8),
                cv2.IMREAD_COLOR,
            )
            self.assertGreater(float(crop_c[:, :, 2].mean()), float(crop_c[:, :, 0].mean()))  # Reddish clean
            self.assertGreater(float(crop_a[:, :, 0].mean()), float(crop_a[:, :, 2].mean()))  # Bluish AI

            with self.assertRaises(ValueError):
                engine.switch_image_source("invalid_src")

    def test_api_image_source_endpoints(self) -> None:
        from api import app as api_mod

        client = TestClient(api_mod.app)
        health = client.get("/api/health").json()
        self.assertIn("active_image_source", health)
        self.assertIn("available_image_sources", health)
        orig_src = health["active_image_source"]
        try:
            # Invalid source rejected with 422
            bad = client.post("/api/replay/image-source", json={"image_source": "bogus"})
            self.assertEqual(bad.status_code, 422)

            # Valid switch back to current source succeeds and returns ?source= image_url
            ok = client.post("/api/replay/image-source", json={"image_source": orig_src})
            self.assertEqual(ok.status_code, 200)
            snap = ok.json()
            self.assertEqual(snap["active_image_source"], orig_src)
            self.assertIn(f"?source={orig_src}", snap["image_url"])

            # Frame image endpoint honors ?source= and sets no-store when omitted
            r_frame = client.get(f"/api/frames/1.jpg?source={orig_src}")
            self.assertEqual(r_frame.status_code, 200)
            self.assertEqual(r_frame.headers["content-type"], "image/jpeg")
            r_frame_bare = client.get("/api/frames/1.jpg")
            self.assertEqual(r_frame_bare.status_code, 200)
            self.assertEqual(r_frame_bare.headers.get("cache-control"), "no-store")

            # Evidence image endpoint honors ?source= and sets no-store when omitted
            r_ev = client.get(f"/api/evidence/1/LC2-E-097.jpg?source={orig_src}")
            self.assertEqual(r_ev.status_code, 200)
            self.assertEqual(r_ev.headers["content-type"], "image/jpeg")
            r_ev_bare = client.get("/api/evidence/1/LC2-E-097.jpg")
            self.assertEqual(r_ev_bare.status_code, 200)
            self.assertEqual(r_ev_bare.headers.get("cache-control"), "no-store")

            # Every frame (including non-benchmark frames like #2 and #79) exposes current_frame_accuracy
            # while vision_accuracy omits bulky per_frame map from state payloads.
            self.assertNotIn("per_frame", snap.get("vision_accuracy") or {})
            for pos in (0, 1, 78):
                step_snap = client.post("/api/replay/jump", json={"pos": pos}).json()
                self.assertNotIn("per_frame", step_snap.get("vision_accuracy") or {})
                facc = step_snap.get("current_frame_accuracy")
                self.assertIsNotNone(facc, f"Missing current_frame_accuracy at pos={pos}")
                self.assertEqual(facc["total"], step_snap["summary"]["monitored_seats"])
                self.assertGreaterEqual(facc["matched"], 0)
                self.assertLessEqual(facc["matched"], facc["total"])
        finally:
            client.post("/api/replay/image-source", json={"image_source": orig_src})
            client.post("/api/replay/jump", json={"pos": 0})


if __name__ == "__main__":
    unittest.main()
