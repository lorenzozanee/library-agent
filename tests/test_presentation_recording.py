from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from core.recording_store import (
    PresentationRecordingStore,
    RecordingAuthError,
    RecordingQuotaError,
)
from core.site_settings import SiteSettingsStore

# Minimal valid WebM (EBML) and MP4 (ftyp) header payloads for unit testing
SAMPLE_WEBM_HEAD = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\xf2\x81\x04"
SAMPLE_WEBM_TAIL = b"\x18\x53\x80\x67\x01\xff\xff\xff\xff\xff\xff\xff"
SAMPLE_MP4_HEAD = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"


class TestPresentationRecordingStore(unittest.TestCase):
    def test_dual_track_chunked_upload_finish_rename_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = PresentationRecordingStore(Path(td))
            sess = store.create_session(
                mime_type="video/webm;codecs=vp9,opus",
                camera_mime_type="video/webm;codecs=vp8",
                title="第一次模拟答辩",
                has_audio=True,
                has_camera=True,
            )
            rid = sess["record_id"]
            tok = sess["upload_token"]

            # Bad token rejected
            with self.assertRaises(RecordingAuthError):
                store.append_chunk(rid, upload_token="wrong-token", chunk_index=0, data=SAMPLE_WEBM_HEAD)

            # Non-video magic bytes rejected on chunk 0
            with self.assertRaises(ValueError):
                store.append_chunk(rid, upload_token=tok, chunk_index=0, data=b"<svg>not video</svg>")

            # Sequential chunks for both screen and camera tracks
            store.append_chunk(rid, upload_token=tok, chunk_index=0, data=SAMPLE_WEBM_HEAD, track="screen")
            store.append_chunk(rid, upload_token=tok, chunk_index=1, data=SAMPLE_WEBM_TAIL, track="screen")
            store.append_chunk(rid, upload_token=tok, chunk_index=0, data=SAMPLE_MP4_HEAD, track="camera")

            # Out-of-order chunk rejected
            with self.assertRaises(ValueError):
                store.append_chunk(rid, upload_token=tok, chunk_index=5, data=SAMPLE_WEBM_TAIL, track="screen")

            rec = store.finish_session(
                rid,
                upload_token=tok,
                duration_sec=342.4,
                ended_reason="auto_10min",
                slide_events=[{"t": 0, "slide": 1}, {"t": 45.2, "slide": 2}, {"t": 999, "slide": 5}],
            )
            self.assertEqual(rec["record_id"], rid)
            self.assertTrue(rec["has_camera"])
            self.assertEqual(rec["ext"], ".webm")
            self.assertEqual(rec["camera_ext"], ".mp4")
            self.assertEqual(rec["ended_reason"], "auto_10min")
            self.assertEqual(rec["slide_events"][-1]["t"], 600.0)
            self.assertEqual(rec["total_size_bytes"], len(SAMPLE_WEBM_HEAD) + len(SAMPLE_WEBM_TAIL) + len(SAMPLE_MP4_HEAD))

            # Listing & video resolution
            listing = store.list_recordings()
            self.assertEqual(listing["count"], 1)
            self.assertEqual(listing["items"][0]["camera_video_url"], f"/api/records/{rid}/video?track=camera")

            _, screen_path = store.get_recording_video(rid, track="screen")
            _, cam_path = store.get_recording_video(rid, track="camera")
            self.assertEqual(screen_path.read_bytes(), SAMPLE_WEBM_HEAD + SAMPLE_WEBM_TAIL)
            self.assertEqual(cam_path.read_bytes(), SAMPLE_MP4_HEAD)

            # Rename & Delete remove both screen and camera files
            renamed = store.rename_recording(rid, "最终彩排第2遍")
            self.assertEqual(renamed["title"], "最终彩排第2遍")
            store.delete_recording(rid)
            self.assertFalse(screen_path.exists())
            self.assertFalse(cam_path.exists())
            self.assertEqual(store.list_recordings()["count"], 0)

    def test_quota_limit_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = PresentationRecordingStore(
                Path(td),
                max_single_bytes=32,
                max_total_bytes=64,
                max_count=2,
                max_active_sessions=2,
            )
            sess1 = store.create_session(has_camera=False)
            with self.assertRaises(RecordingQuotaError):
                store.append_chunk(
                    sess1["record_id"],
                    upload_token=sess1["upload_token"],
                    chunk_index=0,
                    data=SAMPLE_WEBM_HEAD + (b"\x00" * 40),
                )
            # Creating a 2nd session fills both max_count and max_active_sessions; 3rd must fail
            store.create_session(has_camera=False)
            with self.assertRaises(RecordingQuotaError):
                store.create_session(has_camera=False)


class TestPresentationRecordingApi(unittest.TestCase):
    def setUp(self) -> None:
        from api import app as api_app

        api_app.reset_all_rate_limiters()

    def tearDown(self) -> None:
        from api import app as api_app

        api_app.reset_all_rate_limiters()

    def test_api_dual_angle_flow_setting_gates_and_permissions_policy(self) -> None:
        from api import app as api_app

        client = TestClient(api_app.app)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tmp_rec = PresentationRecordingStore(td_path / "recordings")
            tmp_set = SiteSettingsStore(td_path / "site_settings.json")
            orig_rec = api_app._recording_store
            orig_set = api_app._site_settings
            api_app._recording_store = tmp_rec
            api_app._site_settings = tmp_set
            try:
                # 1) /presentation permits camera, microphone, display-capture; /staff keeps them blocked
                r_pres = client.get("/presentation")
                self.assertEqual(r_pres.status_code, 200)
                pp_pres = r_pres.headers.get("permissions-policy", "")
                self.assertIn("camera=(self)", pp_pres)
                self.assertIn("microphone=(self)", pp_pres)
                self.assertIn("display-capture=(self)", pp_pres)

                r_staff = client.get("/staff")
                self.assertEqual(r_staff.status_code, 200)
                self.assertIn("camera=(), microphone=()", r_staff.headers.get("permissions-policy", ""))

                r_rec_page = client.get("/record")
                self.assertEqual(r_rec_page.status_code, 200)
                self.assertEqual(r_rec_page.headers.get("cache-control"), "no-store")

                # 2) Upload dual-angle recording when enabled in /setting
                r_create = client.post(
                    "/api/records/sessions",
                    json={"mime_type": "video/webm", "has_audio": True, "has_camera": True},
                )
                self.assertEqual(r_create.status_code, 200)
                sess = r_create.json()
                rid = sess["record_id"]
                hdrs = {"X-Record-Upload-Token": sess["upload_token"]}

                r_c0 = client.post(
                    f"/api/records/sessions/{rid}/chunk?index=0&track=screen",
                    content=SAMPLE_WEBM_HEAD,
                    headers=hdrs,
                )
                self.assertEqual(r_c0.status_code, 200)

                r_cam0 = client.post(
                    f"/api/records/sessions/{rid}/chunk?index=0&track=camera",
                    content=SAMPLE_WEBM_HEAD,
                    headers=hdrs,
                )
                self.assertEqual(r_cam0.status_code, 200)

                r_fin = client.post(
                    f"/api/records/sessions/{rid}/finish",
                    json={
                        "duration_sec": 330.0,
                        "ended_reason": "manual",
                        "has_audio": True,
                        "slide_events": [{"t": 0, "slide": 1}, {"t": 120.5, "slide": 5}],
                    },
                    headers=hdrs,
                )
                self.assertEqual(r_fin.status_code, 200)
                rec = r_fin.json()["recording"]
                self.assertTrue(rec["has_camera"])

                # 3) Stream both tracks and download header
                r_list = client.get("/api/records")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(r_list.json()["count"], 1)

                r_v_screen = client.get(f"/api/records/{rid}/video")
                self.assertEqual(r_v_screen.status_code, 200)
                self.assertEqual(r_v_screen.content, SAMPLE_WEBM_HEAD)

                r_v_cam = client.get(f"/api/records/{rid}/video?track=camera&download=1")
                self.assertEqual(r_v_cam.status_code, 200)
                self.assertIn("attachment;", r_v_cam.headers.get("content-disposition", ""))

                # 4) Delete/Rename require owner auth
                with patch.dict(os.environ, {"EVOLUTION_OWNER_TOKEN": "owner-rec-secret-123"}, clear=False):
                    self.assertEqual(client.delete(f"/api/records/{rid}").status_code, 401)
                    self.assertEqual(
                        client.patch(f"/api/records/{rid}", json={"title": "新标题"}).status_code,
                        401,
                    )
                    owner_hdr = {"X-Owner-Token": "owner-rec-secret-123"}
                    r_ren = client.patch(
                        f"/api/records/{rid}", json={"title": "答辩终极彩排"}, headers=owner_hdr
                    )
                    self.assertEqual(r_ren.status_code, 200)
                    self.assertEqual(r_ren.json()["recording"]["title"], "答辩终极彩排")

                    # 5) Setting gates & dynamic Permissions-Policy:
                    # Disabling camera locks camera=() and forces has_camera=False
                    tmp_set.update({"enable_presentation_camera_recording": False})
                    pp_nocam = client.get("/presentation").headers.get("permissions-policy", "")
                    self.assertIn("camera=()", pp_nocam)
                    self.assertIn("microphone=(self)", pp_nocam)
                    self.assertIn("display-capture=(self)", pp_nocam)

                    r_nocam = client.post(
                        "/api/records/sessions",
                        json={"mime_type": "video/webm", "has_audio": True, "has_camera": True},
                    )
                    self.assertEqual(r_nocam.status_code, 200)
                    self.assertFalse(r_nocam.json()["has_camera"])
                    # Reject camera chunk when session has_camera=False
                    r_bad_cam = client.post(
                        f"/api/records/sessions/{r_nocam.json()['record_id']}/chunk?index=0&track=camera",
                        content=SAMPLE_WEBM_HEAD,
                        headers={"X-Record-Upload-Token": r_nocam.json()["upload_token"]},
                    )
                    self.assertEqual(r_bad_cam.status_code, 400)

                    # Audio-only mode (screen OFF, camera OFF, audio ON) preserves audio/webm
                    tmp_set.update({"enable_presentation_screen_recording": False})
                    pp_audio = client.get("/presentation").headers.get("permissions-policy", "")
                    self.assertIn("display-capture=()", pp_audio)
                    self.assertIn("microphone=(self)", pp_audio)
                    r_aud = client.post(
                        "/api/records/sessions",
                        json={"mime_type": "audio/webm;codecs=opus", "has_audio": True, "has_camera": False},
                    )
                    self.assertEqual(r_aud.status_code, 200)
                    aud_id = r_aud.json()["record_id"]
                    aud_hdrs = {"X-Record-Upload-Token": r_aud.json()["upload_token"]}
                    self.assertEqual(
                        client.post(
                            f"/api/records/sessions/{aud_id}/chunk?index=0&track=screen",
                            content=SAMPLE_WEBM_HEAD,
                            headers=aud_hdrs,
                        ).status_code,
                        200,
                    )
                    r_aud_fin = client.post(
                        f"/api/records/sessions/{aud_id}/finish",
                        json={"duration_sec": 60.0, "ended_reason": "manual", "has_audio": True},
                        headers=aud_hdrs,
                    )
                    self.assertEqual(r_aud_fin.status_code, 200)
                    self.assertEqual(r_aud_fin.json()["recording"]["mime_type"], "audio/webm")
                    self.assertEqual(client.delete(f"/api/records/{aud_id}", headers=owner_hdr).status_code, 200)

                    # Turning off audio as well (all 3 capture switches OFF, timer still ON) -> 403 on session create & all sensors locked
                    tmp_set.update({"enable_presentation_audio_recording": False})
                    pp_timer_only = client.get("/presentation").headers.get("permissions-policy", "")
                    self.assertIn("camera=(), microphone=(), display-capture=()", pp_timer_only)
                    self.assertEqual(
                        client.post("/api/records/sessions", json={"mime_type": "video/webm"}).status_code,
                        403,
                    )

                    # Master timer switch OFF locks everything even if sub-toggles are ON
                    tmp_set.update({
                        "show_presentation_timer_recorder": False,
                        "enable_presentation_screen_recording": True,
                        "enable_presentation_audio_recording": True,
                        "enable_presentation_camera_recording": True,
                    })
                    pp_off = client.get("/presentation").headers.get("permissions-policy", "")
                    self.assertIn("camera=(), microphone=(), display-capture=()", pp_off)
                    r_blocked = client.post(
                        "/api/records/sessions",
                        json={"mime_type": "video/webm", "has_audio": True},
                    )
                    self.assertEqual(r_blocked.status_code, 403)

                    r_del = client.delete(f"/api/records/{rid}", headers=owner_hdr)
                    self.assertEqual(r_del.status_code, 200)
                    self.assertEqual(client.get("/api/records").json()["count"], 0)
            finally:
                api_app._recording_store = orig_rec
                api_app._site_settings = orig_set
