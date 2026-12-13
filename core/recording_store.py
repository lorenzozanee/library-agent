from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

MAX_RECORDING_DURATION_SEC = 600  # 10 minutes hard cap
MAX_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB per chunk (comfortably below 32 MiB body guard)
DEFAULT_CHUNK_BYTES = 5 * 1024 * 1024  # 5 MiB suggested client chunk size (15s @ 2.5 Mbps fits in 1 POST)
MAX_SINGLE_RECORDING_BYTES = 450 * 1024 * 1024  # 450 MiB combined (10-min screen + optional camera)
MAX_TOTAL_RECORDINGS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB total disk quota
MAX_RECORDING_COUNT = 50
MAX_ACTIVE_UPLOAD_SESSIONS = 12
STALE_SESSION_TTL_SEC = 7200  # 2 hours
MAX_TITLE_LEN = 120
MAX_SLIDE_EVENTS = 240

TrackKind = Literal["screen", "camera"]
_VALID_TRACKS = frozenset({"screen", "camera"})
_RECORD_ID_RE = re.compile(r"^rec_[0-9]{8}_[0-9]{6}_[a-f0-9]{6}$")
_VALID_ENDED_REASONS = frozenset({"manual", "auto_10min", "track_ended"})


def _utc_now_local_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _default_title_now() -> str:
    return "模拟答辩录制 " + datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")


def normalize_video_mime(raw_mime: str | None) -> tuple[str, str]:
    """Return canonical (base_mime, ext) for supported browser MediaRecorder formats."""
    base = (raw_mime or "").split(";", 1)[0].strip().lower()
    if base == "video/mp4":
        return "video/mp4", ".mp4"
    if base in ("audio/mp4", "audio/m4a"):
        return "audio/mp4", ".mp4"
    if base == "audio/webm":
        return "audio/webm", ".webm"
    return "video/webm", ".webm"


def detect_video_magic(head: bytes) -> tuple[str, str] | None:
    """Inspect initial bytes for WebM/Matroska EBML or ISO-BMFF MP4 signature."""
    if len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm", ".webm"
    if len(head) >= 12 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free"):
        return "video/mp4", ".mp4"
    return None


def sanitize_slide_events(raw_events: Any) -> list[dict[str, Any]]:
    """Validate and compact optional slide transition markers recorded during rehearsal."""
    if not isinstance(raw_events, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw_events[:MAX_SLIDE_EVENTS]:
        if not isinstance(item, dict):
            continue
        try:
            t_sec = round(max(0.0, min(float(MAX_RECORDING_DURATION_SEC), float(item.get("t", 0)))), 1)
            slide_num = int(item.get("slide", 0))
        except (TypeError, ValueError):
            continue
        if slide_num < 1 or slide_num > 99:
            continue
        title = str(item.get("title") or "").strip()[:60]
        entry: dict[str, Any] = {"t": t_sec, "slide": slide_num}
        if title:
            entry["title"] = title
        cleaned.append(entry)
    cleaned.sort(key=lambda e: e["t"])
    return cleaned


class RecordingQuotaError(Exception):
    """Raised when disk or count limits prevent storing another recording."""


class RecordingAuthError(Exception):
    """Raised when a chunk/finish request fails upload-token verification."""


class PresentationRecordingStore:
    """Thread-safe chunked upload & metadata store for single- or dual-angle defense recordings.

    Supports primary `screen` track plus optional synchronized `camera` track stored under
    data/evolution/recordings/ so recordings survive deployments and restarts.
    """

    def __init__(
        self,
        base_dir: Path,
        *,
        max_single_bytes: int = MAX_SINGLE_RECORDING_BYTES,
        max_total_bytes: int = MAX_TOTAL_RECORDINGS_BYTES,
        max_count: int = MAX_RECORDING_COUNT,
        max_active_sessions: int = MAX_ACTIVE_UPLOAD_SESSIONS,
    ) -> None:
        self._base_dir = base_dir
        self._tmp_dir = base_dir / "_uploading"
        self._max_single_bytes = int(max_single_bytes)
        self._max_total_bytes = int(max_total_bytes)
        self._max_count = int(max_count)
        self._max_active_sessions = max(1, int(max_active_sessions))
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def _ensure_dirs_locked(self) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_record_id(record_id: str) -> str:
        rid = (record_id or "").strip()
        if not _RECORD_ID_RE.fullmatch(rid):
            raise ValueError("Invalid record_id")
        return rid

    @staticmethod
    def _validate_track(track: str) -> TrackKind:
        t = (track or "screen").strip().lower()
        if t not in _VALID_TRACKS:
            raise ValueError(f"Unsupported track: {track!r}")
        return t  # type: ignore[return-value]

    def _meta_path(self, record_id: str) -> Path:
        return self._base_dir / f"{record_id}.json"

    def _part_path(self, record_id: str, track: TrackKind = "screen") -> Path:
        suffix = "" if track == "screen" else "_cam"
        return self._tmp_dir / f"{record_id}{suffix}.part"

    def _cleanup_stale_sessions_locked(self, now_ts: float | None = None) -> None:
        now = time.time() if now_ts is None else now_ts
        expired = [
            rid
            for rid, sess in self._sessions.items()
            if (now - float(sess.get("updated_ts", 0))) > STALE_SESSION_TTL_SEC
        ]
        for rid in expired:
            self._sessions.pop(rid, None)
            for tr in ("screen", "camera"):
                try:
                    self._part_path(rid, tr).unlink(missing_ok=True)  # type: ignore[arg-type]
                except OSError:
                    pass

        if self._tmp_dir.exists():
            for p in self._tmp_dir.glob("*.part"):
                if not p.is_file() or p.is_symlink():
                    continue
                stem = p.stem
                rid = stem[:-4] if stem.endswith("_cam") else stem
                if rid in self._sessions:
                    continue
                try:
                    age = now - p.stat().st_mtime
                    if age > STALE_SESSION_TTL_SEC:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _read_meta_file(self, meta_file: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        rid = str(data.get("record_id") or "")
        if not _RECORD_ID_RE.fullmatch(rid):
            return None
        return data

    def _resolve_video_path_from_meta(
        self, meta: dict[str, Any], track: TrackKind = "screen"
    ) -> Path | None:
        rid = str(meta.get("record_id") or "")
        if not _RECORD_ID_RE.fullmatch(rid):
            return None
        if track == "camera":
            if not meta.get("has_camera"):
                return None
            ext = str(meta.get("camera_ext") or meta.get("ext") or ".webm").lower()
            fname = f"{rid}_cam{ext}"
        else:
            ext = str(meta.get("ext") or ".webm").lower()
            fname = f"{rid}{ext}"
        if ext not in (".webm", ".mp4"):
            return None
        raw_path = self._base_dir / fname
        if raw_path.is_symlink():
            return None
        candidate = raw_path.resolve()
        try:
            base_resolved = self._base_dir.resolve()
        except OSError:
            return None
        if candidate.parent != base_resolved:
            return None
        if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
            return None
        return candidate

    def _compute_usage_locked(self) -> tuple[int, int]:
        if not self._base_dir.exists():
            return 0, 0
        count = 0
        total_bytes = 0
        for meta_file in self._base_dir.glob("*.json"):
            if not meta_file.is_file() or meta_file.is_symlink():
                continue
            rid = meta_file.stem
            if not _RECORD_ID_RE.fullmatch(rid):
                continue
            rec = self._read_meta_file(meta_file)
            if rec is None:
                continue
            vid_path = self._resolve_video_path_from_meta(rec, "screen")
            if vid_path is None:
                continue
            count += 1
            try:
                total_bytes += vid_path.stat().st_size
            except OSError:
                pass
            cam_path = self._resolve_video_path_from_meta(rec, "camera")
            if cam_path is not None:
                try:
                    total_bytes += cam_path.stat().st_size
                except OSError:
                    pass
        return count, total_bytes

    @staticmethod
    def _session_total_bytes(sess: dict[str, Any]) -> int:
        tracks = sess.get("tracks") or {}
        return sum(int(t.get("received_bytes", 0)) for t in tracks.values())

    def create_session(
        self,
        *,
        mime_type: str | None = None,
        camera_mime_type: str | None = None,
        title: str | None = None,
        has_audio: bool = True,
        has_camera: bool = False,
        client_ip: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_dirs_locked()
            self._cleanup_stale_sessions_locked()

            count, used_bytes = self._compute_usage_locked()
            in_flight_bytes = sum(self._session_total_bytes(s) for s in self._sessions.values())
            if len(self._sessions) >= self._max_active_sessions:
                raise RecordingQuotaError(
                    "当前同时进行的录制会话数已达上限，请等待现有录制结束后再试"
                )
            if count + len(self._sessions) >= self._max_count:
                raise RecordingQuotaError(
                    f"录制列表已达上限（最多保留 {self._max_count} 条），请先在 /record 删除旧录制后再试"
                )
            if used_bytes + in_flight_bytes >= self._max_total_bytes:
                raise RecordingQuotaError(
                    "服务器录制存储空间已达配额上限，请先在 /record 清理旧视频后再试"
                )

            norm_mime, ext = normalize_video_mime(mime_type)
            cam_mime, cam_ext = normalize_video_mime(camera_mime_type or mime_type)
            ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
            record_id = f"rec_{ts}_{secrets.token_hex(3)}"
            while self._meta_path(record_id).exists() or record_id in self._sessions:
                record_id = f"rec_{ts}_{secrets.token_hex(3)}"

            clean_title = (title or "").strip()[:MAX_TITLE_LEN] or _default_title_now()
            upload_token = secrets.token_urlsafe(24)
            now_ts = time.time()
            self._part_path(record_id, "screen").write_bytes(b"")
            if has_camera:
                self._part_path(record_id, "camera").write_bytes(b"")

            self._sessions[record_id] = {
                "record_id": record_id,
                "upload_token": upload_token,
                "title": clean_title,
                "has_audio": bool(has_audio),
                "has_camera": bool(has_camera),
                "client_ip": (client_ip or "")[:64],
                "created_at": _utc_now_local_iso(),
                "created_ts": now_ts,
                "updated_ts": now_ts,
                "tracks": {
                    "screen": {
                        "mime_type": norm_mime,
                        "ext": ext,
                        "next_index": 0,
                        "received_bytes": 0,
                        "magic_checked": False,
                    },
                    "camera": {
                        "mime_type": cam_mime,
                        "ext": cam_ext,
                        "next_index": 0,
                        "received_bytes": 0,
                        "magic_checked": False,
                    },
                },
            }
            return {
                "record_id": record_id,
                "upload_token": upload_token,
                "chunk_size_bytes": DEFAULT_CHUNK_BYTES,
                "max_chunk_bytes": MAX_CHUNK_BYTES,
                "max_single_bytes": self._max_single_bytes,
                "max_duration_sec": MAX_RECORDING_DURATION_SEC,
                "has_camera": bool(has_camera),
            }

    def _require_session_locked(self, record_id: str, upload_token: str) -> dict[str, Any]:
        rid = self._validate_record_id(record_id)
        sess = self._sessions.get(rid)
        if sess is None:
            raise KeyError("Recording upload session not found or already closed")
        expected = str(sess.get("upload_token") or "")
        given = (upload_token or "").strip()
        if not expected or not given or not hmac.compare_digest(expected, given):
            raise RecordingAuthError("Invalid recording upload token")
        return sess

    def verify_session_token(self, record_id: str, upload_token: str) -> None:
        """Fast pre-body auth check so unauthenticated callers cannot buffer chunk bodies."""
        with self._lock:
            self._require_session_locked(record_id, upload_token)

    def append_chunk(
        self,
        record_id: str,
        *,
        upload_token: str,
        chunk_index: int,
        data: bytes,
        track: TrackKind = "screen",
    ) -> dict[str, Any]:
        tr = self._validate_track(track)
        if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
            raise ValueError("分片数据不能为空")
        if len(data) > MAX_CHUNK_BYTES:
            raise ValueError(f"单个分片不能超过 {MAX_CHUNK_BYTES // (1024 * 1024)} MiB")

        with self._lock:
            sess = self._require_session_locked(record_id, upload_token)
            if tr == "camera" and not sess.get("has_camera"):
                raise ValueError("当前录制会话未开启摄像头双视角流")

            tstate = sess["tracks"][tr]
            expected_idx = int(tstate["next_index"])
            if chunk_index != expected_idx:
                raise ValueError(f"{tr} 分片序号不连续：期望 {expected_idx}，实际收到 {chunk_index}")

            new_session_total = self._session_total_bytes(sess) + len(data)
            if new_session_total > self._max_single_bytes:
                raise RecordingQuotaError(
                    f"单条录制超过体积上限（{self._max_single_bytes // (1024 * 1024)} MiB）"
                )

            _, used_bytes = self._compute_usage_locked()
            in_flight_other = sum(
                self._session_total_bytes(s)
                for rid, s in self._sessions.items()
                if rid != record_id
            )
            if used_bytes + in_flight_other + new_session_total > self._max_total_bytes:
                raise RecordingQuotaError("服务器录制总配额已满，请清理 /record 旧录制")

            detected_magic: tuple[str, str] | None = None
            if not tstate["magic_checked"]:
                detected_magic = detect_video_magic(bytes(data[:32]))
                if detected_magic is None:
                    raise ValueError("视频流文件头校验失败，仅支持 WebM / MP4 录制流")

            part_path = self._part_path(record_id, tr)
            with part_path.open("ab") as fh:
                fh.write(data)

            if detected_magic is not None:
                det_mime, det_ext = detected_magic
                req_is_audio = str(tstate.get("mime_type") or "").startswith("audio/")
                if req_is_audio and tr == "screen":
                    tstate["mime_type"] = "audio/mp4" if det_ext == ".mp4" else "audio/webm"
                else:
                    tstate["mime_type"] = det_mime
                tstate["ext"] = det_ext
                tstate["magic_checked"] = True
            tstate["next_index"] = expected_idx + 1
            tstate["received_bytes"] = int(tstate["received_bytes"]) + len(data)
            sess["updated_ts"] = time.time()
            return {
                "record_id": record_id,
                "track": tr,
                "next_index": tstate["next_index"],
                "received_bytes": tstate["received_bytes"],
                "session_total_bytes": new_session_total,
            }

    def finish_session(
        self,
        record_id: str,
        *,
        upload_token: str,
        duration_sec: float,
        ended_reason: str = "manual",
        has_audio: bool | None = None,
        title: str | None = None,
        slide_events: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            sess = self._require_session_locked(record_id, upload_token)
            count, _ = self._compute_usage_locked()
            if count >= self._max_count:
                self._sessions.pop(record_id, None)
                self._part_path(record_id, "screen").unlink(missing_ok=True)
                self._part_path(record_id, "camera").unlink(missing_ok=True)
                raise RecordingQuotaError(
                    f"录制列表已达上限（最多保留 {self._max_count} 条），无法保存新录制"
                )
            screen_state = sess["tracks"]["screen"]
            cam_state = sess["tracks"]["camera"]
            screen_part = self._part_path(record_id, "screen")
            cam_part = self._part_path(record_id, "camera")

            screen_bytes = int(screen_state.get("received_bytes", 0))
            if screen_bytes <= 0 or not screen_part.exists():
                self._sessions.pop(record_id, None)
                screen_part.unlink(missing_ok=True)
                cam_part.unlink(missing_ok=True)
                raise ValueError("未收到有效录制数据，无法保存视频")

            ext = str(screen_state.get("ext") or ".webm")
            mime_type = str(screen_state.get("mime_type") or "video/webm")
            final_video = self._base_dir / f"{record_id}{ext}"
            os.replace(screen_part, final_video)
            file_size = final_video.stat().st_size

            cam_bytes = int(cam_state.get("received_bytes", 0))
            final_has_camera = False
            cam_ext: str | None = None
            cam_mime: str | None = None
            cam_file_size = 0
            if sess.get("has_camera") and cam_bytes > 0 and cam_part.exists():
                cam_ext = str(cam_state.get("ext") or ".webm")
                cam_mime = str(cam_state.get("mime_type") or "video/webm")
                final_cam = self._base_dir / f"{record_id}_cam{cam_ext}"
                os.replace(cam_part, final_cam)
                cam_file_size = final_cam.stat().st_size
                final_has_camera = True
            else:
                cam_part.unlink(missing_ok=True)

            try:
                dur = round(max(0.0, min(float(MAX_RECORDING_DURATION_SEC), float(duration_sec))), 1)
            except (TypeError, ValueError):
                dur = 0.0
            reason = ended_reason if ended_reason in _VALID_ENDED_REASONS else "manual"
            final_title = (
                (title or "").strip()[:MAX_TITLE_LEN]
                if isinstance(title, str) and title.strip()
                else str(sess.get("title") or _default_title_now())
            )
            final_has_audio = bool(sess.get("has_audio", True)) if has_audio is None else bool(has_audio)
            events = sanitize_slide_events(slide_events)

            meta: dict[str, Any] = {
                "record_id": record_id,
                "title": final_title,
                "created_at": str(sess.get("created_at") or _utc_now_local_iso()),
                "finished_at": _utc_now_local_iso(),
                "duration_sec": dur,
                "file_size_bytes": file_size,
                "total_size_bytes": file_size + cam_file_size,
                "mime_type": mime_type,
                "ext": ext,
                "ended_reason": reason,
                "has_audio": final_has_audio,
                "has_camera": final_has_camera,
                "camera_mime_type": cam_mime,
                "camera_ext": cam_ext,
                "camera_file_size_bytes": cam_file_size,
                "slide_events": events,
            }
            meta_path = self._meta_path(record_id)
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_meta, meta_path)
            self._sessions.pop(record_id, None)
            return self._decorate_public_meta(meta)

    def abort_session(self, record_id: str, *, upload_token: str) -> bool:
        with self._lock:
            self._require_session_locked(record_id, upload_token)
            self._sessions.pop(record_id, None)
            self._part_path(record_id, "screen").unlink(missing_ok=True)
            self._part_path(record_id, "camera").unlink(missing_ok=True)
            return True

    @staticmethod
    def _decorate_public_meta(meta: dict[str, Any]) -> dict[str, Any]:
        rid = meta["record_id"]
        out = dict(meta)
        out["video_url"] = f"/api/records/{rid}/video"
        out["download_url"] = f"/api/records/{rid}/video?download=1"
        has_cam = bool(out.get("has_camera"))
        out["has_camera"] = has_cam
        if has_cam:
            out["camera_video_url"] = f"/api/records/{rid}/video?track=camera"
            out["camera_download_url"] = f"/api/records/{rid}/video?track=camera&download=1"
        else:
            out["camera_video_url"] = None
            out["camera_download_url"] = None
        screen_sz = int(out.get("file_size_bytes") or 0)
        cam_sz = int(out.get("camera_file_size_bytes") or 0) if has_cam else 0
        out["total_size_bytes"] = screen_sz + cam_sz
        return out

    def list_recordings(self) -> dict[str, Any]:
        with self._lock:
            self._cleanup_stale_sessions_locked()
            items: list[dict[str, Any]] = []
            total_bytes = 0
            total_duration = 0.0
            if self._base_dir.exists():
                for meta_file in sorted(self._base_dir.glob("*.json"), reverse=True):
                    if not meta_file.is_file() or meta_file.is_symlink():
                        continue
                    meta = self._read_meta_file(meta_file)
                    if meta is None:
                        continue
                    vid_path = self._resolve_video_path_from_meta(meta, "screen")
                    if vid_path is None:
                        continue
                    try:
                        screen_size = vid_path.stat().st_size
                    except OSError:
                        continue
                    meta["file_size_bytes"] = screen_size
                    cam_path = self._resolve_video_path_from_meta(meta, "camera")
                    if cam_path is not None:
                        try:
                            cam_size = cam_path.stat().st_size
                        except OSError:
                            cam_size = 0
                        meta["has_camera"] = True
                        meta["camera_file_size_bytes"] = cam_size
                    else:
                        meta["has_camera"] = False
                        meta["camera_file_size_bytes"] = 0
                        cam_size = 0
                    total_bytes += screen_size + cam_size
                    total_duration += float(meta.get("duration_sec") or 0.0)
                    items.append(self._decorate_public_meta(meta))
            items.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
            return {
                "count": len(items),
                "total_bytes": total_bytes,
                "max_total_bytes": self._max_total_bytes,
                "max_count": self._max_count,
                "total_duration_sec": round(total_duration, 1),
                "items": items,
            }

    def get_recording_video(
        self, record_id: str, track: TrackKind = "screen"
    ) -> tuple[dict[str, Any], Path]:
        rid = self._validate_record_id(record_id)
        tr = self._validate_track(track)
        with self._lock:
            meta_path = self._meta_path(rid)
            if not meta_path.exists():
                raise KeyError("Recording not found")
            meta = self._read_meta_file(meta_path)
            if meta is None:
                raise KeyError("Recording not found")
            vid_path = self._resolve_video_path_from_meta(meta, tr)
            if vid_path is None:
                raise KeyError("Recording video file not found")
            return self._decorate_public_meta(meta), vid_path

    def rename_recording(self, record_id: str, new_title: str) -> dict[str, Any]:
        rid = self._validate_record_id(record_id)
        cleaned = (new_title or "").strip()[:MAX_TITLE_LEN]
        if not cleaned:
            raise ValueError("标题不能为空")
        with self._lock:
            meta_path = self._meta_path(rid)
            if not meta_path.exists():
                raise KeyError("Recording not found")
            meta = self._read_meta_file(meta_path)
            if meta is None:
                raise KeyError("Recording not found")
            meta["title"] = cleaned
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_meta, meta_path)
            return self._decorate_public_meta(meta)

    def delete_recording(self, record_id: str) -> bool:
        rid = self._validate_record_id(record_id)
        with self._lock:
            meta_path = self._meta_path(rid)
            meta = self._read_meta_file(meta_path) if meta_path.exists() else None
            if meta is None:
                raise KeyError("Recording not found")
            for tr in ("screen", "camera"):
                vid_path = self._resolve_video_path_from_meta(meta, tr)  # type: ignore[arg-type]
                if vid_path is not None:
                    vid_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return True
