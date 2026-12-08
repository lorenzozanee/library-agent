from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from adapters.weather_cache import WeatherSunlightCache
from agent.orchestrator import SeatAgentOrchestrator
from core.feedback_store import (
    MAX_DATA_URL_LEN,
    MAX_IMAGE_ATTACHMENTS,
    ImageAttachmentInput,
    TrustLevel,
    UserFeedbackStore,
    decode_image_data_url,
    detect_image_format,
)
from core.replay_engine import (
    ABSENCE_MIN_BOUNDS,
    LibraryReplayEngine,
    T1_MIN_BOUNDS,
    T2_MIN_BOUNDS,
    parse_evidence_ref,
)
from tools.registry import AgentRole, ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
load_dotenv(REPO_ROOT / ".env", override=False)

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB hard guard (4 × 5MB base64 + JSON overhead)
FEEDBACK_RATE_WINDOW_SEC = 600  # 10 minutes
FEEDBACK_MAX_PER_WINDOW = 5
FEEDBACK_DAY_WINDOW_SEC = 86400  # 24 hours
FEEDBACK_MAX_PER_DAY = 20
FEEDBACK_MAX_PENDING_QUEUE = 200
_RATE_LIMITER_MAX_KEYS = 4096


class _FeedbackRateLimiter:
    """Thread-safe, O(1)-eviction, memory-bounded per-IP sliding-window limiter."""

    def __init__(
        self,
        *,
        window_sec: int = FEEDBACK_RATE_WINDOW_SEC,
        max_per_window: int = FEEDBACK_MAX_PER_WINDOW,
        day_sec: int = FEEDBACK_DAY_WINDOW_SEC,
        max_per_day: int = FEEDBACK_MAX_PER_DAY,
        max_keys: int = _RATE_LIMITER_MAX_KEYS,
    ) -> None:
        self._window_sec = window_sec
        self._max_per_window = max_per_window
        self._day_sec = day_sec
        self._max_per_day = max_per_day
        self._max_keys = max(1, max_keys)
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def unrecord(self, client_key: str, ts: float) -> None:
        with self._lock:
            q = self._hits.get(client_key)
            if not q:
                return
            if q[-1] == ts:
                q.pop()
            else:
                try:
                    q.remove(ts)
                except ValueError:
                    pass
            if not q:
                self._hits.pop(client_key, None)

    def check_and_record(self, client_key: str, now_ts: float | None = None) -> float:
        now = time.monotonic() if now_ts is None else now_ts
        day_cutoff = now - self._day_sec
        win_cutoff = now - self._window_sec
        with self._lock:
            q = self._hits.get(client_key)
            if q is not None:
                while q and q[0] <= day_cutoff:
                    q.popleft()
                if not q:
                    self._hits.pop(client_key, None)
                    q = None

            if q is not None:
                recent = [ts for ts in q if ts > win_cutoff]
                if len(recent) >= self._max_per_window:
                    retry_after = max(1, math.ceil((recent[0] + self._window_sec) - now))
                    win_min = max(1, round(self._window_sec / 60))
                    raise HTTPException(
                        status_code=429,
                        detail=f"提交过于频繁：{win_min} 分钟内最多提交 {self._max_per_window} 条反馈，请稍后再试",
                        headers={"Retry-After": str(retry_after)},
                    )
                if len(q) >= self._max_per_day:
                    retry_after = max(1, math.ceil((q[0] + self._day_sec) - now))
                    raise HTTPException(
                        status_code=429,
                        detail=f"今日反馈提交已达上限（{self._max_per_day} 条/24小时），请明日再试",
                        headers={"Retry-After": str(retry_after)},
                    )
                q.append(now)
                self._hits.move_to_end(client_key)
                return now

            # Evict least-recently-active IP buckets in O(1)
            while len(self._hits) >= self._max_keys:
                self._hits.popitem(last=False)
            self._hits[client_key] = deque([now])
            return now


_TRUSTED_LOCAL_PROXIES = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def _extract_client_ip(request: Request) -> str:
    host = request.client.host if request.client and request.client.host else "unknown"
    if host in _TRUSTED_LOCAL_PROXIES:
        real_ip = (request.headers.get("x-real-ip") or "").strip()
        if real_ip:
            return real_ip[:64]
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1][:64]
    return host[:64]


def _resolve_trust_level(provided_token: str) -> TrustLevel:
    """Constant-time check against fixed EVOLUTION_INTERNAL_TOKEN in .env.

    Empty or mismatched tokens NEVER block submission — they downgrade to
    EXTERNAL so untrusted callers still complete submission and enter full
    multi-layer triage & anti-abuse gates.
    """
    expected = os.environ.get("EVOLUTION_INTERNAL_TOKEN", "").strip()
    given = (provided_token or "").strip()
    if not expected or not given:
        return "EXTERNAL"
    exp_digest = hashlib.sha256(expected.encode("utf-8")).digest()
    giv_digest = hashlib.sha256(given.encode("utf-8")).digest()
    if hmac.compare_digest(exp_digest, giv_digest):
        return "INTERNAL"
    return "EXTERNAL"


def _coerce_internal_token(value: Any) -> str:
    """Normalize malformed/oversized internal_token to '' so Pydantic never 422-blocks or echoes it."""
    if not isinstance(value, str):
        return ""
    trimmed = value.strip()
    if len(trimmed) > 256:
        return ""
    return trimmed


class _BodyTooLargeError(Exception):
    pass


class _BodySizeLimitMiddleware:
    """Pure-ASGI request body size limiter protecting memory before JSON/Pydantic parsing."""

    def __init__(self, inner_app: Any, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.inner_app = inner_app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.inner_app(scope, receive, send)
            return

        for k, v in scope.get("headers") or ():
            if k.lower() == b"content-length":
                try:
                    if int(v.decode("ascii")) > self.max_bytes:
                        resp = JSONResponse(
                            {"detail": "请求体过大，请减少图片数量或压缩图片后再试"},
                            status_code=413,
                        )
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    pass

        received_bytes = 0
        response_started = False

        async def guarded_receive() -> dict[str, Any]:
            nonlocal received_bytes
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body") or b""
                received_bytes += len(body)
                if received_bytes > self.max_bytes:
                    raise _BodyTooLargeError()
            return msg

        async def tracked_send(msg: dict[str, Any]) -> None:
            nonlocal response_started
            if msg.get("type") == "http.response.start":
                response_started = True
            await send(msg)

        try:
            await self.inner_app(scope, guarded_receive, tracked_send)
        except _BodyTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    {"detail": "请求体过大，请减少图片数量或压缩图片后再试"},
                    status_code=413,
                )
                await resp(scope, receive, send)


app = FastAPI(
    title="SJTU Library Seat Smart Perception & Agent Demo",
    version="1.0.0",
)
app.add_middleware(_BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.RLock()
_engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
_user_feedback_store = UserFeedbackStore(REPO_ROOT / "data/evolution/user_feedback")
_feedback_rate_limiter = _FeedbackRateLimiter()
_weather = WeatherSunlightCache()
_registry = ToolRegistry(_engine, _weather, lock=_lock)
_orchestrator = SeatAgentOrchestrator(_registry, repo_root=REPO_ROOT)


def _find_pos_near(hhmm: str) -> int:
    target = f"2026-10-29T{hhmm}"
    best_pos = 0
    for idx, f in enumerate(_engine.frames):
        if f["timestamp"] >= target:
            best_pos = idx
            break
        best_pos = idx
    return best_pos


HIGHLIGHTS = [
    {"id": "open", "label": "08:05 清晨开馆", "desc": "低上座率与东向采光推荐", "pos": _find_pos_near("08:05:00")},
    {"id": "a5_097", "label": "11:27 LC2-E-097 留物", "desc": "前排高清离开未暂离与连环抢座", "pos": _find_pos_near("11:27:00")},
    {"id": "lunch", "label": "12:13 午间暂离", "desc": "7名读者合法暂离零误报", "pos": _find_pos_near("12:13:00")},
    {"id": "pm_peak", "label": "14:45 下午高峰", "desc": "70+座在用，多条件找座与异常核验", "pos": _find_pos_near("14:45:00")},
    {"id": "eve_peak", "label": "20:00 晚间满座", "desc": "87%上座率与馆员空间问答", "pos": _find_pos_near("20:00:00")},
]

# Boot directly to afternoon busy peak (14:45) so clients read live server state
# without ever hijacking each other's clock when opening /staff or /reader.
_engine.jump_to(HIGHLIGHTS[3]["pos"])


class JumpRequest(BaseModel):
    pos: int = Field(..., ge=0)


class StepRequest(BaseModel):
    delta: int = Field(default=1, ge=-50, le=50)


class ModelSwitchRequest(BaseModel):
    model: Literal["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo11s_ft", "yolo11x_ft"]


class ImageSourceSwitchRequest(BaseModel):
    image_source: Literal["clean", "ai_restore"]


class RuleThresholdsRequest(BaseModel):
    t1_min: int = Field(
        ..., ge=T1_MIN_BOUNDS[0], le=T1_MIN_BOUNDS[1], description="人占座（无约坐人）阈值（分钟）"
    )
    t2_min: int = Field(
        ..., ge=T2_MIN_BOUNDS[0], le=T2_MIN_BOUNDS[1], description="物品占座（无约留物）阈值（分钟）"
    )
    absence_min: int = Field(
        ...,
        ge=ABSENCE_MIN_BOUNDS[0],
        le=ABSENCE_MIN_BOUNDS[1],
        description="预约未使用与长时间离座统一阈值（分钟，同步设置 T3=T4）",
    )


class ImageAttachmentPayload(BaseModel):
    filename: str = Field(default="", max_length=120)
    data_url: str = Field(..., min_length=16, max_length=MAX_DATA_URL_LEN)


class TicketReviewRequest(BaseModel):
    decision: Literal["CONFIRMED", "IGNORED", "FALSE_POSITIVE"]
    note: str = Field(default="", max_length=1000)
    episode_id: str | None = None
    attachments: list[ImageAttachmentPayload] = Field(
        default_factory=list, max_length=MAX_IMAGE_ATTACHMENTS
    )
    internal_token: str = Field(default="")

    @field_validator("internal_token", mode="before")
    @classmethod
    def _validate_internal_token(cls, v: Any) -> str:
        return _coerce_internal_token(v)


class TicketRevokeRequest(BaseModel):
    episode_id: str | None = None


class EvolutionResolveRequest(BaseModel):
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED"]
    resolution: str = Field(default="", max_length=2000)
    report_file: str | None = Field(default=None, max_length=260)


class UserFeedbackCreateRequest(BaseModel):
    category: Literal["BUG", "FEATURE", "UX"] = "BUG"
    title: str = Field(default="", max_length=120)
    description: str = Field(..., min_length=1, max_length=2000)
    reporter_role: Literal["reader", "librarian", "visitor"] = "visitor"
    contact: str = Field(default="", max_length=120)
    page_route: str = Field(default="", max_length=120)
    active_view: str = Field(default="", max_length=60)
    viewport: str = Field(default="", max_length=40)
    attachments: list[ImageAttachmentPayload] = Field(
        default_factory=list, max_length=MAX_IMAGE_ATTACHMENTS
    )
    internal_token: str = Field(default="")

    @field_validator("internal_token", mode="before")
    @classmethod
    def _validate_internal_token(cls, v: Any) -> str:
        return _coerce_internal_token(v)


def _decode_attachment_payloads(
    payloads: list[ImageAttachmentPayload],
) -> list[ImageAttachmentInput]:
    if len(payloads) > MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(
            status_code=400, detail=f"单次最多附带 {MAX_IMAGE_ATTACHMENTS} 张图片"
        )
    decoded: list[ImageAttachmentInput] = []
    for item in payloads:
        try:
            decoded.append(decode_image_data_url(item.data_url, item.filename))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return decoded


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)


@app.get("/api/health")
def health() -> dict[str, Any]:
    with _lock:
        return {
            "status": "ok",
            "active_image_source": _engine.active_image_source,
            "available_image_sources": _engine.available_image_sources,
            "active_model": _engine.active_model,
            "available_models": _engine.available_models,
            "total_frames": _engine.total_frames,
        }


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    with _lock:
        return {
            "zone": "主馆二楼 C200-东区（E）",
            "date": "2026-10-29",
            "total_frames": _engine.total_frames,
            "active_image_source": _engine.active_image_source,
            "available_image_sources": _engine.available_image_sources,
            "available_models": _engine.available_models,
            "roi_config": _engine.roi_config,
            "rule_thresholds": _engine.serialize_rule_thresholds(_engine.rule_config),
            "default_rule_thresholds": _engine.serialize_rule_thresholds(_engine.default_rule_config),
            "highlights": HIGHLIGHTS,
            "frames_index": [
                {"pos": idx, "frame_index": f["frame_index"], "timestamp": f["timestamp"]}
                for idx, f in enumerate(_engine.frames)
            ],
        }


@app.get("/api/replay/state")
def get_replay_state() -> dict[str, Any]:
    with _lock:
        return _engine.get_snapshot()


@app.post("/api/replay/jump")
def jump_replay(req: JumpRequest) -> dict[str, Any]:
    with _lock:
        return _engine.jump_to(req.pos)


@app.post("/api/replay/step")
def step_replay(req: StepRequest) -> dict[str, Any]:
    with _lock:
        return _engine.step(req.delta)


@app.post("/api/replay/model")
def switch_vision_model(req: ModelSwitchRequest) -> dict[str, Any]:
    with _lock:
        try:
            return _engine.switch_model(req.model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/replay/image-source")
def switch_vision_image_source(req: ImageSourceSwitchRequest) -> dict[str, Any]:
    with _lock:
        try:
            return _engine.switch_image_source(req.image_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/replay/rules")
def update_replay_rules(req: RuleThresholdsRequest) -> dict[str, Any]:
    with _lock:
        try:
            return _engine.update_rule_thresholds(
                t1_min=req.t1_min,
                t2_min=req.t2_min,
                absence_min=req.absence_min,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/frames/{frame_index}.jpg")
def get_clean_frame(
    frame_index: int,
    source: Literal["clean", "ai_restore"] | None = Query(default=None),
) -> FileResponse:
    with _lock:
        try:
            img_path = _engine.get_frame_image_path(frame_index, image_source=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Frame image file not found")
    headers = {"Cache-Control": "no-store"} if source is None else None
    return FileResponse(str(img_path), media_type="image/jpeg", headers=headers)


@app.get("/api/evidence/{frame_index}/{seat_id}.jpg")
def get_evidence_crop(
    frame_index: int,
    seat_id: str,
    source: Literal["clean", "ai_restore"] | None = Query(default=None),
) -> Response:
    with _lock:
        try:
            jpg_bytes = _engine.crop_seat_evidence_jpg(frame_index, seat_id, image_source=source)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail="Evidence image not found") from exc
    headers = {"Cache-Control": "no-store"} if source is None else None
    return Response(content=jpg_bytes, media_type="image/jpeg", headers=headers)


@app.get("/api/seats/{seat_id}")
def get_seat_detail(seat_id: str, window_min: int = Query(default=180, ge=10, le=840)) -> dict[str, Any]:
    with _lock:
        try:
            return _registry.execute(
                "librarian",
                "get_seat_detail_and_history",
                {"seat_id": seat_id, "window_min": window_min},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/review")
def review_ticket(ticket_id: str, req: TicketReviewRequest) -> dict[str, Any]:
    trust_level: TrustLevel = (
        _resolve_trust_level(req.internal_token)
        if req.decision == "FALSE_POSITIVE"
        else "EXTERNAL"
    )
    decoded_attachments = (
        _decode_attachment_payloads(req.attachments)
        if req.decision == "FALSE_POSITIVE" and req.attachments
        else None
    )
    with _lock:
        try:
            tk = _engine.review_ticket(
                ticket_id,
                req.decision,
                req.note,
                expected_episode_id=req.episode_id,
                attachments=decoded_attachments,
                trust_level=trust_level,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            status_code = 409 if ("already closed" in msg or "episode mismatch" in msg) else 400
            raise HTTPException(status_code=status_code, detail=msg) from exc
        resp: dict[str, Any] = {"ticket": tk.to_dict(), "snapshot": _engine.get_snapshot()}
        if req.decision == "FALSE_POSITIVE":
            resp["trust_level"] = trust_level
        return resp


@app.post("/api/tickets/{ticket_id}/revoke")
def revoke_ticket_review(
    ticket_id: str, req: TicketRevokeRequest | None = None
) -> dict[str, Any]:
    with _lock:
        try:
            tk, deleted_reports = _engine.revoke_ticket_review(
                ticket_id,
                expected_episode_id=req.episode_id if req else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            status_code = 409 if ("cannot be revoked" in msg or "episode mismatch" in msg) else 400
            raise HTTPException(status_code=status_code, detail=msg) from exc
        return {
            "ticket": tk.to_dict(),
            "deleted_false_positive_reports": deleted_reports,
            "snapshot": _engine.get_snapshot(),
        }


@app.get("/api/evolution/false-positives")
def list_false_positive_reports(
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED", "ALL"] = Query(default="PENDING"),
) -> dict[str, Any]:
    with _lock:
        store = _engine.feedback_store
    if store is None:
        return {"status_filter": status, "count": 0, "reports": []}
    reports = store.list_reports(status=status)
    return {"status_filter": status, "count": len(reports), "reports": reports}


@app.get("/api/evolution/false-positives/{report_id}/evidence.jpg")
def get_false_positive_evidence_image(report_id: str) -> Response:
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    try:
        report, jpg_bytes = store.read_report_and_evidence(report_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    media_type = "image/jpeg"
    if jpg_bytes is not None:
        try:
            _, media_type = detect_image_format(jpg_bytes)
        except ValueError:
            jpg_bytes = None

    if jpg_bytes is None:
        # Fallback for legacy records saved before photo snapshots were added
        ticket = report.get("ticket") or {}
        ctx = report.get("context") or {}
        parsed = parse_evidence_ref(ticket.get("evidence_img_ref"))
        if parsed is not None:
            ev_frame_idx, ev_seat_id = parsed
        else:
            try:
                ev_frame_idx = int(ctx.get("frame_index") or 0)
            except (TypeError, ValueError):
                ev_frame_idx = 0
            ev_seat_id = str(ticket.get("seat_id") or "")
        if not ev_frame_idx or not ev_seat_id:
            raise HTTPException(status_code=404, detail="Evidence image not found")
        with _lock:
            ev_source = ctx.get("image_source") or "clean"
            if ev_source not in _engine.available_image_sources:
                ev_source = None
            try:
                jpg_bytes = _engine.crop_seat_evidence_jpg(
                    ev_frame_idx, ev_seat_id, image_source=ev_source
                )
            except (KeyError, FileNotFoundError, RuntimeError) as exc:
                raise HTTPException(status_code=404, detail="Evidence image not found") from exc
        media_type = "image/jpeg"
    return Response(
        content=jpg_bytes,
        media_type=media_type,
        headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": "inline"},
    )


@app.get("/api/evolution/false-positives/{report_id}/attachments/{attachment_index}")
def get_false_positive_attachment(report_id: str, attachment_index: int) -> Response:
    if attachment_index < 1 or attachment_index > MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=404, detail="Attachment not found")
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    try:
        _, raw, mime = store.read_attachment(report_id, attachment_index)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    return Response(
        content=raw,
        media_type=mime,
        headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": "inline"},
    )


@app.post("/api/evolution/false-positives/{report_id}/resolve")
def resolve_false_positive_report(report_id: str, req: EvolutionResolveRequest) -> dict[str, Any]:
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    try:
        updated = store.update_evolution_status(
            report_id,
            req.status,
            resolution=req.resolution,
            report_file=req.report_file,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"report": updated}


@app.post("/api/evolution/feedback")
def create_user_feedback(req: UserFeedbackCreateRequest, request: Request) -> dict[str, Any]:
    trust_level = _resolve_trust_level(req.internal_token)
    client_ip = _extract_client_ip(request)
    hit_ts: float | None = None
    if trust_level == "EXTERNAL":
        hit_ts = _feedback_rate_limiter.check_and_record(client_ip)
        if _user_feedback_store.count_summary()["pending"] >= FEEDBACK_MAX_PENDING_QUEUE:
            _feedback_rate_limiter.unrecord(client_ip, hit_ts)
            raise HTTPException(
                status_code=429,
                detail="当前待排查反馈队列已满，请等待管理员完成本轮处理后再提交",
            )
    decoded_attachments = _decode_attachment_payloads(req.attachments) if req.attachments else None
    with _lock:
        context = {
            "zone": "主馆二楼 C200-东区（E）",
            "page_route": req.page_route.strip()[:120],
            "active_view": req.active_view.strip()[:60],
            "viewport": req.viewport.strip()[:40],
            "active_image_source": _engine.active_image_source,
            "active_model": _engine.active_model,
            "rule_thresholds": _engine.serialize_rule_thresholds(_engine.rule_config),
            "replay_timestamp": _engine.current_frame["timestamp"],
            "frame_index": int(_engine.current_frame["frame_index"]),
        }
        fb_store = _user_feedback_store
    try:
        record = fb_store.record_feedback(
            category=req.category,
            title=req.title,
            description=req.description,
            reporter_role=req.reporter_role,
            contact=req.contact,
            context=context,
            attachments=decoded_attachments,
            trust_level=trust_level,
            max_pending=FEEDBACK_MAX_PENDING_QUEUE if trust_level == "EXTERNAL" else None,
        )
    except OverflowError as exc:
        if hit_ts is not None:
            _feedback_rate_limiter.unrecord(client_ip, hit_ts)
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"feedback": record}


@app.get("/api/evolution/feedback")
def list_user_feedback(
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED", "ALL"] = Query(default="PENDING"),
    category: Literal["BUG", "FEATURE", "UX", "ALL"] = Query(default="ALL"),
) -> dict[str, Any]:
    items = _user_feedback_store.list_feedback(status=status, category=category)
    return {
        "status_filter": status,
        "category_filter": category,
        "count": len(items),
        "items": items,
    }


@app.get("/api/evolution/feedback/{feedback_id}/attachments/{attachment_index}")
def get_user_feedback_attachment(feedback_id: str, attachment_index: int) -> Response:
    if attachment_index < 1 or attachment_index > MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=404, detail="Attachment not found")
    try:
        _, raw, mime = _user_feedback_store.read_attachment(feedback_id, attachment_index)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    return Response(
        content=raw,
        media_type=mime,
        headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": "inline"},
    )


@app.post("/api/evolution/feedback/{feedback_id}/resolve")
def resolve_user_feedback(feedback_id: str, req: EvolutionResolveRequest) -> dict[str, Any]:
    try:
        updated = _user_feedback_store.update_evolution_status(
            feedback_id,
            req.status,
            resolution=req.resolution,
            report_file=req.report_file,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"feedback": updated}


@app.get("/api/evolution/summary")
def get_evolution_summary() -> dict[str, Any]:
    with _lock:
        fp_store = _engine.feedback_store
        fb_store = _user_feedback_store
    fp_counts = fp_store.count_summary() if fp_store else {"pending": 0, "total": 0}
    fb_counts = fb_store.count_summary()
    return {
        "false_positives": fp_counts,
        "user_feedback": fb_counts,
        "total_pending": fp_counts["pending"] + fb_counts["pending"],
    }


@app.post("/api/agent/{role}/chat/stream")
def stream_agent_chat(role: Literal["reader", "librarian"], req: AgentChatRequest) -> StreamingResponse:
    agent_role: AgentRole = role
    with _lock:
        current_time_iso = _engine.current_time.isoformat()

    history_dicts = [{"role": m.role, "content": m.content} for m in req.history]

    def event_gen():
        for evt in _orchestrator.stream_chat(
            role=agent_role,
            user_message=req.message,
            current_time_iso=current_time_iso,
            history=history_dicts,
        ):
            payload = json.dumps(evt, ensure_ascii=False)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/staff", status_code=302)


@app.get("/staff", include_in_schema=False)
@app.get("/staff/", include_in_schema=False)
def staff_page() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/reader", include_in_schema=False)
@app.get("/reader/", include_in_schema=False)
def reader_page() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path), media_type="text/html")


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
