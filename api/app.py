from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from adapters.weather_cache import WeatherSunlightCache
from agent.orchestrator import SeatAgentOrchestrator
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

app = FastAPI(
    title="SJTU Library Seat Smart Perception & Agent Demo",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.RLock()
_engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)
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


class TicketReviewRequest(BaseModel):
    decision: Literal["CONFIRMED", "IGNORED", "FALSE_POSITIVE"]
    note: str = Field(default="", max_length=1000)
    episode_id: str | None = None


class TicketRevokeRequest(BaseModel):
    episode_id: str | None = None


class EvolutionResolveRequest(BaseModel):
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED"]
    resolution: str = Field(default="", max_length=2000)
    report_file: str | None = Field(default=None, max_length=260)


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
def get_clean_frame(frame_index: int) -> FileResponse:
    with _lock:
        if frame_index < 1 or frame_index > _engine.total_frames:
            raise HTTPException(status_code=404, detail="Frame index out of range")
        frame = _engine.frames[frame_index - 1]
    cf = Path(frame["clean_file"])
    img_path = cf if cf.is_absolute() else (REPO_ROOT / cf)
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Frame image file not found")
    return FileResponse(str(img_path), media_type="image/jpeg")


@app.get("/api/evidence/{frame_index}/{seat_id}.jpg")
def get_evidence_crop(frame_index: int, seat_id: str) -> Response:
    with _lock:
        try:
            jpg_bytes = _engine.crop_seat_evidence_jpg(frame_index, seat_id)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail="Evidence image not found") from exc
    return Response(content=jpg_bytes, media_type="image/jpeg")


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
    with _lock:
        try:
            tk = _engine.review_ticket(
                ticket_id,
                req.decision,
                req.note,
                expected_episode_id=req.episode_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            status_code = 409 if ("already closed" in msg or "episode mismatch" in msg) else 400
            raise HTTPException(status_code=status_code, detail=msg) from exc
        return {"ticket": tk.to_dict(), "snapshot": _engine.get_snapshot()}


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
            try:
                jpg_bytes = _engine.crop_seat_evidence_jpg(ev_frame_idx, ev_seat_id)
            except (KeyError, FileNotFoundError, RuntimeError) as exc:
                raise HTTPException(status_code=404, detail="Evidence image not found") from exc
    return Response(content=jpg_bytes, media_type="image/jpeg")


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
