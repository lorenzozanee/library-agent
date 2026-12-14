from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.cookies import SimpleCookie
from pathlib import Path
import re
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, field_validator

from adapters.weather_cache import WeatherSunlightCache
from agent.orchestrator import SeatAgentOrchestrator
from core.evolution_report import (
    list_evolution_reports,
    prepare_online_report_html,
    resolve_report_path,
)
from core.feedback_store import (
    MAX_DATA_URL_LEN,
    MAX_GUIDANCE_LEN,
    MAX_IMAGE_ATTACHMENTS,
    VALID_EVOLUTION_STATUSES,
    EvolutionStateConflictError,
    ImageAttachmentInput,
    TrustLevel,
    UserFeedbackStore,
    decode_image_data_url,
    detect_image_format,
)
from core.recording_store import (
    MAX_CHUNK_BYTES,
    MAX_RECORDING_DURATION_SEC,
    MAX_TITLE_LEN,
    PresentationRecordingStore,
    RecordingAuthError,
    RecordingQuotaError,
)
from core.replay_engine import (
    ABSENCE_MIN_BOUNDS,
    LibraryReplayEngine,
    T1_MIN_BOUNDS,
    T2_MIN_BOUNDS,
    parse_evidence_ref,
)
from core.security import (
    BASE_SECURITY_HEADERS,
    DEFAULT_RATE_LIMITER_MAX_KEYS,
    ROBOTS_TXT_CONTENT,
    ConcurrencyLimiter,
    ConcurrencyLimitExceeded,
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    classify_api_rate_tier,
    is_same_origin_write_allowed,
    parse_allowed_origins,
)
from core.site_settings import SiteSettingsStore
from tools.registry import AgentRole, ToolRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
EVOLUTION_REPORTS_DIR = REPO_ROOT / "reports" / "evolution"
load_dotenv(REPO_ROOT / ".env", override=False)

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB hard guard (4 × 5MB base64 + JSON overhead)
FEEDBACK_RATE_WINDOW_SEC = 600  # 10 minutes
FEEDBACK_MAX_PER_WINDOW = 5
FEEDBACK_DAY_WINDOW_SEC = 86400  # 24 hours
FEEDBACK_MAX_PER_DAY = 20
FEEDBACK_MAX_PENDING_QUEUE = 200
FP_REPORT_RATE_WINDOW_SEC = 600
FP_REPORT_MAX_PER_WINDOW = 8
FP_REPORT_MAX_PER_DAY = 30
_RATE_LIMITER_MAX_KEYS = DEFAULT_RATE_LIMITER_MAX_KEYS
OUR_SESSION_COOKIE_NAME = "zagent_our_session"
OUR_SESSION_MAX_AGE_SEC = 60 * 60 * 24 * 365  # 1 year persistent session
_OUR_SESSION_VERSION = "v1"
_INVALID_TOKEN_SENTINEL = "\x00__INVALID_INTERNAL_TOKEN__"
OUR_LOGIN_RATE_WINDOW_SEC = 600
OUR_LOGIN_MAX_FAILS_PER_WINDOW = 10
OUR_LOGIN_MAX_FAILS_PER_DAY = 50
_ALLOWED_CORS_ORIGINS = parse_allowed_origins(os.environ.get("CORS_ALLOW_ORIGINS", ""))
_ENABLE_API_DOCS = os.environ.get("ENABLE_API_DOCS", "").strip().lower() in ("1", "true", "yes")


class _FeedbackRateLimiter:
    """FastAPI HTTP-429 adapter over core.security.SlidingWindowRateLimiter."""

    def __init__(
        self,
        *,
        window_sec: int = FEEDBACK_RATE_WINDOW_SEC,
        max_per_window: int = FEEDBACK_MAX_PER_WINDOW,
        day_sec: int = FEEDBACK_DAY_WINDOW_SEC,
        max_per_day: int = FEEDBACK_MAX_PER_DAY,
        max_keys: int = _RATE_LIMITER_MAX_KEYS,
        window_msg_template: str = "提交过于频繁：{win_min} 分钟内最多提交 {max_per_window} 条反馈，请稍后再试",
        day_msg_template: str = "今日反馈提交已达上限（{max_per_day} 条/24小时），请明日再试",
    ) -> None:
        self._inner = SlidingWindowRateLimiter(
            window_sec=window_sec,
            max_per_window=max_per_window,
            day_sec=day_sec,
            max_per_day=max_per_day,
            max_keys=max_keys,
            window_msg_template=window_msg_template,
            day_msg_template=day_msg_template,
        )

    @property
    def _hits(self) -> Any:
        return self._inner._hits

    def reset(self) -> None:
        self._inner.reset()

    def unrecord(self, client_key: str, ts: float) -> None:
        self._inner.unrecord(client_key, ts)

    def check_and_record(
        self, client_key: str, now_ts: float | None = None, *, multiplier: int = 1
    ) -> float:
        try:
            return self._inner.check_and_record(client_key, now_ts=now_ts, multiplier=multiplier)
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail=exc.detail,
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc


_TRUSTED_LOCAL_PROXIES = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def _get_scope_headers(scope: dict[str, Any], name: bytes) -> list[str]:
    return [
        v.decode("latin-1").strip()
        for k, v in (scope.get("headers") or ())
        if k.lower() == name
    ]


def _get_scope_header(scope: dict[str, Any], name: bytes, *, join_with: str | None = None) -> str:
    vals = [v for v in _get_scope_headers(scope, name) if v]
    if not vals:
        return ""
    if join_with is not None:
        return join_with.join(vals)
    return vals[0]


def _resolve_client_ip(host: str, real_ip: str, xff: str) -> str:
    if host in _TRUSTED_LOCAL_PROXIES:
        if real_ip:
            return real_ip[:64]
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1][:64]
    return host[:64]


def _extract_client_ip_from_scope(scope: dict[str, Any]) -> str:
    client = scope.get("client")
    host = str(client[0]) if isinstance(client, (tuple, list)) and client and client[0] else "unknown"
    real_ip = _get_scope_header(scope, b"x-real-ip")
    xff = _get_scope_header(scope, b"x-forwarded-for", join_with=", ")
    return _resolve_client_ip(host, real_ip, xff)


def _is_https_scope(scope: dict[str, Any]) -> bool:
    if str(scope.get("scheme") or "").lower() == "https":
        return True
    client = scope.get("client")
    host = str(client[0]) if isinstance(client, (tuple, list)) and client and client[0] else ""
    if host in _TRUSTED_LOCAL_PROXIES:
        raw_xfp = _get_scope_header(scope, b"x-forwarded-proto", join_with=", ")
        if raw_xfp:
            parts = [p.strip().lower() for p in raw_xfp.split(",") if p.strip()]
            if parts and parts[-1] == "https":
                return True
    return False


def _extract_client_ip(request: Request) -> str:
    host = request.client.host if request.client and request.client.host else "unknown"
    real_ip = (request.headers.get("x-real-ip") or "").strip()
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    return _resolve_client_ip(host, real_ip, xff)


def _get_configured_internal_token() -> str:
    return os.environ.get("EVOLUTION_INTERNAL_TOKEN", "").strip()


def _get_configured_owner_token() -> str:
    return os.environ.get("EVOLUTION_OWNER_TOKEN", "").strip()


def _constant_time_token_match(expected: str, provided_token: str) -> bool:
    if not provided_token or provided_token == _INVALID_TOKEN_SENTINEL:
        return False
    given = provided_token.strip()
    if not expected or not given:
        return False
    exp_digest = hashlib.sha256(expected.encode("utf-8")).digest()
    giv_digest = hashlib.sha256(given.encode("utf-8")).digest()
    return hmac.compare_digest(exp_digest, giv_digest)


def _is_valid_owner_token(provided_token: str) -> bool:
    return _constant_time_token_match(_get_configured_owner_token(), provided_token)


def _is_valid_internal_token(provided_token: str) -> bool:
    """Match either team submission token (EVOLUTION_INTERNAL_TOKEN) or owner token."""
    match_team = _constant_time_token_match(_get_configured_internal_token(), provided_token)
    match_owner = _constant_time_token_match(_get_configured_owner_token(), provided_token)
    return bool(match_team or match_owner)


def _issue_our_session_cookie(expected_token: str, now_ts: float | None = None) -> str:
    """Mint a stateless HMAC-signed session token with embedded server-side expiry."""
    exp = int((time.time() if now_ts is None else now_ts) + OUR_SESSION_MAX_AGE_SEC)
    payload = f"{_OUR_SESSION_VERSION}.{exp}"
    key = hashlib.sha256(expected_token.encode("utf-8")).digest()
    sig = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_our_session_cookie(
    cookie_val: str, expected_token: str, now_ts: float | None = None
) -> bool:
    parts = (cookie_val or "").strip().split(".")
    if len(parts) != 3:
        return False
    ver, exp_str, sig = parts
    if ver != _OUR_SESSION_VERSION or not exp_str.isdigit() or len(sig) != 64:
        return False
    now = time.time() if now_ts is None else now_ts
    if int(exp_str) <= now:
        return False
    payload = f"{ver}.{exp_str}"
    key = hashlib.sha256(expected_token.encode("utf-8")).digest()
    expected_sig = hmac.new(key, payload.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    host = request.client.host if request.client and request.client.host else ""
    if host in _TRUSTED_LOCAL_PROXIES:
        raw_xfp = (request.headers.get("x-forwarded-proto") or "").strip()
        if raw_xfp:
            parts = [p.strip().lower() for p in raw_xfp.split(",") if p.strip()]
            if parts and parts[-1] == "https":
                return True
    return False


def _is_owner_request_authenticated(
    request: Request, *, enforce_header_rate_limit: bool = True
) -> bool:
    """Verify /our write privilege via EVOLUTION_OWNER_TOKEN (header or HttpOnly session cookie).

    Team submission token (EVOLUTION_INTERNAL_TOKEN) is intentionally NOT accepted here.
    When X-Owner-Token or X-Internal-Token is explicitly supplied, it is validated strictly
    against EVOLUTION_OWNER_TOKEN (no cookie fallback) and invalid attempts are rate-limited.
    """
    expected = _get_configured_owner_token()
    if not expected:
        return False
    owner_hdr = (request.headers.get("x-owner-token") or "").strip()
    internal_hdr = (request.headers.get("x-internal-token") or "").strip()
    header_tok = owner_hdr if owner_hdr else internal_hdr
    if header_tok:
        if enforce_header_rate_limit:
            client_ip = _extract_client_ip(request)
            hit_ts = _our_login_rate_limiter.check_and_record(client_ip)
            if _is_valid_owner_token(header_tok):
                _our_login_rate_limiter.unrecord(client_ip, hit_ts)
                return True
            return False
        return _is_valid_owner_token(header_tok)
    cookie_val = (request.cookies.get(OUR_SESSION_COOKIE_NAME) or "").strip()
    if cookie_val:
        return _verify_our_session_cookie(cookie_val, expected)
    return False


def _require_owner_auth(request: Request) -> None:
    if not _get_configured_owner_token():
        raise HTTPException(
            status_code=503,
            detail="服务端尚未配置操作口令，当前仅支持只读浏览",
        )
    if not _is_owner_request_authenticated(request, enforce_header_rate_limit=True):
        raise HTTPException(
            status_code=401,
            detail="需要验证内部操作口令后方可执行此操作",
        )


def _resolve_trust_level(provided_token: str, request: Request | None = None) -> TrustLevel:
    """Constant-time check against EVOLUTION_INTERNAL_TOKEN (or EVOLUTION_OWNER_TOKEN) in .env.

    Empty or mismatched tokens NEVER block submission — they downgrade to
    EXTERNAL so untrusted callers still complete submission and enter full
    multi-layer triage & anti-abuse gates. When no explicit token is supplied
    in the body, an authenticated /our owner session cookie (or owner header)
    is honored automatically; explicitly provided wrong/malformed tokens never
    fall back to the session cookie.
    """
    if provided_token == _INVALID_TOKEN_SENTINEL:
        return "EXTERNAL"
    given = (provided_token or "").strip()
    if given:
        return "INTERNAL" if _is_valid_internal_token(given) else "EXTERNAL"
    if request is not None and _is_owner_request_authenticated(
        request, enforce_header_rate_limit=False
    ):
        return "INTERNAL"
    return "EXTERNAL"


def _coerce_internal_token(value: Any) -> str:
    """Normalize internal_token without 422-blocking or echoing plaintext.

    None / empty string map to '' (no token supplied); malformed non-string or
    oversized values map to an internal invalid sentinel so they never silently
    fall back to a session cookie.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        return _INVALID_TOKEN_SENTINEL
    trimmed = value.strip()
    if not trimmed:
        return ""
    if len(trimmed) > 256:
        return _INVALID_TOKEN_SENTINEL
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


def _has_valid_owner_cookie_in_scope(scope: dict[str, Any]) -> bool:
    expected = _get_configured_owner_token()
    if not expected:
        return False
    raw_cookie = _get_scope_header(scope, b"cookie", join_with="; ")
    if not raw_cookie or OUR_SESSION_COOKIE_NAME not in raw_cookie:
        return False
    jar = SimpleCookie()
    try:
        jar.load(raw_cookie)
    except Exception:
        return False
    morsel = jar.get(OUR_SESSION_COOKIE_NAME)
    if morsel is None or not morsel.value:
        return False
    return _verify_our_session_cookie(morsel.value, expected)


class _SecurityHeadersMiddleware:
    """Outermost ASGI middleware attaching baseline anti-clickjacking, CSP, and anti-crawl headers."""

    def __init__(self, inner_app: Any) -> None:
        self.inner_app = inner_app
        self._header_pairs = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in BASE_SECURITY_HEADERS.items()
        ]

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.inner_app(scope, receive, send)
            return

        async def send_with_headers(msg: dict[str, Any]) -> None:
            if msg.get("type") == "http.response.start":
                headers = list(msg.get("headers") or ())
                existing = {k.lower() for k, _ in headers}
                for k_bytes, v_bytes in self._header_pairs:
                    if k_bytes not in existing:
                        headers.append((k_bytes, v_bytes))
                msg = {**msg, "headers": headers}
            await send(msg)

        await self.inner_app(scope, receive, send_with_headers)


class _SameOriginWriteMiddleware:
    """Block cross-site state-changing requests (CSRF & cross-origin API leeching) globally."""

    def __init__(self, inner_app: Any, allowed_origins: frozenset[str]) -> None:
        self.inner_app = inner_app
        self.allowed_origins = allowed_origins

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in (
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        ):
            await self.inner_app(scope, receive, send)
            return

        host_vals = [v for v in _get_scope_headers(scope, b"host") if v]
        origin_vals = [v for v in _get_scope_headers(scope, b"origin") if v]
        sec_fetch_site = _get_scope_header(scope, b"sec-fetch-site")
        duplicate_conflict = len(set(host_vals)) > 1 or len(set(origin_vals)) > 1
        host = host_vals[0] if host_vals else ""
        origin = origin_vals[0] if origin_vals else ""
        expected_scheme = "https" if _is_https_scope(scope) else "http"
        if duplicate_conflict or not is_same_origin_write_allowed(
            host=host,
            origin=origin or None,
            sec_fetch_site=sec_fetch_site or None,
            allowed_origins=self.allowed_origins,
            expected_scheme=expected_scheme,
        ):
            resp = JSONResponse(
                {"detail": "拒绝跨站写操作请求，请从本站页面正常操作"},
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
            await resp(scope, receive, send)
            return

        await self.inner_app(scope, receive, send)


class _GlobalApiRateLimitMiddleware:
    """Default tiered rate limiter covering every current and future /api/* endpoint."""

    def __init__(self, inner_app: Any, limiters: dict[str, SlidingWindowRateLimiter]) -> None:
        self.inner_app = inner_app
        self.limiters = limiters

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.inner_app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET")
        tier = classify_api_rate_tier(method, path)
        if tier is None:
            await self.inner_app(scope, receive, send)
            return

        client_ip = _extract_client_ip_from_scope(scope)
        # Never rate-limit loopback health probes used by systemd/deploy verification
        if path == "/api/health" and client_ip in _TRUSTED_LOCAL_PROXIES:
            await self.inner_app(scope, receive, send)
            return

        limiter = self.limiters.get(tier)
        if limiter is not None:
            mult = 4 if _has_valid_owner_cookie_in_scope(scope) else 1
            try:
                limiter.check_and_record(client_ip, multiplier=mult)
            except RateLimitExceeded as exc:
                resp = JSONResponse(
                    {"detail": exc.detail},
                    status_code=429,
                    headers={
                        "Retry-After": str(exc.retry_after),
                        "Cache-Control": "no-store",
                    },
                )
                await resp(scope, receive, send)
                return

        await self.inner_app(scope, receive, send)


_api_rate_limiters: dict[str, SlidingWindowRateLimiter] = {
    "agent": SlidingWindowRateLimiter(
        window_sec=600,
        max_per_window=20,
        day_sec=86400,
        max_per_day=80,
        window_msg_template="智能体提问过于频繁：{win_min} 分钟内最多提问 {max_per_window} 次，请稍后再试",
        day_msg_template="今日智能体对话次数已达上限（{max_per_day} 次/24小时），请明日再试",
    ),
    "frames": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=360,
        day_sec=600,
        max_per_day=1200,
        window_msg_template="画面请求频率过高，请稍后再试",
        day_msg_template="短时间内画面抓取次数过多，已触发防爬取保护，请稍后再试",
    ),
    "evidence": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=800,
        day_sec=600,
        max_per_day=2400,
        window_msg_template="证据图请求频率过高，请稍后再试",
        day_msg_template="短时间内证据图访问过多，已触发防爬取保护，请稍后再试",
    ),
    "recompute": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=20,
        day_sec=600,
        max_per_day=120,
        window_msg_template="切换模型/画源/阈值过于频繁，请稍后再试",
        day_msg_template="短时间内重算操作次数过多，请稍后再试",
    ),
    "replay_ctrl": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=360,
        day_sec=600,
        max_per_day=1800,
        window_msg_template="回放控制请求过于频繁，请稍后再试",
        day_msg_template="短时间内回放控制请求过多，请稍后再试",
    ),
    "record_chunk": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=180,
        day_sec=600,
        max_per_day=1200,
        window_msg_template="录制分片上传频率过高，请稍后再试",
        day_msg_template="短时间内录制分片上传次数过多，请稍后再试",
    ),
    "api_write": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=60,
        day_sec=600,
        max_per_day=300,
        window_msg_template="写入请求过于频繁，请稍后再试",
        day_msg_template="短时间内写入请求过多，请稍后再试",
    ),
    "api_read": SlidingWindowRateLimiter(
        window_sec=60,
        max_per_window=360,
        day_sec=600,
        max_per_day=2400,
        window_msg_template="接口查询过于频繁，请稍后再试",
        day_msg_template="短时间内接口访问过多，已触发防爬取保护，请稍后再试",
    ),
}
_agent_concurrency_limiter = ConcurrencyLimiter(max_per_key=2, max_global=8)

app = FastAPI(
    title="SJTU Library Seat Smart Perception & Agent Demo",
    version="1.0.0",
    docs_url="/docs" if _ENABLE_API_DOCS else None,
    redoc_url="/redoc" if _ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_API_DOCS else None,
)
# Middleware order (added inner-to-outer; last added executes first):
app.add_middleware(_BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(_GlobalApiRateLimitMiddleware, limiters=_api_rate_limiters)
app.add_middleware(_SameOriginWriteMiddleware, allowed_origins=_ALLOWED_CORS_ORIGINS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_ALLOWED_CORS_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["Content-Type", "X-Owner-Token", "X-Internal-Token", "X-Device-Id"],
)
app.add_middleware(_SecurityHeadersMiddleware)

_lock = threading.RLock()
_engine = LibraryReplayEngine.for_c200_demo(REPO_ROOT)

_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_DEVICE_SESSIONS = 64
MAX_DEVICE_SESSIONS_PER_IP = 16
DEVICE_SESSION_TTL_SEC = 1800.0


@dataclass
class _DeviceSession:
    device_id: str
    client_ip: str
    engine: LibraryReplayEngine
    lock: threading.RLock
    registry: ToolRegistry
    last_access: float


class _DeviceSessionManager:
    """Bounded LRU per-device replay session registry sharing immutable vision/booking/ROI data."""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_DEVICE_SESSIONS,
        max_sessions_per_ip: int = MAX_DEVICE_SESSIONS_PER_IP,
        ttl_sec: float = DEVICE_SESSION_TTL_SEC,
    ) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._max_sessions_per_ip = max(1, int(max_sessions_per_ip))
        self._ttl_sec = max(10.0, float(ttl_sec))
        self._mgr_lock = threading.Lock()
        self._sessions: OrderedDict[str, _DeviceSession] = OrderedDict()
        self._create_limiter = SlidingWindowRateLimiter(
            window_sec=60,
            max_per_window=24,
            day_sec=3600,
            max_per_day=120,
            window_msg_template="创建独立回放会话过于频繁，请稍后再试",
            day_msg_template="创建独立回放会话次数已达上限，请稍后再试",
        )

    def _prune_expired_locked(self, now: float) -> None:
        cutoff = now - self._ttl_sec
        expired = [k for k, sess in self._sessions.items() if sess.last_access < cutoff]
        for k in expired:
            self._sessions.pop(k, None)

    def resolve_existing(
        self, device_id: str | None
    ) -> tuple[LibraryReplayEngine, threading.RLock, ToolRegistry]:
        """Lookup an existing device session without cloning a new engine."""
        did = (device_id or "").strip()
        if not did or not _DEVICE_ID_RE.match(did):
            return _engine, _lock, _registry
        now = time.monotonic()
        with self._mgr_lock:
            self._prune_expired_locked(now)
            existing = self._sessions.get(did)
            if existing is not None:
                existing.last_access = now
                self._sessions.move_to_end(did)
                return existing.engine, existing.lock, existing.registry
        return _engine, _lock, _registry

    def resolve(
        self, device_id: str | None, *, client_ip: str = ""
    ) -> tuple[LibraryReplayEngine, threading.RLock, ToolRegistry]:
        did = (device_id or "").strip()
        if not did or not _DEVICE_ID_RE.match(did):
            return _engine, _lock, _registry

        now = time.monotonic()
        with self._mgr_lock:
            self._prune_expired_locked(now)
            existing = self._sessions.get(did)
            if existing is not None:
                existing.last_access = now
                self._sessions.move_to_end(did)
                return existing.engine, existing.lock, existing.registry

        ip_key = (client_ip or "unknown").strip() or "unknown"
        try:
            self._create_limiter.check_and_record(ip_key)
        except RateLimitExceeded:
            # Graceful fallback to default engine instead of CPU-amplifying clones under rotating-ID flood
            return _engine, _lock, _registry

        # Clone outside manager lock so other devices are not blocked during initial frame replay
        with _lock:
            base_default_models = list(_engine._vision_sources[_engine._default_image_source].keys())
        preferred_model = _site_settings.pick_preferred_visible_model(base_default_models)
        new_engine = _engine.clone_for_session(
            initial_pos=_DEFAULT_BOOT_POS, default_model=preferred_model
        )
        new_lock = threading.RLock()
        new_registry = ToolRegistry(new_engine, _weather, lock=new_lock)

        now = time.monotonic()
        with self._mgr_lock:
            self._prune_expired_locked(now)
            existing = self._sessions.get(did)
            if existing is not None:
                existing.last_access = now
                self._sessions.move_to_end(did)
                return existing.engine, existing.lock, existing.registry
            # Enforce per-IP session cap first so one abusive IP cannot evict other users' sessions
            same_ip_keys = [k for k, s in self._sessions.items() if s.client_ip == ip_key]
            while len(same_ip_keys) >= self._max_sessions_per_ip:
                oldest_same_ip = same_ip_keys.pop(0)
                self._sessions.pop(oldest_same_ip, None)
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            sess = _DeviceSession(
                device_id=did,
                client_ip=ip_key,
                engine=new_engine,
                lock=new_lock,
                registry=new_registry,
                last_access=now,
            )
            self._sessions[did] = sess
            return sess.engine, sess.lock, sess.registry

    def active_count(self) -> int:
        with self._mgr_lock:
            self._prune_expired_locked(time.monotonic())
            return len(self._sessions)

    def reset(self) -> None:
        with self._mgr_lock:
            self._sessions.clear()
        self._create_limiter.reset()


_device_sessions = _DeviceSessionManager()


def _extract_device_id(request: Request | None) -> str | None:
    if request is None:
        return None
    raw = (request.headers.get("x-device-id") or "").strip()
    if raw and _DEVICE_ID_RE.match(raw):
        return raw
    return None


def _get_session_context(
    request: Request | None, *, create: bool = True
) -> tuple[LibraryReplayEngine, threading.RLock, ToolRegistry]:
    did = _extract_device_id(request)
    if not create:
        return _device_sessions.resolve_existing(did)
    ip = _extract_client_ip(request) if request is not None else ""
    return _device_sessions.resolve(did, client_ip=ip)


def _attach_replay_meta_locked(snap: dict[str, Any]) -> dict[str, Any]:
    out = dict(snap)
    pub_settings = _site_settings.get_public_payload()
    out["site_settings"] = pub_settings["settings"]
    out["settings_version"] = pub_settings["version"]
    return out
_user_feedback_store = UserFeedbackStore(REPO_ROOT / "data/evolution/user_feedback")
_site_settings = SiteSettingsStore(REPO_ROOT / "data/evolution/site_settings.json")
_recording_store = PresentationRecordingStore(REPO_ROOT / "data/evolution/recordings")
with _lock:
    _boot_visible = _site_settings.resolve_visible_models(_engine.available_models)
    if _boot_visible and _engine.active_model not in _boot_visible:
        _boot_pref = _site_settings.pick_preferred_visible_model(_engine.available_models)
        if _boot_pref and _boot_pref != _engine.active_model:
            _engine.switch_model(_boot_pref)
_feedback_rate_limiter = _FeedbackRateLimiter()
_fp_report_rate_limiter = _FeedbackRateLimiter(
    window_sec=FP_REPORT_RATE_WINDOW_SEC,
    max_per_window=FP_REPORT_MAX_PER_WINDOW,
    day_sec=FEEDBACK_DAY_WINDOW_SEC,
    max_per_day=FP_REPORT_MAX_PER_DAY,
    window_msg_template="误报驳回过于频繁：{win_min} 分钟内最多提交 {max_per_window} 次，请稍后再试",
    day_msg_template="今日误报驳回提交已达上限（{max_per_day} 次/24小时），请明日再试",
)
_our_login_rate_limiter = _FeedbackRateLimiter(
    window_sec=OUR_LOGIN_RATE_WINDOW_SEC,
    max_per_window=OUR_LOGIN_MAX_FAILS_PER_WINDOW,
    day_sec=FEEDBACK_DAY_WINDOW_SEC,
    max_per_day=OUR_LOGIN_MAX_FAILS_PER_DAY,
    window_msg_template="口令验证失败次数过多：{win_min} 分钟内最多尝试 {max_per_window} 次，请稍后再试",
    day_msg_template="今日口令验证失败已达上限（{max_per_day} 次/24小时），请明日再试",
)
_record_session_rate_limiter = _FeedbackRateLimiter(
    window_sec=600,
    max_per_window=10,
    day_sec=86400,
    max_per_day=30,
    window_msg_template="新建录制过于频繁：{win_min} 分钟内最多开启 {max_per_window} 次录制，请稍后再试",
    day_msg_template="今日新建录制次数已达上限（{max_per_day} 次/24小时），请明日再试",
)


def reset_all_rate_limiters() -> None:
    """Reset all in-memory rate and concurrency limiters (for test isolation)."""
    _feedback_rate_limiter.reset()
    _fp_report_rate_limiter.reset()
    _our_login_rate_limiter.reset()
    _record_session_rate_limiter.reset()
    _agent_concurrency_limiter.reset()
    for lim in _api_rate_limiters.values():
        lim.reset()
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
    {"id": "open", "label": "08:05 清晨开馆", "desc": "低预约率与东向采光推荐", "pos": _find_pos_near("08:05:00")},
    {"id": "a5_097", "label": "11:27 LC2-E-097 留物", "desc": "前排高清离开未暂离与连环抢座", "pos": _find_pos_near("11:27:00")},
    {"id": "lunch", "label": "12:13 午间暂离", "desc": "7名读者合法暂离零误报", "pos": _find_pos_near("12:13:00")},
    {"id": "pm_peak", "label": "14:45 下午高峰", "desc": "70+座在用，多条件找座与异常核验", "pos": _find_pos_near("14:45:00")},
    {"id": "eve_peak", "label": "20:00 晚间满座", "desc": "90.7%预约率与馆员空间问答", "pos": _find_pos_near("20:00:00")},
]

# Boot directly to afternoon busy peak (14:45); each device session starts here independently.
_DEFAULT_BOOT_POS = HIGHLIGHTS[3]["pos"]
_engine.jump_to(_DEFAULT_BOOT_POS)


class JumpRequest(BaseModel):
    pos: int = Field(..., ge=0)


class PlayRequest(BaseModel):
    restart_if_at_end: bool = True


class StepRequest(BaseModel):
    delta: int = Field(default=1, ge=-50, le=50)
    playback_epoch: int | None = Field(default=None, ge=0)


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
    internal_guidance: str | None = Field(default=None, max_length=MAX_GUIDANCE_LEN)


class EvolutionGuidanceRequest(BaseModel):
    guidance: str = Field(default="", max_length=MAX_GUIDANCE_LEN)


class EvolutionVisibilityRequest(BaseModel):
    hidden_from_readonly: StrictBool


class OurLoginRequest(BaseModel):
    token: str = Field(default="")

    @field_validator("token", mode="before")
    @classmethod
    def _validate_token(cls, v: Any) -> str:
        return _coerce_internal_token(v)


class SiteSettingsUpdateRequest(BaseModel):
    settings: dict[str, Any] = Field(..., min_length=1)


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
    content: str = Field(..., min_length=1, max_length=800)


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=6)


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
def get_meta(request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        return {
            "zone": "主馆二楼 C200-东区（E）",
            "date": "2026-10-29",
            "total_frames": eng.total_frames,
            "active_image_source": eng.active_image_source,
            "available_image_sources": eng.available_image_sources,
            "available_models": eng.available_models,
            "roi_config": eng.roi_config,
            "rule_thresholds": eng.serialize_rule_thresholds(eng.rule_config),
            "default_rule_thresholds": eng.serialize_rule_thresholds(eng.default_rule_config),
            "site_settings": _site_settings.get_public_values(),
            "settings_version": _site_settings.get_version(),
            "highlights": HIGHLIGHTS,
            "frames_index": [
                {"pos": idx, "frame_index": f["frame_index"], "timestamp": f["timestamp"]}
                for idx, f in enumerate(eng.frames)
            ],
        }


@app.get("/api/replay/state")
def get_replay_state(request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        return _attach_replay_meta_locked(eng.get_snapshot())


@app.post("/api/replay/play")
def start_device_playback(request: Request, req: PlayRequest | None = None) -> dict[str, Any]:
    restart = True if req is None else req.restart_if_at_end
    eng, lock, _ = _get_session_context(request)
    with lock:
        snap = eng.get_snapshot()
        if restart and snap["pos"] >= snap["total_frames"] - 1:
            snap = eng.jump_to(0)
        return _attach_replay_meta_locked(snap)


@app.post("/api/replay/pause")
def pause_device_playback(request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        return _attach_replay_meta_locked(eng.get_snapshot())


@app.post("/api/replay/jump")
def jump_replay(req: JumpRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        return _attach_replay_meta_locked(eng.jump_to(req.pos))


@app.post("/api/replay/step")
def step_replay(req: StepRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        return _attach_replay_meta_locked(eng.step(req.delta))


@app.post("/api/replay/model")
def switch_vision_model(req: ModelSwitchRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        try:
            return _attach_replay_meta_locked(eng.switch_model(req.model))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/replay/image-source")
def switch_vision_image_source(req: ImageSourceSwitchRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        try:
            snap = eng.switch_image_source(req.image_source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        visible = _site_settings.resolve_visible_models(eng.available_models)
        if visible and eng.active_model not in visible:
            preferred = _site_settings.pick_preferred_visible_model(eng.available_models)
            if preferred and preferred != eng.active_model:
                snap = eng.switch_model(preferred)
        return _attach_replay_meta_locked(snap)


@app.post("/api/replay/rules")
def update_replay_rules(req: RuleThresholdsRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        try:
            return _attach_replay_meta_locked(
                eng.update_rule_thresholds(
                    t1_min=req.t1_min,
                    t2_min=req.t2_min,
                    absence_min=req.absence_min,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/frames/{frame_index}.jpg")
def get_clean_frame(
    frame_index: int,
    request: Request,
    source: Literal["clean", "ai_restore"] | None = Query(default=None),
) -> FileResponse:
    if source is not None:
        eng, lock = _engine, _lock
    else:
        eng, lock, _ = _get_session_context(request, create=False)
    with lock:
        try:
            img_path = eng.get_frame_image_path(frame_index, image_source=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Frame image file not found")
    headers = {"Cache-Control": "no-store"} if source is None else {"Cache-Control": "private, max-age=3600"}
    return FileResponse(str(img_path), media_type="image/jpeg", headers=headers)


@app.get("/api/evidence/{frame_index}/{seat_id}.jpg")
def get_evidence_crop(
    frame_index: int,
    seat_id: str,
    request: Request,
    source: Literal["clean", "ai_restore"] | None = Query(default=None),
) -> Response:
    if source is not None:
        eng, lock = _engine, _lock
    else:
        eng, lock, _ = _get_session_context(request, create=False)
    with lock:
        try:
            jpg_bytes = eng.crop_seat_evidence_jpg(frame_index, seat_id, image_source=source)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail="Evidence image not found") from exc
    headers = {"Cache-Control": "no-store"} if source is None else {"Cache-Control": "private, max-age=3600"}
    return Response(content=jpg_bytes, media_type="image/jpeg", headers=headers)


@app.get("/api/seats/{seat_id}")
def get_seat_detail(
    seat_id: str,
    request: Request,
    window_min: int = Query(default=180, ge=10, le=840),
) -> dict[str, Any]:
    _, lock, reg = _get_session_context(request)
    with lock:
        try:
            return reg.execute(
                "librarian",
                "get_seat_detail_and_history",
                {"seat_id": seat_id, "window_min": window_min},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/review")
def review_ticket(ticket_id: str, req: TicketReviewRequest, request: Request) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    trust_level: TrustLevel = (
        _resolve_trust_level(req.internal_token, request=request)
        if req.decision == "FALSE_POSITIVE"
        else "EXTERNAL"
    )
    client_ip = _extract_client_ip(request)
    fp_hit_ts: float | None = None
    if req.decision == "FALSE_POSITIVE" and trust_level == "EXTERNAL":
        fp_hit_ts = _fp_report_rate_limiter.check_and_record(client_ip)
        with lock:
            fp_store = eng.feedback_store
        if fp_store is not None and fp_store.count_summary()["pending"] >= FEEDBACK_MAX_PENDING_QUEUE:
            _fp_report_rate_limiter.unrecord(client_ip, fp_hit_ts)
            raise HTTPException(
                status_code=429,
                detail="当前待排查误报工单队列已满，请等待管理员完成本轮处理后再提交",
            )
    try:
        decoded_attachments = (
            _decode_attachment_payloads(req.attachments)
            if req.decision == "FALSE_POSITIVE" and req.attachments
            else None
        )
    except HTTPException:
        if fp_hit_ts is not None:
            _fp_report_rate_limiter.unrecord(client_ip, fp_hit_ts)
        raise
    with lock:
        try:
            tk = eng.review_ticket(
                ticket_id,
                req.decision,
                req.note,
                expected_episode_id=req.episode_id,
                attachments=decoded_attachments,
                trust_level=trust_level,
            )
        except KeyError as exc:
            if fp_hit_ts is not None:
                _fp_report_rate_limiter.unrecord(client_ip, fp_hit_ts)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            if fp_hit_ts is not None:
                _fp_report_rate_limiter.unrecord(client_ip, fp_hit_ts)
            msg = str(exc)
            status_code = 409 if ("already closed" in msg or "episode mismatch" in msg) else 400
            raise HTTPException(status_code=status_code, detail=msg) from exc
        resp: dict[str, Any] = {
            "ticket": tk.to_dict(),
            "snapshot": _attach_replay_meta_locked(eng.get_snapshot()),
        }
        if req.decision == "FALSE_POSITIVE":
            resp["trust_level"] = trust_level
        return resp


@app.post("/api/tickets/{ticket_id}/revoke")
def revoke_ticket_review(
    ticket_id: str,
    request: Request,
    req: TicketRevokeRequest | None = None,
) -> dict[str, Any]:
    eng, lock, _ = _get_session_context(request)
    with lock:
        try:
            tk, deleted_reports = eng.revoke_ticket_review(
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
            "snapshot": _attach_replay_meta_locked(eng.get_snapshot()),
        }


@app.get("/api/our/auth/status")
def our_auth_status(request: Request) -> JSONResponse:
    configured = bool(_get_configured_owner_token())
    authenticated = (
        _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
        if configured
        else False
    )
    return JSONResponse(
        {"authenticated": authenticated, "configured": configured},
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/our/auth/login")
def our_auth_login(req: OurLoginRequest, request: Request) -> JSONResponse:
    expected = _get_configured_owner_token()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="服务端尚未配置操作口令，当前仅支持只读浏览",
        )
    client_ip = _extract_client_ip(request)
    hit_ts = _our_login_rate_limiter.check_and_record(client_ip)
    if not _is_valid_owner_token(req.token):
        raise HTTPException(status_code=401, detail="操作口令不正确，请核对后重试")
    _our_login_rate_limiter.unrecord(client_ip, hit_ts)
    resp = JSONResponse({"authenticated": True}, headers={"Cache-Control": "no-store"})
    resp.set_cookie(
        key=OUR_SESSION_COOKIE_NAME,
        value=_issue_our_session_cookie(expected),
        max_age=OUR_SESSION_MAX_AGE_SEC,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return resp


@app.post("/api/our/auth/logout")
def our_auth_logout(request: Request) -> JSONResponse:
    resp = JSONResponse({"authenticated": False}, headers={"Cache-Control": "no-store"})
    resp.delete_cookie(
        key=OUR_SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
    )
    return resp


@app.post("/api/tour/internal-skip-verify")
def verify_tour_internal_skip(req: OurLoginRequest, request: Request) -> JSONResponse:
    """Verify whether the caller is internal staff allowed to skip onboarding tour at any step.

    Accepts either an already-authenticated /our owner session cookie OR a valid
    EVOLUTION_INTERNAL_TOKEN / EVOLUTION_OWNER_TOKEN (rate-limited per IP, never minting an owner cookie).
    """
    if _is_owner_request_authenticated(request, enforce_header_rate_limit=True):
        return JSONResponse(
            {"internal": True, "method": "session"},
            headers={"Cache-Control": "no-store"},
        )
    configured = bool(_get_configured_internal_token() or _get_configured_owner_token())
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="服务端尚未配置内部口令",
        )
    client_ip = _extract_client_ip(request)
    hit_ts = _our_login_rate_limiter.check_and_record(client_ip)
    if not _is_valid_internal_token(req.token):
        raise HTTPException(status_code=401, detail="内部口令不正确，请核对后重试")
    _our_login_rate_limiter.unrecord(client_ip, hit_ts)
    return JSONResponse(
        {"internal": True, "method": "token"},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/settings/public")
def get_public_site_settings() -> JSONResponse:
    return JSONResponse(
        _site_settings.get_public_payload(),
        headers={"Cache-Control": "no-store"},
    )


def _enrich_admin_settings_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    with _lock:
        union_models: list[str] = []
        seen: set[str] = set()
        for src_models in _engine._vision_sources.values():
            for m in src_models.keys():
                if m not in seen:
                    seen.add(m)
                    union_models.append(m)
    out["available_models"] = union_models
    return out


@app.get("/api/settings/admin")
def get_admin_site_settings(request: Request) -> JSONResponse:
    _require_owner_auth(request)
    return JSONResponse(
        _enrich_admin_settings_payload(_site_settings.get_admin_payload()),
        headers={"Cache-Control": "no-store"},
    )


@app.put("/api/settings/admin")
def update_admin_site_settings(
    req: SiteSettingsUpdateRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    try:
        updated = _site_settings.update(req.settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        _enrich_admin_settings_payload(updated),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/settings/admin/reset")
def reset_admin_site_settings(request: Request) -> JSONResponse:
    _require_owner_auth(request)
    return JSONResponse(
        _enrich_admin_settings_payload(_site_settings.reset_defaults()),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/evolution/false-positives")
def list_false_positive_reports(
    request: Request,
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED", "ALL"] = Query(default="PENDING"),
    view: Literal["default", "readonly"] = Query(default="default"),
) -> JSONResponse:
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    effective_owner = is_owner and view != "readonly"
    with _lock:
        store = _engine.feedback_store
    if store is None:
        return JSONResponse(
            {"status_filter": status, "count": 0, "reports": []},
            headers={"Cache-Control": "no-store"},
        )
    reports = store.list_reports(status=status, include_hidden=effective_owner)
    if not effective_owner:
        sanitized_reports: list[dict[str, Any]] = []
        for rep in reports:
            copy_rep = dict(rep)
            copy_rep["internal_guidance"] = ""
            copy_rep["internal_guidance_updated_at"] = None
            copy_rep["hidden_from_readonly"] = False
            copy_rep["hidden_from_readonly_updated_at"] = None
            sanitized_reports.append(copy_rep)
        reports = sanitized_reports
    return JSONResponse(
        {"status_filter": status, "count": len(reports), "reports": reports},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/evolution/false-positives/{report_id}/evidence.jpg")
def get_false_positive_evidence_image(
    report_id: str,
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> Response:
    effective_owner = (
        _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
        and view != "readonly"
    )
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    report = store.get_report(report_id)
    if report is None or (report.get("hidden_from_readonly") and not effective_owner):
        raise HTTPException(status_code=404, detail="Evidence image not found")
    try:
        report, jpg_bytes = store.read_report_and_evidence(report_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Evidence image not found") from exc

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
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-store",
        },
    )


@app.get("/api/evolution/false-positives/{report_id}/attachments/{attachment_index}")
def get_false_positive_attachment(
    report_id: str,
    attachment_index: int,
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> Response:
    effective_owner = (
        _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
        and view != "readonly"
    )
    if attachment_index < 1 or attachment_index > MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=404, detail="Attachment not found")
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    report = store.get_report(report_id)
    if report is None or (report.get("hidden_from_readonly") and not effective_owner):
        raise HTTPException(status_code=404, detail="Attachment not found")
    try:
        _, raw, mime = store.read_attachment(report_id, attachment_index)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    return Response(
        content=raw,
        media_type=mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-store",
        },
    )


@app.post("/api/evolution/false-positives/{report_id}/resolve")
def resolve_false_positive_report(
    report_id: str, req: EvolutionResolveRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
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
            internal_guidance=req.internal_guidance,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EvolutionStateConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"report": updated}, headers={"Cache-Control": "no-store"})


@app.put("/api/evolution/false-positives/{report_id}/guidance")
def update_false_positive_guidance(
    report_id: str, req: EvolutionGuidanceRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    try:
        updated = store.update_internal_guidance(report_id, req.guidance)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EvolutionStateConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"report": updated}, headers={"Cache-Control": "no-store"})


@app.put("/api/evolution/false-positives/{report_id}/visibility")
def update_false_positive_visibility(
    report_id: str, req: EvolutionVisibilityRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    with _lock:
        store = _engine.feedback_store
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not configured")
    try:
        updated = store.update_readonly_visibility(report_id, req.hidden_from_readonly)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"report": updated}, headers={"Cache-Control": "no-store"})


@app.post("/api/evolution/feedback")
def create_user_feedback(req: UserFeedbackCreateRequest, request: Request) -> dict[str, Any]:
    trust_level = _resolve_trust_level(req.internal_token, request=request)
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
    try:
        decoded_attachments = _decode_attachment_payloads(req.attachments) if req.attachments else None
    except HTTPException:
        if hit_ts is not None:
            _feedback_rate_limiter.unrecord(client_ip, hit_ts)
        raise
    eng, lock, _ = _get_session_context(request, create=False)
    with lock:
        context = {
            "zone": "主馆二楼 C200-东区（E）",
            "page_route": req.page_route.strip()[:120],
            "active_view": req.active_view.strip()[:60],
            "viewport": req.viewport.strip()[:40],
            "active_image_source": eng.active_image_source,
            "active_model": eng.active_model,
            "rule_thresholds": eng.serialize_rule_thresholds(eng.rule_config),
            "replay_timestamp": eng.current_frame["timestamp"],
            "frame_index": int(eng.current_frame["frame_index"]),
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
    request: Request,
    status: Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED", "ALL"] = Query(default="PENDING"),
    category: Literal["BUG", "FEATURE", "UX", "ALL"] = Query(default="ALL"),
    view: Literal["default", "readonly"] = Query(default="default"),
) -> JSONResponse:
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    effective_owner = is_owner and view != "readonly"
    items = _user_feedback_store.list_feedback(
        status=status, category=category, include_hidden=effective_owner
    )
    if not effective_owner:
        sanitized: list[dict[str, Any]] = []
        for it in items:
            copy_it = dict(it)
            if copy_it.get("contact"):
                copy_it["contact"] = ""
                copy_it["contact_redacted"] = True
            copy_it["internal_guidance"] = ""
            copy_it["internal_guidance_updated_at"] = None
            copy_it["hidden_from_readonly"] = False
            copy_it["hidden_from_readonly_updated_at"] = None
            sanitized.append(copy_it)
        items = sanitized
    return JSONResponse(
        {
            "status_filter": status,
            "category_filter": category,
            "count": len(items),
            "items": items,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/evolution/feedback/{feedback_id}/attachments/{attachment_index}")
def get_user_feedback_attachment(
    feedback_id: str,
    attachment_index: int,
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> Response:
    effective_owner = (
        _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
        and view != "readonly"
    )
    if attachment_index < 1 or attachment_index > MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=404, detail="Attachment not found")
    rec = _user_feedback_store.get_feedback(feedback_id)
    if rec is None or (rec.get("hidden_from_readonly") and not effective_owner):
        raise HTTPException(status_code=404, detail="Attachment not found")
    try:
        _, raw, mime = _user_feedback_store.read_attachment(feedback_id, attachment_index)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    return Response(
        content=raw,
        media_type=mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-store",
        },
    )


@app.post("/api/evolution/feedback/{feedback_id}/resolve")
def resolve_user_feedback(
    feedback_id: str, req: EvolutionResolveRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    try:
        updated = _user_feedback_store.update_evolution_status(
            feedback_id,
            req.status,
            resolution=req.resolution,
            report_file=req.report_file,
            internal_guidance=req.internal_guidance,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EvolutionStateConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"feedback": updated}, headers={"Cache-Control": "no-store"})


@app.put("/api/evolution/feedback/{feedback_id}/guidance")
def update_user_feedback_guidance(
    feedback_id: str, req: EvolutionGuidanceRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    try:
        updated = _user_feedback_store.update_internal_guidance(feedback_id, req.guidance)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EvolutionStateConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"feedback": updated}, headers={"Cache-Control": "no-store"})


@app.put("/api/evolution/feedback/{feedback_id}/visibility")
def update_user_feedback_visibility(
    feedback_id: str, req: EvolutionVisibilityRequest, request: Request
) -> JSONResponse:
    _require_owner_auth(request)
    try:
        updated = _user_feedback_store.update_readonly_visibility(
            feedback_id, req.hidden_from_readonly
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"feedback": updated}, headers={"Cache-Control": "no-store"})


@app.get("/api/evolution/summary")
def get_evolution_summary(
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> JSONResponse:
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    effective_owner = is_owner and view != "readonly"
    with _lock:
        fp_store = _engine.feedback_store
        fb_store = _user_feedback_store
    fp_counts = (
        dict(fp_store.count_summary(include_hidden=effective_owner))
        if fp_store
        else {
            "pending": 0,
            "total": 0,
            "hidden": 0,
            "by_status": {s: 0 for s in VALID_EVOLUTION_STATUSES},
            "with_guidance": 0,
        }
    )
    fb_counts_raw = fb_store.count_summary(include_hidden=effective_owner)
    fb_counts = dict(fb_counts_raw)
    if not effective_owner:
        fp_counts["with_guidance"] = 0
        fp_counts["hidden"] = 0
        fb_counts["with_guidance"] = 0
        fb_counts["hidden"] = 0
        raw_cats = fb_counts.get("by_category")
        if isinstance(raw_cats, dict):
            fb_counts["by_category"] = {
                cat: {**cobj, "with_guidance": 0, "hidden": 0} if isinstance(cobj, dict) else cobj
                for cat, cobj in raw_cats.items()
            }
    total_with_guidance = (
        fp_counts["with_guidance"] + fb_counts["with_guidance"] if effective_owner else 0
    )
    total_hidden = (
        fp_counts.get("hidden", 0) + fb_counts.get("hidden", 0) if effective_owner else 0
    )
    return JSONResponse(
        {
            "false_positives": fp_counts,
            "user_feedback": fb_counts,
            "total_pending": fp_counts["pending"] + fb_counts["pending"],
            "total_needs_human": (
                fp_counts["by_status"]["NEEDS_HUMAN"] + fb_counts["by_status"]["NEEDS_HUMAN"]
            ),
            "total_resolved": (
                fp_counts["by_status"]["RESOLVED"] + fb_counts["by_status"]["RESOLVED"]
            ),
            "total_with_guidance": total_with_guidance,
            "total_hidden": total_hidden,
        },
        headers={"Cache-Control": "no-store"},
    )


class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing concurrency-slot release even on early/mid-stream disconnect."""

    def __init__(self, content: Any, *, on_close: Any, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


@app.post("/api/agent/{role}/chat/stream")
def stream_agent_chat(
    role: Literal["reader", "librarian"], req: AgentChatRequest, request: Request
) -> StreamingResponse:
    agent_role: AgentRole = role
    client_ip = _extract_client_ip(request)
    per_key_cap = 4 if _has_valid_owner_cookie_in_scope(request.scope) else None
    try:
        _agent_concurrency_limiter.acquire(client_ip, per_key_override=per_key_cap)
    except ConcurrencyLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=exc.detail,
            headers={"Retry-After": str(exc.retry_after), "Cache-Control": "no-store"},
        ) from exc

    release_lock = threading.Lock()
    released = False
    cancel_event = threading.Event()
    gen_holder: list[Any] = []

    def release_once() -> None:
        nonlocal released
        cancel_event.set()
        with release_lock:
            if released:
                return
            released = True
        _agent_concurrency_limiter.release(client_ip)
        if gen_holder:
            try:
                gen_holder[0].close()
            except (ValueError, RuntimeError):
                # Generator is currently unwinding in threadpool and will exit via cancel_event
                pass

    try:
        eng, lock, sess_registry = _get_session_context(request)
        with lock:
            current_time_iso = eng.current_time.isoformat()

        history_dicts = [{"role": m.role, "content": m.content} for m in req.history]

        def event_gen():
            try:
                for evt in _orchestrator.stream_chat(
                    role=agent_role,
                    user_message=req.message,
                    current_time_iso=current_time_iso,
                    history=history_dicts,
                    cancel_event=cancel_event,
                    registry=sess_registry,
                ):
                    if cancel_event.is_set():
                        break
                    payload = json.dumps(evt, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
            finally:
                release_once()

        gen = event_gen()
        gen_holder.append(gen)
        return _GuardedStreamingResponse(
            gen,
            on_close=release_once,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception:
        release_once()
        raise


@app.get("/robots.txt", include_in_schema=False)
def robots_txt() -> PlainTextResponse:
    return PlainTextResponse(ROBOTS_TXT_CONTENT, media_type="text/plain; charset=utf-8")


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


_report_detail_concurrency_limiter = ConcurrencyLimiter(max_per_key=2, max_global=6)
_report_html_cache_lock = threading.Lock()
_report_html_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_REPORT_HTML_CACHE_MAX_ITEMS = 4


def _collect_hidden_evolution_ids() -> set[str]:
    hidden: set[str] = set()
    with _lock:
        fp_store = _engine.feedback_store
    if fp_store is not None:
        for rep in fp_store.list_reports(status="ALL", include_hidden=True):
            if rep.get("hidden_from_readonly") and rep.get("report_id"):
                hidden.add(str(rep["report_id"]))
    for fb in _user_feedback_store.list_feedback(status="ALL", include_hidden=True):
        if fb.get("hidden_from_readonly") and fb.get("feedback_id"):
            hidden.add(str(fb["feedback_id"]))
    return hidden


@app.get("/api/evolution/reports")
def list_evolution_reports_api(
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> JSONResponse:
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    effective_owner = is_owner and view != "readonly"
    linked_counts: dict[str, int] = {}
    with _lock:
        fp_store = _engine.feedback_store
    if fp_store is not None:
        for rep in fp_store.list_reports(status="ALL", include_hidden=effective_owner):
            rf = rep.get("evolution_report_file")
            if isinstance(rf, str):
                rf = rf.strip()
                if rf:
                    linked_counts[rf] = linked_counts.get(rf, 0) + 1
    for fb in _user_feedback_store.list_feedback(status="ALL", include_hidden=effective_owner):
        rf = fb.get("evolution_report_file")
        if isinstance(rf, str):
            rf = rf.strip()
            if rf:
                linked_counts[rf] = linked_counts.get(rf, 0) + 1
    reports = list_evolution_reports(EVOLUTION_REPORTS_DIR, linked_counts=linked_counts)
    return JSONResponse(
        {"count": len(reports), "reports": reports},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/our", include_in_schema=False)
@app.get("/our/", include_in_schema=False)
def our_internal_page() -> FileResponse:
    our_path = WEB_DIR / "our.html"
    if not our_path.exists():
        raise HTTPException(status_code=404, detail="Internal workbench frontend not found")
    return FileResponse(
        str(our_path),
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/evolution", include_in_schema=False)
@app.get("/evolution/", include_in_schema=False)
def evolution_reports_index_page() -> FileResponse:
    evo_path = WEB_DIR / "evolution.html"
    if not evo_path.exists():
        raise HTTPException(status_code=404, detail="Evolution reports index frontend not found")
    return FileResponse(
        str(evo_path),
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/evolution/{filename}", include_in_schema=False)
def evolution_report_detail_page(
    filename: str,
    request: Request,
    view: Literal["default", "readonly"] = Query(default="default"),
) -> Response:
    client_ip = _extract_client_ip(request)
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    effective_owner = is_owner and view != "readonly"
    resolved = resolve_report_path(EVOLUTION_REPORTS_DIR, filename)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Evolution report not found")

    try:
        st = resolved.stat()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Evolution report not found") from exc

    hidden_ids = set() if effective_owner else _collect_hidden_evolution_ids()
    hidden_sig = (
        hashlib.sha256("|".join(sorted(hidden_ids)).encode("utf-8")).hexdigest()[:16]
        if hidden_ids
        else ""
    )
    readonly_nav = view == "readonly"
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size, effective_owner, readonly_nav, hidden_sig)

    with _report_html_cache_lock:
        cached = _report_html_cache.get(cache_key)
        if cached is not None:
            _report_html_cache.move_to_end(cache_key)
            return Response(
                content=cached,
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-store"},
            )

    try:
        with _report_detail_concurrency_limiter.slot(client_ip):
            try:
                raw_html = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise HTTPException(status_code=404, detail="Evolution report not found") from exc
            rendered_bytes = prepare_online_report_html(
                raw_html,
                resolved.name,
                redact_internal=not effective_owner,
                hidden_ids=hidden_ids,
                readonly_view=readonly_nav,
            ).encode("utf-8")
    except ConcurrencyLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="当前同时打开的自进化报告过多，请稍候片刻重试",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc

    with _report_html_cache_lock:
        _report_html_cache[cache_key] = rendered_bytes
        _report_html_cache.move_to_end(cache_key)
        while len(_report_html_cache) > _REPORT_HTML_CACHE_MAX_ITEMS:
            _report_html_cache.popitem(last=False)

    return Response(
        content=rendered_bytes,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/setting", include_in_schema=False)
@app.get("/setting/", include_in_schema=False)
def site_settings_page() -> FileResponse:
    setting_path = WEB_DIR / "setting.html"
    if not setting_path.exists():
        raise HTTPException(status_code=404, detail="Global settings frontend not found")
    return FileResponse(
        str(setting_path),
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/presentation", include_in_schema=False)
@app.get("/presentation/", include_in_schema=False)
def presentation_deck_page() -> FileResponse:
    pres_path = WEB_DIR / "presentation.html"
    if not pres_path.exists():
        raise HTTPException(status_code=404, detail="Presentation frontend not found")
    pub = _site_settings.get_public_values()
    master_on = bool(pub.get("show_presentation_timer_recorder", True))
    cam_pol = "camera=(self)" if (master_on and pub.get("enable_presentation_camera_recording", True)) else "camera=()"
    mic_pol = "microphone=(self)" if (master_on and pub.get("enable_presentation_audio_recording", True)) else "microphone=()"
    disp_pol = "display-capture=(self)" if (master_on and pub.get("enable_presentation_screen_recording", True)) else "display-capture=()"
    return FileResponse(
        str(pres_path),
        media_type="text/html",
        headers={
            "Cache-Control": "no-store",
            "Permissions-Policy": f"{cam_pol}, {mic_pol}, {disp_pol}, geolocation=(), payment=(), usb=()",
        },
    )


@app.get("/record", include_in_schema=False)
@app.get("/record/", include_in_schema=False)
def record_library_page() -> FileResponse:
    rec_path = WEB_DIR / "record.html"
    if not rec_path.exists():
        raise HTTPException(status_code=404, detail="Record library frontend not found")
    return FileResponse(
        str(rec_path),
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


class RecordSessionCreateRequest(BaseModel):
    mime_type: str = Field(default="video/webm", max_length=120)
    camera_mime_type: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=MAX_TITLE_LEN)
    has_audio: bool = Field(default=True)
    has_camera: bool = Field(default=False)


class RecordSessionFinishRequest(BaseModel):
    duration_sec: float = Field(default=0.0, ge=0.0, le=float(MAX_RECORDING_DURATION_SEC))
    ended_reason: Literal["manual", "auto_10min", "track_ended"] = Field(default="manual")
    has_audio: bool | None = Field(default=None)
    title: str | None = Field(default=None, max_length=MAX_TITLE_LEN)
    slide_events: list[dict[str, Any]] = Field(default_factory=list, max_length=240)


class RecordRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=MAX_TITLE_LEN)


@app.get("/api/records")
def list_presentation_recordings(request: Request) -> JSONResponse:
    can_manage = _is_owner_request_authenticated(request, enforce_header_rate_limit=True)
    pub_settings = _site_settings.get_public_values()
    payload = _recording_store.list_recordings()
    payload["can_manage"] = can_manage
    payload["recording_enabled"] = bool(pub_settings.get("show_presentation_timer_recorder", True))
    payload["screen_recording_enabled"] = bool(
        pub_settings.get("enable_presentation_screen_recording", True)
    )
    payload["audio_recording_enabled"] = bool(
        pub_settings.get("enable_presentation_audio_recording", True)
    )
    payload["camera_recording_enabled"] = bool(
        pub_settings.get("enable_presentation_camera_recording", True)
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.post("/api/records/sessions")
def create_recording_session(
    req: RecordSessionCreateRequest, request: Request
) -> JSONResponse:
    pub_settings = _site_settings.get_public_values()
    if not pub_settings.get("show_presentation_timer_recorder", True):
        raise HTTPException(
            status_code=403,
            detail="答辩计时与录屏功能已在 /setting 中关闭，无法新建录制会话",
        )
    allow_screen = bool(pub_settings.get("enable_presentation_screen_recording", True))
    allow_audio = bool(pub_settings.get("enable_presentation_audio_recording", True))
    allow_camera = bool(pub_settings.get("enable_presentation_camera_recording", True))
    if not (allow_screen or allow_audio or allow_camera):
        raise HTTPException(
            status_code=403,
            detail="屏幕、声音与摄像头录制均已在 /setting 中关闭，当前仅支持纯计时模式",
        )
    effective_has_camera = bool(req.has_camera and allow_camera and allow_screen)
    effective_has_audio = bool(req.has_audio and allow_audio)
    client_ip = _extract_client_ip(request)
    is_owner = _is_owner_request_authenticated(request, enforce_header_rate_limit=False)
    hit_ts = _record_session_rate_limiter.check_and_record(
        client_ip, multiplier=4 if is_owner else 1
    )
    try:
        sess = _recording_store.create_session(
            mime_type=req.mime_type,
            camera_mime_type=req.camera_mime_type if effective_has_camera else None,
            title=req.title,
            has_audio=effective_has_audio,
            has_camera=effective_has_camera,
            client_ip=client_ip,
        )
    except RecordingQuotaError as exc:
        _record_session_rate_limiter.unrecord(client_ip, hit_ts)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        _record_session_rate_limiter.unrecord(client_ip, hit_ts)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(sess, headers={"Cache-Control": "no-store"})


@app.post("/api/records/sessions/{record_id}/chunk")
async def upload_recording_chunk(
    record_id: str,
    request: Request,
    index: int = Query(..., ge=0),
    track: Literal["screen", "camera"] = Query(default="screen"),
) -> JSONResponse:
    upload_token = (request.headers.get("x-record-upload-token") or "").strip()
    # Validate session & upload token + Content-Length BEFORE buffering chunk body in RAM
    try:
        _recording_store.verify_session_token(record_id, upload_token)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RecordingAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_cl = (request.headers.get("content-length") or "").strip()
    if raw_cl:
        try:
            if int(raw_cl) > MAX_CHUNK_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"单个分片不能超过 {MAX_CHUNK_BYTES // (1024 * 1024)} MiB",
                )
        except ValueError:
            pass

    raw = await request.body()
    try:
        res = await asyncio.to_thread(
            _recording_store.append_chunk,
            record_id,
            upload_token=upload_token,
            chunk_index=index,
            data=raw,
            track=track,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RecordingAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RecordingQuotaError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(res, headers={"Cache-Control": "no-store"})


@app.post("/api/records/sessions/{record_id}/finish")
def finish_recording_session(
    record_id: str,
    req: RecordSessionFinishRequest,
    request: Request,
) -> JSONResponse:
    upload_token = (request.headers.get("x-record-upload-token") or "").strip()
    try:
        rec = _recording_store.finish_session(
            record_id,
            upload_token=upload_token,
            duration_sec=req.duration_sec,
            ended_reason=req.ended_reason,
            has_audio=req.has_audio,
            title=req.title,
            slide_events=req.slide_events,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RecordingAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RecordingQuotaError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"recording": rec}, headers={"Cache-Control": "no-store"})


@app.delete("/api/records/sessions/{record_id}")
def abort_recording_session(record_id: str, request: Request) -> JSONResponse:
    upload_token = (request.headers.get("x-record-upload-token") or "").strip()
    try:
        _recording_store.abort_session(record_id, upload_token=upload_token)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RecordingAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"aborted": True}, headers={"Cache-Control": "no-store"})


@app.get("/api/records/{record_id}/video")
def stream_presentation_recording(
    record_id: str,
    download: int = Query(default=0),
    track: Literal["screen", "camera"] = Query(default="screen"),
) -> FileResponse:
    try:
        meta, vid_path = _recording_store.get_recording_video(record_id, track=track)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc
    ext = (meta.get("camera_ext") or meta["ext"]) if track == "camera" else meta["ext"]
    mime = (
        (meta.get("camera_mime_type") or meta["mime_type"])
        if track == "camera"
        else meta["mime_type"]
    )
    suffix = "_cam" if track == "camera" else ""
    disp = (
        f'attachment; filename="{meta["record_id"]}{suffix}{ext}"'
        if download == 1
        else "inline"
    )
    return FileResponse(
        str(vid_path),
        media_type=mime,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": disp,
        },
    )


@app.patch("/api/records/{record_id}")
def rename_presentation_recording(
    record_id: str,
    req: RecordRenameRequest,
    request: Request,
) -> JSONResponse:
    _require_owner_auth(request)
    try:
        rec = _recording_store.rename_recording(record_id, req.title)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"recording": rec}, headers={"Cache-Control": "no-store"})


@app.delete("/api/records/{record_id}")
def delete_presentation_recording(record_id: str, request: Request) -> JSONResponse:
    _require_owner_auth(request)
    try:
        _recording_store.delete_recording(record_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc
    return JSONResponse({"deleted": True, "record_id": record_id}, headers={"Cache-Control": "no-store"})


@app.get("/media/ai_seat_flow_short.mp4", include_in_schema=False)
def real_env_demo_video() -> FileResponse:
    """Serve the real-environment assumption demo clip with range support.

    Registered before the catch-all StaticFiles mount so the browser never gets a
    304 on a conditional range request (which stalls HTML5 <video> playback).
    ``no-store`` is deliberate: this route also ignores ``If-None-Match``, so a
    browser-revalidated 304 can never reach the media element.
    """
    video_path = WEB_DIR / "media" / "ai_seat_flow_short.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Demo video not found")
    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        headers={"Cache-Control": "no-store"},
    )


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
