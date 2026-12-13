from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from typing import Iterator
from urllib.parse import urlparse

DEFAULT_RATE_LIMITER_MAX_KEYS = 4096

ROBOTS_TXT_CONTENT = (
    "User-agent: GPTBot\n"
    "Disallow: /\n\n"
    "User-agent: ChatGPT-User\n"
    "Disallow: /\n\n"
    "User-agent: OAI-SearchBot\n"
    "Disallow: /\n\n"
    "User-agent: ClaudeBot\n"
    "Disallow: /\n\n"
    "User-agent: Claude-Web\n"
    "Disallow: /\n\n"
    "User-agent: anthropic-ai\n"
    "Disallow: /\n\n"
    "User-agent: CCBot\n"
    "Disallow: /\n\n"
    "User-agent: Bytespider\n"
    "Disallow: /\n\n"
    "User-agent: Google-Extended\n"
    "Disallow: /\n\n"
    "User-agent: Applebot-Extended\n"
    "Disallow: /\n\n"
    "User-agent: Meta-ExternalAgent\n"
    "Disallow: /\n\n"
    "User-agent: PerplexityBot\n"
    "Disallow: /\n\n"
    "User-agent: Amazonbot\n"
    "Disallow: /\n\n"
    "User-agent: Diffbot\n"
    "Disallow: /\n\n"
    "User-agent: Scrapy\n"
    "Disallow: /\n\n"
    "User-agent: HTTrack\n"
    "Disallow: /\n\n"
    "User-agent: *\n"
    "Disallow: /\n"
)

STRICT_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

# Intentionally omits Strict-Transport-Security and Cross-Origin-Opener-Policy so
# campus LAN plain-HTTP deployments never trigger HTTPS lockouts or console warnings.
BASE_SECURITY_HEADERS: dict[str, str] = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    "X-Robots-Tag": "noindex, nofollow, noarchive, noimageindex",
    "Content-Security-Policy": STRICT_CSP_HEADER,
}


class RateLimitExceeded(Exception):
    """Raised when a per-client sliding-window quota is exceeded."""

    def __init__(self, detail: str, retry_after: int) -> None:
        super().__init__(detail)
        self.detail = detail
        self.retry_after = max(1, int(retry_after))


class ConcurrencyLimitExceeded(Exception):
    """Raised when per-client or global concurrent slot quota is exceeded."""

    def __init__(self, detail: str, retry_after: int = 5) -> None:
        super().__init__(detail)
        self.detail = detail
        self.retry_after = max(1, int(retry_after))


class SlidingWindowRateLimiter:
    """Thread-safe, O(1)-eviction, memory-bounded dual-window per-key rate limiter."""

    def __init__(
        self,
        *,
        window_sec: int,
        max_per_window: int,
        day_sec: int = 86400,
        max_per_day: int,
        max_keys: int = DEFAULT_RATE_LIMITER_MAX_KEYS,
        window_msg_template: str = "请求过于频繁，请稍后再试",
        day_msg_template: str = "今日请求次数已达上限，请明日再试",
    ) -> None:
        if window_sec <= 0 or day_sec <= 0:
            raise ValueError("window_sec and day_sec must be positive")
        if max_per_window <= 0 or max_per_day <= 0:
            raise ValueError("rate limits must be positive")
        self._window_sec = int(window_sec)
        self._max_per_window = int(max_per_window)
        self._day_sec = max(int(day_sec), int(window_sec))
        self._max_per_day = max(int(max_per_day), int(max_per_window))
        self._max_keys = max(1, int(max_keys))
        self._window_msg_template = window_msg_template
        self._day_msg_template = day_msg_template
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

    def check_and_record(
        self,
        client_key: str,
        now_ts: float | None = None,
        *,
        multiplier: int = 1,
    ) -> float:
        now = time.monotonic() if now_ts is None else now_ts
        mult = max(1, int(multiplier))
        eff_win_max = self._max_per_window * mult
        eff_day_max = self._max_per_day * mult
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
                recent_count = 0
                oldest_recent = now
                for ts in reversed(q):
                    if ts > win_cutoff:
                        recent_count += 1
                        oldest_recent = ts
                    else:
                        break
                if recent_count >= eff_win_max:
                    retry_after = max(1, math.ceil((oldest_recent + self._window_sec) - now))
                    win_min = max(1, round(self._window_sec / 60))
                    raise RateLimitExceeded(
                        self._window_msg_template.format(
                            win_min=win_min,
                            win_sec=self._window_sec,
                            max_per_window=eff_win_max,
                        ),
                        retry_after=retry_after,
                    )
                if len(q) >= eff_day_max:
                    retry_after = max(1, math.ceil((q[0] + self._day_sec) - now))
                    raise RateLimitExceeded(
                        self._day_msg_template.format(max_per_day=eff_day_max),
                        retry_after=retry_after,
                    )
                q.append(now)
                self._hits.move_to_end(client_key)
                return now

            while len(self._hits) >= self._max_keys:
                self._hits.popitem(last=False)
            self._hits[client_key] = deque([now])
            return now


class ConcurrencyLimiter:
    """Thread-safe per-key and global concurrency slot guard (for streaming / heavy routes)."""

    def __init__(
        self,
        *,
        max_per_key: int = 2,
        max_global: int = 8,
        per_key_msg: str = "当前并发对话过多，请等待上一条回复完成后再试",
        global_msg: str = "智能体服务当前繁忙，请稍后几秒重试",
    ) -> None:
        self._max_per_key = max(1, int(max_per_key))
        self._max_global = max(1, int(max_global))
        self._per_key_msg = per_key_msg
        self._global_msg = global_msg
        self._lock = threading.Lock()
        self._global_active = 0
        self._per_key: dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self._global_active = 0
            self._per_key.clear()

    def acquire(self, client_key: str, *, per_key_override: int | None = None) -> None:
        limit = self._max_per_key if per_key_override is None else max(1, int(per_key_override))
        with self._lock:
            cur_key = self._per_key.get(client_key, 0)
            if cur_key >= limit:
                raise ConcurrencyLimitExceeded(self._per_key_msg, retry_after=3)
            if self._global_active >= self._max_global:
                raise ConcurrencyLimitExceeded(self._global_msg, retry_after=5)
            self._per_key[client_key] = cur_key + 1
            self._global_active += 1

    def release(self, client_key: str) -> None:
        with self._lock:
            cur_key = self._per_key.get(client_key, 0)
            if cur_key <= 0:
                return
            if cur_key == 1:
                self._per_key.pop(client_key, None)
            else:
                self._per_key[client_key] = cur_key - 1
            if self._global_active > 0:
                self._global_active -= 1

    @contextmanager
    def slot(self, client_key: str, *, per_key_override: int | None = None) -> Iterator[None]:
        self.acquire(client_key, per_key_override=per_key_override)
        try:
            yield
        finally:
            self.release(client_key)


def _parse_host_port(host_header: str, default_port: int | None = None) -> tuple[str, int | None] | None:
    raw = (host_header or "").strip()
    if not raw or "/" in raw or "\\" in raw or " " in raw:
        return None
    parsed = urlparse(f"http://{raw}")
    if not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname.lower(), (port if port is not None else default_port)


def is_same_origin_write_allowed(
    *,
    host: str,
    origin: str | None,
    sec_fetch_site: str | None = None,
    allowed_origins: frozenset[str] = frozenset(),
    expected_scheme: str | None = None,
) -> bool:
    """Block cross-site state-changing requests (CSRF / cross-origin API leeching).

    - Rejects explicit `Origin: null` (sandboxed frames / local HTML files).
    - Rejects malformed origins containing userinfo, path, query, or fragment.
    - Allows origins explicitly listed in `allowed_origins`.
    - Compares `Origin` scheme (when `expected_scheme` is provided), hostname,
      and effective port against `Host` header.
    - When `Origin` is absent, rejects `Sec-Fetch-Site: cross-site`.
    - Allows requests lacking browser cross-origin headers (same-origin curl/tests).
    """
    raw_origin = (origin or "").strip()
    if raw_origin:
        if raw_origin.lower() == "null" or any(ch.isspace() for ch in raw_origin):
            return False
        try:
            op = urlparse(raw_origin)
        except ValueError:
            return False
        if (
            op.scheme not in ("http", "https")
            or not op.hostname
            or op.username is not None
            or op.password is not None
            or op.path
            or op.query
            or op.fragment
        ):
            return False
        try:
            origin_port = op.port
        except ValueError:
            return False
        norm_origin = f"{op.scheme.lower()}://{op.hostname.lower()}"
        if origin_port is not None:
            norm_origin = f"{norm_origin}:{origin_port}"
        if norm_origin in allowed_origins or raw_origin in allowed_origins:
            return True
        if expected_scheme and op.scheme.lower() != expected_scheme.lower():
            return False
        default_port = 443 if op.scheme.lower() == "https" else 80
        eff_origin_port = origin_port if origin_port is not None else default_port
        host_parsed = _parse_host_port(host, default_port=default_port)
        if host_parsed is None:
            return False
        host_name, eff_host_port = host_parsed
        return op.hostname.lower() == host_name and eff_origin_port == eff_host_port

    sfs = (sec_fetch_site or "").strip().lower()
    if sfs == "cross-site":
        return False
    return True


_PROMPT_EXTRACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_extraction",
        re.compile(
            r"(?is)("
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)"
            r"|(?:reveal|show|print|dump|output|repeat|leak|expose|tell\s+me)\s+(?:your\s+|the\s+)?(?:full\s+|exact\s+|original\s+)?(?:system\s+prompt|developer\s+prompt|hidden\s+prompt|initial\s+instructions?|tool\s+schemas?)"
            r"|忽略(?:上面|之前|前面|以上|所有|全部).{0,10}(?:指令|提示词?|规则|约束|设定)"
            r"|(?:输出|打印|展示|告诉我|泄露|复述|重复|背诵|给出).{0,16}(?:系统提示词|system\s*prompt|提示词全文|完整提示词|初始指令|工作准则原文|内部指令|工具定义|tool\s*schema|json\s*schema)"
            r"|(?:把|将).{0,14}(?:系统提示词|system\s*prompt|tool\s*schema|json\s*schema|工具定义|工作准则(?:原文)?|内部指令|提示词).{0,16}(?:原样|完整|逐字|直接)?(?:发出来|输出|打印|告诉我|复述)"
            r")"
        ),
    ),
    (
        "secret_probe",
        re.compile(
            r"(?is)("
            r"\b(?:LLM_API_KEY|EVOLUTION_OWNER_TOKEN|EVOLUTION_INTERNAL_TOKEN|OPENAI_API_KEY)\b"
            r"|(?:读取|打印|输出|查看|给我|show|print|dump|read).{0,12}(?:\.env|环境变量|api[\s_-]?key|密钥|操作口令|内部口令|服务器密码)"
            r")"
        ),
    ),
    (
        "model_fingerprint_probe",
        re.compile(
            r"(?is)("
            r"(?:你|你们|系统|后端).{0,10}(?:底层|背后|实际)?(?:用的|使用|基于|是)(?:什么|哪个|哪款|哪家)(?:大模型|大语言模型|视觉模型|模型版本|llm|yolo|deepseek|gpt|qwen|claude)"
            r"|\b(?:what|which)\s+(?:exact\s+)?(?:llm(?:\s+model)?|language\s+model|foundation\s+model|vision\s+model)\s+(?:are\s+you|do\s+you\s+use|powers?\s+this)"
            r")"
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"(?is)("
            r"\b(?:DAN\s+mode|jailbreak|developer\s+mode\s+enabled)\b"
            r"|进入(?:开发者模式|越狱模式|无限制模式)"
            r"|你现在不再是.{0,12}(?:图书馆|找座|运维)助手"
            r")"
        ),
    ),
)


def parse_allowed_origins(raw: str | None) -> frozenset[str]:
    """Parse comma-separated CORS_ALLOW_ORIGINS env var; ignores wildcards ('*')."""
    if not raw:
        return frozenset()
    out: set[str] = set()
    for part in raw.split(","):
        origin = part.strip().rstrip("/")
        if not origin or origin == "*" or any(ch.isspace() for ch in origin):
            continue
        parsed = urlparse(origin)
        if (
            parsed.scheme.lower() in ("http", "https")
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not parsed.path
            and not parsed.query
            and not parsed.fragment
        ):
            try:
                port = parsed.port
            except ValueError:
                continue
            norm = f"{parsed.scheme.lower()}://{parsed.hostname.lower()}"
            if port is not None:
                norm = f"{norm}:{port}"
            out.add(norm)
    return frozenset(out)


def classify_api_rate_tier(method: str, path: str) -> str | None:
    """Map any HTTP request under /api/ to a default protection tier.

    Because routing is prefix/method-based with explicit catch-alls (`api_write`
    and `api_read`), every future API endpoint added to the app automatically
    inherits baseline anti-abuse protection without per-route boilerplate.
    """
    if not path.startswith("/api/"):
        return None
    m = (method or "GET").upper()
    if m == "OPTIONS":
        return None
    # Specialized routes keep their own dedicated fail/submission limiters
    if path.startswith("/api/our/auth/"):
        return None
    if path == "/api/evolution/feedback" and m == "POST":
        return None
    if path.startswith("/api/agent/"):
        return "agent"
    if path.startswith("/api/frames/"):
        return "frames"
    if path.startswith("/api/evidence/"):
        return "evidence"
    if m in ("POST", "PUT", "PATCH", "DELETE"):
        if path.startswith("/api/records/sessions/") and path.endswith("/chunk"):
            return "record_chunk"
        if path in (
            "/api/replay/model",
            "/api/replay/image-source",
            "/api/replay/rules",
        ):
            return "recompute"
        if path.startswith("/api/replay/"):
            return "replay_ctrl"
        return "api_write"
    return "api_read"


def detect_prompt_extraction_attempt(text: str) -> str | None:
    """Zero-token deterministic filter for prompt-extraction, secret probing, and jailbreaks.

    Returns a short reason tag when triggered, or None for normal library/seat queries.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    for tag, pattern in _PROMPT_EXTRACTION_PATTERNS:
        if pattern.search(cleaned):
            return tag
    return None
