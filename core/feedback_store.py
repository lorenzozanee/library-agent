from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

EvolutionStatus = Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED"]
VALID_EVOLUTION_STATUSES: tuple[str, ...] = ("PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED")

FeedbackCategory = Literal["BUG", "FEATURE", "UX"]
VALID_FEEDBACK_CATEGORIES: tuple[str, ...] = ("BUG", "FEATURE", "UX")

FeedbackReporterRole = Literal["reader", "librarian", "visitor"]
VALID_REPORTER_ROLES: tuple[str, ...] = ("reader", "librarian", "visitor")

TrustLevel = Literal["INTERNAL", "EXTERNAL"]
VALID_TRUST_LEVELS: tuple[str, ...] = ("INTERNAL", "EXTERNAL")

MAX_IMAGE_ATTACHMENTS = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MiB decoded per image
MAX_DATA_URL_LEN = 7_500_000  # Pre-decode string length guard
MAX_GUIDANCE_LEN = 2000
GUIDANCE_EDITABLE_STATUSES: tuple[str, ...] = ("PENDING", "NEEDS_HUMAN")


class EvolutionStateConflictError(ValueError):
    """Raised when an operation conflicts with the record's current or target evolution_status."""


@dataclass(frozen=True)
class ImageAttachmentInput:
    data: bytes
    original_name: str = ""


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())
    return cleaned.strip("_")[:48] or "item"


def _sanitize_original_name(name: str, fallback_ext: str) -> str:
    base = Path((name or "").replace("\\", "/")).name.strip()
    base = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", base)
    base = base[:80].strip(" .")
    return base or f"attachment{fallback_ext}"


def _safe_child_path(directory: Path, filename: Any) -> Optional[Path]:
    """Resolve a single-segment non-symlink child path strictly inside directory."""
    if not isinstance(filename, str) or not filename:
        return None
    if filename in (".", "..") or "/" in filename or "\\" in filename:
        return None
    if Path(filename).name != filename:
        return None
    candidate = directory / filename
    if candidate.is_symlink():
        return None
    try:
        dir_resolved = directory.resolve()
        cand_resolved = candidate.resolve()
        if not cand_resolved.is_relative_to(dir_resolved) or cand_resolved == dir_resolved:
            return None
    except OSError:
        return None
    return candidate


def detect_image_format(raw: bytes) -> tuple[str, str]:
    """Validate image binary header via magic bytes and return (extension, mime_type)."""
    if not raw:
        raise ValueError("图片内容为空")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"单张图片不能超过 {MAX_IMAGE_BYTES // (1024 * 1024)}MB")
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return ".gif", "image/gif"
    raise ValueError("仅支持 JPEG / PNG / WebP / GIF 格式图片")


def decode_image_data_url(data_url: str, filename: str = "") -> ImageAttachmentInput:
    """Decode a base64 data URL (or raw base64) and verify image magic bytes & size."""
    s = (data_url or "").strip()
    if not s:
        raise ValueError("图片数据不能为空")
    if len(s) > MAX_DATA_URL_LEN:
        raise ValueError(f"单张图片过大，请控制在 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 以内")

    b64_part = s
    if s[:5].lower() == "data:":
        if "," not in s:
            raise ValueError("图片数据格式无效（缺少 base64 分隔符）")
        header, b64_part = s.split(",", 1)
        header_low = header.lower()
        if ";base64" not in header_low or not header_low.startswith("data:image/"):
            raise ValueError("仅支持 base64 编码的图片 data URL")
        if "svg" in header_low:
            raise ValueError("出于安全原因，不支持 SVG 格式图片")

    compact_b64 = re.sub(r"\s+", "", b64_part)
    if not compact_b64:
        raise ValueError("图片 base64 内容为空")
    try:
        raw = base64.b64decode(compact_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图片 base64 解码失败") from exc

    ext, _ = detect_image_format(raw)
    return ImageAttachmentInput(data=raw, original_name=_sanitize_original_name(filename, ext))


def _prepare_attachments(
    stem: str,
    attachments: Optional[Sequence[ImageAttachmentInput]],
) -> tuple[list[dict[str, Any]], list[tuple[str, bytes]]]:
    if not attachments:
        return [], []
    if len(attachments) > MAX_IMAGE_ATTACHMENTS:
        raise ValueError(f"单次最多附带 {MAX_IMAGE_ATTACHMENTS} 张图片")

    metas: list[dict[str, Any]] = []
    files_to_write: list[tuple[str, bytes]] = []
    for idx, att in enumerate(attachments, start=1):
        ext, mime = detect_image_format(att.data)
        fname = f"{stem}_att_{idx:02d}{ext}"
        safe_orig = _sanitize_original_name(att.original_name, ext)
        metas.append(
            {
                "index": idx,
                "file": fname,
                "mime": mime,
                "size_bytes": len(att.data),
                "original_name": safe_orig,
            }
        )
        files_to_write.append((fname, att.data))
    return metas, files_to_write


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
    )


def _unlink_safe(directory: Path, filename: Any) -> None:
    path = _safe_child_path(directory, filename)
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _read_attachment_from_record(
    directory: Path,
    record: dict[str, Any],
    attachment_index: int,
) -> tuple[bytes, str]:
    attachments = record.get("attachments") or []
    matched = None
    for a in attachments:
        if not isinstance(a, dict):
            continue
        idx_val = a.get("index")
        if isinstance(idx_val, int) and not isinstance(idx_val, bool) and idx_val == attachment_index:
            matched = a
            break
    if matched is None:
        raise FileNotFoundError(f"Attachment #{attachment_index} not found")
    fpath = _safe_child_path(directory, matched.get("file"))
    if fpath is None or not fpath.is_file():
        raise FileNotFoundError(f"Attachment file missing for #{attachment_index}")
    raw = fpath.read_bytes()
    _, mime = detect_image_format(raw)
    return raw, mime


class _BaseEvolutionStore:
    """Shared thread-safe JSON + image attachment persistence primitives."""

    _id_field: str = "id"
    _ts_field: str = "created_at"
    _entity_label: str = "record"

    def __init__(self, store_dir: Path) -> None:
        self._dir = Path(store_dir)
        self._lock = threading.RLock()

    @property
    def store_dir(self) -> Path:
        return self._dir

    def _iter_files(self) -> list[Path]:
        if not self._dir.exists():
            return []
        return sorted(p for p in self._dir.glob("*.json") if p.is_file() and not p.is_symlink())

    def _read_file(self, path: Path) -> Optional[dict[str, Any]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if not isinstance(data.get("internal_guidance"), str):
                    data["internal_guidance"] = ""
                if not isinstance(data.get("internal_guidance_updated_at"), str):
                    data["internal_guidance_updated_at"] = None
                if not isinstance(data.get("hidden_from_readonly"), bool):
                    data["hidden_from_readonly"] = False
                if not isinstance(data.get("hidden_from_readonly_updated_at"), str):
                    data["hidden_from_readonly_updated_at"] = None
                return data
        except (OSError, json.JSONDecodeError):
            return None
        return None

    @staticmethod
    def _has_active_guidance(data: dict[str, Any]) -> bool:
        st = data.get("evolution_status")
        guid = data.get("internal_guidance")
        return st in GUIDANCE_EDITABLE_STATUSES and isinstance(guid, str) and bool(guid.strip())

    def _write_bundle_locked(
        self,
        *,
        stem: str,
        json_bytes: bytes,
        extra_files: Sequence[tuple[str, bytes]],
    ) -> None:
        written_paths: list[Path] = []
        try:
            for fname, raw in extra_files:
                fpath = self._dir / fname
                _atomic_write_bytes(fpath, raw)
                written_paths.append(fpath)
            json_path = self._dir / f"{stem}.json"
            _atomic_write_bytes(json_path, json_bytes)
        except Exception:
            for p in written_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _sort_records(self, items: list[dict[str, Any]], *, newest_first: bool) -> list[dict[str, Any]]:
        ts_field = self._ts_field

        def _sort_key(rec: dict[str, Any]) -> float:
            raw = str(rec.get(ts_field) or "")
            try:
                return datetime.fromisoformat(raw).timestamp()
            except ValueError:
                return 0.0

        items.sort(key=_sort_key, reverse=newest_first)
        return items

    def _find_by_id_locked(self, record_id: str) -> Optional[tuple[Path, dict[str, Any]]]:
        id_field = self._id_field
        for path in self._iter_files():
            data = self._read_file(path)
            if data and data.get(id_field) == record_id:
                return path, data
        return None

    def read_attachment(self, record_id: str, attachment_index: int) -> tuple[dict[str, Any], bytes, str]:
        with self._lock:
            found = self._find_by_id_locked(record_id)
            if found is None:
                raise KeyError(f"Unknown {self._entity_label}: {record_id}")
            _, data = found
            raw, mime = _read_attachment_from_record(self._dir, data, attachment_index)
            return data, raw, mime

    def update_evolution_status(
        self,
        record_id: str,
        status: EvolutionStatus,
        resolution: str = "",
        report_file: Optional[str] = None,
        internal_guidance: Optional[str] = None,
    ) -> dict[str, Any]:
        if status not in VALID_EVOLUTION_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_EVOLUTION_STATUSES}")
        clean_guidance: Optional[str] = None
        if internal_guidance is not None:
            if not isinstance(internal_guidance, str):
                raise ValueError("内部处理建议必须为文本字符串")
            clean_guidance = internal_guidance.strip()
            if len(clean_guidance) > MAX_GUIDANCE_LEN:
                raise ValueError(f"内部处理建议不能超过 {MAX_GUIDANCE_LEN} 字")
        with self._lock:
            found = self._find_by_id_locked(record_id)
            if found is None:
                raise KeyError(f"Unknown {self._entity_label}: {record_id}")
            if clean_guidance is not None and status not in GUIDANCE_EDITABLE_STATUSES:
                raise EvolutionStateConflictError(
                    "仅待处理（PENDING）或待人工决策（NEEDS_HUMAN）的条目可同步编辑内部处理建议"
                )
            path, data = found
            now_iso = datetime.now().astimezone().isoformat()
            data["evolution_status"] = status
            data["evolution_resolution"] = resolution.strip()
            data["evolution_updated_at"] = now_iso
            if report_file is not None:
                data["evolution_report_file"] = report_file
            if clean_guidance is not None:
                data["internal_guidance"] = clean_guidance
                data["internal_guidance_updated_at"] = now_iso if clean_guidance else None
            _atomic_write_json(path, data)
            return data

    def update_internal_guidance(self, record_id: str, guidance: str) -> dict[str, Any]:
        """Save or clear team-authored handling guidance on an unresolved evolution record."""
        if not isinstance(guidance, str):
            raise ValueError("内部处理建议必须为文本字符串")
        clean = guidance.strip()
        if len(clean) > MAX_GUIDANCE_LEN:
            raise ValueError(f"内部处理建议不能超过 {MAX_GUIDANCE_LEN} 字")
        with self._lock:
            found = self._find_by_id_locked(record_id)
            if found is None:
                raise KeyError(f"Unknown {self._entity_label}: {record_id}")
            path, data = found
            cur_status = data.get("evolution_status")
            if cur_status not in GUIDANCE_EDITABLE_STATUSES:
                raise EvolutionStateConflictError(
                    "仅待处理（PENDING）或待人工决策（NEEDS_HUMAN）的条目可编辑内部处理建议"
                )
            data["internal_guidance"] = clean
            data["internal_guidance_updated_at"] = (
                datetime.now().astimezone().isoformat() if clean else None
            )
            _atomic_write_json(path, data)
            return data

    def update_readonly_visibility(self, record_id: str, hidden: bool) -> dict[str, Any]:
        """Toggle whether an evolution record is hidden from read-only /our views."""
        if not isinstance(hidden, bool):
            raise ValueError("hidden_from_readonly 必须为布尔值")
        with self._lock:
            found = self._find_by_id_locked(record_id)
            if found is None:
                raise KeyError(f"Unknown {self._entity_label}: {record_id}")
            path, data = found
            data["hidden_from_readonly"] = hidden
            data["hidden_from_readonly_updated_at"] = datetime.now().astimezone().isoformat()
            _atomic_write_json(path, data)
            return data

    def count_summary(self, *, include_hidden: bool = True) -> dict[str, Any]:
        """Count total, status breakdown, hidden count, and active guidance counts in a single pass."""
        with self._lock:
            total = 0
            hidden_count = 0
            by_status = {s: 0 for s in VALID_EVOLUTION_STATUSES}
            with_guidance = 0
            for path in self._iter_files():
                data = self._read_file(path)
                if data is None:
                    continue
                is_hidden = bool(data.get("hidden_from_readonly"))
                if is_hidden and not include_hidden:
                    continue
                total += 1
                if is_hidden:
                    hidden_count += 1
                st = data.get("evolution_status")
                if st in by_status:
                    by_status[st] += 1
                if self._has_active_guidance(data):
                    with_guidance += 1
        return {
            "pending": by_status["PENDING"],
            "total": total,
            "hidden": hidden_count if include_hidden else 0,
            "by_status": by_status,
            "with_guidance": with_guidance,
        }


class FalsePositiveFeedbackStore(_BaseEvolutionStore):
    """Time-ordered persistent server store for librarian false-positive rejections.

    Powers the system self-evolution loop:
    - Every librarian FALSE_POSITIVE rejection is stored as a timestamped JSON record,
      along with the automatic single-seat evidence snapshot and optional librarian
      supplementary images.
    - Revoking a FALSE_POSITIVE review immediately deletes the matching record(s)
      and all associated image files.
    - Before cloud deployment, agents inspect PENDING records, optimize/fix valid
      issues, mark records RESOLVED / NEEDS_HUMAN / REJECTED, and generate a
      timestamped HTML report (excluded from git).
    """

    _id_field = "report_id"
    _ts_field = "reported_at"
    _entity_label = "false-positive report_id"

    def record_false_positive(
        self,
        *,
        ticket: dict[str, Any],
        reject_reason: str,
        active_model: str,
        rule_thresholds: dict[str, Any],
        replay_timestamp: str,
        frame_index: int,
        image_source: str = "clean",
        seat_snapshot: Optional[dict[str, Any]] = None,
        evidence_image_bytes: Optional[bytes] = None,
        attachments: Optional[Sequence[ImageAttachmentInput]] = None,
        trust_level: TrustLevel = "EXTERNAL",
        reported_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        reason = reject_reason.strip()
        if not reason:
            raise ValueError("误报驳回必须填写驳回原因")
        if trust_level not in VALID_TRUST_LEVELS:
            raise ValueError(f"Invalid trust_level '{trust_level}'; expected one of {VALID_TRUST_LEVELS}")

        now = reported_at or datetime.now().astimezone()
        ts_compact = now.strftime("%Y%m%d_%H%M%S_%f")
        ticket_id = str(ticket.get("ticket_id") or "TK")
        episode_id = str(ticket.get("episode_id") or "")
        nonce = secrets.token_hex(4)
        digest = hashlib.sha1(
            f"{image_source}:{active_model}:{episode_id}:{ts_compact}:{nonce}".encode("utf-8")
        ).hexdigest()[:8]
        stem = f"{ts_compact}_{_safe_slug(ticket_id)}_{digest}"
        report_id = f"FP-{stem}"
        img_filename = f"{stem}_evidence.jpg" if evidence_image_bytes else None

        # Validate all uploaded attachments before touching disk
        att_metas, att_files = _prepare_attachments(stem, attachments)

        record: dict[str, Any] = {
            "report_id": report_id,
            "reported_at": now.isoformat(),
            "trust_level": trust_level,
            "evolution_status": "PENDING",
            "evolution_resolution": "",
            "evolution_updated_at": None,
            "evolution_report_file": None,
            "internal_guidance": "",
            "internal_guidance_updated_at": None,
            "hidden_from_readonly": False,
            "hidden_from_readonly_updated_at": None,
            "evidence_image_file": img_filename,
            "attachments": att_metas,
            "reject_reason": reason,
            "context": {
                "image_source": image_source,
                "active_model": active_model,
                "rule_thresholds": dict(rule_thresholds),
                "replay_timestamp": replay_timestamp,
                "frame_index": int(frame_index),
            },
            "ticket": dict(ticket),
            "seat_snapshot": dict(seat_snapshot) if seat_snapshot else {},
        }

        # Serialize before mutating disk so serialization errors never touch existing records
        json_bytes = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")
        extra_files: list[tuple[str, bytes]] = []
        if img_filename and evidence_image_bytes:
            extra_files.append((img_filename, evidence_image_bytes))
        extra_files.extend(att_files)

        with self._lock:
            # Write new bundle atomically FIRST so write failures never destroy prior records
            self._write_bundle_locked(stem=stem, json_bytes=json_bytes, extra_files=extra_files)
            # Remove any stale duplicate for the exact same (image_source, model, rule_thresholds, episode_id)
            if episode_id:
                self._delete_matching_locked(
                    episode_id=episode_id,
                    active_model=active_model,
                    image_source=image_source,
                    rule_thresholds=rule_thresholds,
                    exclude_report_id=report_id,
                )
        return record

    def _delete_matching_locked(
        self,
        *,
        ticket_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        active_model: Optional[str] = None,
        image_source: Optional[str] = None,
        rule_thresholds: Optional[dict[str, Any]] = None,
        exclude_report_id: Optional[str] = None,
    ) -> int:
        removed = 0
        for path in self._iter_files():
            data = self._read_file(path)
            if data is None:
                continue
            if exclude_report_id is not None and data.get("report_id") == exclude_report_id:
                continue
            tk = data.get("ticket") or {}
            ctx = data.get("context") or {}
            if episode_id is not None and tk.get("episode_id") != episode_id:
                continue
            if ticket_id is not None and episode_id is None and tk.get("ticket_id") != ticket_id:
                continue
            if active_model is not None and ctx.get("active_model") != active_model:
                continue
            if image_source is not None and (ctx.get("image_source") or "clean") != image_source:
                continue
            if rule_thresholds is not None:
                saved_th = ctx.get("rule_thresholds") or {}
                if (
                    saved_th.get("t1_min") != rule_thresholds.get("t1_min")
                    or saved_th.get("t2_min") != rule_thresholds.get("t2_min")
                    or saved_th.get("t3_min") != rule_thresholds.get("t3_min")
                    or saved_th.get("t4_min") != rule_thresholds.get("t4_min")
                ):
                    continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
            _unlink_safe(self._dir, data.get("evidence_image_file"))
            for att in data.get("attachments") or []:
                if isinstance(att, dict):
                    _unlink_safe(self._dir, att.get("file"))
        return removed

    def delete_for_ticket(
        self,
        *,
        episode_id: Optional[str] = None,
        ticket_id: Optional[str] = None,
        active_model: Optional[str] = None,
        image_source: Optional[str] = None,
        rule_thresholds: Optional[dict[str, Any]] = None,
    ) -> int:
        if not episode_id and not ticket_id:
            return 0
        with self._lock:
            return self._delete_matching_locked(
                ticket_id=ticket_id,
                episode_id=episode_id,
                active_model=active_model,
                image_source=image_source,
                rule_thresholds=rule_thresholds,
            )

    def list_reports(
        self,
        status: Optional[str] = None,
        newest_first: bool = True,
        *,
        include_hidden: bool = True,
    ) -> list[dict[str, Any]]:
        if status is not None and status != "ALL" and status not in VALID_EVOLUTION_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_EVOLUTION_STATUSES}")
        with self._lock:
            items: list[dict[str, Any]] = []
            for path in self._iter_files():
                data = self._read_file(path)
                if data is None:
                    continue
                if not include_hidden and data.get("hidden_from_readonly"):
                    continue
                if status and status != "ALL" and data.get("evolution_status") != status:
                    continue
                items.append(data)
        return self._sort_records(items, newest_first=newest_first)

    def get_report(self, report_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            found = self._find_by_id_locked(report_id)
            return found[1] if found is not None else None

    def read_report_and_evidence(self, report_id: str) -> tuple[dict[str, Any], Optional[bytes]]:
        with self._lock:
            found = self._find_by_id_locked(report_id)
            if found is None:
                raise KeyError(f"Unknown false-positive report_id: {report_id}")
            _, data = found
            img_path = _safe_child_path(self._dir, data.get("evidence_image_file"))
            if img_path is not None and img_path.is_file():
                try:
                    raw = img_path.read_bytes()
                    if raw:
                        return data, raw
                except OSError:
                    pass
            return data, None

    def read_evidence_image_bytes(self, report_id: str) -> Optional[bytes]:
        _, raw = self.read_report_and_evidence(report_id)
        return raw


class UserFeedbackStore(_BaseEvolutionStore):
    """Generic time-ordered persistent server store for user suggestions and bug reports.

    Forms the second channel of the system self-evolution loop (alongside librarian
    false-positive ticket rejections):
    - Works identically across the generic library-agent platform and zone demos (e.g. C200).
    - Persists text descriptions, auto-captured runtime context, and optional screenshots.
    - Inspected before every cloud deployment: reasonable, well-scoped items are
      implemented and marked RESOLVED; ambiguous or unreasonable items are returned
      to humans in the evolution HTML report with objective analysis (NEEDS_HUMAN / REJECTED).
    """

    _id_field = "feedback_id"
    _ts_field = "submitted_at"
    _entity_label = "feedback_id"

    def record_feedback(
        self,
        *,
        category: FeedbackCategory,
        description: str,
        title: str = "",
        reporter_role: FeedbackReporterRole = "visitor",
        contact: str = "",
        context: Optional[dict[str, Any]] = None,
        attachments: Optional[Sequence[ImageAttachmentInput]] = None,
        trust_level: TrustLevel = "EXTERNAL",
        submitted_at: Optional[datetime] = None,
        max_pending: Optional[int] = None,
    ) -> dict[str, Any]:
        if category not in VALID_FEEDBACK_CATEGORIES:
            raise ValueError(f"Invalid category '{category}'; expected one of {VALID_FEEDBACK_CATEGORIES}")
        if reporter_role not in VALID_REPORTER_ROLES:
            raise ValueError(f"Invalid reporter_role '{reporter_role}'; expected one of {VALID_REPORTER_ROLES}")
        if trust_level not in VALID_TRUST_LEVELS:
            raise ValueError(f"Invalid trust_level '{trust_level}'; expected one of {VALID_TRUST_LEVELS}")

        clean_desc = (description or "").strip()
        if not clean_desc:
            raise ValueError("反馈内容不能为空")
        if len(clean_desc) > 2000:
            raise ValueError("反馈内容不能超过 2000 字")

        clean_title = (title or "").strip()[:120]
        if not clean_title:
            first_line = clean_desc.splitlines()[0].strip()
            clean_title = (first_line[:48] + ("…" if len(first_line) > 48 else "")) if first_line else category

        clean_contact = (contact or "").strip()[:120]

        now = submitted_at or datetime.now().astimezone()
        ts_compact = now.strftime("%Y%m%d_%H%M%S_%f")
        nonce = secrets.token_hex(4)
        digest = hashlib.sha1(
            f"{category}:{clean_desc[:120]}:{ts_compact}:{nonce}".encode("utf-8")
        ).hexdigest()[:8]
        stem = f"{ts_compact}_{category.lower()}_{digest}"
        feedback_id = f"FB-{stem}"

        att_metas, att_files = _prepare_attachments(stem, attachments)

        record: dict[str, Any] = {
            "feedback_id": feedback_id,
            "submitted_at": now.isoformat(),
            "trust_level": trust_level,
            "evolution_status": "PENDING",
            "evolution_resolution": "",
            "evolution_updated_at": None,
            "evolution_report_file": None,
            "internal_guidance": "",
            "internal_guidance_updated_at": None,
            "hidden_from_readonly": False,
            "hidden_from_readonly_updated_at": None,
            "category": category,
            "title": clean_title,
            "description": clean_desc,
            "reporter_role": reporter_role,
            "contact": clean_contact,
            "attachments": att_metas,
            "context": dict(context) if context else {},
        }

        json_bytes = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")

        with self._lock:
            if max_pending is not None:
                cur_pending = sum(
                    1
                    for p in self._iter_files()
                    if (d := self._read_file(p)) is not None and d.get("evolution_status") == "PENDING"
                )
                if cur_pending >= max_pending:
                    raise OverflowError("当前待排查反馈队列已满，请等待管理员完成本轮处理后再提交")
            self._write_bundle_locked(stem=stem, json_bytes=json_bytes, extra_files=att_files)
        return record

    def list_feedback(
        self,
        *,
        status: Optional[str] = None,
        category: Optional[str] = None,
        newest_first: bool = True,
        include_hidden: bool = True,
    ) -> list[dict[str, Any]]:
        if status is not None and status != "ALL" and status not in VALID_EVOLUTION_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_EVOLUTION_STATUSES}")
        if category is not None and category != "ALL" and category not in VALID_FEEDBACK_CATEGORIES:
            raise ValueError(f"Invalid category '{category}'; expected one of {VALID_FEEDBACK_CATEGORIES}")

        with self._lock:
            items: list[dict[str, Any]] = []
            for path in self._iter_files():
                data = self._read_file(path)
                if data is None:
                    continue
                if not include_hidden and data.get("hidden_from_readonly"):
                    continue
                if status and status != "ALL" and data.get("evolution_status") != status:
                    continue
                if category and category != "ALL" and data.get("category") != category:
                    continue
                items.append(data)
        return self._sort_records(items, newest_first=newest_first)

    def get_feedback(self, feedback_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            found = self._find_by_id_locked(feedback_id)
            return found[1] if found is not None else None

    def delete_feedback(self, feedback_id: str) -> bool:
        with self._lock:
            found = self._find_by_id_locked(feedback_id)
            if found is None:
                return False
            path, data = found
            try:
                path.unlink()
            except OSError:
                return False
            for att in data.get("attachments") or []:
                if isinstance(att, dict):
                    _unlink_safe(self._dir, att.get("file"))
            return True

    def count_summary(self, *, include_hidden: bool = True) -> dict[str, Any]:
        """Count total, status breakdown, hidden count, guidance counts, and per-category stats in one pass."""
        with self._lock:
            total = 0
            hidden_count = 0
            by_status = {s: 0 for s in VALID_EVOLUTION_STATUSES}
            with_guidance = 0
            by_category: dict[str, dict[str, Any]] = {
                cat: {
                    "pending": 0,
                    "total": 0,
                    "hidden": 0,
                    "with_guidance": 0,
                    "by_status": {s: 0 for s in VALID_EVOLUTION_STATUSES},
                }
                for cat in VALID_FEEDBACK_CATEGORIES
            }
            for path in self._iter_files():
                data = self._read_file(path)
                if data is None:
                    continue
                is_hidden = bool(data.get("hidden_from_readonly"))
                if is_hidden and not include_hidden:
                    continue
                total += 1
                if is_hidden:
                    hidden_count += 1
                st = data.get("evolution_status")
                cat = data.get("category")
                has_guid = self._has_active_guidance(data)
                if st in by_status:
                    by_status[st] += 1
                if has_guid:
                    with_guidance += 1
                if cat in by_category:
                    bucket = by_category[cat]
                    bucket["total"] += 1
                    if is_hidden:
                        bucket["hidden"] += 1
                    if st in bucket["by_status"]:
                        bucket["by_status"][st] += 1
                        if st == "PENDING":
                            bucket["pending"] += 1
                    if has_guid:
                        bucket["with_guidance"] += 1
        return {
            "pending": by_status["PENDING"],
            "total": total,
            "hidden": hidden_count if include_hidden else 0,
            "by_status": by_status,
            "with_guidance": with_guidance,
            "by_category": by_category,
        }
