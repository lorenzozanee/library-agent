from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

EvolutionStatus = Literal["PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED"]
VALID_EVOLUTION_STATUSES: tuple[str, ...] = ("PENDING", "RESOLVED", "NEEDS_HUMAN", "REJECTED")


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())
    return cleaned.strip("_")[:48] or "item"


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


class FalsePositiveFeedbackStore:
    """Time-ordered persistent server store for librarian false-positive rejections.

    Powers the system self-evolution loop:
    - Every librarian FALSE_POSITIVE rejection is stored as a timestamped JSON record.
    - Revoking a FALSE_POSITIVE review immediately deletes the matching record(s).
    - Before cloud deployment, agents inspect PENDING records, optimize/fix valid
      issues, mark records RESOLVED / NEEDS_HUMAN / REJECTED, and generate a
      timestamped HTML report (excluded from git).
    """

    def __init__(self, store_dir: Path) -> None:
        self._dir = Path(store_dir)
        self._lock = threading.RLock()

    @property
    def store_dir(self) -> Path:
        return self._dir

    def _iter_files(self) -> list[Path]:
        if not self._dir.exists():
            return []
        return sorted(p for p in self._dir.glob("*.json") if p.is_file())

    def _read_file(self, path: Path) -> Optional[dict[str, Any]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def record_false_positive(
        self,
        *,
        ticket: dict[str, Any],
        reject_reason: str,
        active_model: str,
        rule_thresholds: dict[str, Any],
        replay_timestamp: str,
        frame_index: int,
        seat_snapshot: Optional[dict[str, Any]] = None,
        evidence_image_bytes: Optional[bytes] = None,
        reported_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        reason = reject_reason.strip()
        if not reason:
            raise ValueError("误报驳回必须填写驳回原因")

        now = reported_at or datetime.now().astimezone()
        ts_compact = now.strftime("%Y%m%d_%H%M%S_%f")
        ticket_id = str(ticket.get("ticket_id") or "TK")
        episode_id = str(ticket.get("episode_id") or "")
        digest = hashlib.sha1(f"{active_model}:{episode_id}:{ts_compact}".encode("utf-8")).hexdigest()[:8]
        stem = f"{ts_compact}_{_safe_slug(ticket_id)}_{digest}"
        report_id = f"FP-{stem}"
        img_filename = f"{stem}_evidence.jpg" if evidence_image_bytes else None

        record: dict[str, Any] = {
            "report_id": report_id,
            "reported_at": now.isoformat(),
            "evolution_status": "PENDING",
            "evolution_resolution": "",
            "evolution_updated_at": None,
            "evolution_report_file": None,
            "evidence_image_file": img_filename,
            "reject_reason": reason,
            "context": {
                "active_model": active_model,
                "rule_thresholds": dict(rule_thresholds),
                "replay_timestamp": replay_timestamp,
                "frame_index": int(frame_index),
            },
            "ticket": dict(ticket),
            "seat_snapshot": dict(seat_snapshot) if seat_snapshot else {},
        }

        # Serialize before mutating disk so serialization errors never delete existing records
        json_bytes = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")

        with self._lock:
            # Remove any stale duplicate for the exact same (model, rule_thresholds, episode_id)
            if episode_id:
                self._delete_matching_locked(
                    episode_id=episode_id,
                    active_model=active_model,
                    rule_thresholds=rule_thresholds,
                )
            img_path = (self._dir / img_filename) if (img_filename and evidence_image_bytes) else None
            if img_path is not None and evidence_image_bytes:
                _atomic_write_bytes(img_path, evidence_image_bytes)
            file_path = self._dir / f"{stem}.json"
            try:
                _atomic_write_bytes(file_path, json_bytes)
            except Exception:
                if img_path is not None:
                    try:
                        img_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
        return record

    def _delete_matching_locked(
        self,
        *,
        ticket_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        active_model: Optional[str] = None,
        rule_thresholds: Optional[dict[str, Any]] = None,
    ) -> int:
        removed = 0
        for path in self._iter_files():
            data = self._read_file(path)
            if data is None:
                continue
            tk = data.get("ticket") or {}
            ctx = data.get("context") or {}
            if episode_id is not None and tk.get("episode_id") != episode_id:
                continue
            if ticket_id is not None and episode_id is None and tk.get("ticket_id") != ticket_id:
                continue
            if active_model is not None and ctx.get("active_model") != active_model:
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
                pass
            img_name = data.get("evidence_image_file")
            if isinstance(img_name, str) and img_name and Path(img_name).name == img_name:
                try:
                    (self._dir / img_name).unlink(missing_ok=True)
                except OSError:
                    pass
        return removed

    def delete_for_ticket(
        self,
        *,
        episode_id: Optional[str] = None,
        ticket_id: Optional[str] = None,
        active_model: Optional[str] = None,
        rule_thresholds: Optional[dict[str, Any]] = None,
    ) -> int:
        if not episode_id and not ticket_id:
            return 0
        with self._lock:
            return self._delete_matching_locked(
                ticket_id=ticket_id,
                episode_id=episode_id,
                active_model=active_model,
                rule_thresholds=rule_thresholds,
            )

    def list_reports(self, status: Optional[str] = None, newest_first: bool = True) -> list[dict[str, Any]]:
        if status is not None and status != "ALL" and status not in VALID_EVOLUTION_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_EVOLUTION_STATUSES}")
        with self._lock:
            items: list[dict[str, Any]] = []
            for path in self._iter_files():
                data = self._read_file(path)
                if data is None:
                    continue
                if status and status != "ALL" and data.get("evolution_status") != status:
                    continue
                items.append(data)
        def _sort_key(rec: dict[str, Any]) -> float:
            raw = str(rec.get("reported_at") or "")
            try:
                return datetime.fromisoformat(raw).timestamp()
            except ValueError:
                return 0.0

        items.sort(key=_sort_key, reverse=newest_first)
        return items

    def get_report(self, report_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for path in self._iter_files():
                data = self._read_file(path)
                if data and data.get("report_id") == report_id:
                    return data
        return None

    def read_report_and_evidence(self, report_id: str) -> tuple[dict[str, Any], Optional[bytes]]:
        with self._lock:
            for path in self._iter_files():
                data = self._read_file(path)
                if data and data.get("report_id") == report_id:
                    img_name = data.get("evidence_image_file")
                    if isinstance(img_name, str) and img_name and Path(img_name).name == img_name:
                        img_path = self._dir / img_name
                        if img_path.is_file():
                            try:
                                raw = img_path.read_bytes()
                                if raw:
                                    return data, raw
                            except OSError:
                                pass
                    return data, None
        raise KeyError(f"Unknown false-positive report_id: {report_id}")

    def read_evidence_image_bytes(self, report_id: str) -> Optional[bytes]:
        _, raw = self.read_report_and_evidence(report_id)
        return raw

    def update_evolution_status(
        self,
        report_id: str,
        status: EvolutionStatus,
        resolution: str = "",
        report_file: Optional[str] = None,
    ) -> dict[str, Any]:
        if status not in VALID_EVOLUTION_STATUSES:
            raise ValueError(f"Invalid status '{status}'; expected one of {VALID_EVOLUTION_STATUSES}")
        with self._lock:
            for path in self._iter_files():
                data = self._read_file(path)
                if data and data.get("report_id") == report_id:
                    data["evolution_status"] = status
                    data["evolution_resolution"] = resolution.strip()
                    data["evolution_updated_at"] = datetime.now().astimezone().isoformat()
                    if report_file is not None:
                        data["evolution_report_file"] = report_file
                    _atomic_write_json(path, data)
                    return data
        raise KeyError(f"Unknown false-positive report_id: {report_id}")
