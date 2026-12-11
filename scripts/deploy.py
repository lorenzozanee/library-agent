#!/usr/bin/env python3
"""Hard-gated deployment script for library-agent.

Enforces the mandatory pre-deploy self-evolution gate BEFORE syncing any files to
10.116.1.99:/opt/library-agent:
  1) Fetches all PENDING items (including /our internal_guidance) from both
     evolution channels on the remote server and BLOCKS deployment (exit 2)
     whenever PENDING > 0 unless an explicit --allow-pending-reason override is
     provided by the user.
  2) Guards against accidentally deploying uncommitted local WIP changes (exit 3).
  3) Syncs code directories safely (never touching remote data/evolution/ or .env),
     restarts library-agent.service, and verifies /api/health, /our, and 401 auth.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "root@10.116.1.99"
DEFAULT_REMOTE_DIR = "/opt/library-agent"
DEFAULT_SERVICE = "library-agent.service"

SYNC_DIRS: tuple[str, ...] = (
    "core",
    "adapters",
    "tools",
    "agent",
    "api",
    "web",
    "tests",
    "scripts",
    "deploy",
)
SYNC_FILES: tuple[str, ...] = ("AGENTS.md",)
DATA_CLEANED_DIRS: tuple[str, ...] = ("data/cleaned", "data/cleaned_ai_restore")

_REMOTE_SCAN_PY = r"""
import json, pathlib, sys
base = pathlib.Path(sys.argv[1]) / "data" / "evolution"
out = {"false_positives": [], "user_feedback": [], "counts": {}}
for key, rel in (("false_positives", "false_positive_reports"), ("user_feedback", "user_feedback")):
    d = base / rel
    counts = {"PENDING": 0, "NEEDS_HUMAN": 0, "RESOLVED": 0, "REJECTED": 0, "TOTAL": 0}
    if d.exists():
        for p in sorted(d.glob("*.json")):
            if not p.is_file() or p.is_symlink():
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            counts["TOTAL"] += 1
            st = str(rec.get("evolution_status") or "PENDING")
            if st in counts:
                counts[st] += 1
            if st == "PENDING":
                out[key].append(rec)
    out["counts"][key] = counts
print(json.dumps(out, ensure_ascii=False))
"""


@dataclass(frozen=True)
class PendingEvolutionItem:
    channel: str  # "FP" | "BUG" | "FEATURE" | "UX"
    record_id: str
    trust_level: str  # "INTERNAL" | "EXTERNAL"
    effective_internal: bool  # True if trust_level=="INTERNAL" OR has non-empty /our internal_guidance
    summary: str
    internal_guidance: str
    created_at: str
    seat_id: str = ""
    frame_index: int = 0


def parse_remote_evolution_payload(payload: dict[str, Any]) -> list[PendingEvolutionItem]:
    """Convert raw remote JSON scan output into normalized PendingEvolutionItem list."""
    items: list[PendingEvolutionItem] = []

    for rec in payload.get("false_positives") or []:
        if not isinstance(rec, dict):
            continue
        tk = rec.get("ticket") or {}
        ctx = rec.get("context") or {}
        guid = str(rec.get("internal_guidance") or "").strip()
        raw_trust = str(rec.get("trust_level") or "EXTERNAL").upper()
        trust = "INTERNAL" if raw_trust == "INTERNAL" else "EXTERNAL"
        seat_id = str(tk.get("seat_id") or "")
        tk_id = str(tk.get("ticket_id") or "")
        reason = str(rec.get("reject_reason") or "").strip()
        summary = f"{tk_id} {seat_id}：{reason}".strip()
        try:
            fidx = int(ctx.get("frame_index") or tk.get("frame_index") or 0)
        except (TypeError, ValueError):
            fidx = 0
        items.append(
            PendingEvolutionItem(
                channel="FP",
                record_id=str(rec.get("report_id") or ""),
                trust_level=trust,
                effective_internal=(trust == "INTERNAL" or bool(guid)),
                summary=summary,
                internal_guidance=guid,
                created_at=str(rec.get("reported_at") or ""),
                seat_id=seat_id,
                frame_index=fidx,
            )
        )

    for rec in payload.get("user_feedback") or []:
        if not isinstance(rec, dict):
            continue
        guid = str(rec.get("internal_guidance") or "").strip()
        raw_trust = str(rec.get("trust_level") or "EXTERNAL").upper()
        trust = "INTERNAL" if raw_trust == "INTERNAL" else "EXTERNAL"
        cat = str(rec.get("category") or "BUG").upper()
        title = str(rec.get("title") or "").strip()
        desc = str(rec.get("description") or "").strip()
        summary = f"{title} — {desc[:80]}" if title else desc[:100]
        items.append(
            PendingEvolutionItem(
                channel=cat,
                record_id=str(rec.get("feedback_id") or ""),
                trust_level=trust,
                effective_internal=(trust == "INTERNAL" or bool(guid)),
                summary=summary,
                internal_guidance=guid,
                created_at=str(rec.get("submitted_at") or ""),
            )
        )

    return items


def evaluate_evolution_gate(
    pending_items: Sequence[PendingEvolutionItem],
    *,
    allow_pending_reason: str = "",
) -> tuple[bool, str]:
    """Return (allowed, human_message). Blocks deployment whenever PENDING > 0 without override."""
    if not pending_items:
        return True, "自进化门禁通过：云端双通道 PENDING 为 0。"
    reason = (allow_pending_reason or "").strip()
    if reason:
        return (
            True,
            f"⚠️ 已按显式授权跳过 {len(pending_items)} 条 PENDING 阻断（原因：{reason}）。",
        )
    lines = [
        f"❌ 部署已阻断：云端存在 {len(pending_items)} 条未处理（PENDING）自进化记录！",
        "请先完成自进化排查（按防回归红线修复并标 RESOLVED，或分诊标 NEEDS_HUMAN/REJECTED）并生成打开 HTML 报告后再部署：",
    ]
    for idx, it in enumerate(pending_items, start=1):
        trust_tag = "内部高可信" if it.effective_internal else "外部访客"
        guid_part = f" | 内部处理建议：{it.internal_guidance}" if it.internal_guidance else ""
        frame_part = f" [Frame #{it.frame_index:03d}]" if it.frame_index else ""
        lines.append(
            f"  {idx}. [{it.channel}][{trust_tag}] {it.record_id}{frame_part}: {it.summary}{guid_part}"
        )
    return False, "\n".join(lines)


def fetch_remote_evolution_payload(host: str, remote_dir: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["ssh", host, "python3", "-", remote_dir],
        input=_REMOTE_SCAN_PY,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SSH 检查云端自进化队列失败：{proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout)


def find_dirty_sync_paths(repo_root: Path, paths: Sequence[str]) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git status 检查失败：{proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def run_rsync_and_restart(
    *,
    repo_root: Path,
    host: str,
    remote_dir: str,
    service: str,
    include_data_cleaned: bool,
    apply_infra: bool = False,
) -> None:
    excludes = ["--exclude=__pycache__/", "--exclude=*.pyc", "--exclude=.DS_Store"]
    dirs_to_sync = list(SYNC_DIRS)
    if include_data_cleaned:
        dirs_to_sync.extend(DATA_CLEANED_DIRS)

    for rel_dir in dirs_to_sync:
        local_dir = repo_root / rel_dir
        if not local_dir.exists():
            continue
        cmd = [
            "rsync",
            "-avz",
            *excludes,
            f"{local_dir}/",
            f"{host}:{remote_dir}/{rel_dir}/",
        ]
        print(f"→ 同步目录 {rel_dir}/ ...")
        subprocess.run(cmd, check=True)

    for rel_file in SYNC_FILES:
        local_file = repo_root / rel_file
        if not local_file.exists():
            continue
        cmd = ["rsync", "-avz", str(local_file), f"{host}:{remote_dir}/{rel_file}"]
        print(f"→ 同步文件 {rel_file} ...")
        subprocess.run(cmd, check=True)

    # Sync archived self-evolution HTML reports safely (never --delete; reports/ remains gitignored)
    local_reports_dir = repo_root / "reports" / "evolution"
    if local_reports_dir.exists() and local_reports_dir.is_dir():
        subprocess.run(
            ["ssh", host, f"mkdir -p {shlex.quote(remote_dir)}/reports/evolution"],
            check=True,
        )
        cmd = [
            "rsync",
            "-avz",
            "--no-links",
            "--exclude=*/",
            "--include=*.html",
            "--exclude=*",
            f"{local_reports_dir}/",
            f"{host}:{remote_dir}/reports/evolution/",
        ]
        print("→ 同步自进化报告归档 reports/evolution/*.html（非覆盖删除）...")
        subprocess.run(cmd, check=True)

    if apply_infra:
        q_dir = shlex.quote(remote_dir)
        infra_cmd = (
            "set -e; "
            "TMP_BAK=$(mktemp -d); "
            "restore_nginx() { "
            "  [ -f \"$TMP_BAK/00-sec.conf\" ] && cp -a \"$TMP_BAK/00-sec.conf\" /etc/nginx/conf.d/00-library-agent-security.conf || rm -f /etc/nginx/conf.d/00-library-agent-security.conf; "
            "  [ -f \"$TMP_BAK/default\" ] && cp -a \"$TMP_BAK/default\" /etc/nginx/sites-available/default; "
            "}; "
            "restore_ssh() { "
            "  [ -f \"$TMP_BAK/99-hardening.conf\" ] && cp -a \"$TMP_BAK/99-hardening.conf\" /etc/ssh/sshd_config.d/99-hardening.conf || rm -f /etc/ssh/sshd_config.d/99-hardening.conf; "
            "}; "
            "trap 'rm -rf \"$TMP_BAK\"' EXIT; "
            "[ -f /etc/nginx/conf.d/00-library-agent-security.conf ] && cp -a /etc/nginx/conf.d/00-library-agent-security.conf \"$TMP_BAK/00-sec.conf\" || true; "
            "[ -f /etc/nginx/sites-available/default ] && cp -a /etc/nginx/sites-available/default \"$TMP_BAK/default\" || true; "
            f"install -m 644 {q_dir}/deploy/nginx/00-library-agent-security.conf /etc/nginx/conf.d/00-library-agent-security.conf; "
            f"install -m 644 {q_dir}/deploy/nginx/library-agent.conf /etc/nginx/sites-available/default; "
            "if ! nginx -t; then restore_nginx; exit 1; fi; "
            "systemctl reload nginx; "
            "if [ -d /etc/fail2ban/jail.d ]; then "
            f"  install -m 644 {q_dir}/deploy/fail2ban/filter.d/nginx-bad-probe.conf /etc/fail2ban/filter.d/nginx-bad-probe.conf; "
            f"  install -m 644 {q_dir}/deploy/fail2ban/jail.d/library-agent.conf /etc/fail2ban/jail.d/library-agent.conf; "
            "  systemctl restart fail2ban; "
            "fi; "
            "if [ -d /etc/ssh/sshd_config.d ]; then "
            "  [ -f /etc/ssh/sshd_config.d/99-hardening.conf ] && cp -a /etc/ssh/sshd_config.d/99-hardening.conf \"$TMP_BAK/99-hardening.conf\" || true; "
            f"  install -m 644 {q_dir}/deploy/ssh/99-hardening.conf /etc/ssh/sshd_config.d/99-hardening.conf; "
            "  if ! sshd -t; then restore_ssh; exit 1; fi; "
            "  systemctl reload ssh || systemctl reload sshd || true; "
            "fi"
        )
        print("→ 同步并校验服务器安全基础设施配置 (Nginx / Fail2ban / SSH，含失败自动回滚)...")
        subprocess.run(["ssh", host, infra_cmd], check=True)

    verify_cmd = (
        f"systemctl restart {service} && sleep 2 && "
        f"systemctl is-active {service} && "
        "curl -fsS http://127.0.0.1:8000/api/health && echo '' && "
        "OUR_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/our) && "
        "EVO_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/evolution) && "
        "EVO_API_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/evolution/reports) && "
        "SETTING_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/setting) && "
        "READ_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/evolution/summary) && "
        "WRITE_CODE=$(curl -sS -o /dev/null -w '%{http_code}' -X PUT "
        "-H 'Content-Type: application/json' -d '{\"guidance\":\"probe\"}' "
        "http://127.0.0.1:8000/api/evolution/feedback/__auth_probe__/guidance) && "
        "SETTING_ADMIN_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/settings/admin) && "
        "OPENAPI_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/openapi.json) && "
        "ROBOTS_CODE=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/robots.txt) && "
        "CSRF_CODE=$(curl -sS -o /dev/null -w '%{http_code}' -X POST "
        "-H 'Origin: https://evil.example' http://127.0.0.1:8000/api/replay/pause) && "
        "HDRS=$(curl -sS -D - -o /dev/null http://127.0.0.1:8000/staff) && "
        "echo \"$HDRS\" | grep -qi '^x-frame-options: *DENY' && "
        "echo \"$HDRS\" | grep -qi '^content-security-policy:.*script-src' && "
        "echo \"our_code=${OUR_CODE} evo_code=${EVO_CODE} evo_api_code=${EVO_API_CODE} setting_code=${SETTING_CODE} readonly_summary_code=${READ_CODE} "
        "unauth_write_code=${WRITE_CODE} unauth_setting_admin_code=${SETTING_ADMIN_CODE} "
        "openapi_code=${OPENAPI_CODE} robots_code=${ROBOTS_CODE} csrf_code=${CSRF_CODE}\" && "
        "test \"${OUR_CODE}\" = '200' && test \"${EVO_CODE}\" = '200' && test \"${EVO_API_CODE}\" = '200' && test \"${SETTING_CODE}\" = '200' && "
        "test \"${READ_CODE}\" = '200' && test \"${WRITE_CODE}\" = '401' && "
        "test \"${SETTING_ADMIN_CODE}\" = '401' && test \"${OPENAPI_CODE}\" = '404' && "
        "test \"${ROBOTS_CODE}\" = '200' && test \"${CSRF_CODE}\" = '403'"
    )
    print(f"→ 重启 {service} 并校验健康与鉴权...")
    subprocess.run(["ssh", host, verify_cmd], check=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hard-gated deployment script for library-agent.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    parser.add_argument("--service", default=DEFAULT_SERVICE)
    parser.add_argument("--check-only", action="store_true", help="仅检查云端自进化队列并输出结果")
    parser.add_argument(
        "--include-data-cleaned",
        action="store_true",
        help="同步 data/cleaned/ 与 data/cleaned_ai_restore/ 视觉推理缓存",
    )
    parser.add_argument(
        "--skip-dirty-check",
        action="store_true",
        help="跳过本地未提交改动检查（默认开启以防误发在途代码）",
    )
    parser.add_argument(
        "--apply-infra",
        action="store_true",
        help="同步并应用 deploy/ 中的 Nginx、Fail2ban 与 SSH 加固配置",
    )
    parser.add_argument(
        "--allow-pending-reason",
        default="",
        help="仅在用户本轮明确授权跳过 PENDING 阻断时填写具体原因",
    )
    args = parser.parse_args(argv)

    # Gate 1: Remote self-evolution queue check (always executed first)
    payload = fetch_remote_evolution_payload(args.host, args.remote_dir)
    counts = payload.get("counts") or {}
    fp_c = counts.get("false_positives") or {}
    fb_c = counts.get("user_feedback") or {}
    print(
        f"[自进化队列] 误报工单: PENDING={fp_c.get('PENDING', 0)} / NEEDS_HUMAN={fp_c.get('NEEDS_HUMAN', 0)} "
        f"/ RESOLVED={fp_c.get('RESOLVED', 0)} / TOTAL={fp_c.get('TOTAL', 0)}"
    )
    print(
        f"[自进化队列] 用户反馈: PENDING={fb_c.get('PENDING', 0)} / NEEDS_HUMAN={fb_c.get('NEEDS_HUMAN', 0)} "
        f"/ RESOLVED={fb_c.get('RESOLVED', 0)} / TOTAL={fb_c.get('TOTAL', 0)}"
    )

    pending_items = parse_remote_evolution_payload(payload)
    allowed, msg = evaluate_evolution_gate(
        pending_items, allow_pending_reason=args.allow_pending_reason
    )
    print(msg)
    if not allowed:
        return 2
    if args.check_only:
        return 0

    # Gate 2: Local clean git tree check on synced paths
    if not args.skip_dirty_check:
        dirty = find_dirty_sync_paths(REPO_ROOT, [*SYNC_DIRS, *SYNC_FILES])
        if dirty:
            print("❌ 部署已阻断：以下待同步路径存在未提交的本地改动，请先提交或清理后再部署：")
            for line in dirty:
                print(f"  {line}")
            return 3

    # Gate 3: Safe sync + restart + live verification
    run_rsync_and_restart(
        repo_root=REPO_ROOT,
        host=args.host,
        remote_dir=args.remote_dir,
        service=args.service,
        include_data_cleaned=args.include_data_cleaned,
        apply_infra=args.apply_infra,
    )
    print("✅ 部署完成，服务健康检查与内部鉴权门禁均已通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
