from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence


_STATUS_CLASS = {
    "RESOLVED": "ok",
    "NEEDS_HUMAN": "warn",
    "REJECTED": "muted",
    "PENDING": "info",
}
_CATEGORY_LABEL = {
    "BUG": ("Bug 反馈", "cat-bug"),
    "FEATURE": ("功能建议", "cat-feature"),
    "UX": ("体验优化", "cat-ux"),
}
_ROLE_LABEL = {
    "reader": "读者",
    "librarian": "馆员",
    "visitor": "体验者",
}
_SAFE_CSS_COLOR_RE = re.compile(r"^(#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20})$")
SAFE_REPORT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.html$")
_REPORT_TS_RE = re.compile(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")
_HTML_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
_HTML_KPI_RE = re.compile(
    r'<div class="kpi"><div class="lbl">(.*?)</div><div class="val"[^>]*>(.*?)</div></div>',
    re.IGNORECASE | re.DOTALL,
)
_HTML_ANY_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script\s*>", re.IGNORECASE | re.DOTALL)
_HTML_GUIDANCE_BOX_RE = re.compile(
    r'<div class="guidance-box">(?:<div[^>]*>.*?</div>\s*)*</div>',
    re.IGNORECASE | re.DOTALL,
)
_HTML_ROLE_CONTACT_RE = re.compile(
    r'(<td><b>(?:读者|馆员|体验者|[^<]{1,20})</b>)\s*·\s*[^<]+(?=<div class="anom-tag">|</td>)',
    re.IGNORECASE,
)
_HTML_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def is_safe_report_filename(filename: str) -> bool:
    """Strictly allow flat safe .html report filenames (blocks path traversal / hidden files)."""
    if not isinstance(filename, str):
        return False
    if "/" in filename or "\\" in filename or ".." in filename:
        return False
    return bool(SAFE_REPORT_FILENAME_RE.fullmatch(filename))


def resolve_report_path(reports_dir: Path, filename: str) -> Optional[Path]:
    """Resolve a safe report filename inside `reports_dir`, rejecting symlinks and escapes."""
    if not is_safe_report_filename(filename):
        return None
    try:
        base_resolved = reports_dir.resolve()
        candidate = reports_dir / filename
        if candidate.is_symlink() or not candidate.is_file():
            return None
        resolved = candidate.resolve()
        if resolved.parent != base_resolved:
            return None
        return resolved
    except OSError:
        return None


def _parse_report_meta(path: Path) -> Optional[dict[str, object]]:
    """Read only the leading header slice (up to 64 KiB) to extract title/KPIs without loading MBs of base64 images."""
    try:
        stat = path.stat()
        with path.open("rb") as fh:
            head_text = fh.read(65536).decode("utf-8", errors="ignore")
    except OSError:
        return None

    def _clean(raw: str) -> str:
        return html.unescape(_HTML_TAG_STRIP_RE.sub("", raw)).strip()

    title = ""
    m_h1 = _HTML_H1_RE.search(head_text)
    if m_h1:
        title = _clean(m_h1.group(1))
    if not title:
        m_title = _HTML_TITLE_RE.search(head_text)
        if m_title:
            title = _clean(m_title.group(1))
    if not title:
        title = path.stem

    kpis: list[dict[str, str]] = []
    for m_kpi in _HTML_KPI_RE.finditer(head_text):
        lbl = _clean(m_kpi.group(1))
        val = _clean(m_kpi.group(2))
        if lbl and val:
            kpis.append({"label": lbl, "value": val})
        if len(kpis) >= 8:
            break

    m_ts = _REPORT_TS_RE.search(path.name)
    if m_ts:
        generated_at = f"{m_ts.group(1)}-{m_ts.group(2)}-{m_ts.group(3)} {m_ts.group(4)}:{m_ts.group(5)}:{m_ts.group(6)}"
        sort_key = f"{m_ts.group(1)}{m_ts.group(2)}{m_ts.group(3)}{m_ts.group(4)}{m_ts.group(5)}{m_ts.group(6)}"
    else:
        dt = datetime.fromtimestamp(stat.st_mtime).astimezone()
        generated_at = dt.strftime("%Y-%m-%d %H:%M:%S")
        sort_key = dt.strftime("%Y%m%d%H%M%S")

    return {
        "filename": path.name,
        "title": title,
        "generated_at": generated_at,
        "size_bytes": int(stat.st_size),
        "url": f"/evolution/{path.name}",
        "kpis": kpis,
        "_sort_key": sort_key,
    }


def list_evolution_reports(
    reports_dir: Path,
    *,
    linked_counts: Optional[dict[str, int]] = None,
) -> list[dict[str, object]]:
    """List all valid self-evolution HTML reports in `reports_dir`, newest first."""
    try:
        if not reports_dir.exists() or not reports_dir.is_dir():
            return []
        entries = list(reports_dir.iterdir())
    except OSError:
        return []
    counts = linked_counts or {}
    items: list[dict[str, object]] = []
    for p in entries:
        if not is_safe_report_filename(p.name):
            continue
        resolved = resolve_report_path(reports_dir, p.name)
        if resolved is None:
            continue
        meta = _parse_report_meta(resolved)
        if meta is None:
            continue
        meta["linked_count"] = int(counts.get(p.name, 0))
        items.append(meta)
    items.sort(key=lambda it: (str(it.get("_sort_key", "")), str(it.get("filename", ""))), reverse=True)
    for it in items:
        it.pop("_sort_key", None)
    return items


def prepare_online_report_html(
    raw_html: str,
    filename: str,
    *,
    redact_internal: bool = False,
    hidden_ids: Optional[set[str]] = None,
    readonly_view: bool = False,
) -> str:
    """Adapt an offline standalone HTML report for strict CSP (`script-src 'self'`) online serving.

    - Unconditionally strips all `<script>` blocks and injects same-origin `/evolution-report-lightbox.js?v=1`
      so browsers keep full image lightbox zoom without relaxing strict CSP.
    - When `redact_internal` is True (anonymous or `?view=readonly`), redacts `<div class="guidance-box">`,
      user `contact` text, and table rows whose IDs are marked `hidden_from_readonly`.
    - Injects a compact navigation bar back to `/evolution` and `/our`.
    """
    cleaned = _HTML_ANY_SCRIPT_RE.sub("", raw_html)
    if redact_internal:
        cleaned = _HTML_GUIDANCE_BOX_RE.sub("", cleaned)
        cleaned = _HTML_ROLE_CONTACT_RE.sub(r"\1", cleaned)
        if hidden_ids:
            escaped_tokens = tuple(f"<small>{html.escape(hid)}</small>" for hid in hidden_ids if hid)
            if escaped_tokens:
                cleaned = _HTML_TR_RE.sub(
                    lambda m: "" if any(tok in m.group(0) for tok in escaped_tokens) else m.group(0),
                    cleaned,
                )

    evo_href = "/evolution?view=readonly" if readonly_view else "/evolution"
    our_href = "/our?view=readonly" if readonly_view else "/our"
    nav_bar = (
        '<div class="evo-online-nav" style="position:sticky;top:0;z-index:200;display:flex;'
        'align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;'
        'padding:10px 16px;margin:-18px -20px 18px;background:rgba(255,255,255,0.94);'
        'backdrop-filter:blur(8px);border-bottom:1px solid #e2e8f0;font-size:13px;">'
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<a href="{evo_href}" style="display:inline-flex;align-items:center;gap:4px;'
        'padding:5px 11px;border-radius:8px;background:#9e1b32;color:#fff;'
        'text-decoration:none;font-weight:600;">← 全部自进化报告</a>'
        f'<a href="{our_href}" style="display:inline-flex;align-items:center;gap:4px;'
        'padding:5px 11px;border-radius:8px;border:1px solid #cbd5e1;background:#fff;'
        'color:#0f172a;text-decoration:none;font-weight:600;">自进化工作台 (/our)</a>'
        '<a href="/staff" style="display:inline-flex;align-items:center;gap:4px;'
        'padding:5px 11px;border-radius:8px;border:1px solid #cbd5e1;background:#fff;'
        'color:#475569;text-decoration:none;">馆员工作台</a>'
        "</div>"
        f'<span style="font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#64748b;">{html.escape(filename)}</span>'
        "</div>"
    )
    body_open = re.search(r"<body[^>]*>", cleaned, flags=re.IGNORECASE)
    if body_open:
        cleaned = cleaned[: body_open.end()] + "\n" + nav_bar + cleaned[body_open.end() :]
    else:
        cleaned = nav_bar + cleaned

    companion_css = '<link rel="stylesheet" href="/tour-companion.css?v=1" />'
    head_close = re.search(r"</head>", cleaned, flags=re.IGNORECASE)
    if head_close:
        cleaned = cleaned[: head_close.start()] + companion_css + "\n" + cleaned[head_close.start() :]
    else:
        cleaned = companion_css + "\n" + cleaned

    ext_script = (
        '<script src="/evolution-report-lightbox.js?v=1"></script>\n'
        '<script src="/tour-companion.js?v=2"></script>'
    )
    body_closes = list(re.finditer(r"</body>", cleaned, flags=re.IGNORECASE))
    if body_closes:
        pos = body_closes[-1].start()
        cleaned = cleaned[:pos] + ext_script + "\n" + cleaned[pos:]
    else:
        cleaned = cleaned + "\n" + ext_script
    return cleaned


@dataclass
class EvolutionKpi:
    label: str
    value: str
    color: Optional[str] = None


@dataclass
class EvolutionReportItem:
    ticket_id: str
    report_id: str
    seat_id: str
    frame_index: int
    replay_timestamp: str
    reject_reason: str
    status: str
    root_cause_and_fix: str
    verification_lines: list[str] = field(default_factory=list)
    anomaly_label: str = ""
    evidence_image_bytes: Optional[bytes] = None
    evidence_caption: str = "原工单证据照"
    after_image_bytes: Optional[bytes] = None
    after_caption: str = "优化后复验图"
    extra_images: list[tuple[bytes, str]] = field(default_factory=list)
    trust_level: str = "EXTERNAL"
    internal_guidance: str = ""


@dataclass
class FeedbackEvolutionReportItem:
    feedback_id: str
    category: str
    title: str
    description: str
    submitted_at: str
    status: str
    analysis_and_action: str
    reporter_role: str = "visitor"
    contact: str = ""
    context_summary: str = ""
    verification_lines: list[str] = field(default_factory=list)
    attachments: list[tuple[bytes, str]] = field(default_factory=list)
    after_images: list[tuple[bytes, str]] = field(default_factory=list)
    trust_level: str = "EXTERNAL"
    internal_guidance: str = ""


def _to_image_data_uri(raw: Optional[bytes]) -> Optional[str]:
    if not raw:
        return None
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _render_photo_cards(
    images: Sequence[tuple[Optional[bytes], str, str]],
    empty_label: str = "无附带图片",
) -> str:
    cards: list[str] = []
    for raw, caption, alt_prefix in images:
        uri = _to_image_data_uri(raw)
        if not uri:
            continue
        cap = html.escape(caption)
        alt = html.escape(f"{alt_prefix} {caption}".strip())
        cards.append(
            f'<figure class="photo-card">'
            f'<img class="ev-img" src="{uri}" alt="{alt}" data-caption="{alt}" />'
            f'<figcaption title="{cap}">{cap}</figcaption>'
            f"</figure>"
        )
    if not cards:
        return f'<div class="photo-empty">{html.escape(empty_label)}</div>'
    return '<div class="photo-pair">' + "".join(cards) + "</div>"


def _render_fp_photo_cell(item: EvolutionReportItem) -> str:
    alt_prefix = f"{item.ticket_id} {item.seat_id} Frame #{item.frame_index:03d}"
    imgs: list[tuple[Optional[bytes], str, str]] = []
    if item.evidence_image_bytes:
        imgs.append((item.evidence_image_bytes, (item.evidence_caption or "").strip() or "原工单证据照", alt_prefix))
    for idx, (raw, cap) in enumerate(item.extra_images, start=1):
        imgs.append((raw, (cap or "").strip() or f"馆员补充图 #{idx}", alt_prefix))
    if item.after_image_bytes:
        imgs.append((item.after_image_bytes, (item.after_caption or "").strip() or "优化后复验图", alt_prefix))
    return _render_photo_cards(imgs, empty_label="无工单照片")


def _render_feedback_photo_cell(item: FeedbackEvolutionReportItem) -> str:
    alt_prefix = f"{item.feedback_id} {item.title}"
    imgs: list[tuple[Optional[bytes], str, str]] = []
    for idx, (raw, cap) in enumerate(item.attachments, start=1):
        imgs.append((raw, (cap or "").strip() or f"用户截图 #{idx}", alt_prefix))
    for idx, (raw, cap) in enumerate(item.after_images, start=1):
        imgs.append((raw, (cap or "").strip() or f"实现效果 #{idx}", alt_prefix))
    return _render_photo_cards(imgs, empty_label="无附带截图")


def _render_guidance_block(guidance: str) -> str:
    text = (guidance or "").strip()
    if not text:
        return ""
    return (
        '<div class="guidance-box">'
        '<div class="guidance-title">内部处理建议</div>'
        f'<div class="pre-text">{html.escape(text)}</div>'
        "</div>"
    )


def render_evolution_report_html(
    *,
    title: str,
    items: Sequence[EvolutionReportItem] = (),
    feedback_items: Sequence[FeedbackEvolutionReportItem] = (),
    kpis: Optional[Sequence[EvolutionKpi]] = None,
    source: str = "10.116.1.99:/opt/library-agent/data/evolution/",
    generated_at: Optional[datetime] = None,
    notes: Optional[Iterable[str]] = None,
) -> str:
    """Render a standalone dual-channel self-evolution HTML report with inline base64 photos."""
    ts = generated_at or datetime.now().astimezone()
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
    ts_compact = ts.strftime("%Y%m%d_%H%M%S")

    if kpis is None:
        all_statuses = [it.status for it in items] + [fb.status for fb in feedback_items]
        total = len(all_statuses)
        resolved = sum(1 for s in all_statuses if s == "RESOLVED")
        needs_human = sum(1 for s in all_statuses if s == "NEEDS_HUMAN")
        rejected = sum(1 for s in all_statuses if s == "REJECTED")
        if items and feedback_items:
            total_val = f"{total} 条（误报 {len(items)} · 建议/Bug {len(feedback_items)}）"
            total_lbl = "本次排查自进化队列"
        elif feedback_items:
            total_val = f"{total} 条"
            total_lbl = "本次排查建议 / Bug 反馈"
        elif items:
            total_val = f"{total} 条"
            total_lbl = "本次排查 PENDING 误报"
        else:
            total_val = "0 条"
            total_lbl = "本次排查自进化队列"
        kpis = [
            EvolutionKpi(total_lbl, total_val),
            EvolutionKpi("已自动实现/修复（RESOLVED）", f"{resolved} / {total}", color="#166534"),
            EvolutionKpi("待人工决策（NEEDS_HUMAN）", f"{needs_human} 条", color="#b45309"),
            EvolutionKpi("不合理/返回审阅（REJECTED）", f"{rejected} 条", color="#475569"),
        ]

    kpi_cards: list[str] = []
    for k in kpis:
        style_attr = ""
        if k.color and _SAFE_CSS_COLOR_RE.match(k.color.strip()):
            style_attr = f' style="color:{html.escape(k.color.strip())};"'
        kpi_cards.append(
            f'<div class="kpi"><div class="lbl">{html.escape(k.label)}</div>'
            f'<div class="val"{style_attr}>{html.escape(k.value)}</div></div>'
        )
    kpi_html = "\n    ".join(kpi_cards)

    sections_html: list[str] = []

    if items:
        rows_html: list[str] = []
        for it in items:
            badge_cls = _STATUS_CLASS.get(it.status, "info")
            ver_html = "<br>".join(f"<code>{html.escape(line)}</code>" for line in it.verification_lines) or "-"
            anom_html = f'<div class="anom-tag">{html.escape(it.anomaly_label)}</div>' if it.anomaly_label else ""
            trust_html = (
                '<span class="trust-badge trust-internal">内部通道</span>'
                if it.trust_level == "INTERNAL"
                else '<span class="trust-badge trust-external">外部访客</span>'
            )
            guidance_html = _render_guidance_block(it.internal_guidance)
            rows_html.append(
                f"""    <tr>
      <td><code>{html.escape(it.ticket_id)}</code> {trust_html}<br><small>{html.escape(it.report_id)}</small>{anom_html}</td>
      <td><b>{html.escape(it.seat_id)}</b><br><small>Frame #{it.frame_index:03d}<br>({html.escape(it.replay_timestamp)})</small></td>
      <td>{_render_fp_photo_cell(it)}</td>
      <td><div class="pre-text">{html.escape(it.reject_reason)}</div>{guidance_html}</td>
      <td><span class="badge {badge_cls}">{html.escape(it.status)}</span></td>
      <td class="pre-text">{html.escape(it.root_cause_and_fix)}</td>
      <td>{ver_html}</td>
    </tr>"""
            )
        sec_heading = (
            f'<h2 class="sec-title">一、馆员工单误报驳回排查（{len(items)} 条）</h2>'
            if feedback_items
            else ""
        )
        sections_html.append(
            f"""  {sec_heading}
  <div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th style="width:14%">工单 / 报告 ID</th>
        <th style="width:11%">座位与帧号</th>
        <th style="width:20%">工单证据与补充图</th>
        <th style="width:15%">馆员误报原因</th>
        <th style="width:7%">结论</th>
        <th style="width:22%">根因定位与优化方案</th>
        <th style="width:11%">复验结果</th>
      </tr>
    </thead>
    <tbody>
{chr(10).join(rows_html)}
    </tbody>
  </table>
  </div>"""
        )

    if feedback_items:
        fb_rows_html: list[str] = []
        for fb in feedback_items:
            badge_cls = _STATUS_CLASS.get(fb.status, "info")
            cat_label, cat_cls = _CATEGORY_LABEL.get(fb.category, (fb.category, "cat-ux"))
            role_label = _ROLE_LABEL.get(fb.reporter_role, fb.reporter_role)
            contact_part = f" · {html.escape(fb.contact)}" if fb.contact else ""
            ctx_html = f'<div class="anom-tag">{html.escape(fb.context_summary)}</div>' if fb.context_summary else ""
            ver_html = "<br>".join(f"<code>{html.escape(line)}</code>" for line in fb.verification_lines) or "-"
            trust_html = (
                '<span class="trust-badge trust-internal">内部通道</span>'
                if fb.trust_level == "INTERNAL"
                else '<span class="trust-badge trust-external">外部访客</span>'
            )
            guidance_html = _render_guidance_block(fb.internal_guidance)
            fb_rows_html.append(
                f"""    <tr>
      <td><span class="cat-badge {cat_cls}">{html.escape(cat_label)}</span> {trust_html}<br><small>{html.escape(fb.feedback_id)}</small><br><small>{html.escape(fb.submitted_at)}</small></td>
      <td><b>{html.escape(role_label)}</b>{contact_part}{ctx_html}</td>
      <td>{_render_feedback_photo_cell(fb)}</td>
      <td><b>{html.escape(fb.title)}</b><div class="pre-text" style="margin-top:4px">{html.escape(fb.description)}</div>{guidance_html}</td>
      <td><span class="badge {badge_cls}">{html.escape(fb.status)}</span></td>
      <td class="pre-text">{html.escape(fb.analysis_and_action)}</td>
      <td>{ver_html}</td>
    </tr>"""
            )
        sec_heading = (
            f'<h2 class="sec-title">{"二、" if items else ""}用户建议 / Bug 反馈排查（{len(feedback_items)} 条）</h2>'
        )
        sections_html.append(
            f"""  {sec_heading}
  <div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th style="width:14%">类型 / 反馈 ID</th>
        <th style="width:12%">提交角色与上下文</th>
        <th style="width:19%">附带截图 / 效果图</th>
        <th style="width:18%">用户建议或 Bug 描述</th>
        <th style="width:7%">结论</th>
        <th style="width:20%">Agent 研判与实现/退回说明</th>
        <th style="width:10%">验证结果</th>
      </tr>
    </thead>
    <tbody>
{chr(10).join(fb_rows_html)}
    </tbody>
  </table>
  </div>"""
        )

    if not sections_html:
        sections_html.append('<div class="note">本次检查未发现待处理的误报工单或用户建议/Bug 反馈。</div>')

    notes_blocks = "\n  ".join(
        f'<div class="note">{html.escape(n)}</div>' for n in (notes or []) if n.strip()
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{html.escape(title)} ({ts_compact})</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; margin: 28px auto; max-width: 1480px; color: #0f172a; background: #f8fafc; padding: 0 20px 40px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #9e1b32; }}
  .sec-title {{ margin: 24px 0 10px; font-size: 17px; color: #0f172a; }}
  .sub {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .table-wrap {{ overflow-x: auto; border-radius: 10px; border: 1px solid #e2e8f0; background: #fff; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
  .pre-text {{ white-space: pre-line; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; white-space: nowrap; }}
  tr:last-child td {{ border-bottom: none; }}
  .badge, .cat-badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .badge.muted {{ background: #e2e8f0; color: #334155; }}
  .badge.info {{ background: #dbeafe; color: #1e40af; }}
  .cat-bug {{ background: #fee2e2; color: #b91c1c; }}
  .cat-feature {{ background: #e0e7ff; color: #3730a3; }}
  .cat-ux {{ background: #dcfce7; color: #166534; }}
  .trust-badge {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px; font-weight: 700; white-space: nowrap; vertical-align: middle; }}
  .trust-internal {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .trust-external {{ background: #f1f5f9; color: #475569; }}
  .guidance-box {{ margin-top: 8px; padding: 8px 10px; border-radius: 6px; background: #eff6ff; border: 1px solid #bfdbfe; border-left: 3px solid #2563eb; color: #1e3a8a; font-size: 12px; line-height: 1.5; overflow-wrap: anywhere; }}
  .guidance-title {{ font-weight: 700; margin-bottom: 3px; color: #1d4ed8; font-size: 11.5px; }}
  .anom-tag {{ margin-top: 6px; font-size: 11px; color: #64748b; }}
  .photo-pair {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: flex-start; }}
  .photo-card {{ margin: 0; text-align: center; }}
  .photo-card figcaption {{ font-size: 11px; color: #64748b; margin-top: 4px; max-width: 118px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .ev-img {{ width: 118px; height: 92px; object-fit: cover; border-radius: 6px; border: 1px solid #cbd5e1; cursor: zoom-in; background: #0f172a; display: block; transition: transform .15s ease, box-shadow .15s ease; }}
  .ev-img:hover {{ transform: scale(1.03); box-shadow: 0 4px 12px rgba(15, 23, 42, .18); }}
  .photo-empty {{ width: 118px; height: 64px; border-radius: 6px; border: 1px dashed #cbd5e1; color: #94a3b8; font-size: 12px; display: flex; align-items: center; justify-content: center; }}
  .note {{ margin-top: 16px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 10px; padding: 14px 16px; font-size: 13px; color: #78350f; line-height: 1.6; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-size: 12px; }}
  small {{ color: #64748b; word-break: break-all; }}
  .lightbox {{ position: fixed; inset: 0; background: rgba(15, 23, 42, .82); display: none; align-items: center; justify-content: center; flex-direction: column; z-index: 999; padding: 24px; cursor: zoom-out; }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 90vw; max-height: 82vh; border-radius: 8px; box-shadow: 0 20px 50px rgba(0, 0, 0, .5); background: #000; }}
  .lightbox .lb-cap {{ color: #f8fafc; margin-top: 12px; font-size: 14px; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="sub">生成时间：{ts_str} · 来源服务器：<code>{html.escape(source)}</code> · 点击图片可放大查看</div>
  <div class="kpi-grid">
    {kpi_html}
  </div>
{chr(10).join(sections_html)}
  {notes_blocks}
  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <img id="lb-img" src="" alt="" />
    <div class="lb-cap" id="lb-cap"></div>
  </div>
  <script>
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lb-img");
    const lbCap = document.getElementById("lb-cap");
    document.querySelectorAll("img.ev-img").forEach((img) => {{
      img.addEventListener("click", () => {{
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        lbCap.textContent = img.dataset.caption || img.alt || "";
        lb.classList.add("open");
      }});
    }});
    lb.addEventListener("click", () => lb.classList.remove("open"));
    document.addEventListener("keydown", (e) => {{
      if (e.key === "Escape") lb.classList.remove("open");
    }});
  </script>
</body>
</html>
"""


def open_html_in_chrome(path: Path, browser: str = "Google Chrome") -> bool:
    """Open a local HTML report in Google Chrome on macOS (falling back to default browser)."""
    abs_path = Path(path).resolve()
    if sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["open", "-a", browser, str(abs_path)],
                check=False,
                timeout=10,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                return True
            fallback = subprocess.run(
                ["open", str(abs_path)],
                check=False,
                timeout=10,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return fallback.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        return bool(webbrowser.open(abs_path.as_uri()))
    except (OSError, webbrowser.Error):
        return False


def write_evolution_report(
    *,
    title: str,
    items: Sequence[EvolutionReportItem] = (),
    feedback_items: Sequence[FeedbackEvolutionReportItem] = (),
    report_dir: Path,
    kpis: Optional[Sequence[EvolutionKpi]] = None,
    source: str = "10.116.1.99:/opt/library-agent/data/evolution/",
    generated_at: Optional[datetime] = None,
    notes: Optional[Iterable[str]] = None,
    output_path: Optional[Path] = None,
    auto_open: bool = True,
    browser: str = "Google Chrome",
) -> Path:
    """Write a timestamped HTML evolution report and optionally open it in Google Chrome."""
    ts = generated_at or datetime.now().astimezone()
    out_path = Path(output_path) if output_path is not None else (
        Path(report_dir) / f"evolution_report_{ts.strftime('%Y%m%d_%H%M%S')}.html"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_evolution_report_html(
        title=title,
        items=items,
        feedback_items=feedback_items,
        kpis=kpis,
        source=source,
        generated_at=ts,
        notes=notes,
    )
    out_path.write_text(content, encoding="utf-8")
    if auto_open:
        open_html_in_chrome(out_path, browser=browser)
    return out_path
