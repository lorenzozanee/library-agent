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
_SAFE_CSS_COLOR_RE = re.compile(r"^(#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20})$")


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


def _to_image_data_uri(raw: Optional[bytes]) -> Optional[str]:
    if not raw:
        return None
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _render_photo_cell(item: EvolutionReportItem) -> str:
    ev_uri = _to_image_data_uri(item.evidence_image_bytes)
    after_uri = _to_image_data_uri(item.after_image_bytes)
    if not ev_uri and not after_uri:
        return '<div class="photo-empty">无工单照片</div>'

    parts: list[str] = ['<div class="photo-pair">']
    if ev_uri:
        raw_cap = item.evidence_caption or "原工单证据照"
        cap = html.escape(raw_cap)
        alt = html.escape(f"{item.ticket_id} {item.seat_id} Frame #{item.frame_index:03d} {raw_cap}")
        parts.append(
            f'<figure class="photo-card">'
            f'<img class="ev-img" src="{ev_uri}" alt="{alt}" data-caption="{alt}" />'
            f"<figcaption>{cap}</figcaption>"
            f"</figure>"
        )
    if after_uri:
        raw_cap2 = item.after_caption or "优化后复验图"
        cap2 = html.escape(raw_cap2)
        alt2 = html.escape(f"{item.ticket_id} {item.seat_id} Frame #{item.frame_index:03d} {raw_cap2}")
        parts.append(
            f'<figure class="photo-card">'
            f'<img class="ev-img" src="{after_uri}" alt="{alt2}" data-caption="{alt2}" />'
            f"<figcaption>{cap2}</figcaption>"
            f"</figure>"
        )
    parts.append("</div>")
    return "".join(parts)


def render_evolution_report_html(
    *,
    title: str,
    items: Sequence[EvolutionReportItem],
    kpis: Optional[Sequence[EvolutionKpi]] = None,
    source: str = "10.116.1.99:/opt/library-agent/data/evolution/false_positive_reports/",
    generated_at: Optional[datetime] = None,
    notes: Optional[Iterable[str]] = None,
) -> str:
    """Render a standalone self-evolution HTML report with inline base64 ticket photos."""
    ts = generated_at or datetime.now().astimezone()
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
    ts_compact = ts.strftime("%Y%m%d_%H%M%S")

    if kpis is None:
        total = len(items)
        resolved = sum(1 for it in items if it.status == "RESOLVED")
        needs_human = sum(1 for it in items if it.status == "NEEDS_HUMAN")
        rejected = sum(1 for it in items if it.status == "REJECTED")
        kpis = [
            EvolutionKpi("本次排查 PENDING 误报", f"{total} 条"),
            EvolutionKpi("已优化修复（RESOLVED）", f"{resolved} / {total}", color="#166534"),
            EvolutionKpi("待人工决策（NEEDS_HUMAN）", f"{needs_human} 条", color="#b45309"),
            EvolutionKpi("不合理/误操作（REJECTED）", f"{rejected} 条", color="#475569"),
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

    rows_html: list[str] = []
    for it in items:
        badge_cls = _STATUS_CLASS.get(it.status, "info")
        ver_html = "<br>".join(f"<code>{html.escape(line)}</code>" for line in it.verification_lines) or "-"
        anom_html = f'<div class="anom-tag">{html.escape(it.anomaly_label)}</div>' if it.anomaly_label else ""
        rows_html.append(
            f"""    <tr>
      <td><code>{html.escape(it.ticket_id)}</code><br><small>{html.escape(it.report_id)}</small>{anom_html}</td>
      <td><b>{html.escape(it.seat_id)}</b><br><small>Frame #{it.frame_index:03d}<br>({html.escape(it.replay_timestamp)})</small></td>
      <td>{_render_photo_cell(it)}</td>
      <td class="pre-text">{html.escape(it.reject_reason)}</td>
      <td><span class="badge {badge_cls}">{html.escape(it.status)}</span></td>
      <td class="pre-text">{html.escape(it.root_cause_and_fix)}</td>
      <td>{ver_html}</td>
    </tr>"""
        )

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
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; margin: 28px auto; max-width: 1440px; color: #0f172a; background: #f8fafc; padding: 0 20px 40px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #9e1b32; }}
  .sub {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .table-wrap {{ overflow-x: auto; border-radius: 10px; border: 1px solid #e2e8f0; background: #fff; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
  .pre-text {{ white-space: pre-line; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; white-space: nowrap; }}
  tr:last-child td {{ border-bottom: none; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .badge.muted {{ background: #e2e8f0; color: #334155; }}
  .badge.info {{ background: #dbeafe; color: #1e40af; }}
  .anom-tag {{ margin-top: 6px; font-size: 11px; color: #64748b; }}
  .photo-pair {{ display: flex; gap: 8px; flex-wrap: nowrap; align-items: flex-start; }}
  .photo-card {{ margin: 0; text-align: center; }}
  .photo-card figcaption {{ font-size: 11px; color: #64748b; margin-top: 4px; white-space: nowrap; }}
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
  <div class="sub">生成时间：{ts_str} · 来源服务器：<code>{html.escape(source)}</code> · 点击工单照片可放大查看</div>
  <div class="kpi-grid">
    {kpi_html}
  </div>
  <div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th style="width:14%">工单 / 报告 ID</th>
        <th style="width:11%">座位与帧号</th>
        <th style="width:19%">工单证据照片</th>
        <th style="width:16%">馆员误报原因</th>
        <th style="width:7%">结论</th>
        <th style="width:22%">根因定位与优化方案</th>
        <th style="width:11%">复验结果</th>
      </tr>
    </thead>
    <tbody>
{chr(10).join(rows_html)}
    </tbody>
  </table>
  </div>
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
    items: Sequence[EvolutionReportItem],
    report_dir: Path,
    kpis: Optional[Sequence[EvolutionKpi]] = None,
    source: str = "10.116.1.99:/opt/library-agent/data/evolution/false_positive_reports/",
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
        kpis=kpis,
        source=source,
        generated_at=ts,
        notes=notes,
    )
    out_path.write_text(content, encoding="utf-8")
    if auto_open:
        open_html_in_chrome(out_path, browser=browser)
    return out_path
