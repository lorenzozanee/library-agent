from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

EXCEL_EPOCH = datetime(1899, 12, 30)
XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def excel_serial_to_datetime(value: str | float | None) -> datetime | None:
    """Convert an Excel serial date number (or ISO string) to exact-second datetime."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        days = float(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return datetime.fromisoformat(text)
    total_seconds = round(days * 86400)
    return EXCEL_EPOCH + timedelta(seconds=total_seconds)


def read_first_xlsx_sheet(path: Path) -> tuple[list[str], list[list[str | None]]]:
    """Read the first worksheet of an .xlsx file using only Python stdlib."""
    with zipfile.ZipFile(path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("s:si", XLSX_NS):
                text = "".join(
                    t.text or ""
                    for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                )
                shared_strings.append(text)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        first_sheet = wb_root.findall(".//s:sheet", XLSX_NS)[0]
        rel_id = first_sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]

        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels_root}
        target = rel_map[rel_id].lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"

        ws_root = ET.fromstring(zf.read(target))
        rows: list[list[str | None]] = []
        for row_el in ws_root.findall(".//s:sheetData/s:row", XLSX_NS):
            vals: list[str | None] = []
            for cell_el in row_el.findall("s:c", XLSX_NS):
                ref = cell_el.attrib.get("r", "")
                match = re.match(r"[A-Z]+", ref)
                if match:
                    col_idx = 0
                    for ch in match.group(0):
                        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
                    while len(vals) < col_idx - 1:
                        vals.append(None)

                cell_type = cell_el.attrib.get("t")
                v_el = cell_el.find("s:v", XLSX_NS)
                is_el = cell_el.find("s:is", XLSX_NS)
                if cell_type == "s" and v_el is not None and v_el.text is not None:
                    val: str | None = shared_strings[int(v_el.text)]
                elif cell_type == "inlineStr" and is_el is not None:
                    val = "".join(
                        t.text or ""
                        for t in is_el.iter(
                            "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
                        )
                    )
                elif v_el is not None:
                    val = v_el.text
                else:
                    val = None
                vals.append(val)
            rows.append(vals)

    if not rows:
        return [], []
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    return header, rows[1:]


def hash_user_id(raw_user_id: str, namespace: str) -> str:
    """One-way anonymized user_hash from student/staff ID (never stores plaintext PII)."""
    digest = hashlib.sha256(f"{namespace}:{raw_user_id.strip()}".encode("utf-8")).hexdigest()
    return f"U_{digest[:10]}"


def _cell(row: list[str | None], idx: int) -> str | None:
    if idx < 0 or idx >= len(row):
        return None
    val = row[idx]
    if val is None:
        return None
    text = str(val).strip()
    return text if text else None


def clean_c200_excels(
    reservation_xlsx: Path,
    gate_xlsx: Path,
    output_dir: Path,
    hash_namespace: str | None = None,
) -> dict[str, Any]:
    """Clean and anonymize C200 reservation & main-library gate Excels.

    Key guarantees:
    - Filters gate records strictly by student/staff ID (`学工号`), NOT by name,
      preventing false matches from different people sharing the same name.
    - Drops blank rows and non-successful gate attempts.
    - Strips all plaintext PII (name, student ID, department) from outputs.
    """
    ns = hash_namespace or os.environ.get("C200_ANON_NAMESPACE", "c200-replay-anon-v1")

    res_header, res_rows = read_first_xlsx_sheet(reservation_xlsx)
    res_col = {name: i for i, name in enumerate(res_header)}

    required_res_cols = [
        "申请人学工号",
        "座位名称",
        "提交时间",
        "预约开始时间",
        "预约结束时间",
        "预约真实结束时间",
    ]
    for col in required_res_cols:
        if col not in res_col:
            raise ValueError(f"Reservation Excel missing required column: {col}")

    raw_res_user_ids: set[str] = set()
    raw_res_names: set[str] = set()
    parsed_reservations: list[dict[str, Any]] = []
    skipped_res_rows = 0

    for row in res_rows:
        raw_uid = _cell(row, res_col["申请人学工号"])
        seat_id = _cell(row, res_col["座位名称"])
        submit_dt = excel_serial_to_datetime(_cell(row, res_col["提交时间"]))
        start_dt = excel_serial_to_datetime(_cell(row, res_col["预约开始时间"]))
        sched_end_dt = excel_serial_to_datetime(_cell(row, res_col["预约结束时间"]))
        real_end_dt = excel_serial_to_datetime(_cell(row, res_col["预约真实结束时间"]))

        if not (raw_uid and seat_id and submit_dt and start_dt and sched_end_dt):
            skipped_res_rows += 1
            continue

        raw_res_user_ids.add(raw_uid)
        if "申请人姓名" in res_col:
            raw_name = _cell(row, res_col["申请人姓名"])
            if raw_name:
                raw_res_names.add(raw_name)

        parsed_reservations.append(
            {
                "seat_id": seat_id,
                "user_hash": hash_user_id(raw_uid, ns),
                "space_name": _cell(row, res_col.get("空间名称", -1)) or "C200-东区（E）",
                "floor_name": _cell(row, res_col.get("楼层名称", -1)) or "主馆二楼",
                "submit_time": submit_dt.isoformat(),
                "start_time": start_dt.isoformat(),
                "scheduled_end_time": sched_end_dt.isoformat(),
                "real_end_time": (real_end_dt or sched_end_dt).isoformat(),
            }
        )

    parsed_reservations.sort(
        key=lambda r: (r["seat_id"], r["start_time"], r["submit_time"], r["user_hash"])
    )
    for idx, rec in enumerate(parsed_reservations, start=1):
        rec["reservation_token"] = f"R_20261029_{idx:03d}"

    gate_header, gate_rows = read_first_xlsx_sheet(gate_xlsx)
    gate_col = {name: i for i, name in enumerate(gate_header)}
    for col in ("学工号", "进出", "记录时间", "验证结果"):
        if col not in gate_col:
            raise ValueError(f"Gate Excel missing required column: {col}")

    parsed_gates: list[dict[str, Any]] = []
    matched_user_hashes: set[str] = set()
    skipped_blank_or_invalid_gate = 0
    skipped_failed_gate = 0
    excluded_same_name_false_positives = 0

    for row in gate_rows:
        raw_uid = _cell(row, gate_col["学工号"])
        direction = _cell(row, gate_col["进出"])
        event_dt = excel_serial_to_datetime(_cell(row, gate_col["记录时间"]))
        verify_result = _cell(row, gate_col["验证结果"])

        if not (raw_uid and direction and event_dt):
            skipped_blank_or_invalid_gate += 1
            continue
        if verify_result != "成功":
            skipped_failed_gate += 1
            continue
        if direction not in ("进入", "出去"):
            skipped_blank_or_invalid_gate += 1
            continue

        if raw_uid not in raw_res_user_ids:
            if "姓名" in gate_col:
                raw_name = _cell(row, gate_col["姓名"])
                if raw_name and raw_name in raw_res_names:
                    excluded_same_name_false_positives += 1
            continue

        user_hash = hash_user_id(raw_uid, ns)
        matched_user_hashes.add(user_hash)
        parsed_gates.append(
            {
                "user_hash": user_hash,
                "direction": "IN" if direction == "进入" else "OUT",
                "direction_cn": direction,
                "event_time": event_dt.isoformat(),
                "device_name": _cell(row, gate_col.get("设备名称", -1)) or "",
            }
        )

    parsed_gates.sort(key=lambda g: (g["event_time"], g["user_hash"], g["direction"]))

    seats = sorted({r["seat_id"] for r in parsed_reservations})
    summary = {
        "source_reservation_rows": len(res_rows),
        "cleaned_reservation_rows": len(parsed_reservations),
        "skipped_reservation_rows": skipped_res_rows,
        "unique_seats": len(seats),
        "seat_range": [seats[0], seats[-1]] if seats else [],
        "unique_reservation_users": len(raw_res_user_ids),
        "source_gate_rows": len(gate_rows),
        "cleaned_gate_rows": len(parsed_gates),
        "matched_gate_users": len(matched_user_hashes),
        "reservation_users_without_gate": len(raw_res_user_ids) - len(matched_user_hashes),
        "skipped_blank_or_invalid_gate_rows": skipped_blank_or_invalid_gate,
        "skipped_failed_gate_rows": skipped_failed_gate,
        "excluded_same_name_false_positive_gate_rows": excluded_same_name_false_positives,
        "pii_stripped": True,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "c200_reservations.json").write_text(
        json.dumps(parsed_reservations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "c200_gate_events.json").write_text(
        json.dumps(parsed_gates, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "c200_clean_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Clean and anonymize C200 reservation and gate Excel files."
    )
    parser.add_argument(
        "--reservations",
        type=Path,
        default=repo_root / "data/数据支撑/2026-10-29-C200东区座位预约记录.xlsx",
    )
    parser.add_argument(
        "--gates",
        type=Path,
        default=repo_root / "data/数据支撑/2026-10-29-主馆闸机记录.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "data/cleaned",
    )
    args = parser.parse_args()
    summary = clean_c200_excels(args.reservations, args.gates, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
