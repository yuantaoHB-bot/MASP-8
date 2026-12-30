#!/usr/bin/env python3
"""Step 2: Safely merge ELISA Sheet1 (MASP1 & NCAN final values) into a dated CRF copy.

- NEVER modifies original 02_ThreeCenter_Prospective_V3_CRF_Master.xlsx or 03 elisa原始数据.xlsx.
- Reads ONLY Sheet1 of 03_elisa_sheet1_source_2026-12-30.xlsx (zero Sheet2-4 usage).
"""
from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CRF = ROOT / "04_数据与样本清单/临床实盘数据_只读/02_ThreeCenter_Prospective_V3_CRF_Master_2026-12-30.xlsx"
FROZEN_ELISA = ROOT / "04_数据与样本清单/临床实盘数据_只读/03_Elisa.xlsx"
MANIFEST = ROOT / "04_数据与样本清单/临床实盘数据_只读/manifest_clinical_sha256.tsv"

MERGED_XLSX = ROOT / "04_数据与样本清单/现场工具与清单/02_ThreeCenter_Prospective_V3_CRF_With_ELISA_2026-12-30.xlsx"
FROZEN_MERGED_XLSX = ROOT / "04_数据与样本清单/临床实盘数据_只读/02_ThreeCenter_Prospective_V3_CRF_With_ELISA_2026-12-30.xlsx"
CLEAN_TSV = ROOT / "05_实验与分析结果/临床基线与分诊_v3/clinical_clean_v3.tsv"
MERGED_TSV = ROOT / "05_实验与分析结果/临床基线与分诊_v3/clinical_elisa_merged_v3.tsv"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_manifest(file_path: Path, source_path: Path) -> None:
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    line = f"{file_path.name}\t{source_path}\t{sha256(file_path)}\t{file_path.stat().st_size}\t{ts}\n"
    with MANIFEST.open("a", encoding="utf-8") as f:
        f.write(line)


def main() -> None:
    # 1. Freeze 03_Elisa.xlsx read-only and log SHA-256 if not already logged
    FROZEN_ELISA.chmod(0o444)
    if FROZEN_ELISA.name not in MANIFEST.read_text(encoding="utf-8"):
        append_manifest(FROZEN_ELISA, FROZEN_ELISA)

    # 2. Load CRF & ELISA Sheet1 ONLY
    crf = pd.read_excel(RAW_CRF, sheet_name="临床补录表", header=1)
    el = pd.read_excel(FROZEN_ELISA, sheet_name="Sheet1")
    assert len(crf) == 1084 and len(el) == 1084, f"Row count mismatch: crf={len(crf)}, elisa={len(el)}"
    assert crf["study_id"].is_unique and el["study_id"].is_unique

    crf_t0 = pd.to_datetime(crf["t0"]).dt.strftime("%Y-%m-%d")
    el_t0 = pd.to_datetime(el["t0"]).dt.strftime("%Y-%m-%d")
    crf_key = pd.DataFrame({"study_id": crf["study_id"], "center": crf["center"], "cohort": crf["cohort"], "t0": crf_t0})
    el_key = pd.DataFrame({"study_id": el["study_id"], "center": el["center"], "cohort": el["cohort"], "t0": el_t0})
    m = crf_key.merge(el_key, on="study_id", suffixes=("_crf", "_el"), how="inner")
    assert len(m) == 1084, f"Exact ID merge mismatch: {len(m)}/1084"
    for col in ("center", "cohort", "t0"):
        n_diff = int((m[f"{col}_crf"] != m[f"{col}_el"]).sum())
        assert n_diff == 0, f"Mismatch on {col}: {n_diff}"

    el_map = el.set_index("study_id")
    for pcol in ("MASP1", "NCAN"):
        vals = el_map[pcol].astype(float)
        assert vals.notna().all() and (vals > 0).all(), f"Invalid values in {pcol}"

    # 3. Build dated merged Excel workbook preserving all original sheets, styles, and formulas
    wb = openpyxl.load_workbook(RAW_CRF, data_only=False)
    ws = wb["临床补录表"]

    teal = PatternFill("solid", start_color="1C656C")
    slate = PatternFill("solid", start_color="4A607A")
    e_bg = PatternFill("solid", start_color="EEF6F7")
    f_bg = PatternFill("solid", start_color="F2F4F7")
    thin = Side(border_style="thin", color="D0D7DE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    new_cols = [
        ("MASP1_plate", "MASP1板号", False, 11),
        ("MASP1_day", "MASP1检测日\n(YYYY-MM-DD)", False, 13),
        ("MASP1_status", "MASP1状态", False, 12),
        ("MASP1", "MASP1\n(ng/mL)", False, 11),
        ("NCAN_plate", "NCAN板号", False, 11),
        ("NCAN_day", "NCAN检测日\n(YYYY-MM-DD)", False, 13),
        ("NCAN_status", "NCAN状态", False, 13),
        ("NCAN", "NCAN\n(ng/mL)", False, 11),
        ("log2_MASP1", "log2(MASP1)\n(自动)", True, 12),
        ("log2_NCAN", "log2(NCAN)\n(自动)", True, 12),
    ]
    start_col = 53  # BA
    for offset, (key, label, is_f, w) in enumerate(new_cols):
        ci = start_col + offset
        col_letter = openpyxl.utils.get_column_letter(ci)
        c1 = ws.cell(1, ci, label)
        c1.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        c1.fill = slate if is_f else teal
        c1.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c1.border = border

        c2 = ws.cell(2, ci, key)
        c2.font = Font(name="Arial", size=8, color="57606A")
        c2.fill = f_bg if is_f else e_bg
        c2.alignment = Alignment(horizontal="center", vertical="center")
        c2.border = border
        ws.column_dimensions[col_letter].width = w

    for r in range(3, 3 + 1084):
        sid = ws.cell(r, 1).value
        row_el = el_map.loc[sid]
        vals = [
            str(row_el["MASP1_plate"]),
            pd.to_datetime(row_el["MASP1_day"]).date(),
            str(row_el["MASP1_status"]),
            float(row_el["MASP1"]),
            str(row_el["NCAN_plate"]),
            pd.to_datetime(row_el["NCAN_day"]).date(),
            str(row_el["NCAN_status"]),
            float(row_el["NCAN"]),
            f'=IFERROR(IF(AND(COUNT(BD{r})=1,BD{r}>0),LOG(BD{r},2),""),"")',
            f'=IFERROR(IF(AND(COUNT(BH{r})=1,BH{r}>0),LOG(BH{r},2),""),"")',
        ]
        for offset, v in enumerate(vals):
            ci = start_col + offset
            is_f = new_cols[offset][2]
            cell = ws.cell(r, ci, v)
            cell.fill = f_bg if is_f else e_bg
            cell.font = Font(name="Arial", size=9, color="000000" if is_f else "0000FF")
            cell.border = border
            if offset in (1, 5):
                cell.number_format = "yyyy-mm-dd"
            elif offset in (3, 7, 8, 9):
                cell.number_format = "0.0000"

    ws.auto_filter.ref = "A1:BJ1086"
    wb.save(MERGED_XLSX)

    # Copy frozen read-only merged workbook
    if FROZEN_MERGED_XLSX.exists():
        FROZEN_MERGED_XLSX.chmod(0o644)
    shutil.copy2(MERGED_XLSX, FROZEN_MERGED_XLSX)
    FROZEN_MERGED_XLSX.chmod(0o444)
    append_manifest(FROZEN_MERGED_XLSX, MERGED_XLSX)

    # 4. Merge into analysis TSV
    clean = pd.read_csv(CLEAN_TSV, sep="\t")
    el_keep = el[[
        "study_id", "MASP1_plate", "MASP1_day", "MASP1_status", "MASP1",
        "NCAN_plate", "NCAN_day", "NCAN_status", "NCAN",
    ]].copy()
    el_keep["MASP1_day"] = pd.to_datetime(el_keep["MASP1_day"]).dt.strftime("%Y-%m-%d")
    el_keep["NCAN_day"] = pd.to_datetime(el_keep["NCAN_day"]).dt.strftime("%Y-%m-%d")
    el_keep["NCAN_left_censored"] = (el_keep["NCAN_status"] == "BELOW_LLOQ").astype(int)
    el_keep["log2_MASP1"] = np.log2(el_keep["MASP1"].astype(float))
    el_keep["log2_NCAN"] = np.log2(el_keep["NCAN"].astype(float))

    merged = clean.merge(el_keep, on="study_id", how="inner", validate="1:1")
    assert len(merged) == 1084
    merged.to_csv(MERGED_TSV, sep="\t", index=False, na_rep="NA")
    print(f"Merged 1,084/1,084 rows (0 mismatches).")
    print(f"  Excel: {MERGED_XLSX}")
    print(f"  Frozen Excel: {FROZEN_MERGED_XLSX}")
    print(f"  TSV: {MERGED_TSV}")


if __name__ == "__main__":
    main()
