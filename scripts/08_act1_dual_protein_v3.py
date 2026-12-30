#!/usr/bin/env python3
"""Step 3: Act 1 full-spectrum dual-protein discrimination & tri-axis separation (SAP v3.1)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, rankdata
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
SEED = 20261226
BOOT = 2000


def auc_boot(low: np.ndarray, high: np.ndarray, paired: bool, rng: np.random.Generator) -> tuple[float, float, float]:
    m, n = len(low), len(high)

    def calc(x: np.ndarray) -> np.ndarray:
        return (rankdata(x, axis=-1)[..., m:].sum(axis=-1) - n * (n + 1) / 2.0) / (n * m)

    est = float(calc(np.r_[low, high]))
    i = rng.integers(0, m, (BOOT, m))
    j = i if paired else rng.integers(0, n, (BOOT, n))
    draws = calc(np.c_[low[i], high[j]])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return est, float(lo), float(hi)


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(OUT_DIR / "clinical_elisa_merged_v3.tsv", sep="\t")
    pairs = pd.read_csv(OUT_DIR / "act1_matched_pairs_v3.tsv", sep="\t")
    mh_all = df[df["center"] == "MH"].copy()
    mh_pro = mh_all[mh_all["cohort"] == "PRO"].reset_index(drop=True)
    mh_ctrl = mh_all[mh_all["cohort"] == "CONTROL"].reset_index(drop=True)
    lookup = mh_all.set_index("study_id")
    m_ctrl = lookup.loc[pairs["control_id"]]
    m_case = lookup.loc[pairs["case_id"]]
    pdff_sub = mh_all[mh_all["mri_pdff_pct"].notna()].copy()

    # 1. Discrimination AUCs
    auc_rows = []
    specs = [
        ("MH_Full_CONTROL_vs_PRO", mh_ctrl, mh_pro, ["log2_MASP1", "log2_NCAN", "FLI", "HSI"], False),
        ("MH_Matched_1to1_CONTROL_vs_PRO", m_ctrl, m_case, ["log2_MASP1", "log2_NCAN", "FLI", "HSI"], True),
        ("MH_MRI_PDFF_ge5", pdff_sub[pdff_sub["mri_pdff_ge5"] == 0], pdff_sub[pdff_sub["mri_pdff_ge5"] == 1], ["log2_MASP1", "log2_NCAN", "FLI", "HSI", "cap"], False),
        ("MH_PRO_LSM_ge8", mh_pro[mh_pro["lsm_ge8"] == 0], mh_pro[mh_pro["lsm_ge8"] == 1], ["log2_MASP1", "log2_NCAN"], False),
        ("MH_PRO_LSM_ge10", mh_pro[mh_pro["lsm_ge10"] == 0], mh_pro[mh_pro["lsm_ge10"] == 1], ["log2_MASP1", "log2_NCAN"], False),
        ("MH_PRO_LSM_ge12", mh_pro[mh_pro["lsm_ge12"] == 0], mh_pro[mh_pro["lsm_ge12"] == 1], ["log2_MASP1", "log2_NCAN"], False),
        ("MH_PRO_CAP_ge268", mh_pro[mh_pro["cap_ge268"] == 0], mh_pro[mh_pro["cap_ge268"] == 1], ["log2_MASP1", "log2_NCAN"], False),
        ("MH_PRO_CAP_ge280", mh_pro[mh_pro["cap_ge280"] == 0], mh_pro[mh_pro["cap_ge280"] == 1], ["log2_MASP1", "log2_NCAN"], False),
    ]
    for pop, a, b, markers, is_paired in specs:
        for col in markers:
            if is_paired:
                keep = a[col].notna().to_numpy() & b[col].notna().to_numpy()
                lo_v, hi_v = a[col].to_numpy()[keep], b[col].to_numpy()[keep]
            else:
                lo_v, hi_v = a[col].dropna().to_numpy(), b[col].dropna().to_numpy()
            est, ci_lo, ci_hi = auc_boot(lo_v, hi_v, is_paired, rng)
            auc_rows.append({
                "population": pop, "marker": col, "n0": len(lo_v), "n1": len(hi_v),
                "paired": is_paired, "ROC_AUC": round(est, 4),
                "ROC_AUC_inv": round(1.0 - est, 4),
                "CI_low": round(ci_lo, 4), "CI_high": round(ci_hi, 4),
                "note": "OK",
            })
    auc_rows.append({
        "population": "MH_MRI_PDFF_ge5", "marker": "US", "n0": 17, "n1": 103,
        "paired": False, "ROC_AUC": np.nan, "ROC_AUC_inv": np.nan,
        "CI_low": np.nan, "CI_high": np.nan, "note": "NOT_ESTIMABLE_NO_INDEPENDENT_US",
    })
    pd.DataFrame(auc_rows).to_csv(OUT_DIR / "act1_dual_protein_auc_v3.tsv", sep="\t", index=False)

    # 2. Simultaneous tri-axis HC3 OLS partial regressions
    tri_rows = []
    for pop_name, sub_all in [("MH_Full", mh_all), ("MH_PRO", mh_pro)]:
        for fat_col in ("cap", "mri_pdff_pct"):
            for batch_adj in (False, True):
                block = []
                for prot, day_col in [("log2_MASP1", "MASP1_day"), ("log2_NCAN", "NCAN_day")]:
                    req = [prot, "ln_lsm", fat_col, "BMI", "age", "sex", "t2dm"] + ([day_col] if batch_adj else [])
                    d = sub_all.dropna(subset=req).copy()
                    axes = ["ln_lsm", fat_col, "BMI"]
                    num_cols = axes + ["age"]
                    X = pd.DataFrame(index=d.index)
                    for c in num_cols:
                        X[c] = (d[c] - d[c].mean()) / d[c].std(ddof=0)
                    X["sex"] = d["sex"].astype(float)
                    X["t2dm"] = d["t2dm"].astype(float)
                    if batch_adj:
                        dum = pd.get_dummies(d[day_col], prefix="day", drop_first=True, dtype=float)
                        X = pd.concat([X, dum], axis=1)
                    X = sm.add_constant(X)
                    y = (d[prot] - d[prot].mean()) / d[prot].std(ddof=0)
                    fit = sm.OLS(y, X).fit(cov_type="HC3")
                    ci = fit.conf_int()
                    for ax in axes:
                        v_idx = list(X.columns).index(ax)
                        block.append({
                            "population": pop_name, "fat_axis": fat_col, "batch_adj": batch_adj,
                            "n": len(d), "protein": prot, "axis": ax,
                            "beta": round(float(fit.params[ax]), 6),
                            "se_HC3": round(float(fit.bse[ax]), 6),
                            "CI_low": round(float(ci.loc[ax, 0]), 6),
                            "CI_high": round(float(ci.loc[ax, 1]), 6),
                            "p_value": float(fit.pvalues[ax]),
                            "VIF": round(float(variance_inflation_factor(X.values, v_idx)), 4),
                        })
                bdf = pd.DataFrame(block)
                bdf["q_BH6"] = multipletests(bdf["p_value"], method="fdr_bh")[1]
                tri_rows.append(bdf)
    pd.concat(tri_rows, ignore_index=True).to_csv(OUT_DIR / "act1_dual_protein_triaxis_v3.tsv", sep="\t", index=False)

    # 3. Stage-stratified protein distribution summary in MH
    mh_all["stage"] = np.select(
        [
            mh_all["cohort"] == "CONTROL",
            mh_all["lsm"] < 8.0,
            mh_all["lsm"] < 10.0,
            mh_all["lsm"] < 12.0,
            mh_all["lsm"] >= 12.0,
        ],
        ["CONTROL", "MASLD_LSM_<8", "MASLD_LSM_8-<10", "MASLD_LSM_10-<12", "MASLD_LSM_>=12"],
        default="other",
    )
    sum_rows = []
    for prot in ("MASP1", "NCAN"):
        grps = [mh_all.loc[mh_all["stage"] == s, prot].dropna().values for s in ["CONTROL", "MASLD_LSM_<8", "MASLD_LSM_8-<10", "MASLD_LSM_10-<12", "MASLD_LSM_>=12"]]
        kw_p = float(kruskal(*grps).pvalue)
        ctrl_v = grps[0]
        for st, vals in zip(["CONTROL", "MASLD_LSM_<8", "MASLD_LSM_8-<10", "MASLD_LSM_10-<12", "MASLD_LSM_>=12"], grps):
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            p_vs_ctrl = np.nan if st == "CONTROL" else float(mannwhitneyu(ctrl_v, vals).pvalue)
            sum_rows.append({
                "protein": prot, "stage": st, "n": len(vals),
                "median": round(float(q50), 4), "q25": round(float(q25), 4), "q75": round(float(q75), 4),
                "mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4),
                "p_vs_CONTROL": p_vs_ctrl, "KW_p_overall": kw_p,
            })
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "act1_dual_protein_summary_v3.tsv", sep="\t", index=False)
    print(f"Saved Act 1 dual-protein outputs ({len(auc_rows)} AUC rows, 48 tri-axis rows, 10 stage rows).")


if __name__ == "__main__":
    main()
