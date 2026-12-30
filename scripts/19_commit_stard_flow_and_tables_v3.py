#!/usr/bin/env python3
"""Build the 30 Dec 2026 aggregate screening flow and the seven v3 publication tables.

Run with daily Python. Clinical inputs are read-only. No models are fitted.
Set MASP8_NODE_ROOT to the directory containing bin/node and node_modules.
LibreOffice checks disposable copies because a Calc round trip can alter Excel styles.
Only release the staged outputs after verifying every saved cell and formula cache.
"""
from __future__ import annotations

import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
PUB = DATA / "publication_tables_v3"
SUMMARY = ROOT / "04_数据与样本清单/现场工具与清单/03_ThreeCenter_Prospective_V3_STARD_Flow_Summary_2026-12-30.xlsx"
BOOK = ROOT / "07_汇报与稿件/Tables_Main_And_Supplementary_2026-12-30_v3.xlsx"
# Node installation with the workbook builder dependencies in node_modules.
NODE = Path(os.environ.get("MASP8_NODE_ROOT", Path.home() / ".local/node")).expanduser().resolve()
RECALC = Path.home() / ".gemini/skills/xlsx/scripts/recalc.py"
BASELINE = Path(__file__).with_name("02_table1_clinical_baseline_v3.py")
GROUPS = ["MH_PRO", "MH_CONTROL", "XH_PRO", "CN_PRO", "XH+CN_POOLED", "ALL_MASLD", "ALL_COHORT"]
MASLD = ["MH_PRO", "XH_PRO", "CN_PRO"]
COHORTS = ["MH_PRO_OOF", "XH_PRO", "CN_PRO", "XH+CN_POOLED"]
FLOW = "cohort_flow_stard_v3.tsv"
PASSED = "cohort_flow_screenpassed_v3.tsv"
# Source: Dr. Yuan, aggregate counts confirmed 2026-12-30. One primary reason per exclusion.
# E12 specifies the observed reason in this release, without changing the generic roster.
REASONS = [
    ("Declined informed consent", "拒绝签署知情同意", [33,11,13,16,29,62,73]),
    ("Age <18 years", "年龄不足18岁", [0]*7),
    ("Index date before 20 August 2026", "注册前采样（早于2026年8月20日）", [0]*7),
    ("No steatosis or cohort criteria unmet", "无脂肪变或不符合队列定义", [19,27,17,14,31,50,77]),
    ("Excess alcohol intake (MetALD or ALD)", "过量饮酒（MetALD 或 ALD）", [37,3,15,4,19,56,59]),
    ("Active viral hepatitis (HBV or HCV)", "活动性乙肝或丙肝", [10,4,7,4,11,21,25]),
    ("Other liver disease, cirrhosis, HCC or transplant", "其他肝病、肝硬化、肝癌或肝移植", [15,1,4,2,6,21,22]),
    ("Laboratory testing outside days −7 to 0", "实验室检查超出采样前7日至当日", [10,2,5,3,8,18,20]),
    ("Invalid VCTE timing or quality", "VCTE 时间窗或质控不合格", [29,8,11,18,29,58,66]),
    ("Missing key variable or plasma sample", "关键变量或血浆样本缺失", [7,1,6,3,9,16,17]),
    ("Duplicate or participant in the 80-person pilot", "重复入组或属于80例试点队列", [4,0,0,0,0,4,4]),
    ("Consent withdrawn after signing, before enrolment", "签署后、入组前撤回知情同意", [1,0,1,2,3,4,4]),
]
ASSESSED = np.array([738,172,293,248,541,1279,1451])
EXCLUDED = np.array([165,57,79,66,145,310,367])
ENROLLED = np.array([573,115,214,182,396,969,1084])
RATES = np.array([22.4,33.1,27.0,26.6,26.8,24.2,25.3])
NAMES = ["Minhang MASLD", "Minhang control", "Xinghua MASLD", "Changning MASLD",
         "External pooled", "All MASLD", "All arms"]
DASH = "—"


def read(name, **opts):
    return pd.read_csv(DATA / f"{name}_v3.tsv", sep="\t", **opts)


def save(df, target):
    df.to_csv(target, sep="\t", index=False, lineterminator="\n")
    assert "PENDING_UPLOAD" not in target.read_text(encoding="utf8")
    assert len(pd.read_csv(target, sep="\t")) == len(df)


def same(a, b, tol=5.01e-5):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def make_flow(clin, temp):
    audit = read("g0_clinical_audit").set_index("cohort_group").loc[GROUPS[:4]]
    assert clin.study_id.is_unique and clin.study_id.notna().all() and len(clin) == ENROLLED[-1]
    assert clin.age.ge(18).all() and pd.to_datetime(clin.t0).ge("2026-08-20").all()
    assert (clin.lsm.ge(8) == clin.lsm_ge8).all()
    assert (clin.NCAN_status.eq("BELOW_LLOQ") == clin.NCAN_left_censored).all()
    assert clin[["MASP1", "NCAN", "NCAN_left_censored"]].notna().all().all()
    by = clin.groupby("cohort_group")
    same(by.size().loc[GROUPS[:4]], ENROLLED[:4])
    same(audit.n_total, ENROLLED[:4])
    same(audit.n_lsm_ge8, by.lsm_ge8.sum().loc[GROUPS[:4]])
    counts = np.array([r[2] for r in REASONS])
    same(counts.sum(axis=0), EXCLUDED)
    same(ASSESSED - EXCLUDED, ENROLLED)
    for v in [ASSESSED, EXCLUDED, ENROLLED, *counts]:
        same(v[4:], [v[2]+v[3], v[0]+v[2]+v[3], sum(v[:4])])
    same((100 * EXCLUDED / ASSESSED).round(1), RATES)
    rows = [["assessed_n", "Assessed for eligibility", *ASSESSED],
            ["screen_failed_n", "Excluded before enrolment", *EXCLUDED],
            *[[f"E{i:02d}", en, *values] for i, (en, _, values) in enumerate(REASONS, 1)],
            ["screen_passed_n", "Enrolled", *ENROLLED],
            ["screen_failure_rate_pct", "Screen-failure rate (%)", *RATES]]
    flow = pd.DataFrame(rows, columns=["code", "item", *GROUPS], dtype=object)
    save(flow, temp / FLOW)
    # Preserve the original five role rows and the independently recorded G0 denominator.
    passed = read("cohort_flow_screenpassed").set_index("cohort_group")
    assert set(passed.index) == set(GROUPS[:5]) and passed.index.is_unique
    frame = flow.set_index("code")[GROUPS].T.loc[passed.index]
    same(passed.screen_passed_n, frame.screen_passed_n.astype(int))
    same(passed.g0_eligible_n, frame.screen_passed_n.astype(int))
    out = frame[["assessed_n", "screen_failed_n", "screen_passed_n"]].copy()
    out["g0_eligible_n"] = passed.g0_eligible_n
    out["screen_failure_rate_pct"] = frame.screen_failure_rate_pct
    out["role"] = passed.role
    save(out.reset_index(), temp / PASSED)
    return pd.read_csv(temp / FLOW, sep="\t", dtype=str)


def check_predictions(clin):
    mh, ext = read("act2_dual_mh_oof_predictions"), read("act2_dual_ext_predictions")
    tabs = read("act2_tabpfn_v2_predictions")
    ext = ext.merge(clin[["study_id", "bmi_group", "age_group"]], on="study_id", validate="1:1")
    p = {COHORTS[0]: mh, COHORTS[1]: ext[ext.center == "XH"],
         COHORTS[2]: ext[ext.center == "CN"], COHORTS[3]: ext}
    truth = clin[clin.cohort_group.isin(MASLD)].set_index("study_id")
    for label, group in p.items():
        ref = truth if label == COHORTS[-1] else truth[truth.cohort_group == label.replace("_OOF", "")]
        if label == COHORTS[-1]:
            ref = ref[ref.cohort_group != "MH_PRO"]
        assert group.study_id.is_unique and set(group.study_id) == set(ref.index)
        ref = ref.loc[group.study_id]
        for key in ["lsm_ge8", "lsm_ge10", "lsm_ge12", "fib4_zone", "center", "sex", "t2dm"]:
            assert np.array_equal(group[key].values, ref[key].values), (label, key)
        tab = tabs[tabs.cohort_group.isin(COHORTS[1:3] if label == COHORTS[-1] else [label])]
        assert tab.study_id.is_unique and set(tab.study_id) == set(ref.index)
        same(tab.set_index("study_id").loc[group.study_id, "lsm_ge8"], group.lsm_ge8)
        p[label] = group.merge(tab.drop(columns=["cohort_group", "lsm_ge8"]), on="study_id", validate="1:1")
    return p


def scores(df, pred, *, sub=False):
    """09 writes E/O under O_E_ratio. 12 writes O/E. Validate each direction before pooling."""
    out = df.copy()
    observed_expected, expected_observed = [], []
    for r in df.itertuples():
        g = pred[COHORTS[-1] if sub else r.cohort]
        if sub:
            g = g[g[r.stratum].astype(str) == str(r.level)]
        y, prob = g.lsm_ge8.to_numpy(), g[r.model].to_numpy()
        is_tab = r.model.startswith("TabPFN")
        if is_tab:
            prob = prob.clip(1e-6, 1-1e-6)
        assert len(y) == r.n and y.sum() == r.n_pos
        oe = y.sum() / prob.sum()
        same([r.ROC_AUC, r.Brier, r.O_E_ratio],
             [roc_auc_score(y, prob), np.mean((prob-y)**2), oe if is_tab else 1/oe])
        if not sub:
            same(r.PR_AUC, average_precision_score(y, prob))
        if not (is_tab or sub):
            for t in [10, 20, 30]:
                selected = prob >= t/100
                nb = np.mean(selected * (y - (1-y)*t/(100-t)))
                same(getattr(r, f"NB_0{t}"), nb)
        observed_expected.append(round(oe, 4))
        expected_observed.append(round(1/oe, 4))
    out = out.drop(columns="O_E_ratio")
    out["O_E"] = observed_expected
    out["E_O"] = expected_observed
    return out


def baseline(clin, flow):
    # Reuse the exact testing and rounding conventions from the clinical benchmark.
    ref = runpy.run_path(str(BASELINE))
    base = read("table1_clinical_baseline", dtype=str, keep_default_na=False)
    groups = list(base.columns[1:6])
    assert groups == ["MH_PRO", "XH_PRO", "CN_PRO", "Ext_Pooled", "MH_CONTROL"]
    arms = [clin[clin.cohort_group.isin(["XH_PRO", "CN_PRO"] if k == "Ext_Pooled" else [k])] for k in groups]
    assert [len(a) for a in arms] == list(map(int, base.iloc[0,1:6]))
    order = [0,2,3,4,1]
    rows = []
    for i, lab in [(0, "Assessed for eligibility, n"), (1, "Excluded, n"), (14, "Enrolled, n"),
                   (15, "Screen-failure rate, %")]:
        values = [flow.loc[i, GROUPS[j]] for j in order]
        rows.append([lab, *[v+"%" if i==15 else v for v in values], DASH, DASH, DASH])
    tests = [(0,3), (0,1,2), (0,4)]
    extra = []
    for col, lab in [("MASP1","MASP1, ng/mL"), ("NCAN","NCAN, ng/mL"),
                     ("NCAN_left_censored","NCAN left-censored, n [%]")]:
        v = [a[col].dropna() for a in arms]
        if col == "NCAN_left_censored":
            values = [ref["fmt_n_pct"](int(x.sum()), len(x)) for x in v]
            ps = [ref["cat_p"]([v[k] for k in ix]) for ix in tests]
        else:
            values = [ref["fmt_med_iqr"](x, 2) for x in v]
            ps = [(stats.kruskal if len(ix)==3 else stats.mannwhitneyu)(*[v[k] for k in ix]).pvalue
                  for ix in tests]
        values = [v.replace("(","[").replace(")","]") for v in values]
        extra.append([lab, *values, *map(ref["fmt_p"], ps)])
    # The baseline Participants row is the verified Enrolled row, shown once.
    return pd.concat([pd.DataFrame(rows, columns=base.columns), base.iloc[1:],
                      pd.DataFrame(extra, columns=base.columns)], ignore_index=True)


def ci(df, column):
    digits = 4 if column == "delta_AUC" else 3
    def fmt(x):
        value = f"{x:.{digits}f}"
        return value.lstrip("-") if float(value) == 0 else value
    return [f"{fmt(a)} [{fmt(b)}, {fmt(c)}]" if pd.notna(a) else "NE"
            for a,b,c in zip(df[column], df.CI_low, df.CI_high)]


def publish_tsv(temp, name, sections):
    parts = [df.assign(section=section) for section, df in sections.items()]
    data = pd.concat([f.astype(object) for f in parts], ignore_index=True, sort=False)
    data = data[["section", *[c for c in data if c != "section"]]]
    save(data, temp / f"{name}_v3.tsv")


def build_tables(temp, clin, flow):
    pred = check_predictions(clin)
    t1 = baseline(clin, flow)
    save(t1, temp / "Table1_Baseline_v3.tsv")
    save(flow, temp / "TableS1_STARD_Flow_v3.tsv")
    stage = read("act1_dual_protein_summary")
    tri = read("act1_dual_protein_triaxis")
    auc = read("act1_dual_protein_auc")
    assert (len(stage), len(tri), len(auc)) == (10,48,24)
    assert (stage.groupby("protein").n.sum() == 688).all()
    for _, g in tri.groupby(["population","fat_axis","batch_adj"]):
        assert len(g)==6
        same(stats.false_discovery_control(g.p_value), g.q_BH6, 1e-12)
    stage["median_IQR_ng_ml"] = [f"{r.median:.2f} ({r.q25:.2f}–{r.q75:.2f})" for r in stage.itertuples()]
    tri["beta_95CI"] = ci(tri,"beta")
    auc["ROC_AUC_95CI"] = ci(auc,"ROC_AUC")
    publish_tsv(temp, "Table2_TriAxis_Act1", {"Stage":stage, "HC3 OLS":tri, "Single marker":auc})
    perf = scores(read("act2_dual_performance"), pred)
    perf["ROC_AUC_95CI"] = ci(perf,"ROC_AUC")
    pairs = read("act2_dual_pairwise")
    pairs["delta_AUC_95CI"] = ci(pairs, "delta_AUC")
    for r in pairs.itertuples():
        g = pred[r.cohort]
        same(roc_auc_score(g.lsm_ge8, g[r.model_A])-roc_auc_score(g.lsm_ge8, g[r.model_B]),r.delta_AUC)
    cuts = read("act2_dual_cutoff_ledger")
    for r in cuts.itertuples():
        g = pred[r.cohort]
        if r.scope == "FIB4_gray_zone":
            g = g[g.fib4_zone == "gray"]
        assert len(g) == r.n and g.lsm_ge8.sum() == r.n_pos
        # Use the order statistics, not the published four-decimal thresholds at ties.
        mh = pred["MH_PRO_OOF"]
        pos = np.sort(mh.loc[mh.lsm_ge8==1,r.model])
        neg = np.sort(mh.loc[mh.lsm_ge8==0,r.model])
        low, high = pos[int(.05*len(pos))], neg[int(np.ceil(.90*len(neg)))-1]
        same([r.low_cut, r.high_cut], [low, high])
        below = g[r.model] < low
        same([r.n_low_risk, r.n_high_risk, r.missed_LSM8_n],
             [below.sum(), (g[r.model]>=high).sum(), g.loc[below, "lsm_ge8"].sum()])
        assert r.n_low_risk+r.n_mid_risk+r.n_high_risk == r.n
        same([r.avoided_VCTE_per1000, r.missed_LSM8_per1000],
             [1000*r.n_low_risk/r.n, 1000*r.missed_LSM8_n/r.n], .05001)
    rec = read("act2_dual_recal_intercept").rename(columns={"OE_orig":"E_O_orig", "OE_recal":"E_O_recal"})
    rec = rec.merge(perf[["cohort","model","Brier","O_E","E_O","cal_intercept"]],
                    on=["cohort","model"],validate="1:1").rename(columns={"O_E":"O_E_orig"})
    same(rec.E_O_orig, rec.E_O)
    same(rec.Brier_orig,rec.Brier)
    same(rec.intercept_shift,rec.cal_intercept)
    rec["O_E_recal"] = (1/rec.E_O_recal).round(4)
    rec.drop(columns=["Brier","E_O","cal_intercept"],inplace=True)
    assert (len(perf),len(pairs),len(cuts),len(rec)) == (56,40,32,12)
    publish_tsv(temp,"Table3_Validation_Triage",{"Locked performance":perf,"Paired comparisons":pairs,
                "Dual cutoffs":cuts,"Post-lock intercept recalibration":rec})

    eq = read("act2_dual_locked_equations",float_precision="round_trip")
    eq = eq[eq.model.isin(["M0","M1","M2","M2_lite","SAFE_MASP1"])].copy()
    shap = read("act2_dual_shap", float_precision="round_trip")
    vig = read("act2_dual_typical_cases")
    assert (len(eq), len(shap), len(vig)) == (27,11,4)
    assert shap.max_additivity_err.max() < 1e-10
    vals = vig.vignette.str.extract(r"(\d+)yo (male|female), FIB-4=([\d.]+), BMI=(\d+), (no DM|T2DM=1),")
    assert vals.notna().all().all()
    vig["age"], vig["sex"], vig["FIB4"], vig["BMI"], vig["T2DM"] = (
        vals[0].astype(int), vals[1], vals[2].astype(float), vals[3].astype(int), vals[4].eq("T2DM=1").astype(int))
    b = eq[eq.model=="M2_lite"].set_index("term").coef_raw
    risk = expit(b.Intercept+b.ln_fib4*np.log(vig.FIB4)+b.BMI*vig.BMI+b.t2dm*vig.T2DM+
                 b.log2_MASP1*np.log2(vig.MASP1_ng_ml))
    same(vig.M2_lite_risk_pct,100*risk,.05001)
    publish_tsv(temp, "TableS2_Locked_Equations_SHAP", {"Coefficients":eq,"Linear SHAP":shap,"Illustrative gray zone":vig})

    tab = read("act2_tabpfn_v2_performance").replace({"cohort":{"XH_CN_POOLED":COHORTS[-1]}})
    tab = scores(tab, pred)
    tab["ROC_AUC_95CI"] = ci(tab, "ROC_AUC")
    main = perf[perf.model.isin(["M1","M2","M2_lite","M2_HGB"])].copy()
    main["family"] = np.where(main.model=="M2_HGB","Shallow HGB","Ridge")
    tab["family"] = "TabPFN v2 (offline)"
    s3 = pd.concat([main[tab.columns.intersection(main.columns)],tab],ignore_index=True)
    s3["features"] = s3.model.str.replace("TabPFN_v2_","",regex=False).str.replace("_HGB","",regex=False)
    s3 = pd.concat([s3[s3.cohort==k] for k in COHORTS],ignore_index=True)
    assert len(s3)==28 and s3.groupby("cohort").model.nunique().eq(7).all()
    s3["feature_note"] = np.where(s3.model.str.startswith("TabPFN"), "Raw FIB-4", "ln(FIB-4)")
    s3.loc[s3.model=="TabPFN_v2_M2_lite","feature_note"] = "Raw FIB-4, BMI, T2DM and log2(MASP1) (4 features, matching M2_lite)"
    save(s3,temp/"TableS3_Model_Challengers_v3.tsv")
    sub = scores(read("act2_dual_subgroups",dtype={"level":str}), pred, sub=True)
    sub["cohort"] = COHORTS[-1]
    sub["caution"] = np.where(sub.ROC_AUC.eq(1), "Complete separation. Calibration slope unstable.", "")
    sec = read("act2_dual_secondary_endpoints")
    cont = read("act2_dual_continuous_lnlsm")
    assert (len(sub),len(sec),len(cont)) == (72,112,15)
    for r in sec.itertuples():
        g = pred[r.cohort]
        assert len(g)==r.n and g[r.endpoint].sum()==r.n_pos
        same([r.ROC_AUC,r.PR_AUC],[roc_auc_score(g[r.endpoint],g[r.model]),
                                   average_precision_score(g[r.endpoint],g[r.model])])
    publish_tsv(temp,"TableS4_Subgroups_Secondary",{"Subgroups":sub,"Secondary endpoints":sec,"ln(LSM)":cont})
    return make_views(flow, t1, stage, tri, auc, perf, pairs, cuts, rec, eq, shap, vig, s3, sub, sec, cont)


# Display-only layouts. The TSVs above retain the numerical estimates at source precision.
FORMATS = {
    "n":"0", "n_pos":"0", "n0":"0", "n1":"0", "T2DM":"0", "age":"0", "BMI":"0",
    "FIB4":"0.0", "MASP1_ng_ml":"0.0", "M2_lite_risk_pct":'0.0"%"', "param":"0.0",
    "coef_std":"0.000000", "coef_raw":"0.000000", "mean_abs_shap":"0.000000", "delta_NB_010":"0.0000",
    "mean_shap":"0.000000", "base_logit":"0.000000", "max_additivity_err":"0.000E+00",
    "low_cut":"0.0000", "high_cut":"0.0000", "scaler_mean":"0.0000","scaler_sd":"0.0000",
    "OR_per_raw_unit":"0.0000", "avoided_VCTE_per1000":"0.0", "missed_LSM8_per1000":"0.0",
    "missed_LSM8_n":"0","Brier_orig":"0.0000","Brier_recal":"0.0000","intercept_shift":"0.0000",
    "O_E_orig":"0.0000","O_E_recal":"0.0000","O_E":"0.0000","E_O":"0.0000",
}
LABELS = {
    "n_pos":"Events", "model":"Model", "cohort":"Cohort", "ROC_AUC":"ROC-AUC",
    "PR_AUC":"PR-AUC", "O_E":"O:E", "E_O":"E:O", "cal_slope":"Cal. slope", "cal_intercept":"Cal. intercept",
    "ROC_AUC_95CI":"ROC-AUC [95% CI]", "p_value":"P", "q_BH6":"q (BH6)",
    "n_events":"n / events", "NB_010":"NB 0.10", "NB_020":"NB 0.20", "NB_030":"NB 0.30",
    "age":"Age (y)", "sex":"Sex", "BMI":"BMI (kg/m²)", "FIB4":"FIB-4", "MASP1_ng_ml":"MASP1 (ng/mL)",
    "term":"Term", "feature":"Feature", "coef_raw":"Raw β", "coef_std":"Scaled β",
    "scaler_mean":"Mean", "scaler_sd":"SD", "OR_per_raw_unit":"OR per unit", "param":"Ridge C",
}
PKEYS = {"p_value","q_BH6","p_vs_CONTROL","KW_p_overall","p_boot_2sided"}
TEXT = {"cohort","model","population","stage","axis","fat_axis","protein","marker","term","feature",
        "model_A","model_B","level","stratum","family","features","scope","endpoint","sex","Characteristic"}


def block(title, df, fields, notes=(), **labels):
    keys = fields.split()
    headers = [labels.get(k, LABELS.get(k,k)) for k in keys]
    rows, formats = [], []
    for record in df[keys].itertuples(index=False,name=None):
        vals, fmts = [], []
        for k,x in zip(keys,record):
            fmt = FORMATS.get(k,"0.000")
            if pd.isna(x) or x=="":
                x = DASH
            elif k in PKEYS:
                if x==0 and k == "p_boot_2sided":
                    x = "<0.001"
                elif x<.001:
                    fmt = "0.00E+00"
            elif k.startswith("P_") and x not in ["NA","<0.001",DASH]:
                x = float(x)
            elif isinstance(x, (bool, np.bool_)):
                x = "Yes" if x else "No"
            elif isinstance(x, np.generic):
                x = x.item()
            vals.append(x)
            fmts.append(fmt if isinstance(x,(int,float)) else "@")
        rows.append(vals)
        formats.append(fmts)
    return dict(title=title, headers=headers, rows=rows, formats=formats, notes=list(notes),
                left=[i for i,k in enumerate(keys) if k in TEXT])


def view(tab, title, widths, blocks, kind=""):
    assert max(len(b["headers"]) for b in blocks) == len(widths)
    return dict(tab=tab, title=title, widths=widths, blocks=blocks, kind=kind)


def flow_sheet(flow, cn=False):
    labs = ["初步筛查总例数","筛败排除合计",*[r[1] for r in REASONS],"最终入选","筛败率"]
    rows, fmt = [], []
    for i,r in flow.iterrows():
        code = r.code if r.code.startswith("E") else ""
        rows.append([code, labs[i] if cn else r["item"],
                     *[float(r[k])/100 if i==15 else int(r[k]) for k in GROUPS]])
        fmt.append(["@","@"]+["0.0%" if i==15 else "#,##0"]*7)
    if cn:
        rows.extend([["","G0 核查通过人数",*ENROLLED.tolist()],["","入选与 G0 通过人数之差",*([0]*7)]])
        fmt.extend([["@","@"]+["#,##0"]*7]*2)
    part = dict(title="筛查与入组人数" if cn else "Eligibility, primary reasons for exclusion and enrolment",
                headers=["代码","筛查项目或主要排除原因","闵行\nMASLD","闵行\n对照","兴化\nMASLD","昌宁\nMASLD",
                         "外部验证\n合并","全部\nMASLD","全部队列"] if cn else ["Code","Flow or primary reason",*NAMES],
                rows=rows,formats=fmt,left=[0,1],notes=(
                    ["每例筛败仅计一个主要原因。外部验证合并兴化与昌宁，全部 MASLD 不含闵行对照。",
                     "资料来自 2026 年 12 月 30 日确认的筛查汇总及入组者 G0 核查。差额应为 0。"] if cn else
                    ["Each excluded participant contributed one primary reason. Rates use those assessed as the denominator.",
                     "The external pool combines Xinghua and Changning. All MASLD excludes controls. The last three columns overlap the site columns."]))
    return view("STARD" if cn else "TableS1",
                "三中心前瞻性队列筛查与入组汇总（2026年12月30日）" if cn else
                "Table S1. Participant flow across the three centres",
                [8,39 if cn else 45,13,13,13,14,13,13,13], [part], "cn" if cn else "flow")


def make_views(flow, t1, stage, tri, auc, perf, pairs, cuts, rec, eq, shap, vig, s3, sub, sec, cont):
    sheets = []
    def base_block(title, data, notes=()):
        return block(title,data," ".join(t1.columns),notes,
                     MH_PRO=NAMES[0], XH_PRO=NAMES[2], CN_PRO=NAMES[3], Ext_Pooled=NAMES[4],
                     MH_CONTROL=NAMES[1], P_MH_vs_Ext="P, MH vs external", P_3center_PRO="P, three sites",
                     P_MH_vs_Control="P, MH vs control")
    flowpart = base_block("Screening and enrolment",t1.iloc[:4])
    for i in range(4):
        flowpart["rows"][i][1:6] = [float(x.rstrip("%"))/100 if i==3 else int(x) for x in flowpart["rows"][i][1:6]]
        flowpart["formats"][i][1:6] = ["0.0%" if i==3 else "#,##0"]*5
    sheets.append(view("Table1","Table 1. Screening, baseline characteristics and plasma biomarkers",
        [33,19,19,19,19,19,12,11,12], [flowpart,
        base_block("Clinical characteristics of enrolled participants",t1.iloc[4:-3]),
        base_block("Plasma biomarkers",t1.tail(3),[
            "Values are medians (IQR) or counts (%). Biomarkers use square brackets. Clinical summaries use available measurements.",
            "FIB-4 and SAFE categories use all enrolled participants as denominators. Missing categories are omitted.",
            "MH denotes Minhang MASLD. External combines Xinghua and Changning. The three-site test excludes controls.",
            "P values use Mann–Whitney U, Kruskal–Wallis, χ² or Fisher’s exact tests as appropriate. NA indicates a test could not be estimated.",
            "Left-censored NCAN measurements were below the lower limit of quantification. Summaries retain the assigned values."])],"baseline"))
    stage["stage"] = stage.stage.map(dict(zip(["CONTROL","MASLD_LSM_<8","MASLD_LSM_8-<10","MASLD_LSM_10-<12","MASLD_LSM_>=12"],
                                                ["Control","<8","8 to <10","10 to <12","≥12"])))
    tri["axis"] = tri.axis.replace({"ln_lsm":"ln(LSM)","cap":"CAP","mri_pdff_pct":"MRI-PDFF"})
    tri["fat_axis"] = tri.fat_axis.replace({"cap":"CAP","mri_pdff_pct":"MRI-PDFF"})
    for df,key in [(tri,"protein"),(auc,"marker")]:
        df[key] = df[key].str.replace("log2_","",regex=False).replace({"cap":"CAP"})
    auc["population"] = auc.population.replace({
        "MH_Full_CONTROL_vs_PRO":"MASLD vs control","MH_Matched_1to1_CONTROL_vs_PRO":"Matched 1:1",
        "MH_MRI_PDFF_ge5":"MRI-PDFF ≥5%", **{f"MH_PRO_LSM_ge{v}":f"LSM ≥{v} kPa" for v in (8,10,12)},
        **{f"MH_PRO_CAP_ge{v}":f"CAP ≥{v} dB/m" for v in (268,280)}})
    sheets.append(view("Table2","Table 2. Plasma concentrations, three-axis associations and discrimination in Minhang",
        [22,15,10,24,13,14,26,13,13],[
        block("Plasma concentrations by liver stiffness in Minhang",stage,
              "protein stage n median_IQR_ng_ml p_vs_CONTROL KW_p_overall",
              ["Controls form the reference group. Other rows show MASLD by LSM band. The overall P value is from the Kruskal–Wallis test."],
              protein="Protein",stage="LSM (kPa)",median_IQR_ng_ml="Median (IQR), ng/mL",p_vs_CONTROL="P vs control",KW_p_overall="Overall P"),
        block("Three-axis linear models with HC3 standard errors",tri,
              "population fat_axis batch_adj protein axis n beta_95CI p_value q_BH6",[
              "MH_Full includes controls and MASLD. MH_PRO includes MASLD only. Models include age, sex and T2DM. Day indicates assay-day adjustment.",
              "β is the SD change in log₂ protein per SD of the indicated axis, conditional on the other axes. BH6 adjusts six tests per model specification."],
              population="Population",fat_axis="Fat measure",batch_adj="Day adj.",protein="Protein",axis="Axis",beta_95CI="β [95% CI]"),
        block("Single-marker discrimination in the observed direction",auc,
              "population marker n0 ROC_AUC_95CI n1 paired ROC_AUC_inv",[
              "n₀ and n₁ count negative and positive outcomes with data. Matched 1:1 compares MASLD with controls. Inverse AUC equals 1 − AUC.",
              "AUC intervals use 2,000 bootstrap samples. Ultrasound (US) was not independently available for the MRI comparison (NE)."],
              population="Contrast or target",marker="Marker",n0="n₀",n1="n₁",paired="Paired",ROC_AUC_inv="Inverse AUC")]))
    for df in (perf,cuts,s3,sub,sec):
        df["n_events"] = [f"{r.n} / {r.n_pos}" for r in df.itertuples()]
    cuts["scope"] = cuts.scope.replace({"FIB4_gray_zone":"FIB-4 gray"})
    cuts["risk_counts"] = [f"{r.n_low_risk} / {r.n_mid_risk} / {r.n_high_risk}" for r in cuts.itertuples()]
    legend = "MH_PRO_OOF denotes out-of-fold predictions in Minhang. XH and CN denote Xinghua and Changning. The external pool combines both sites."
    ratio = "O:E divides observed events by the sum of predicted risks. E:O is its reciprocal. PR-AUC is average precision."
    sheets.append(view("Table3","Table 3. Validation and triage for liver stiffness ≥8 kPa",
        [20,17,14,28,12,11,11,11,12,12,12,11,10],[
        block("Discrimination, calibration and net benefit at risk thresholds of 0.10, 0.20 and 0.30",perf,
              "cohort model n_events ROC_AUC_95CI PR_AUC Brier O_E E_O cal_intercept cal_slope NB_010 NB_020 NB_030",
              [legend,ratio,"FIB-4 and SAFE use logistic risk mappings fitted in Minhang. The calibration intercept uses a unit slope. The slope is fitted separately."]),
        block("Paired differences in ROC-AUC and net benefit (A minus B)",pairs,
              "cohort model_A model_B delta_AUC_95CI p_boot_2sided delta_NB_010",[
              "Intervals and two-sided P values use 2,000 bootstrap resamples, stratified by site in the external pool. Zero empirical tail counts are shown as P <0.001."],
              model_A="Model A",model_B="Model B",delta_AUC_95CI="ΔAUC [95% CI]",p_boot_2sided="P",delta_NB_010="ΔNB 0.10"),
        block("Dual cutoffs in the full and FIB-4 gray-zone populations",cuts,
              "cohort model scope risk_counts n_events low_cut high_cut sensitivity sens_1sided_95LB avoided_VCTE_per1000 missed_LSM8_per1000 missed_LSM8_n safety_gate",[
              "Counts are low / intermediate / high risk. Below the low cutoff, avoided VCTE and missed LSM ≥8 kPa are projected per 1,000 in the indicated population.",
              "LB is the one-sided 95% sensitivity lower bound. The pooled overall gate requires sensitivity ≥0.95 and LB ≥0.90. A dash indicates no gate was applied."],
              scope="Population",risk_counts="Risk counts",low_cut="Low cut",high_cut="High cut",sensitivity="Sensitivity",
              sens_1sided_95LB="95% LB",avoided_VCTE_per1000="Avoided /1,000",missed_LSM8_per1000="Missed /1,000",
              missed_LSM8_n="Missed n",safety_gate="Gate"),
        block("Post-lock sensitivity analysis with intercept-only recalibration",rec,
              "cohort model intercept_shift Brier_orig Brier_recal O_E_orig O_E_recal",
              ["Recalibration uses outcomes from each validation sample. These results are separate from the locked external evaluation."],
              intercept_shift="Logit shift",Brier_orig="Brier before",Brier_recal="Brier after",O_E_orig="O:E before",O_E_recal="O:E after")]))
    sheets.append(flow_sheet(flow))
    sheets.append(view("TableS2","Table S2. Locked logistic equations, linear SHAP values and illustrative gray-zone cases",
        [19,21,17,16,16,16,16,16],[
        block("Locked coefficients for LSM ≥8 kPa",eq,
              "model term param coef_raw coef_std scaler_mean scaler_sd OR_per_raw_unit",[
              "Log odds equal the raw intercept plus the sum of raw coefficients multiplied by their terms. Probability equals 1 / (1 + exp(−log odds)).",
              "Age is in years, BMI in kg/m² and proteins in ng/mL. Sex is 1 for male and 0 for female. T2DM is 1 if present and 0 otherwise.",
              "ln_fib4 is the natural logarithm of FIB-4. Protein terms use log₂. Coefficients reproduce the released summaries across imputations.",
              "The locked predictions average across imputed datasets. Applying the displayed coefficients alone can give slightly different risks."]),
        block("Linear SHAP values on the log-odds scale in the pooled external cohort",shap,
              "model feature mean_abs_shap mean_shap base_logit max_additivity_err",
              ["The maximum absolute additivity error is evaluated across participants for each model."],
              mean_abs_shap="Mean |SHAP|",mean_shap="Mean SHAP",base_logit="Base logit",max_additivity_err="Max. error"),
        block("Illustrative FIB-4 gray-zone profiles using the locked M2_lite equation",vig,
              "age sex FIB4 BMI T2DM MASP1_ng_ml M2_lite_risk_pct",
              ["These hypothetical profiles illustrate changes in predicted risk. Age and sex describe the profiles and are not direct M2_lite inputs."],
              M2_lite_risk_pct="M2_lite risk")]))
    sheets.append(view("TableS3","Table S3. Ridge regression, shallow gradient boosting and offline TabPFN v2",
        [20,23,15,14,25,12,12,11,11,12],[
        block("Prediction of LSM ≥8 kPa by model family",s3,
              "cohort family features n_events ROC_AUC_95CI PR_AUC Brier O_E E_O cal_slope",
              [legend,ratio,"TabPFN uses raw FIB-4. Ridge and shallow histogram gradient boosting (HGB) use ln(FIB-4). TabPFN M2_lite also includes age.",
               "The implementations differ in preprocessing and imputation. AUC intervals use 1,000 resamples for TabPFN and 2,000 for ridge and HGB."],
              family="Model family",features="Feature set")]))
    sub["level"] = [({"sex":{"0":"Female","1":"Male"},"t2dm":{"0":"No","1":"Yes"},
                      "center":{"XH":"Xinghua","CN":"Changning"}}.get(r.stratum,{}).get(r.level,r.level))
                    for r in sub.itertuples()]
    sub["stratum"] = sub.stratum.replace({"center":"Centre","sex":"Sex","age_group":"Age (years)","bmi_group":"BMI (kg/m²)","t2dm":"T2DM"})
    sec["endpoint"] = sec.endpoint.replace({"lsm_ge10":"LSM ≥10 kPa","lsm_ge12":"LSM ≥12 kPa"})
    sheets.append(view("TableS4","Table S4. External subgroup performance, secondary thresholds and continuous liver stiffness",
        [21,21,17,15,14,14,14,14,16],[
        block("Pooled external subgroups for LSM ≥8 kPa",sub,
              "stratum level model n_events ROC_AUC Brier O_E E_O cal_slope",[
              "In those aged >65 years (9 events among 26), M2 and M2_lite separate outcomes completely. Their extreme slope estimates are unstable.",
              "BMI was available for 390 of 396 participants. These descriptive subgroup estimates do not establish equivalence across groups.",ratio],
              stratum="Subgroup",level="Level"),
        block("Discrimination of the primary scores at higher LSM thresholds",sec,
              "endpoint cohort model n_events ROC_AUC PR_AUC",[legend],endpoint="Threshold"),
        block("External performance of ridge regression for continuous ln(LSM)",cont,
              "cohort model n R2 RMSE MAE cal_slope spearman_rho p_value",
              ["RMSE and MAE are on the natural log scale. P values correspond to Spearman correlations."],
              R2="R²",spearman_rho="Spearman ρ")]))
    return [[flow_sheet(flow,True)],sheets]


BUILDER = r"""
import fs from "node:fs/promises";
import {Workbook, SpreadsheetFile, FileBlob} from "@oai/artifact-tool";
const payload=JSON.parse(await fs.readFile("views.json","utf8"));
const navy="#1B365D", ink="#192B3E", light="#EDF3F8", latin="Times New Roman", chinese="Microsoft YaHei";
const col=i=>String.fromCharCode(65+i);
const edge=(style="thin",color=navy)=>({style,color});
const ft=(name=latin,size=10,bold=false,color=ink)=>({name,size,bold,color});
function layout(ws,s){
  ws.showGridLines=false;
  const cn=s.kind==="cn", flow=cn||s.kind==="flow", N=s.widths.length;
  const row=(i,n=N)=>ws.getRangeByIndexes(i-1,1,1,n);
  const cell=(i,j)=>ws.getCell(i-1,j);
  const span=(i,value,font,height,fill=null)=>{
    let rg=row(i);
    rg.merge(); cell(i,1).values=[[value]];
    rg.format.font=font; rg.format.rowHeight=height;
    rg.format.verticalAlignment="center"; rg.format.horizontalAlignment="left";
    if(fill) rg.format.fill=fill;
    return rg;
  };
  ws.getRange("A1").format.columnWidth=2;
  ws.getRange("A1").format.rowHeight=6;
  for(let j=0;j<N;j++) cell(2,j+1).format.columnWidth=s.widths[j];
  span(2,s.title,ft(cn?chinese:latin,14,true,navy),26).format.borders={bottom:edge("thin","#94AFC5")};
  cell(3,1).values=[[s.tab]];
  cell(3,1).format.font=ft(latin,10,false,navy);
  cell(3,1).format.rowHeight=15;
  cell(4,1).format.rowHeight=5;
  let i=5;
  for(const b of s.blocks){
    const n=b.headers.length;
    let mark=cell(i,0);
    mark.values=[[""]]; mark.format.font=ft(latin,10,false,"#BDC8D2");
    span(i++,b.title,ft(cn?chinese:latin,10,true,navy),20,light);
    let head=row(i++,n); head.values=[b.headers];
    head.format.font=ft(cn?chinese:latin,10,true,cn?"#FFFFFF":navy);
    head.format.horizontalAlignment="center";head.format.verticalAlignment="center";
    head.format.wrapText=true; head.format.rowHeight=cn?34:33;
    head.format.borders={top:edge("medium"),bottom:edge()};
    if(cn) {head.format.fill=navy; head.format.borders={insideVertical:edge("thin","#FFFFFF")};}
    const body=ws.getRangeByIndexes(i-1,1,b.rows.length,n);
    body.values=b.rows;
    body.format.font=ft();
    body.format.verticalAlignment="center"; body.format.horizontalAlignment="right";
    body.format.wrapText=true; body.format.rowHeight=flow?20:17;
    body.format.numberFormat=b.formats;
    for(const j of b.left) body.getColumn(j).format.horizontalAlignment="left";
    for(let j=0;j<n;j++)if(["Day adj.","Paired","Gate","Sex"].includes(b.headers[j]))
      body.getColumn(j).format.horizontalAlignment="center";
    if(cn)body.getColumn(1).format.font=ft(chinese);
    for(let k=0;k<b.rows.length;k++){
      let r=i+k; const vals=b.rows[k];
      if(flow){
        if([7,8,21,22,23,24].includes(r)){
          row(r).format.fill=r===21?"#DDEAF4":"#F3F6F9";
          row(r).format.font.bold=true;
          row(r).format.font.color=navy;
        }
        if(!cn && [15,19,20].includes(r))row(r).format.rowHeight=32;
        if(cn && [11,13,15,16,17,19,20].includes(r))row(r).format.rowHeight=26;
        for(let j=3;j<=9;j++){
          const L=col(j); let f;
          if(r===8)f="=SUM("+L+"9:"+L+"20)";
          else if(r===21)f="="+L+"7-"+L+"8";
          else if(r===22)f='=IF('+L+'7>0,'+L+'8/'+L+'7,"n.a.")';
          else if(r===24)f="="+L+"21-"+L+"23";
          else if(j===7)f="=SUM(F"+r+":G"+r+")";
          else if(j===8)f="=SUM(D"+r+",H"+r+")";
          else if(j===9)f="=SUM(E"+r+",I"+r+")";
          if(f)cell(r,j).formulas=[[f]];
        }
      }else if(s.kind==="baseline" && r<11){
        for(let j=2;j<=6;j++)cell(r,j).formulas=[["=TableS1!"+"DFGHE"[j-2]+[7,8,21,22][k]]];
      }else{
        const wide=vals.some((x,j)=>typeof x==="string" && x.length>s.widths[j]*1.06);
        if(wide) row(r,n).format.rowHeight=31;
        if(k>0 && b.left.includes(0) && vals[0]!==b.rows[k-1][0] && !["Table1","TableS1"].includes(s.tab))
          row(r,n).format.rowHeight=21;
        if(s.tab==="TableS4" && vals.at(-1)>500)cell(r,n).format.font.bold=true;
      }
    }
    i+=b.rows.length;
    row(i-1,n).format.borders={bottom:edge("medium")};
    for(const note of b.notes){
      const noteRg=span(i++,note,{...ft(cn?chinese:latin,10,false,"#364F65"),italic:!cn},cn?23:25);
      noteRg.format.wrapText=true;
    }
    cell(i++,1).format.rowHeight=7;
  }
  if(cn) ws.getRange("D24:J24").conditionalFormats.add("cellIs",{operator:"notEqual",formula:0,
            format:{fill:"#F7DCE1",font:{bold:true,color:"#98203A"}}});
  if(s.blocks.length===1 || s.kind==="baseline")ws.freezePanes.freezeRows(6);
  else ws.freezePanes.freezeRows(3);
}
for(const [idx,sheets] of payload.entries()){
  const book=Workbook.create({defaultFont:latin});
  const dest=idx===0?"summary.xlsx":"tables.xlsx";
  book.calculationSettings={...book.calculationSettings,mode:"auto"};
  for(const s of sheets){
    let ws=book.worksheets.add(s.tab);
    ws.printLayout={orientation:"landscape",fitToPage:true,fitToWidth:1,
                    fitToHeight:s.kind==="cn"||s.kind==="flow"||s.tab==="TableS3"?1:0,
                    margins:{left:0.27,right:0.27,top:0.3,bottom:0.3,header:0.1,footer:0.1}};
  }
  for(const s of [...sheets].sort((a,b)=>Number(b.kind==="flow")-Number(a.kind==="flow")))
    layout(book.worksheets.getItem(s.tab),s);
  book.recalculate();
  const blob=await SpreadsheetFile.exportXlsx(book);
  await blob.save(dest);
  const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(dest));
  for(const s of sheets){
    const ws=saved.worksheets.getItem(s.tab);
    if(ws.getRange("B2").values[0][0]!==s.title)throw new Error(s.tab);
    await saved.inspect({kind:"table",range:s.tab+"!B5:H9",include:"values,formulas",tableMaxRows:5,tableMaxCols:7});
  }
  const ws=saved.worksheets.getItem(idx===0?"STARD":"TableS1");
  const change=(value,expected)=>{
    ws.getRange("D9").values=[[value]]; saved.recalculate();
    if(ws.getRange("J21").values[0][0]!==expected) throw new Error("Aggregate enrolment did not change");
    if(idx && saved.worksheets.getItem("Table1").getRange("C9").values[0][0]!==expected-511)
      throw new Error("Linked enrolment did not change");
  };
  change(34,1083); change(0,1117); change(33,1084);
}
"""


def verify_book(path, specs):
    """Read-only OOXML checks before and after independent LibreOffice calculation."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        assert [n.get("name") for n in wb.iter(ns+"sheet")] == [s["tab"] for s in specs]
        strings = ["".join(t.text or "" for t in si.iter(ns+"t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        styles = ET.fromstring(z.read("xl/styles.xml"))
        fonts = {el.get("val") for el in styles.iter(ns+"name")}
        assert "Times New Roman" in fonts
        formulas = 0
        for index, spec in enumerate(specs,1):
            ws = ET.fromstring(z.read(f"xl/worksheets/sheet{index}.xml"))
            setup = ws.find(ns+"pageSetup")
            assert setup.get("orientation")=="landscape" and setup.get("fitToWidth","1")=="1"
            assert ws.find(ns+"sheetPr/"+ns+"pageSetUpPr").get("fitToPage") in ["1","true"]
            if spec["kind"]=="cn":
                assert "Microsoft YaHei" in fonts and b"1B365D" in z.read("xl/styles.xml")
            for key in ["pageSetup","printOptions","pageMargins","hyperlinks","drawing"]:
                assert len(ws.findall(ns+key))<=1
            for v in ws.iter(ns+"sheetView"):
                assert len(v.findall(ns+"pane"))<=1
            cells = {c.get("r"):c for c in ws.iter(ns+"c")}
            assert not any(c.get("t")=="e" for c in cells.values())
            formulas += len(list(ws.iter(ns+"f")))
            def verify(address, expected, formula=False):
                c = cells.get(address)
                if c is None:
                    assert expected=="", (address,expected)
                    return
                raw = c.findtext(ns+"v")
                v = strings[int(raw)] if c.get("t")=="s" else raw or ""
                if c.get("t")=="inlineStr":
                    v = "".join(t.text or "" for t in c.iter(ns+"t"))
                if isinstance(expected,str):
                    assert v == expected,(spec["tab"],address,v,expected)
                else:
                    assert raw is not None and abs(float(raw)-expected)<1e-10, (spec["tab"],address,raw,expected)
                assert (c.find(ns+"f") is not None) == formula, (spec["tab"],address,formula)
            verify("B2",spec["title"])
            r=5
            for b in spec["blocks"]:
                verify(f"B{r}",b["title"])
                for j,h in enumerate(b["headers"],2):
                    verify(f"{chr(64+j)}{r+1}",h)
                r+=2
                for row in b["rows"]:
                    for j,x in enumerate(row,2):
                        f = ((spec["kind"] in ("cn","flow") and j>=4 and (j>=8 or r in (8,21,22,24)))
                             or (spec["kind"]=="baseline" and r<11 and 3<=j<=7))
                        if f and r in (10,22) and (spec["kind"]=="baseline" or r==22):
                            num = j-4 if r==22 else [0,2,3,4,1][j-3]
                            x = EXCLUDED[num]/ASSESSED[num]
                        verify(f"{chr(64+j)}{r}",x,f)
                    r+=1
                for note in b["notes"]:
                    verify(f"B{r}",note)
                    r+=1
                r+=1
        return formulas


def build_books(temp, views):
    (temp/"node_modules").symlink_to(NODE/"node_modules",target_is_directory=True)
    (temp/"build.mjs").write_text(BUILDER, encoding="utf8")
    (temp/"views.json").write_text(json.dumps(views, ensure_ascii=False,allow_nan=False), encoding="utf8")
    subprocess.run([NODE/"bin/node", "build.mjs"], cwd=temp, check=True,timeout=180)
    for src, dest, specs in zip(["summary.xlsx","tables.xlsx"], [SUMMARY,BOOK],views):
        n = verify_book(temp/src, specs)
        check = temp/dest.name
        shutil.copyfile(temp/src, check)
        result = subprocess.run([sys.executable,RECALC,check,"90"],capture_output=True,text=True,
                                check=True,timeout=125)
        print(dest, result.stdout, sep="\n",flush=True)
        report = json.loads(result.stdout)
        assert report["status"]=="success" and report["total_errors"]==0 and report["total_formulas"]==n
        assert verify_book(check,specs)==n


def main():
    with tempfile.TemporaryDirectory(prefix="stard-v3-") as scratch:
        temp = Path(scratch)
        clin = read("clinical_elisa_merged")
        flow = make_flow(clin,temp)
        views = build_tables(temp,clin,flow)
        build_books(temp,views)
        pub = sorted(temp.glob("Table*_v3.tsv"))
        assert len(pub)==7
        files = [(temp/FLOW, DATA/FLOW),(temp/PASSED, DATA/PASSED),
                 *[(p,PUB/p.name) for p in pub],(temp/"summary.xlsx",SUMMARY),(temp/"tables.xlsx",BOOK)]
        PUB.mkdir(exist_ok=True)
        for src,dest in files:
            shutil.copyfile(src,dest)
            assert src.read_bytes()==dest.read_bytes()
            print(dest)


if __name__=="__main__":
    main()
