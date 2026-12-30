#!/usr/bin/env python3
"""Build the nine CGH Scheme 4B tables from read-only frozen results using daily Python.

No refitting or uploads. Recheck frozen values, derive new contrasts from paired
predictions, then check every exported value before and after a disposable Calc
round trip. Set CGH_PREVIEW_DIR for optional PNG proofs of all nine sheets.
"""
from __future__ import annotations

import json
import os
import re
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
BOOK = ROOT / "07_汇报与稿件/Tables_Main_And_Supplementary_2026-12-30_v5_CGH.xlsx"
# Node installation with the workbook builder dependencies in node_modules.
NODE = Path(os.environ.get("MASP8_NODE_ROOT", Path.home() / ".local/node")).expanduser().resolve()
RECALC = Path.home() / ".gemini/skills/xlsx/scripts/recalc.py"
MH, XH, CN, POOL = "MH_PRO_OOF", "XH_PRO", "CN_PRO", "XH+CN_POOLED"
COHORT = {MH:"Minhang OOF", XH:"Xinghua", CN:"Changning", POOL:"External pooled"}
M = "M2_lite"
NAME = {M:"MASP-8", "M1":"Clinical model", "M2":"M2", "M0":"Basic clinical",
        "SAFE_MASP1":"SAFE + MASP1", "M1_MASP1":"Clinical + MASP1"}
SEED, B = 20261226, 2000
T, I, D1, D2, D3, D4, D6 = "General", "#,##0", "0.0", "0.00", "0.000", "0.0000", "0.000000"
D9 = "0.000000000"
PCT, DELTA = "0.0%", "+0.0000;-0.0000;0.0000"
PVAL = '[<0.001]"<.001";[>=1]0.000;.000'


def read(stem, **kw):
    return pd.read_table(DATA / (stem+"_v3.tsv"), **kw)


def name(model):
    return NAME.get(model,model)


def sheet(tab,title,widths,kind="table"):
    return dict(tab=tab,title=title,widths=widths,kind=kind,blocks=[])


def add(sh,title,headers,rows,formats,left=(0,),notes=(),dividers=None):
    h=headers.split("|")
    assert rows and len(h)==len(formats)<=len(sh["widths"]) and all(len(r)==len(h) for r in rows),title
    sh["blocks"].append(dict(title=title,headers=h,rows=rows,formats=[formats[:] for _ in rows],
                             left=left,notes=notes,dividers=dividers or {}))


def denominators(clinical):
    groups = ["MH_PRO", "MH_CONTROL", "XH_PRO", "CN_PRO"]
    strata = clinical.groupby("cohort_group")
    assert strata.size().loc[groups].tolist() == [573, 115, 214, 182]
    counts = strata[["hypertension", "dyslipidemia_rx", "SAFE"]].count().loc[groups].T
    assert counts.values.tolist() == [[540,108,201,169], [534,107,199,167], [506,101,189,157]]
    assert counts.loc["SAFE", ["XH_PRO", "CN_PRO"]].sum() == 346
    fmt = lambda row: " / ".join(str(n) for n in row)
    return ("* Valid non-missing denominators for Minhang MASLD / Minhang controls / Xinghua / "
            f"Changning were {fmt(counts.iloc[0])} for hypertension, "
            f"{fmt(counts.iloc[1])} for dyslipidemia and {fmt(counts.iloc[2])} for SAFE. "
            "Pooled external denominators were " + fmt(counts.iloc[:, 2:].sum(axis=1)) + ", respectively.")


def baseline(clinical):
    denominators_note = denominators(clinical)
    f=read("cohort_flow_stard")
    assert f.code[2:14].tolist()==[f"E{i:02d}" for i in range(1,13)]
    vals=f.iloc[:,2:].to_numpy()
    assert np.all(vals[2:14].sum(0)==vals[1]) and np.all(vals[0]-vals[1]==vals[14])
    assert list(vals[:2,-1])+[vals[14,-1]]==[1451,367,1084]
    assert np.array_equal(vals[:-1,2]+vals[:-1,3],vals[:-1,4])
    flow=sheet("TableS1","Table S1. Screening exclusions by center and enrollment group",
               [10,50,16,16,16,17,16,12,12],"flow")
    rr=[]
    for i,r in f.iterrows():
        v=vals[1]/vals[0] if i==15 else vals[i].astype(int)
        rr.append([r.code if 2<=i<=13 else "—",r["item"].replace("enrolment","enrollment"),*v])
    add(flow,"One primary reason per excluded participant","Code|Screening item|Minhang MASLD|Minhang controls|Xinghua MASLD|Changning MASLD|Pooled external|All MASLD|All groups",
        rr,[T,T]+[I]*7,[0,1],["Pooled external includes Xinghua and Changning. Exclusion rates use all assessed participants as the denominator.",
        "E11 includes duplicates or participants in the 80-person pilot, a separate pre-study Minhang cohort excluded from prospective enrollment."])
    flow["blocks"][0]["formats"][-1]=[T,T]+[PCT]*7
    s=sheet("TableS2","Table S2. Enrollment and baseline characteristics at the three study centers",
            [33,21,22,21,21,21,12,12,12],"baseline")
    base=read("publication_tables_v3/Table1_Baseline",dtype=str,keep_default_na=False)
    cols=["Characteristic","MH_PRO","MH_CONTROL","XH_PRO","CN_PRO","Ext_Pooled",
          "P_MH_vs_Ext","P_3center_PRO","P_MH_vs_Control"]
    rows=[]
    for i,row in enumerate(base[cols].values.tolist()):
        if i<4:
            v=rr[[0,1,14,15][i]][2:7]
            assert [float(x.rstrip("%")) for x in row[1:6]]==list(vals[[0,1,14,15][i],:5])
            row[1:6]=v
        else:
            row[:6]=[x.replace("[","(").replace("]",")") if x!="NA" else "—" for x in row[:6]]
            row[6:]=["—" if x=="NA" else "<.001" if x=="<0.001" else float(x) for x in row[6:]]
        if row[0].startswith("LSM ≥12.0"):
            row[0]="LSM ≥12.0 kPa (secondary)"
        if row[0].startswith(("Hypertension /", "Dyslipidemia /", "SAFE score")):
            row[0]+="*"
        rows.append(row)
    assert len(rows)==55
    heads="Characteristic|Minhang MASLD|Minhang controls|Xinghua MASLD|Changning MASLD|Pooled external|P (MH vs external)|P (3 centers)|P (MH vs controls)"
    for start,end,label in [(0,4,"A. Enrollment"),(4,15,"B. Demographic and metabolic characteristics"),
                            (15,26,"C. Laboratory measurements"),(26,37,"D. Elastography and liver fat"),
                            (37,50,"E. Noninvasive scores"),(50,55,"F. Sampling intervals and plasma proteins")]:
        notes=[]
        if start==0:
            notes=["MH denotes Minhang MASLD. Pooled external includes Xinghua and Changning. The 3-center comparison includes only MASLD groups."]
        if start==4:
            notes=["Values are median (IQR) or n (%). P values use Mann–Whitney U, Kruskal–Wallis, Fisher exact or χ² tests as appropriate. A dash indicates unavailable or inapplicable data.", denominators_note]
        if start==37:
            notes=["Risk groups use the full cohort denominator. Participants with missing scores are unclassified. FIB-4 is also unclassified below age 35 years."]
        if start==50:
            notes=["Intervals are relative to the index date. NCAN concentrations below 0.156 ng/mL were assigned the lower limit divided by √2."]
        add(s,label,heads,rows[start:end],[T]*6+[PVAL]*3,notes=notes)
    s["blocks"][0]["formats"]=[[T]+[k]*5+[T]*3 for k in [I,I,I,PCT]]
    # Select a subset by name, retaining exactly the MASLD-only three-center test.
    labels = [
        "Age, years", "Male sex", "BMI, kg/m²", "Waist circumference, cm",
        "Hypertension / antihypertensive*", "Type 2 diabetes", "Dyslipidemia / lipid-lowering Rx*",
        "Platelets, ×10⁹/L", "AST, U/L", "ALT, U/L", "GGT, U/L", "Albumin, g/L",
        "Fasting plasma glucose, mmol/L", "HbA1c, %", "LSM, kPa", "LSM ≥8.0 kPa (primary)",
        "LSM ≥10.0 kPa (secondary)", "LSM ≥12.0 kPa (secondary)", "CAP, dB/m", "FIB-4",
        "FIB-4 gray zone (1.3/2.0–2.67)", "SAFE score*", "MASP1, ng/mL", "NCAN, ng/mL",
    ]
    short = {
        labels[4]: "Hypertension*", labels[6]: "Dyslipidemia*", labels[14]: "LSM (kPa)",
        labels[18]: "CAP (dB/m)", labels[20]: "FIB-4 gray zone",
        labels[22]: "Plasma MASP1 (ng/mL)", labels[23]: "Plasma NCAN (ng/mL)",
    }
    source = {row[0]: row for row in rows}
    assert len(source) == 55 and len(set(labels)) == 24
    core = [[short.get(k,k), *source[k][1:6], source[k][7]] for k in labels]
    main = sheet("Table1", "Table 1. Baseline characteristics of participants at the three study centers",
                 [30,24,24,23,25,23,14], "main")
    add(main, "", "Characteristic|Minhang MASLD (n = 573)|Minhang controls (n = 115)|Xinghua MASLD (n = 214)|Changning MASLD (n = 182)|Pooled external (n = 396)|P (3 MASLD centers)",
        core, [T]*6+[PVAL], notes=[
            "Values are median (IQR) or n (%). P values compare the three MASLD centers by Kruskal–Wallis or χ² test. Table S2 gives all 55 rows and the pairwise comparisons.",
            denominators_note,
            "Hypertension and dyslipidemia include corresponding drug treatment. FIB-4 gray zone spans 1.3–2.67 at ages 35–65 and 2.0–2.67 above age 65. Percentages use all participants for this category.",
            "LSM, liver stiffness measurement. CAP, controlled attenuation parameter. SAFE, Steatosis-Associated Fibrosis Estimator.",
        ], dividers={0:"Demographic and metabolic characteristics", 7:"Laboratory measurements",
                     14:"Elastography", 19:"Noninvasive scores and plasma proteins"})
    return main, flow, s


def nb(y,flag,pt=.08):
    return (np.sum(flag & y)-np.sum(flag & ~y)*pt/(1-pt))/len(y)


def ci(k,n):
    lo,hi=stats.binomtest(int(k),int(n)).proportion_ci()
    return f"{lo:.1%}–{hi:.1%}"


def indices(x):
    rng=np.random.default_rng(SEED)
    return np.hstack([rng.choice(g,(B,len(g))) for c in sorted(x.center.unique())
                      for g in [np.flatnonzero(x.center==c)]])


def locked_cuts(frames):
    development = frames[MH]
    pos, neg = [np.sort(development.loc[development.lsm_ge8.eq(i), M]) for i in (1,0)]
    exact = (pos[int(.05*len(pos))], neg[int(np.ceil(.90*len(neg)))-1])
    assert tuple(round(v,9) for v in exact) == (.079979436,.481258786)
    for cohort, x in frames.items():
        tiers = np.digitize(x[M], exact)
        assert np.array_equal(tiers, np.digitize(x[M], np.round(exact,9)))
        assert np.sum(tiers != np.digitize(x[M], [.080,.4813])) == (2 if cohort == MH else 0)
    return exact


def paired_results(frames):
    """Replay the original shared random stream, including the two individual centers.

    Average ranks give the bootstrap AUROC without refitting. Use frozen paired
    P values for the original contrasts. Apply the same test to NFS and APRI.
    """
    frozen = read("act2_dual_pairwise_masp8_vs_safe")
    assert len(frozen) == 8 and frozen.n_boot.eq(B).all() and frozen.seed.eq(SEED).all()
    paired = frozen.set_index(["cohort", "model_B"], verify_integrity=True)
    rng = np.random.default_rng(SEED)
    comparisons, metrics = {}, {}
    for c, x in frames.items():
        y = x.lsm_ge8.to_numpy(int)
        groups = [np.flatnonzero(x.center==g) for g in sorted(x.center.unique())]
        draws = np.hstack([rng.choice(g,(B,len(g))) for g in groups])
        truth = y[draws]
        n1 = truth.sum(axis=1)
        assert np.all((n1>0)&(n1<len(x)))
        for m in (M,"M2","M1","SAFE","FIB-4","NFS","APRI","SAFE_MASP1"):
            p = x[m].to_numpy()
            assert np.all((p>=0)&(p<=1))
            ranks = stats.rankdata(p[draws],axis=1)
            aucs = ((ranks*truth).sum(axis=1)-n1*(n1+1)/2)/(n1*(len(x)-n1))
            auc = roc_auc_score(y,p)
            metrics[c,m] = (auc,*np.quantile(aucs,[.025,.975]))
            if m == M:
                target, base = auc, aucs
                continue
            if c not in (MH,POOL) or m=="SAFE_MASP1" or (c==MH and m in ("NFS","APRI")):
                continue
            diff = base-aucs
            delta = target-auc
            low,high = np.quantile(diff,[.025,.975])
            pval = min(1.,2*min(np.mean(diff<=0),np.mean(diff>=0)))
            if (c,m) in paired.index:
                ref = paired.loc[c,m]
                assert (ref.n,ref.n_pos)==(len(x),y.sum())
                assert np.allclose([delta,low,high],[ref.delta_AUC,ref.CI_low,ref.CI_high],atol=.000051)
                # The original floating-point ROC implementation may break exact bootstrap ties.
                assert abs(pval-ref.p_boot_2sided) <= 2*np.mean(diff==0)+1e-12
                pval = ref.p_boot_2sided
            comparisons[c,m] = (delta,low,high,pval)
    assert len(comparisons) == 10
    return metrics, comparisons


def referral(y, flag):
    tp, npos, nr, n = int((y & flag).sum()), int(y.sum()), int(flag.sum()), len(y)
    return [f"{tp}/{npos} ({tp/npos:.1%})", f"{nr}/{n} ({nr/n:.1%})", nb(y,flag)]


def ptext(p):
    return "<.001" if p<.001 else f"{p:.3f}".lstrip("0")


def validate(frames, idx, clinical):
    lo, hi = locked_cuts(frames)
    results, pairs = paired_results(frames)
    s = sheet("TableS4","Table S4. Validation, triage, locked models and external FIB-4 gray-zone cases",
              [23,29,16,15,18,16,16,15,17,14,14,12,12])
    metrics = read("act2_dual_performance").set_index(["cohort","model"],verify_integrity=True)
    rows, summary, contrasts = [], {}, []
    for c,x in frames.items():
        y = x.lsm_ge8.eq(1)
        for m in (M,"M2","M1","SAFE","FIB-4","NFS","APRI","SAFE_MASP1"):
            r = metrics.loc[c,m]
            p = x[m]
            oe = y.sum()/p.sum()
            auc, l, h = results[c,m]
            brier = ((p-y)**2).mean()
            assert (r.n,r.n_pos)==(len(x),y.sum())
            assert np.allclose([auc,l,h,brier,1/oe,nb(y,p>=.10,.10)],
                [r.ROC_AUC,r.CI_low,r.CI_high,r.Brier,r.O_E_ratio,r.NB_010],rtol=0,atol=.000051), (c,m)
            # The referral rule uses the order statistic for MASP-8. Net benefit
            # always weights a false referral by .08/.92 at the 8% decision threshold.
            detected,referred,benefit = referral(y, p >= (lo if m==M else .08))
            rows.append([COHORT[c],name(m),len(x),y.sum(),auc,l,h,brier,oe,r.cal_slope,benefit,r.NB_010])
            delta = "Reference" if m==M and c in (MH,POOL) else "—"
            if (c,m) in pairs:
                d,dl,dh,pv = pairs[c,m]
                delta = f"{d:+.4f} ({ptext(pv)})".replace("-","−")
                contrasts.append([COHORT[c],name(m),len(x),y.sum(),d,dl,dh,pv])
            summary[c,m] = [f"{len(x)} ({y.sum()})",f"{auc:.3f} ({l:.3f}–{h:.3f})",delta,
                            f"{oe:.2f} ({r.cal_slope:.2f})",detected,referred,benefit]
    assert summary[MH,M][-3:-1] == ["158/166 (95.2%)","380/573 (66.3%)"]
    assert round(summary[MH,M][-1],3) == .242
    add(s,"A. Out-of-fold development and external validation without recalibration",
        "Cohort|Model|n|Cases|AUROC|95% CI lower|95% CI upper|Brier|O:E|Slope|NB at 8%|NB at 10%",
        rows,[T,T,I,I,D3,D3,D3,D3,D2,D2,D3,D4],[0,1],[
        "OOF, out of fold. O:E is observed cases divided by the sum of predicted probabilities. Slope is the logistic calibration slope.",
        "At 8%, MASP-8 uses the locked lower cutoff. Other models use 0.080. At 10%, all models use 0.10. The FIB-4 score model and the age-specific pathway are evaluated separately."])
    add(s,"B. Paired AUROC differences (MASP-8 minus comparator)",
        "Cohort|Comparator|n|Cases|ΔAUROC|95% CI lower|95% CI upper|P value",
        contrasts,[T,T,I,I,DELTA,D4,D4,PVAL],[0,1],[
        "Two-sided P values and percentile CIs use 2,000 paired bootstrap resamples, stratified by center for pooled external validation. Differences precede rounding. The NFS and APRI comparisons are exploratory."])
    risk_ledgers(s,frames,lo,hi)
    paths, notes = pathways(s,frames[POOL],idx)
    equations(s,frames[POOL],clinical)
    return compact_validation(summary,paths,notes), s, results


def compact_validation(summary, paths, notes):
    main = sheet("Table2","Table 2. Model performance and first-line triage for liver stiffness ≥8.0 kPa",
                 [46,11,21,17,13,17,17,9],"main")
    models = [(M,"MASP-8"),("M2","M2 (7-parameter)"),("M1","Clinical model (M1)"),
              ("SAFE","SAFE"),("FIB-4","FIB-4")]
    rows = [[label,*summary[MH,m]] for m,label in models]
    rows.extend([[label,*summary[c,M]] for c,label in
                 [(POOL,"MASP-8 — Pooled external"),(XH,"  Xinghua (tertiary)"),(CN,"  Changning (county)")]])
    for m,label in models[1:]+[("NFS","NFS"),("APRI","APRI")]:
        rows.append([label+("*" if m=="SAFE" else ""),*summary[POOL,m]])
    rows.extend(paths)
    assert len(rows)==20 and len(paths)==6
    add(main,"","Cohort / Model or Pathway|n (Cases)|AUROC (95% CI)|ΔAUROC vs MASP-8 (P)|O:E (Slope)|Detected, n (%)|Referred, n (%)|NB at 8%",
        rows,[T]*7+[D3], notes=[
        "ΔAUROC is MASP-8 minus comparator (two-sided paired bootstrap P). O:E is observed divided by expected cases. Net benefit (NB) = (true positives − false positives × 0.08/0.92) / n.",
        "Locked MASP-8 cutoffs were 0.07998 / 0.48126 (displayed as 0.080 / 0.4813). Rounding changed no external classifications. Table S4 gives the full risk tiers and dual-cutoff results.",
        "Model rows use the locked lower cutoff for MASP-8 and 8% predicted risk for comparators. The FIB-4 pathway refers gray and high risk. Unclassified participants count as nonreferrals in the full cohort.",
        "* SAFE was complete for 346/396 external participants. Multiple imputation of missing inputs (20 imputations) included the other 50 participants.",
        *notes], dividers={0:"Development (Minhang, 5×5 OOF)",5:"External validation (zero recalibration)",
                           14:"Post hoc first-line triage comparisons (external)"})
    return main


def risk_ledgers(s,frames,lo,hi):
    ledger=read("act2_dual_cutoff_ledger").query("model==@M")
    tiers=[]; rule=[]; impact=[]
    for r in ledger.itertuples():
        x=frames[r.cohort]
        group="All" if r.scope=="All" else "FIB-4 gray zone"
        if group!="All":
            x=x[x.fib4_zone.eq("gray")]
        y=x.lsm_ge8.eq(1); p=x[M]
        low=p<lo; high=p>=hi; mid=~(low|high)
        assert [len(x),y.sum(),low.sum(),mid.sum(),high.sum()]==[r.n,r.n_pos,r.n_low_risk,r.n_mid_risk,r.n_high_risk]
        if r.cohort!=MH:
            assert (low==(p<r.low_cut)).all() and (high==(p>=r.high_cut)).all()
        k=(~low & y).sum(); tn=(low & ~y).sum()
        assert np.allclose([k/y.sum(),tn/low.sum(),stats.beta.ppf(.05,k,y.sum()-k+1)],
                           [r.sensitivity,r.NPV,r.sens_1sided_95LB],atol=.000051)
        label=[COHORT[r.cohort],group]
        tiers.append([*label,len(x),y.sum(),*[v for mask in (low,mid,high) for v in [mask.sum(),(mask&y).sum(),y[mask].mean()]]])
        rule.append([*label,f"{k}/{y.sum()}",k/y.sum(),ci(k,y.sum()),stats.beta.ppf(.05,k,y.sum()-k+1),
                     f"{tn}/{low.sum()}",tn/low.sum(),ci(tn,low.sum()),(~high)[~y].mean(),y[high].mean()])
        missed=int((low&y).sum())
        rates=[1000*int(v)/len(x) for v in (low.sum(),missed)]
        assert (r.low_cut,r.high_cut)==(.080,.4813) and missed==r.missed_LSM8_n
        assert np.allclose(rates,[r.avoided_VCTE_per1000,r.missed_LSM8_per1000],atol=.05001)
        impact.append([*label,len(x),y.sum(),low.sum(),missed,*rates])
    assert rule[4][6]=="56/57" and rule[-1][6]=="11/11" and np.allclose(rule[-2][-2:],[.869,.644],atol=.0005)
    # Counts and event rates in the three nonoverlapping bands.
    add(s,"C. MASP-8 risk tiers and observed rates of LSM ≥8.0 kPa",
        "Cohort|Population|n|Cases|Low n|Low cases|Low rate|Mid n|Mid cases|Mid rate|High n|High cases|High rate",
        tiers,[T,T,I,I]+[I,I,PCT]*3,[0,1],["Low risk is below the locked lower cutoff. High risk is at or above the locked upper cutoff. Intermediate risk lies between these bands. Rates use the tier denominator. See section E for exact values."])
    add(s,"D. Performance at the lower (rule-out) and upper (rule-in) cutoffs",
        "Cohort|Population|Detected / cases|Sensitivity|95% CI for sensitivity|One-sided 95% LB|True neg. / low|NPV|95% CI for NPV|High cutoff specificity|High cutoff PPV",
        rule,[T,T,T,PCT,T,PCT,T,PCT,T,PCT,PCT],[0,1],[
        "Sensitivity and NPV apply to the low cutoff. Specificity and PPV apply to the high cutoff. Intervals are exact binomial. LB is the one-sided lower bound for sensitivity."])
    rows=[]
    for cohort in (MH,POOL):
        x=frames[cohort]
        p=x[M]
        y=x.lsm_ge8.eq(1)
        locked=np.digitize(p,[lo,hi])
        for label,a,b in [("Locked",lo,hi),("Rounded",.080,.4813)]:
            tier=np.digitize(p,[a,b])
            rows.append([COHORT[cohort],label,a,b,int((y & (p>=a)).sum()),int((p>=a).sum()),
                         int((p>=b).sum()),(p[~y]<b).mean(),int((tier!=locked).sum()),nb(y,p>=a)])
    assert [r[4:7] for r in rows]==[[158,380,146],[157,379,145],[110,266,104],[110,266,104]]
    add(s,"E. Locked versus rounded cutoffs and changes in risk classification",
        "Cohort|Cutoff precision|Low cutoff|High cutoff|Detected n|Referred n|High risk n|High cutoff specificity|Tier changes vs locked|NB at 8%",
        rows,[T,T,D9,D9,I,I,I,PCT,I,D3],[0,1],[
        f"The locked development order statistics were {lo:.9f} / {hi:.9f}. Sections A, C, D and F use the unrounded values. Detection and referral use the lower cutoff.",
        "Using 0.080 / 0.4813 changes two development tiers and no external tiers. Net benefit uses an 8% decision threshold in both rows for each cohort."])
    for i in (1,3):
        s["blocks"][-1]["formats"][i][2:4]=[D3,D4]
    add(s,"F. Crude deferrals and missed cases compared with referring everyone",
        "Cohort|Population|n|Cases|Deferred n|Missed n|Deferred per 1,000|Missed per 1,000",
        impact,[T,T,I,I,I,I,D1,D1],[0,1],[
        "Deferrals are participants below the locked lower cutoff. Counts per 1,000 use all participants in each indicated population."])


def pathways(s,x,idx):
    rr=[]; delta=[]; curve=[]
    paths=[]; capacity=[]; notes=[]
    for label,z in [("External pooled",x),("FIB-4 applicable",x[x.fib4_zone.isin(["low","gray","high"])]),
                    ("Changning",x[x.center=="CN"])]:
        y=z.lsm_ge8.eq(1)
        a=z[M]>=.08; b=z.fib4_zone.isin(["gray","high"])
        k,h=(y&a).sum(),(y&b).sum()
        rr.append([label,len(z),y.sum(),f"{k}/{y.sum()}",f"{h}/{y.sum()}",a.sum(),b.sum(),k-h,a.sum()-b.sum()])
        if label!="Changning":
            # Risk rank, not the printed four-decimal value, defines the referral set.
            limit=int(b.sum())
            p=z[M]
            cutoff=p.nlargest(limit).min()
            top=p>=cutoff
            assert limit==int(top.sum())==150 and (p>=round(cutoff,4)).sum()==149
            plus=int((y & top & ~b).sum())
            minus=int((y & ~top & b).sum())
            pv=stats.binomtest(plus,plus+minus,p=.5,alternative="two-sided").pvalue
            n=len(z)
            expected={396:(.2816,87,25,8,.005),353:(.2540,83,20,7,.019)}
            assert (round(cutoff,4),int((top&y).sum()),plus,minus,round(pv,3))==expected[n]
            symbol,scope=("†","all external") if n==396 else ("‡","FIB-4-applicable")
            for title,flag,mark in [("FIB-4 pathway",b,""),("MASP-8 first-line, ≥0.080",a,""),
                                    (f"MASP-8 equal-capacity, top {limit}",top,symbol)]:
                paths.append([f"{title} ({scope}, n = {n}){mark}",f"{n} ({y.sum()})","—","—","—",*referral(y,flag)])
            capacity.append([label,n,y.sum(),limit,cutoff,(top&y).sum(),h,plus-minus,plus,minus,pv,nb(y,top),nb(y,b)])
            notes.append(f"{symbol} n = {n}. At 150 referrals, MASP-8 vs FIB-4 yielded +{plus-minus} cases "
                         f"(discordant cases, {plus} vs {minus}, two-sided exact McNemar P = {ptext(pv)}).")
            print(f"Capacity n={n}, rank 150={cutoff:.12f}, discordant={plus} vs {minus}, exact P={pv:.12f}")
        if len(z)==len(x):
            dif=(a.astype(int)-b.astype(int)).to_numpy()[idx]
            cases=(dif*y.to_numpy()[idx]).sum(axis=1)
            assert (cases>0).all()
            l,u=np.quantile(dif.sum(axis=1)/cases,[.025,.975])
            assert (round(l,1),round(u,1))==(2.3,3.9)
            delta.append([label,(a.sum()-b.sum())/(k-h),l,u,B])
            ref=nb(y,np.ones(len(y),bool))
            for strategy,flag in [("MASP-8",a),("FIB-4 pathway",b),("Refer all",np.ones(len(y),bool))]:
                benefit=nb(y,flag)
                curve.append([strategy,flag.sum(),(y&flag).sum(),(~y&flag).sum(),benefit,(benefit-ref)*.92/.08*1000])
    assert [r[1:] for r in rr]==[[396,114,"110/114","70/114",266,150,40,116],
         [353,103,"99/103","70/103",241,150,29,91],[182,52,"51/52","32/52",125,70,19,55]]
    assert round(curve[0][-1])==202
    extra=x[x.lsm_ge8.eq(1) & ~x.fib4_zone.isin(["gray","high"])]
    counts=[(int((z[M]>=.08).sum()),len(z)) for level in ("low","age<35","missing")
            for z in [extra[extra.fib4_zone.eq(level)]]]
    assert counts==[(29,33),(9,9),(2,2)] and len(extra)==44
    add(s,"G. Post hoc comparison of first-line referral pathways",
        "Population|Participants|Cases|MASP-8 detected|FIB-4 detected|MASP-8 referrals|FIB-4 referrals|Additional cases|Additional referrals",
        rr,[T,I,I,T,T,I,I,I,I],notes=[
        "MASP-8 refers intermediate and high risk. FIB-4 refers gray and high risk. In the full analysis, age <35 years or missing FIB-4 counted as unclassified without referral.",
        "The restricted analysis excludes unclassified participants. Additional cases and referrals are the differences between MASP-8 and the FIB-4 pathway.",
        f"MASP-8 identified 29/33 low-risk FIB-4 cases, 9/9 aged <35 years (95% CI, {ci(9,9)}) and 2/2 with missing FIB-4. It identified all 70 cases detected by FIB-4."])
    add(s,"H. Additional VCTEs per additional case detected with MASP-8",
        "Population|VCTEs per case|95% CI lower|95% CI upper|Resamples",delta,[T,D1,D1,D1,I],
        notes=["The ratio uses the difference in referrals divided by the difference in cases detected. Paired percentile bootstrap resampling was stratified by center."])
    add(s,"I. Clinical utility of fixed pathways at the 8% threshold in the pooled external cohort",
        "Strategy|Referrals|True positives|False positives|Net benefit|Net VCTEs avoided per 1,000",curve,[T,I,I,I,D3,D1],
        notes=["Net VCTEs avoided per 1,000 = (strategy net benefit − refer-all net benefit) × (0.92 / 0.08) × 1,000. This weighs missed cases differently from crude deferral counts."])


    add(s,"J. Post hoc comparison at equal capacity of 150 VCTE referrals",
        "Population|n|Cases|Referred per strategy|MASP-8 cutoff|MASP-8 detected|FIB-4 detected|Extra cases|MASP-8 only|FIB-4 only|Exact McNemar P|MASP-8 NB at 8%|FIB-4 NB at 8%",
        capacity,[T,I,I,I,D4,I,I,"+0;-0;0",I,I,PVAL,D3,D3],notes=[
        "Each analysis ranks participants by unrounded MASP-8 risk. The displayed cutoffs (0.2816 and 0.2540) are the risks at rank 150 rounded to four decimals. Applying those rounded cutoffs would select 149 participants in each analysis.",
        "Discordant pairs count cases detected by only one strategy. Two-sided exact McNemar tests compare detection among participants with LSM ≥8.0 kPa. These post hoc ranks are specific to each population."])
    assert [round(r[-1],3) for r in paths]==[.159,.244,.206,.179,.245,.219]
    return paths,notes


def phenotype(clinical):
    s=sheet("TableS3","Table S3. Plasma proteins, liver stiffness, liver fat and adiposity in Minhang",
            [27,19,13,10,17,15,14,13,13,13,13,12])
    axis={"cap":"CAP","mri_pdff_pct":"MRI-PDFF","ln_lsm":"ln LSM","BMI":"BMI"}
    marker={"log2_MASP1":"log₂ MASP1","log2_NCAN":"log₂ NCAN"}
    df=read("act1_dual_protein_triaxis")
    assert len(df)==48
    subset=clinical[clinical.center.eq("MH") & clinical.mri_pdff_pct.notna()]
    complete=subset.dropna(subset=["age","sex","BMI","t2dm","ln_lsm","log2_MASP1","log2_NCAN"])
    assert (len(subset),subset.cohort_group.eq("MH_PRO").sum(),subset.BMI.isna().sum())==(120,103,3)
    assert (len(complete),complete.cohort_group.eq("MH_PRO").sum())==(117,100)
    mri=df[df.fat_axis.eq("mri_pdff_pct")]
    assert (mri.n==mri.population.map({"MH_Full":117,"MH_PRO":100})).all()
    for letter,fat in zip("AB",["cap","mri_pdff_pct"]):
        rows=[]
        for r in df[df.fat_axis==fat].itertuples():
            rows.append(["All" if r.population=="MH_Full" else "MASLD",marker[r.protein],"Yes" if r.batch_adj else "No",r.n,
                         axis[r.axis],r.beta,r.se_HC3,r.CI_low,r.CI_high,r.p_value,r.q_BH6,r.VIF])
        add(s,letter+". Standardized linear regression with "+axis[fat]+" as the liver fat measure",
            "Population|Outcome|Batch adj.|n|Predictor|β|HC3 SE|95% CI lower|95% CI upper|P value|FDR q|VIF",
            rows,[T,T,T,I,T,D3,D3,D3,D3,PVAL,PVAL,D2],[0,1,4],[
            "Each protein was modeled separately with ln LSM, liver fat and BMI, adjusting for age, sex and type 2 diabetes. Batch adjustment additionally includes assay day.",
            "β is the change in standardized log₂ protein per SD of the predictor. HC3 robust standard errors were used. Benjamini–Hochberg correction covers six tests per analysis."])
        if fat=="mri_pdff_pct":
            s["blocks"][-1]["notes"].append(
                "MRI-PDFF was measured in Minhang (n = 120, 103 MASLD and 17 controls). Three participants with MASLD lacked BMI. Complete-case regression included n = 117 overall and n = 100 with MASLD.")
    labels={"MH_Full_CONTROL_vs_PRO":"MASLD vs controls","MH_Matched_1to1_CONTROL_vs_PRO":"Matched MASLD vs controls",
            "MH_MRI_PDFF_ge5":"MRI-PDFF ≥5%",**{f"MH_PRO_LSM_ge{k}":f"LSM ≥{k}.0 kPa" for k in [8,10,12]},
            **{f"MH_PRO_CAP_ge{k}":f"CAP ≥{k} dB/m" for k in [268,280]}}
    rr=[[labels[r.population],marker.get(r.marker,r.marker),r.n0,r.n1,r.ROC_AUC,r.CI_low,r.CI_high]
        for r in read("act1_dual_protein_auc").itertuples() if r.marker in [*marker,"FLI","HSI"]]
    assert len(rr)==22
    add(s,"C. Single-marker discrimination","Comparison|Marker|Negative n|Positive n|AUROC|95% CI lower|95% CI upper",
        rr,[T,T,I,I,D3,D3,D3],[0,1],["AUROCs use increasing marker values. LSM and CAP thresholds were tested within Minhang MASLD."])
    rr=[[r.stage.replace("MASLD_LSM_","LSM ").replace(">=","≥").replace("-<","–<").replace("CONTROL","Controls"),
         r.protein,r.n,r.median,r.q25,r.q75,r.KW_p_overall] for r in read("act1_dual_protein_summary").itertuples()]
    add(s,"D. Plasma protein concentrations by stiffness category",
        "Group (LSM in kPa)|Protein|n|Median|25th percentile|75th percentile|Overall P value",rr,
        [T,T,I,D2,D2,D2,PVAL],[0,1],["Plasma concentrations are in ng/mL. The Kruskal–Wallis test compares all five groups for each protein."])
    return s


def equations(s,x,clinical):
    eq=read("act2_dual_locked_equations")
    terms={"ln_fib4":"ln(FIB-4)","log2_MASP1":"log₂(MASP1)","log2_NCAN":"log₂(NCAN)",
           "age":"Age","sex":"Male sex","t2dm":"T2DM"}
    rows=[]; notes=[]
    for m in [M,"M1","M2"]:
        e=eq[eq.model==m].set_index("term").coef_raw
        for t,v in e.items():
            rows.append([name(m),terms.get(t,t),v,round(v,4),np.exp(v) if t!="Intercept" else "—"])
        for digits in [6,4]:
            line=f"{name(m)} ({digits} decimals)    L = {e.iloc[0]:.{digits}f}"
            for t,v in e.iloc[1:].items():
                line+=f" {'+' if v>=0 else '−'} {abs(v):.{digits}f} × {terms.get(t,t)}"
            notes.append(line.replace("-","−").replace("MASP−8","MASP-8").replace("FIB−4","FIB-4"))
    clinical=clinical.set_index("study_id").loc[x.study_id]
    e=eq[eq.model==M].set_index("term").coef_raw
    z=clinical[e.index[1:]].dropna()
    p6=expit(z@e.iloc[1:]+e.iloc[0])
    p4=expit(z@e.iloc[1:].round(4)+round(e.iloc[0],4))
    shifts=int(np.sum(np.digitize(p6,[.08,.4813])!=np.digitize(p4,[.08,.4813])))
    assert (len(z),shifts)==(380,0)
    add(s,"K. Locked ridge logistic regression coefficients on the original predictor scales",
        "Model|Term|6 decimals|4 decimals|Odds ratio per unit",rows,[T,T,D6,D4,D3],[0,1],[
        "Predicted probability = 1 / [1 + exp(−L)]. Age is in years, BMI in kg/m² and plasma proteins in ng/mL. Male sex and type 2 diabetes (T2DM) are coded 1 if present and 0 otherwise.",
        *notes,f"Among {len(z)} external participants with complete inputs, rounding MASP-8 coefficients to four decimals changed {shifts} risk tiers at cutoffs 0.080 and 0.4813."])
    tests={"Step1_M2_vs_M1":"M2 vs clinical model","Step1_M2_vs_M1_joint2df":"M2 vs clinical model",
        "M2_log2_MASP1":"MASP1 in M2","M2_log2_NCAN":"NCAN in M2","Step2_M1_MASP1_vs_M1":"Add MASP1 to clinical model",
        "Step2_M1_NCAN_vs_M1":"Add NCAN to clinical model","Step2_M2_vs_M1_MASP1":"Add NCAN after MASP1",
        "Secondary_SAFE_MASP1_vs_SAFE":"Add MASP1 to SAFE","Sensitivity_sex_x_log2_NCAN":"Sex × log₂ NCAN",
        "Sensitivity_NCAN_LLOQ_div_2_M2_vs_M1":"M2 vs clinical, LLOQ/2","Sensitivity_NCAN_LLOQ_x_0.9_M2_vs_M1":"M2 vs clinical, 0.9 × LLOQ"}
    rr=[]
    for r in read("act2_dual_closed_testing").itertuples():
        kind={"LR_chi2":"LR χ²","Wald_chi2":"Wald χ²","OR_per_doubling":"OR"}[r.stat_type]
        l,h="—","—"
        if kind=="OR":
            # Do not round the four-decimal CI text a second time.
            params=re.search(r"beta=(-?\d+\.\d+), se=(\d+\.\d+)",r.note)
            beta,se=map(float,params.groups())
            l,h=np.exp(beta+np.array([-1.96,1.96])*se)
            assert np.isclose(np.exp(beta),r.stat,atol=.000005)
            if r.test=="M2_log2_MASP1" and r.analysis=="CC_Wald_per_doubling":
                assert (beta,se)==(1.463927,.204479) and round(l,3)==2.895
                print(f"M2_log2_MASP1 OR {r.stat:.3f} (95% CI {l:.3f}–{h:.3f}), unrounded lower={l:.12f}")
        rr.append(["MI-20" if r.analysis.startswith("MI20") else "Complete cases",tests[r.test],r.n,r.n_pos,kind,r.stat,r.df,l,h,r.p_value])
    add(s,"L. Closed testing and additional analyses in Minhang",
        "Analysis|Comparison or term|n|Cases|Statistic|Estimate|df|95% CI lower|95% CI upper|P value",
        rr,[T,T,I,I,T,D3,I,D3,D3,PVAL],[0,1,4],[
        "LR, likelihood ratio. ORs are per doubling in the unpenalized model, with Wald limits exp(β ± 1.96 × SE). MI-20 denotes pooled Wald tests after 20 imputations. LLOQ is the NCAN lower limit of quantification.",
        "Dashes indicate inapplicable or unavailable intervals. The first joint test compares M2 with the five-predictor clinical model."])
    cases=read("act2_dual_real_grayzone_examples")
    assert cases.case.tolist()==list(range(1, 5)) and cases.MASP8_risk_pct.between(0, 100).all()
    profiles=[]; outcomes=[]
    for r in cases.itertuples():
        match=(clinical.fib4_zone.eq("gray") & clinical.age.eq(r.age_y) & clinical["FIB-4"].round(2).eq(r.FIB4)
               & clinical.MASP1.round(2).eq(r.MASP1_ng_mL) & clinical.lsm.eq(r.measured_LSM_kPa))
        assert match.sum()==1
        q=clinical[match].iloc[0]
        assert ({"XH":"Xinghua","CN":"Changning"}[q.center],["Female","Male"][int(q.sex)],round(q.BMI,1),
                ["No","Yes"][int(q.t2dm)],round(x.loc[match.to_numpy(),M].iloc[0]*100,1))==(
                r.center,r.sex,r.BMI_kg_m2,r.T2DM,r.MASP8_risk_pct)
        profiles.append([r.case,r.center,r.age_y,r.sex,r.FIB4,r.BMI_kg_m2,r.T2DM,r.MASP1_ng_mL])
        assert r.LSM_ge8==("Yes" if q.lsm>=8 else "No")
        assert r.tier==["Low","Intermediate","High"][np.digitize(r.MASP8_risk_pct/100,[.08,.4813])]
        outcomes.append([r.case,r.proposed_action,r.MASP8_risk_pct/100,r.tier,r.measured_LSM_kPa,r.LSM_ge8])
    add(s,"M. Four illustrative external FIB-4 gray-zone cases in Fig S2",
        "Case|Center|Age (y)|Sex|FIB-4|BMI (kg/m²)|T2DM|Plasma MASP1 (ng/mL)",profiles,[I,T,I,T,D2,D1,T,D2],[1,3])
    add(s,"N. Predicted risk, proposed referral and measured liver stiffness",
        "Case|Proposed action|MASP-8 risk|Risk tier|LSM (kPa)|LSM ≥8.0 kPa",outcomes,[I,T,PCT,T,D1,T],[1,3],[
        "Patients were purposively selected from the two external centers. Risks were generated from unrounded inputs. Case numbers link sections M and N to Fig S2."])


def benchmark(frames,idx,metrics):
    s=sheet("TableS5","Table S5. Model-family benchmark for liver stiffness ≥8.0 kPa",
            [22,27,21,11,11,13,13,13,14,12,12,12])
    tab=read("act2_tabpfn_v2_predictions").set_index("study_id")
    rr=[]
    for r in read("publication_tables_v3/TableS3_Model_Challengers").itertuples():
        x=frames[r.cohort]
        is_tab=r.model.startswith("TabPFN")
        p=tab.loc[x.study_id,r.model] if is_tab else x[r.model]
        oe=x.lsm_ge8.sum()/p.sum()
        assert abs(roc_auc_score(x.lsm_ge8,p)-r.ROC_AUC)<.000051 and abs(oe-r.O_E)<.0002
        family={"Ridge":"Ridge logistic regression","Shallow HGB":"HistGradientBoosting","TabPFN v2 (offline)":"TabPFN v2"}[r.family]
        features=name(r.model.replace("TabPFN_v2_","").replace("_HGB",""))
        auc=roc_auc_score(x.lsm_ge8,p)
        bounds=metrics.get((r.cohort,r.model),(auc,r.CI_low,r.CI_high))
        rr.append([COHORT[r.cohort],family,features,r.n,r.n_pos,*bounds,r.PR_AUC,r.Brier,oe,r.cal_slope])
    assert len(rr)==28
    add(s,"A. Performance on the same development folds and external cohorts",
        "Cohort|Model family|Predictor set|n|Cases|AUROC|95% CI lower|95% CI upper|PR-AUC|Brier|O:E|Slope",
        rr,[T,T,T,I,I,D3,D3,D3,D3,D3,D2,D2],[0,1,2],[
        "OOF, out of fold. PR-AUC, area under the precision–recall curve. O:E is observed divided by expected cases. Predictor sets are defined in Table S4.",
        "TabPFN v2 used raw FIB-4. Ridge regression used ln(FIB-4). The model-specific AUROC intervals use 1,000 resamples for TabPFN v2 and 2,000 for the other models."])
    x=frames[POOL]
    y=x.lsm_ge8.to_numpy()
    p=tab.loc[x.study_id,"TabPFN_v2_M2_lite"].to_numpy()
    q=x[M].to_numpy()
    delta=roc_auc_score(y,p)-roc_auc_score(y,q)
    yi=y[idx]; n=yi.sum(axis=1)
    boot=((stats.rankdata(p[idx],axis=1)-stats.rankdata(q[idx],axis=1))*yi).sum(axis=1)/n/(len(x)-n)
    l,h=np.quantile(boot,[.025,.975])
    assert np.round([delta,l,h],4).tolist()==[.003,-.0012,.0077]
    add(s,"B. External paired comparison using the four MASP-8 predictors",
        "Cohort|Comparison|ΔAUROC|95% CI lower|95% CI upper|Resamples",
        [[COHORT[POOL],"TabPFN v2 − MASP-8",delta,l,h,B]],[T,T,DELTA,DELTA,DELTA,I],[0,1],[
        "The difference and percentile interval use paired predictions resampled within each external center."])
    return s


def subgroup(frames):
    s=sheet("TableS6","Table S6. External subgroup performance and secondary endpoints",
            [25,26,25,16,16,19,19,19,21])
    g=read("act2_dual_subgroups")
    labels={"center":"Center","sex":"Sex","age_group":"Age (y)","bmi_group":"BMI (kg/m²)","t2dm":"Type 2 diabetes"}
    levels={"center":{"XH":"Xinghua","CN":"Changning"},"sex":{"0":"Female","1":"Male"},"t2dm":{"0":"No","1":"Yes"}}
    rr=[]
    for r in g.itertuples():
        level=levels.get(r.stratum,{}).get(r.level,r.level.replace(">=","≥").replace("-","–"))
        sep=r.level==">65" and r.model in [M,"M2"]
        if sep:
            assert (r.n,r.n_pos,r.ROC_AUC)==(26,9,1.0)
        rr.append([labels[r.stratum],level,name(r.model),r.n,r.n_pos,r.ROC_AUC,r.Brier,1/r.O_E_ratio,"—" if sep else r.cal_slope])
    for group, title, note in [
        (["Center","Sex","Age (y)"], "A1. External performance by center, sex and age for LSM ≥8.0 kPa",
         "In participants aged >65 years (26 participants, 9 cases), MASP-8 and M2 showed complete separation. Slopes are omitted for these two estimates."),
        (["BMI (kg/m²)","Type 2 diabetes"], "A2. External performance by BMI and diabetes status for LSM ≥8.0 kPa",
         "BMI strata exclude six participants with missing BMI. O:E is observed cases divided by predicted cases.")]:
        add(s,title,"Subgroup|Level|Model|n|Cases|AUROC|Brier|O:E|Slope",
            [row for row in rr if row[0] in group],[T,T,T,I,I,D3,D3,D2,D2],[0,1,2],[note])
    assert sum(len(b["rows"]) for b in s["blocks"])==len(rr)==72
    rr=[]
    for r in read("act2_dual_secondary_endpoints").itertuples():
        if r.model not in (M,"M1","M2","SAFE","FIB-4","NFS","APRI","SAFE_MASP1"):
            continue
        x=frames[r.cohort]
        y=x[r.endpoint].astype(int)
        auc=roc_auc_score(y,x[r.model])
        pr=average_precision_score(y,x[r.model])
        assert (len(x),y.sum())==(r.n,r.n_pos)
        assert np.allclose([auc,pr],[r.ROC_AUC,r.PR_AUC],rtol=0,atol=.000051)
        if (r.cohort,r.endpoint,r.model)==(POOL,"lsm_ge12",M):
            assert round(auc,6)==.912520 and round(auc,3)==.913
            print(f"External MASP-8 LSM ≥12.0 kPa AUROC {auc:.12f} -> {auc:.3f}")
        rr.append([COHORT[r.cohort],"LSM ≥"+r.endpoint.split("ge")[1]+".0 kPa",name(r.model),r.n,r.n_pos,auc,pr])
    assert len(rr)==64
    for i,threshold in enumerate((10,12),1):
        endpoint=f"LSM ≥{threshold}.0 kPa"
        block=[row for row in rr if row[1]==endpoint]
        assert len(block)==32
        add(s,f"B{i}. Secondary endpoint of {endpoint}","Cohort|Endpoint|Model|n|Cases|AUROC|PR-AUC",
            block,[T,T,T,I,I,D3,D3],[0,1,2],["OOF, out of fold. PR-AUC, area under the precision–recall curve."])
    rr=[[COHORT[r.cohort],name(r.model),r.n,r.R2,r.RMSE,r.MAE,r.cal_slope,r.spearman_rho,r.p_value]
        for r in read("act2_dual_continuous_lnlsm").itertuples()]
    add(s,"C. Continuous prediction of ln LSM in the external cohorts",
        "Cohort|Predictor set|n|R²|RMSE|MAE|Slope|Spearman ρ|P value",
        rr,[T,T,I,D3,D3,D3,D2,D3,PVAL],[0,1],[
        "RMSE, root mean square error. MAE, mean absolute error. P values correspond to Spearman correlations. The basic clinical model includes age, sex, BMI and type 2 diabetes."])
    return s


def exploratory_quant():
    qdir=ROOT/"05_实验与分析结果/探索性实验定量_v3"
    org=pd.read_table(qdir/"organoid_quant_v4.tsv")
    tif=pd.read_table(qdir/"tissue_if_quant_v4.tsv")
    st=pd.read_table(qdir/"exploratory_quant_summary_stats_v4.tsv")
    s=sheet("TableS7","Table S7. Exploratory quantitative organoid and human liver tissue immunofluorescence data",
            [27,25,24,18,18,18,18,17,17])
    assert len(org)==5 and org.donor_id.is_unique
    assert tif.groupby("group").size().to_dict()=={"Control":6,"MASLD":6}
    assert not tif.duplicated(["group","sample_idx"]).any()
    org_rows=[[r.donor_id,r.NC_nile_red_dapi,r.FFA_nile_red_dapi,r.FFA_NCAN_nile_red_dapi,r.FFA_MASP1_nile_red_dapi,
               r.NC_rel_atp_pct,r.FFA_rel_atp_pct,r.FFA_NCAN_rel_atp_pct,r.FFA_MASP1_rel_atp_pct]
              for r in org.itertuples()]
    cols=["NC_nile_red_dapi","FFA_nile_red_dapi","FFA_NCAN_nile_red_dapi","FFA_MASP1_nile_red_dapi",
          "NC_rel_atp_pct","FFA_rel_atp_pct","FFA_NCAN_rel_atp_pct","FFA_MASP1_rel_atp_pct"]
    org_rows.append(["Mean",*[float(org[c].mean()) for c in cols]])
    org_rows.append(["SD",*[float(org[c].std(ddof=1)) for c in cols]])
    add(s,"A. Human liver organoid donor-level data (n = 5 paired donors, 3 replicates averaged per donor)",
        "Donor|NC (Nile Red/DAPI)|FFA (Nile Red/DAPI)|FFA+NCAN (Nile Red/DAPI)|FFA+MASP1 (Nile Red/DAPI)|NC (ATP %)|FFA (ATP %)|FFA+NCAN (ATP %)|FFA+MASP1 (ATP %)",
        org_rows,[T,D3,D3,D3,D3,D1,D1,D1,D1],[0],[
        "NC, BSA vehicle control. FFA, free fatty acids. ATP values are percentages relative to NC. Surgical tumor-adjacent specimens were obtained at Shanghai Tenth People's Hospital, Tongji University School of Medicine (ethics 23KN159)."])
    if_rows=[[r.group,f"Sample {r.sample_idx}",r.whole_field_masp1_mfi_au,r.cd31_masp1_mfi_au,
              r.cd79a_masp1_mfi_au,r.cd31_masp1_pos_area_pct,r.cd79a_masp1_pos_area_pct]
             for r in tif.itertuples()]
    add(s,"B. Human liver tissue immunofluorescence sample-level data (n = 6 Control vs n = 6 MASLD, unpaired)",
        "Group|Sample|Whole-field MASP1 MFI (a.u.)|MASP1 MFI in CD31+ (a.u.)|MASP1 MFI in CD79A+ (a.u.)|MASP1+ area in CD31+ (%)|MASP1+ area in CD79A+ (%)",
        if_rows,[T,T,D2,D2,D2,D2,D2],[0,1],[
        "Control indicates non-steatotic tumor-adjacent liver tissue. Values are per-sample averages across random fields. Surgical tumor-adjacent specimens were obtained at Shanghai Tenth People's Hospital, Tongji University School of Medicine (ethics 23KN159)."])
    org_stats=st[st.section.str.startswith("Organoid")]
    tissue_stats=st[st.section.eq("Liver tissue IF")]
    assert (len(org_stats),len(tissue_stats))==(7,5)
    paired=[[r.metric,r.comparison,r.n_group,r.omnibus_p,r.friedman_p,r.raw_p,r.adj_p]
            for r in org_stats.itertuples()]
    add(s,"C. Paired organoid comparisons",
        "Outcome|Comparison|Design|GG RM-ANOVA P|Friedman P|Paired t test P|Holm-adjusted P",
        paired,[T,T,T,PVAL,PVAL,PVAL,PVAL],[0,1,2],[
        "Repeated-measures ANOVA used the Greenhouse–Geisser correction. The ATP omnibus tests included only the three FFA groups. Holm adjustment covers the listed contrasts within each outcome."])
    tissue=[[r.metric,r.comparison,r.n_group,r.summary_a,r.summary_b,r.omnibus_p,r.raw_p]
            for r in tissue_stats.itertuples()]
    add(s,"D. Unpaired liver tissue immunofluorescence comparisons",
        "Outcome|Comparison|Design|Control|MASLD|Mann–Whitney U P|Welch t test P",
        tissue,[T,T,T,T,T,PVAL,PVAL],[0,1,2],[
        "Group summaries give mean ± SD (median). Both tests are two-sided. MFI, mean fluorescence intensity. a.u., arbitrary units."])
    return s


def make_sheets():
    clinical=read("clinical_elisa_merged")
    assert len(clinical)==1084 and clinical.study_id.is_unique
    base,flow,full=baseline(clinical)
    x=read("act2_dual_ext_predictions")
    frames={MH:read("act2_dual_mh_oof_predictions"),XH:x[x.center.eq("XH")],CN:x[x.center.eq("CN")],POOL:x}
    assert pd.concat([frames[MH],x]).study_id.is_unique
    for c,group in [(MH,"MH_PRO"),(XH,XH),(CN,CN)]:
        f=frames[c]
        raw=clinical[clinical.cohort_group.eq(group)].set_index("study_id")
        assert set(raw.index)==set(f.study_id)
        assert np.array_equal(f.fib4_zone,raw.loc[f.study_id,"fib4_zone"])
        for k in (8,10,12):
            assert np.array_equal(f[f"lsm_ge{k}"],raw.loc[f.study_id,"lsm"]>=k)
    idx=indices(x)
    compact,detail,metrics=validate(frames,idx,clinical)
    return [base,compact,flow,full,phenotype(clinical),detail,benchmark(frames,idx,metrics),
            subgroup(frames),exploratory_quant()]


BUILDER = r"""
import fs from "node:fs/promises";
import {Workbook, SpreadsheetFile, FileBlob} from "@oai/artifact-tool";
const sheets=JSON.parse(await fs.readFile("views.json","utf8"));
const latin="Times New Roman", ink="#000000";
const col=i=>String.fromCharCode(65+i);
const edge=(style="thin")=>({style,color:ink});
const ft=(size=10,bold=false,italic=false)=>({name:latin,size,bold,italic,color:ink});
// Keep related sections together in the landscape A4 print view.
const dataHeights={
  TableS2: [15.25,15.25,15.25,15.25,15.25,15.25],
  TableS3: [22.5,23.4,16,16],
  TableS4: [21.5,22,22,22,27,27,27,27,17.5,17.5,17.5,22,22,22],
  TableS6: [14,20.75,19.5,19.5,22],
  TableS7: [23.5,23.5,23.5,23.5]
};

function layout(ws,s) {
  const main=s.kind==="main", flow=s.kind==="flow", base=s.kind==="baseline";
  const first=main?0:1, N=s.widths.length;
  const row=(i,n=N)=>ws.getRangeByIndexes(i-1,first,1,n);
  const cell=(i,j)=>ws.getCell(i-1,j);
  const span=(i,value,font,height)=>{
    const rg=row(i);
    rg.merge(); cell(i,first).values=[[value]];
    rg.format.font=font; rg.format.rowHeight=height;
    rg.format.verticalAlignment="center"; rg.format.horizontalAlignment="left";
    rg.format.wrapText=true;
  };
  ws.showGridLines=false;
  for(let j=0;j<N;j++) cell(2,j+first).format.columnWidth=s.widths[j];
  if(!main) {
    ws.getRange("A1").format.columnWidth=2;
    ws.getRange("A1").format.rowHeight=5;
    cell(3,1).format.rowHeight=3; cell(4,1).format.rowHeight=3;
  }
  span(main?1:2,s.title,ft(14,true),main?25:26);
  let i=main?2:5;
  for(const [blockIndex,b] of s.blocks.entries()){
    const n=b.headers.length;
    if(b.title) span(i++,b.title,ft(11,true),21);
    const head=row(i++,n); head.values=[b.headers];
    head.format.font=ft(10,true); head.format.wrapText=true;
    head.format.horizontalAlignment="center"; head.format.verticalAlignment="center";
    head.getColumn(0).format.horizontalAlignment="left";
    head.format.rowHeight=main?32:(base?29:39);
    head.format.borders={top:edge("medium"),bottom:edge()};
    for(let k=0;k<b.rows.length;k++){
      if(b.dividers[k])span(i++,b.dividers[k],ft(10,true),17);
      const r=i++, vals=b.rows[k], line=row(r,n);
      line.values=[vals]; line.format.font=ft(); line.format.numberFormat=[b.formats[k]];
      line.format.verticalAlignment="center"; line.format.horizontalAlignment="right";
      line.format.wrapText=true;
      for(const j of b.left) line.getColumn(j).format.horizontalAlignment="left";
      if(main){
        line.format.rowHeight=s.tab==="Table1"?16:(k>=14?22:15);
        continue;
      }
      for(let j=0;j<n;j++)if(["Case","Batch adj.","Predictor","Sex","Risk tier","T2DM","Statistic",
          "95% CI for NPV","95% CI for sensitivity"].includes(b.headers[j]))
        line.getColumn(j).format.horizontalAlignment="center";
      const lines=Math.max(...vals.map((x,j)=>typeof x==="string"?Math.ceil(x.length/(s.widths[j]*1.02)):1));
      const height=dataHeights[s.tab]?.[blockIndex]??(flow?21:17);
      line.format.rowHeight=lines>1?Math.max(height,lines*14+3):height;
      if(flow){
        if([7,8,21,22].includes(r))line.format.font.bold=true;
        if([15,19,20].includes(r))line.format.rowHeight=32;
        for(let j=3;j<=9;j++){
          const L=col(j); let f;
          if(r===8)f="=SUM("+L+"9:"+L+"20)";
          else if(r===21)f="="+L+"7-"+L+"8";
          else if(r===22)f='=IF('+L+'7>0,'+L+'8/'+L+'7,"n.a.")';
          else if(j===7)f="=SUM(F"+r+":G"+r+")";
          else if(j===8)f="=SUM(D"+r+",H"+r+")";
          else if(j===9)f="=SUM(E"+r+",I"+r+")";
          if(f)cell(r,j).formulas=[[f]];
        }
      }else if(base && r<11){
        for(let j=2;j<=6;j++)cell(r,j).formulas=[["=TableS1!"+"DEFGH"[j-2]+[7,8,21,22][k]]];
      }
    }
    row(i-1,n).format.borders={bottom:edge("medium")};
    const width=s.widths.reduce((a,v)=>a+v,0);
    for(const note of b.notes){
      const lines=Math.ceil(note.length/(width*(main?1.11:1.04)));
      span(i++,note,ft(10,false,true),lines*13+4);
    }
    if(!main)cell(i++,first).format.rowHeight=base?6:8;
  }
  if(!main)ws.freezePanes.freezeRows(flow?6:2);
  return i-1;
}

const book=Workbook.create({defaultFont:latin});
const dest="tables.xlsx";
book.calculationSettings={...book.calculationSettings,mode:"auto"};
for(const s of sheets){
  const ws=book.worksheets.add(s.tab);
  ws.printLayout={orientation:"landscape",fitToPage:true,fitToWidth:1,
                  fitToHeight:["main","flow"].includes(s.kind)||s.tab==="TableS5"?1:0,
                  horizontalCentered:true, paperSize:9,
                  margins:{left:0.28,right:0.28,top:0.3,bottom:0.3,header:0.1,footer:0.1}};
}
for(const s of [...sheets].sort((a,b)=>Number(b.kind==="flow")-Number(a.kind==="flow")))
  s.end=layout(book.worksheets.getItem(s.tab),s);
book.recalculate();
const blob=await SpreadsheetFile.exportXlsx(book);
await blob.save(dest);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(dest));
for(const s of sheets){
  const ws=saved.worksheets.getItem(s.tab);
  const main=s.kind==="main";
  if(ws.getRange(main?"A1":"B2").values[0][0]!==s.title)throw new Error(s.tab);
  if(process.env.CGH_PREVIEW_DIR){
    const lastCol=col(s.widths.length-(main?1:0));
    const preview=await book.render({sheetName:s.tab,range:"A1:"+lastCol+s.end,scale:1,format:"png"});
    await fs.writeFile(process.env.CGH_PREVIEW_DIR+"/"+s.tab+".png",new Uint8Array(await preview.arrayBuffer()));
  }
  await saved.inspect({kind:"table",range:s.tab+(main?"!A2:H9":"!B5:I12"),
                       include:"values,formulas",tableMaxRows:8,tableMaxCols:8});
}
await saved.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME[?]|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
                     options:{useRegex:true,maxResults:10}});
const ws=saved.worksheets.getItem("TableS1");
const baseline=saved.worksheets.getItem("TableS2");
const change=(value,expected)=>{
  ws.getRange("D9").values=[[value]]; saved.recalculate();
  if(ws.getRange("J21").values[0][0]!==expected)throw new Error("Aggregate enrollment did not change");
  if(baseline.getRange("C9").values[0][0]!==expected-511)throw new Error("Linked enrollment did not change");
};
change(34,1083); change(0,1117); change(33,1084);
"""


def verify_book(path, specs):
    """Read-only OOXML checks before and after independent LibreOffice calculation."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        assert [n.get("name") for n in wb.iter(ns+"sheet")] == [s["tab"] for s in specs]
        strings = ["".join(t.text or "" for t in si.iter(ns+"t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        forbidden = re.compile(r"LSM ≥12\.0 kPa \(sensitivity\)|PENDING_UPLOAD|synthetic|study_id|vignette|52yo|58yo|M2_lite|(?:XH|CN|MH)-\d{4}", re.I)
        styles = ET.fromstring(z.read("xl/styles.xml"))
        fonts = {el.get("val") for el in styles.iter(ns+"name")}
        assert "Times New Roman" in fonts
        assert int(next(wb.iter(ns+"workbookView"),{}).get("activeTab","0"))==0
        formulas = 0
        for index, spec in enumerate(specs,1):
            ws = ET.fromstring(z.read(f"xl/worksheets/sheet{index}.xml"))
            setup = ws.find(ns+"pageSetup")
            assert setup.get("orientation")=="landscape" and setup.get("fitToWidth","1")=="1"
            assert ws.find(ns+"sheetPr/"+ns+"pageSetUpPr").get("fitToPage") in ["1","true"]
            main = spec["kind"]=="main"
            if main:
                assert setup.get("fitToHeight","1")=="1"
                assert len(spec["blocks"])==1 and not spec["blocks"][0]["title"]
            for key in ["pageSetup","printOptions","pageMargins","hyperlinks","drawing"]:
                assert len(ws.findall(ns+key))<=1
            for v in ws.iter(ns+"sheetView"):
                assert len(v.findall(ns+"pane"))<=1
            cells = {c.get("r"):c for c in ws.iter(ns+"c")}
            assert not any(c.get("t")=="e" for c in cells.values())
            # Scan native strings, shared strings and inline strings alike.
            for cell in cells.values():
                if cell.get("t") in ("s","str","inlineStr"):
                    value=cell.findtext(ns+"v") or "".join(t.text or "" for t in cell.iter(ns+"t"))
                    if cell.get("t")=="s":
                        value=strings[int(value)]
                    assert not forbidden.search(value), (spec["tab"],cell.get("r"))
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
            verify("A1" if main else "B2",spec["title"])
            first=1 if main else 2
            r=2 if main else 5
            for b in spec["blocks"]:
                if b["title"]:
                    verify(f"B{r}",b["title"])
                    r+=1
                for j,h in enumerate(b["headers"],first):
                    verify(f"{chr(64+j)}{r}",h)
                r+=1
                for k,row in enumerate(b["rows"]):
                    if k in b["dividers"]:
                        verify(f"A{r}",b["dividers"][k])
                        r+=1
                    for j,x in enumerate(row,first):
                        f = ((spec["kind"]=="flow" and j>=4 and (j>=8 or r in (8,21,22)))
                             or (spec["kind"]=="baseline" and r<11 and 3<=j<=7))
                        address=f"{chr(64+j)}{r}"
                        verify(address,x,f)
                        if spec["kind"]=="baseline" and f:
                            ref=cells[address].findtext(ns+"f").replace("$","").replace("'","")
                            assert ref==f"TableS1!{chr(65+j)}{[7,8,21,22][k]}"
                    r+=1
                for note in b["notes"]:
                    verify(f"{chr(64+first)}{r}",note)
                    r+=1
                r+=1
        return formulas


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    specs=make_sheets()
    assert [s["tab"] for s in specs]==["Table1","Table2",*[f"TableS{i}" for i in range(1,8)]]
    with tempfile.TemporaryDirectory(prefix="cgh-scheme4b-") as scratch:
        temp=Path(scratch)
        (temp/"node_modules").symlink_to(NODE/"node_modules",target_is_directory=True)
        (temp/"build.mjs").write_text(BUILDER,encoding="utf8")
        (temp/"views.json").write_text(json.dumps(specs,ensure_ascii=False,allow_nan=False,
             default=lambda v:v.item()),encoding="utf8")
        subprocess.run([NODE/"bin/node","build.mjs"],cwd=temp,check=True,timeout=180)
        original=temp/"tables.xlsx"
        n=verify_book(original,specs)
        assert n==60+20  # Screening ledger and linked enrollment rows.
        # Recalculate an identical disposable copy. Calc changes Excel page and font styles.
        check=temp/BOOK.name
        shutil.copyfile(original,check)
        assert check.read_bytes()==original.read_bytes()
        result=subprocess.run([sys.executable,RECALC,check,"90"],capture_output=True,text=True,timeout=125)
        print(result.stdout,result.stderr,flush=True)
        result.check_returncode()
        report=json.loads(result.stdout)
        assert report["status"]=="success" and report["total_errors"]==0 and report["total_formulas"]==n
        assert check.read_bytes()!=original.read_bytes(), "Disposable copy was not rewritten by Calc"
        assert verify_book(check,specs)==n
        with tempfile.NamedTemporaryFile(dir=BOOK.parent,suffix=".xlsx",delete=False) as out:
            out.write(original.read_bytes())
        os.replace(out.name,BOOK)
        assert verify_book(BOOK,specs)==n
        print(BOOK,{s["tab"]:sum(len(b["rows"]) for b in s["blocks"]) for s in specs})


if __name__=="__main__":
    main()
