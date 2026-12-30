#!/usr/bin/env python3
"""Step 12: Offline local TabPFN v2 challenger benchmark (M1, M2, M2_lite).

Runs strictly offline (HF_HUB_OFFLINE=1) using the pre-cached checkpoint:
  /Users/yuantao1998/Library/Caches/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
Zero patient data ever leave the local machine.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from tabpfn import TabPFNClassifier

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
CKPT_PATH = Path("/Users/yuantao1998/Library/Caches/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt")

BASE_IMPUTE_COLS = ["age", "sex", "BMI", "t2dm", "fib4", "log2_MASP1", "log2_NCAN"]
FEAT_SETS = {
    "TabPFN_v2_M1": ["age", "sex", "BMI", "t2dm", "fib4"],
    "TabPFN_v2_M2": ["age", "sex", "BMI", "t2dm", "fib4", "log2_MASP1", "log2_NCAN"],
    "TabPFN_v2_M2_lite": ["BMI", "t2dm", "fib4", "log2_MASP1"],
}
M_OOF = 3
M_LOCK = 5
N_ESTIMATORS = 4
SEED = 20261230


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "log2_MASP1" not in out.columns and "MASP1" in out.columns:
        out["log2_MASP1"] = np.log2(np.clip(out["MASP1"].astype(float), 1e-6, None))
    if "log2_NCAN" not in out.columns and "NCAN" in out.columns:
        out["log2_NCAN"] = np.log2(np.clip(out["NCAN"].astype(float), 1e-6, None))
    if "fib4" not in out.columns:
        if "FIB-4" in out.columns:
            out["fib4"] = out["FIB-4"].astype(float)
        elif "FIB4" in out.columns:
            out["fib4"] = out["FIB4"].astype(float)
    if "sex" in out.columns and out["sex"].dtype == object:
        out["sex"] = out["sex"].map({"M": 1.0, "F": 0.0, "male": 1.0, "female": 0.0}).astype(float)
    return out


def cal_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(p, 1e-6, 1 - 1e-6)
    lp = logit(p_clip)
    lr_slope = LogisticRegression(C=1e6, solver="lbfgs")
    lr_slope.fit(lp.reshape(-1, 1), y)
    slope = float(lr_slope.coef_[0, 0])
    # Calibration intercept with offset = lp
    lr_int = LogisticRegression(C=1e6, solver="lbfgs", fit_intercept=True)
    lr_int.fit(np.zeros((len(y), 1)), y)
    intercept = float(np.mean(y) - np.mean(p_clip))
    return {
        "ROC_AUC": float(roc_auc_score(y, p_clip)),
        "PR_AUC": float(average_precision_score(y, p_clip)),
        "Brier": float(brier_score_loss(y, p_clip)),
        "O_E_ratio": float(np.sum(y) / np.sum(p_clip)),
        "cal_slope": slope,
        "cal_diff": intercept,
    }


def boot_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> None:
    t0 = time.time()
    ckpt_sha = sha256_file(CKPT_PATH)
    print(f"Checkpoint: {CKPT_PATH}")
    print(f"SHA-256:    {ckpt_sha}")

    df = ensure_features(pd.read_csv(RES_DIR / "clinical_elisa_merged_v3.tsv", sep="\t"))
    splits = pd.read_csv(RES_DIR / "act2_mh_cv_splits_v3.tsv", sep="\t")

    mh = df[df["cohort_group"] == "MH_PRO"].copy().reset_index(drop=True)
    xh = df[df["cohort_group"] == "XH_PRO"].copy().reset_index(drop=True)
    cn = df[df["cohort_group"] == "CN_PRO"].copy().reset_index(drop=True)
    ext = pd.concat([xh, cn], ignore_index=True)

    # Align splits
    id_to_idx = {sid: i for i, sid in enumerate(mh["study_id"])}
    y_mh = mh["lsm_ge8"].astype(int).to_numpy()
    y_ext = ext["lsm_ge8"].astype(int).to_numpy()

    # Check split column names
    fold_cols = [c for c in splits.columns if c.startswith("rep") or c.startswith("fold")]
    if "repeat" in splits.columns and "fold" in splits.columns:
        repeats = sorted(splits["repeat"].unique())
    else:
        repeats = [0]
    print(f"MH_PRO={len(mh)} (pos={y_mh.sum()}), XH={len(xh)}, CN={len(cn)}, repeats={repeats}")

    oof_logits = {m: np.zeros((len(mh), len(repeats)), dtype=float) for m in FEAT_SETS}
    ext_logits = {m: np.zeros(len(ext), dtype=float) for m in FEAT_SETS}

    # --- 1) Repeated 5-fold CV OOF in MH_PRO ---
    for r_i, rep in enumerate(repeats):
        sub_sp = splits[splits["repeat"] == rep] if "repeat" in splits.columns else splits
        fold_map = {row["study_id"]: int(row["fold"]) for _, row in sub_sp.iterrows()}
        folds = np.array([fold_map[sid] for sid in mh["study_id"]])
        unique_folds = sorted(np.unique(folds))
        for f in unique_folds:
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            X_tr_raw = mh.iloc[tr_idx][BASE_IMPUTE_COLS].to_numpy(dtype=float)
            X_va_raw = mh.iloc[va_idx][BASE_IMPUTE_COLS].to_numpy(dtype=float)
            y_tr = y_mh[tr_idx]

            acc_va = {m: np.zeros(len(va_idx), dtype=float) for m in FEAT_SETS}
            for mi in range(M_OOF):
                imp = IterativeImputer(random_state=SEED + rep * 100 + f * 10 + mi, max_iter=10)
                X_tr_imp = pd.DataFrame(imp.fit_transform(X_tr_raw), columns=BASE_IMPUTE_COLS)
                X_va_imp = pd.DataFrame(imp.transform(X_va_raw), columns=BASE_IMPUTE_COLS)
                for mname, cols in FEAT_SETS.items():
                    clf = TabPFNClassifier(
                        device="cpu",
                        n_estimators=N_ESTIMATORS,
                        n_jobs=1,
                        random_state=SEED + mi,
                        model_path=str(CKPT_PATH),
                    )
                    clf.fit(X_tr_imp[cols].to_numpy(dtype=np.float32), y_tr)
                    p_va = np.clip(clf.predict_proba(X_va_imp[cols].to_numpy(dtype=np.float32))[:, 1], 1e-6, 1 - 1e-6)
                    acc_va[mname] += logit(p_va) / M_OOF
            for mname in FEAT_SETS:
                oof_logits[mname][va_idx, r_i] = acc_va[mname]
        print(f"Finished repeat {rep} ({time.time() - t0:.1f}s)", flush=True)

    # --- 2) Full MH_PRO fit -> XH+CN pooled external validation ---
    X_mh_raw = mh[BASE_IMPUTE_COLS].to_numpy(dtype=float)
    X_ext_raw = ext[BASE_IMPUTE_COLS].to_numpy(dtype=float)
    for mi in range(M_LOCK):
        imp = IterativeImputer(random_state=SEED + 9000 + mi, max_iter=10)
        X_mh_imp = pd.DataFrame(imp.fit_transform(X_mh_raw), columns=BASE_IMPUTE_COLS)
        X_ext_imp = pd.DataFrame(imp.transform(X_ext_raw), columns=BASE_IMPUTE_COLS)
        for mname, cols in FEAT_SETS.items():
            clf = TabPFNClassifier(
                device="cpu",
                n_estimators=N_ESTIMATORS,
                n_jobs=1,
                random_state=SEED + 500 + mi,
                model_path=str(CKPT_PATH),
            )
            clf.fit(X_mh_imp[cols].to_numpy(dtype=np.float32), y_mh)
            p_ext = np.clip(clf.predict_proba(X_ext_imp[cols].to_numpy(dtype=np.float32))[:, 1], 1e-6, 1 - 1e-6)
            ext_logits[mname] += logit(p_ext) / M_LOCK
    print(f"Finished locked external fit ({time.time() - t0:.1f}s)", flush=True)

    # --- 3) Save predictions & performance tables ---
    pred_rows = []
    for i, sid in enumerate(mh["study_id"]):
        row = {"study_id": sid, "cohort_group": "MH_PRO_OOF", "lsm_ge8": int(y_mh[i])}
        for mname in FEAT_SETS:
            row[mname] = float(expit(oof_logits[mname][i].mean()))
        pred_rows.append(row)
    for i, row_e in ext.iterrows():
        row = {"study_id": row_e["study_id"], "cohort_group": row_e["cohort_group"], "lsm_ge8": int(y_ext[i])}
        for mname in FEAT_SETS:
            row[mname] = float(expit(ext_logits[mname][i]))
        pred_rows.append(row)
    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(RES_DIR / "act2_tabpfn_v2_predictions_v3.tsv", sep="\t", index=False)

    perf_rows = []
    eval_cohorts = [
        ("MH_PRO_OOF", pred_df[pred_df["cohort_group"] == "MH_PRO_OOF"]),
        ("XH_PRO", pred_df[pred_df["cohort_group"] == "XH_PRO"]),
        ("CN_PRO", pred_df[pred_df["cohort_group"] == "CN_PRO"]),
        ("XH_CN_POOLED", pred_df[pred_df["cohort_group"].isin(["XH_PRO", "CN_PRO"])]),
    ]
    for cname, cdf in eval_cohorts:
        yc = cdf["lsm_ge8"].to_numpy()
        for mname in FEAT_SETS:
            pc = cdf[mname].to_numpy()
            cm = cal_metrics(yc, pc)
            lo, hi = boot_auc_ci(yc, pc)
            perf_rows.append({
                "cohort": cname,
                "n": len(cdf),
                "n_pos": int(yc.sum()),
                "model": mname,
                "ROC_AUC": round(cm["ROC_AUC"], 4),
                "CI_low": round(lo, 4),
                "CI_high": round(hi, 4),
                "PR_AUC": round(cm["PR_AUC"], 4),
                "Brier": round(cm["Brier"], 4),
                "O_E_ratio": round(cm["O_E_ratio"], 4),
                "cal_slope": round(cm["cal_slope"], 4),
                "ckpt_sha256": ckpt_sha[:16],
                "n_estimators": N_ESTIMATORS,
                "device": "cpu",
            })
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(RES_DIR / "act2_tabpfn_v2_performance_v3.tsv", sep="\t", index=False)
    print(perf_df[["cohort", "model", "ROC_AUC", "CI_low", "CI_high", "PR_AUC", "Brier", "O_E_ratio", "cal_slope"]].to_string(index=False))

    # Append/update optional challengers table
    chal_path = RES_DIR / "act2_dual_optional_challengers_v3.tsv"
    if chal_path.exists():
        chal = pd.read_csv(chal_path, sep="\t")
        chal = chal[~chal["model"].str.startswith("TabPFN_v2")]
        merged = pd.concat([chal, perf_df], ignore_index=True)
    else:
        merged = perf_df
    merged.to_csv(chal_path, sep="\t", index=False)
    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
