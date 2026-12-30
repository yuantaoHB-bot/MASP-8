#!/usr/bin/env python3
"""Step 4: Act 2 full dual-protein closed testing, dual-track modeling & external validation (SAP v3.1).

Strictly uses Sheet1 MASP1 & NCAN final values merged into clinical_elisa_merged_v3.tsv.
Reuses exact saved outer CV splits (act2_mh_cv_splits_v3.tsv) for paired comparison vs M0/M1.
"""
from __future__ import annotations

import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist, chi2, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
SEED = 20261226
BOOT = 2000

M0_COLS = ["age", "sex", "BMI", "t2dm"]
M1_COLS = ["age", "sex", "BMI", "t2dm", "ln_fib4"]
M2_COLS = ["age", "sex", "BMI", "t2dm", "ln_fib4", "log2_MASP1", "log2_NCAN"]
M2_LITE_COLS = ["ln_fib4", "BMI", "t2dm", "log2_MASP1"]
M1_MASP1_COLS = M1_COLS + ["log2_MASP1"]
M1_NCAN_COLS = M1_COLS + ["log2_NCAN"]
SAFE_MASP1_COLS = ["SAFE", "log2_MASP1"]
RAW_SCORES = ["FIB-4", "SAFE", "NFS", "APRI"]

IMP_BASE_COLS = [
    "age", "sex", "height_cm", "weight_kg", "waist_cm",
    "t2dm", "diabetes", "hypertension", "dyslipidemia_rx",
    "log_plt", "log_ast", "log_alt", "log_ggt",
    "tp_g_l", "alb_g_l", "fpg", "hba1c", "log_tg", "hdl",
]
RIDGE_GRID = [0.1, 1.0, 10.0]
HGB_GRID = [(2, 100), (2, 200), (3, 100), (3, 200)]


def prepare_imp_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in ["age", "sex", "height_cm", "weight_kg", "waist_cm", "t2dm", "diabetes",
              "hypertension", "dyslipidemia_rx", "tp_g_l", "alb_g_l", "fpg", "hba1c", "hdl"]:
        out[c] = df[c].astype(float)
    for raw, logc in [("plt_10e9_l", "log_plt"), ("ast", "log_ast"), ("alt", "log_alt"),
                      ("ggt", "log_ggt"), ("tg", "log_tg")]:
        v = df[raw].astype(float)
        out[logc] = np.where(v > 0, np.log(v), np.nan)
    return out[IMP_BASE_COLS]


def compute_passive_features(imp_arr: np.ndarray, orig_df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(imp_arr, columns=IMP_BASE_COLS, index=orig_df.index)
    d["height_cm"] = d["height_cm"].clip(lower=100.0, upper=230.0)
    d["weight_kg"] = d["weight_kg"].clip(lower=25.0, upper=250.0)
    d["t2dm"] = d["t2dm"].round().clip(0, 1)
    d["diabetes"] = d["diabetes"].round().clip(0, 1)
    d["sex"] = d["sex"].round().clip(0, 1)
    d["age"] = d["age"].clip(lower=18.0, upper=100.0)

    plt = np.maximum(np.exp(d["log_plt"]), 1e-3)
    ast = np.maximum(np.exp(d["log_ast"]), 1e-3)
    alt = np.maximum(np.exp(d["log_alt"]), 1e-3)
    alb = np.maximum(d["alb_g_l"], 1.0)
    tp = np.maximum(d["tp_g_l"], alb + 0.5)
    glob_meas = orig_df["glob_g_l"].astype(float)
    glob = np.where(orig_df["tp_g_l"].isna() & glob_meas.notna() & (glob_meas > 0), glob_meas, tp - alb)
    glob = np.maximum(glob, 1.0)

    d["BMI"] = d["weight_kg"] / (d["height_cm"] / 100.0) ** 2
    d["FIB-4"] = d["age"] * ast / (plt * np.sqrt(alt))
    d["ln_fib4"] = np.log(np.maximum(d["FIB-4"], 1e-6))
    d["APRI"] = 100.0 * ast / orig_df["ast_uln"].astype(float).values / plt
    ifg_dm = np.where((d["diabetes"] == 1) | (d["fpg"] >= 6.11), 1.0, 0.0)
    d["NFS"] = -1.675 + 0.037 * d["age"] + 0.094 * d["BMI"] + 1.13 * ifg_dm + 0.99 * ast / alt - 0.013 * plt - 0.66 * alb / 10.0
    d["SAFE"] = 2.97 * d["age"] + 5.99 * np.minimum(d["BMI"], 40.0) + 62.85 * d["t2dm"] + 154.85 * np.log(ast) - 58.23 * np.log(alt) + 195.48 * np.log(glob / 10.0) - 141.61 * np.log(plt) - 75.0
    # Pass through observed protein markers untouched (0 missing)
    d["log2_MASP1"] = orig_df["log2_MASP1"].astype(float).values
    d["log2_NCAN"] = orig_df["log2_NCAN"].astype(float).values
    return d


def build_fold_imputations(tr_df: pd.DataFrame, te_dfs: list[pd.DataFrame], m_imp: int, seed: int, sample_posterior: bool = True):
    tr_raw = prepare_imp_frame(tr_df)
    te_raws = [prepare_imp_frame(t) for t in te_dfs]
    imputers, tr_feats_list = [], []
    te_feats_lists = [[] for _ in te_dfs]
    for m in range(m_imp):
        imp = IterativeImputer(sample_posterior=sample_posterior, max_iter=10, random_state=seed + m * 101)
        tr_imp = imp.fit_transform(tr_raw)
        tr_feats_list.append(compute_passive_features(tr_imp, tr_df))
        for i, (t_df, t_raw) in enumerate(zip(te_dfs, te_raws)):
            te_feats_lists[i].append(compute_passive_features(imp.transform(t_raw), t_df))
        imputers.append(imp)
    return imputers, tr_feats_list, te_feats_lists


def pool_logits(prob_list: list[np.ndarray]) -> np.ndarray:
    arr = np.vstack([np.clip(p, 1e-7, 1.0 - 1e-7) for p in prob_list])
    return expit(np.mean(logit(arr), axis=0))


def fit_predict_on_imputations(tr_feats_list, y_tr, te_feats_lists, imputers, feat_cols, kind, param, seed):
    te_preds = [[] for _ in te_feats_lists]
    artifacts = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for m, tr_feat_df in enumerate(tr_feats_list):
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(tr_feat_df[feat_cols].to_numpy(float))
            if kind == "ridge":
                model = LogisticRegression(C=param, l1_ratio=0.0, solver="lbfgs", max_iter=1000, tol=1e-8)
            elif kind == "link":
                model = LogisticRegression(C=np.inf, l1_ratio=0.0, solver="lbfgs", max_iter=1000, tol=1e-8)
            elif kind == "hgb":
                model = HistGradientBoostingClassifier(
                    max_depth=param[0], max_iter=param[1], learning_rate=0.05,
                    min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                    random_state=seed + m,
                )
            else:
                raise ValueError(f"Unknown kind: {kind}")
            model.fit(x_tr, y_tr)
            for i, te_list in enumerate(te_feats_lists):
                x_te = scaler.transform(te_list[m][feat_cols].to_numpy(float))
                te_preds[i].append(model.predict_proba(x_te)[:, 1])
            artifacts.append((imputers[m], scaler, model))
    return [pool_logits(pl) for pl in te_preds], artifacts


def nested_tune_outer_train(tr_df: pd.DataFrame, y_tr: np.ndarray, seed: int) -> dict:
    inner_cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(tr_df, y_tr))
    inner_cache = []
    for k, (itr, iva) in enumerate(inner_cv):
        imps, tr_f, [va_f] = build_fold_imputations(
            tr_df.iloc[itr], [tr_df.iloc[iva]], m_imp=1, seed=seed + k * 31, sample_posterior=False
        )
        inner_cache.append((itr, iva, imps, tr_f, va_f))

    best = {}
    tune_specs = [
        ("M0", M0_COLS, "ridge", RIDGE_GRID),
        ("M1", M1_COLS, "ridge", RIDGE_GRID),
        ("M2", M2_COLS, "ridge", RIDGE_GRID),
        ("M2_lite", M2_LITE_COLS, "ridge", RIDGE_GRID),
        ("M1_MASP1", M1_MASP1_COLS, "ridge", RIDGE_GRID),
        ("M1_NCAN", M1_NCAN_COLS, "ridge", RIDGE_GRID),
        ("SAFE_MASP1", SAFE_MASP1_COLS, "ridge", RIDGE_GRID),
        ("M2_HGB", M2_COLS, "hgb", HGB_GRID),
    ]
    for name, cols, kind, grid in tune_specs:
        best_loss, best_p = np.inf, grid[0]
        for param in grid:
            oof_p = np.full(len(y_tr), np.nan)
            for k, (itr, iva, imps, tr_f, va_f) in enumerate(inner_cache):
                [p_va], _ = fit_predict_on_imputations(tr_f, y_tr[itr], [va_f], imps, cols, kind, param, seed=seed + k)
                oof_p[iva] = p_va
            loss = log_loss(y_tr, oof_p)
            if loss < best_loss - 1e-12:
                best_loss, best_p = loss, param
        best[name] = (best_p, best_loss)
    return best


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    n = len(y)
    pred = (p >= pt).astype(int)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    return float(tp / n - fp / n * (pt / (1.0 - pt)))


def cal_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    lp = logit(np.clip(p, 1e-7, 1.0 - 1e-7))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_int = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
            c_slp = float(sm.Logit(y, sm.add_constant(lp)).fit(disp=False, maxiter=200).params[1])
    except Exception:
        c_int, c_slp = np.nan, np.nan
    return c_int, c_slp


def calc_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    c_int, c_slp = cal_intercept_slope(y, p)
    return {
        "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "O_E_ratio": float(p.sum() / y.sum()) if y.sum() > 0 else np.nan,
        "cal_intercept": c_int,
        "cal_slope": c_slp,
        "NB_010": net_benefit(y, p, 0.10),
        "NB_015": net_benefit(y, p, 0.15),
        "NB_020": net_benefit(y, p, 0.20),
        "NB_030": net_benefit(y, p, 0.30),
    }


def boot_indices(y: np.ndarray, strata: np.ndarray | None, rng: np.random.Generator, n_boot: int = BOOT):
    n = len(y)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    idx_groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    return np.hstack([g[rng.integers(0, len(g), size=(n_boot, len(g)))] for g in idx_groups])


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    return 0.0 if k == 0 else float(beta_dist.ppf(alpha, k, n - k + 1))


def dual_cutoff_eval(y: np.ndarray, p: np.ndarray, low_cut: float, high_cut: float) -> dict[str, float]:
    n, n_pos = len(y), int((y == 1).sum())
    n_neg = n - n_pos
    pred_pos = p >= low_cut
    tp = int((pred_pos & (y == 1)).sum())
    fn = n_pos - tp
    tn = int((~pred_pos & (y == 0)).sum())
    fp = n_neg - tn
    sens = tp / n_pos if n_pos > 0 else np.nan
    lb95 = clopper_pearson_lower(tp, n_pos, 0.05) if n_pos > 0 else np.nan
    spec = tn / n_neg if n_neg > 0 else np.nan
    n_avoided = int((~pred_pos).sum())
    n_high = int((p >= high_cut).sum())
    return {
        "n": n, "n_pos": n_pos, "n_low_risk": n_avoided,
        "n_mid_risk": n - n_avoided - n_high, "n_high_risk": n_high,
        "sensitivity": round(sens, 4) if np.isfinite(sens) else np.nan,
        "sens_1sided_95LB": round(lb95, 4) if np.isfinite(lb95) else np.nan,
        "specificity": round(spec, 4) if np.isfinite(spec) else np.nan,
        "PPV": round(tp / (tp + fp), 4) if (tp + fp) > 0 else np.nan,
        "NPV": round(tn / (tn + fn), 4) if (tn + fn) > 0 else np.nan,
        "avoided_VCTE_per1000": round(1000.0 * n_avoided / n, 1),
        "missed_LSM8_per1000": round(1000.0 * fn / n, 1),
        "missed_LSM8_n": fn,
        "NB_010_model": round(net_benefit(y, p, 0.10), 4),
    }


def run_closed_testing(mh: pd.DataFrame, tr_f_lock: list[pd.DataFrame], y_mh: np.ndarray) -> pd.DataFrame:
    rows = []

    def cc_lrt(label: str, c0: list[str], c1: list[str], sub_df: pd.DataFrame, df_diff: int, note: str = ""):
        cc = sub_df.dropna(subset=list(set(c0 + c1)) + ["lsm_ge8"]).copy()
        f0 = sm.Logit(cc["lsm_ge8"].astype(int), sm.add_constant(cc[c0].astype(float))).fit(disp=False, maxiter=200)
        f1 = sm.Logit(cc["lsm_ge8"].astype(int), sm.add_constant(cc[c1].astype(float))).fit(disp=False, maxiter=200)
        lr = float(2.0 * (f1.llf - f0.llf))
        pv = float(chi2.sf(lr, df_diff))
        rows.append({
            "analysis": "CC_LRT", "test": label, "n": len(cc), "n_pos": int(cc["lsm_ge8"].sum()),
            "stat_type": "LR_chi2", "stat": round(lr, 6), "df": df_diff, "p_value": pv, "note": note,
        })
        return f1

    f_m2 = cc_lrt("Step1_M2_vs_M1", M1_COLS, M2_COLS, mh, 2, "primary closed testing step 1")
    for term in ("log2_MASP1", "log2_NCAN"):
        b, se, pv = float(f_m2.params[term]), float(f_m2.bse[term]), float(f_m2.pvalues[term])
        rows.append({
            "analysis": "CC_Wald_per_doubling", "test": f"M2_{term}", "n": int(f_m2.nobs), "n_pos": int(mh.dropna(subset=M2_COLS + ["lsm_ge8"])["lsm_ge8"].sum()),
            "stat_type": "OR_per_doubling", "stat": round(float(np.exp(b)), 6), "df": 1, "p_value": pv,
            "note": f"beta={b:.6f}, se={se:.6f}, CI=[{np.exp(b-1.96*se):.4f},{np.exp(b+1.96*se):.4f}]",
        })
    cc_lrt("Step2_M1_MASP1_vs_M1", M1_COLS, M1_MASP1_COLS, mh, 1)
    cc_lrt("Step2_M1_NCAN_vs_M1", M1_COLS, M1_NCAN_COLS, mh, 1)
    cc_lrt("Step2_M2_vs_M1_MASP1", M1_MASP1_COLS, M2_COLS, mh, 1)
    cc_lrt("Secondary_SAFE_MASP1_vs_SAFE", ["SAFE"], SAFE_MASP1_COLS, mh, 1)

    mh_int = mh.copy()
    mh_int["sex_x_log2_NCAN"] = mh_int["sex"].astype(float) * mh_int["log2_NCAN"].astype(float)
    cc_lrt("Sensitivity_sex_x_log2_NCAN", M2_COLS, M2_COLS + ["sex_x_log2_NCAN"], mh_int, 1)

    # Left-censored NCAN sensitivity
    for lbl, repl in [("LLOQ_div_2", 0.156 / 2.0), ("LLOQ_x_0.9", 0.156 * 0.9)]:
        mhs = mh.copy()
        mhs["log2_NCAN"] = np.where(mhs["NCAN_left_censored"] == 1, np.log2(repl), mhs["log2_NCAN"])
        cc_lrt(f"Sensitivity_NCAN_{lbl}_M2_vs_M1", M1_COLS, M2_COLS, mhs, 2, f"censored_val={repl:.4f}")

    # Rubin-pooled MI (M=20) joint 2-df Wald test (M2 vs M1)
    M = len(tr_f_lock)
    betas, covs = [], []
    idx_p = [M2_COLS.index("log2_MASP1") + 1, M2_COLS.index("log2_NCAN") + 1]
    for fdf in tr_f_lock:
        fit = sm.Logit(y_mh, sm.add_constant(fdf[M2_COLS].astype(float))).fit(disp=False, maxiter=200)
        betas.append(fit.params.values[idx_p])
        covs.append(fit.cov_params().values[np.ix_(idx_p, idx_p)])
    betas = np.asarray(betas)
    q_bar = betas.mean(axis=0)
    u_bar = np.mean(covs, axis=0)
    b_cov = np.cov(betas.T, ddof=1)
    t_cov = u_bar + (1.0 + 1.0 / M) * b_cov
    wald2 = float(q_bar.T @ np.linalg.inv(t_cov) @ q_bar)
    rows.append({
        "analysis": "MI20_Rubin_Wald", "test": "Step1_M2_vs_M1_joint2df", "n": len(y_mh), "n_pos": int(y_mh.sum()),
        "stat_type": "Wald_chi2", "stat": round(wald2, 6), "df": 2, "p_value": float(chi2.sf(wald2, 2)),
        "note": f"M={M} Rubin pooled",
    })
    for k, term in enumerate(("log2_MASP1", "log2_NCAN")):
        se_k = float(np.sqrt(t_cov[k, k]))
        z_k = float(q_bar[k] / se_k)
        rows.append({
            "analysis": "MI20_Rubin_Wald", "test": f"M2_{term}", "n": len(y_mh), "n_pos": int(y_mh.sum()),
            "stat_type": "OR_per_doubling", "stat": round(float(np.exp(q_bar[k])), 6), "df": 1, "p_value": float(chi2.sf(z_k**2, 1)),
            "note": f"beta={q_bar[k]:.6f}, se={se_k:.6f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(OUT_DIR / "clinical_elisa_merged_v3.tsv", sep="\t")
    splits_df = pd.read_csv(OUT_DIR / "act2_mh_cv_splits_v3.tsv", sep="\t")

    mh = df[df["cohort_group"] == "MH_PRO"].reset_index(drop=True)
    xh = df[df["cohort_group"] == "XH_PRO"].reset_index(drop=True)
    cn = df[df["cohort_group"] == "CN_PRO"].reset_index(drop=True)
    ext = pd.concat([xh, cn], ignore_index=True)
    y_mh = mh["lsm_ge8"].astype(int).to_numpy()
    id_to_idx = {sid: i for i, sid in enumerate(mh["study_id"])}

    # Rebuild exact saved 25 outer folds
    outer_splits = []
    for rep in range(1, 6):
        for fold in range(1, 6):
            va_ids = splits_df[(splits_df["repeat"] == rep) & (splits_df["fold"] == fold)]["study_id"].tolist()
            va_idx = np.array([id_to_idx[s] for s in va_ids], dtype=int)
            va_set = set(va_idx.tolist())
            tr_idx = np.array([i for i in range(len(mh)) if i not in va_set], dtype=int)
            outer_splits.append((tr_idx, va_idx))

    model_names = [
        "M0", "M1", "M2", "M2_lite", "M1_MASP1", "M1_NCAN", "SAFE_MASP1",
        "MASP1_only", "NCAN_only", "M2_HGB", "FIB-4", "SAFE", "NFS", "APRI",
    ]
    oof_accum = {n: np.zeros(len(mh)) for n in model_names}
    oof_count = np.zeros(len(mh))

    for j, (tr_i, va_i) in enumerate(outer_splits):
        tr_df, va_df = mh.iloc[tr_i], mh.iloc[va_i]
        y_tr = y_mh[tr_i]
        fold_seed = SEED + j * 17
        best_j = nested_tune_outer_train(tr_df, y_tr, seed=fold_seed)
        imps, tr_f, [va_f] = build_fold_imputations(tr_df, [va_df], m_imp=20, seed=fold_seed + 500, sample_posterior=True)
        specs_j = [
            ("M0", M0_COLS, "ridge", best_j["M0"][0]),
            ("M1", M1_COLS, "ridge", best_j["M1"][0]),
            ("M2", M2_COLS, "ridge", best_j["M2"][0]),
            ("M2_lite", M2_LITE_COLS, "ridge", best_j["M2_lite"][0]),
            ("M1_MASP1", M1_MASP1_COLS, "ridge", best_j["M1_MASP1"][0]),
            ("M1_NCAN", M1_NCAN_COLS, "ridge", best_j["M1_NCAN"][0]),
            ("SAFE_MASP1", SAFE_MASP1_COLS, "ridge", best_j["SAFE_MASP1"][0]),
            ("MASP1_only", ["log2_MASP1"], "link", None),
            ("NCAN_only", ["log2_NCAN"], "link", None),
            ("M2_HGB", M2_COLS, "hgb", best_j["M2_HGB"][0]),
            ("FIB-4", ["FIB-4"], "link", None),
            ("SAFE", ["SAFE"], "link", None),
            ("NFS", ["NFS"], "link", None),
            ("APRI", ["APRI"], "link", None),
        ]
        for name, cols, kind, param in specs_j:
            [p_va], _ = fit_predict_on_imputations(tr_f, y_tr, [va_f], imps, cols, kind, param, seed=fold_seed)
            oof_accum[name][va_i] += logit(np.clip(p_va, 1e-7, 1.0 - 1e-7))
        oof_count[va_i] += 1
        if (j + 1) % 5 == 0:
            print(f"  Outer nested CV complete: {j+1}/25 folds ({time.time()-t0:.1f}s)", flush=True)

    assert (oof_count == 5).all()
    mh_oof = mh[["study_id", "center", "age", "sex", "BMI", "t2dm", "fib4_zone", "safe_zone", "lsm", "lsm_ge8", "lsm_ge10", "lsm_ge12", "log2_MASP1", "log2_NCAN"]].copy()
    for n in model_names:
        mh_oof[n] = expit(oof_accum[n] / oof_count)
    mh_oof.to_csv(OUT_DIR / "act2_dual_mh_oof_predictions_v3.tsv", sep="\t", index=False)

    # Final lock on full MH_PRO
    best_lock = nested_tune_outer_train(mh, y_mh, seed=SEED + 999)
    imps_lock, tr_f_lock, [xh_f, cn_f] = build_fold_imputations(mh, [xh, cn], m_imp=20, seed=SEED + 1999, sample_posterior=True)

    # Closed testing
    ct_df = run_closed_testing(mh, tr_f_lock, y_mh)
    ct_df.to_csv(OUT_DIR / "act2_dual_closed_testing_v3.tsv", sep="\t", index=False)

    lock_specs = [
        ("M0", M0_COLS, "ridge", best_lock["M0"][0]),
        ("M1", M1_COLS, "ridge", best_lock["M1"][0]),
        ("M2", M2_COLS, "ridge", best_lock["M2"][0]),
        ("M2_lite", M2_LITE_COLS, "ridge", best_lock["M2_lite"][0]),
        ("M1_MASP1", M1_MASP1_COLS, "ridge", best_lock["M1_MASP1"][0]),
        ("M1_NCAN", M1_NCAN_COLS, "ridge", best_lock["M1_NCAN"][0]),
        ("SAFE_MASP1", SAFE_MASP1_COLS, "ridge", best_lock["SAFE_MASP1"][0]),
        ("MASP1_only", ["log2_MASP1"], "link", None),
        ("NCAN_only", ["log2_NCAN"], "link", None),
        ("M2_HGB", M2_COLS, "hgb", best_lock["M2_HGB"][0]),
        ("FIB-4", ["FIB-4"], "link", None),
        ("SAFE", ["SAFE"], "link", None),
        ("NFS", ["NFS"], "link", None),
        ("APRI", ["APRI"], "link", None),
    ]
    locked_artifacts, eq_rows = {}, []
    ext_xh = xh[["study_id", "center", "age", "sex", "BMI", "t2dm", "fib4_zone", "safe_zone", "lsm", "lsm_ge8", "lsm_ge10", "lsm_ge12", "log2_MASP1", "log2_NCAN"]].copy()
    ext_cn = cn[["study_id", "center", "age", "sex", "BMI", "t2dm", "fib4_zone", "safe_zone", "lsm", "lsm_ge8", "lsm_ge10", "lsm_ge12", "log2_MASP1", "log2_NCAN"]].copy()
    shap_rows = []

    for name, cols, kind, param in lock_specs:
        [p_xh, p_cn], arts = fit_predict_on_imputations(tr_f_lock, y_mh, [xh_f, cn_f], imps_lock, cols, kind, param, seed=SEED + 999)
        ext_xh[name] = p_xh
        ext_cn[name] = p_cn
        locked_artifacts[name] = {"cols": cols, "kind": kind, "param": param, "artifacts": arts}
        if kind in {"ridge", "link"}:
            coefs = np.mean([m.coef_[0] for _, _, m in arts], axis=0)
            intercept = float(np.mean([m.intercept_[0] for _, _, m in arts]))
            means = np.mean([s.mean_ for _, s, _ in arts], axis=0)
            scales = np.mean([s.scale_ for _, s, _ in arts], axis=0)
            raw_coefs = coefs / scales
            raw_intercept = intercept - float(np.sum(coefs * means / scales))
            eq_rows.append({"model": name, "param": str(param), "term": "Intercept", "coef_std": round(intercept, 6), "coef_raw": round(raw_intercept, 6), "scaler_mean": np.nan, "scaler_sd": np.nan, "OR_per_raw_unit": np.nan})
            for col, cs, cr, mu, sd in zip(cols, coefs, raw_coefs, means, scales):
                eq_rows.append({"model": name, "param": str(param), "term": col, "coef_std": round(float(cs), 6), "coef_raw": round(float(cr), 6), "scaler_mean": round(float(mu), 4), "scaler_sd": round(float(sd), 4), "OR_per_raw_unit": round(float(np.exp(cr)), 4)})

        # Exact interventional linear Shapley values on XH+CN for M2 & M2_lite
        if name in {"M2", "M2_lite"}:
            phi_all = np.zeros((len(ext), len(cols)))
            base_all = 0.0
            lp_all = np.zeros(len(ext))
            for m, (_, sc, mod) in enumerate(arts):
                x_tr_s = sc.transform(tr_f_lock[m][cols].to_numpy(float))
                x_te_s = sc.transform(np.vstack([xh_f[m][cols].to_numpy(float), cn_f[m][cols].to_numpy(float)]))
                mu_bg = x_tr_s.mean(axis=0)
                w = mod.coef_[0]
                b0 = float(mod.intercept_[0] + mu_bg @ w)
                phi = (x_te_s - mu_bg) * w
                lp = mod.decision_function(x_te_s)
                assert np.allclose(b0 + phi.sum(axis=1), lp, atol=1e-10), f"SHAP additivity failed for {name}"
                phi_all += phi / len(arts)
                base_all += b0 / len(arts)
                lp_all += lp / len(arts)
            for c_i, col in enumerate(cols):
                shap_rows.append({
                    "model": name, "feature": col,
                    "mean_abs_shap": round(float(np.mean(np.abs(phi_all[:, c_i]))), 6),
                    "mean_shap": round(float(np.mean(phi_all[:, c_i])), 6),
                    "base_logit": round(base_all, 6),
                    "max_additivity_err": float(f"{np.max(np.abs(base_all + phi_all.sum(axis=1) - lp_all)):.3e}"),
                })

    ext_preds = pd.concat([ext_xh, ext_cn], ignore_index=True)
    ext_preds.to_csv(OUT_DIR / "act2_dual_ext_predictions_v3.tsv", sep="\t", index=False)
    pd.DataFrame(eq_rows).to_csv(OUT_DIR / "act2_dual_locked_equations_v3.tsv", sep="\t", index=False)
    pd.DataFrame(shap_rows).to_csv(OUT_DIR / "act2_dual_shap_v3.tsv", sep="\t", index=False)
    joblib.dump(locked_artifacts, OUT_DIR / "locked_dual_protein_models_v3.joblib")
    pd.DataFrame([{"model": "TabPFN_v2", "status": "SKIPPED_NOT_INSTALLED", "note": "Not installed in daily conda env"}]).to_csv(
        OUT_DIR / "act2_dual_optional_challengers_v3.tsv", sep="\t", index=False
    )

    # Performance & pairwise comparisons
    perf_rows, pair_rows, recal_rows = [], [], []
    eval_sets = [
        ("MH_PRO_OOF", mh, mh_oof, None),
        ("XH_PRO", xh, ext_xh, None),
        ("CN_PRO", cn, ext_cn, None),
        ("XH+CN_POOLED", ext, ext_preds, ext["center"].to_numpy()),
    ]
    for cname, raw_df, pred_df, strata in eval_sets:
        y = raw_df["lsm_ge8"].astype(int).to_numpy()
        b_idx = boot_indices(y, strata, rng, BOOT)
        for name in model_names:
            p = pred_df[name].to_numpy()
            m = calc_metrics(y, p)
            aucs = [roc_auc_score(y[row], p[row]) for row in b_idx if len(np.unique(y[row])) == 2]
            ci_lo, ci_hi = np.quantile(aucs, [0.025, 0.975])
            perf_rows.append({
                "cohort": cname, "n": len(y), "n_pos": int(y.sum()), "model": name,
                "ROC_AUC": round(m["ROC_AUC"], 4), "CI_low": round(float(ci_lo), 4), "CI_high": round(float(ci_hi), 4),
                "PR_AUC": round(m["PR_AUC"], 4), "Brier": round(m["Brier"], 4),
                "O_E_ratio": round(m["O_E_ratio"], 4), "cal_intercept": round(m["cal_intercept"], 4),
                "cal_slope": round(m["cal_slope"], 4),
                "NB_010": round(m["NB_010"], 4), "NB_015": round(m["NB_015"], 4),
                "NB_020": round(m["NB_020"], 4), "NB_030": round(m["NB_030"], 4),
            })
            if cname != "MH_PRO_OOF" and name in {"M2", "M2_lite", "M1", "SAFE_MASP1"}:
                lp = logit(np.clip(p, 1e-7, 1.0 - 1e-7))
                c_int = m["cal_intercept"]
                p_rec = expit(lp + c_int)
                recal_rows.append({
                    "cohort": cname, "model": name, "intercept_shift": round(c_int, 4),
                    "Brier_orig": round(m["Brier"], 4), "Brier_recal": round(float(brier_score_loss(y, p_rec)), 4),
                    "OE_orig": round(m["O_E_ratio"], 4), "OE_recal": round(float(p_rec.sum() / y.sum()), 4),
                })

        comps = [
            ("M2", "M1"), ("M2", "FIB-4"), ("M2", "SAFE"),
            ("M2_lite", "M2"), ("M2_lite", "M1"), ("M2_lite", "FIB-4"),
            ("SAFE_MASP1", "SAFE"), ("M1_MASP1", "M1"), ("M1_NCAN", "M1"), ("M2_HGB", "M2"),
        ]
        for ma, mb in comps:
            pa, pb = pred_df[ma].to_numpy(), pred_df[mb].to_numpy()
            d_auc = float(roc_auc_score(y, pa) - roc_auc_score(y, pb))
            d_nb10 = float(net_benefit(y, pa, 0.10) - net_benefit(y, pb, 0.10))
            deltas = np.asarray([roc_auc_score(y[row], pa[row]) - roc_auc_score(y[row], pb[row]) for row in b_idx if len(np.unique(y[row])) == 2])
            lo, hi = np.quantile(deltas, [0.025, 0.975])
            pv = min(1.0, float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))
            gate = ""
            if cname == "MH_PRO_OOF" and ma == "M2_lite" and mb == "M2":
                gate = "NON_INFERIOR_PASS" if (d_auc >= -0.01 and d_nb10 >= 0.0) else "NON_INFERIOR_FAIL"
            pair_rows.append({
                "cohort": cname, "model_A": ma, "model_B": mb,
                "delta_AUC": round(d_auc, 4), "CI_low": round(float(lo), 4), "CI_high": round(float(hi), 4),
                "p_boot_2sided": pv, "delta_NB_010": round(d_nb10, 4), "gate_note": gate,
            })

    pd.DataFrame(perf_rows).to_csv(OUT_DIR / "act2_dual_performance_v3.tsv", sep="\t", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT_DIR / "act2_dual_pairwise_v3.tsv", sep="\t", index=False)
    pd.DataFrame(recal_rows).to_csv(OUT_DIR / "act2_dual_recal_intercept_v3.tsv", sep="\t", index=False)

    # Secondary endpoints (LSM>=10, LSM>=12)
    sec_rows = []
    for ep in ("lsm_ge10", "lsm_ge12"):
        for cname, pred_df in [("MH_PRO_OOF", mh_oof), ("XH_PRO", ext_xh), ("CN_PRO", ext_cn), ("XH+CN_POOLED", ext_preds)]:
            y_ep = pred_df[ep].astype(int).to_numpy()
            for n in model_names:
                p = pred_df[n].to_numpy()
                sec_rows.append({
                    "endpoint": ep, "cohort": cname, "n": len(y_ep), "n_pos": int(y_ep.sum()), "model": n,
                    "ROC_AUC": round(float(roc_auc_score(y_ep, p)), 4),
                    "PR_AUC": round(float(average_precision_score(y_ep, p)), 4),
                })
    pd.DataFrame(sec_rows).to_csv(OUT_DIR / "act2_dual_secondary_endpoints_v3.tsv", sep="\t", index=False)

    # Continuous ln(LSM) Ridge regression
    cont_rows = []
    y_ln_mh = mh["ln_lsm"].to_numpy()
    for name, cols in [("M0", M0_COLS), ("M1", M1_COLS), ("M2", M2_COLS), ("M2_lite", M2_LITE_COLS), ("M1_MASP1", M1_MASP1_COLS)]:
        pred_xh = np.zeros(len(xh))
        pred_cn = np.zeros(len(cn))
        for m in range(20):
            sc = StandardScaler()
            x_tr = sc.fit_transform(tr_f_lock[m][cols].to_numpy(float))
            x_xh = sc.transform(xh_f[m][cols].to_numpy(float))
            x_cn = sc.transform(cn_f[m][cols].to_numpy(float))
            reg = Ridge(alpha=10.0).fit(x_tr, y_ln_mh)
            pred_xh += reg.predict(x_xh) / 20.0
            pred_cn += reg.predict(x_cn) / 20.0
        for cname, yt, yp in [
            ("XH_PRO", xh["ln_lsm"].to_numpy(), pred_xh),
            ("CN_PRO", cn["ln_lsm"].to_numpy(), pred_cn),
            ("XH+CN_POOLED", ext["ln_lsm"].to_numpy(), np.r_[pred_xh, pred_cn]),
        ]:
            rho, pv = spearmanr(yt, yp)
            cont_rows.append({
                "model": name, "cohort": cname, "n": len(yt),
                "R2": round(float(r2_score(yt, yp)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
                "MAE": round(float(mean_absolute_error(yt, yp)), 4),
                "cal_slope": round(float(np.polyfit(yp, yt, 1)[0]), 4),
                "spearman_rho": round(float(rho), 4), "p_value": float(pv),
            })
    pd.DataFrame(cont_rows).to_csv(OUT_DIR / "act2_dual_continuous_lnlsm_v3.tsv", sep="\t", index=False)

    # Dual-cutoff triage ledger
    cut_rows = []
    for mname in ("M2", "M2_lite", "M1", "SAFE_MASP1"):
        pm = mh_oof[mname].to_numpy()
        pos_p = np.sort(pm[y_mh == 1])
        neg_p = np.sort(pm[y_mh == 0])
        low_cut = float(pos_p[int(np.floor(0.05 * len(pos_p)))])
        high_cut = float(neg_p[int(np.ceil(0.90 * len(neg_p))) - 1])
        for cname, pred_df in [("MH_PRO_OOF", mh_oof), ("XH_PRO", ext_xh), ("CN_PRO", ext_cn), ("XH+CN_POOLED", ext_preds)]:
            for scope, sub in [("All", pred_df), ("FIB4_gray_zone", pred_df[pred_df["fib4_zone"] == "gray"])]:
                ev = dual_cutoff_eval(sub["lsm_ge8"].astype(int).to_numpy(), sub[mname].to_numpy(), low_cut, high_cut)
                safety = ""
                if cname == "XH+CN_POOLED" and scope == "All":
                    safety = "PASS" if (ev["sensitivity"] >= 0.95 and ev["sens_1sided_95LB"] >= 0.90) else "FAIL"
                cut_rows.append({"model": mname, "cohort": cname, "scope": scope, "low_cut": round(low_cut, 4), "high_cut": round(high_cut, 4), **ev, "safety_gate": safety})
    pd.DataFrame(cut_rows).to_csv(OUT_DIR / "act2_dual_cutoff_ledger_v3.tsv", sep="\t", index=False)

    # Subgroup fairness
    sub_rows = []
    ext_sub = ext_preds.copy()
    ext_sub["age_group"] = np.select([ext_sub["age"] < 35, ext_sub["age"] <= 65, ext_sub["age"] > 65], ["<35", "35-65", ">65"], default="missing")
    ext_sub["bmi_group"] = np.select([ext_sub["BMI"].isna(), ext_sub["BMI"] < 24, ext_sub["BMI"] < 28, ext_sub["BMI"] >= 28], ["missing", "<24", "24-<28", ">=28"], default="missing")
    for strat_col in ("center", "sex", "age_group", "bmi_group", "t2dm"):
        for val, g in ext_sub.groupby(strat_col):
            if val == "missing" or len(g) < 10 or len(np.unique(g["lsm_ge8"])) < 2:
                continue
            ys = g["lsm_ge8"].astype(int).to_numpy()
            for mname in ("M2", "M2_lite", "M1", "SAFE_MASP1", "SAFE", "FIB-4"):
                p = g[mname].to_numpy()
                _, slp = cal_intercept_slope(ys, p)
                sub_rows.append({
                    "stratum": strat_col, "level": str(val), "n": len(g), "n_pos": int(ys.sum()), "model": mname,
                    "ROC_AUC": round(float(roc_auc_score(ys, p)), 4),
                    "Brier": round(float(brier_score_loss(ys, p)), 4),
                    "O_E_ratio": round(float(p.sum() / ys.sum()), 4),
                    "cal_slope": round(slp, 4) if np.isfinite(slp) else np.nan,
                })
    pd.DataFrame(sub_rows).to_csv(OUT_DIR / "act2_dual_subgroups_v3.tsv", sep="\t", index=False)

    # Optional illustrations use separate inputs with columns vignette, FIB4, BMI, T2DM and MASP1_ng_ml.
    inputs = os.environ.get("MASP8_VIGNETTES_TSV")
    if inputs:
        v = pd.read_table(inputs)
        b = {r["term"]: r["coef_raw"] for r in eq_rows if r["model"] == "M2_lite"}
        lp = (b["Intercept"] + b["ln_fib4"] * np.log(v.FIB4) + b["BMI"] * v.BMI
              + b["t2dm"] * v.T2DM + b["log2_MASP1"] * np.log2(v.MASP1_ng_ml))
        out = v[["vignette", "MASP1_ng_ml"]].copy()
        out["M2_lite_risk_pct"] = [round(100.0 * float(expit(x)), 1) for x in lp]
        out.to_csv(OUT_DIR / "act2_dual_typical_cases_v3.tsv", sep="\t", index=False)

    print(f"Step 4 dual-protein complete in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
