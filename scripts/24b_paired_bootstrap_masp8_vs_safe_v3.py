#!/usr/bin/env python3
"""Replay script 09's paired ROC bootstrap from frozen predictions, without refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = Path(__file__).resolve().parents[2] / "05_实验与分析结果/临床基线与分诊_v3"
SEED, BOOT = 20261226, 2000
MODEL = "M2_lite"
COMPARATORS = ("SAFE", "M1", "FIB-4", "M2")


def indices(rng, df, stratified):
    if not stratified:
        return rng.integers(0, len(df), size=(BOOT, len(df)))
    # Match np.unique order in 09, sharing the exact same resample across models.
    centers = df.center.to_numpy()
    groups = [np.flatnonzero(centers == c) for c in np.unique(centers)]
    return np.hstack([g[rng.integers(0, len(g), size=(BOOT, len(g)))] for g in groups])


def main():
    rng = np.random.default_rng(SEED)
    old = pd.read_table(DATA / "act2_dual_pairwise_v3.tsv").set_index(
        ["cohort", "model_A", "model_B"], verify_integrity=True)
    mh = pd.read_table(DATA / "act2_dual_mh_oof_predictions_v3.tsv")
    ext = pd.read_table(DATA / "act2_dual_ext_predictions_v3.tsv")
    assert (len(mh), len(ext)) == (573, 396)
    assert ext.center.tolist() == ["XH"] * 214 + ["CN"] * 182
    assert pd.concat([mh, ext]).study_id.is_unique
    rows = []
    for cohort, df in [("MH_PRO_OOF", mh), ("XH_PRO", ext[ext.center.eq("XH")]),
                       ("CN_PRO", ext[ext.center.eq("CN")]), ("XH+CN_POOLED", ext)]:
        # Consume both single-center draws to reproduce the pooled stream.
        pooled = cohort == "XH+CN_POOLED"
        draws = indices(rng, df, pooled)
        if cohort in ("XH_PRO", "CN_PRO"):
            continue
        y = df.lsm_ge8.to_numpy(int)
        assert np.array_equal(y, df.lsm >= 8)
        keep = (y[draws].min(axis=1) != y[draws].max(axis=1))
        assert keep.sum() == BOOT
        observed, samples = {}, {}
        for model in (MODEL, *COMPARATORS):
            p = df[model].to_numpy()
            assert np.all((0 <= p) & (p <= 1))
            observed[model] = roc_auc_score(y, p)
            samples[model] = np.array([roc_auc_score(y[i], p[i]) for i in draws[keep]])
        for model in COMPARATORS:
            diff = samples[MODEL] - samples[model]
            lo, hi = np.quantile(diff, [.025, .975])
            pval = min(1., 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
            values = dict(delta_AUC=round(float(observed[MODEL] - observed[model]), 4),
                          CI_low=round(float(lo), 4), CI_high=round(float(hi), 4),
                          p_boot_2sided=float(pval))
            if model != "SAFE":
                ref = old.loc[(cohort, MODEL, model)]
                assert all(np.isclose(ref[k], v, atol=1e-12, rtol=0) for k, v in values.items())
            rows.append(dict(cohort=cohort, n=len(df), n_pos=int(y.sum()), model_A="MASP-8",
                             model_B=model, **values, seed=SEED, n_boot=BOOT,
                             stratified_by_center=pooled))
    result = pd.DataFrame(rows)
    assert len(result) == 8
    target = DATA / "act2_dual_pairwise_masp8_vs_safe_v3.tsv"
    text = result.to_csv(sep="\t", index=False)
    if target.exists():
        assert target.read_text() == text, "Companion changed. Review before replacing it."
    else:
        with target.open("x") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
