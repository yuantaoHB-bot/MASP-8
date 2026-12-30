#!/usr/bin/env python3
"""Frozen external risks, paired ROC contrasts, quintile calibration and decision analysis."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.metrics import roc_curve, roc_auc_score
from cgh_v3_draw import Page, read, prob, external, POOL, MODEL, RED, BLUE, INK, GRAY, RULE, PAL

# Model labels, colors and line/point identities are shared across all panels.
STYLE = {MODEL: ("MASP-8", RED, "-", "o", 1.45),
         "SAFE": ("SAFE", BLUE, "--", "s", 1.12),
         "M1": ("Clinical model", INK, "-.", "^", 1.06),
         "FIB-4": ("FIB-4", GRAY, ":", None, 1.15)}


def key(page, x, y, model, suffix=""):
    name, color, ls, mk, lw = STYLE[model]
    page.rule(x, y, x+8, y, color, lw, ls=ls)
    if mk:
        page.rule(x+4, y, x+4, y, color, 0, marker=mk, ms=3.7, markevery=[0])
    page.label(x+10, y, name+suffix, align="left", bold=model == MODEL)


def unit_axes(ax, xl, yl):
    ax.set(xlabel=xl, ylabel=yl, xlim=(-.021, 1.02), ylim=(-.021, 1.02),
           xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.plot([0, 1], [0, 1], ls="--", lw=.75, color=PAL["light_grey"], zorder=0)


def roc(p, data, perf):
    y = data.lsm_ge8.to_numpy()
    pairs = read("act2_dual_pairwise_masp8_vs_safe")
    pairs = pairs[(pairs.cohort == POOL) & (pairs.model_A == "MASP-8")].set_index("model_B",
                                                                                 verify_integrity=True)
    assert pairs.n.eq(len(y)).all() and pairs.n_boot.eq(2000).all()
    p.header(3, 2.5, "A", f"Pooled external ROC curves (XH+CN, n = {len(y)})")
    ax = p.axes(14, 10, 55, 55)
    unit_axes(ax, "1 − Specificity", "Sensitivity")
    auc = {}
    for k in reversed(STYLE):
        _, color, ls, mk, lw = STYLE[k]
        pred = data[k].to_numpy()
        fpr, tpr, _ = roc_curve(y, pred, drop_intermediate=False)
        auc[k] = roc_auc_score(y, pred)
        assert np.isclose(auc[k], perf.loc[k, "ROC_AUC"], atol=5e-5)
        ax.plot(fpr, tpr, ls=ls, lw=lw, color=color, marker=mk, ms=3, markevery=(35, 85))
    assert [f"{auc[k]:.3f}" for k in STYLE] == ["0.857", "0.785", "0.785", "0.735"]
    for i, k in enumerate(STYLE):
        key(p, 79+49*(i % 2), 14+6*(i//2), k, f" ({auc[k]:.3f})")
    p.rule(78, 26.2, 176, 26.2, INK, .75)
    for x, title, align in [(79, "Paired comparison", "left"), (135, "ΔAUROC (95% CI)", "center"),
                            (168, "P value", "center")]:
        p.label(x, 30.5, title, bold=True, align=align)
    p.rule(78, 34.5, 176, 34.5)
    for i, k in enumerate(["M1", "SAFE", "FIB-4"]):
        r = pairs.loc[k]
        assert abs(auc[MODEL]-auc[k]-r.delta_AUC) < .000051 and r.p_boot_2sided < .001
        yy = 39.5+8.2*i
        p.label(79, yy, "MASP-8 vs " + STYLE[k][0], align="left")
        p.label(135, yy, f"{r.delta_AUC:+.4f} ({r.CI_low:.4f} to {r.CI_high:.4f})")
        p.label(168, yy, prob(r.p_boot_2sided))
    p.rule(78, 60.8, 176, 60.8, INK, .75)


def calibration(p, data, perf):
    y = data.lsm_ge8.to_numpy()
    p.header(3, 79, "B", f"Zero-recalibration external calibration (XH+CN, n = {len(y)})")
    ax = p.axes(14, 101, 65, 56)
    unit_axes(ax, "Predicted probability", "Observed proportion with LSM ≥8.0 kPa")
    for i, k in enumerate([MODEL, "M1"]):
        pred = data[k].to_numpy()
        _, color, ls, mk, lw = STYLE[k]
        oe = y.sum()/pred.sum()  # Frozen O_E_ratio stores the reciprocal.
        slope = sm.Logit(y, sm.add_constant(logit(np.clip(pred, 1e-7, 1-1e-7)))).fit(
            disp=False, maxiter=200).params[1]
        assert abs(1/oe-perf.loc[k, "O_E_ratio"]) < .000051
        assert abs(slope-perf.loc[k, "cal_slope"]) < .000051
        assert (round(oe, 2), round(slope, 2)) == [(.98, .88), (.96, .80)][i]
        key(p, 14, 87.5+5.6*i, k, f" (O:E = {oe:.2f}, slope = {slope:.2f})")
        groups = data.groupby(pd.qcut(pred, 5, labels=False), observed=True)
        assert len(groups) == 5 and groups.size().sum() == len(data)
        ax.plot(groups[k].mean(), groups.lsm_ge8.mean(), marker=mk, ms=4.4, lw=lw, ls=ls, color=color)
    ax.text(.83, .906, "Ideal", ha="center", va="center", color=GRAY, rotation=40)


def decisions(p, data, perf):
    p.header(91, 79, "C", "Net VCTEs avoided per 1,000 vs refer-all (XH+CN)")
    ax = p.axes(104, 101, 71, 56)
    for i, k in enumerate(STYLE):
        key(p, 104+39*(i % 2), 87.5+5.6*(i//2), k)
    ax.set(xlim=(4.5, 35.5), ylim=(-75, 490), yticks=[-50, 0, 100, 200, 300, 400],
           xlabel="Risk threshold (%)", ylabel="Net VCTEs avoided per 1,000")
    ax.set_xticks([5, 8, 10, 15, 20, 25, 30, 35])
    ax.axhline(0, lw=.8, color=GRAY, ls="--", zorder=0)
    ax.axvline(8, lw=.75, color=PAL["light_grey"], ls="--", zorder=0)
    ax.text(35, -31, "Refer all", va="center", ha="right", color=GRAY)
    y = data.lsm_ge8.to_numpy(bool)
    thresholds = np.arange(5, 36)
    odds = thresholds / (100-thresholds)
    all_nb = y.mean()-(~y).mean()*odds
    for k in reversed(STYLE):
        _, color, ls, mk, lw = STYLE[k]
        referred = data[k].to_numpy()[:, None] >= thresholds[None, :]/100
        nb = referred[y].sum(axis=0)/len(y) - referred[~y].sum(axis=0)/len(y)*odds
        assert abs(nb[5] - perf.loc[k, "NB_010"]) < .000051
        avoided = (nb-all_nb)/odds * 1000
        assert avoided.min() > -70 and avoided.max() < 460
        ax.plot(thresholds, avoided, color=color, lw=lw, ls=ls, marker=mk, ms=3.35,
                markevery=(3, 5))
        if k == MODEL:
            count = avoided[3]
            assert round(count) == 202
            ax.annotate(f"MASP-8: {count:.0f}/1,000 at 8%", (8, count), xytext=(9.2, 439),
                        ha="left", va="center", color=RED, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=RED, lw=.72, shrinkB=3,
                                        connectionstyle="angle,angleA=180,angleB=90"))
    ax.tick_params(axis="x", pad=3)


def main():
    data = external()
    perf = read("act2_dual_performance")
    perf = perf[perf.cohort.eq(POOL)].set_index("model", verify_integrity=True)
    assert perf.n.eq(len(data)).all() and perf.n_pos.eq(data.lsm_ge8.sum()).all()
    p = Page(170)
    roc(p, data, perf)
    calibration(p, data, perf)
    decisions(p, data, perf)
    p.finish("Fig3")


if __name__ == "__main__":
    main()
