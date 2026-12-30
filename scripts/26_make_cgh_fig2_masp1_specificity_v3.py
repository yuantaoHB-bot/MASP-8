#!/usr/bin/env python3
"""Minhang plasma MASP1 gradient and simultaneous robust regression estimates."""
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import kruskal
from cgh_v3_draw import Page, read, prob, RED, BLUE, GRAY, INK, RULE


def main():
    summary = read("act1_dual_protein_summary")
    groups = summary[summary.protein.eq("MASP1")].set_index("stage", verify_integrity=True)
    keys = ["CONTROL", "MASLD_LSM_<8", "MASLD_LSM_8-<10", "MASLD_LSM_10-<12", "MASLD_LSM_>=12"]
    groups = groups.loc[keys]
    raw = read("clinical_elisa_merged", usecols=["cohort_group", "lsm", "MASP1"])
    cases = raw[raw.cohort_group == "MH_PRO"]
    samples = [raw.loc[raw.cohort_group.eq("MH_CONTROL"), "MASP1"]]
    for a, b in [(0, 8), (8, 10), (10, 12), (12, np.inf)]:
        samples.append(cases.loc[cases.lsm.between(a, b, inclusive="left"), "MASP1"])
    assert list(map(len, samples)) == groups.n.tolist() == [115, 407, 81, 31, 54]
    assert np.allclose([np.quantile(s, [.25, .5, .75]) for s in samples],
                       groups[["q25", "median", "q75"]], atol=.000051, rtol=0)
    kw = kruskal(*samples).pvalue
    assert np.allclose(kw, groups.KW_p_overall, atol=0) and kw < .001
    reg = read("act1_dual_protein_triaxis")
    reg = reg[(reg.population == "MH_Full") & (reg.fat_axis == "cap") & ~reg.batch_adj]
    reg = reg.set_index(["protein", "axis"], verify_integrity=True)
    assert len(reg) == 6 and reg.n.eq(678).all()
    assert (reg.CI_low <= reg.beta).all() and (reg.beta <= reg.CI_high).all()

    p = Page(74)
    p.header(3, 2.5, "A", "Plasma MASP1 across liver stiffness stages (Minhang)")
    p.header(81, 2.5, "B", f"Multivariable specificity of plasma MASP1 and NCAN (Minhang, n = {reg.n.iloc[0]})")
    p.label(14, 10.4, "Kruskal–Wallis " + prob(kw), INK, align="left")
    ax = p.axes(14, 16, 61, 42)
    labels = ["Control", "<8", "8–<10", "10–<12", "≥12"]
    y = groups["median"].to_numpy()
    ax.errorbar(range(5), y, yerr=[y-groups.q25, groups.q75-y], fmt="o", ms=4.9,
                capsize=3, color=RED, elinewidth=1.35, capthick=1.05)
    ax.set(xlim=(-.48, 4.48), ylim=(4, 40), yticks=[5, 10, 15, 20, 25, 30, 35, 40],
           ylabel="Plasma MASP1, median (IQR), ng/mL", xlabel="Liver stiffness in MASLD (kPa)")
    ax.set_xticks(range(5), [f"{label}\n(n = {n})" for label, n in zip(labels, groups.n)])
    ax.set_ylabel(ax.get_ylabel(), color=RED)
    ax.tick_params(axis="y", colors=RED)
    ax.spines["left"].set_color(RED)
    ax.axvline(.5, lw=.6, ls="--", color=RULE)

    ax = p.axes(104, 16, 55, 42)
    ax.set(xlim=(-.4, .76), ylim=(-.5, 2.5), xticks=[-.4, -.2, 0, .2, .4, .6],
           xlabel="Standardized β per 1-SD predictor (95% CI)")
    ax.set_yticks([2, 1, 0], ["Liver stiffness\n(ln LSM)", "Steatosis\n(CAP)", "Adiposity\n(BMI)"])
    ax.axvline(0, lw=.7, ls="--", color=GRAY)
    # Use a lowered Arial numeral (Arial lacks the U+2082 glyph on this host).
    for protein, color, marker, dy, x in [("MASP1", RED, "o", .18, 104), ("NCAN", BLUE, "s", -.18, 132)]:
        p.rule(x, 10.4, x+5, 10.4, color, 1.05, marker=marker, markevery=[1], ms=3.8)
        for dx, shift, s in [(7, 0, "log"), (10.35, .63, "2"), (11.9, 0, f"({protein})")]:
            p.label(x+dx, 10.4+shift, s, color, align="left")
        for pos, field in zip([2, 1, 0], ["ln_lsm", "cap", "BMI"]):
            r = reg.loc[(f"log2_{protein}", field)]
            yy = pos + dy
            ax.plot([r.CI_low, r.CI_high], [yy, yy], color=color, lw=1.25)
            ax.plot(r.beta, yy, marker, color=color, ms=4.7)
            p.label(162, 16+14*(2.5-yy), prob(r.q_BH6, "q"), color,
                    bold=r.q_BH6 < .05, align="left")
    p.finish("Fig2")


if __name__ == "__main__":
    main()
