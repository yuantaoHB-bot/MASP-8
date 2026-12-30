#!/usr/bin/env python3
"""Genetic and tissue context. Historical FinnGen phenotypes are distinct from VCTE."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from matplotlib.ticker import NullLocator
from cgh_v3_draw import Page, prob, DRY, RED, BLUE, INK, GRAY, RULE, PAL


def forest(p):
    mr = pd.read_table(DRY/"mr_top_candidates.tsv")
    mr = mr[mr.protein.isin(["NCAN", "MASP1"])].set_index(["cohort", "protein"], verify_integrity=True)
    p.header(3, 2.5, "A", "FinnGen R12 cis-MR estimates")
    for x, name, alignment in [(3, "Outcome", "left"), (38, "Protein", "left"), (84, "Odds ratio per SD", "center"),
                               (137, "OR (95% CI)", "center"), (168, "P value", "center")]:
        p.label(x, 10, name, bold=True, align=alignment)
    p.rule(3, 13.5, 177, 13.5)
    ax = p.axes(57, 14, 54, 32)
    ax.set_xscale("log")
    ax.set(xlim=(.16, 1.56), ylim=(-.5, 3.5), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([.2, .3, .5, 1, 1.5], ["0.2", "0.3", "0.5", "1.0", "1.5"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(1, color=GRAY, ls="--", lw=.75)
    for j, (cohort, label) in enumerate([("FinnGen_R12_NAFLD", "NAFLD"),
                                          ("FinnGen_R12_FibroCirrhosis", "Fibrosis/cirrhosis")]):
        p.label(3, 22+16*j, label, INK, True, "left")
        for k, (gene, c, mk) in enumerate([("NCAN", BLUE, "s"), ("MASP1", RED, "o")]):
            row = mr.loc[(cohort, gene)]
            lo, hi, value = row.mr_or_lci95, row.mr_or_uci95, row.mr_or
            assert .16 < lo < value < hi < 1.56 and row.ukb_overlap == "0%"
            if gene == "MASP1":
                assert prob(row.mr_pval) == ["P = .583", "P = .888"][j] and lo < 1 < hi
            yy = j*2+k
            y = 18+8*yy
            p.label(38, y, gene, c, True, "left")
            ax.plot([lo, hi], [3-yy]*2, color=c, lw=1.15)
            ax.plot(value, 3-yy, marker=mk, ms=4.6, color=c)
            p.label(137, y, f"{value:.3f} ({lo:.3f}–{hi:.3f})")
            p.label(168, y, prob(row.mr_pval))
    p.rule(3, 30, 54, 30)
    p.rule(114, 30, 177, 30)


def linkage(p):
    df = pd.read_table(DRY/"locus_19p13_tm6sf2_ncan_audit.tsv")
    df = df[df.cohort.eq("FinnGen_R12_NAFLD")].set_index("rsID", verify_integrity=True)
    reference = "rs58542926"
    assert df.loc[reference, "annotation"].startswith("TM6SF2")
    p.header(3, 56, "B", "Linkage disequilibrium at 19p13.11 and the FinnGen NAFLD association")
    p.label(3, 64, "Reference: TM6SF2 E167K (rs58542926)", align="left")
    for x, s, align in [(3, "Variant", "left"), (46, "FinnGen P", "center"),
                        (89, "LD with reference (r²)", "center"), (136, "EUR (r² / D′)", "center"),
                        (166, "FIN (r² / D′)", "center")]:
        p.label(x, 71, s, bold=True, align=align)
    p.rule(3, 74, 177, 74)
    ax = p.axes(63, 75, 52, 21)
    ax.set(xlim=(-.02, 1.055), ylim=(-.5, 2.5), yticks=[], xticks=[0, .25, .5, .75, 1])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
    for i, (gene, rs) in enumerate([("NCAN", "rs3761077"), ("NCAN", "rs2228603"), ("TM6SF2", reference)]):
        row = df.loc[rs]
        assert row.annotation.startswith(gene) and row.chr == 19
        y = 78.5+7*i
        p.label(3, y, f"{gene} {rs}", align="left", style="italic")
        p.label(46, y, prob(row.p_out))
        eu, fi = [row[f"r2_1000G_{region}_vs_TM6SF2"] for region in ["EUR", "FIN"]]
        assert (round(eu, 3), round(fi, 3)) == [(.479, .787), (.762, .848), (1., 1.)][i]
        ax.plot([eu, fi], [2-i+.105, 2-i-.105], color=RULE, lw=1.1)
        for region, r, x, dy, color, marker in [("EUR", eu, 136, .105, BLUE, "o"),
                                                 ("FIN", fi, 166, -.105, INK, "s")]:
            dprime = row[f"Dprime_1000G_{region}"]
            ax.plot(r, 2-i+dy, color=color, marker=marker, ms=3.5)
            p.label(x, y, f"{r:.3f} / {dprime:.3f}", color)
    for x, marker, color, region in [(5, "o", BLUE, "EUR"), (20, "s", INK, "FIN")]:
        p.rule(x, 99.5, x, 99.5, color, 0, marker=marker, ms=3.5, markevery=[0])
        p.label(x+2.5, 99.5, region, color, align="left")


def tissue(p):
    s = pd.read_table(DRY/"gse135251_masp1_ncan_sample_level.tsv")
    tests = pd.read_table(DRY/"gse135251_masp1_ncan_stats.tsv")
    tests = tests[tests.gene.eq("MASP1")].set_index("test", verify_integrity=True)
    assert s.gsm.is_unique and s.MASP1_log2cpm.notna().all()
    ctrl = s[s.disease == "Control"].MASP1_log2cpm.to_numpy()
    cases = s[s.disease == "NAFLD"]
    values = cases.MASP1_log2cpm.to_numpy()
    stages = [cases[cases.fibrosis_stage_num == k].MASP1_log2cpm.to_numpy() for k in range(5)]
    assert len(ctrl) == 10 and len(values) == sum(map(len, stages)) == 206
    results = []
    for test, a, b in [("Control_vs_MASLD", ctrl, values),
                       ("CasesOnly_F0F2_vs_F3F4", np.concatenate(stages[:3]), np.concatenate(stages[3:]))]:
        r = tests.loc[test]
        assert (len(a), len(b)) == (r.n_a, r.n_b)
        assert np.allclose([np.median(a), np.median(b)], [r.median_a, r.median_b])
        assert np.isclose(mannwhitneyu(a, b).pvalue, r.pval, rtol=1e-8, atol=0)
        results.append(r)
    assert results[0].median_diff > 0 > results[1].median_diff
    assert [prob(r.pval) for r in results] == ["P < .001", "P = .004"]
    p.header(3, 108.5, "C", "Hepatic MASP1 mRNA in GSE135251")
    rng = np.random.default_rng(20261226)
    for j, (x, w, groups, names, title) in enumerate([
        (15, 51, [ctrl, values], ["Control", "NAFL/MASH"], "Control vs NAFL/MASH"),
        (80, 96, stages, [f"F{k}" for k in range(5)], "Cases only, F3–4 vs F0–2")]):
        r = results[j]
        sub = (r.median_b, r.median_a) if j else (r.median_a, r.median_b)
        p.label(x+w/2, 118, f"{title}: {sub[0]:.2f} vs {sub[1]:.2f}, {prob(r.pval)}", bold=True)
        ax = p.axes(x, 124, w, 40)
        ax.set(xlim=(.45, len(groups)+.55), ylim=(5.45, 8.45), yticks=[5.5, 6, 6.5, 7, 7.5, 8])
        if j == 0:
            ax.set_ylabel("Hepatic MASP1 (log2[CPM + 1])")
        for k, vals in enumerate(groups, 1):
            color = (GRAY if k == 1 else RED) if not j else (BLUE if k <= 3 else RED)
            assert vals.min() > 5.55 and vals.max() < 8.35
            ax.scatter(k+rng.uniform(-.38, -.025, len(vals)), vals, s=5.5,
                       c=color, alpha=.35, edgecolors="none")
            ax.boxplot(vals, positions=[k+.17], widths=.26, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="white", edgecolor=color, lw=.85),
                       medianprops=dict(color=color, lw=1.35), capprops=dict(color=color, lw=.8),
                       whiskerprops=dict(color=color, lw=.8), manage_ticks=False)
        ax.set_xticks(range(1, len(groups)+1), [f"{s}\n(n = {len(v)})" for s, v in zip(names, groups)])
        if j:
            ax.axvline(3.5, color=RULE, ls="--", lw=.7)


def main():
    p = Page(176)
    forest(p)
    linkage(p)
    tissue(p)
    p.finish("FigS1")


if __name__ == "__main__":
    main()
