#!/usr/bin/env python3
"""Read quantitative organoid (n=5 paired) and human liver tissue IF
(n=6 Control vs n=6 MASLD unpaired) datasets, compute summary statistics, and
compose publication-grade Figure S3 (Panels A-I) for CGH submission.

Zero modification of fluorescence pixel values. Run with conda env `daily`.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.linewidth"] = 0.8
mpl.rcParams["xtick.major.width"] = 0.8
mpl.rcParams["ytick.major.width"] = 0.8

ROOT = Path(__file__).resolve().parents[2]
RAW_ORG = ROOT / "04_数据与样本清单/显微图像原档_只读/organoid_compressed"
RAW_IF = ROOT / "06_图件/Fig5/hepatic_masp1_tissue_if.png"
OUT_DATA = ROOT / "05_实验与分析结果/探索性实验定量_v3"
OUT_FIG = ROOT / "06_图件"
DPI = 300
FOV_UM = 350.0
BAR_UM = 50.0

# Separate, locally supplied study inputs. Read without overwriting either table.
ORG_DATA = pd.read_table(OUT_DATA / "organoid_quant_v4.tsv")
IF_DATA = pd.read_table(OUT_DATA / "tissue_if_quant_v4.tsv")
assert len(ORG_DATA) == 5 and ORG_DATA.donor_id.is_unique
assert IF_DATA.groupby("group").size().to_dict() == {"Control": 6, "MASLD": 6}
assert not IF_DATA.duplicated(["group", "sample_idx"]).any()


def rm_anova_gg(df: pd.DataFrame, cols: list[str]) -> tuple[float, int, int, float, float, float]:
    X = df[cols].to_numpy(dtype=float)
    n, k = X.shape
    grand = X.mean()
    sub_means = X.mean(axis=1, keepdims=True)
    cond_means = X.mean(axis=0, keepdims=True)
    ss_cond = n * np.sum((cond_means - grand) ** 2)
    ss_err = np.sum((X - sub_means - cond_means + grand) ** 2)
    df1, df2 = k - 1, (n - 1) * (k - 1)
    F = (ss_cond / df1) / (ss_err / df2)
    S = np.cov(X, rowvar=False, ddof=1)
    dc = S - S.mean(axis=1, keepdims=True) - S.mean(axis=0, keepdims=True) + S.mean()
    eps = (np.trace(dc) ** 2) / ((k - 1) * np.sum(dc ** 2))
    eps = float(min(1.0, max(1.0 / (k - 1), eps)))
    p_unc = float(stats.f.sf(F, df1, df2))
    p_gg = float(stats.f.sf(F, df1 * eps, df2 * eps))
    return float(F), df1, df2, eps, p_unc, p_gg


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "P < .001"
    return f"P = .{round(p * 1000):03d}" if p < 1.0 else "P = 1.000"


def export_data_and_stats() -> dict:
    OUT_DATA.mkdir(parents=True, exist_ok=True)

    rows = []
    # Organoid Nile Red
    nile_cols = ["NC_nile_red_dapi", "FFA_nile_red_dapi", "FFA_NCAN_nile_red_dapi", "FFA_MASP1_nile_red_dapi"]
    F_n, df1_n, df2_n, eps_n, _, pgg_n = rm_anova_gg(ORG_DATA, nile_cols)
    _, pfr_n = stats.friedmanchisquare(*[ORG_DATA[c] for c in nile_cols])
    nile_pairs = [
        ("NC_nile_red_dapi", "FFA_nile_red_dapi", "NC vs FFA"),
        ("FFA_nile_red_dapi", "FFA_NCAN_nile_red_dapi", "FFA vs FFA+NCAN"),
        ("FFA_nile_red_dapi", "FFA_MASP1_nile_red_dapi", "FFA vs FFA+MASP1"),
        ("FFA_NCAN_nile_red_dapi", "FFA_MASP1_nile_red_dapi", "FFA+NCAN vs FFA+MASP1"),
    ]
    raw_pn = [float(stats.ttest_rel(ORG_DATA[a], ORG_DATA[b]).pvalue) for a, b, _ in nile_pairs]
    _, holm_pn, _, _ = multipletests(raw_pn, method="holm")
    nile_map = {}
    for (_, _, lbl), rp, hp in zip(nile_pairs, raw_pn, holm_pn):
        nile_map[lbl] = float(hp)
        rows.append(dict(section="Organoid (Nile Red)", comparison=lbl, n_group="5 paired",
                         metric="Nile Red / DAPI ratio", summary_a="", summary_b="",
                         omnibus_test="GG RM-ANOVA / Friedman", omnibus_p=pgg_n,
                         friedman_p=float(pfr_n), pairwise_test="Paired t (Holm)",
                         raw_p=rp, adj_p=float(hp)))

    # Organoid ATP
    atp_cols_3 = ["FFA_rel_atp_pct", "FFA_NCAN_rel_atp_pct", "FFA_MASP1_rel_atp_pct"]
    F_a, df1_a, df2_a, eps_a, _, pgg_a = rm_anova_gg(ORG_DATA, atp_cols_3)
    _, pfr_a = stats.friedmanchisquare(*[ORG_DATA[c] for c in atp_cols_3])
    atp_pairs = [
        ("FFA_rel_atp_pct", "FFA_NCAN_rel_atp_pct", "FFA vs FFA+NCAN"),
        ("FFA_rel_atp_pct", "FFA_MASP1_rel_atp_pct", "FFA vs FFA+MASP1"),
        ("FFA_NCAN_rel_atp_pct", "FFA_MASP1_rel_atp_pct", "FFA+NCAN vs FFA+MASP1"),
    ]
    raw_pa = [float(stats.ttest_rel(ORG_DATA[a], ORG_DATA[b]).pvalue) for a, b, _ in atp_pairs]
    _, holm_pa, _, _ = multipletests(raw_pa, method="holm")
    atp_map = {}
    for (_, _, lbl), rp, hp in zip(atp_pairs, raw_pa, holm_pa):
        atp_map[lbl] = float(hp)
        rows.append(dict(section="Organoid (ATP)", comparison=lbl, n_group="5 paired",
                         metric="Relative ATP (% of NC)", summary_a="", summary_b="",
                         omnibus_test="GG RM-ANOVA (3 FFA groups) / Friedman", omnibus_p=pgg_a,
                         friedman_p=float(pfr_a), pairwise_test="Paired t (Holm)",
                         raw_p=rp, adj_p=float(hp)))

    # Tissue IF
    if_metrics = [
        ("whole_field_masp1_mfi_au", "Whole-field MASP1 MFI (a.u.)"),
        ("cd31_masp1_mfi_au", "MASP1 MFI within CD31+ (a.u.)"),
        ("cd31_masp1_pos_area_pct", "MASP1+ area within CD31+ (%)"),
        ("cd79a_masp1_mfi_au", "MASP1 MFI within CD79A+ (a.u.)"),
        ("cd79a_masp1_pos_area_pct", "MASP1+ area within CD79A+ (%)"),
    ]
    if_pvals = {}
    for col, label in if_metrics:
        ctrl = IF_DATA.loc[IF_DATA.group == "Control", col].to_numpy()
        masld = IF_DATA.loc[IF_DATA.group == "MASLD", col].to_numpy()
        _, pmw = stats.mannwhitneyu(ctrl, masld, alternative="two-sided")
        _, pw = stats.ttest_ind(ctrl, masld, equal_var=False)
        if_pvals[col] = (float(pmw), float(pw))
        rows.append(dict(
            section="Liver tissue IF", comparison="Control vs MASLD", n_group="6 vs 6 unpaired",
            metric=label,
            summary_a=f"{ctrl.mean():.2f} ± {ctrl.std(ddof=1):.2f} (med {np.median(ctrl):.2f})",
            summary_b=f"{masld.mean():.2f} ± {masld.std(ddof=1):.2f} (med {np.median(masld):.2f})",
            omnibus_test="Mann-Whitney U", omnibus_p=float(pmw),
            friedman_p=np.nan, pairwise_test="Welch t (2-sided)",
            raw_p=float(pw), adj_p=float(pmw),
        ))

    pd.DataFrame(rows).to_csv(OUT_DATA / "exploratory_quant_summary_stats_v4.tsv", sep="\t", index=False)
    print(f"Exported summary statistics to {OUT_DATA}")
    return dict(nile_pgg=pgg_n, nile_pfr=float(pfr_n), nile_map=nile_map,
                atp_pgg=pgg_a, atp_pfr=float(pfr_a), atp_map=atp_map,
                if_pvals=if_pvals)


def add_bracket(ax, x1, x2, y, h, text, fontsize=6.5, color="#1F2937"):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.75, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y + h * 1.35, text, ha="center", va="bottom",
            fontsize=fontsize, color=color)


def style_clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.2, width=0.8, labelsize=7.2, colors="#1F2937")


def build_fig_s3(st: dict) -> None:
    fig = plt.figure(figsize=(9.6, 11.4), dpi=DPI, facecolor="white")
    # Three vertical bands: Organoids (A+B+C), Tissue IF (D), Tissue IF Quant (E-I)
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.12, 0.90, 0.66],
        left=0.045, right=0.985, top=0.968, bottom=0.045,
        hspace=0.145,
    )

    # ---- Band 1: Panel A (left) + Panels B & C (right) ----
    band1 = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.52, 1.0], wspace=0.18
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=band1[0], wspace=0.035, hspace=0.035)
    cols_a = [
        ("NC", "Image041", "NC"),
        ("FFA", "Image024", "FFA"),
        ("NCAN", "Image025", "FFA + NCAN"),
        ("MASP1", "Image044", "FFA + MASP1"),
    ]
    rows_a = [
        ("_ch00.png", "DAPI", "#D62728"),
        ("_ch01.png", "Nile Red", "#B59300"),
        (".png", "DAPI / Nile Red", "#1F2937"),
    ]
    for r_idx, (suffix, rlabel, lcolor) in enumerate(rows_a):
        for c_idx, (grp, stem, clabel) in enumerate(cols_a):
            ax = fig.add_subplot(gs_a[r_idx, c_idx])
            with Image.open(RAW_ORG / grp / f"{stem}{suffix}") as im:
                arr = np.array(im.convert("RGB"))
            H, W, _ = arr.shape
            ax.imshow(arr)
            bar_px = (BAR_UM / FOV_UM) * W
            x0, x1, y_bar = 0.05 * W, 0.05 * W + bar_px, 0.925 * H
            ax.plot([x0, x1], [y_bar, y_bar], color="#FFFFFF", lw=1.7, solid_capstyle="butt", zorder=5)
            ax.text(0.5 * (x0 + x1), 0.885 * H, "50 µm", color="#FFFFFF",
                    fontsize=5.3, fontweight="bold", ha="center", va="bottom", zorder=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r_idx == 0:
                ax.set_title(clabel, fontsize=8.0, fontweight="bold", pad=4.5, color="#111827")
            if c_idx == 0:
                ax.set_ylabel(rlabel, fontsize=7.6, fontweight="bold", labelpad=5.5, color=lcolor)

    # Panel B & C stacked on right
    gs_bc = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=band1[1], hspace=0.40)
    org_colors = ["#64748B", "#1F2937", "#1F5F8B", "#B42318"]
    org_labels = ["NC", "FFA", "FFA+\nNCAN", "FFA+\nMASP1"]
    xs = np.arange(4)

    # Panel B: Nile Red / DAPI
    ax_b = fig.add_subplot(gs_bc[0])
    nile_cols = ["NC_nile_red_dapi", "FFA_nile_red_dapi", "FFA_NCAN_nile_red_dapi", "FFA_MASP1_nile_red_dapi"]
    Y_nile = ORG_DATA[nile_cols].to_numpy()
    for i in range(Y_nile.shape[0]):
        ax_b.plot(xs, Y_nile[i], color="#94A3B8", lw=0.8, alpha=0.6, zorder=1)
    for j in range(4):
        vals = Y_nile[:, j]
        ax_b.scatter(np.full(5, xs[j]), vals, s=26, color=org_colors[j], edgecolor="white", linewidth=0.5, zorder=3)
        mu, sd = vals.mean(), vals.std(ddof=1)
        ax_b.errorbar(xs[j], mu, yerr=sd, fmt="none", ecolor="#111827", elinewidth=1.0, capsize=3.5, capthick=1.0, zorder=4)
        ax_b.plot([xs[j] - 0.18, xs[j] + 0.18], [mu, mu], color="#111827", lw=1.4, zorder=4)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(org_labels, fontsize=6.9)
    ax_b.set_ylabel("Nile Red / DAPI ratio", fontsize=7.6, fontweight="bold", color="#111827")
    ax_b.set_title("Organoid lipid accumulation (n = 5 donors)", fontsize=7.9, fontweight="bold", pad=6, color="#111827")
    ax_b.set_ylim(0, 5.75)
    ax_b.set_xlim(-0.45, 3.45)
    style_clean_ax(ax_b)
    add_bracket(ax_b, 0, 1, 4.18, 0.14, fmt_p(st["nile_map"]["NC vs FFA"]), fontsize=6.0)
    add_bracket(ax_b, 1, 2, 4.18, 0.14, fmt_p(st["nile_map"]["FFA vs FFA+NCAN"]), fontsize=6.0)
    add_bracket(ax_b, 2, 3, 4.18, 0.14, fmt_p(st["nile_map"]["FFA+NCAN vs FFA+MASP1"]), fontsize=6.0)
    add_bracket(ax_b, 1, 3, 4.92, 0.14, fmt_p(st["nile_map"]["FFA vs FFA+MASP1"]), fontsize=6.0)

    # Panel C: Relative ATP
    ax_c = fig.add_subplot(gs_bc[1])
    atp_cols = ["NC_rel_atp_pct", "FFA_rel_atp_pct", "FFA_NCAN_rel_atp_pct", "FFA_MASP1_rel_atp_pct"]
    Y_atp = ORG_DATA[atp_cols].to_numpy()
    ax_c.axhline(100, color="#CBD5E1", lw=0.9, ls="--", zorder=0)
    for i in range(Y_atp.shape[0]):
        ax_c.plot(xs, Y_atp[i], color="#94A3B8", lw=0.8, alpha=0.6, zorder=1)
    for j in range(4):
        vals = Y_atp[:, j]
        ax_c.scatter(np.full(5, xs[j]), vals, s=26, color=org_colors[j], edgecolor="white", linewidth=0.5, zorder=3)
        mu, sd = vals.mean(), vals.std(ddof=1)
        if sd > 0:
            ax_c.errorbar(xs[j], mu, yerr=sd, fmt="none", ecolor="#111827", elinewidth=1.0, capsize=3.5, capthick=1.0, zorder=4)
        ax_c.plot([xs[j] - 0.18, xs[j] + 0.18], [mu, mu], color="#111827", lw=1.4, zorder=4)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(org_labels, fontsize=6.9)
    ax_c.set_ylabel("Relative ATP (% of NC)", fontsize=7.6, fontweight="bold", color="#111827")
    ax_c.set_title("Organoid viability (n = 5 donors)", fontsize=7.9, fontweight="bold", pad=6, color="#111827")
    ax_c.set_ylim(0, 128)
    ax_c.set_yticks([0, 25, 50, 75, 100, 125])
    ax_c.set_xlim(-0.45, 3.45)
    style_clean_ax(ax_c)
    add_bracket(ax_c, 1, 2, 104, 3.0, "ns", fontsize=6.3)
    add_bracket(ax_c, 1, 3, 113, 3.0, f"RM-ANOVA {fmt_p(st['atp_pgg'])}", fontsize=6.0)

    # ---- Band 2: Panel D (Human Liver Tissue IF, cropped strictly past x=78) ----
    ax_d = fig.add_subplot(outer[1])
    with Image.open(RAW_IF) as im:
        if_arr = np.array(im.convert("RGB"))
    crop = if_arr[:, 78:, :]  # pure white seam at x=58..80; 0 pixels of microscopy modified
    ch, cw, _ = crop.shape
    ax_d.imshow(crop, extent=[0, cw, ch, 0], aspect="equal")
    ax_d.set_xlim(-72, cw)
    ax_d.set_ylim(ch, 0)
    ax_d.axis("off")
    ax_d.text(-36, 221.5, "Control", rotation=90, ha="center", va="center",
              fontsize=9.2, fontweight="bold", color="#111827")
    ax_d.text(-36, 527.0, "MASLD", rotation=90, ha="center", va="center",
              fontsize=9.2, fontweight="bold", color="#111827")

    # ---- Band 3: Panels E-I (Liver tissue IF quantification, n=6 vs n=6 unpaired) ----
    gs_ei = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[2], wspace=0.46)
    specs = [
        ("whole_field_masp1_mfi_au", "Whole-field MASP1", "MFI (a.u.)", 36),
        ("cd31_masp1_mfi_au", "CD31$^+$ regions", "MASP1 MFI (a.u.)", 162),
        ("cd31_masp1_pos_area_pct", "CD31$^+$ regions", "MASP1$^+$ area (%)", 82),
        ("cd79a_masp1_mfi_au", "CD79A$^+$ regions", "MASP1 MFI (a.u.)", 212),
        ("cd79a_masp1_pos_area_pct", "CD79A$^+$ regions", "MASP1$^+$ area (%)", 118),
    ]
    jitter = np.array([-0.11, -0.05, -0.01, 0.03, 0.07, 0.11])
    for idx, (col, title, ylabel, ymax) in enumerate(specs):
        ax = fig.add_subplot(gs_ei[idx])
        ctrl = IF_DATA.loc[IF_DATA.group == "Control", col].to_numpy()
        masld = IF_DATA.loc[IF_DATA.group == "MASLD", col].to_numpy()
        for gx, vals, clr in [(0, ctrl, "#1F5F8B"), (1, masld, "#B42318")]:
            ax.scatter(gx + jitter, vals, s=22, color=clr, edgecolor="white", linewidth=0.45, zorder=3)
            mu, sd = vals.mean(), vals.std(ddof=1)
            ax.errorbar(gx, mu, yerr=sd, fmt="none", ecolor="#111827", elinewidth=1.0, capsize=3.5, capthick=1.0, zorder=4)
            ax.plot([gx - 0.22, gx + 0.22], [mu, mu], color="#111827", lw=1.45, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Control", "MASLD"], fontsize=7.0)
        ax.set_xlim(-0.48, 1.48)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel, fontsize=7.2, fontweight="bold", color="#111827", labelpad=2.5)
        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=5.5, color="#111827")
        style_clean_ax(ax)
        pmw, _ = st["if_pvals"][col]
        top_val = max(ctrl.max(), masld.max())
        add_bracket(ax, 0, 1, top_val + 0.08 * ymax, 0.032 * ymax, fmt_p(pmw), fontsize=6.4)
        # Panel letter above each E-I plot
        letter = chr(ord("E") + idx)
        ax.text(-0.26, 1.07, letter, transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", va="bottom", ha="left", color="#111827")

    # Section panel letters A, B, C, D in exact aligned positions
    fig.text(0.015, 0.972, "A", fontsize=11.5, fontweight="bold", va="top", ha="left", color="#111827")
    fig.text(0.588, 0.972, "B", fontsize=11.5, fontweight="bold", va="top", ha="left", color="#111827")
    fig.text(0.588, 0.774, "C", fontsize=11.5, fontweight="bold", va="top", ha="left", color="#111827")
    fig.text(0.015, 0.562, "D", fontsize=11.5, fontweight="bold", va="top", ha="left", color="#111827")

    # Subtle bottom footnote clarifying statistical tests
    fig.text(
        0.5, 0.010,
        "Panels B–C: Mean ± SD, thin lines link the same donor (n = 5); Holm-adjusted paired t tests. "
        "Panels E–I: Mean ± SD, individual liver samples (n = 6 per group, unpaired); two-sided Mann–Whitney U tests.",
        ha="center", va="bottom", fontsize=6.5, color="#4B5563",
    )

    out_pdf = OUT_FIG / "FigS3.pdf"
    out_png = OUT_FIG / "FigS3.png"
    fig.savefig(out_pdf, dpi=DPI, facecolor="white")
    fig.savefig(out_png, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


def main() -> None:
    st = export_data_and_stats()
    build_fig_s3(st)


if __name__ == "__main__":
    main()
