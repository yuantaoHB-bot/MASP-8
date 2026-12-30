#!/usr/bin/env python3
"""Rebuild the CGH graphical abstract from locked results using only vector primitives.

The selected reference provides the layout only. This script never loads the
draft image. Coordinates are physical millimeters from the top left.
"""
from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import warnings
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.textpath import TextToPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "03_代码与建模/_shared"))
from plot_style_v4 import audit_figure_v4, apply_lancet_v4_rc

DATA = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
OUT = ROOT / "06_图件"
NAME = "Graphical_Abstract_CGH"
W, H, DPI = 240, 135, 300
PIXELS = (round(W / 25.4 * DPI), round(H / 25.4 * DPI))
POOL, MODEL = "XH+CN_POOLED", "M2_lite"
RED, BLUSH, ROSE = "#B30838", "#FBF0F3", "#D98A9E"
NAVY, ICE, BORDER = "#00549E", "#F4F7FB", "#C8D0D8"
INK, GRAY, MID, WHITE = "#231F20", "#6E7781", "#7B848E", "#FFFFFF"
OUTLINE, SHADOW, WIRE = "#294660", "#ABC0D1", "#A4B1BE"


def read(stem):
    return pd.read_table(DATA / f"{stem}_v3.tsv")


def verified_content():
    """Fail before drawing if counts, fitted terms, predictions or displayed rates drift."""
    flow = read("cohort_flow_stard").set_index("code", verify_integrity=True)
    people = read("clinical_elisa_merged").set_index("study_id", verify_integrity=True)
    perf = read("act2_dual_performance").set_index(["cohort", "model"], verify_integrity=True)
    pairs = read("act2_dual_pairwise").set_index(
        ["cohort", "model_A", "model_B"], verify_integrity=True)
    cuts = read("act2_dual_cutoff_ledger").set_index(
        ["cohort", "model", "scope"], verify_integrity=True)
    ext = read("act2_dual_ext_predictions").set_index("study_id", verify_integrity=True)
    # Clinical tables contain outcomes and model identifiers, not the registry
    # identifier or the model formula. Check these against dedicated records.
    terms = read("act2_dual_locked_equations")
    selected = terms.loc[(terms.model == MODEL) & (terms.term != "Intercept"), "term"]
    assert len(selected) == 4 and set(selected) == {"ln_fib4", "BMI", "t2dm", "log2_MASP1"}
    assert set(selected) <= set(people)
    protocol = ROOT / "01_研究方案与调研/PROSPECTIVE_DIAGNOSTIC_SAP_V3_DRAFT.md"
    registry = "ChiCTR2600130457"
    for doc in (ROOT / "CLAUDE.md", protocol):
        assert registry in set(re.findall(r"ChiCTR\d+", doc.read_text(encoding="utf8"))), doc

    centers = people.center.nunique()
    assert centers == 3 and set(people.center) == {"MH", "XH", "CN"}
    assert people.lsm.notna().all()
    threshold = 8.0
    assert (people.lsm.ge(threshold) == people.lsm_ge8).all()
    assert (ext.lsm.ge(threshold) == ext.lsm_ge8).all()
    arms = ["MH_PRO", "MH_CONTROL", "XH_PRO", "CN_PRO"]
    enrolled = people.groupby("cohort_group").size().reindex(arms)
    assert list(enrolled) == [573, 115, 214, 182]
    mh, ctrl, xh, cn = map(int, enrolled)
    assert all((people.loc[people.cohort_group == k, "center"] == k.split("_")[0]).all()
               for k in arms)
    assert np.array_equal(flow.loc["screen_passed_n", arms].values, enrolled.values)
    screened = int(flow.loc["assessed_n", "ALL_COHORT"])
    total = len(people)
    assert total == flow.loc["screen_passed_n", "ALL_COHORT"] == enrolled.sum() == 1084
    assert screened == flow.loc["assessed_n", arms].sum() == 1451
    assert screened - flow.loc["screen_failed_n", "ALL_COHORT"] == total
    assert perf.loc[("MH_PRO_OOF", MODEL), "n"] == mh
    assert perf.loc[("XH_PRO", MODEL), "n"] == xh and perf.loc[("CN_PRO", MODEL), "n"] == cn
    cohort = people[people.cohort_group.isin(arms[2:])]
    assert set(cohort.index) == set(ext.index)
    for field in ["center", "fib4_zone", "lsm", "lsm_ge8"]:
        assert np.array_equal(cohort.loc[ext.index, field].values, ext[field].values), field
    n, events = len(ext), int(ext.lsm_ge8.sum())
    assert n == flow.loc["screen_passed_n", POOL] == xh + cn == 396
    assert events == cohort.lsm.ge(threshold).sum() == 114

    auc = {}
    for model in (MODEL, "M1", "FIB-4", "M1_NCAN", "M2"):
        row = perf.loc[(POOL, model)]
        assert row.n == n and row.n_pos == events
        assert ext[model].between(0, 1).all()
        auc[model] = roc_auc_score(ext.lsm_ge8, ext[model])
        assert abs(auc[model] - row.ROC_AUC) <= .000051
    assert [f"{auc[m]:.3f}" for m in (MODEL, "M1", "FIB-4")] == ["0.857", "0.785", "0.735"]
    for comparator in ("M1", "FIB-4"):
        comparison = pairs.loc[(POOL, MODEL, comparator)]
        assert abs(auc[MODEL] - auc[comparator] - comparison.delta_AUC) < .000051
        assert comparison.CI_low > 0 and 0 <= comparison.p_boot_2sided < .001
    # The short NCAN note refers to the paired, isolated addition to M1.
    ncan = pairs.loc[(POOL, "M1_NCAN", "M1")]
    assert abs(auc["M1_NCAN"] - auc["M1"] - ncan.delta_AUC) < .000051
    assert ncan.delta_AUC <= 0 and ncan.CI_low < 0 < ncan.CI_high and ncan.p_boot_2sided > .05
    assert pairs.loc[(POOL, MODEL, "M2"), "p_boot_2sided"] > .05
    # In this export O_E_ratio stores expected/observed, not observed/expected.
    oe = events / ext[MODEL].sum()
    assert abs(1 / oe - perf.loc[(POOL, MODEL), "O_E_ratio"]) < .000051
    assert f"{oe:.2f}" == "0.98"

    limits = cuts.loc[(POOL, MODEL, "All")]
    low, high = limits.low_cut, limits.high_cut
    assert (low, high) == (.080, .4813)
    assert (f"{low:.1%}", f"{high:.1%}") == ("8.0%", "48.1%")

    def triage(df, scope):
        row = cuts.loc[(POOL, MODEL, scope)]
        assert (low, high) == (row.low_cut, row.high_cut)
        assert len(df) == row.n and df.lsm_ge8.sum() == row.n_pos
        negative = df[MODEL] < low
        priority = df[MODEL] >= high
        assert (negative.sum(), (~(negative | priority)).sum(), priority.sum()) == (
            row.n_low_risk, row.n_mid_risk, row.n_high_risk)
        false_neg = int(df.loc[negative, "lsm_ge8"].sum())
        sens = 1 - false_neg / df.lsm_ge8.sum()
        npv = 1 - false_neg / negative.sum()
        avoided = 1000 * negative.mean()
        assert false_neg == row.missed_LSM8_n
        assert abs(1000 * false_neg / len(df) - row.missed_LSM8_per1000) < .051
        assert abs(sens - row.sensitivity) < .000051 and abs(npv - row.NPV) < .000051
        assert abs(avoided - row.avoided_VCTE_per1000) < .051
        return round(avoided), false_neg, sens, npv

    avoided, missed, se, npv = triage(ext, "All")
    assert (avoided, missed, f"{se:.1%}", f"{npv:.1%}") == (328, 4, "96.5%", "96.9%")
    # Post hoc comparison, counting unclassified patients as not referred.
    first = ext[MODEL].ge(low)
    usual = ext.fib4_zone.isin(["gray", "high"])
    positive = ext.lsm_ge8.eq(1)
    found = int((first & positive).sum())
    standard = int((usual & positive).sum())
    assert (events, found, standard, first.sum(), usual.sum()) == (114, 110, 70, 266, 150)
    assert not (usual & positive & ~first).any()
    endpoint = f"Endpoint: VCTE LSM ≥{threshold:.1f} kPa"
    return dict(
        title=f"MASP-8: A {len(selected)}-Parameter Blood Triage Score for Elevated Liver Stiffness in MASLD",
        subtitle=f"Prospective {centers}-Center Diagnostic Study (N = {total:,})  |  {endpoint}",
        centers=centers,
        bullets=[
            [f"{screened:,} Assessed → {total:,} Enrolled"],
            ["Development: Minhang", f"(n = {mh} MASLD, {ctrl} Controls)"],
            [f"External Validation: Xinghua (n = {xh})", f"+ Changning (n = {cn})"],
            [f"Pooled External Cohort: n = {n}", f"({events} with LSM ≥{threshold:.1f} kPa)"],
        ],
        low=f"{low:.1%}", high=f"{high:.1%}",
        cards=[
            (f"External AUROC: {auc[MODEL]:.3f}",
             f"vs Clinical model {auc['M1']:.3f}, FIB-4 {auc['FIB-4']:.3f}; P < .001"),
            ("External Calibration", f"O:E = {oe:.2f}"),
            (f"{avoided} / 1,000 VCTEs Deferred", f"vs Refer-All; Se {se:.1%}, NPV {npv:.1%}"),
            (f"vs FIB-4 Pathway (+{found-standard} Cases)",
             f"{found}/{events} vs {standard}/{events}; {first.sum()} vs {usual.sum()} Referrals"),
        ],
        footer=f"Clinical Gastroenterology and Hepatology — Graphical Abstract  |  {endpoint}  |  {registry}",
    )


class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=DPI, facecolor=WHITE)
        # Keep the axes inside the page even at integer raster dimensions.
        # Matching data limits preserve the original mm coordinates exactly.
        self.ax = self.fig.add_axes([1/W, 1/H, 1-2/W, 1-2/H],
                                    xlim=(1, W-1), ylim=(H-1, 1))
        self.ax.set_axis_off()
        self.labels = []
        self.region = (0, 0, W, H)

    def shape(self, patch, tf=None):
        patch.set_clip_on(False)
        patch.set_transform(self.ax.transData if tf is None else tf + self.ax.transData)
        return self.ax.add_patch(patch)

    def box(self, x, y, w, h, radius, color, edge="none", lw=0, tf=None):
        return self.shape(FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          fc=color, ec=edge, lw=lw, joinstyle="round"), tf)

    def rect(self, x, y, w, h, color, edge="none", lw=0, tf=None):
        return self.shape(Rectangle((x, y), w, h, fc=color, ec=edge, lw=lw,
                                    joinstyle="round"), tf)

    def circle(self, x, y, r, color, edge="none", lw=0):
        self.shape(Circle((x, y), r, fc=color, ec=edge, lw=lw))

    def line(self, pts, color, lw, tf=None):
        self.shape(PathPatch(Curve(pts), fc="none", ec=color, lw=lw,
                             capstyle="round", joinstyle="round"), tf)

    def path(self, origin, segments, fill, edge="none", lw=0, close=True, tf=None):
        points, codes = [origin], [Curve.MOVETO]
        for seg in segments:
            assert len(seg) in (2, 4, 6)
            points.extend(zip(seg[::2], seg[1::2]))
            codes.extend([{2: Curve.LINETO, 4: Curve.CURVE3, 6: Curve.CURVE4}[len(seg)]]
                         * (len(seg) // 2))
        if close:
            points.append(origin)
            codes.append(Curve.CLOSEPOLY)
        self.shape(PathPatch(Curve(points, codes), fc=fill, ec=edge, lw=lw,
                             capstyle="round", joinstyle="round"), tf)

    def text(self, x, y, string, size, color=INK, bold=False, italic=False, align="center"):
        obj = self.ax.text(x, y, string, color=color, fontsize=size,
                           fontfamily="Arial", fontweight="bold" if bold else "normal",
                           fontstyle="italic" if italic else "normal", ha=align,
                           va="center", clip_on=False, parse_math=False)
        self.labels.append((obj, self.region))
        return obj

    def runs(self, x, y, spans, color=INK, bold=False, gap=.09):
        """Editable Arial spans with baseline shifts and italic statistical symbols."""
        widths = []
        for text, size, _, italic in spans:
            font = fm.FontProperties(family="Arial", weight="bold" if bold else "normal",
                                     style="italic" if italic else "normal", size=size)
            width = TextToPath().get_text_width_height_descent(text, font, False)[0]
            widths.append(width * 25.4 / 72)
        x -= (sum(widths) + gap * (len(widths)-1)) / 2
        for (text, size, dy, italic), width in zip(spans, widths):
            self.text(x, y+dy, text, size, color, bold, italic, "left")
            x += width + gap

    def audit(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes, errors = [], []
        for obj, (x0, y0, x1, y1) in self.labels:
            label = obj.get_text()
            family = fm.get_font(fm.findfont(obj.get_fontproperties(),
                                             fallback_to_default=False)).family_name
            if family != "Arial":
                errors.append(("font", label, family))
            b = obj.get_window_extent(renderer)
            corners = self.ax.transData.inverted().transform(b.get_points())
            if (corners[:, 0].min() < x0 or corners[:, 0].max() > x1
                    or corners[:, 1].min() < y0 or corners[:, 1].max() > y1):
                errors.append(("bounds", label, corners.round(2).tolist(), (x0, y0, x1, y1)))
            for name, other in boxes:
                if b.overlaps(other):
                    errors.append(("overlap", name, label))
            boxes.append((label, b))
        assert not errors, errors
        return {"text_objects": len(boxes), "overlaps": 0, "out_of_bounds": 0,
                "font_violations": 0, "font_family": "Arial"}


def hospital(c, x, y):
    """Symmetric three-wing building with glazed doors and rooftop emblem."""
    c.box(x-6.7, y-7.55, 13.4, 7.55, .32, "#D2DFE9", OUTLINE, .92)
    c.box(x-3.6, y-9.5, 7.2, 9.5, .34, WHITE, OUTLINE, .94)
    for dx in [-5.2, 5.2]:
        for dy in [-5.95, -4.08, -2.21]:
            c.rect(x+dx-.52, y+dy-.50, 1.04, 1.0, SHADOW, OUTLINE, .77)
    for dx in [-2, 0, 2]:
        for dy in [-6.2, -4.31]:
            c.rect(x+dx-.51, y+dy-.51, 1.02, 1.02, SHADOW, OUTLINE, .78)
    c.rect(x-1.6, y-2.67, 3.2, 2.67, "#B9CDDD", OUTLINE, .87)
    c.line([(x, y-2.67), (x, y)], OUTLINE, .81)
    c.line([(x-2, y-2.67), (x+2, y-2.67)], OUTLINE, .92)
    c.line([(x-7.45, y), (x+7.45, y)], OUTLINE, 1.01)
    c.box(x-1.83, y-11.3, 3.66, 3.58, .32, SHADOW, OUTLINE, .92)
    cross = [(-.38, -1.08), (.38, -1.08), (.38, -.38), (1.08, -.38), (1.08, .38),
             (.38, .38), (.38, 1.08), (-.38, 1.08), (-.38, .38), (-1.08, .38),
             (-1.08, -.38), (-.38, -.38)]
    c.shape(Polygon([(x+u, y-9.52+v) for u, v in cross], fc=WHITE, ec=OUTLINE,
                    joinstyle="round", lw=.75))


def plasma_tube(c, x, y):
    """A 45-degree EDTA tube. The meniscus is horizontal in page coordinates."""
    tf = Affine2D().rotate_deg(45).translate(x, y)
    c.box(-1.69, -5, 3.38, 12.47, 1.68, "#DBE7EF", OUTLINE, .88, tf)
    c.path((-1.30, 1.46), [(1.3, -1.14), (1.3, 5.8),
             (1.3, 7.53, -1.3, 7.53, -1.3, 5.8)], "#AA2A44", tf=tf)
    c.path((.62, -.46), [(1.30, -1.14), (1.30, 5.8),
             (1.30, 6.82, .57, 7.12, .05, 7.10), (.60, 6.55, .62, 6.1, .62, 5.4)],
           "#891D39", tf=tf)
    c.rect(-1.52, -2.02, 1.58, 5.02, WHITE, OUTLINE, .56, tf)
    c.line([(-.97, -3.99), (-.97, -2.54)], WHITE, .66, tf)
    c.box(-1.96, -6.65, 3.92, 3.36, .42, "#AA8BCA", OUTLINE, .91, tf)
    c.rect(-1.60, -3.84, 3.2, .28, "#906EAF", tf=tf)
    for u in [-1.32, -.8, .8, 1.32]:
        c.line([(u, -6.12), (u, -4.21)], "#76558F", .50, tf)


def vcte(c, x, y):
    """Monitor, liver with elastography wavefronts, probe and vector lead."""
    tf = Affine2D().translate(x, y)
    c.path((1.58, -.52), [(3.75, -.52, 3.41, .4, 3.41, 1.65), (3.41, 4.14),
             (3.41, 5.65, 5.61, 5.65, 5.61, 4.13), (5.61, 2.22)],
           "none", OUTLINE, .85, close=False, tf=tf)
    for u in [-5.09, -.20]:
        c.box(u, 3.39, 1.35, .96, .21, SHADOW, OUTLINE, .78, tf)
    c.box(-6.08, -4.04, 8.07, 7.70, .84, "#EBF1F6", OUTLINE, .94, tf)
    c.box(-5.11, -3.19, 6.11, 4.48, .25, "#70899D", OUTLINE, .78, tf)
    c.path((-4.35, .43), [(-4.6, -.35, -4.91, -2.39, -3.22, -2.31),
             (-2.36, -2.34, -2.13, -2.02, -1.00, -2.16),
             (-.62, -2.18, -.27, -1.90, -.76, -1.46),
             (-1.34, -.78, -1.59, -.38, -2.52, -.29),
             (-3.29, -.23, -3.49, .53, -4.35, .43)],
           "#F1F7FA", OUTLINE, .61, tf=tf)
    c.path((-1.87, -2.07), [(-2.14, -1.64, -2.00, -.78, -2.2, -.38)],
           "none", OUTLINE, .5, close=False, tf=tf)
    for r in [.88, 1.62]:
        c.shape(Arc((-.60, .12), r, r, theta1=180, theta2=268, ec=WHITE, lw=.41), tf)
    c.circle(x-.94, y+2.46, .35, SHADOW, OUTLINE, .62)
    c.circle(x+.39, y+2.46, .48, SHADOW, OUTLINE, .65)
    c.path((5.61, -3.66), [(5.6, -4.46, 5.39, -4.90, 4.75, -4.97)],
           "none", "#91A9BC", .86, close=False, tf=tf)
    c.box(5.25, -3.98, .72, 6.66, .23, SHADOW, OUTLINE, .77, tf)
    c.path((4.59, -3.06), [(6.64, -3.06), (6.92, -2.17, 6.44, -1.78, 6.44, -1.05),
             (6.44, .47, 6.97, 1.75, 5.62, 1.75),
             (4.26, 1.75, 4.81, .48, 4.81, -1.05),
             (4.81, -1.76, 4.30, -2.15, 4.59, -3.06)], "#E6EEF4", OUTLINE, .8, tf=tf)
    c.box(4.44, -3.34, 2.36, .95, .26, SHADOW, OUTLINE, .69, tf)
    c.line([(5.96, -.51), (5.96, .76)], WHITE, .74, tf)


def frame(c, data):
    c.text(120, 12.7, data["title"], 9.0, bold=True)
    c.text(120, 19.8, data["subtitle"], 7.5, GRAY)
    c.line([(74.6, 26.7), (165.4, 26.7)], BORDER, .76)
    for x, width, fill, edge, color, header in [
        (7.72, 67.1, ICE, BORDER, NAVY, [f"1. Prospective {data['centers']}-Center Cohort"]),
        (83.85, 72.3, WHITE, BORDER, RED, ["2. Locked MASP-8 Model"]),
        (165.18, 67.1, BLUSH, ROSE, RED, ["3. External Validation &", "Clinical Impact"]),
    ]:
        c.box(x, 35.1, width, 84.95, 2.65, fill, edge, 1.38)
        c.box(x+1.85, 37, width-3.7, 12.7, 1.82, color)
        c.region = (x+2.65, 37.25, x+width-2.65, 49.45)
        for i, label in enumerate(header):
            c.text(x + width/2, 43.35 + (i-(len(header)-1)/2)*4.68,
                   label, 9.0, WHITE, bold=True)
    c.region = (0, 0, W, H)
    for x, color in [(76.82, NAVY), (158.04, RED)]:
        c.line([(x, 78.7), (x+5.04, 78.7)], color, 1.86)
        c.line([(x+3.12, 76.78), (x+5.04, 78.7), (x+3.12, 80.62)], color, 1.86)
    c.text(120, 129.6, data["footer"], 7.5, GRAY)


def cohort_card(c, data):
    c.region = (8.35, 50.4, 74.1, 119.2)
    hospital(c, 22.86, 65.83)
    plasma_tube(c, 44.76, 59.96)
    vcte(c, 62.94, 60.17)
    c.text(22.86, 69.55, f"{data['centers']} Medical Centers", 7.5)
    c.text(22.86, 72.91, "(Minhang, Xinghua,", 6.5)
    c.text(22.86, 76.13, "Changning)", 6.5)
    for x, words in [(44.7, ("EDTA", "Plasma")), (63.05, ("VCTE", "LSM"))]:
        for i, word in enumerate(words):
            c.text(x, 69.55+3.46*i, word, 7.5)
    for y, lines in zip([84.1, 90.0, 99.9, 109.8], data["bullets"]):
        c.circle(13.25, y, .62, OUTLINE)
        for i, line in enumerate(lines):
            c.text(15.61, y+4.01*i, line, 7.5, align="left")


def model_card(c, data):
    # Two inner lines from the upper pills, two outer lines from the lower pills.
    # The score has four distinct entry points. No line crosses a pill or label.
    for side in (-1, 1):
        coord = lambda u: 120 + side * u
        x = coord(1.84)
        c.path((coord(5.38), 58.31), [(coord(3.48), 58.31),
               (x, 58.31, x, 59.95), (x, 82.14)], "none", WIRE, 1.29, close=False)
        color = RED if side > 0 else WIRE
        x = coord(6.1)
        c.path((coord(18.23), 76.04), [(coord(18.23), 78.0),
               (coord(18.23), 79.54, coord(16.69), 79.54), (coord(7.63), 79.54),
               (x, 79.54, x, 81.07), (x, 82.14)], "none", color, 1.29, close=False)
        for u, shade in [(1.84, WIRE), (6.1, color)]:
            tip = coord(u)
            c.shape(Polygon([(tip-1.27, 81.82), (tip+1.27, 81.82), (tip, 84.04)],
                            fc=shade, ec="none"))
    for x, title in [(101.77, "ln(FIB-4)"), (138.23, "BMI")]:
        c.box(x-13.28, 54.24, 26.56, 8.14, 1.92, WHITE, NAVY, 1.36)
        c.region = (x-12.7, 54.65, x+12.7, 61.95)
        c.text(x, 58.31, title, 9.0, bold=True)
    c.box(88.49, 65.46, 26.56, 10.96, 1.95, WHITE, NAVY, 1.36)
    c.region = (89, 65.92, 114.50, 75.98)
    c.text(101.77, 68.98, "Type 2", 9.0, bold=True)
    c.text(101.77, 73.03, "Diabetes", 9.0, bold=True)
    c.box(124.73, 65.22, 27, 11.44, 2.12, RED)
    c.region = (125.24, 65.7, 151.24, 76.19)
    c.text(138.23, 68.98, "Plasma", 9.0, WHITE, bold=True)
    # Arial on macOS lacks U+2082. A smaller, lowered Arial 2 stays live
    # in both vector formats with no math-font substitution.
    c.runs(138.23, 73.03, [("log", 9.0, 0, False), ("2", 6.5, .84, False),
                            ("(MASP1)", 9.0, 0, False)], WHITE, bold=True, gap=.065)
    c.box(103.34, 84.1, 33.32, 8.61, 1.84, RED)
    c.region = (103.85, 84.63, 136.15, 92.16)
    c.text(120, 88.4, "MASP-8 Score", 9.0, WHITE, bold=True)
    c.region = (84.65, 93, 155.35, 119.2)
    c.text(120, 95.7, "NCAN added no gain", 6.5, GRAY, italic=True)
    low, high = data["low"], data["high"]
    x, width, by, bh = 88.23, 21.18, 101.86, 9.52
    # Outer rounding only. Each compartment describes a cutoff, not a frequency.
    c.box(x, by, width+2, bh, 1.76, NAVY)
    c.box(x+2*width-2, by, width+2, bh, 1.76, RED)
    c.rect(x+width, by, width, bh, MID)
    for bound in [x+width, x+2*width]:
        c.rect(bound-.2, by, .4, bh, WHITE)
    for i, (tier, limits) in enumerate([("Low Risk", f"(<{low})"),
                                        ("Intermediate", f"({low[:-1]}–{high})"),
                                        ("High Risk", f"(≥{high})")]):
        cx = x + (i+.5)*width
        c.region = (cx-width/2+.3, by+.3, cx+width/2-.3, by+bh-.3)
        c.text(cx, 105.02, tier, 7.5, WHITE, bold=True)
        c.text(cx, 108.41, limits, 6.5, WHITE)
    c.region = (85.2, 111.65, 154.8, 119.2)
    c.text(120, 114.52, f"Dual Cutoffs ({low} and {high}) to Triage VCTE Referral", 6.5)


def impact_card(c, data):
    for i, (heading, note) in enumerate(data["cards"]):
        top = 54.24 + i * 16.0
        c.box(169.74, top, 57.98, 13.16, 1.96, WHITE, ROSE, 1.31)
        c.region = (170.5, top+.54, 226.96, top+12.62)
        c.text(198.73, top+4.72, heading, 9.0, bold=True)
        if i == 0:
            left, right = note.split(" P ")
            c.runs(198.73, top+8.87, [(left, 7.5, 0, False),
                                       ("P", 7.5, 0, True), (right, 7.5, 0, False)], gap=.77)
        else:
            c.text(198.73, top+8.87, note, 7.5)


def export_svg(fig, path):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None, "Creator": None})
    # Remove Matplotlib's external DTD and metadata namespaces. The point-based
    # viewBox is unchanged, with physical dimensions stated in millimeters.
    xml = re.sub(r'<!DOCTYPE[^>]*>', '', buffer.getvalue(), flags=re.S)
    xml = re.sub(r'<metadata>.*?</metadata>', '', xml, flags=re.S)
    xml = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', f'width="{W}mm" height="{H}mm"', xml, count=1)
    xml = xml.replace("<text ", '<text xml:space="preserve" ')
    if "xlink:href" not in xml:
        xml = xml.replace(' xmlns:xlink="http://www.w3.org/1999/xlink"', '')
    path.write_text(xml, encoding="utf-8")
    root = ET.parse(path).getroot()
    assert (root.get("width"), root.get("height")) == ("240mm", "135mm")
    assert abs(float(root.get("viewBox").split()[2])/float(root.get("viewBox").split()[3]) - W/H) < 1e-6
    tag = lambda s: s.rsplit("}", 1)[-1].lower()
    nodes = list(root.iter())
    texts = [e for e in nodes if tag(e.tag) == "text"]
    links = [v for e in nodes for k, v in e.attrib.items()
             if tag(k) in {"href", "src"} and not v.startswith("#")]
    links += [v for v in re.findall(r"url\(([^)]+)\)", xml) if not v.strip(" '\"").startswith("#")]
    stats = {
        "embedded_rasters": sum(tag(e.tag) in {"image", "feimage"} for e in nodes),
        "editable_text": len(texts),
        "scripts": sum(tag(e.tag) == "script" for e in nodes),
        "external_links": len(links),
    }
    assert len(texts) >= 25 and all("Arial" in e.get("style", "") for e in texts)
    assert not any(stats[k] for k in ("embedded_rasters", "scripts", "external_links"))
    assert all(tag(e.tag) not in {"foreignobject", "a"} for e in nodes)
    assert not re.search(r"data:image|javascript:|@import|<!DOCTYPE", xml, re.I)
    assert any(e.text == "P" and "italic" in e.get("style", "") for e in texts)
    assert any(t.text == "vs Refer-All; Se 96.5%, NPV 96.9%" for t in texts)
    assert {"328 / 1,000 VCTEs Deferred", "vs FIB-4 Pathway (+40 Cases)",
            "110/114 vs 70/114; 266 vs 150 Referrals"} <= {t.text for t in texts}
    assert not any(re.search(r"\bM[012]\b", t.text or "") for t in texts)
    return stats


def audit_pdf(path):
    with pymupdf.open(path) as document:
        assert len(document) == 1
        page = document[0]
        assert np.allclose(np.array([page.rect.width, page.rect.height])*25.4/72, (W, H), atol=.001)
        assert not page.get_images(full=True) and not page.get_image_info()
        fonts = page.get_fonts()
        assert fonts and all("Arial" in entry[3] and entry[1] == "ttf" for entry in fonts)
        spans = [s for b in page.get_text("dict")["blocks"] for line in b["lines"]
                 for s in line["spans"] if s["text"].strip()]
        assert all("Arial" in s["font"] and page.rect.contains(pymupdf.Rect(s["bbox"])) for s in spans)
        assert "\ufffd" not in page.get_text()
        # Verify individual ink boxes at the PDF output stage as well as Agg.
        boxes = []
        for word in page.get_text("words"):
            box = pymupdf.Rect(word[:4])
            for old, label in boxes:
                overlap = box & old
                assert overlap.width < .2 or overlap.height < .2, (word[4], label, overlap)
            boxes.append((box, word[4]))
        return {"width_mm": W, "height_mm": H, "images": 0, "fonts": sorted(
            {f[3].split("+")[-1] for f in fonts}), "word_overlaps": 0}


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the clinical inputs and artwork.")
    warnings.filterwarnings("error", message="Glyph .* missing from font.*")
    apply_lancet_v4_rc()
    mpl.rcParams.update({"font.family": ["Arial"], "svg.fonttype": "none",
                         "pdf.fonttype": 42, "svg.hashsalt": "CGH-MASP8-2026",
                         "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
                         "savefig.bbox": None, "text.hinting": "none",
                         "pdf.use14corefonts": False, "text.usetex": False})
    data = verified_content()
    c = Canvas()
    for draw in [frame, cohort_card, model_card, impact_card]:
        draw(c, data)
    result = {"layout": c.audit(), "audit_figure_v4": audit_figure_v4(c.fig, NAME)}
    assert not result["audit_figure_v4"]["issues"]
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".cgh-") as folder:
        base = Path(folder) / NAME
        svg, pdf, png = [base.with_suffix(ext) for ext in (".svg", ".pdf", ".png")]
        result["svg"] = export_svg(c.fig, svg)
        assert result["svg"]["editable_text"] == len(c.labels)
        c.fig.savefig(pdf, metadata={"CreationDate": None, "Producer": None})
        result["pdf"] = audit_pdf(pdf)
        # Matplotlib truncates fractional pixels. Use round-to-nearest dimensions
        # for the PNG alone. PDF and SVG keep their exact 240 by 135 mm canvas.
        c.fig.set_size_inches(*(v/DPI for v in PIXELS))
        assert c.audit() == result["layout"]
        assert audit_figure_v4(c.fig, NAME) == result["audit_figure_v4"]
        c.fig.savefig(png, dpi=DPI, metadata={"Software": None})
        with Image.open(png) as preview:
            assert preview.size == PIXELS == (2835, 1594)
            assert np.allclose(preview.info["dpi"], (DPI, DPI), atol=.01)
            assert preview.getpixel((0, 0))[:3] == (255, 255, 255)
            result["png"] = {"pixels": preview.size, "dpi": DPI}
        with Image.open(png) as preview:
            preview.verify()
        for artifact in (svg, pdf, png):
            artifact.replace(OUT / artifact.name)
    plt.close(c.fig)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

