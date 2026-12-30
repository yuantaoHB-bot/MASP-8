#!/usr/bin/env python3
"""Triage at the two locked cutoffs and a paired, explicitly defined referral scenario."""
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import binomtest
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from cgh_v3_draw import Page, read, external, cutoffs, MODEL, RED, BLUE, INK, GRAY, RULE, PAL

TIERS = ["Low", "Intermediate", "High"]
COLORS = [BLUE, GRAY, RED]


def split(frame, lo, hi):
    rows = []
    for group in (frame[MODEL] < lo, frame[MODEL].between(lo, hi, inclusive="left"), frame[MODEL] >= hi):
        rows.append((int(group.sum()), int(frame.loc[group, "lsm_ge8"].sum())))
    assert tuple(np.sum(rows, axis=0)) == (len(frame), frame.lsm_ge8.sum())
    return rows


def risk(p, frame, lo, hi):
    tiers = split(frame, lo, hi)
    assert tiers == [(130, 4), (162, 43), (104, 67)]
    n = len(frame)
    events = int(frame.lsm_ge8.sum())
    low, _, high = tiers
    se, npv = 1-low[1]/events, 1-low[1]/low[0]
    sp, ppv = 1-(high[0]-high[1])/(n-events), high[1]/high[0]
    assert [f"{v:.1%}" for v in (se, npv, sp, ppv)] == ["96.5%", "96.9%", "86.9%", "64.4%"]
    # The original quantile and four-decimal ledger differ at one tied OOF control.
    # Label the prespecified development TARGET, not a claimed achieved specificity.
    mh = read("act2_dual_mh_oof_predictions")
    neg = np.sort(mh.loc[mh.lsm_ge8.eq(0), MODEL].to_numpy())
    target = .90
    original = neg[int(np.ceil(target*len(neg)))-1]
    assert round(original, 4) == hi and ((neg < original).sum(), (neg < hi).sum()) == (366, 367)
    assert np.array_equal(frame[MODEL] >= original, frame[MODEL] >= hi)
    p.header(3, 2.5, "A", f"MASP-8 dual-cutoff risk stratification (XH+CN, n = {n})")
    x = 3
    for (size, pos), title, c in zip(tiers, TIERS, COLORS):
        width = 84*size/n
        p.box(x, 10, width, 11.8, c)
        p.label(x+width/2, 13.5, title, "white", True, bounds=(x, 10, width, 6))
        p.label(x+width/2, 18.1, f"{size/n:.1%} [{size}]", "white", bounds=(x, 16, width, 5.8))
        x += width
    assert abs(x-87) < 1e-8
    p.label(3, 27.5, "Observed LSM ≥8.0 kPa", bold=True, align="left")
    for i, ((size, pos), title, c) in enumerate(zip(tiers, TIERS, COLORS)):
        yy = 34 + i*7.8
        p.label(3, yy, title, align="left", color=c)
        p.box(20.5, yy-2, 43, 4, PAL["sparse_bg"])
        p.box(20.5, yy-2, 43*pos/size, 4, c)
        p.label(86.5, yy, f"{pos}/{size} [{pos/size:.1%}]", align="right", bold=True)
    p.rule(3, 55, 87, 55)
    p.label(3, 60, f"Rule-out (<{lo:.3f})", BLUE, True, "left")
    p.label(32, 60, f"Se {se:.1%}, NPV {npv:.1%}", align="left")
    p.label(3, 66, f"Rule-in (≥{hi:.3f})", RED, True, "left")
    p.label(32, 66, f"Sp {sp:.1%}, PPV {ppv:.1%}", align="left")


def gray_flow(p, data, lo, hi):
    gray = data[data.fib4_zone.eq("gray")]
    n, pos = len(gray), int(gray.lsm_ge8.sum())
    tiers = split(gray, lo, hi)
    assert (n, pos) == (107, 40) and tiers == [(11, 0), (57, 17), (39, 23)]
    p.header(92, 2.5, "B", f"FIB-4 gray-zone reclassification by MASP-8 (XH+CN, n = {n})")
    p.label(93, 10, "FIB-4 gray zone", bold=True, align="left")
    p.label(93, 14.3, f"{pos}/{n} positive ({pos/n:.1%})", align="left")
    # Constant millimeters per patient at both ends; only the gaps differ.
    x0, x1, height = 95, 125, 41.
    start, dest = 26., 15.
    p.box(x0-2, start, 2, height, INK)
    for i, ((size, events), name, color) in enumerate(zip(tiers, TIERS, COLORS)):
        dy = height * size/n
        control = 15
        vertices = [(x0, start), (x0+control, start), (x1-control, dest), (x1, dest),
                    (x1, dest+dy), (x1-control, dest+dy), (x0+control, start+dy),
                    (x0, start+dy), (x0, start)]
        verts = [(x/p.w, 1-y/p.h) for x, y in vertices]
        codes = [Path.MOVETO] + [Path.CURVE4]*3 + [Path.LINETO] + [Path.CURVE4]*3 + [Path.CLOSEPOLY]
        p.fig.add_artist(PathPatch(Path(verts, codes), transform=p.fig.transFigure,
                                   fc=color, ec="none", alpha=.26, zorder=.4))
        p.box(x1, dest, 2, dy, color)
        y = dest + dy/2
        label = name + [f" (<{lo:.3f})", "", f" (≥{hi:.3f})"][i]
        p.label(129, y-3.6, f"{label}: {size} ({size/n:.1%})", color, True, "left")
        p.label(129, y+1.0, f"{events}/{size} positive ({events/size:.1%})", align="left")
        if i == 0:
            ci = binomtest(size-events, size).proportion_ci(method="exact")
            assert f"{ci.low:.1%}" == "71.5%" and ci.high == 1
            p.label(129, y+5.6, f"NPV {1-events/size:.0%} (95% CI, {ci.low:.1%}–{ci.high:.0%})",
                    BLUE, align="left")
        start += dy
        dest += dy+7.3
    assert np.isclose(start, 67)


def pathways(p, data, lo):
    n, events = len(data), int(data.lsm_ge8.sum())
    y = data.lsm_ge8.eq(1)
    standard = data.fib4_zone.isin(["gray", "high"])
    masp = data[MODEL].ge(lo)
    assert set(data.fib4_zone) == {"gray", "high", "low", "age<35", "missing"}
    assert (standard.sum(), masp.sum(), (y & standard).sum(), (y & masp).sum()) == (150, 266, 70, 110)
    assert not (y & standard & ~masp).any()
    lost = data.loc[y & ~standard, "fib4_zone"].value_counts().to_dict()
    rescued = data.loc[y & ~standard & masp, "fib4_zone"].value_counts().to_dict()
    assert lost == {"low": 33, "age<35": 9, "missing": 2}
    assert rescued == {"low": 29, "age<35": 9, "missing": 2}
    delta = sum(rescued.values())
    assert delta == 40 and masp.sum()-standard.sum() == 116
    unclassified = data.fib4_zone.isin(["age<35", "missing"]).sum()
    assert unclassified == 43

    p.header(3, 81, "C", f"First-line triage: MASP-8 vs current FIB-4 pathway (XH+CN, n = {n})")
    cols = [(3, f"LSM ≥8.0 kPa ({events} cases)", "Detected", "Missed", events),
            (93, f"VCTE referral ({n} patients)", "Referred", "Deferred or unclassified", n)]
    for x, heading, left, right, denom in cols:
        p.label(x, 90, heading, align="left", bold=True, size=7.5)
        for i, (label, mask, color) in enumerate([("Current FIB-4 pathway", standard, INK),
                                                  ("MASP-8 first-line", masp, RED)]):
            yy = 97 + i*19
            count = int((mask & y).sum()) if denom == events else int(mask.sum())
            rest = denom-count
            p.label(x, yy, label, color, True, "left")
            p.box(x, yy+3, 84, 5, PAL["grey_band"])
            p.box(x, yy+3, 84*count/denom, 5, color)
            first = f"{left} {count}/{denom} ({count/denom:.1%})"
            rest_title = "Deferred" if i and denom == n else right
            p.label(x, yy+11.4, first, color, align="left")
            p.label(x+84, yy+11.4, f"{rest_title} {rest}/{denom}", align="right")
    p.rule(3, 132, 177, 132)
    p.label(3, 137, f"Additional cases: {rescued['low']}/{lost['low']} FIB-4-low + "
            f"{rescued['age<35']}/{lost['age<35']} age <35 + {rescued['missing']}/{lost['missing']} missing FIB-4"
            f" = {delta} cases", RED, True, "left")
    p.label(177, 137, f"{masp.sum()-standard.sum()} additional referrals vs FIB-4", INK, True, "right")


def main():
    data = external()
    lo, hi = cutoffs()
    p = Page(143)
    risk(p, data, lo, hi)
    gray_flow(p, data, lo, hi)
    pathways(p, data, lo)
    p.finish("Fig4")


if __name__ == "__main__":
    main()
