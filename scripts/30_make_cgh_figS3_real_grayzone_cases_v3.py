#!/usr/bin/env python3
"""Select four observed examples with prespecified outcome strata; publish no keys/dates."""
import sys
sys.dont_write_bytecode = True
from itertools import product
import numpy as np
import pandas as pd
from cgh_v3_draw import Page, DATA, PAL, read, external, cutoffs, MODEL, RED, BLUE, INK, GRAY, RULE


def select(lo, hi):
    df = external()
    cols = ["center", "age", "sex", "BMI", "t2dm", "fib4_zone", "lsm", "log2_MASP1"]
    raw = read("clinical_elisa_merged",
               usecols=["study_id", "consent_date", "MASP1", "FIB-4", *cols])
    # In the predictions table "FIB-4" means a probability, not the raw index.
    merged = df[["study_id", MODEL, *cols]].merge(raw, on="study_id", suffixes=("", "_raw"),
                                                  how="left", validate="one_to_one")
    for col in cols:
        left, right = merged[col], merged[col+"_raw"]
        assert left.equals(right) or np.allclose(left, right, equal_nan=True)
    consent = pd.to_datetime(merged.consent_date, errors="coerce").notna()
    assert len(merged) == 396 and consent.all()
    assert merged.fib4_zone.eq("gray").sum() == 107
    eligible = merged[consent & merged.fib4_zone.eq("gray") & merged.age.between(40, 63)
                      & merged["FIB-4"].between(1.35, 2.35, inclusive="neither")].dropna(subset=cols+["MASP1"])
    assert np.allclose(np.log2(eligible.MASP1), eligible.log2_MASP1, atol=1e-5)
    assert eligible.sex.isin([0, 1]).all() and eligible.t2dm.isin([0, 1]).all()
    risk, lsm = eligible[MODEL], eligible.lsm
    masks = [(risk < lo) & (lsm < 8), risk.between(.14, .22) & (lsm < 8),
             risk.between(.30, .42) & (lsm >= 8), (risk >= .70) & (lsm >= 10)]
    # Minimize total distance to risk-band midpoints, subject to 2 patients/site.
    # No selection on the magnitude of LSM beyond the specified eligibility criteria.
    target = [lo/2, .18, .36, .85]
    candidates = product(*(eligible.index[m] for m in masks))
    balanced = [idx for idx in candidates if sum(eligible.at[j, "center"] == "XH" for j in idx) == 2]
    assert balanced
    chosen = min(balanced, key=lambda t: sum(abs(risk[j]-r) for j, r in zip(t, target)))
    assert len(set(chosen)) == 4 and all(m[j] for j, m in zip(chosen, masks))
    rows = []
    for i, j in enumerate(chosen, 1):
        r = eligible.loc[j]
        zone = "Low" if r[MODEL] < lo else ("High" if r[MODEL] >= hi else "Intermediate")
        action = {"Low": "Defer VCTE", "Intermediate": "Schedule VCTE",
                  "High": "Priority VCTE / specialist"}[zone]
        rows.append(dict(case=i, center={"XH":"Xinghua", "CN":"Changning"}[r.center],
                         age_y=int(r.age), sex="Male" if r.sex == 1 else "Female",
                         FIB4=round(r["FIB-4"], 2), BMI_kg_m2=round(r.BMI, 1),
                         T2DM="Yes" if r.t2dm else "No", MASP1_ng_mL=round(r.MASP1, 2),
                         MASP8_risk_pct=round(100*r[MODEL], 1), tier=zone,
                         proposed_action=action, measured_LSM_kPa=float(r.lsm),
                         LSM_ge8="Yes" if r.lsm >= 8 else "No"))
    summary = pd.DataFrame(rows)
    assert summary.center.value_counts().to_dict() == {"Xinghua": 2, "Changning": 2}
    assert not summary.columns.str.contains("date|study_id|identifier", case=False).any()
    return summary, risk.loc[list(chosen)].to_numpy()


def draw(summary, risk, lo, hi):
    page = Page(83)
    page.header(3, 2.5, "A", "Real external FIB-4 gray-zone patient profiles")
    page.header(73, 2.5, "B", "MASP-8 predicted risk")
    page.header(133, 2.5, "C", "Triage and measured VCTE LSM")
    for x, label in [(6, "Case"), (14, "Age\n(y)"), (22, "Sex"), (32, "FIB-4"),
                     (42, "BMI\n(kg/m²)"), (52, "T2DM"), (64, "MASP1\n(ng/mL)")]:
        page.label(x, 13, label, bold=True)
    page.label(134, 13, "Proposed action", bold=True, align="left")
    page.label(177, 13, "LSM\n(kPa)", bold=True, align="right")
    page.rule(3, 19, 177, 19, INK)
    page.rule(3, 75, 177, 75, INK)
    ax = page.axes(74, 19, 55, 56)
    ax.set(xlim=(0, 1), ylim=(0, 4), yticks=[], xticks=[0, .25, .5, .75, 1])
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines[["left", "bottom"]].set_visible(False)
    for a, b, fill in [(0, lo, "#E6EFF8"), (lo, hi, "#F4F6F8"), (hi, 1, PAL["red_tint"])]:
        ax.axvspan(a, b, fc=fill, ec="none", zorder=0)
    for t, color in [(lo, BLUE), (hi, RED)]:
        ax.axvline(t, color=color, ls="--", lw=.75)
        page.label(74+t*55, 13, f"{t:.1%}", color, True)
    for i, r in summary.iterrows():
        y, c = 26+14*i, [BLUE, INK, INK, RED][i]
        if i:
            page.rule(3, y-7, 177, y-7, RULE, .5, zorder=2)
        for x, value in [(6, r.case), (14, r.age_y), (22, r.sex), (32, f"{r.FIB4:.2f}"),
                         (42, f"{r.BMI_kg_m2:.1f}"), (52, r.T2DM), (64, f"{r.MASP1_ng_mL:.2f}")]:
            page.label(x, y, str(value), bold=x == 6)
        t = risk[i]
        ax.plot(t, 3.5-i, "o", ms=5.6, color=RED, mec="white", mew=.6, zorder=3)
        # The annotation goes inside the wider adjacent risk interval.
        tx = [max(t+.055, lo+.04), t+.045, t-.045, t-.045][i]
        ax.text(tx, 3.5-i, f"{t:.1%}", weight="bold", ha="left" if i<2 else "right", va="center")
        page.label(134, y-2.3, f"{r.tier} risk", c, True, "left")
        page.label(134, y+2.3, r.proposed_action, align="left")
        page.label(177, y, f"{r.measured_LSM_kPa:.1f}", RED if r.LSM_ge8 == "Yes" else INK,
                   True, "right")
    page.finish("FigS2")


def main():
    lo, hi = cutoffs()
    summary, risk = select(lo, hi)
    path = DATA / "act2_dual_real_grayzone_examples_v3.tsv"
    text = summary.to_csv(sep="\t", index=False)
    if path.exists():
        assert path.read_text() == text, "Different de-identified examples already exist."
    draw(summary, risk, lo, hi)
    if not path.exists():
        with path.open("x") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
