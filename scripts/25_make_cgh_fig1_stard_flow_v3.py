#!/usr/bin/env python3
"""One STARD flow, with mutually exclusive exclusions and analysis roles."""
import sys
sys.dont_write_bytecode = True
from cgh_v3_draw import Page, read, PAL, INK, BLUE, RED, GRAY, RULE

ARMS = ["MH_PRO", "MH_CONTROL", "XH_PRO", "CN_PRO"]
NAMES = ["Minhang MASLD", "Minhang Control", "Xinghua MASLD", "Changning MASLD"]


def main():
    flow = read("cohort_flow_stard").set_index("code", verify_integrity=True).drop(columns="item")
    cohort = read("clinical_elisa_merged", usecols=["study_id", "cohort_group", "lsm", "fib4_zone"])
    assert cohort.study_id.is_unique and len(cohort) == 1084
    assert (flow.loc[[f"E{i:02d}" for i in range(1, 13)]].sum() == flow.loc["screen_failed_n"]).all()
    assert (flow.loc["assessed_n"] - flow.loc["screen_failed_n"] == flow.loc["screen_passed_n"]).all()
    assert ((100*flow.loc["screen_failed_n"]/flow.loc["assessed_n"]).round(1)
            == flow.loc["screen_failure_rate_pct"]).all()
    counts = flow.drop(index="screen_failure_rate_pct")
    assert (counts[ARMS].sum(axis=1) == counts.ALL_COHORT).all()
    assert (counts[ARMS[2:]].sum(axis=1) == counts["XH+CN_POOLED"]).all()
    assert flow.loc["assessed_n", ARMS].tolist() == [738, 172, 293, 248]
    assert flow.loc["screen_passed_n", ARMS].tolist() == [573, 115, 214, 182]
    total = flow.ALL_COHORT
    assert (total.assessed_n, total.screen_failed_n, total.screen_passed_n) == (1451, 367, 1084)

    p = Page(94)
    p.label(3, 4.0, "Three-center prospective participant flow", INK, True, "left", size=7.5)
    p.rule(3, 7.5, 177, 7.5, INK, .7)
    for x, text, color in [(24, f"{total.assessed_n:,.0f} assessed", INK),
                            (90, f"{total.screen_failed_n:.0f} excluded ({total.screen_failure_rate_pct:.1f}%)", INK),
                            (156, f"{total.screen_passed_n:,.0f} enrolled", RED)]:
        p.label(x, 13.5, text, color, True, size=7.5)
    for x in (46, 112):
        p.arrow(x, 13.5, x+22, 13.5)
    starts = [3 + 44.25*i for i in range(4)]
    w = 41.25
    for i, (x, arm, name) in enumerate(zip(starts, ARMS, NAMES)):
        col = flow[arm]
        sub = cohort[cohort.cohort_group == arm]
        assert len(sub) == col.screen_passed_n
        cx = x + w/2
        color = [INK, GRAY, BLUE, BLUE][i]

        def row(y, text, c=INK, bold=False, size=6.5):
            p.label(cx, y, text, c, bold, size=size, bounds=(x+.75, y-2.2, w-1.5, 4.4))

        p.box(x, 20, w, 12, edge=RULE)
        p.rule(x, 20, x+w, 20, color, 1.25)
        row(23.7, name, color, True, 7.5)
        row(28.5, f"Assessed (n = {col.assessed_n:.0f})")
        p.arrow(cx, 32, cx, 36.1, color)
        p.box(x, 36.4, w, 8, PAL["sparse_bg"])
        row(40.4, f"Excluded {col.screen_failed_n:.0f} ({col.screen_failure_rate_pct:.1f}%)")
        p.arrow(cx, 44.4, cx, 48.5, color)
        p.box(x, 48.8, w, 20.4, edge=RULE)
        row(52.6, f"Enrolled (n = {len(sub)})", color, True, 7.5)
        p.rule(x+2, 56, x+w-2, 56)
        if i == 1:
            row(60, "Imaging-negative controls")
            row(65.1, "Excluded from model fitting")
        else:
            row(60, f"LSM ≥8.0 kPa (n = {sub.lsm.ge(8).sum()})")
            row(65.1, f"FIB-4 gray zone (n = {sub.fib4_zone.eq('gray').sum()})")

    for j, color in [(0, INK), (2, BLUE)]:
        x, width = starts[j], w+44.25
        cx = x+width/2
        left, right = x+w/2, x+width-w/2
        for side in (left, right):
            p.rule(side, 69.2, side, 73, color)
        p.rule(left, 73, right, 73, color)
        p.arrow(cx, 73, cx, 77, color)
        p.box(x, 77.3, width, 13.4, PAL["blue_band" if j else "sparse_bg"])
        sub = cohort[cohort.cohort_group.isin(ARMS[j:j+2])]
        if j:
            events, gray = sub.lsm.ge(8).sum(), sub.fib4_zone.eq("gray").sum()
            assert (len(sub), events, gray) == (396, 114, 107)
            title = f"Pooled external validation (n = {len(sub)})"
            note = f"LSM ≥8.0 kPa (n = {events})     FIB-4 gray zone (n = {gray})"
        else:
            title = f"Biomarker assessment (n = {len(sub)})"
            note = f"Model development limited to MASLD (n = {flow.MH_PRO.screen_passed_n:.0f})"
        p.label(cx, 81.3, title, color, True, size=7.5, bounds=(x+1, 78, width-2, 6))
        p.label(cx, 86.8, note, bounds=(x+1, 84, width-2, 6))
    p.finish("Fig1")


if __name__ == "__main__":
    main()
