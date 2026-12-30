"""Common geometry, input checks and production QA for CGH scheme 4B."""
import json
from pathlib import Path
import re
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_代码与建模/_shared"))
from plot_style_v4 import PageV4, PAL, apply_lancet_v4_rc, audit_figure_v4, export_v4
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

if not __debug__:
    raise RuntimeError("Enable assertions for data checks and figure QA.")
warnings.filterwarnings("error", message="Glyph .* missing from font.*")
apply_lancet_v4_rc(use_middot=False)
DATA = ROOT / "05_实验与分析结果/临床基线与分诊_v3"
DRY = DATA.parent / "干实验结果表"
OUT = ROOT / "06_图件"
POOL = "XH+CN_POOLED"
MODEL = "M2_lite"
RED, BLUE, INK, GRAY, RULE = (PAL[k] for k in ["red", "blue", "ink", "mid_grey", "rule"])


def read(stem, **kwargs):
    return pd.read_table(DATA / f"{stem}_v3.tsv", **kwargs)


def external():
    frame = read("act2_dual_ext_predictions")
    assert len(frame) == 396 and frame.study_id.is_unique
    assert frame.center.value_counts().to_dict() == {"XH": 214, "CN": 182}
    assert frame.lsm.notna().all() and (frame.lsm.ge(8) == frame.lsm_ge8).all()
    assert frame.lsm_ge8.sum() == 114
    assert frame[[MODEL, "M1", "FIB-4", "SAFE"]].apply(lambda x: x.between(0, 1).all()).all()
    return frame


def cutoffs():
    ledger = read("act2_dual_cutoff_ledger")
    item = ledger[(ledger.model == MODEL) & (ledger.scope == "All") & (ledger.cohort == POOL)]
    low, high = item.low_cut.item(), item.high_cut.item()
    assert (low, high) == (.080, .4813)
    return low, high


def prob(v, letter="P"):
    assert 0 <= v <= 1
    return f"{letter} < .001" if v < .001 else f"{letter} = {v:.3f}".replace("= 0.", "= .")


class Page(PageV4):
    """Physical coordinates in mm, including text and container checks."""
    def __init__(self, h):
        super().__init__(h)
        self.bounds = []

    def label(self, x, y, s, color=INK, bold=False, align="center", size=6.5,
              bounds=None, **kwargs):
        t = self.text(x, y, s, size=size, va="center", ha=align, color=color,
                      weight="bold" if bold else "normal", **kwargs)
        if bounds is not None:
            self.bounds.append((t, bounds))
        return t

    def box(self, x, y, w, h, fill="white", edge="none", lw=.55, z=.5):
        self.fig.add_artist(Rectangle((x/self.w, 1-(y+h)/self.h), w/self.w, h/self.h,
                            facecolor=fill, edgecolor=edge, linewidth=lw,
                            transform=self.fig.transFigure, zorder=z))

    def rule(self, x, y, x1, y1, color=RULE, lw=.55, **kwargs):
        self.line([x, x1], [y, y1], lw=lw, color=color, solid_capstyle="butt", **kwargs)

    def arrow(self, x, y, x1, y1, color=GRAY):
        v = np.array([x1-x, y1-y], float)
        v /= np.linalg.norm(v)
        end = np.array([x1, y1])
        base = end - 1.5*v
        side = .88*np.array([-v[1], v[0]])
        self.rule(x, y, *base, color, .65)
        pts = [(a/self.w, 1-b/self.h) for a, b in (base-side, base+side, end)]
        self.fig.add_artist(Polygon(pts, fc=color, ec="none", transform=self.fig.transFigure))

    def finish(self, name):
        audit = audit_figure_v4(self.fig, name)
        print(json.dumps(audit, ensure_ascii=False), flush=True)
        assert not audit["issues"]
        for text, (x, y, w, h) in self.bounds:
            b = text.get_window_extent().transformed(self.fig.transFigure.inverted())
            assert x <= self.w*b.x0 and self.w*b.x1 <= x+w, text.get_text()
            assert y <= self.h*(1-b.y1) and self.h*(1-b.y0) <= y+h, text.get_text()
        with tempfile.TemporaryDirectory(dir=OUT, prefix=".qa-") as td:
            stem = Path(td) / name
            export_v4(self.fig, stem)
            pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png")
            with pymupdf.open(pdf) as doc:
                assert len(doc) == 1 and not doc[0].get_images()
                assert abs(doc[0].rect.width*25.4/72 - 180) < .001
                fonts = doc[0].get_fonts()
                assert fonts and all("Arial" in f[3] and f[2] == "Type0" for f in fonts), fonts
                assert not re.search(r"\b(M[012](_lite)?|Act [12]|MH_Full|centre|Standardised)\b",
                                     doc[0].get_text())
            with Image.open(png) as im:
                assert np.allclose(im.info["dpi"], (300, 300), atol=.01)
                assert im.size == tuple(int(v*300/25.4) for v in [self.w, self.h])
                im.verify()
            for path in (pdf, png):
                path.replace(OUT / path.name)
        plt.close(self.fig)
