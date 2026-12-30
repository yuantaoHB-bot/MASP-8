"""180 mm Lancet v4 style, adapted from ICC TLS _build/lancet_v4_style.py.
M2 and high-risk signals use crimson, conventional models use navy. Cohorts
use greys. The hepatology default uses decimal points. Call
apply_lancet_v4_rc(use_middot=True) for Lancet numeric formatters.
"""
from matplotlib import font_manager
from matplotlib.lines import Line2D
from pathlib import Path
import re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.ticker import FuncFormatter
import numpy as np

W, H_MAX, MM = 180.0, 225.0, 1.0 / 25.4
SZ_LETTER, SZ_TITLE, SZ_BODY = 9.0, 7.5, 6.5
KM_CI = False

PAL = dict(
    # M2 and high LSM
    red="#B30838",
    red_band="#F4D7DF",
    red_tint="#FBF0F3",
    rose="#D98A9E",
    # Comparator = Blue
    blue="#00549E",
    navy="#00549E",
    blue_band="#D6E3F2",
    navy_band="#D6E3F2",
    # Greyscale = Baseline / Cohorts / Single-series metrics
    ink="#231F20",            # External cohort, single-series metrics, text & spines
    charcoal="#231F20",
    mid_grey="#6E7781",       # Internal cohort, secondary comparator
    light_grey="#A6AEB6",     # Development cohort
    steel="#6E7781",
    grey_band="#DFE4E8",
    sparse_bg="#EFF2F5",      # Sparse risk-set shading (raw n < 10)
    zebra="#F6F8FA",          # Zebra striping ONLY for >=6-row forest plots
    rule="#D0D6DC",           # Subtle divider lines
)

USE_MIDDOT = False

def middot(text, use_middot=None):
    enabled = USE_MIDDOT if use_middot is None else use_middot
    s = str(text).replace("-", "−")
    return re.sub(r"(?<=\d)\.(?=\d)", "·", s) if enabled else s


def fmt_int(n):
    """Lancet integer formatting: no comma for 4 digits (1809); thin space for >=5 digits."""
    n = int(round(n))
    if abs(n) < 10000:
        return str(n).replace('-', '−')
    return f"{n:,}".replace(",", "\u2009").replace('-', '−')


def fmt_num(value, digits=3):
    s = f"{value:.{digits}f}"
    return middot(s)


def fmt_pct(value, digits=1, symbol=True, already_pct=False):
    v = value if already_pct else 100.0 * value
    if abs(v - 100.0) < 1e-6 and digits == 1:
        s = "100"
    else:
        s = middot(f"{v:.{digits}f}")
    return f"{s}%" if symbol else s


def fmt_ci(value, low, high, digits=3, sep="–"):
    return f"{fmt_num(value, digits)} ({fmt_num(low, digits)}{sep}{fmt_num(high, digits)})"


def fmt_p(p):
    if p < 0.0001:
        return middot("p<0.0001")
    d = max(3, 1 - int(np.floor(np.log10(p)))) if p < 0.01 else (3 if p < 0.1 else 2)
    return "p=" + middot(f"{p:.{d}f}")


def lancet_tick_formatter(digits=None, pct=False):
    def _f(x, _pos):
        if pct:
            if abs(x - round(x)) < 1e-6:
                return str(int(round(x))).replace('-', '−')
            return middot(f"{x:.1f}")
        if digits is not None:
            return middot(f"{x:.{digits}f}")
        if abs(x - round(x)) < 1e-6:
            return fmt_int(round(x))
        return middot(f"{x:g}")
    return FuncFormatter(_f)


def apply_lancet_v4_rc(use_middot=False):
    global USE_MIDDOT
    USE_MIDDOT = use_middot
    font_manager.findfont("Arial", fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": ["Arial"],
        "font.size": SZ_BODY,
        "axes.titlesize": SZ_TITLE,
        "axes.labelsize": SZ_BODY,
        "xtick.labelsize": SZ_BODY,
        "ytick.labelsize": SZ_BODY,
        "legend.fontsize": SZ_BODY,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.minor.width": 0.65, "ytick.minor.width": 0.65,
        "axes.titleweight": "bold", "savefig.dpi": 300,
        "axes.edgecolor": PAL["ink"],
        "text.color": PAL["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.2,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "savefig.bbox": None,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "MASLD-Lancet-v4",
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def stripe_rows(ax, y_positions, half_height=0.5, min_rows=6):
    """Apply subtle zebra striping ONLY when panel has >= min_rows rows."""
    if len(y_positions) < min_rows:
        return
    for i, y in enumerate(y_positions):
        if i % 2 == 0:
            ax.axhspan(y - half_height, y + half_height, color=PAL["zebra"], lw=0, zorder=0)


def draw_ci_dot(ax, y, est, low, high, color, *, marker="o", size=4.2, hollow=False, lw=1.1):
    ax.plot([low, high], [y, y], color=color, lw=lw, solid_capstyle="butt", clip_on=False, zorder=2)
    ax.plot(est, y, marker, ms=size, mfc="white" if hollow else color, mec=color,
            mew=0.85, clip_on=False, zorder=4)


class PageV4:
    """Exact-mm top-left coordinate page at 180 mm double-column width."""
    def __init__(self, h, w=W):
        if not (0 < h <= H_MAX and 0 < w <= W):
            raise ValueError(f"Page height {h} mm exceeds H_MAX={H_MAX} mm")
        self.w = float(w)
        self.h = float(h)
        self.fig = plt.figure(figsize=(self.w * MM, self.h * MM), dpi=300)

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / self.w, 1.0 - (y + h) / self.h, w / self.w, h / self.h])

    def text(self, x, y, s, size=SZ_BODY, **kwargs):
        if size not in (SZ_LETTER, SZ_TITLE, SZ_BODY):
            raise ValueError(f"Font size {size} pt violates v4 ladder for text: {s!r}")
        return self.fig.text(x / self.w, 1.0 - y / self.h, s, fontsize=size, **kwargs)

    def header(self, x, y, letter, title=""):
        self.text(x, y, letter, size=SZ_LETTER, weight="bold", va="top", ha="left", color=PAL["ink"])
        if title:
            self.text(x + 4.4, y + 0.35, title, size=SZ_TITLE, weight="bold", va="top", ha="left", color=PAL["ink"])

    def line(self, x, y, **kw):
        return self.fig.add_artist(Line2D(np.asarray(x)/self.w, 1-np.asarray(y)/self.h,
                                          transform=self.fig.transFigure, **kw))

    def crop(self, box):
        x, y, w, h = box
        return Bbox.from_bounds(x * MM, (self.h - y - h) * MM, w * MM, h * MM)


def export_v4(fig, stem, formats=("pdf", "png"), bbox=None):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pdf": {"CreationDate": None, "Producer": None}, "svg": {"Date": None}, "png": {"Software": None}}
    for ext in formats:
        fig.savefig(f"{stem}.{ext}", dpi=300, metadata=meta[ext], bbox_inches=bbox, pad_inches=0)


def audit_figure_v4(fig, name=""):
    """Check unshrunk text boxes, visible spines, paper and actual resolved fonts."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues, boxes, spines = [], [], []
    def check_bounds(label, box):
        if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
            issues.append("OUT_OF_BOUNDS: " + label)

    for a in fig.axes:
        if not a.get_visible():
            continue
        check_bounds("axes", a.bbox)
        if a.axison:
            for sp in a.spines.values():
                if sp.get_visible():
                    bb = sp.get_window_extent(renderer)
                    check_bounds("spine", bb)
                    spines.append(bb)
    for t in fig.findobj(mpl.text.Text):
        label = t.get_text().strip()
        if not label or not t.get_visible():
            continue
        family = font_manager.get_font(font_manager.findfont(t.get_fontproperties())).family_name
        if family != "Arial" or t.get_fontsize() not in (SZ_LETTER, SZ_TITLE, SZ_BODY):
            issues.append(f"FONT: {family} {t.get_fontsize()} {label}")
        box = t.get_window_extent(renderer)
        check_bounds(label, box)
        for other, bb in boxes:
            if bb.overlaps(box):
                issues.append(f"OVERLAP: {label} / {other}")
        if any(box.overlaps(bb) for bb in spines):
            issues.append(f"OVERLAP: {label} / spine")
        boxes.append((label, box))
    return dict(name=name, text_objects=len(boxes), words=sum(len(s.split()) for s, _ in boxes),
                overlaps=sum(s.startswith("OVERLAP") for s in issues),
                font_violations=sum(s.startswith("FONT") for s in issues),
                out_of_bounds=sum(s.startswith("OUT_OF_BOUNDS") for s in issues), issues=issues)
