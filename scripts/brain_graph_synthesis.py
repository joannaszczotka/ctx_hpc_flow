"""Synthesis pages for the brain-wide graph atlas: what holds across connection rules, timescales, conditions and states.

Reads every connection table (scripts/fast_edges.py; top 1 % split-half rule and Jia et al.'s rule; 25, 100 and 200 ms jitter; spontaneous
activity, flash, click, puff and the persistent endogenous events as a stimulus-style condition, 1 s after onset) and condenses it into counts
per mouse x rule x timescale x condition x state x ordered region pair. Direction index of a region pair in one mouse: (connections with
region A's unit first - connections with region B's unit first) / all, with >= 5 connections; across mice the median and the number of mice
with each sign. Pages: S1 what is compared (conditions, states, timescales, rules, coverage); S2 the method, step by step; S3 sanity checks
(planted connections from scripts/planted_connections_sim.py, thalamus and midbrain before cortex, LGd and LP before VISp); S4 spontaneous
activity under both rules; S5 five headlines with their per-mouse evidence; S6 the color key of the atlas pages and reading notes. Agreement: Spearman correlation of pooled region-pair indices (>= 20 connections,
>= 3 mice). Robust region pairs: same sign at 100 and 200 ms under both rules, >= 4 mice, >= 75 % of mice agreeing, |median index| >= 0.2.
Connection density: connections / tested pairs.
Outputs (git-ignored): outputs/brain_graph_atlas/brain_graph_synthesis.pdf and the tables in outputs/brain_graph_synthesis/.
Run (process name ctxflow_synthesis; --reuse reads the cached counts):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_synthesis -B scripts/brain_graph_synthesis.py [--reuse]
"""
import textwrap, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, wilcoxon

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "outputs"; TAB = O / "brain_graph_synthesis"; PDF = O / "brain_graph_atlas" / "brain_graph_synthesis.pdf"
SRC = {("top1", 25): ["fast_edges", "event_fast_edges"], ("top1", 100): ["mid_edges", "event_mid_edges"], ("top1", 200): ["slow_edges", "event_slow_edges"],
       ("jia", 25): ["fast_edges_jia", "event_fast_edges_jia"], ("jia", 100): ["mid_edges_jia", "event_mid_edges_jia"], ("jia", 200): ["slow_edges_jia", "event_slow_edges_jia"]}
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB", "SCig": "SCm", "SCiw": "SCm", "SCdg": "SCm", "SCdw": "SCm", "SCzo": "SCs", "SCsg": "SCs", "SCop": "SCs"}
STATES, SNAME, SCOL = ("W", "N", "R"), {"W": "Wake", "N": "NREM", "R": "REM"}, {"W": "#2f3337", "N": "#3B82F6", "R": "#E04B59"}
CONDS = ("spont", "flash", "click", "puff", "event"); CNAME = {"spont": "spontaneous", "flash": "flash", "click": "click", "puff": "puff", "event": "endogenous events"}
RED, BLUE, INK, MUTE, HAIR = "#b2182b", "#2166ac", "#1a1a1a", "0.42", "0.80"
DIV_COL = {"Isocortex": "#4d5257", "HPF": "#2E9C8A", "TH": "#7A5BA6", "MB": "#D9822B"}
DIRMAP = LinearSegmentedColormap.from_list("dir", [BLUE, "#f2f2f2", RED]); AGRMAP = LinearSegmentedColormap.from_list("agr", ["#f7f7f7", "#3f3f3f"])
MIN_C, MIN_M = 5, 4
CTX = {"MOs", "MOp", "SSp", "SSs", "ACA", "VISp", "RSP", "VISpm", "VISa", "VISam", "AUD", "PL", "ORB"}
PATHS = [("LGd → VISp", {"LGd"}, {"VISp"}), ("LP → VISp", {"LP"}, {"VISp"}), ("LD → RSP", {"LD"}, {"RSP"}), ("AV/AD/AM → RSP", {"AV", "AD", "AM"}, {"RSP"}),
         ("VPM → SSp", {"VPM"}, {"SSp"}), ("VPL → SSp", {"VPL"}, {"SSp"}), ("VAL → MOp/MOs", {"VAL"}, {"MOp", "MOs"}), ("VM → MOs/MOp", {"VM"}, {"MOs", "MOp"}),
         ("MD → ACA/MOs/PL", {"MD"}, {"ACA", "MOs", "PL"}), ("DG → CA3", {"DG"}, {"CA3"}), ("CA3 → CA1", {"CA3"}, {"CA1"}), ("CA1 → SUB", {"CA1"}, {"SUB"}),
         ("cortex → CP", CTX, {"CP"}), ("SCs → SCm", {"SCs"}, {"SCm"}), ("VISp → higher visual", {"VISp"}, {"VISpm", "VISam", "VISa", "VISl", "VISal", "VISrl"})]
BG_REG = {"CP", "GPe", "SNr", "SNc"}                                     # basal ganglia: striatum, pallidum, substantia nigra
DPAIRS = [("TH", "Isocortex"), ("MB", "Isocortex"), ("Isocortex", "HPF"), ("TH", "HPF"), ("MB", "HPF"), ("MB", "TH"), ("Isocortex", "BG"),
          ("BG", "TH"), ("BG", "MB")]
DNAME = {"TH": "thalamus", "Isocortex": "cortex", "HPF": "hippocampus", "MB": "midbrain", "BG": "basal ganglia"}


# ------------------------------------------------------------------ data ------------------------------------------------------------------
def counts():
    """Connections per mouse x rule x timescale x condition x state x ordered region pair; tested pairs per mouse x cell."""
    cnt, tst = [], []
    for (rule, scale), dirs in SRC.items():
        for d in dirs:
            for f in sorted((O / d).glob("*_edges.parquet")):
                ses = f.name.replace("_edges.parquet", ""); mouse = ses.split("_")[0]
                e = pd.read_parquet(f, columns=["cond", "state", "lead_region", "fol_region", "lead_division", "fol_division"])
                if len(e):
                    cnt.append(e.groupby(["cond", "state", "lead_region", "fol_region", "lead_division", "fol_division"], observed=True).size()
                               .rename("n").reset_index().assign(rule=rule, scale=scale, mouse=mouse, session=ses))
                tf = f.with_name(f.name.replace("_edges.parquet", "_tested.parquet"))
                if tf.exists():
                    t = pd.read_parquet(tf)
                    if len(t): tst.append(t.assign(rule=rule, scale=scale, mouse=mouse, session=ses))
    C = pd.concat(cnt, ignore_index=True); T = pd.concat(tst, ignore_index=True)
    for c in ("lead_region", "fol_region"): C[c] = C[c].astype(str).replace(ALIAS)
    C["cond"] = C.cond.replace({"free": "spont"}); T["cond"] = T.cond.replace({"free": "spont"})
    return C, T


def mouse_di(d, A, B):
    """Per-mouse index for A first vs B first (A, B: sets of region names); mice with >= MIN_C connections."""
    f = d[d.lead_region.isin(A) & d.fol_region.isin(B)].groupby("mouse").n.sum(); b = d[d.lead_region.isin(B) & d.fol_region.isin(A)].groupby("mouse").n.sum()
    t = pd.concat([f.rename("f"), b.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]
    return (t.f - t.b) / (t.f + t.b), t


def sanity(C):
    rows = []
    for (rule, scale, cond, state), d in C.groupby(["rule", "scale", "cond", "state"]):
        for name, A, B in PATHS:
            di, t = mouse_di(d, A, B)
            if len(t): rows.append(dict(rule=rule, scale=scale, cond=cond, state=state, path=name, mice=len(di), pos=int((di > 0).sum()),
                                        fw=t.f.sum() / (t.f.sum() + t.b.sum()), n=int(t.f.sum() + t.b.sum()), per_mouse=list(50 + 50 * di.to_numpy())))
    return pd.DataFrame(rows)


def pair_table(C):
    """Unordered region pairs: per-mouse counts and index for every cell."""
    D = C[C.lead_region != C.fol_region].copy(); a, b = D.lead_region.to_numpy(), D.fol_region.to_numpy(); s = a < b
    D["A"], D["B"] = np.where(s, a, b), np.where(s, b, a); D["fw"], D["bw"] = np.where(s, D.n, 0), np.where(s, 0, D.n)
    M = D.groupby(["rule", "scale", "cond", "state", "A", "B", "mouse"])[["fw", "bw"]].sum().reset_index()
    return M


def coverage(C):
    """Per rule x timescale x condition x state: mice with >= 20 connections between regions, and all connections."""
    D = C[C.lead_region != C.fol_region].groupby(["rule", "scale", "cond", "state", "mouse"]).n.sum().reset_index()
    return D.groupby(["rule", "scale", "cond", "state"]).agg(mice=("n", lambda v: int((v >= 20).sum())), conn=("n", "sum")).reset_index()


def pooled_di(M, min_n=20, min_m=3):
    g = M.groupby(["rule", "scale", "cond", "state", "A", "B"]).agg(fw=("fw", "sum"), bw=("bw", "sum"), mice=("mouse", "nunique")).reset_index()
    g = g[((g.fw + g.bw) >= min_n) & (g.mice >= min_m)]; g["di"] = (g.fw - g.bw) / (g.fw + g.bw)
    return {k: d.set_index(["A", "B"]).di for k, d in g.groupby(["rule", "scale", "cond", "state"])}


def agree(P, k1, k2):
    if k1 not in P or k2 not in P: return np.nan, 0
    j = pd.concat([P[k1].rename("x"), P[k2].rename("y")], axis=1).dropna()
    return (spearmanr(j.x, j.y).correlation, len(j)) if len(j) >= 10 else (np.nan, len(j))


def robust(M, DIVOF):
    Mi = M[(M.fw + M.bw) >= MIN_C].copy(); Mi["di"] = (Mi.fw - Mi.bw) / (Mi.fw + Mi.bw)
    G = Mi.groupby(["rule", "scale", "cond", "state", "A", "B"]).agg(med=("di", "median"), mice=("di", "size"),
                                                                     cons=("di", lambda v: max((v > 0).mean(), (v < 0).mean()))).reset_index()
    out, tested = {}, {}
    for st in STATES:
        g = G[(G.cond == "spont") & (G.state == st) & G.scale.isin([100, 200])]
        piv = g.pivot_table(index=["A", "B"], columns=["rule", "scale"], values=["med", "mice", "cons"])
        keys = [("top1", 100), ("top1", 200), ("jia", 100), ("jia", 200)]
        if any(("med",) + k not in piv.columns for k in keys): out[st] = pd.DataFrame(); tested[st] = 0; continue
        testable = pd.concat([piv[("mice",) + k] >= MIN_M for k in keys], axis=1).all(axis=1)
        ok = testable & pd.concat([(piv[("cons",) + k] >= 0.75) & (piv[("med",) + k].abs() >= 0.2) for k in keys], axis=1).all(axis=1)
        ok &= np.sign(piv[[("med",) + k for k in keys]]).nunique(axis=1) == 1
        r = piv[ok]; mdi = r[[("med",) + k for k in keys]].mean(axis=1)
        df = pd.DataFrame({"A": [i[0] for i in r.index], "B": [i[1] for i in r.index], "di": mdi.to_numpy(), "mice": r[[("mice",) + k for k in keys]].min(axis=1).to_numpy()})
        df["leader"], df["follower"] = np.where(df.di > 0, df.A, df.B), np.where(df.di > 0, df.B, df.A); df["share"] = 50 + 50 * df.di.abs()
        df["div_l"], df["div_f"] = df.leader.map(DIVOF), df.follower.map(DIVOF)
        out[st], tested[st] = df.sort_values("share", ascending=False), int(testable.sum())
    return out, tested


def division_table(C):
    rows = []
    for (rule, scale, cond, state), d in C.groupby(["rule", "scale", "cond", "state"]):
        la = pd.Series(np.where(d.lead_region.isin(BG_REG), "BG", d.lead_division.astype(str)), index=d.index)
        lb = pd.Series(np.where(d.fol_region.isin(BG_REG), "BG", d.fol_division.astype(str)), index=d.index)
        for x, y in DPAIRS:
            f = d[(la == x) & (lb == y)].groupby("mouse").n.sum(); b = d[(la == y) & (lb == x)].groupby("mouse").n.sum()
            t = pd.concat([f.rename("f"), b.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]
            if len(t) < 3: continue
            di = (t.f - t.b) / (t.f + t.b)
            rows.append(dict(rule=rule, scale=scale, cond=cond, state=state, pair=f"{DNAME[x]} → {DNAME[y]}", x=x, y=y, med=di.median(), mice=len(di),
                             pos=int((di > 0).sum()), p=wilcoxon(di).pvalue if len(di) >= 5 and (di != 0).any() else np.nan, per_mouse=list(di.to_numpy())))
    return pd.DataFrame(rows)


def density(C, T):
    if "matched" in T.columns: T = T[~T.matched.astype(bool)]
    ten = T.groupby(["rule", "scale", "cond", "state", "mouse"]).n.sum().rename("tested"); con = C.groupby(["rule", "scale", "cond", "state", "mouse"]).n.sum().rename("conn")
    D = pd.concat([ten, con], axis=1).dropna(); D["dens"] = 100 * D.conn / D.tested
    return D.reset_index()


# ------------------------------------------------------------------ style ------------------------------------------------------------------
EXO, ENDO, SPONT = "#13896B", "#8C3A2B", "#6b6b6b"
CCOL = {"spont": SPONT, "flash": EXO, "click": EXO, "puff": EXO, "event": ENDO}
NODE = {"Isocortex": (0.18, 0.86), "HPF": (0.92, 0.70), "MB": (0.47, 0.09), "TH": (0.68, 0.47), "BG": (0.45, 0.46)}
NLAB = {"Isocortex": "CTX", "BG": "BG", "TH": "TH", "HPF": "HPF", "MB": "MB"}
NCOL = {**DIV_COL, "BG": "#7F8B2F"}
PANEL = dict(fontsize=10, fontweight="bold", color=INK, va="bottom")


def page(kicker, title, n, lead=None, lead_col=INK):
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.text(0.07, 0.972, kicker.upper(), fontsize=7, color="0.5", va="top", fontweight="bold")
    rnd = fig.canvas.get_renderer(); fs = 14.0
    while True:                                                           # the condition, in its color, opens the title; shrink to fit
        ts = []; x = 0.07
        for txt, col in ([(lead + ":", lead_col)] if lead else []) + [(title, INK)]:
            t = fig.text(x, 0.957, txt, fontsize=fs, fontweight="bold", color=col, va="top"); ts.append(t)
            x += t.get_window_extent(renderer=rnd).width / fig.bbox.width + 0.007
        if x <= 0.935 or fs <= 11: break
        for t in ts: t.remove()
        fs -= 0.5
    fig.add_artist(Line2D([0.07, 0.93], [0.930, 0.930], color=HAIR, lw=0.6))
    fig.text(0.07, 0.018, "Brain-wide graph atlas · synthesis", fontsize=7, color="0.55"); fig.text(0.93, 0.018, f"S{n}", fontsize=7.5, color="0.35", ha="right")
    return fig


NB = lambda txt: txt.replace(" %", "\u00a0%").replace(" ms", "\u00a0ms")                 # keep numbers with their units on one line


def wrapped(fig, x, y, text, width, size=7, color=MUTE, **kw):
    fig.text(x, y, "\n".join(textwrap.wrap(NB(text), width=width)), fontsize=size, color=color, va="top", linespacing=1.32, **kw)


def textblock(fig, x, y, items, width=60, size=8.0, line=0.0138, gap=0.0040, bullet_col=None):
    """('h', text) header, ('p', text) paragraph, ('b', text) bullet, ('c', (color, text)) bullet with a colored marker,
    ('bb', (lead, text)) bullet whose lead words are bold."""
    rnd = fig.canvas.get_renderer()
    for kind, txt in items:
        if kind == "h":
            y -= 0.004; fig.text(x, y, txt, fontsize=size + 1.6, fontweight="bold", color=INK, va="top"); y -= 0.020; continue
        lead, col, body = None, None, txt
        if kind == "c": col, body = txt
        elif kind == "bb": lead, body = txt; lead = NB(lead)
        bullet = kind in ("b", "c", "bb"); full = NB(f"{lead} {body}" if lead else body)
        lines = textwrap.wrap(full, width=width - (3 if bullet else 0))
        for i, ln in enumerate(lines):
            if bullet and i == 0:
                if col: fig.add_artist(plt.Circle((x + 0.005, y - 0.0052), 0.0034, transform=fig.transFigure, color=col, lw=0))
                else: fig.text(x, y, "•", fontsize=size, color=INK, va="top")
            xx = x + (0.016 if bullet else 0)
            if i == 0 and lead and ln.startswith(lead):
                t = fig.text(xx, y, lead, fontsize=size, color=INK, va="top", fontweight="bold")
                fig.text(xx + t.get_window_extent(renderer=rnd).width / fig.bbox.width + 0.004, y, ln[len(lead):].lstrip(), fontsize=size, color=INK, va="top")
            else: fig.text(xx, y, ln, fontsize=size, color=INK, va="top")
            y -= line
        y -= gap
    return y


def clean(ax, left=True, bottom=True):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.spines["left"].set_visible(left); ax.spines["bottom"].set_visible(bottom)
    for s_ in ("left", "bottom"): ax.spines[s_].set_linewidth(0.6); ax.spines[s_].set_color("0.35")
    ax.tick_params(labelsize=6.4, width=0.6, length=2.5, color="0.35")


def letter(fig, ax, L, dx=-0.055, dy=0.012):
    b = ax.get_position(); fig.text(b.x0 + dx, b.y1 + dy, L, **PANEL)


def network(ax, DG, cond, state, rule="top1", scale=200, show_label=True):
    """Division-level order as a schematic: arrow from the division whose units fire first; width by the median index over mice; red when the index is
    >= 0.1 with >= 70 % of >= 5 mice agreeing, gray otherwise; label: median index and mice with that sign / mice."""
    from matplotlib.patches import FancyArrowPatch
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    d = DG[(DG.rule == rule) & (DG.scale == scale) & (DG.cond == cond) & (DG.state == state)]; labs = []
    for _, r in d.iterrows():
        if r.mice < 3: continue
        a, b = (r.x, r.y) if r.med >= 0 else (r.y, r.x); m = abs(r.med); agree_n = r.pos if r.med >= 0 else r.mice - r.pos
        strong = m >= 0.1 and agree_n / r.mice >= 0.7 and r.mice >= 5
        col = DIRMAP(0.5 + 0.5 * min(m / 0.6, 1.0)) if strong else "#d6d6d6"
        ax.add_patch(FancyArrowPatch(NODE[a], NODE[b], arrowstyle="-|>", mutation_scale=6 + 8 * min(m, 0.7), lw=0.5 + 4.6 * min(m, 0.7), color=col,
                                     shrinkA=11, shrinkB=13, zorder=2 if strong else 1))
        if show_label and strong: labs.append((m, NODE[a], NODE[b], f"{m:.2f}\n{int(agree_n)}/{int(r.mice)}"))
    taken = [(x - 0.06, x + 0.06, y - 0.09, y + 0.09) for x, y in NODE.values()]
    for m, A, B, txt in sorted(labs, key=lambda t: -t[0]):                    # strongest first, at the first free point along its arrow
        for f in (0.5, 0.38, 0.62, 0.28, 0.72, 0.5):
            cx, cy = A[0] + f * (B[0] - A[0]), A[1] + f * (B[1] - A[1]); bx = (cx - 0.055, cx + 0.055, cy - 0.065, cy + 0.065)
            if not any(bx[0] < t[1] and t[0] < bx[1] and bx[2] < t[3] and t[2] < bx[3] for t in taken): break
        taken.append(bx)
        ax.text(cx, cy, txt, fontsize=5.0, ha="center", va="center", color=INK, zorder=4, linespacing=0.95,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.94))
    for k, (x, y) in NODE.items():
        ax.scatter([x], [y], s=290, color=NCOL[k], zorder=3, lw=0)
        ax.text(x, y, NLAB[k], ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=5)


def scatter(ax, P, k1, k2, xl, yl, col="0.25"):
    j = pd.concat([P[k1].rename("x"), P[k2].rename("y")], axis=1).dropna() if k1 in P and k2 in P else pd.DataFrame(columns=["x", "y"])
    ax.plot([-1, 1], [-1, 1], color="0.75", lw=0.6, ls=(0, (3, 2)), zorder=1); ax.axhline(0, color="0.88", lw=0.5, zorder=0); ax.axvline(0, color="0.88", lw=0.5, zorder=0)
    ax.scatter(j.x, j.y, s=6, color=col, alpha=0.55, lw=0, zorder=2)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_aspect("equal")
    ax.set_xlabel(xl, fontsize=6.4, labelpad=1.5); ax.set_ylabel(yl, fontsize=6.4, labelpad=1.0); clean(ax)
    r = spearmanr(j.x, j.y).correlation if len(j) >= 10 else np.nan
    return r, len(j)


# ------------------------------------------------------------------ pages ------------------------------------------------------------------
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Ellipse

MBREG = ["MRN", "PAG", "APN", "SCm"]
LS = (25, 100, 200)
VIS = ["LGd → VISp", "LP → VISp"]
TH_, MB_, CH_ = "thalamus → cortex", "midbrain → cortex", "cortex → hippocampus"
CSHORT = {"spont": "spont.", "flash": "flash", "click": "click", "puff": "puff", "event": "endogenous\nevents"}
CLONG = {"spont": "spontaneous", "flash": "flash", "click": "click", "puff": "puff", "event": "endogenous events"}


def dot(fig, x, y, col, r=0.0034):
    fig.add_artist(Ellipse((x, y), 2 * r, 2 * r * 8.5 / 11.0, transform=fig.transFigure, color=col, lw=0))


def box(fig, x, y, w, h, fc="#f5f5f2"):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.008", transform=fig.transFigure, fc=fc, ec="none", zorder=0))


def per_mouse_paths(C, rule="jia", scale=200, states=("W", "N")):
    """Per mouse: connections with the expected leader first (f) and second (b), spontaneous activity of the given states pooled."""
    d = C[(C.rule == rule) & (C.scale == scale) & (C.cond == "spont") & C.state.isin(states)]
    out = {}
    for name, A, Bs in PATHS:
        if name in VIS: di, t = mouse_di(d, A, Bs); out[name] = t.assign(di=di)
    return out


def mb_regions(C, rule="top1", scale=200, state="W"):
    rows = []; d = C[(C.rule == rule) & (C.scale == scale) & (C.state == state)]
    for reg in MBREG:
        for c in CONDS:
            x = d[d.cond == c]
            f = x[(x.lead_region == reg) & (x.fol_division.astype(str) == "Isocortex")].groupby("mouse").n.sum()
            b = x[(x.fol_region == reg) & (x.lead_division.astype(str) == "Isocortex")].groupby("mouse").n.sum()
            t = pd.concat([f.rename("f"), b.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]
            if len(t):
                sh = 100 * t.f / (t.f + t.b)
                rows.append(dict(region=reg, cond=c, med=sh.median(), mice=len(sh), first=int((sh > 50).sum()), per_mouse=list(sh.to_numpy())))
    return pd.DataFrame(rows)


def hpc_vs_ctx(C, regs=("DG", "CA3", "CA1", "SUB")):
    """Per hippocampal subfield: per-mouse index, subfield unit first (+) against cortex, spontaneous activity."""
    rows = []; d = C[C.cond == "spont"]
    for (rule, sc, st), x in d.groupby(["rule", "scale", "state"]):
        for reg in regs:
            f = x[(x.lead_region == reg) & (x.fol_division.astype(str) == "Isocortex")].groupby("mouse").n.sum()
            b = x[(x.fol_region == reg) & (x.lead_division.astype(str) == "Isocortex")].groupby("mouse").n.sum()
            t = pd.concat([f.rename("f"), b.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]
            if len(t) >= 3:
                di = (t.f - t.b) / (t.f + t.b)
                rows.append(dict(region=reg, rule=rule, scale=sc, state=st, med=di.median(), mice=len(di), pos=int((di > 0).sum()), per_mouse=list(di.to_numpy())))
    return pd.DataFrame(rows)


def rem_similarity(M, reps=200, seed=0):
    """Spearman r of pooled region-pair indices, REM against wake and REM against NREM, per condition (Jia et al.'s rule, 100 and 200 ms);
    percentile ranges from resampling mice with replacement."""
    def pooled(Mx, st):
        g = Mx[Mx.state == st].groupby(["A", "B"]).agg(fw=("fw", "sum"), bw=("bw", "sum"), m=("mouse", "nunique"))
        g = g[((g.fw + g.bw) >= 20) & (g.m >= 3)]; return (g.fw - g.bw) / (g.fw + g.bw)
    def r(a, b):
        j = pd.concat([a.rename("x"), b.rename("y")], axis=1).dropna(); return spearmanr(j.x, j.y).correlation if len(j) >= 10 else np.nan
    rng = np.random.default_rng(seed); rows = []
    for sc in (100, 200):
        for c in CONDS:
            Mc = M[(M.rule == "jia") & (M.scale == sc) & (M.cond == c)]; mice = np.array(sorted(Mc.mouse.unique()))
            wr, nr = r(pooled(Mc, "W"), pooled(Mc, "R")), r(pooled(Mc, "N"), pooled(Mc, "R")); B_ = []
            for _ in range(reps):
                Mb = pd.concat([Mc[Mc.mouse == m].assign(mouse=f"{m}_{k}") for k, m in enumerate(rng.choice(mice, mice.size, replace=True))])
                B_.append((r(pooled(Mb, "W"), pooled(Mb, "R")), r(pooled(Mb, "N"), pooled(Mb, "R"))))
            B_ = np.array(B_); d = B_[:, 0] - B_[:, 1]; ok = np.isfinite(d)
            rows.append(dict(scale=sc, cond=c, WR=wr, NR=nr, WR_lo=np.nanpercentile(B_[:, 0], 2.5), WR_hi=np.nanpercentile(B_[:, 0], 97.5),
                             NR_lo=np.nanpercentile(B_[:, 1], 2.5), NR_hi=np.nanpercentile(B_[:, 1], 97.5), frac=(d[ok] > 0).mean()))
    return pd.DataFrame(rows)


def division_mouse(C, scale=200, rule="top1"):
    """Per mouse: division-level index for thalamus, midbrain and cortex-hippocampus pairs, per condition and state."""
    rows = []; d = C[(C.rule == rule) & (C.scale == scale)]
    for (c, st), x in d.groupby(["cond", "state"]):
        la = np.where(x.lead_region.isin(BG_REG), "BG", x.lead_division.astype(str)); lb = np.where(x.fol_region.isin(BG_REG), "BG", x.fol_division.astype(str))
        for (a, b), name in ((("TH", "Isocortex"), TH_), (("MB", "Isocortex"), MB_), (("Isocortex", "HPF"), CH_)):
            f = x[(la == a) & (lb == b)].groupby("mouse").n.sum(); bk = x[(la == b) & (lb == a)].groupby("mouse").n.sum()
            t = pd.concat([f.rename("f"), bk.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]
            rows += [dict(cond=c, state=st, pair=name, mouse=m, di=(r_.f - r_.b) / (r_.f + r_.b)) for m, r_ in t.iterrows()]
    return pd.DataFrame(rows)


def cascade_drive(CAS):
    """Per mouse and state, spontaneous activity: connections in the cascade's direction per tested pair of the cascade's region pairs, and their
    mean |weight| (top 1 % and Jia et al.'s rule, 100 and 200 ms)."""
    E = CAS[0]; down = set(map(tuple, E[["leader", "follower"]].drop_duplicates().to_numpy())); und = {tuple(sorted(x)) for x in down}; rows = []
    for (rule, sc), dirs in SRC.items():
        if sc == 25: continue
        for f in sorted((O / dirs[0]).glob("*_edges.parquet")):
            tf = f.with_name(f.name.replace("_edges.parquet", "_tested.parquet"))
            if not tf.exists(): continue
            e = pd.read_parquet(f, columns=["cond", "state", "lead_region", "fol_region", "w_all"]); e = e[e.cond == "free"]
            t = pd.read_parquet(tf); t = t[t.cond == "free"]
            for c in ("lead_region", "fol_region"): e[c] = e[c].astype(str).replace(ALIAS)
            for c in ("A", "B"): t[c] = t[c].astype(str).replace(ALIAS)
            for st in STATES:
                es, ts = e[e.state == st], t[t.state == st]
                isd = np.array([k in down for k in zip(es.lead_region, es.fol_region)], dtype=bool)
                tested = ts[[tuple(sorted(k)) in und for k in zip(ts.A, ts.B)]].n.sum() if len(ts) else 0
                if tested: rows.append(dict(rule=rule, scale=sc, mouse=f.name.split("_")[0], state=st, tested=tested, n=int(isd.sum()), w=float(es.w_all.to_numpy()[isd].sum())))
    X = pd.DataFrame(rows).groupby(["rule", "scale", "mouse", "state"]).sum(numeric_only=True).reset_index()
    X["dens"] = 100 * X.n / X.tested; X["wmean"] = X.w / X.n.replace(0, np.nan)
    return X


FO_TH, HO_TH = {"LGd", "VPM", "VPL", "MG", "MGd", "MGv", "MGm"}, {"LP", "PO", "LD", "MD", "AV", "AD", "AM", "PoT", "SGN"}


def thalamus_events():
    """First- and higher-order thalamic and SNr firing (scripts/event_onset_latency.py): per mouse, state and condition (endogenous events, matched
    moments, flash, click, puff), the rate change in the 200 ms before and after onset against -1000 to -500 ms, units pooled per group."""
    d = O / "event_onset_latency"; X = pd.concat([pd.read_parquet(d / "psth.parquet"), pd.read_parquet(d / "psth_stim.parquet")], ignore_index=True)
    X = X[X.region.isin(FO_TH | HO_TH | {"SNr"})].copy(); X["grp"] = np.where(X.region.isin(FO_TH), "first-order", np.where(X.region == "SNr", "SNr", "higher-order"))
    t = np.arange(-1000, 600, 10) + 5; b = (t >= -1000) & (t < -500); rows = []
    for (m, st, c, g_), g in X.groupby(["mouse", "state", "cond", "grp"]):
        if g.n_units.sum() < 3: continue
        w = g.n_units.to_numpy()[:, None]; r = (np.stack(g.rate.to_numpy()) * w).sum(0) / w.sum()
        if r[b].mean() <= 0: continue
        rows.append(dict(mouse=m, state=st, cond=c, grp=g_, pre=100 * (r[(t >= -200) & (t < 0)].mean() / r[b].mean() - 1), post=100 * (r[(t >= 0) & (t < 200)].mean() / r[b].mean() - 1)))
    return pd.DataFrame(rows)


def snr_cortex_coupling(L=200):
    """Mean |weight| of all SNr-cortex unit pairs (both units >= 0.5 Hz in both conditions) at endogenous events and at matched moments, per
    mouse and state (outputs/event_weights/, scripts/persistent_event_edges.py)."""
    rows = []
    for f in sorted((O / "event_weights").glob("*.npz")):
        uf = O / f"event_edges_L{L}" / f"{f.stem}_units.parquet"
        if not uf.exists(): continue
        u = pd.read_parquet(uf); reg = u.region.astype(str).to_numpy(); div = u.division.astype(str).to_numpy(); n = len(u)
        sn, cx = np.flatnonzero(reg == "SNr"), np.flatnonzero(div == "Isocortex")
        if not len(sn) or not len(cx): continue
        z = np.load(f); A, B = np.meshgrid(sn, cx, indexing="ij"); lo, hi = np.minimum(A, B).ravel(), np.maximum(A, B).ravel()
        k = lo * n - lo * (lo + 1) // 2 + (hi - lo - 1)
        for st in STATES:
            key = f"events|{st}|all|L{L}"
            if key not in z.files: continue
            ok = (z[f"events|{st}|all|fr"] >= 0.5) & (z[f"events_ctrl|{st}|all|fr"] >= 0.5); m = ok[lo] & ok[hi]
            if not m.any(): continue
            for cond in ("events", "events_ctrl"):
                w = np.abs(z[f"{cond}|{st}|all|L{L}"][k[m]].astype(np.float64))
                rows.append(dict(mouse=f.stem.split("_")[0], state=st, cond=cond, n=int(np.isfinite(w).sum()), sabs=float(np.nansum(w))))
    D = pd.DataFrame(rows).groupby(["mouse", "state", "cond"]).sum().reset_index(); D["mabs"] = D.sabs / D.n
    return D


def event_ctrl_counts():
    """Connections around persistent endogenous events and matched random moments (scripts/persistent_event_edges.py: 600 ms windows from 200 ms
    before onset, same number of matched moments per state), per mouse x rule x timescale x condition x state x ordered region pair."""
    rows = []
    for rule, sc in (("top1", 100), ("top1", 200), ("jia", 100), ("jia", 200)):
        for f in sorted((O / f"event_edges{'_jia' if rule == 'jia' else ''}_L{sc}").glob("*_edges.parquet")):
            e = pd.read_parquet(f, columns=["cond", "state", "lead_region", "fol_region", "lead_division", "fol_division"])
            if len(e):
                rows.append(e.groupby(["cond", "state", "lead_region", "fol_region", "lead_division", "fol_division"], observed=True).size().rename("n").reset_index()
                            .assign(rule=rule, scale=sc, mouse=f.name.split("_")[0]))
    E = pd.concat(rows, ignore_index=True)
    for c in ("lead_region", "fol_region"): E[c] = E[c].astype(str).replace(ALIAS)
    E["la"] = np.where(E.lead_region.isin(BG_REG), "BG", E.lead_division.astype(str)); E["lb"] = np.where(E.fol_region.isin(BG_REG), "BG", E.fol_division.astype(str))
    return E


EVP = [("MB", "Isocortex", "midbrain → cortex"), ("MB", "TH", "midbrain → thalamus"), ("TH", "Isocortex", "thalamus → cortex"),
       ("Isocortex", "HPF", "cortex → hippocampus"), ("MB", "HPF", "midbrain → hippocampus"), ("TH", "HPF", "thalamus → hippocampus"),
       ("BG", "Isocortex", "basal ganglia → cortex")]


def event_shift(EC):
    """Per mouse: division-level index at endogenous events and at matched moments (mice with >= 5 connections in both)."""
    rows = []
    for (rule, sc, st), x in EC.groupby(["rule", "scale", "state"]):
        for a, b, name in EVP:
            v = {}
            for c in ("events", "events_ctrl"):
                y = x[x.cond == c]; f = y[(y.la == a) & (y.lb == b)].groupby("mouse").n.sum(); bk = y[(y.la == b) & (y.lb == a)].groupby("mouse").n.sum()
                t = pd.concat([f.rename("f"), bk.rename("b")], axis=1).fillna(0); t = t[(t.f + t.b) >= MIN_C]; v[c] = (t.f - t.b) / (t.f + t.b)
            j = pd.concat([v["events"].rename("ev"), v["events_ctrl"].rename("ct")], axis=1).dropna()
            rows += [dict(rule=rule, scale=sc, state=st, pair=name, mouse=m, ev=r.ev, ct=r.ct) for m, r in j.iterrows()]
    return pd.DataFrame(rows)


def cascade(rob):
    """Cortical robust pairs (both regions in Isocortex), wake and NREM, and each area's rank in the order they imply (longest path)."""
    E = pd.concat([d.assign(state=st) for st, d in rob.items() if len(d)])
    E = E[(E.div_l == "Isocortex") & (E.div_f == "Isocortex")]
    nodes = sorted(set(E.leader) | set(E.follower)); rank = {n: 0 for n in nodes}
    for _ in range(len(nodes) + 1):
        changed = False
        for _, r in E.iterrows():
            if rank[r.follower] < rank[r.leader] + 1: rank[r.follower] = rank[r.leader] + 1; changed = True
        if not changed: break
    return E, rank, not changed


def abs_index(M, scale=100, state="W"):
    Mi = M[((M.fw + M.bw) >= MIN_C) & (M.scale == scale) & (M.state == state)].copy(); Mi["a"] = ((Mi.fw - Mi.bw) / (Mi.fw + Mi.bw)).abs()
    return Mi.groupby(["rule", "cond"]).a.median().rename("med").reset_index()


def dsel(DG, pair, sc, st, c="spont", rule="top1"):
    x = DG[(DG.rule == rule) & (DG.scale == sc) & (DG.pair == pair) & (DG.state == st) & (DG.cond == c)]
    return x.iloc[0] if len(x) else None


def marks(ax, x, DG, pair, sc, st, c, col, jit=0.05, dots=True, seed=0):
    """Single mice (top 1 % rule, small dots), median over mice (top 1 %, filled), median under Jia et al.'s rule (open)."""
    r = dsel(DG, pair, sc, st, c, "top1")
    if r is not None:
        pm = np.asarray(r.per_mouse)
        if dots: ax.scatter(x + np.random.default_rng(seed).uniform(-jit, jit, len(pm)), pm, s=3, color=col, alpha=0.35, lw=0, zorder=2)
        ax.scatter([x], [r.med], s=17, color=col, lw=0, zorder=4)
    j = dsel(DG, pair, sc, st, c, "jia")
    if j is not None: ax.scatter([x], [j.med], s=17, facecolor="white", edgecolor=col, lw=0.9, zorder=3)


def idx_axis(ax, lab="direction index", ylab=True):
    clean(ax); ax.axhline(0, color="0.72", lw=0.6, zorder=0); ax.set_ylim(-1.08, 1.08); ax.set_yticks([-1, 0, 1])
    if ylab: ax.set_ylabel(lab, fontsize=6.2, labelpad=1)


def lag_schematic(ax):
    ax.set_xlim(-160, 135); ax.set_ylim(-0.95, 2.55); ax.axis("off")
    for i, (L, W) in enumerate(((25, 13), (100, 50), (200, 100))):
        y = 2 - i
        ax.barh(y, W, left=0, height=0.46, color=RED, alpha=0.85, lw=0); ax.barh(y, -W, left=0, height=0.46, color=BLUE, alpha=0.85, lw=0)
        ax.text(-158, y, f"{L} ms jitter", ha="left", va="center", fontsize=6.4, fontweight="bold", color=INK)
        ax.text(W + 3, y, f"±{W} ms", ha="left", va="center", fontsize=5.8, color="0.4")
    ax.plot([0, 0], [-0.4, 2.4], color=INK, lw=0.6)
    ax.text(7, -0.62, "lags with A first", ha="left", va="center", fontsize=5.9, color=RED)
    ax.text(-7, -0.62, "lags with B first", ha="right", va="center", fontsize=5.9, color=BLUE)


def not_wiring(ax1, ax2):
    ax1.set_xlim(0, 1); ax1.set_ylim(-0.12, 1); ax1.axis("off")
    X, A, Bn = (0.5, 0.82), (0.17, 0.25), (0.83, 0.25)
    for (p, q, lab) in ((X, A, "5 ms"), (X, Bn, "15 ms")):
        ax1.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=1.0, color="0.45", shrinkA=8, shrinkB=8))
        ax1.text((p[0] + q[0]) / 2 + (0.07 if q[0] > p[0] else -0.07), (p[1] + q[1]) / 2 + 0.04, lab, fontsize=5.8, color="0.35", ha="center")
    ax1.add_patch(FancyArrowPatch(A, Bn, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=RED, ls=(0, (2.5, 1.8)), shrinkA=9, shrinkB=9))
    ax1.text(0.5, 0.31, "A first", fontsize=5.8, color=RED, ha="center")
    for p, lab, col in ((X, "X", "0.55"), (A, "A", INK), (Bn, "B", INK)):
        ax1.scatter(*p, s=150, color=col, zorder=3, lw=0); ax1.text(*p, lab, ha="center", va="center", color="white", fontsize=6.2, fontweight="bold", zorder=4)
    ax1.text(0.5, -0.06, "shared input, different delays", ha="center", va="top", fontsize=6.0, color=MUTE)
    t = np.linspace(0, 2.6, 400); ax2.plot(t, np.sin(2 * np.pi * t), color="0.65", lw=0.9)
    for k in range(3):
        for ph, col, y0 in ((0.12, INK, 1.25), (0.27, "0.55", 1.55)):
            tt = k + ph
            if tt < 2.6: ax2.plot([tt, tt], [y0, y0 + 0.25], color=col, lw=1.1)
    ax2.text(2.66, 1.37, "A", fontsize=6.2, color=INK, va="center", fontweight="bold"); ax2.text(2.66, 1.67, "B", fontsize=6.2, color="0.55", va="center", fontweight="bold")
    ax2.set_xlim(-0.05, 2.85); ax2.set_ylim(-1.25, 2.0); ax2.axis("off")
    ax2.text(1.3, -1.32, "shared rhythm, different phases", ha="center", va="top", fontsize=6.0, color=MUTE)


def overview_page(pdf, info, COV):
    fig = page("Synthesis", "What the atlas compares", 1); L = 0.07; W_ = 64
    y = textblock(fig, L, 0.912, [("p", info["intro"])], width=W_ + 2, size=7.8, line=0.0132)
    y = textblock(fig, L, y - 0.004, [("h", "Conditions"),
        ("c", (SPONT, "Spontaneous activity: the stimulus-free stretches of each state, cut into 1 s pseudo-trials.")),
        ("c", (EXO, "Flash, click, puff: the 1 s after each stimulus, each modality on its own.")),
        ("c", (ENDO, "Persistent endogenous events: sustained cortical population activity (≥ 200 ms above a shuffle threshold, away from "
                     "stimuli; in NREM within UP states). Beside stimuli, the 1 s after onset; in headline 4 and on the atlas's event pages, 600 ms windows from "
                     "200 ms before onset. Their windows lie inside the stimulus-free stretches (10–17 % of their time).")),
        ("c", ("#C9A193", "Matched random moments: as many per state as endogenous events, from the same stretches; their control in headline 4 and in the atlas."))],
        width=W_, size=7.3, line=0.0122)
    y = textblock(fig, L, y - 0.002, [("h", "States")], width=W_, size=7.3); xx = L
    for s_ in STATES:
        dot(fig, xx + 0.005, y - 0.0052, SCOL[s_]); fig.text(xx + 0.016, y, SNAME[s_], fontsize=7.3, color=INK, va="top"); xx += 0.016 + 0.006 * len(SNAME[s_]) + 0.018
    y -= 0.0122 + 0.004
    y = textblock(fig, L, y - 0.002, [("h", "Connection rules"),
        ("bb", ("Jia et al.'s rule:", "both units above 2 Hz and |weight| above 0.000001, as in their code.")),
        ("bb", ("Top 1 % rule (ours):", "both units at least 0.5 Hz, and the weight among the strongest 1 % in both halves of the data (odd and "
                "even blocks), with the same sign.")),
        ("p", "Both pick from the same weights; Jia et al.'s rule admits many more connections, most of all in the windows of stimuli and endogenous events.")],
        width=W_, size=7.3, line=0.0122)
    y_end = textblock(fig, L, y - 0.002, [("h", "Direction index"),
        ("p", "For regions A and B in one mouse: (connections with A's unit first − connections with B's unit first) / all, with at least 5. "
              "It runs from −1 to +1; +0.30 means 65 % of connections have A first. The pages give the median over mice and how many mice "
              "share its sign.")], width=W_, size=7.3, line=0.0122)
    # A: coverage
    ax = fig.add_axes([0.665, 0.700, 0.265, 0.190]); rows = [(c, r) for c in CONDS for r in ("top1", "jia")]; cols = [(st, sc) for st in STATES for sc in (25, 100, 200)]
    V = np.full((len(rows), len(cols)), np.nan)
    for i, (c, r) in enumerate(rows):
        for j, (st, sc) in enumerate(cols):
            x = COV[(COV.rule == r) & (COV.cond == c) & (COV.state == st) & (COV.scale == sc)]
            if len(x): V[i, j] = x.mice.iloc[0]
    vmax = np.nanmax(V)
    ax.imshow(np.ma.masked_invalid(V), cmap=LinearSegmentedColormap.from_list("cov", ["#f3f3f3", "#3d4a5c"]), vmin=0, vmax=vmax, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(V[i, j]): ax.text(j, i, f"{int(V[i, j])}", ha="center", va="center", fontsize=5.3, color="white" if V[i, j] > 0.55 * vmax else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{sc}" for _, sc in cols], fontsize=5.4); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{CLONG[c]} · {'top 1 %' if r == 'top1' else 'Jia'}" for c, r in rows], fontsize=5.7)
    for i, (c, r) in enumerate(rows): ax.get_yticklabels()[i].set_color(CCOL[c])
    for j in range(3): ax.text(3 * j + 1, -1.7, SNAME[STATES[j]], ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=SCOL[STATES[j]])
    for j in (2.5, 5.5): ax.axvline(j, color="white", lw=2.0)
    for i in np.arange(1.5, len(rows) - 1, 2): ax.axhline(i, color="white", lw=2.0)
    ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
    fig.text(0.535, 0.912, "A", **PANEL)
    wrapped(fig, 0.555, 0.690, "Mice with ≥ 20 connections between regions in each of the 90 views (columns: jitter window, ms).", 62, size=6.3)
    # B: timescales
    fig.text(0.535, 0.648, "B", **PANEL); fig.text(0.555, 0.660, "Three timescales", fontsize=8.9, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.555, 0.565, 0.375, 0.068]); lag_schematic(ax)
    textblock(fig, 0.555, 0.556, info["timescales"], width=62, size=7.0, line=0.0118, gap=0.0030)
    # page guide
    hy = min(0.352, y_end - 0.014)                                        # page guide and box follow the left column wherever it ends
    fig.text(L, hy, "These pages", fontsize=8.9, fontweight="bold", color=INK, va="top")
    chips = [("S2", "Method", "from spikes to connections"), ("S3", "Sanity checks", "simulation, thalamus"), ("S4", "Spontaneous activity", "both rules, timescales"),
             ("S5", "What holds robustly", "five headlines"), ("S6", "Reading the atlas", "color key, caveats")]
    w = 0.86 / len(chips)
    for i, (n_, t_, s_) in enumerate(chips):
        x0 = L + i * w
        fig.add_artist(FancyBboxPatch((x0 + 0.002, hy - 0.068), w - 0.010, 0.040, boxstyle="round,pad=0.003,rounding_size=0.006", transform=fig.transFigure, fc="white", ec=HAIR, lw=0.6))
        fig.text(x0 + 0.009, hy - 0.034, n_, fontsize=6.6, fontweight="bold", color="0.55", va="top")
        fig.text(x0 + 0.008, hy - 0.047, t_, fontsize=6.0, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.008, hy - 0.059, s_, fontsize=5.1, color=MUTE, va="top")
    # not wiring
    top = hy - 0.090; b0 = 0.045; box(fig, 0.07, b0, 0.86, top - b0)
    fig.text(0.09, top - 0.013, "Firing first is not wiring", fontsize=10, fontweight="bold", color=INK, va="top")
    textblock(fig, 0.09, top - 0.040, [("p", info["wiring"])], width=80, size=7.5, line=0.0128)
    fig.text(0.585, top - 0.013, "C", **PANEL); hs = min(0.150, top - b0 - 0.040)
    not_wiring(fig.add_axes([0.605, b0 + 0.022, 0.150, hs]), fig.add_axes([0.775, b0 + 0.035, 0.145, hs * 0.8]))
    pdf.savefig(fig); plt.close(fig)


def method_page(pdf, info):
    fig = page("Method", "How a connection is made", 2)
    wrapped(fig, 0.07, 0.918, info["method_intro"], 150, size=6.8)
    ys = [0.880 - i * 0.158 for i in range(5)]
    lag = np.arange(-100, 101); rng = np.random.default_rng(3)
    hump = 0.55 * np.exp(-lag ** 2 / (2 * 35 ** 2)); peak = np.where(lag > 0, 0.9 * np.exp(-(lag - 3) ** 2 / (2 * 1.8 ** 2)), 0)
    raw = 1 + hump + peak + rng.normal(0, 0.035, lag.size); jit = 1 + hump; corr = raw - jit
    for i, (head, body) in enumerate(info["method_steps"]):
        y = ys[i]
        fig.text(0.07, y + 0.004, f"{i + 1}", fontsize=17, fontweight="bold", color="0.78", va="top")
        fig.text(0.105, y, head, fontsize=9.2, fontweight="bold", color=INK, va="top")
        for k, ln in enumerate(textwrap.wrap(NB(body), 68)): fig.text(0.105, y - 0.021 - k * 0.0124, ln, fontsize=7.1, color="0.2", va="top")
        if i < 4: fig.add_artist(Line2D([0.07, 0.93], [y - 0.148, y - 0.148], color="0.90", lw=0.6))
    def mini(ax):
        clean(ax); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(labelsize=5.6)
    # 1: spike trains -> cross-correlogram
    y = ys[0]; ax = fig.add_axes([0.56, y - 0.118, 0.17, 0.105]); ax.set_xlim(0, 300); ax.set_ylim(-0.2, 2.6); ax.axis("off")
    ta = np.array([22, 70, 131, 188, 240, 281]); tb = np.r_[ta[[0, 2, 3, 5]] + 3, [48, 104, 160, 222]]
    ax.vlines(ta, 1.6, 2.3, color=RED, lw=1.1); ax.vlines(tb, 0.2, 0.9, color=BLUE, lw=1.1)
    ax.text(-6, 1.95, "A", ha="right", va="center", fontsize=7, color=RED, fontweight="bold"); ax.text(-6, 0.55, "B", ha="right", va="center", fontsize=7, color=BLUE, fontweight="bold")
    for d_ in (-27, 3, 34): ax.annotate("", xy=(131 + d_, 0.95), xytext=(131, 1.55), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.45", mutation_scale=5))
    ax.text(150, 1.25, "lags", fontsize=5.8, color="0.4")
    ax = fig.add_axes([0.765, y - 0.118, 0.165, 0.105]); mini(ax)
    edges = np.arange(-100, 101, 5); cnt = np.array([raw[(lag >= e) & (lag < e + 5)].mean() for e in edges[:-1]])
    ax.bar(edges[:-1] + 2.5, cnt - 0.8, width=4.2, bottom=0.8, color="0.35", lw=0); ax.set_xlim(-100, 100); ax.set_ylim(0.8, None)
    ax.set_xlabel("lag of B after A (ms)", fontsize=5.8, labelpad=1); ax.set_title("cross-correlogram", fontsize=6.4, pad=2)
    # 2: jitter: raw, jittered, corrected
    y = ys[1]
    for k, (yv, col, ttl) in enumerate(((raw, INK, "raw"), (jit, "#D9822B", "after jittering"), (corr, INK, "raw − jittered"))):
        ax = fig.add_axes([0.56 + k * 0.130, y - 0.118, 0.100, 0.095]); mini(ax)
        if k == 2: ax.axhline(0, color="0.8", lw=0.6)
        ax.plot(lag, yv, color=col, lw=0.9); ax.set_xlim(-100, 100); ax.set_title(ttl, fontsize=6.4, pad=2, color=col if k == 1 else INK)
        ax.set_ylim((-0.25, 1.0) if k == 2 else (0.85, 2.05)); ax.set_xticks([-100, 0, 100]); ax.set_xticklabels(["−100", "0", "100"], fontsize=5.4)
        if k == 1: ax.set_xlabel("lag (ms)", fontsize=5.8, labelpad=1)
    # 3: directed weight
    y = ys[2]; ax = fig.add_axes([0.56, y - 0.118, 0.37, 0.100]); clean(ax); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.axhline(0, color="0.8", lw=0.6)
    m = np.abs(lag) <= 60; ax.plot(lag[m], corr[m], color=INK, lw=0.9, zorder=3)
    ax.axvspan(1, 13, color=RED, alpha=0.18, lw=0); ax.axvspan(-13, -1, color=BLUE, alpha=0.18, lw=0); ax.set_xlim(-60, 60); ax.tick_params(labelsize=5.6)
    ax.set_ylim(-0.25, 1.0); ax.set_xlabel("lag (ms)", fontsize=5.8, labelpad=1)
    ax.text(1.5, 1.04, "B after A", color=RED, fontsize=6.2, ha="left", va="bottom", transform=ax.get_xaxis_transform())
    ax.text(-1.5, 1.04, "B before A", color=BLUE, fontsize=6.2, ha="right", va="bottom", transform=ax.get_xaxis_transform())
    ax.text(58, 0.55, "red > blue:\nA fires first", ha="right", va="center", fontsize=6.2, color=RED, linespacing=1.2)
    # 4: connection rules
    y = ys[3]; ax = fig.add_axes([0.56, y - 0.112, 0.165, 0.090]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.annotate("", xy=(0.98, 0.45), xytext=(0.02, 0.45), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.4"))
    ax.plot([0.3, 0.3], [0.32, 0.58], color=INK, lw=1.0); ax.axvspan(0.3, 0.98, ymin=0.38, ymax=0.52, color=RED, alpha=0.15, lw=0)
    ax.text(0.3, 0.68, "0.000001", ha="center", fontsize=5.8); ax.text(0.66, 0.20, "kept, if both units > 2 Hz", ha="center", fontsize=5.8, color=RED)
    ax.text(0.5, 0.98, "Jia et al.'s rule: |weight|", ha="center", va="top", fontsize=6.4, fontweight="bold")
    ax = fig.add_axes([0.755, y - 0.125, 0.175, 0.115]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.99, "top 1 % rule", ha="center", va="top", fontsize=6.4, fontweight="bold")
    for yy, lab in ((0.66, "odd half"), (0.32, "even half")):
        ax.add_patch(plt.Rectangle((0.22, yy), 0.62, 0.11, color="0.86", lw=0)); ax.add_patch(plt.Rectangle((0.84, yy), 0.10, 0.11, color=RED, alpha=0.5, lw=0))
        ax.text(0.20, yy + 0.055, lab, ha="right", va="center", fontsize=5.8)
    ax.text(0.89, 0.80, "top 1 %", ha="center", va="bottom", fontsize=5.4, color=RED)
    ax.plot([0.89, 0.89], [0.71, 0.43], color=RED, lw=0.9, ls=(0, (2, 1.5))); ax.scatter([0.89, 0.89], [0.715, 0.375], s=10, color=RED, lw=0, zorder=3)
    ax.plot([0.88, 0.55], [0.715, 0.375], color="0.5", lw=0.7, ls=(0, (2, 1.5))); ax.scatter([0.88, 0.55], [0.715, 0.375], s=8, color="0.45", lw=0, zorder=3)
    ax.text(0.89, 0.27, "kept", ha="center", va="top", fontsize=5.6, color=RED); ax.text(0.55, 0.27, "dropped", ha="center", va="top", fontsize=5.6, color="0.4")
    ax.text(0.58, 0.02, "pairs ranked by |weight|, same sign in both", ha="center", va="bottom", fontsize=5.2, color=MUTE)
    # 5: from pairs to regions
    y = ys[4]; ax = fig.add_axes([0.56, y - 0.122, 0.37, 0.110]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Ellipse((0.16, 0.55), 0.20, 0.80, fc="#f1f1f1", ec="none")); ax.add_patch(Ellipse((0.62, 0.55), 0.20, 0.80, fc="#f1f1f1", ec="none"))
    ax.text(0.16, 1.0, "region X", ha="center", va="top", fontsize=6.4, fontweight="bold"); ax.text(0.62, 1.0, "region Y", ha="center", va="top", fontsize=6.4, fontweight="bold")
    ux, uy = [(0.13, 0.75), (0.19, 0.55), (0.13, 0.33)], [(0.65, 0.75), (0.59, 0.55), (0.65, 0.33)]
    for (i_, j_, xf) in ((0, 0, True), (1, 1, True), (2, 1, True), (1, 2, False), (0, 2, True)):
        A_, B_ = (ux[i_], uy[j_]) if xf else (uy[j_], ux[i_])
        ax.add_patch(FancyArrowPatch(A_, B_, arrowstyle="-|>", mutation_scale=6, lw=0.9, color=RED if xf else BLUE, shrinkA=4, shrinkB=4))
    for q in ux + uy: ax.scatter(*q, s=14, color="0.3", lw=0, zorder=3)
    ax.text(0.76, 0.62, "X first: 4\nY first: 1", fontsize=6.4, va="center", color=INK, linespacing=1.3)
    ax.text(0.76, 0.28, "index = (4 − 1) / 5 = +0.6", fontsize=6.4, va="center", color=INK)
    notebox(fig, info["method_note"], y0=0.050, size=7.0, line=0.0122)
    pdf.savefig(fig); plt.close(fig)


def notebox(fig, text, width=136, size=7.3, line=0.0128, y0=0.060):
    n = len(textwrap.wrap(text, width)); h = n * line + 0.030
    box(fig, 0.07, y0, 0.86, h); textblock(fig, 0.09, y0 + h - 0.013, [("p", text)], width=width, size=size, line=line)


TSG = {25: "#b9b9b9", 100: "#7a7a7a", 200: "#222222"}                     # jitter window shades on the simulation panels


def sim_schematic(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    t = np.linspace(0.06, 0.94, 200); ax.plot(t, 0.93 + 0.035 * np.sin(2 * np.pi * 2.2 * t), color="0.6", lw=0.9)
    ax.text(0.5, 0.84, "shared slow fluctuation", ha="center", va="top", fontsize=5.8, color=MUTE)
    P = {0: (0.14, 0.58), 1: (0.40, 0.66), 2: (0.70, 0.62), 3: (0.90, 0.46), 4: (0.20, 0.28), 5: (0.48, 0.38), 6: (0.78, 0.20), 7: (0.50, 0.10)}
    for (i, j, ls) in ((0, 1, "-"), (5, 2, "-"), (4, 7, (0, (2.2, 1.6))), (6, 3, (0, (2.2, 1.6)))):
        ax.add_patch(FancyArrowPatch(P[i], P[j], arrowstyle="-|>", mutation_scale=6, lw=1.1, color=RED, ls=ls, shrinkA=5, shrinkB=6))
    for x, y in P.values(): ax.scatter([x], [y], s=34, color="0.35", lw=0, zorder=3)
    ax.plot([0.06, 0.16], [0.0, 0.0], color=RED, lw=1.1); ax.text(0.18, 0.0, "fast, 1–4 ms", fontsize=5.8, va="center", color=INK)
    ax.plot([0.56, 0.66], [0.0, 0.0], color=RED, lw=1.1, ls=(0, (2.2, 1.6))); ax.text(0.68, 0.0, "slow, 20–50 ms", fontsize=5.8, va="center", color=INK)


def section(fig, y, n, title, caption, width=150):
    fig.text(0.07, y, f"{n}", fontsize=10, fontweight="bold", color="0.70", va="top")
    fig.text(0.092, y, title, fontsize=9.4, fontweight="bold", color=INK, va="top")
    wrapped(fig, 0.092, y - 0.019, caption, width, size=6.4)


def sanity_page(pdf, S, PM, SIM, DG, info):
    fig = page("Method", "the methods recover what they should", 3, lead="Sanity checks", lead_col=INK)
    SP, SS = SIM
    # 1: planted connections
    section(fig, 0.915, 1, "Simulation: planted connections are recovered, with their direction", info["sim_caption"], 152)
    sim_schematic(fig.add_axes([0.085, 0.668, 0.185, 0.150]))
    trials = sorted(SP.n_tr.unique())
    for r, (rule, rl) in enumerate((("top1", "top 1 % rule"), ("jia", "Jia et al.'s rule"))):
        for c, (what, ttl) in enumerate((("fast", "fast planted, found (%)"), ("slow", "slow planted, found (%)"), ("false", "unconnected, called (%)"))):
            ax = fig.add_axes([0.385 + c * 0.192, 0.752 - r * 0.098, 0.148, 0.062]); clean(ax)
            for L in LS:
                if what == "false":
                    q = SS[(SS.rule == rule) & (SS.L == L)].assign(v=lambda x: 100 * x.n_false / x.n_unconnected).groupby(["n_tr", "seed"]).v.mean()
                else:
                    q = SP[(SP.rule == rule) & (SP.L == L) & (SP.kind == what)].groupby(["n_tr", "seed"]).correct.mean() * 100
                m = q.groupby("n_tr").mean().reindex(trials)
                ax.plot(trials, m.to_numpy(), color=TSG[L], lw=1.1, marker="o", ms=2.4, zorder=3)
                for n_ in trials:
                    v = q.xs(n_, level="n_tr")
                    ax.scatter([n_] * len(v), v, s=3, color=TSG[L], alpha=0.5, lw=0, zorder=2)
            ax.set_xscale("log"); ax.set_xticks(trials); ax.set_xticklabels([str(t_) for t_ in trials] if r == 1 else [], fontsize=5.4); ax.minorticks_off()
            if what == "false": ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(0, 60); ax.set_yticks([0, 0.1, 1, 10]); ax.set_yticklabels(["0", "0.1", "1", "10"])
            else: ax.set_ylim(-3, 103); ax.set_yticks([0, 50, 100])
            ax.tick_params(labelsize=5.6)
            if r == 0: ax.set_title(ttl, fontsize=6.2, pad=2.5)
            if c == 0: fig.text(0.338, 0.752 - r * 0.098 + 0.031, rl, fontsize=6.2, fontweight="bold", rotation=90, ha="center", va="center")
            if r == 1 and c == 1: ax.set_xlabel("one-second trials", fontsize=6.0, labelpad=1)
    fig.legend(handles=[Line2D([], [], color=TSG[L], marker="o", ms=2.4, lw=1.1, label=f"{L} ms jitter") for L in LS], loc="upper right", ncol=3, fontsize=5.8,
               frameon=False, bbox_to_anchor=(0.935, 0.848), handlelength=1.6, columnspacing=1.0)
    textblock(fig, 0.092, 0.616, [("p", info["sim_result"])], width=150, size=6.9, line=0.0118)
    fig.add_artist(Line2D([0.07, 0.93], [0.556, 0.556], color="0.88", lw=0.6))
    # 2: thalamus and midbrain before cortex
    section(fig, 0.544, 2, "Thalamus and midbrain fire before cortex", info["asc_caption"], 152)
    ax = fig.add_axes([0.115, 0.395, 0.36, 0.092]); idx_axis(ax)
    for g, pair in enumerate((TH_, MB_)):
        for j, st in enumerate(STATES): marks(ax, g * 4 + j, DG, pair, 200, st, "spont", SCOL[st], seed=g * 3 + j)
        ax.text(g * 4 + 1, -0.32, pair, ha="center", va="top", fontsize=6.2, color=INK, transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1, 2, 4, 5, 6]); ax.set_xticklabels(["W", "N", "R"] * 2, fontsize=5.8); ax.set_xlim(-0.6, 6.6)
    for t_, st in zip(ax.get_xticklabels(), list(STATES) * 2): t_.set_color(SCOL[st])
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color="0.3", label="top 1 % rule"), Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec="0.3", label="Jia et al.'s rule"),
                       Line2D([], [], ls="none", marker="o", ms=2.5, color="0.3", alpha=0.45, label="single mice")], fontsize=5.6, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.22), handletextpad=0.2, columnspacing=0.9)
    textblock(fig, 0.54, 0.488, [("p", info["asc_result"])], width=70, size=6.9, line=0.0118)
    fig.add_artist(Line2D([0.07, 0.93], [0.348, 0.348], color="0.88", lw=0.6))
    # 2: visual thalamus
    section(fig, 0.336, 3, "Visual thalamus fires before V1", info["sanity_caption"], 152)
    ax = fig.add_axes([0.085, 0.118, 0.22, 0.150]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    P = {"VISp": (0.80, 0.55), "LGd": (0.20, 0.84), "LP": (0.20, 0.26)}
    for src, lab in (("LGd", "first-order relay"), ("LP", "higher-order nucleus")):
        t = PM["jia"][f"{src} → VISp"]; k, n = int((t.di > 0).sum()), len(t)
        ax.add_patch(FancyArrowPatch(P[src], P["VISp"], arrowstyle="-|>", mutation_scale=10, lw=2.6, color=RED, shrinkA=14, shrinkB=16))
        ax.text(P[src][0], P[src][1] - 0.17, lab, ha="center", va="top", fontsize=5.8, color=MUTE)
        mx, my = (P[src][0] + P["VISp"][0]) / 2, (P[src][1] + P["VISp"][1]) / 2
        ax.text(mx + 0.02, my + (0.11 if src == "LGd" else -0.11), f"{k} of {n} mice", ha="center", va="center", fontsize=6.6, color=RED, fontweight="bold")
    for r_, (x, y) in P.items():
        ax.scatter([x], [y], s=600, color=DIV_COL["Isocortex"] if r_ == "VISp" else DIV_COL["TH"], lw=0, zorder=3)
        ax.text(x, y, r_, ha="center", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=4)
    keys = [("top1", 100), ("top1", 200), ("jia", 100), ("jia", 200)]
    for i, name in enumerate(VIS):
        for j, st in enumerate(STATES):
            ax = fig.add_axes([0.430 + j * 0.170, 0.205 - i * 0.088, 0.140, 0.055]); clean(ax); ax.axhline(50, color="0.7", lw=0.6, zorder=0)
            for k, (rule, sc) in enumerate(keys):
                x = S[(S.rule == rule) & (S.path == name) & (S.cond == "spont") & (S.state == st) & (S.scale == sc)]
                if not len(x): continue
                pm = np.asarray(x.per_mouse.iloc[0]); ax.scatter(k + np.random.default_rng(k).uniform(-0.12, 0.12, len(pm)), pm, s=4, color=SCOL[st], alpha=0.45, lw=0, zorder=2)
                ax.scatter([k], [100 * x.fw.iloc[0]], s=18, facecolor=SCOL[st] if rule == "top1" else "white", edgecolor=SCOL[st], lw=1.0, zorder=3)
                ax.text(k, 108, f"{x.pos.iloc[0]}/{x.mice.iloc[0]}", ha="center", va="bottom", fontsize=4.6, color="0.4")
            ax.set_ylim(0, 125); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.6, 3.6); ax.set_xticks(range(4)); ax.tick_params(labelsize=5.4)
            ax.set_xticklabels(["100", "200", "100", "200"] if i == 1 else [], fontsize=5.2)
            if j == 0: ax.set_ylabel(f"{name.split(' ')[0]}\nfirst (%)", fontsize=5.8, labelpad=1)
            else: ax.set_yticklabels([])
            if i == 0: ax.set_title(SNAME[st], fontsize=7.0, color=SCOL[st], pad=6, fontweight="bold")
            if i == 1:
                ax.text(0.5, -0.52, "top 1 %", ha="center", va="top", fontsize=5.4, color=INK, transform=ax.get_xaxis_transform())
                ax.text(2.5, -0.52, "Jia et al.", ha="center", va="top", fontsize=5.4, color=INK, transform=ax.get_xaxis_transform())
    textblock(fig, 0.092, 0.072, [("p", info["vis_result"])], width=150, size=6.9, line=0.0118)
    pdf.savefig(fig); plt.close(fig)


def net_grid(fig, DG, cells, y0, height, rows, x0=0.17, width=0.76, labels=None):
    """Rows of schematics; rows: list of (label, color, rule, state or None); cells: (condition, state or None) per column."""
    n = len(cells); w = width / n
    for r, (rl, rc, rule, rst) in enumerate(rows):
        yb = y0 - (r + 1) * height
        fig.text(x0 - 0.012, yb + height / 2, rl, fontsize=7.4, fontweight="bold", color=rc, ha="right", va="center")
        for k, (c, st) in enumerate(cells):
            ax = fig.add_axes([x0 + k * w + 0.004, yb, w - 0.008, height * 0.97]); network(ax, DG, c, st if st else rst, rule=rule, scale=200)
            if r == 0 and labels: fig.text(x0 + k * w + w / 2, y0 + 0.004, labels[k][0], ha="center", va="bottom", fontsize=8, fontweight="bold", color=labels[k][1])


def divdots(ax, DG, pair, conds, rule, states=STATES, scale=200, ylab=True):
    idx_axis(ax, ylab=ylab); off = {1: [0], 2: [-0.15, 0.15], 3: [-0.22, 0, 0.22]}[len(states)]
    for j, c in enumerate(conds):
        for o, st in zip(off, states):
            x = dsel(DG, pair, scale, st, c, rule)
            if x is None: continue
            pm = np.asarray(x.per_mouse); ax.scatter(j + o + np.random.default_rng(j * 7 + len(st)).uniform(-0.045, 0.045, len(pm)), pm, s=2.5, color=SCOL[st], alpha=0.35, lw=0)
            ax.scatter([j + o], [x.med], s=15, color=SCOL[st], lw=0, zorder=3)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([CSHORT[c] for c in conds], fontsize=6)
    for t_, c in zip(ax.get_xticklabels(), conds): t_.set_color(CCOL[c])
    if "event" in conds: plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")


NETCAP = ("Division-level order, 200 ms: arrow from the division whose units fire first; width: median direction index over mice; red with label "
          "(index; mice with that sign / mice) when the index is ≥ 0.1 with ≥ 70 % of ≥ 5 mice agreeing; gray otherwise; pairs in fewer than 3 mice "
          "not drawn. CTX cortex, TH thalamus, MB midbrain (without SNr and SNc), HPF hippocampus, BG basal ganglia (CP, GPe, SNr, SNc).")


def spontaneous_page(pdf, DG, P, rob, tested, info):
    fig = page("Spontaneous activity", "the same order under both rules", 4, lead="Spontaneous activity", lead_col=SPONT)
    net_grid(fig, DG, [("spont", s_) for s_ in STATES], 0.880, 0.170, [("top 1 % rule", INK, "top1", None), ("Jia et al.'s rule", INK, "jia", None)],
             labels=[(SNAME[s_], SCOL[s_]) for s_ in STATES])
    fig.text(0.07, 0.888, "A", **PANEL); wrapped(fig, 0.07, 0.532, NETCAP, 152, size=6.5)
    rs = []
    for k, st in enumerate(STATES):
        ax = fig.add_axes([0.10 + k * 0.145, 0.290, 0.120, 0.150])
        r, n = scatter(ax, P, ("top1", 200, "spont", st), ("jia", 200, "spont", st), "top 1 % rule", "Jia et al.'s rule" if k == 0 else "", col=SCOL[st]); rs.append((st, r, n))
        if k: ax.set_yticklabels([])
        ax.set_title(SNAME[st], fontsize=7, color=SCOL[st], pad=2)
    fig.text(0.07, 0.412, "B", **PANEL)
    wrapped(fig, 0.07, 0.262, "Region-pair direction index under the two rules (200 ms; ≥ 20 connections in ≥ 3 mice). Spearman r: " + ", ".join(f"{SNAME[s_]} {r:.2f} ({n} pairs)"
            for s_, r, n in rs) + ". Both rules select from the same weights, so part of this agreement is built in.", 66, size=6.5)
    rt = []
    for k, (a, b, st) in enumerate(((100, 200, "W"), (25, 200, "W"), (25, 200, "N"))):
        ax = fig.add_axes([0.585 + k * 0.122, 0.290, 0.100, 0.150])
        r, n = scatter(ax, P, ("jia", a, "spont", st), ("jia", b, "spont", st), f"{a} ms", f"{b} ms" if k == 0 else "", col=SCOL[st]); rt.append((a, b, st, r, n))
        if k: ax.set_yticklabels([])
        ax.set_title(SNAME[st], fontsize=7, color=SCOL[st], pad=2)
    fig.text(0.555, 0.412, "C", **PANEL)
    wrapped(fig, 0.555, 0.262, "Region-pair direction index at two timescales (Jia et al.'s rule). Spearman r: " + "; ".join(f"{a} vs {b} ms, {SNAME[st]} {r:.2f}" for a, b, st, r, n in rt)
            + ". 100 and 200 ms share spikes and part of their lag window; 25 ms measures a faster order (S1 B).", 58, size=6.5)
    pdf.savefig(fig); plt.close(fig)


def stimuli_page(pdf, DG, Dn, AI, info):
    fig = page("Sensory stimulation", "NREM keeps the spontaneous order; wake departs from it", 5, lead="Sensory stimulation", lead_col=EXO)
    net_grid(fig, DG, [("spont", None), ("flash", None), ("click", None), ("puff", None)], 0.885, 0.118,
             [("Wake", SCOL["W"], "top1", "W"), ("NREM", SCOL["N"], "top1", "N")], labels=[(CNAME[c], CCOL[c]) for c in ("spont", "flash", "click", "puff")])
    fig.text(0.07, 0.892, "A", **PANEL)
    wrapped(fig, 0.07, 0.640, "Division-level order under the top 1 % rule, 200 ms, drawn as on S4; spontaneous activity at left for comparison. Stimulus trials: "
            "the 1 s after onset.", 152, size=6.5)
    pairs = [TH_, MB_, CH_]
    for i, (rule, rl) in enumerate((("top1", "top 1 % rule"), ("jia", "Jia et al.'s rule"))):
        for k, p_ in enumerate(pairs):
            ax = fig.add_axes([0.135 + k * 0.205, 0.455 - i * 0.130, 0.165, 0.082]); divdots(ax, DG, p_, ["spont", "flash", "click", "puff"], rule, ylab=(k == 0))
            if i == 0: ax.set_title(p_, fontsize=7, pad=2)
            if k == 0: fig.text(0.074, 0.455 - i * 0.130 + 0.041, rl, fontsize=7, fontweight="bold", rotation=90, ha="center", va="center")
    fig.text(0.07, 0.578, "B", **PANEL)
    wrapped(fig, 0.135, 0.300, "Division-level direction index, 200 ms: large dots, median over mice; small dots, single mice; wake, NREM and REM side by side.", 100, size=6.5)
    for k, (what, ttl) in enumerate((("dens", "connections / tested pairs (%)"), ("abs", "median |direction index|"))):
        ax = fig.add_axes([0.775, 0.470 - k * 0.150, 0.155, 0.090]); clean(ax)
        for rule, ls, mk in (("jia", "-", "o"), ("top1", "--", "s")):
            if what == "dens": y = [Dn[(Dn.rule == rule) & (Dn.cond == c) & (Dn.state == "W") & (Dn.scale == 100)].dens.median() for c in CONDS]
            else: y = [AI[(AI.rule == rule) & (AI.cond == c)].med.iloc[0] if len(AI[(AI.rule == rule) & (AI.cond == c)]) else np.nan for c in CONDS]
            ax.plot(range(5), y, ls=ls, color="0.35", lw=0.9, zorder=1); ax.scatter(range(5), y, marker=mk, s=14, color=[CCOL[c] for c in CONDS], zorder=2, lw=0)
            ax.text(4.25, y[-1], "Jia" if rule == "jia" else "top 1 %", fontsize=5.6, color="0.35", va="center")
        if what == "dens": ax.set_yscale("log")
        else: ax.set_ylim(0, 0.75)
        ax.set_xticks(range(5)); ax.set_xticklabels([CLONG[c] for c in CONDS] if k == 1 else [], fontsize=5.6, rotation=40, ha="right")
        for t_, c in zip(ax.get_xticklabels(), CONDS): t_.set_color(CCOL[c])
        ax.set_ylabel(ttl, fontsize=5.9); ax.set_xlim(-0.4, 4.9)
    fig.text(0.735, 0.578, "C", **PANEL)
    wrapped(fig, 0.735, 0.255, "Wake, 100 ms, median over mice (top) and over region pairs × mice (bottom), per condition and rule.", 36, size=6.3)
    notebox(fig, info["stimnote"])
    pdf.savefig(fig); plt.close(fig)


def events_page(pdf, ES, info):
    fig = page("Endogenous events", "subcortex fires first, in wake and in REM", 6, lead="Endogenous events", lead_col=ENDO)
    wrapped(fig, 0.07, 0.918, info["ev_caption"], 150, size=6.7)
    panels = [("midbrain → cortex", "top1", 200), ("midbrain → thalamus", "top1", 200), ("midbrain → hippocampus", "jia", 200), ("basal ganglia → cortex", "jia", 200)]
    for i, st in enumerate(("W", "R")):
        for j, (name, rule, sc) in enumerate(panels):
            ax = fig.add_axes([0.15 + j * 0.205, 0.735 - i * 0.150, 0.150, 0.100]); idx_axis(ax, ylab=(j == 0))
            x = ES[(ES.rule == rule) & (ES.scale == sc) & (ES.state == st) & (ES.pair == name)]
            for _, r in x.iterrows(): ax.plot([0, 1], [r.ct, r.ev], color="0.72", lw=0.6, marker="o", ms=2, mfc="0.6", mec="none", zorder=1)
            if len(x):
                ax.scatter([0], [x.ct.median()], s=30, color="0.45", lw=0, zorder=3); ax.scatter([1], [x.ev.median()], s=30, color=ENDO, lw=0, zorder=3)
                up = int((x.ev > x.ct).sum()); ax.text(0.5, 1.12, f"{up} of {len(x)} mice up", ha="center", va="bottom", fontsize=5.8, color=ENDO if up / len(x) >= 0.7 else "0.4")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["matched\nmoments", "endogenous\nevents"] if i == 1 else [], fontsize=5.8); ax.set_xlim(-0.35, 1.35)
            if i == 0: ax.set_title(f"{name}\n{'top 1 % rule' if rule == 'top1' else 'Jia et al.'} · {sc} ms", fontsize=6.6, pad=12, linespacing=1.2)
            if j == 0: fig.text(0.078, 0.735 - i * 0.150 + 0.05, SNAME[st], rotation=90, ha="center", va="center", fontsize=8, fontweight="bold", color=SCOL[st])
    fig.text(0.07, 0.868, "A", **PANEL)
    wrapped(fig, 0.15, 0.548, "Division-level direction index per mouse at matched random moments and at endogenous events (gray lines; mice with ≥ 5 "
            "connections in both), median (large dots); number: mice whose index moves toward the first-named division at endogenous events; rule and "
            "jitter window above each column (basal-ganglia and hippocampal pairs need Jia et al.'s rule for enough mice).", 112, size=6.4)
    # B: shift matrix
    fig.text(0.07, 0.492, "B", **PANEL)
    cols = [(st, rule, sc) for st in STATES for rule, sc in (("top1", 100), ("top1", 200), ("jia", 100), ("jia", 200))]
    ax = fig.add_axes([0.30, 0.245, 0.63, 0.215]); V = np.full((len(EVP), len(cols)), np.nan); T_ = {}
    for i, (_, _, name) in enumerate(EVP):
        for j, (st, rule, sc) in enumerate(cols):
            x = ES[(ES.rule == rule) & (ES.scale == sc) & (ES.state == st) & (ES.pair == name)]
            if len(x) >= 4:
                d = x.ev - x.ct; V[i, j] = d.median(); up = int((d > 0).sum()); T_[(i, j)] = (up, len(x), max(up, len(x) - up) / len(x) >= 0.75)
    ax.imshow(np.ma.masked_invalid(V), cmap=DIRMAP, vmin=-0.5, vmax=0.5, aspect="auto")
    for (i, j), (up, n, strong) in T_.items():
        ax.text(j, i, f"{up}/{n}", ha="center", va="center", fontsize=5.4, color=INK, fontweight="bold" if strong else "normal")
    ax.set_yticks(range(len(EVP))); ax.set_yticklabels([n_ for _, _, n_ in EVP], fontsize=6.4)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{'top 1 %' if r == 'top1' else 'Jia'}\n{sc}" for _, r, sc in cols], fontsize=5.2)
    for j in (3.5, 7.5): ax.axvline(j, color="white", lw=2.5)
    for k, st in enumerate(STATES): ax.text(4 * k + 1.5, -0.9, SNAME[st], ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=SCOL[st])
    ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
    cb = fig.add_axes([0.07, 0.228, 0.16, 0.007]); cb.imshow(np.linspace(-0.5, 0.5, 256)[None], cmap=DIRMAP, aspect="auto"); cb.set_yticks([])
    cb.set_xticks([0, 128, 255]); cb.set_xticklabels(["−0.5", "0", "+0.5"], fontsize=5.4); cb.tick_params(length=0); [s_.set_visible(False) for s_ in cb.spines.values()]
    wrapped(fig, 0.30, 0.200, "Median shift of the direction index from matched moments to endogenous events, per mouse; red: toward the first-named division; "
            "number: mice shifting toward it / mice (bold: ≥ 75 % one way); columns: rule and jitter window (ms).", 112, size=6.3)
    notebox(fig, info["ev_note"], y0=0.060)
    pdf.savefig(fig); plt.close(fig)


def rem_page(pdf, RS, DMo, TR, info):
    fig = page("Wake and REM", "REM shares wake's order", 7, lead="Wake and REM", lead_col=SCOL["R"])
    wrapped(fig, 0.07, 0.918, info["rem_caption"], 150, size=6.7)
    names = {"spont": "spontaneous", "event": "endogenous\nevents", "flash": "flash", "click": "click", "puff": "puff"}
    for k, sc in enumerate((100, 200)):
        ax = fig.add_axes([0.10 + k * 0.43, 0.705, 0.36, 0.150]); clean(ax); ax.axhline(0, color="0.8", lw=0.6)
        for j, c in enumerate(CONDS):
            r = RS[(RS.scale == sc) & (RS.cond == c)]
            if not len(r): continue
            r = r.iloc[0]
            for o, v, lo, hi, col in ((-0.13, r.WR, r.WR_lo, r.WR_hi, SCOL["W"]), (0.13, r.NR, r.NR_lo, r.NR_hi, SCOL["N"])):
                ax.plot([j + o, j + o], [lo, hi], color=col, lw=1.0, alpha=0.6); ax.scatter([j + o], [v], s=22, color=col, lw=0, zorder=3)
            ax.text(j, 0.98, f"{100 * r.frac:.0f} %", ha="center", va="bottom", fontsize=5.6, color="0.35")
        ax.set_xticks(range(5)); ax.set_xticklabels([names[c] for c in CONDS], fontsize=6.0); ax.set_xlim(-0.6, 4.6)
        for t_, c in zip(ax.get_xticklabels(), CONDS): t_.set_color(CCOL[c])
        ax.set_ylim(-0.25, 1.08); ax.set_yticks([0, 0.5, 1]); ax.set_title(f"{sc} ms", fontsize=7.2, pad=10, loc="left", fontweight="bold")
        if k == 0: ax.set_ylabel("similarity to REM\n(Spearman r, region pairs)", fontsize=6.2)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color=SCOL["W"], label="REM vs wake"), Line2D([], [], ls="none", marker="o", ms=4, color=SCOL["N"], label="REM vs NREM")],
               loc="upper right", ncol=2, fontsize=6.2, frameon=False, bbox_to_anchor=(0.935, 0.885))
    fig.text(0.07, 0.868, "A", **PANEL)
    wrapped(fig, 0.10, 0.648, "Spearman r between REM's region-pair direction indices and wake's or NREM's (Jia et al.'s rule; pairs with ≥ 20 connections in ≥ 3 "
            "mice); lines: 95 % range over 200 resamples of mice; number: resamples in which REM is closer to wake than to NREM.", 150, size=6.4)
    # B: per-mouse wake / REM / NREM
    fig.text(0.07, 0.596, "B", **PANEL)
    order = ["W", "R", "N"]
    for i, c in enumerate(("spont", "event")):
        for j, pair in enumerate((TH_, MB_, CH_)):
            ax = fig.add_axes([0.15 + j * 0.27, 0.452 - i * 0.165, 0.20, 0.105]); idx_axis(ax, ylab=(j == 0))
            x = DMo[(DMo.cond == c) & (DMo.pair == pair)].pivot_table(index="mouse", columns="state", values="di")
            for m_, row in x.iterrows():
                v = [row.get(s_, np.nan) for s_ in order]; ax.plot(range(3), v, color="0.75", lw=0.5, zorder=1, marker="o", ms=1.8, mfc="0.6", mec="none")
            for k, s_ in enumerate(order):
                if s_ in x: ax.scatter([k], [x[s_].median()], s=28, color=SCOL[s_], lw=0, zorder=3)
            ax.set_xticks(range(3)); ax.set_xticklabels([SNAME[s_] for s_ in order], fontsize=6.0); ax.set_xlim(-0.4, 2.4)
            for t_, s_ in zip(ax.get_xticklabels(), order): t_.set_color(SCOL[s_])
            if i == 0: ax.set_title(pair, fontsize=7.0, pad=3)
            if j == 0: fig.text(0.075, 0.452 - i * 0.165 + 0.052, CLONG[c], rotation=90, ha="center", va="center", fontsize=7.0, fontweight="bold", color=CCOL[c])
    wrapped(fig, 0.15, 0.255, "Division-level direction index per mouse (gray lines; mice with ≥ 5 connections in a state) and median (large dots), top 1 % rule, "
            "200 ms; wake and REM side by side, NREM at right.", 120, size=6.4)
    notebox(fig, info["rem_note"], y0=0.060)
    pdf.savefig(fig); plt.close(fig)


def hv_marks(ax, x, HV, reg, sc, st, col, seed=0):
    r = HV[(HV.region == reg) & (HV.scale == sc) & (HV.state == st) & (HV.rule == "top1")]
    if len(r):
        pm = np.asarray(r.per_mouse.iloc[0]); ax.scatter(x + np.random.default_rng(seed).uniform(-0.04, 0.04, len(pm)), pm, s=3, color=col, alpha=0.4, lw=0, zorder=2)
        ax.scatter([x], [r.med.iloc[0]], s=16, color=col, lw=0, zorder=4)
    j = HV[(HV.region == reg) & (HV.scale == sc) & (HV.state == st) & (HV.rule == "jia")]
    if len(j): ax.scatter([x], [j.med.iloc[0]], s=16, facecolor="white", edgecolor=col, lw=0.9, zorder=3)


def summary_page(pdf, info, DG, HV, CAS, ES, RS, THE):
    fig = page("What holds robustly", "Five headlines", 5)
    ys = [0.905 - i * 0.168 for i in range(5)]
    for i, (head, body) in enumerate(info["messages"]):
        y = ys[i]
        fig.text(0.07, y + 0.004, f"{i + 1}", fontsize=17, fontweight="bold", color="0.78", va="top")
        hl = textwrap.wrap(head, 52)
        for k, ln in enumerate(hl): fig.text(0.105, y - k * 0.0150, ln, fontsize=8.6, fontweight="bold", color=INK, va="top")
        yb = y - len(hl) * 0.0150 - 0.006
        for k, ln in enumerate(textwrap.wrap(NB(body), 70)): fig.text(0.105, yb - k * 0.0118, ln, fontsize=6.9, color="0.2", va="top")
        if i < 4: fig.add_artist(Line2D([0.07, 0.93], [y - 0.158, y - 0.158], color="0.90", lw=0.6))
    # 1: cortical cascade
    E, rank, dag = CAS; y = ys[0]; ax = fig.add_axes([0.565, y - 0.140, 0.37, 0.135]); ax.axis("off")
    byr = {}
    for n_, r_ in rank.items(): byr.setdefault(r_, []).append(n_)
    R = max(byr); pos = {}
    for k, ns in byr.items():
        ns = sorted(ns)
        for q, n_ in enumerate(ns): pos[n_] = (k, (q - (len(ns) - 1) / 2) * 0.62)
    for _, r in E.iterrows():
        rad = 0.28 if r.state == "W" else -0.28
        ax.add_patch(FancyArrowPatch(pos[r.leader], pos[r.follower], connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=6, lw=1.0,
                                     color=SCOL[r.state], alpha=0.85, shrinkA=6, shrinkB=7, zorder=2))
    for n_, (x, yy) in pos.items():
        ax.scatter([x], [yy], s=40, color=DIV_COL["Isocortex"], lw=0, zorder=3)
        ax.text(x, yy + 0.17, n_, ha="center", va="bottom", fontsize=6.0, color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-0.35, R + 0.35); ax.set_ylim(-1.05, 1.05)
    ax.annotate("", xy=(R + 0.25, -1.0), xytext=(-0.25, -1.0), arrowprops=dict(arrowstyle="-|>", color="0.55", lw=0.7))
    ax.text(R / 2, -0.94, "order implied by the region pairs", ha="center", va="bottom", fontsize=5.6, color=MUTE)
    ax.legend(handles=[Line2D([], [], color=SCOL[s_], lw=1.2, label=SNAME[s_]) for s_ in ("W", "N")], fontsize=5.6, frameon=False, ncol=2,
              loc="upper right", bbox_to_anchor=(1.0, 1.12), handlelength=1.4)
    # 2: hippocampus against cortex across timescales: whole hippocampus and subiculum, hippocampus first positive
    y = ys[1]
    for k, st in enumerate(("W", "N")):
        ax = fig.add_axes([0.590 + k * 0.185, y - 0.120, 0.150, 0.105]); idx_axis(ax, lab="hippocampus first →", ylab=(k == 0))
        for j, sc in enumerate((25, 100, 200)):
            for rule, filled in (("top1", True), ("jia", False)):
                r = dsel(DG, CH_, sc, st, "spont", rule)
                if r is not None:
                    if filled:
                        pm = -np.asarray(r.per_mouse); ax.scatter(j - 0.12 + np.random.default_rng(j).uniform(-0.04, 0.04, len(pm)), pm, s=3, color=SCOL[st], alpha=0.35, lw=0)
                    ax.scatter([j - 0.12], [-r.med], s=16, facecolor=SCOL[st] if filled else "white", edgecolor=SCOL[st], lw=0.9, zorder=3)
                h = HV[(HV.region == "SUB") & (HV.scale == sc) & (HV.state == st) & (HV.rule == rule)]
                if len(h): ax.scatter([j + 0.14], [h.med.iloc[0]], s=20, marker="s", facecolor=DIV_COL["HPF"] if filled else "white", edgecolor=DIV_COL["HPF"], lw=0.9, zorder=3)
        ax.set_xticks(range(3)); ax.set_xticklabels(["25", "100", "200 ms"], fontsize=5.8); ax.set_xlim(-0.5, 2.5)
        ax.set_title(SNAME[st], fontsize=6.6, pad=2, color=SCOL[st], fontweight="bold")
    fig.text(0.590, y + 0.004, "circles: hippocampus; squares: subiculum (filled: top 1 % rule; open: Jia et al.'s rule)", fontsize=5.8, color=MUTE, va="top")
    # 3: after stimuli
    y = ys[2]; ax = fig.add_axes([0.575, y - 0.120, 0.355, 0.105]); idx_axis(ax)
    for j, c in enumerate(("spont", "flash", "click", "puff")):
        for o, st in ((-0.17, "W"), (0.17, "N")): marks(ax, j + o, DG, CH_, 200, st, c, SCOL[st], jit=0.04, seed=j)
    ax.set_xticks(range(4)); ax.set_xticklabels([CNAME[c] for c in ("spont", "flash", "click", "puff")], fontsize=6.0); ax.set_xlim(-0.6, 3.6)
    for t_, c in zip(ax.get_xticklabels(), ("spont", "flash", "click", "puff")): t_.set_color(CCOL[c])
    ax.set_title("cortex → hippocampus, 200 ms: wake (left) and NREM (right)", fontsize=6.3, pad=2)
    # 5: higher-order thalamus after onset per state, and SNr before onset in REM; matched moments vs endogenous events, per mouse
    y = ys[4]
    panels = [("higher-order", st, "post", f"higher-order thal.\n{SNAME[st]}, after") for st in STATES] + [("SNr", "R", "pre", "SNr\nREM, before")]
    for k, (g_, st, w_, ttl) in enumerate(panels):
        ax = fig.add_axes([0.588 + k * 0.088, y - 0.120, 0.070, 0.105]); clean(ax); ax.axhline(0, color="0.8", lw=0.6)
        x = THE[(THE.state == st) & (THE.grp == g_)].pivot_table(index="mouse", columns="cond", values=w_)[["events_ctrl", "events"]].dropna()
        for _, r in x.iterrows(): ax.plot([0, 1], [r.events_ctrl, r.events], color="0.72", lw=0.6, marker="o", ms=1.8, mfc="0.6", mec="none")
        ax.scatter([0], [x.events_ctrl.median()], s=20, color="0.45", lw=0, zorder=3); ax.scatter([1], [x.events.median()], s=20, color=ENDO, lw=0, zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["matched", "endog."], fontsize=5.0); ax.set_xlim(-0.35, 1.35)
        v = x.to_numpy(); ax.set_ylim((-25, 55) if w_ == "post" else (min(v.min(), -5) - 3, max(v.max(), 5) + 3))
        if k == 0: ax.set_ylabel("rate change (%)", fontsize=5.8, labelpad=1)
        elif k < 3: ax.set_yticklabels([])
        ax.tick_params(labelsize=5.2); ax.set_title(ttl, fontsize=5.4, pad=2, color=SCOL[st], linespacing=1.1)
    # 4: REM's similarity to wake and to NREM
    y = ys[3]; ax = fig.add_axes([0.590, y - 0.120, 0.335, 0.105]); clean(ax); ax.axhline(0, color="0.8", lw=0.6)
    pos = [("spont", 100), ("spont", 200), ("event", 100), ("event", 200)]
    for j, (c, sc) in enumerate(pos):
        r = RS[(RS.cond == c) & (RS.scale == sc)].iloc[0]
        for o, v, lo, hi, col in ((-0.12, r.WR, r.WR_lo, r.WR_hi, SCOL["W"]), (0.12, r.NR, r.NR_lo, r.NR_hi, SCOL["N"])):
            ax.plot([j + o, j + o], [lo, hi], color=col, lw=1.0, alpha=0.6); ax.scatter([j + o], [v], s=18, color=col, lw=0, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{CLONG[c]}\n{sc} ms" for c, sc in pos], fontsize=5.6); ax.set_xlim(-0.5, 3.5)
    for t_, (c, sc) in zip(ax.get_xticklabels(), pos): t_.set_color(CCOL[c])
    ax.set_ylim(-0.1, 1.0); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("similarity to REM (r)", fontsize=6.2)
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.5, color=SCOL["W"], label="REM vs wake"), Line2D([], [], ls="none", marker="o", ms=3.5, color=SCOL["N"], label="REM vs NREM")],
              fontsize=5.6, frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.22))
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color="0.3", label="top 1 % rule, median over mice"),
                        Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec="0.3", label="Jia et al.'s rule"),
                        Line2D([], [], ls="none", marker="o", ms=2.5, color="0.3", alpha=0.45, label="single mice")], fontsize=5.8, frameon=False, ncol=3,
               loc="lower right", bbox_to_anchor=(0.935, 0.030), handletextpad=0.2, columnspacing=1.0)
    pdf.savefig(fig); plt.close(fig)


def reading_page(pdf, info, Dn):
    fig = page("Reading the atlas", "How to read the colors, and what to read with care", 6)
    fig.text(0.07, 0.912, "Colors on the atlas pages", fontsize=9.6, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.07, 0.792, 0.36, 0.090]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    splits = np.linspace(0.5, 1.0, 256); cons = 2 * splits - 1; alpha = 0.12 + 0.8 * cons ** 1.5
    from matplotlib.colors import to_rgb
    for col, yy, lab in ((RED, 0.62, "source first"), (BLUE, 0.22, "partner first")):
        g = np.ones((1, 256, 4)); g[..., :3] = to_rgb(col); g[..., 3] = alpha
        ax.imshow(g, extent=(0.0, 0.80, yy, yy + 0.24), aspect="auto", interpolation="bilinear"); ax.text(0.83, yy + 0.12, lab, fontsize=6.8, color=col, va="center")
    for s_ in (0.5, 0.6, 0.75, 0.9, 1.0):
        xx = 0.80 * (s_ - 0.5) / 0.5; ax.plot([xx, xx], [0.14, 0.20], color="0.4", lw=0.6)
        ax.text(xx, 0.10, f"{round(100 * s_)}:{round(100 - 100 * s_)}", fontsize=5.8, color="0.35", ha="center", va="top")
    textblock(fig, 0.47, 0.905, info["colors"], width=72, size=7.2, line=0.0122, gap=0.0030)
    fig.add_artist(Line2D([0.07, 0.93], [0.700, 0.700], color="0.88", lw=0.6))
    textblock(fig, 0.07, 0.682, info["reading"], width=74, size=7.4, line=0.0128)
    ax = fig.add_axes([0.66, 0.430, 0.26, 0.180]); clean(ax)
    for rule, ls in (("jia", "-"), ("top1", "--")):
        for st in STATES:
            y = [Dn[(Dn.rule == rule) & (Dn.cond == "spont") & (Dn.state == st) & (Dn.scale == sc)].dens.median() for sc in (25, 100, 200)]
            ax.plot([0, 1, 2], y, ls=ls, marker="o", ms=3, color=SCOL[st], lw=1.0)
    ax.set_yscale("log"); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["25", "100", "200 ms"], fontsize=6.2); ax.set_ylabel("connections / tested pairs (%)", fontsize=6.4)
    ax.legend(handles=[Line2D([], [], color="0.3", ls="-", label="Jia et al.'s rule"), Line2D([], [], color="0.3", ls="--", label="top 1 % rule")], fontsize=6, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.text(0.62, 0.640, "Connection density, spontaneous", fontsize=7.6, fontweight="bold", va="top")
    wrapped(fig, 0.62, 0.375, "Median over mice; wake, NREM and REM in their colors.", 48, size=6.4)
    pdf.savefig(fig); plt.close(fig)


# ------------------------------------------------------------------ text ------------------------------------------------------------------
def build_text(S, P, rob, tested, DG, Dn, MBR, AI, PM, C, SIM, HV, CAS, RS, TR, ES, M, CD, THE, SNC):
    nm, ns = C.mouse.nunique(), C.session.nunique()
    def dv(p, sc, st, c="spont", rule="top1"):
        x = dsel(DG, p, sc, st, c, rule)
        if x is None: return "–"
        a = x.pos if x.med >= 0 else x.mice - x.pos
        return f"{x.med:+.2f} ({a}/{x.mice})".replace("-", "−")
    def agr(p, sc, st, conds, rule):
        v = [dsel(DG, p, sc, st, c, rule) for c in conds]; v = [x for x in v if x is not None]
        a = [x.pos for x in v]; m = [x.mice for x in v]
        return f"{min(a)}–{max(a)} of {min(m)}–{max(m)}"
    ag = lambda k1, k2: agree(P, k1, k2)[0]
    rng = lambda v: f"{np.nanmin(v):.2f}–{np.nanmax(v):.2f}"
    dens = lambda rule, sc, st, c="spont": Dn[(Dn.rule == rule) & (Dn.cond == c) & (Dn.state == st) & (Dn.scale == sc)].dens.median()
    ai = lambda rule, c: AI[(AI.rule == rule) & (AI.cond == c)].med.iloc[0]
    r_100200 = [ag((r, 100, "spont", st), (r, 200, "spont", st)) for r in ("top1", "jia") for st in ("W", "N")]
    r_25 = [ag((r, 25, "spont", st), (r, b, "spont", st)) for r in ("top1", "jia") for st in ("W", "N") for b in (100, 200)]
    r_nr = [ag((r, sc, "spont", "N"), (r, sc, "spont", "R")) for r in ("top1", "jia") for sc in (100, 200)]
    r_wn = [ag((r, sc, "spont", "W"), (r, sc, "spont", "N")) for r in ("top1", "jia") for sc in (100, 200)]
    r_ev = [ag((r, sc, "spont", "W"), (r, sc, "event", "W")) for r in ("top1", "jia") for sc in (100, 200)]
    stim_d = [dens("jia", 100, "W", c) for c in ("flash", "click", "puff")]
    sd = f"{np.min(stim_d):.0f}–{np.max(stim_d):.0f}"
    ai_j = f"{min(ai('jia', c) for c in ('flash', 'click', 'puff')):.2f}–{max(ai('jia', c) for c in ('flash', 'click', 'puff')):.2f}"
    ai_t = f"{min(ai('top1', c) for c in ('flash', 'click', 'puff')):.2f}–{max(ai('top1', c) for c in ('flash', 'click', 'puff')):.2f}"
    vis = {k: (int((t.di > 0).sum()), len(t), 100 * t.f.sum() / (t.f.sum() + t.b.sum())) for k, t in PM["jia"].items()}
    vis_t = {k: (int((t.di > 0).sum()), len(t)) for k, t in PM["top1"].items()}
    mb_ev = MBR[(MBR.cond == "event") & (MBR.mice >= 4) & (MBR["first"] / MBR.mice >= 2 / 3)]
    mb_list = ", ".join(f"{r.region} ({r['first']}/{r.mice})" for _, r in mb_ev.iterrows())
    intro = (f"The atlas asks, for every pair of simultaneously recorded single units, which one tends to fire first (the directed weight of Jia "
             f"et al. 2022), and sums these pairwise orders into connections between brain regions. It does so in {nm} mice ({ns} sessions) for "
             f"5 conditions × 3 states × 3 timescales × 2 connection rules: 90 views of the same recordings. These pages read across the views: "
             f"which orders hold in most mice, which change with the condition, and how the two rules compare.")
    timescales = [
        ("p", "Spike times are jittered within windows of 25, 100 or 200 ms before each weight is computed. This removes rate changes slower than "
              "the window; the weight then compares lags at which A fires first with lags at which B fires first, out to 13, 50 or 100 ms."),
        ("b", "25 ms, Jia et al.'s setting: order within about 13 ms, the range of synaptic and conduction delays."),
        ("b", "100 and 200 ms, ours: order within 50–100 ms. This can include the order in which units join slower population activity, such "
              "as UP states, theta cycles or endogenous events."),
        ("b", "The two can differ for the same pair of regions (S4 C); each answers its own question."),
    ]
    wiring = ("A unit that fires first is not shown to drive the other. In our simulations, a shared input that reaches two units at different "
              "delays, or a shared rhythm that they follow at different phases, produced the same directed weight with no connection between "
              "them. Every arrow, red line and 'A → B' in the atlas means 'A tends to fire first', at the timescale of its page; whether one "
              "region drives another needs other evidence, such as perturbation or anatomy. What the atlas does give is a timing order, which unit tends "
              "to fire first; in a simulation with planted connections that order came out with the planted direction (S3).")
    SP, SS = SIM
    def sfound(rule, L, n, kind): return 100 * SP[(SP.rule == rule) & (SP.L == L) & (SP.n_tr == n) & (SP.kind == kind)].correct.mean()
    def sfalse(rule, L, n):
        q = SS[(SS.rule == rule) & (SS.L == L) & (SS.n_tr == n)]; return 100 * (q.n_false / q.n_unconnected).mean()
    f_top = SP[(SP.rule == "top1") & SP.found]; dir_top = 100 * f_top.correct.mean()
    f_jf = SP[(SP.rule == "jia") & SP.found & (SP.kind == "fast") & (SP.L == 25)]; dir_jia = 100 * f_jf.correct.mean()
    el = SP[(SP.rule == "jia") & (SP.L == 25) & (SP.n_tr == 2000) & (SP.kind == "fast")]; jia_el = 100 * el[el.eligible].correct.mean()
    fp_top = max(sfalse("top1", L, n) for L in LS for n in (150, 600, 2000))
    n_pl = int(SS.n_planted.iloc[0])
    sim_caption = (f"150 synthetic units with recorded-like firing rates (median 3 Hz) and one shared slow fluctuation, with {n_pl} directed connections planted "
                   f"on 1 % of pairs: half fast (lag 1–4 ms), half slow (lag 20–50 ms), each passing on 1–10 % of the sending unit's spikes. Analyzed with the "
                   f"code used for the recordings, at 2000, 600 and 150 one-second trials (about the stimulus-free data of wake, of REM, and one stimulus "
                   f"condition). Left, middle: planted connections found with the planted direction; right: unconnected pairs called connections; lines: "
                   f"mean of three simulated populations; dots: single populations.")
    sim_result = (f"Every connection the top 1 % rule found was planted, and {dir_top:.0f} % had the planted leader; with 2000 trials it found "
                  f"{sfound('top1', 25, 2000, 'fast'):.0f} % of the fast connections at 25 ms and {sfound('top1', 100, 2000, 'slow'):.0f} % of the slow ones "
                  f"at 100 ms. Slow connections appear only at 100 and 200 ms, whose lag windows reach them. Jia et al.'s rule found {jia_el:.0f} % of the fast "
                  f"connections between units above its 2 Hz floor at 25 ms ({dir_jia:.0f} % with the planted leader); its fixed threshold calls more "
                  f"unconnected pairs as the data shrink ({sfalse('jia', 25, 2000):.2f} % at 2000 trials, {sfalse('jia', 25, 600):.0f} % at 600, "
                  f"{sfalse('jia', 25, 150):.0f} % at 150), against at most {fp_top:.2f} % for the top 1 % rule.")
    sanity_caption = ("LGd relays retinal input to V1, and LP, a higher-order visual nucleus, projects to V1 as well; in both, the thalamic unit is "
                      "expected to fire first. Spontaneous activity, 100 and 200 ms. Filled: top 1 % rule; open: Jia et al.'s rule; small dots: single mice; "
                      "numbers: mice with the thalamic unit first / mice.")
    lg, lp = vis["LGd → VISp"], vis["LP → VISp"]
    fwB = S[S.path.isin(VIS) & (S.cond == "spont") & S.scale.isin([100, 200])].fw * 100; fw_lo, fw_hi = fwB.min(), fwB.max()
    vis_result = (f"The thalamic unit fires first in every mouse recorded in both regions: LGd → VISp in {lg[0]} of {lg[1]} mice and LP → VISp in "
                  f"{lp[0]} of {lp[1]} (wake and NREM pooled per mouse, 200 ms, both rules), {lg[2]:.0f} % and {lp[2]:.0f} % of all connections (Jia "
                  f"et al.'s rule). In every state, at 100 and 200 ms and under both rules, most connections have the thalamic unit first "
                  f"({fw_lo:.0f}–{fw_hi:.0f} %).")
    asc_caption = ("Division-level direction index, spontaneous activity, 200 ms. Thalamic relays and ascending brainstem pathways predict this order; "
                   "cortex also projects back to both, so it is the expected majority order rather than a strict test.")
    asc_result = (f"Thalamus → cortex in every state: {dv(TH_, 200, 'W')} in wake, {dv(TH_, 200, 'N')} in NREM and {dv(TH_, 200, 'R')} in REM "
                  f"(top 1 % rule; index, mice with that sign / mice); {dv(TH_, 200, 'W', rule='jia')}, {dv(TH_, 200, 'N', rule='jia')} and "
                  f"{dv(TH_, 200, 'R', rule='jia')} under Jia et al.'s rule. Midbrain → cortex in wake ({dv(MB_, 200, 'W')}; Jia et al. "
                  f"{dv(MB_, 200, 'W', rule='jia')}) and REM ({dv(MB_, 200, 'R')}; {dv(MB_, 200, 'R', rule='jia')}).")
    E, rank, dag = CAS
    byr = {}
    for n_, r_ in rank.items(): byr.setdefault(r_, []).append(n_)
    order = " → ".join(" and ".join(sorted(byr[k])) if len(byr[k]) < 3 else ", ".join(sorted(byr[k])[:-1]) + " and " + sorted(byr[k])[-1] for k in sorted(byr))
    nW, nN = int((E.state == "W").sum()), int((E.state == "N").sum()); mx = E.loc[E.mice.idxmax()]
    def dsub(reg, sc, st, rule="top1"):
        x = HV[(HV.region == reg) & (HV.scale == sc) & (HV.state == st) & (HV.rule == rule)]
        if not len(x): return "–"
        x = x.iloc[0]; a = x.pos if x.med >= 0 else x.mice - x.pos
        return f"{x.med:+.2f} ({a}/{x.mice})".replace("-", "−")
    def casc(c, st, rule="top1", sc=200):
        Mi = M[(M.rule == rule) & (M.scale == sc) & (M.cond == c) & (M.state == st)]; v = []
        for lead_, fol_ in E[["leader", "follower"]].drop_duplicates().itertuples(index=False):
            A_, B_ = sorted([lead_, fol_]); sg = 1 if lead_ == A_ else -1; q = Mi[(Mi.A == A_) & (Mi.B == B_)]
            if (q.fw + q.bw).sum() >= 10: v.append(sg * (q.fw.sum() - q.bw.sum()) / (q.fw.sum() + q.bw.sum()))
        return np.array(v)
    cs = {(c, st): casc(c, st) for c in CONDS for st in ("W", "N")}
    pct_down = 50 + 50 * np.mean([np.median(cs[("spont", "W")]), np.median(cs[("spont", "N")])])
    def drv(col, rule, st):
        v = CD[(CD.rule == rule) & (CD.state == st)].groupby("scale")[col].median(); return f"{v.min():.1f}–{v.max():.1f} %" if v.max() - v.min() >= 0.05 else f"{v.min():.1f} %"
    def drp(col, rule):
        out = []
        for sc in (100, 200):
            x = CD[(CD.rule == rule) & (CD.scale == sc)].pivot_table(index="mouse", columns="state", values=col); j = x[["N", "W"]].dropna()
            out.append((int((j.N > j.W).sum()), len(j)))
        lo, hi = min(o[0] for o in out), max(o[0] for o in out); n_lo, n_hi = min(o[1] for o in out), max(o[1] for o in out)
        cnt = f"{lo}–{hi}" if lo != hi else f"{lo}"; tot = f"{n_lo}–{n_hi}" if n_lo != n_hi else f"{n_lo}"
        return f"{cnt} of {tot}"
    def cas_st(a, b, rule="jia", sc=100):
        key = {tuple(sorted([l_, f_])): (1 if l_ == sorted([l_, f_])[0] else -1) for l_, f_ in E[["leader", "follower"]].drop_duplicates().itertuples(index=False)}
        x = M[(M.rule == rule) & (M.scale == sc) & (M.cond == "spont")].copy(); x["k"] = list(zip(x.A, x.B)); x = x[x.k.isin(key.keys()) & ((x.fw + x.bw) >= 5)]
        x["di"] = [key[k] * (f - b_) / (f + b_) for k, f, b_ in zip(x.k, x.fw, x.bw)]; pm = x.groupby(["mouse", "state"]).di.mean().unstack()
        j = pm[[a, b]].dropna(); return f"{int((j[a] > j[b]).sum())} of {len(j)}"
    medr = lambda keys: f"{min(np.median(cs[k]) for k in keys):+.2f} to {max(np.median(cs[k]) for k in keys):+.2f}".replace("-", "−")
    npair = len(E[["leader", "follower"]].drop_duplicates()); ev_k = cs[("event", "W")]
    def evstat(name, rule, sc, st="W"):
        x = ES[(ES.rule == rule) & (ES.scale == sc) & (ES.state == st) & (ES.pair == name)]; n = len(x)
        f = lambda v: f"{v.median():+.2f} ({int((v > 0).sum())}/{n})".replace("-", "−")
        return dict(ev=f(x.ev), ct=f(x.ct), up=f"{int((x.ev > x.ct).sum())} of {n}")
    e1, e2, e3 = evstat("midbrain → cortex", "top1", 200), evstat("midbrain → cortex", "jia", 100), evstat("midbrain → thalamus", "top1", 200)
    ev_caption = ("Endogenous events as on the atlas's event pages: 600 ms windows from 200 ms before each onset, against the same number of random "
                  "moments drawn from the same state's stimulus-free stretches (matched moments), with the same rules and jitter windows as elsewhere.")
    r1, r2, r3 = evstat("midbrain → cortex", "top1", 200, "R"), evstat("midbrain → hippocampus", "jia", 200, "R"), evstat("basal ganglia → cortex", "jia", 200, "R")
    ev_note = (f"Compared with matched random moments, endogenous events bring a subcortical lead in both states. Wake: midbrain → cortex "
               f"{e1['ev']} against {e1['ct']}, rising in {e1['up']} mice (top 1 % rule, 200 ms; Jia et al.'s rule, 100 ms: {e2['up']}), and midbrain → "
               f"thalamus rising in {e3['up']}. REM: midbrain → hippocampus rises in {r2['up']} mice and basal ganglia → cortex in {r3['up']} (Jia et al.'s "
               f"rule, 200 ms; few mice have basal-ganglia units), on top of a midbrain lead over cortex that REM shows at all times ({r1['ct']} at "
               f"matched moments, {r1['ev']} at endogenous events). Cortex → hippocampus changes little in either state (B).")
    def rsx(c, col): v = RS[RS.cond == c][col]; return f"{v.min():.2f}–{v.max():.2f}" if v.min() < v.max() - 0.005 else f"{v.min():.2f}"
    def frx(c): v = 100 * RS[RS.cond == c].frac; return f"{v.min():.0f}–{v.max():.0f} %" if v.min() < v.max() - 0.5 else f"{v.min():.0f} %"
    def pair_st(sc, rule, a, b, sign):
        """Mice in which the index (sign +1: cortex first; -1: hippocampus first) is larger in state a than in state b."""
        DMx = division_mouse(C, scale=sc, rule=rule); x = DMx[(DMx.cond == "spont") & (DMx.pair == CH_)].pivot_table(index="mouse", columns="state", values="di")
        j = x[[a, b]].dropna(); d = sign * (j[a] - j[b]); return f"{int((d > 0).sum())} of {len(j)}"
    def hp25(rule):
        x = dsel(DG, CH_, 25, "W", "spont", rule); return f"{int(x.mice - x.pos)} of {int(x.mice)}"
    def th_pre(st, g_):
        e = THE[(THE.state == st) & (THE.grp == g_) & (THE.cond == "events")].set_index("mouse").pre
        c = THE[(THE.state == st) & (THE.grp == g_) & (THE.cond == "events_ctrl")].set_index("mouse").pre; j = pd.concat([e, c], axis=1, keys=["e", "c"]).dropna()
        return f"{int((j.e > j.c).sum())} of {len(j)}"
    th_post = lambda st: THE[(THE.state == st) & (THE.cond == "events")].groupby("grp").post.median().mean()
    def snc(st):
        x = SNC[SNC.state == st].pivot_table(index="mouse", columns="cond", values="mabs")[["events", "events_ctrl"]].dropna()
        return f"{int((x.events > x.events_ctrl).sum())} of {len(x)}"
    def th_up(st):
        x = THE[(THE.state == st) & (THE.grp == "higher-order")].pivot_table(index="mouse", columns="cond", values="post")[["events", "events_ctrl"]].dropna()
        return f"{int((x.events > x.events_ctrl).sum())} of {len(x)}"
    th_med = lambda st, g_, c: THE[(THE.state == st) & (THE.grp == g_) & (THE.cond == c)].post.median()
    def th_vs(st, c):
        e = THE[(THE.state == st) & (THE.grp == "higher-order") & (THE.cond == "events")].set_index("mouse").post
        x = THE[(THE.state == st) & (THE.grp == "higher-order") & (THE.cond == c)].set_index("mouse").post; j = pd.concat([e, x], axis=1, keys=["e", "x"]).dropna()
        return f"{int((j.e > j.x).sum())} of {len(j)}"
    messages = [
        ("In spontaneous activity, cortex fires in one cascade, from frontal to visual areas; NREM amplifies it.",
         f"Every cortical region pair whose direction holds at 100 and 200 ms under both rules ({nW} in wake, {nN} in NREM) fits one order: "
         f"{order}. In both wake and NREM about {pct_down:.0f} % of these pairs' connections point down the cascade, but NREM carries more of it: "
         f"{drv('dens', 'top1', 'W')} of tested pairs are cascade connections in wake against {drv('dens', 'top1', 'N')} in NREM (more in NREM in "
         f"{drp('dens', 'top1')} mice, top 1 % rule; {drp('dens', 'jia')}, Jia et al.'s rule), with larger weights ({drp('wmean', 'top1')} mice)."),
        ("Slow timescale: cortex leads hippocampus, most in NREM. Fast timescale: hippocampus leads cortex, most in wake.",
         f"200 ms: cortex before hippocampus, most in NREM (top 1 % rule {dv(CH_, 200, 'N')}; Jia et al.'s rule {dv(CH_, 200, 'N', rule='jia')}; "
         f"NREM above wake in {pair_st(200, 'top1', 'N', 'W', 1)} and {pair_st(200, 'jia', 'N', 'W', 1)} mice), in every condition. 25 ms: the "
         f"order inverts, hippocampus first, most in wake ({hp25('top1')} mice; Jia et al.'s rule {hp25('jia')}; wake above NREM in "
         f"{pair_st(25, 'top1', 'W', 'N', -1)} and {pair_st(25, 'jia', 'W', 'N', -1)} mice), carried by the subiculum, the output stage "
         f"(wake {dsub('SUB', 25, 'W')}, NREM {dsub('SUB', 25, 'N')})."),
        ("Under sensory stimulation, NREM keeps the spontaneous order; wake departs from it.",
         f"Top 1 % rule, 200 ms: cortex fires before hippocampus after click and puff in NREM ({dv(CH_, 200, 'N', 'click')}, "
         f"{dv(CH_, 200, 'N', 'puff')}) but hippocampus first in wake ({dv(CH_, 200, 'W', 'click')}, {dv(CH_, 200, 'W', 'puff')}), while thalamus "
         f"stays first over cortex in most mice in both states. Jia et al.'s rule shrinks every index in stimulus windows (median |index| {ai_j} "
         f"against {ai('jia', 'spont'):.2f} in spontaneous activity; top 1 % rule {ai_t} against {ai('top1', 'spont'):.2f}; wake, 100 ms)."),
        ("REM's order resembles wake's more than NREM's.",
         f"In spontaneous activity REM's region-pair order correlates with wake's at r {rsx('spont', 'WR')} against NREM's {rsx('spont', 'NR')} (REM "
         f"closer to wake in {frx('spont')} of resamples of mice), and at endogenous events at {rsx('event', 'WR')} against {rsx('event', 'NR')} "
         f"({frx('event')}). Wake and REM share thalamus and midbrain first, without NREM's strong cortex-before-hippocampus lead (Jia et al.'s "
         f"rule)."),
        ("Endogenous events recruit higher-order thalamus in every state; SNr rises ahead of them in wake and REM.",
         f"Firing against the same number of matched random moments. Higher-order thalamus (LP, PO, LD, MD, anterior nuclei), 200 ms after onset: "
         f"wake {th_med('W', 'higher-order', 'events'):+.0f} % (above matched in {th_up('W')} mice), NREM {th_med('N', 'higher-order', 'events'):+.0f} % "
         f"({th_up('N')}), REM {th_med('R', 'higher-order', 'events'):+.0f} % ({th_up('R')}); in wake it already rises before onset ({th_pre('W', 'higher-order')}). "
         f"SNr rises in the 200 ms before onset in wake ({th_pre('W', 'SNr')} mice) and REM ({th_pre('R', 'SNr')}), and in REM responds to endogenous "
         f"events ({th_med('R', 'SNr', 'events'):+.0f} %) more than to any stimulus (flash {th_med('R', 'SNr', 'flash'):+.0f} %, click "
         f"{th_med('R', 'SNr', 'click'):+.0f} %, puff {th_med('R', 'SNr', 'puff'):+.0f} %). In the correlograms, SNr's coupling with cortex strengthens at "
         f"endogenous events in every state ({snc('W')} mice in wake, {snc('N')} in NREM, {snc('R')} in REM; all unit pairs, 200 ms)."),
    ]
    stimnote = (f"Under the top 1 % rule, stimuli leave the NREM order in place: thalamus before cortex "
                f"({dv(TH_, 200, 'N', 'flash')}, {dv(TH_, 200, 'N', 'click')}, {dv(TH_, 200, 'N', 'puff')}) and cortex before hippocampus "
                f"({dv(CH_, 200, 'N', 'flash')}, {dv(CH_, 200, 'N', 'click')}, {dv(CH_, 200, 'N', 'puff')}) after flash, click and puff. In wake, "
                f"cortex → hippocampus turns hippocampus-first after click and puff ({dv(CH_, 200, 'W', 'click')}, {dv(CH_, 200, 'W', 'puff')}). "
                f"Under Jia et al.'s rule every index shrinks toward zero after stimuli, while the NREM signs persist in most mice (cortex → "
                f"hippocampus {agr(CH_, 200, 'N', ['flash', 'click', 'puff'], 'jia')} mice); its fixed threshold admits {sd} % of tested pairs in "
                f"stimulus windows against {dens('jia', 100, 'W'):.1f} % in spontaneous activity (C).")
    evnote = (f"Endogenous events follow the spontaneous order (region pairs r {rng(r_ev)}, wake), partly because their windows lie inside the spontaneous "
              f"stretches. In wake the midbrain fires before cortex at endogenous events ({dv(MB_, 200, 'W', 'event')}) at least as consistently as in "
              f"spontaneous activity ({dv(MB_, 200, 'W')}), and more than after stimuli; region by region: {mb_list} (C). In NREM, cortex fires "
              f"before hippocampus at endogenous events ({dv(CH_, 200, 'N', 'event')}; Jia et al.'s rule {dv(CH_, 200, 'N', 'event', rule='jia')}).")
    colors = [
        ("p", "Ring curves and seed-map lines take their color from all connections between the source and that partner region in that state, "
              "pooled over every mouse."),
        ("b", "Hue: the majority direction (red, the source fires first; blue, the partner fires first)."),
        ("b", "Strength: how lopsided the pooled split is, |first − second| / all. Full color: nearly all connections point one way; faint: "
              "close to 50:50, or fewer than 4 connections."),
        ("b", "Curve width: the number of connections."),
        ("b", "The number of mice is not shown: a strong curve can come from one mouse with many connections. These pages give the per-mouse counts."),
        ("b", "Top 1 % atlas: per session the strongest n connections of each state, n = that session's smallest state's count, so each state "
              "has the same number. Jia et al.'s atlas keeps every connection."),
    ]
    reading = [
        ("h", "Read with care"),
        ("b", "Firing first is not wiring: in simulations, a shared input reaching two units at different delays, or a shared rhythm followed at "
              "different phases, gives the same signature with no connection between them."),
        ("b", f"Connection density depends on the amount of data, in opposite ways for the two rules: at 25 ms, Jia et al.'s rule passes "
              f"{dens('jia', 25, 'R'):.1f} % of tested pairs in REM against {dens('jia', 25, 'W'):.1f} % in wake, the top 1 % rule "
              f"{dens('top1', 25, 'R'):.2f} % against {dens('top1', 25, 'W'):.2f} %. Compare directions rather than densities, and conditions "
              f"under the top 1 % rule."),
        ("b", f"REM holds about a sixth of the stimulus-free data; its order agrees least with the other states (NREM–REM r {rng(r_nr)}; "
              f"wake–NREM {rng(r_wn)})."),
        ("b", f"Timescales: 100 and 200 ms agree (r {rng(r_100200)}) partly by construction, as they share spikes and part of their lag window; "
              f"25 ms gives a different order (r {rng(r_25)})."),
        ("b", "Endogenous events and spontaneous activity share data: their windows are 10–17 % of the stimulus-free time."),
        ("b", "Pooled shares can rest on one or two mice with many connections; use the per-mouse counts given with each number."),
        ("h", "What to trust"),
        ("p", "Orders that hold in most mice under both rules (S4 A, S5); region pairs in at least four mice whose direction holds at 100 and "
              "200 ms under both rules (S5, headline 1); comparisons between conditions under the top 1 % rule (S5)."),
    ]
    def rs(c, col): v = RS[RS.cond == c][col]; return f"{v.min():.2f}–{v.max():.2f}" if v.min() < v.max() - 0.005 else f"{v.min():.2f}"
    def frac(c): v = 100 * RS[RS.cond == c].frac; return f"{v.min():.0f}–{v.max():.0f} %" if v.min() < v.max() - 0.5 else f"{v.min():.0f} %"
    tr = TR.groupby(["cond", "state"]).n_blocks.median()
    stimR = 4 * np.median([tr[(c, "R")] for c in ("flash", "click", "puff")]); stimW = [4 * tr[(c, "W")] for c in ("flash", "click", "puff")]
    rem_caption = ("Is REM's order closer to wake's or to NREM's? In spontaneous activity, after stimuli and at endogenous events, REM's region-pair "
                   "direction indices are compared with each other state's (A), and the division-level order is followed mouse by mouse (B).")
    rem_note = (f"In spontaneous activity REM's order is closer to wake's than to NREM's (r {rs('spont', 'WR')} against {rs('spont', 'NR')}; REM closer to "
                f"wake in {frac('spont')} of resamples), and so it is at endogenous events (r {rs('event', 'WR')} against {rs('event', 'NR')}; {frac('event')}). "
                f"Mouse by mouse, wake and REM share the division-level order: thalamus first ({dv(TH_, 200, 'W')} in wake, {dv(TH_, 200, 'R')} in REM), "
                f"midbrain first ({dv(MB_, 200, 'W')}, {dv(MB_, 200, 'R')}), and cortex before hippocampus well short of NREM's lead "
                f"({dv(CH_, 200, 'W')}, {dv(CH_, 200, 'R')}; NREM {dv(CH_, 200, 'N')}). After stimuli REM holds about {stimR:.0f} trials per session "
                f"(wake {min(stimW):.0f}–{max(stimW):.0f}), and neither similarity is clearly larger.")
    method_intro = ("The atlas follows Jia et al. (2022) for every pair of simultaneously recorded units, in every state, condition and timescale. "
                    "The sketches are schematic.")
    method_steps = [
        ("Count who fires after whom",
         "For a pair of units A and B, the cross-correlogram counts, for every spike of A, the spikes of B at each time lag before and after "
         "it, in 1 ms bins and 1 s trials, normalized by both units' firing rates."),
        ("Remove what the whole brain shares: jitter",
         "Units rise and fall together with slow population activity (UP states, arousal, stimuli), which adds a broad hump with no order. "
         "Moving each spike at random within a window of 25, 100 or 200 ms keeps those slow co-fluctuations but scrambles finer timing; "
         "subtracting the jittered correlogram leaves only timing finer than the window."),
        ("Read the direction: the directed weight",
         "Mean of the corrected correlogram just after zero (B after A) minus its mean just before (B before A): over 13 ms at the 25 ms "
         "timescale, 50 and 100 ms at 100 and 200 ms. A positive weight means A tends to fire first."),
        ("Keep the reliable pairs: connection rules",
         "Jia et al.'s rule keeps every pair of units above 2 Hz with a weight above 0.000001. The top 1 % rule keeps the pairs among the "
         "strongest 1 % in both halves of the data with the same sign. A simulation with planted connections tests both (S3)."),
        ("From pairs to regions",
         "Per mouse, connections with region X's unit first are set against those with region Y's first: (X first − Y first) / all, from −1 "
         "to +1. The pages give the median over mice and how many mice share its sign; the atlas pages draw every connection."),
    ]
    method_note = ("A positive weight says which unit fires first, not that it drives the other (S1). The code is ours (Python 3, all unit pairs at "
                   "once); the estimator is Jia et al.'s and reproduces their released weights (r = 0.991). Added here: the 100 and 200 ms timescales, "
                   "the top 1 % rule and the region-level index.")
    return dict(intro=intro, timescales=timescales, wiring=wiring, sanity_caption=sanity_caption, messages=messages, sim_caption=sim_caption,
                method_intro=method_intro, method_steps=method_steps, method_note=method_note,
                ev_caption=ev_caption, ev_note=ev_note,
                rem_caption=rem_caption, rem_note=rem_note,
                sim_result=sim_result, vis_result=vis_result, asc_caption=asc_caption, asc_result=asc_result,
                stimnote=stimnote, evnote=evnote, colors=colors, reading=reading)


def main():
    import sys
    TAB.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
    if "--reuse" in sys.argv and (TAB / "counts.parquet").exists() and (TAB / "tested.parquet").exists():
        C, T = pd.read_parquet(TAB / "counts.parquet"), pd.read_parquet(TAB / "tested.parquet")
    else:
        C, T = counts(); C.to_parquet(TAB / "counts.parquet", index=False); T.to_parquet(TAB / "tested.parquet", index=False)
    DIVOF = {**C.drop_duplicates("lead_region").set_index("lead_region").lead_division.astype(str).to_dict(), **C.drop_duplicates("fol_region").set_index("fol_region").fol_division.astype(str).to_dict()}
    S = sanity(C); S.drop(columns="per_mouse").to_csv(TAB / "sanity.csv", index=False)
    M = pair_table(C); P = pooled_di(M)
    rob, tested = robust(M, DIVOF); pd.concat([d.assign(state=s_) for s_, d in rob.items() if len(d)]).to_csv(TAB / "robust_pairs.csv", index=False)
    DG = division_table(C); DG.drop(columns="per_mouse").to_csv(TAB / "divisions.csv", index=False)
    Dn = density(C, T); Dn.to_csv(TAB / "density.csv", index=False)
    COV = coverage(C); COV.to_csv(TAB / "coverage.csv", index=False)
    MBR = mb_regions(C); MBR.drop(columns="per_mouse").to_csv(TAB / "midbrain_vs_cortex.csv", index=False)
    AI = abs_index(M); AI.to_csv(TAB / "abs_index.csv", index=False)
    PM = {r: per_mouse_paths(C, rule=r) for r in ("top1", "jia")}
    SIM = (pd.read_parquet(O / "planted_sim" / "pairs.parquet"), pd.read_parquet(O / "planted_sim" / "summary.parquet"))
    HV = hpc_vs_ctx(C); HV.drop(columns="per_mouse").to_csv(TAB / "hippocampus_vs_cortex.csv", index=False)
    CAS = cascade(rob)
    THE = thalamus_events(); THE.to_csv(TAB / "thalamus_endogenous_events.csv", index=False)
    fs = TAB / "snr_cortex_coupling.csv"
    SNC = pd.read_csv(fs) if ("--reuse" in sys.argv and fs.exists()) else snr_cortex_coupling()
    SNC.to_csv(fs, index=False)
    fd = TAB / "cascade_drive.csv"
    CD = pd.read_csv(fd) if ("--reuse" in sys.argv and fd.exists()) else cascade_drive(CAS)
    CD.to_csv(fd, index=False)
    fe = TAB / "event_ctrl_counts.parquet"
    EC = pd.read_parquet(fe) if ("--reuse" in sys.argv and fe.exists()) else event_ctrl_counts()
    EC.to_parquet(fe, index=False); ES = event_shift(EC); ES.to_csv(TAB / "event_vs_matched.csv", index=False)
    fr = TAB / "rem_similarity.csv"
    RS = pd.read_csv(fr) if ("--reuse" in sys.argv and fr.exists()) else rem_similarity(M)
    RS.to_csv(fr, index=False); DMo = division_mouse(C)
    TR = []
    for f in sorted((O / "slow_edges").glob("*_counts.parquet")):
        x = pd.read_parquet(f); x = x[~x.matched.astype(bool)] if "matched" in x else x; TR.append(x)
    TR = pd.concat(TR); TR["cond"] = TR.cond.replace({"free": "spont"})
    info = build_text(S, P, rob, tested, DG, Dn, MBR, AI, PM, C, SIM, HV, CAS, RS, TR, ES, M, CD, THE, SNC)
    with PdfPages(PDF) as pdf:
        overview_page(pdf, info, COV); method_page(pdf, info); sanity_page(pdf, S, PM, SIM, DG, info); spontaneous_page(pdf, DG, P, rob, tested, info)
        summary_page(pdf, info, DG, HV, CAS, ES, RS, THE); reading_page(pdf, info, Dn)
    print(f"{PDF}: 6 pages; tables in {TAB}")


if __name__ == "__main__":
    main()
