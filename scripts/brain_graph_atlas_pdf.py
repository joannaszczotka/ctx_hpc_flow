"""The brain-wide graph atlas as one PDF: a title page that explains the figure, a contents page, then every timescale x condition x
division, two source regions per page (`scripts/brain_graph_atlas.py`: each source as a row of 3D seed maps over a row of circles, one
column per state).

Order: spontaneous, flash, click, puff at 200 ms jitter, then at 25 ms; then endogenous events, their matched random moments, persistent
endogenous events and theirs at 200 ms, then at 25 ms; within each, cortex, thalamus, hippocampus, midbrain. --part base / events draws
one part (pages numbered as in the whole), --front the cover, explanation and contents; pdfunite joins them. Sources: regions of the division with >= MIN_EDGES
connections to other regions in every state (recorded in >= MIN_MICE mice), at most MAX_SEEDS per division, most mice first.
Output (git-ignored): outputs/brain_graph_atlas/brain_graph_atlas.pdf
Run: NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_atlaspdf -B scripts/brain_graph_atlas_pdf.py
"""
import argparse, re, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brain_graph_atlas as BG                                            # noqa: E402

OUT = BG.OUT / "brain_graph_atlas" / "brain_graph_atlas.pdf"
MIN_MICE, MIN_EDGES, MAX_SEEDS, PER_PAGE, DPI = 1, 10, 20, 2, 220
PAGE = (8.5, 11.0)
KINDS = [("slow", "events_slow", "200 ms jitter"), ("mid", "events_mid", "100 ms jitter"), ("fast", "events_fast", "25 ms jitter")]
RULE = "top1"
CONDS = [("base", "free", "Spontaneous"), ("base", "flash", "Flash"), ("base", "click", "Click"), ("base", "puff", "Puff"),
         ("ev", "events", "Endogenous events"), ("ev", "events_ctrl", "Random moments matched to the endogenous events"),
         ("ev", "events_persist", "Persistent endogenous events"), ("ev", "events_persist_ctrl", "Random moments matched to the persistent events")]
DIVS = [("Isocortex", "Cortex"), ("TH", "Thalamus"), ("HPF", "Hippocampus"), ("MB", "Midbrain")]
SUB = "Who drives whom across the mouse brain in wake, NREM and REM sleep"
TAG = "Directed spike-timing connections between simultaneously recorded single units  ·  all mice in one Allen atlas space"
BODY = [
    ("h", "How to read a page"),
    ("p", "Each page shows two source regions. Each source gets a row of three brains (wake, NREM, REM), with a circle diagram under "
          "each brain."),
    ("p", "In the brains, black dots are the source region's units, inside its darker surface; grey dots are all other units. The "
          "translucent brain is seen from the midline, anterior to the right. Each line is one connection between the source and another unit."),
    ("b", "**Red:** the source fires first, so it drives that unit."),
    ("b", "**Blue:** the other unit fires first, so it drives the source."),
    ("b", "**Colour strength:** how consistently the source and that partner region point one way in that state. A faint line means "
          "the direction is balanced."),
    ("p", "In the circles, the regions connected to the source sit on a ring, grouped by division (arc colour) and ordered front to "
          "back. Each region gets one curve in its dominant direction, with the same red/blue and strength rule; curve width is the "
          "number of connections."),
    ("h", "Connections"),
    ("p", "CONNECTIONS"),
    ("h", "Sources"),
    ("p", f"Every region with at least {MIN_EDGES} connections to other regions in every state, up to {MAX_SEEDS} per division, "
          "ordered by number of mice. Positions within a region are schematic (random points inside the Allen region); region names "
          "follow the Allen atlas."),
    ("h", "Three timescales"),
    ("p", "Jitter correction removes any co-modulation slower than the jitter window and keeps only finer spike timing."),
    ("b", "**200 ms jitter:** removes slow shared rate changes and state-level fluctuations; keeps lead–lag up to ±100 ms. Our "
          "extension, for the slower interactions between distant regions."),
    ("b", "**100 ms jitter:** removes co-modulation slower than about 100 ms; keeps lead–lag up to ±50 ms. The middle rung between the "
          "two."),
    ("b", "**25 ms jitter:** also removes slow oscillations, up/down transitions and theta-scale co-modulation; keeps timing within "
          "±13 ms. This is Jia et al.'s original setting. It targets fast, near-monosynaptic interactions between nearby units. Our "
          "probes span distant regions, where interactions can take longer than this window, so it may miss them; we include it "
          "mainly to replicate Jia."),
    ("h", "Conditions"),
    ("b", "**Spontaneous:** the stimulus-free periods of each state."),
    ("b", "**Flash, Click, Puff:** the 1 s after each stimulus, each modality separately."),
    ("b", "**Endogenous events:** co-activation peaks of a cortical population (all units of one area on one probe) above chance, "
          "taken only from stimulus-free periods; ±200 ms around each peak."),
    ("b", "**Persistent events:** the endogenous events whose population pattern lasts longer than the median event of their "
          "population and state (cosine retention 100–300 ms after the peak)."),
    ("b", "**Matched random moments:** the same number of moments from the same stimulus-free periods; the baseline for each event set."),
]
INK, MUTE, HAIR = "#1a1a1a", "0.42", "0.78"
CONN = {"top1": "For every pair of units we compute the directed, jitter-corrected cross-correlogram of Jia et al. (2022) and its "
                "directed weight. The connection rule is ours: in each session and state, all pairs are ranked by the size of the weight, "
                "and a pair counts as a connection when it is in the top 1 % both in the odd and in the even half of the recording, "
                "pointing the same way. Each session contributes the same number of connections to wake, NREM and REM (its smallest "
                "state count).",
        "jia": "For every pair of units we compute the directed, jitter-corrected cross-correlogram of Jia et al. (2022) and its "
               "directed weight. A pair counts as a connection by Jia et al.'s rule: both units fire above 2 Hz and the weight exceeds "
               "1e-6 in either direction, on all the data of each state. Every connection is drawn."}


class Flow:
    """Two-column rich text (**bold** runs, bullets with a hanging indent, heads) measured with the figure's renderer."""

    def __init__(self, fig, cols, y_top, y_bot, size=8.3, lead=1.38):
        self.f, self.cols, self.ci, self.y, self.yt, self.yb, self.size = fig, cols, 0, y_top, y_top, y_bot, size
        self.r = fig.canvas.get_renderer(); self.W = fig.bbox.width; self.lh = size * lead / 72 / fig.get_figheight(); self._m = {}

    def w(self, txt, bold, size=None):
        key = (txt, bold, size or self.size)
        if key not in self._m:
            t = self.f.text(0, 0, txt, fontsize=key[2], fontweight="bold" if bold else "normal")
            self._m[key] = t.get_window_extent(self.r).width / self.W; t.remove()
        return self._m[key]

    def need(self, lines):
        if self.y - lines * self.lh < self.yb and self.ci + 1 < len(self.cols):
            self.ci += 1; self.y = self.yt

    def wrap(self, s, indent=0.0):
        words = [(w, i % 2 == 1) for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", s)) for w in seg.split()]
        cw = self.cols[self.ci][1]; sp = self.w("a a", False) - self.w("aa", False); line, lw, lines = [], 0.0, []
        for wd, bd in words:
            ww = self.w(wd, bd)
            if line and lw + sp + ww > cw - indent:
                lines.append(line); line, lw = [], 0.0
            lw += (sp if line else 0) + ww; line.append((wd, bd))
        return lines + ([line] if line else [])

    def height(self, kind, s):
        if kind == "h":
            return 2.0 * self.lh
        return (len(self.wrap(s, 0.02 if kind == "b" else 0.0)) + (0.25 if kind == "b" else 0.4)) * self.lh

    def text(self, s, indent=0.0):
        for ln in self.wrap(s, indent):
            x0, cw = self.cols[self.ci]; x = x0 + indent; runs = []
            for wd, bd in ln:
                if runs and runs[-1][1] == bd:
                    runs[-1][0].append(wd)
                else:
                    runs.append(([wd], bd))
            for k, (ws, bd) in enumerate(runs):
                t = " ".join(ws) + (" " if k < len(runs) - 1 else "")
                self.f.text(x, self.y, t, fontsize=self.size, fontweight="bold" if bd else "normal", color=INK, va="top")
                x += self.w(t, bd)
            self.y -= self.lh

    def block(self, kind, s):
        if kind == "h":
            self.y -= 0.55 * self.lh if self.y < self.yt else 0; x0, _ = self.cols[self.ci]
            self.f.text(x0, self.y, s, fontsize=self.size + 1.6, fontweight="bold", color=INK, va="top"); self.y -= 1.45 * self.lh
        elif kind == "b":
            x0, _ = self.cols[self.ci]
            self.f.text(x0 + 0.004, self.y, "•", fontsize=self.size, color=MUTE, va="top"); self.text(s, indent=0.02); self.y -= 0.25 * self.lh
        else:
            self.text(s); self.y -= 0.4 * self.lh

    def run(self, blocks):
        """Sections (a head and its blocks) stay in one column."""
        secs = []
        for kind, s in blocks:
            if kind == "h" or not secs:
                secs.append([])
            secs[-1].append((kind, s))
        for sec in secs:
            if self.y - sum(self.height(k, s) for k, s in sec) < self.yb and self.y < self.yt and self.ci + 1 < len(self.cols):
                self.ci += 1; self.y = self.yt
            for k, s in sec:
                self.block(k, s)


def _key(fig):
    """The visual key of the title page: direction, consistency, circle diagram."""
    for x, lab in ((0.08, "Direction"), (0.395, "Consistency"), (0.70, "Circle diagram")):
        fig.text(x, 0.808, lab, fontsize=9.6, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.08, 0.655, 0.27, 0.13]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    S, P1, P2 = (0.1, 0.5), (0.5, 0.86), (0.5, 0.14)
    ax.plot(*zip(S, P1), color=BG.RED, lw=1.8, solid_capstyle="round"); ax.plot(*zip(S, P2), color=BG.BLUE, lw=1.8, solid_capstyle="round")
    ax.scatter(*zip(P1, P2), s=34, color="#9a9a9a", lw=0, zorder=3); ax.scatter(*S, s=60, color="#111111", lw=0, zorder=4)
    ax.text(S[0], S[1] - 0.17, "source", fontsize=7.4, color=MUTE, ha="center", va="top")
    for (x, y), a_, b_ in ((P1, "source fires first", "the source drives this unit"), (P2, "partner fires first", "this unit drives the source")):
        ax.text(x + 0.06, y + 0.05, a_, fontsize=8.2, color=INK, va="center"); ax.text(x + 0.06, y - 0.1, b_, fontsize=7.4, color=MUTE, va="center")
    ax = fig.add_axes([0.395, 0.665, 0.24, 0.115]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    c = np.linspace(0, 1, 256)
    for col, y in ((BG.RED, 0.66), (BG.BLUE, 0.3)):
        g = np.zeros((1, 256, 4)); g[..., :3] = to_rgb(col); g[..., 3] = 0.06 + 0.9 * c ** 1.5
        ax.imshow(g, extent=(0.02, 0.98, y, y + 0.17), aspect="auto", interpolation="bilinear")
    ax.text(0.02, 0.17, "balanced", fontsize=7.4, color=MUTE, va="top"); ax.text(0.98, 0.17, "one direction", fontsize=7.4, color=MUTE, va="top", ha="right")
    ax.text(0.5, 0.17, "per partner region and state", fontsize=7.4, color=MUTE, va="top", ha="center", alpha=0)
    ax = fig.add_axes([0.70, 0.645, 0.23, 0.15]); ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=0.5, color="0.85"))
    arcs = [("Isocortex", 95, 205), ("HPF", 212, 262), ("TH", 269, 329), ("MB", 336, 386), (None, 393, 448)]
    for d, a0, a1 in arcs:
        col = BG.DIV_COL.get(d, "#c8c8c8"); ax.add_patch(Arc((0, 0), 2.2, 2.2, theta1=a0, theta2=a1, lw=2.4, color=col))
        am = np.radians((a0 + a1) / 2); lab = BG.DIV_LAB.get(d, "other")
        ax.text(1.24 * np.cos(am), 1.24 * np.sin(am), lab, fontsize=7.2, color=col if d else MUTE, ha="left" if np.cos(am) > 0.1 else ("right" if np.cos(am) < -0.1 else "center"),
                va="center", fontweight="bold" if d else "normal")
    src = np.array([np.cos(np.radians(118)), np.sin(np.radians(118))])
    for ang, col, alpha, lw in ((300, BG.RED, 0.95, 3.0), (237, BG.BLUE, 0.9, 1.6), (10, BG.RED, 0.3, 1.0), (180, BG.BLUE, 0.25, 0.8)):
        p1 = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); ctrl = (src + p1) * 0.18
        t = np.linspace(0, 1, 40)[:, None]; pts = (1 - t) ** 2 * src + 2 * (1 - t) * t * ctrl + t ** 2 * p1
        ax.plot(pts[:, 0], pts[:, 1], color=col, alpha=alpha, lw=lw, solid_capstyle="round"); ax.scatter(*p1, s=10, color=col, lw=0, zorder=3)
    ax.scatter(*src, s=30, color="#111111", lw=0, zorder=4)


def cover_page(pdf):
    """All mice in one atlas space, one brain per state: every connection of the spontaneous 200 ms set, red at the unit that fires
    first and blue at the one that fires second, grey where its region pair has no clear direction in that state (less than 60:40 one
    way, or fewer than MIN_CONS connections); each unit coloured by its connections under the same rule (driver red, driven blue),
    sized by their number. Beside each brain, one session's cortex x (thalamus, hippocampus) unit-pair matrix (red = the cortical unit
    fires first)."""
    BU, PA, _ = BG.units(); shl = np.load(BG.OUT / "brain_graph" / "shell.npy"); SH = np.c_[shl[:, 0], shl[:, 2], -shl[:, 1]]
    E = BG.edge_set("slow" + ("_jia" if RULE == "jia" else ""), "free"); GREY = np.array(to_rgb("#bdbdbd")); CM = LinearSegmentedColormap.from_list("rb", [BG.BLUE, "#bdbdbd", BG.RED])
    LO, HI = SH.min(0) - 0.1, SH.max(0) + 0.1; S, XC = 4.5, 0.385
    PM = dict(np.load(sorted((BG.OUT / "pair_matrix_example").glob("*_L200.npz"))[0]))
    CMX = LinearSegmentedColormap.from_list("lead", ["#2166ac", "#92c5de", "#ffffff", "#f4a582", "#b2182b"])
    DIVC = {"TH": "#7A5BA6", "HPF": "#3E8E7E", "CTX": "#4d5257"}
    def cols(st):
        sd, td = PM[f"{st}_src_div"].astype(str), PM[f"{st}_tgt_div"].astype(str)
        return np.flatnonzero(sd == "Isocortex"), [np.flatnonzero(td == d) for d in ("TH", "HPF")]
    VM = float(np.percentile(np.concatenate([np.abs(PM[f"{st}_M"][np.ix_(cols(st)[0], np.concatenate(cols(st)[1]))]).ravel() for st in BG.STATES]), 95))
    fig = plt.figure(figsize=PAGE)
    fig.add_artist(Line2D([0.08, 0.135], [0.955, 0.955], color=BG.RED, lw=4, solid_capstyle="butt"))
    fig.add_artist(Line2D([0.135, 0.19], [0.955, 0.955], color=BG.BLUE, lw=4, solid_capstyle="butt"))
    fig.text(0.077, 0.94, "Brain-wide graph atlas", fontsize=40, fontweight="bold", color=INK, va="top")
    fig.text(0.08, 0.875, SUB, fontsize=15.5, color="0.32", va="top")
    if RULE == "jia":
        fig.text(0.92, 0.955, "Jia et al.'s connection rule", fontsize=10, color=MUTE, ha="right", va="center")
    nU, nM = int(np.isfinite(PA).all(1).sum()), BU.session.str.split("_").str[0].nunique()
    fig.text(0.08, 0.842, f"A survey of {nU:,} single units across the brains of {nM} mice", fontsize=10.5, color=MUTE, va="top")
    X0, X1, GAP, MH = 0.655, 0.93, 0.008, 0.115
    nt = np.array([len(c) for c in cols("N")[1]]); fr = nt / nt.sum()
    fig.text(X1, 0.149, "one mouse", fontsize=9, color=MUTE, va="top", ha="right", style="italic")
    for r_, (st, yc) in enumerate(zip(BG.STATES, (0.715, 0.46, 0.205))):
        ax = fig.add_axes([XC - S / 17, yc - S / 22, S / 8.5, S / 11], projection="3d"); ax.set_proj_type("persp", focal_length=0.6)
        ax.computed_zorder = False; ax.set_facecolor("none"); ax.patch.set_alpha(0)
        ax.set_xlim(LO[0], HI[0]); ax.set_ylim(LO[1], HI[1]); ax.set_zlim(LO[2], HI[2])
        ax.set_box_aspect(tuple(HI - LO), zoom=1.02); ax.view_init(elev=14.0, azim=-66.0); ax.set_axis_off()
        ax.scatter(SH[:, 0], SH[:, 1], SH[:, 2], s=0.7, color="0.6", alpha=0.45, lw=0, depthshade=False, rasterized=True)
        k = E[E.state == st].reset_index(drop=True); a, b = PA[k.a.to_numpy()], PA[k.b.to_numpy()]; m = (a + b) / 2
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        lo_, hi_ = np.minimum(k.ar, k.br), np.maximum(k.ar, k.br); pr = lo_ + "|" + hi_
        g = pd.DataFrame(dict(p=pr, f=(k.ar == lo_).to_numpy())).groupby("p").f.agg(["sum", "size"])
        clear = pr.map(((2 * g["sum"] - g["size"]).abs() / g["size"]).where(g["size"] >= BG.MIN_CONS, 0.0)).to_numpy() >= 0.2   # >= 60:40 one way
        cr = np.where(clear[:, None], np.array(to_rgb(BG.RED)), GREY); cb = np.where(clear[:, None], np.array(to_rgb(BG.BLUE)), GREY)
        seg = np.concatenate([np.stack([a[ok], m[ok]], 1), np.stack([m[ok], b[ok]], 1)]); col = np.concatenate([cr[ok], cb[ok]])
        o = np.random.default_rng(0).permutation(len(seg))
        ax.add_collection3d(Line3DCollection(seg[o], colors=col[o], linewidths=0.3, alpha=0.07, rasterized=True))
        n = len(PA); w8 = clear.astype(float); deg = np.bincount(k.a, minlength=n) + np.bincount(k.b, minlength=n); v = deg > 0
        di = np.where(v, (np.bincount(k.a, weights=w8, minlength=n) - np.bincount(k.b, weights=w8, minlength=n)) / np.maximum(deg, 1), np.nan)
        o = np.argsort(deg[v]); P = PA[v][o]
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=1.2 + 14 * np.sqrt(deg[v][o] / deg.max()), c=di[v][o], cmap=CM, vmin=-1, vmax=1, lw=0, depthshade=False, rasterized=True)
        fig.text(0.06, yc + 0.01, BG.SNAME[st], color=BG.SCOL[st], fontsize=19, fontweight="bold", va="center")
        M = PM[f"{st}_M"]; r, cj = cols(st); y0 = yc - MH / 2 + 0.01; x = X0
        fig.add_artist(Rectangle((X0 - 0.009, y0), 0.004, MH, transform=fig.transFigure, color=DIVC["CTX"], lw=0))
        fig.text(X0 - 0.016, y0 + MH / 2, "cortex", rotation=90, ha="right", va="center", fontsize=7.6, color=DIVC["CTX"], fontweight="bold")
        for kk, (d, c) in enumerate(zip(("TH", "HPF"), cj)):
            wd = (X1 - X0 - GAP) * fr[kk]; axm = fig.add_axes([x, y0, wd, MH])
            axm.imshow(M[np.ix_(r, c)], aspect="auto", cmap=CMX, vmin=-VM, vmax=VM, interpolation="nearest", rasterized=True); axm.axis("off")
            fig.add_artist(Rectangle((x, y0 + MH + 0.007), wd, 0.006, transform=fig.transFigure, color=DIVC[d], lw=0))
            fig.text(x + wd / 2, y0 + MH + 0.017, {"TH": "thalamus", "HPF": "hippocampus"}[d], ha="center", va="bottom", fontsize=7.6, color=DIVC[d], fontweight="bold")
            x += wd + GAP
    ax = fig.add_axes([0.655, 0.112, 0.2, 0.009]); ax.imshow(np.linspace(-1, 1, 256)[None], cmap=CM, aspect="auto"); ax.axis("off")
    fig.text(0.655, 0.105, "driven", fontsize=7.6, color=MUTE, va="top"); fig.text(0.855, 0.105, "driver", fontsize=7.6, color=MUTE, va="top", ha="right")
    fig.text(0.755, 0.105, "balanced", fontsize=7.6, color=MUTE, va="top", ha="center")
    pdf.savefig(fig, dpi=300); plt.close(fig)


def title_page(pdf):
    fig = plt.figure(figsize=PAGE)
    fig.add_artist(Line2D([0.08, 0.125], [0.952, 0.952], color=BG.RED, lw=3.2, solid_capstyle="butt"))
    fig.add_artist(Line2D([0.125, 0.17], [0.952, 0.952], color=BG.BLUE, lw=3.2, solid_capstyle="butt"))
    fig.text(0.078, 0.938, "Brain-wide graph atlas", fontsize=32, fontweight="bold", color=INK, va="top")
    fig.text(0.08, 0.884, SUB, fontsize=15, color="0.3", va="top")
    fig.text(0.08, 0.853, TAG, fontsize=8.6, color=MUTE, va="top")
    fig.add_artist(Line2D([0.08, 0.92], [0.831, 0.831], color=HAIR, lw=0.6))
    _key(fig)
    fig.add_artist(Line2D([0.08, 0.92], [0.632, 0.632], color=HAIR, lw=0.6))
    F = Flow(fig, [(0.08, 0.40), (0.52, 0.40)], 0.61, 0.05)
    F.run([(k, CONN[RULE] if t == "CONNECTIONS" else t) for k, t in BODY])
    footer(fig, 2); pdf.savefig(fig); plt.close(fig)


def contents_page(pdf, toc):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.08, 0.95, "Contents", fontsize=24, fontweight="bold", color=INK, va="top")
    fig.text(0.08, 0.908, "Page of each section's first source, and its number of sources", fontsize=9, color=MUTE, va="top")
    cx = [0.46, 0.575, 0.69, 0.805]; y = 0.86; rh = 0.0235
    for kname in [k for _, _, k in KINDS]:
        rows = [(s, p) for s, p in toc if s["kname"] == kname]
        if not rows:
            continue
        fig.text(0.08, y, kname, fontsize=13, fontweight="bold", color=INK, va="top")
        for (div, dname), x in zip(DIVS, cx):
            fig.text(x, y - 0.003, dname, fontsize=8.4, fontweight="bold", color=BG.DIV_COL.get(div, INK), va="top")
        y -= 0.026; fig.add_artist(Line2D([0.08, 0.92], [y, y], color="0.3", lw=0.7)); y -= 0.008
        conds = list(dict.fromkeys(s["cname"] for s, _ in rows))
        for i, cname in enumerate(conds):
            if i == 4:
                y -= 0.008
            fig.text(0.08, y - 0.004, cname, fontsize=8.8, color=INK, va="top")
            for (div, dname), x in zip(DIVS, cx):
                hit = [(s, p) for s, p in rows if s["cname"] == cname and s["dname"] == dname]
                if hit and hit[0][1]:
                    s, p = hit[0]
                    fig.text(x, y - 0.004, str(p), fontsize=8.8, fontweight="bold", color=INK, va="top")
                    fig.text(x + 0.037, y - 0.0055, f"{len(s['S'])} sources", fontsize=7, color=MUTE, va="top")
                else:
                    fig.text(x, y - 0.004, "–", fontsize=8.8, color="0.7", va="top")
            y -= rh; fig.add_artist(Line2D([0.08, 0.92], [y + 0.004, y + 0.004], color="0.9", lw=0.4))
        y -= 0.04
    footer(fig, 3); pdf.savefig(fig); plt.close(fig)


LIMITS = [
    ("h", "Timing, not causal drive"),
    ("p", "A connection says that one unit's spikes tend to be followed, within the window, by an excess of the other unit's spikes, more "
          "than they are preceded by them: an asymmetry in co-firing. \"Red, the source fires first\" means exactly that. It does not show "
          "that one neuron drives the other: a common input reaching the two units at different delays produces the same pattern, and "
          "nothing here was manipulated."),
    ("h", "Peaks and troughs"),
    ("p", "The directed weight compares spikes after with spikes before. It is positive both when the other unit fires more just after "
          "the source (a peak) and when it is silent just before the source fires (a trough), which can reflect suppression in the other "
          "direction. PEAKS"),
    ("h", "What each timescale can see"),
    ("p", "Jitter correction keeps only timing finer than the jitter window, and the weight sums lags up to half of it. Delays inside that "
          "range are read correctly; delays just beyond it appear as a weak lead in the opposite direction (18–40 ms at 25 ms jitter, "
          "60–120 ms at 100 ms jitter). The 25 ms pages therefore show only the fastest interactions; the 200 ms pages include slow "
          "co-modulation such as UP-state onsets in NREM and theta-paced timing in REM."),
    ("h", "The connection rule"),
    ("p", "RULE"),
    ("h", "Amount of data"),
    ("p", "DATA"),
    ("h", "Averages over everything in a state"),
    ("p", "Spontaneous connections use every stimulus-free second of a state, without selecting any particular events. Whatever happens in "
          "those seconds, such as UP-state onsets in NREM, theta in REM, ripples and co-activation events, is averaged together, so a "
          "connection describes the state's average timing order, not the timing at any specific kind of event."),
    ("h", "Sampling"),
    ("p", "Only regions reached by the probes appear, and some, such as entorhinal cortex, were not sampled. Regions with few units or "
          "mice give unstable pictures. Unit positions within a region are schematic (random points inside the Allen region), and all "
          "mice are pooled in one atlas space."),
    ("h", "Descriptive, not tested"),
    ("p", "The pages carry no statistics. A pattern seen in the atlas becomes a result only after a per-mouse test."),
]
LIMITS_TXT = {
    "top1": {"PEAKS": "In the spontaneous 200 ms set most connections are peak-driven (87–88 % in wake and NREM; 67 % in REM, where theta "
                      "rhythm adds troughs). Connections of SNr in NREM are mostly trough-driven and read better as suppression.",
             "RULE": "A pair counts as a connection when, within a session and state, it is among the strongest 1 % of pairs in both halves "
                     "of that state's recording (alternate windows), pointing the same way. This rule is ours, not Jia et al.'s (a companion "
                     "atlas uses their fixed weight threshold). The number of connections reflects how reproducible the ranking is, not how "
                     "much coupling there is, and each session contributes the same number to every state (its smallest state's count), so "
                     "absolute counts are not comparable across states, only their directions.",
             "DATA": "Spontaneous activity has many trials and its connections are reliable: an estimated 0.2–5 % false connections at 100 "
                     "and 200 ms (pairs in the top 1 % of both halves with opposite signs). Stimulus conditions and REM-locked event sets "
                     "have few trials, and many of their connections are noise; those pages are shown for completeness."},
    "jia": {"PEAKS": "Checked on the companion 1 % atlas (spontaneous, 200 ms), most connections are peak-driven (87–88 % in wake and NREM; "
                     "67 % in REM, where theta rhythm adds troughs). Connections of SNr in NREM are mostly trough-driven and read better as "
                     "suppression.",
            "RULE": "A pair counts as a connection by Jia et al.'s rule: both units fire above 2 Hz and the weight exceeds 1e-6 in either "
                    "direction, on all the data of each state. A fixed threshold does not take noise into account: with less data, more "
                    "pairs pass by chance. The number of connections therefore depends on the amount of data and is not comparable across "
                    "states; every connection is drawn.",
            "DATA": "Spontaneous activity has many trials; at 100 and 200 ms REM passes the threshold at about the same rate as NREM. With "
                    "fewer trials (25 ms in REM, the stimulus conditions, the event sets) many of the pairs that pass are noise; those pages "
                    "are shown for completeness."},
}


def limitations_page(pdf, page):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.08, 0.95, "Limitations", fontsize=24, fontweight="bold", color=INK, va="top")
    F = Flow(fig, [(0.08, 0.40), (0.52, 0.40)], 0.89, 0.05)
    blocks = []
    for k, t in LIMITS:
        for key, val in LIMITS_TXT[RULE].items():
            t = t.replace(key, val)
        blocks.append((k, t))
    secs = []
    for k, t in blocks:
        if k == "h" or not secs: secs.append([])
        secs[-1].append((k, t))
    hs = [sum(F.height(k, t) for k, t in sec) for sec in secs]; half = sum(hs) / 2; acc = 0.0
    for sec, h in zip(secs, hs):                                           # balance the two columns
        if F.ci == 0 and acc > 0 and acc + h / 2 > half:
            F.ci, F.y = 1, F.yt
        for k, t in sec:
            F.block(k, t)
        acc += h
    footer(fig, page); pdf.savefig(fig); plt.close(fig)


def footer(fig, page):
    fig.text(0.07, 0.018, "Brain-wide graph atlas", fontsize=7, color="0.55")
    fig.text(0.93, 0.018, str(page), fontsize=7.5, color="0.35", ha="right")


def plan(which=("base", "ev")):
    """Sections and their sources, before drawing, so the contents page can give page numbers. Spontaneous and stimulus sections first
    (both timescales), then the event sections (both timescales)."""
    secs = []
    for typ_ in ("base", "ev"):
        for base, ev, kname in KINDS:
            for typ, cond, cname in CONDS:
                if typ != typ_:
                    continue
                kind = (base if typ == "base" else ev) + ("_jia" if RULE == "jia" else "")
                E = None
                if typ in which:
                    try:
                        E = BG.edge_set(kind, cond)
                    except Exception:
                        E = None
                for div, dname in DIVS:
                    S = BG.seeds(E, div, min_mice=MIN_MICE, min_edges=MIN_EDGES)[:MAX_SEEDS] if E is not None and len(E) else []
                    secs.append(dict(kname=kname, cname=cname, dname=dname, kind=kind, cond=cond, typ=typ, E=E, S=S))
    return secs


def header(fig, s, part, parts, page):
    dcol = BG.DIV_COL.get({d: k for k, d in DIVS}[s["dname"]], INK)
    fig.text(0.07, 0.978, f"{s['kname']}  ·  {s['cname']}", fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.93, 0.977, s["dname"], fontsize=11.5, fontweight="bold", color=dcol, va="top", ha="right")
    E = s["E"]; n = E.groupby("state").size().reindex(BG.STATES).fillna(0).astype(int)
    sub = (f"sources {part * PER_PAGE + 1}–{min((part + 1) * PER_PAGE, len(s['S']))} of {len(s['S'])}    ·    {E.session.nunique()} sessions, "
           f"{E.mouse.nunique()} mice    ·    connections between regions:  " + ",  ".join(f"{BG.SNAME[k]} {v:,}" for k, v in n.items()))
    fig.text(0.07, 0.954, sub, fontsize=7.6, color=MUTE, va="top")
    fig.add_artist(Line2D([0.07, 0.93], [0.938, 0.938], color=HAIR, lw=0.6))
    footer(fig, page)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--front", action="store_true", help="cover, explanation and contents pages only")
    ap.add_argument("--part", default="all", choices=["all", "base", "events"], help="atlas pages of one part only (no front pages)")
    ap.add_argument("--rule", default="top1", choices=["top1", "jia"])
    ap.add_argument("--limits", type=int, default=0, help="only the limitations page, numbered as given"); a = ap.parse_args()
    global RULE; RULE = a.rule
    out = Path(a.out) if a.out != str(OUT) or RULE == "top1" else OUT.with_name("brain_graph_atlas_jia.pdf")
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "custom"})
    if a.limits:
        out.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(out) as pdf:
            limitations_page(pdf, a.limits)
        print(f"{out}: limitations page {a.limits}"); return
    which = {"all": ("base", "ev"), "base": ("base",), "events": ("base", "ev")}[a.part]
    secs = [s for s in plan(which) if a.only.lower() in f"{s['kname']} {s['cname']} {s['dname']}".lower()]
    page = 4; toc = []
    for s in secs:
        s["pages"] = (len(s["S"]) + PER_PAGE - 1) // PER_PAGE; s["first"] = page; toc.append((s, page if s["pages"] else None)); page += s["pages"]
    draw = [s for s in secs if a.part == "all" or s["typ"] == {"base": "base", "events": "ev"}[a.part]]
    out.parent.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = 0
    with PdfPages(out) as pdf:
        if a.part == "all" or a.front:
            cover_page(pdf); title_page(pdf); contents_page(pdf, toc)
        if a.front:
            return
        for s in draw:
            for part in range(s["pages"]):
                page = s["first"] + part
                fig = plt.figure(figsize=PAGE)
                header(fig, s, part, s["pages"], page)
                BG.draw_sources(fig, s["E"], s["S"][part * PER_PAGE:(part + 1) * PER_PAGE], 0.902, 0.045)
                pdf.savefig(fig, dpi=DPI); plt.close(fig); n += 1
                print(f"page {page}: {s['kname']} / {s['cname']} / {s['dname']} ({time.time() - t0:.0f}s)", flush=True)
        if a.part == "all":
            limitations_page(pdf, max([s["first"] + s["pages"] for s in secs if s["pages"]] + [4])); n += 1
    print(f"{out}: {n} pages")


if __name__ == "__main__":
    main()
