"""Drawing helpers for the brain-wide graph of neurons: seed maps on a 3D brain and on a circle of regions.

Edges are the reproducible directed connections of `scripts/fast_edges.py` (25 ms jitter, outputs/fast_edges/) or of the same producer
at 200 ms (outputs/slow_edges/): a unit pair is a connection when it is among the strongest 1 % (|weight|) in both the odd and the even
blocks of a condition with the same sign; the unit that fires first leads. Units sit at random points inside their own Allen regions in
one atlas space (`scripts/brain_graph_positions.py`). Per session, the strongest n connections of each state are kept, n = that session's
smallest state's count (sessions with connections in all three states), so every state has the same number from the same sessions.

A seed map takes one source region and draws every connection between it and a unit of another region: red where the source fires first
(it drives that unit), blue where the other unit fires first (it drives the source); intensity = the directional consistency, in that
state, of the source with that unit's region (|source first - other first| / all, pooled over mice; regions with < MIN_CONS connections
count as balanced). The circle shows the same per target region: regions on a ring grouped by division (front to back within a division),
one curve per target region in its dominant direction, width proportional to its connections with the source, the same intensity rule.
Region names follow Allen: the histology spellings of the subiculum are merged into SUB, the collicular layers into SCm (motor-related:
intermediate and deep layers) and SCs (sensory-related: superficial layers).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ATLAS = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
STATES = ["W", "N", "R"]; SNAME = {"W": "Wake", "N": "NREM", "R": "REM"}; SCOL = {"W": "#2f3337", "N": "#3B82F6", "R": "#E04B59"}
RED, BLUE = "#b2182b", "#2166ac"
DIVS_OK = ("Isocortex", "TH", "HPF", "MB", "STR", "P", "PAL", "HY", "CB", "OLF", "CTXsp", "MY")
RING_DIVS = ["Isocortex", "OLF", "CTXsp", "HPF", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB"]
DIV_COL = {"Isocortex": "#4d5257", "HPF": "#2E9C8A", "TH": "#7A5BA6", "MB": "#D9822B"}
DIV_LAB = {"Isocortex": "cortex", "HPF": "hippocampus", "TH": "thalamus", "MB": "midbrain", "STR": "striatum", "P": "pons", "PAL": "pallidum",
           "HY": "hypothalamus", "CB": "cerebellum", "OLF": "olfactory", "CTXsp": "cortical subplate", "MY": "medulla"}
GENERIC = {"TH", "MB", "HPF", "root", "FC", "Isocortex", "STR", "P", "CB", "HY", "PAL"}
ALIAS = {"Subi": "SUB", "Subic": "SUB", "Subicular": "SUB", "SCig": "SCm", "SCiw": "SCm", "SCdg": "SCm", "SCdw": "SCm",
         "SCzo": "SCs", "SCsg": "SCs", "SCop": "SCs"}   # histology spellings of the subiculum -> SUB; collicular layers -> Allen's SCm / SCs
MIN_CONS, STEP, RING_MIN = 4, 6, 3

_CACHE = {}


def units():
    """All units in atlas space: positions (mm; x = AP, y = ML from the midline, z = up) and labels."""
    if "BU" not in _CACHE:
        BU = pd.read_parquet(OUT / "brain_graph" / "units.parquet")
        _CACHE["BU"] = BU; _CACHE["PA"] = np.c_[BU.ap, BU.ml, -BU.dv]
        _CACHE["key"] = {(s, u): i for i, (s, u) in enumerate(zip(BU.session, BU.unit))}
    return _CACHE["BU"], _CACHE["PA"], _CACHE["key"]


def _annotation():
    if "A" not in _CACHE:
        import tifffile
        A = tifffile.imread(str(ATLAS / "annotation.tiff"))[:, :, 228:][::STEP, ::STEP, ::STEP]
        ST = pd.read_csv(ATLAS / "structures.csv")
        labs, inv = np.unique(A, return_inverse=True)
        _CACHE.update(A=A, labs=labs, inv=inv.reshape(A.shape), idof=dict(zip(ST.acronym, ST.id)),
                      pth={int(i): str(q) for i, q in zip(ST.id, ST.structure_id_path)})
    return _CACHE


def _surface(mask):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    vol = np.pad(gaussian_filter(mask.astype(float), 1.0), 1); lvl = min(0.5, 0.5 * vol.max())
    if lvl <= 0:
        return np.zeros((0, 3, 3))
    v, f, _, _ = marching_cubes(vol, lvl); v = (v - 1) * STEP * 0.025
    return np.c_[v[:, 0], v[:, 2], -v[:, 1]][f]


def brain_mesh():
    """Triangles of the brain's surface (one hemisphere) and the drawing limits."""
    if "TRI" not in _CACHE:
        c = _annotation(); TRI = _surface(c["A"] > 0)
        _CACHE.update(TRI=TRI, LO=TRI.reshape(-1, 3).min(0), HI=TRI.reshape(-1, 3).max(0))
    return _CACHE["TRI"], _CACHE["LO"], _CACHE["HI"]


def region_mesh(regs):
    key = ("R",) + tuple(regs)
    if key not in _CACHE:
        c = _annotation(); m = np.zeros(c["A"].shape, bool)
        for r in regs:
            if r in c["idof"]:
                m |= np.array([f"/{c['idof'][r]}/" in c["pth"].get(int(l), "") for l in c["labs"]])[c["inv"]]
        _CACHE[key] = _surface(m) if m.any() else np.zeros((0, 3, 3))
    return _CACHE[key]


EDGE_DIR = {"slow": "slow_edges", "fast": "fast_edges", "events_slow": "event_edges_L200", "events_fast": "event_edges_L25",
            "slow_jia": "slow_edges_jia", "fast_jia": "fast_edges_jia", "events_slow_jia": "event_edges_jia_L200", "events_fast_jia": "event_edges_jia_L25",
            "mid": "mid_edges", "mid_jia": "mid_edges_jia", "events_mid": "event_edges_L100", "events_mid_jia": "event_edges_jia_L100"}


def edge_set(kind="slow", cond="free"):
    """Connections of one timescale ('slow' 200 ms, 'fast' 25 ms; 'events_slow' / 'events_fast' for the event-aligned connections of
    `scripts/persistent_event_edges.py`) and condition ('free', 'flash', 'click', 'puff'; 'events', 'events_ctrl' for the persistent
    endogenous events and their matched random onsets): per session the strongest n of each state, n = the session's smallest state's count; between units of different
    regions, labelled divisions only. Kinds ending in '_jia' (Jia et al.'s rule on equal data per state) keep every connection."""
    BU, PA, key = units(); rows = []
    for s in BU.session.unique():
        f = OUT / EDGE_DIR[kind] / f"{s}_edges.parquet"
        if not f.exists():
            continue
        e = pd.read_parquet(f)
        if not len(e):
            continue
        e = e[e.cond == cond]
        if "det" in e:
            e = e[~e.det]
        n = e.groupby("state").size().reindex(STATES).fillna(0).astype(int)
        if n.min() == 0:
            continue
        for st in STATES:
            k = e[e.state == st]
            if not kind.endswith("_jia"):
                k = k.loc[k.w_all.abs().sort_values(ascending=False).index[: n.min()]]
            rows.append(pd.DataFrame(dict(session=s, mouse=s.split("_")[0], state=st, a=[key.get((s, u), -1) for u in k.leader],
                                          b=[key.get((s, u), -1) for u in k.follower], ar=k.lead_region.to_numpy(), br=k.fol_region.to_numpy(),
                                          ad=k.lead_division.to_numpy(), bd=k.fol_division.to_numpy())))
    if not rows:
        return pd.DataFrame(columns=["session", "mouse", "state", "a", "b", "ar", "br", "ad", "bd"])
    E = pd.concat(rows, ignore_index=True)
    for side in ("ar", "br"):
        E[side] = E[side].replace(ALIAS)
    return E[(E.a >= 0) & (E.b >= 0) & (E.ar != E.br) & E.ad.isin(DIVS_OK) & E.bd.isin(DIVS_OK)].reset_index(drop=True)


def seeds(E, div, min_mice=3, min_edges=20):
    """Regions of one division recorded in >= min_mice mice with >= min_edges connections to other regions in every state."""
    out = []
    for side in ("ar", "br"):
        d = "ad" if side == "ar" else "bd"
        out.append(E[E[d] == div][[side, "state", "mouse"]].rename(columns={side: "region"}))
    T = pd.concat(out)
    if not len(T):
        return []
    g = T.groupby("region").mouse.nunique().to_frame("mice").join(T.groupby(["region", "state"]).size().unstack("state").reindex(columns=STATES).fillna(0))
    g = g[(g.mice >= min_mice) & (g[STATES].min(axis=1) >= min_edges) & ~g.index.isin(GENERIC)]
    return list(g.sort_values("mice", ascending=False).index)


def _ring(E, regs_src=None, min_n=RING_MIN):
    """Region positions on the ring: grouped by division, front to back (mean unit position) within a division. With regs_src, only the
    regions with >= min_n connections to that source over all states, and the source itself."""
    BU, PA, _ = units()
    ap = BU.assign(r=BU.region.replace(ALIAS)).groupby("r").ap.mean()
    if regs_src is not None:
        k = E[E.ar.isin(regs_src) ^ E.br.isin(regs_src)]
        oth = pd.concat([k[~k.ar.isin(regs_src)][["ar", "ad"]].set_axis(["r", "d"], axis=1), k[~k.br.isin(regs_src)][["br", "bd"]].set_axis(["r", "d"], axis=1)])
        keep = oth.r.value_counts(); oth = oth[oth.r.isin(keep[keep >= min_n].index)]
        srcs = pd.concat([k[k.ar.isin(regs_src)][["ar", "ad"]].set_axis(["r", "d"], axis=1), k[k.br.isin(regs_src)][["br", "bd"]].set_axis(["r", "d"], axis=1)])
        E_ = pd.concat([oth, srcs]); regs = E_.drop_duplicates("r")
    else:
        regs = pd.concat([E[["ar", "ad"]].set_axis(["r", "d"], axis=1), E[["br", "bd"]].set_axis(["r", "d"], axis=1)]).drop_duplicates("r")
    regs["o"] = regs.d.map({d: i for i, d in enumerate(RING_DIVS)}).fillna(99); regs["ap"] = regs.r.map(ap).fillna(99)
    regs = regs.sort_values(["o", "ap"]).reset_index(drop=True)
    ang = np.pi / 2 - 2 * np.pi * (np.arange(len(regs)) + 0.5) / len(regs)
    return regs.assign(ang=ang)


def _panel3d(ax, E, regs, st):
    BU, PA, _ = units(); TRI, LO, HI = brain_mesh()
    ax.computed_zorder = False
    ax.add_collection3d(Poly3DCollection(TRI, facecolor=(0.55, 0.55, 0.58, 0.03), edgecolor=(0, 0, 0, 0), linewidths=0, rasterized=True))
    RT = region_mesh(tuple(regs))
    if len(RT):
        ax.add_collection3d(Poly3DCollection(RT, facecolor=(0.2, 0.2, 0.22, 0.12), edgecolor=(0, 0, 0, 0), linewidths=0, rasterized=True))
    k = E[(E.state == st) & (E.ar.isin(regs) ^ E.br.isin(regs))]
    sa = k.ar.isin(regs).to_numpy(); su_ = np.where(sa, k.a, k.b); pu_ = np.where(sa, k.b, k.a); sfirst = sa
    ps, pp = PA[su_], PA[pu_]; ok = np.isfinite(ps).all(1) & np.isfinite(pp).all(1)
    preg = np.where(sa, k.br, k.ar)
    cnt = pd.DataFrame(dict(r=preg[ok], s=sfirst[ok])).groupby("r").s.agg(["sum", "size"])
    cons = ((2 * cnt["sum"] - cnt["size"]).abs() / cnt["size"]).where(cnt["size"] >= MIN_CONS, 0.0)
    if ok.any():
        cols = np.zeros((ok.sum(), 4)); cols[:] = to_rgba(BLUE); cols[sfirst[ok]] = to_rgba(RED)
        cols[:, 3] = 0.03 + 0.55 * cons.reindex(preg[ok]).to_numpy() ** 1.5
        ax.add_collection3d(Line3DCollection(np.stack([ps[ok], pp[ok]], 1), colors=cols, linewidths=0.45, rasterized=True))
        q = np.unique(pu_[ok]); ax.scatter(PA[q, 0], PA[q, 1], PA[q, 2], s=1.0, color="#9a9a9a", lw=0, alpha=0.7, depthshade=False, rasterized=True)
        q = np.unique(su_[ok]); ax.scatter(PA[q, 0], PA[q, 1], PA[q, 2], s=3.0, color="#111111", lw=0, alpha=0.95, depthshade=False, zorder=10, rasterized=True)
    ax.set_xlim(LO[0], HI[0]); ax.set_ylim(LO[1], HI[1]); ax.set_zlim(LO[2], HI[2])
    ax.set_box_aspect(tuple(HI - LO), zoom=1.35); ax.view_init(elev=12.0, azim=112.0); ax.set_axis_off()
    return int(ok.sum()), (float(sfirst[ok].mean()) if ok.any() else np.nan)


def _panel_ring(ax, E, regs, name, st, ring, wmax):
    k = E[(E.state == st) & (E.ar.isin(regs) ^ E.br.isin(regs))]
    sa = k.ar.isin(regs).to_numpy(); preg = np.where(sa, k.br, k.ar)
    c = pd.DataFrame(dict(r=preg, s=sa)).groupby("r").s.agg(["sum", "size"])
    pos = {r: (np.cos(a), np.sin(a)) for r, a in zip(ring.r, ring.ang)}
    src = [r for r in regs if r in pos]
    s_xy = np.mean([pos[r] for r in src], axis=0) if src else np.array([0.0, 0.0])
    s_xy = s_xy / max(np.linalg.norm(s_xy), 1e-9)
    ax.add_patch(mpl.patches.Circle((0, 0), 1.0, fill=False, lw=0.4, color="0.85"))
    for d, g in ring.groupby("d", sort=False):                                       # division arcs outside the ring
        a0, a1 = np.degrees(g.ang.max()) + 180 / len(ring), np.degrees(g.ang.min()) - 180 / len(ring)
        ax.add_patch(mpl.patches.Arc((0, 0), 2.10, 2.10, theta1=a1, theta2=a0, lw=2.0, color=DIV_COL.get(d, "#c8c8c8")))
    for r, row in c.sort_values("size").iterrows():
        if r not in pos:
            continue
        out_, tot = row["sum"], row["size"]; cons = abs(2 * out_ - tot) / tot if tot >= MIN_CONS else 0.0
        col = to_rgba(RED if out_ >= tot - out_ else BLUE); col = col[:3] + (0.12 + 0.8 * cons ** 1.5,)
        p1 = np.array(pos[r]); ctrl = (s_xy + p1) * 0.18
        t = np.linspace(0, 1, 30)[:, None]; pts = (1 - t) ** 2 * s_xy + 2 * (1 - t) * t * ctrl + t ** 2 * p1
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=0.3 + 3.2 * tot / wmax, solid_capstyle="round", zorder=2)
        ax.scatter([p1[0]], [p1[1]], s=4, color=col[:3], lw=0, zorder=3)
    fs = 6.3 if len(ring) <= 26 else max(4.6, 6.3 * np.sqrt(26 / len(ring)))         # smaller type on crowded rings
    for r, a in zip(ring.r, ring.ang):                                              # region labels, radial
        x, y = 1.13 * np.cos(a), 1.13 * np.sin(a); rot = np.degrees(a); ha = "left"
        if np.cos(a) < 0:
            rot += 180; ha = "right"
        src_lab = r in regs
        ax.text(x, y, r, fontsize=fs if not src_lab else fs + 0.9, rotation=rot, rotation_mode="anchor", ha=ha, va="center",
                color="#111111" if src_lab else "0.35", fontweight="bold" if src_lab else "normal")
    ax.scatter([s_xy[0]], [s_xy[1]], s=14, color="#111111", zorder=4)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.axis("off")


def draw_sources(fig, E, seed_list, y_top, y_bottom, state_labels=True, x0=0.07, colw=0.31):
    """Draw sources between figure heights y_top and y_bottom: per source a row of 3D seed maps and, under it, a row of circles, one
    column per state. Returns the per-row numbers (connections, share in which the source fires first)."""
    seed_list = [(s, (s,)) if isinstance(s, str) else s for s in seed_list]; NR = len(seed_list)
    RH = (y_top - y_bottom) / NR; h3 = RH * 0.47; hc = RH - h3; out = []
    for r_, (name, regs) in enumerate(seed_list):
        yt = y_top - r_ * RH; ring = _ring(E, tuple(regs))
        k = E[E.ar.isin(regs) ^ E.br.isin(regs)]; sa = k.ar.isin(regs).to_numpy(); preg = np.where(sa, k.br, k.ar)
        wmax = max(pd.Series(preg).groupby([k.state.to_numpy(), preg]).size().max() if len(k) else 1, 1)
        for j, st in enumerate(STATES):
            xl = x0 + j * colw
            ax = fig.add_axes([xl, yt - h3, colw, h3], projection="3d")
            n, sf = _panel3d(ax, E, tuple(regs), st)
            axc = fig.add_axes([xl + 0.01, yt - h3 - hc, colw - 0.02, hc])
            _panel_ring(axc, E, tuple(regs), name, st, ring, wmax)
            fig.text(xl + colw - 0.02, yt - h3 + 0.08 * h3, f"{n:,} connections", fontsize=6.5, color="0.35", ha="right")
            if r_ == 0 and state_labels:
                fig.text(xl + colw / 2, yt + 0.004, SNAME[st], color=SCOL[st], fontsize=9, fontweight="bold", ha="center", va="bottom")
            out.append(dict(source=name, state=SNAME[st], connections=n, source_first=round(sf, 3) if np.isfinite(sf) else np.nan))
        fig.text(x0 - 0.015, yt - RH / 2, f"source: {name}", color="0.15", fontsize=8.5, fontweight="bold", ha="right", va="center", rotation=90)
    return pd.DataFrame(out)


def share_table(T, seed_list):
    seed_list = [(s, (s,)) if isinstance(s, str) else s for s in seed_list]
    return T.pivot(index="source", columns="state", values="source_first").reindex(index=[s[0] for s in seed_list], columns=[SNAME[x] for x in STATES]) if len(T) else T


def atlas_rows(E, seed_list, dpi=150):
    """One tall figure: every source as a row of 3D seed maps over a row of circles; returns the share table."""
    NR = len(seed_list); FH = NR * 4.1 + 0.35
    fig = plt.figure(figsize=(7.2, FH), dpi=dpi)
    T = draw_sources(fig, E, seed_list, 1 - 0.3 / FH, 0.02 / FH)
    plt.show()
    return share_table(T, seed_list)


def per_mouse(E, seed_list, wil):
    """Per mouse: share of the source's connections in which it fires first, by state; differences between states (Wilcoxon over mice)."""
    seed_list = [(s, (s,)) if isinstance(s, str) else s for s in seed_list]; out = []
    for name, regs in seed_list:
        k = E[E.ar.isin(regs) ^ E.br.isin(regs)].assign(sf=lambda d: d.ar.isin(regs).astype(float))
        g = k.groupby(["mouse", "state"]).sf.agg(["mean", "size"]); g = g[g["size"] >= 10]["mean"].unstack().reindex(columns=STATES)
        row = dict(source=name)
        for st in STATES:
            v = g[st].dropna(); row[f"{SNAME[st]} (mice)"] = f"{v.median():.2f} ({len(v)})" if len(v) else ""
        for s1, s2 in (("N", "W"), ("R", "N"), ("R", "W")):
            d = (g[s1] - g[s2]).dropna()
            row[f"{SNAME[s1]}−{SNAME[s2]}"] = (f"{d.median():+.2f}, {(d > 0).sum()}/{len(d)}" + (f", p={wil(d):.2g}" if len(d) >= 5 else "")) if len(d) else ""
        out.append(row)
    return pd.DataFrame(out)
