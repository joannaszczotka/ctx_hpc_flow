"""The brain-wide graph atlas as one PDF: a title page that explains the figure, a contents page, then every timescale x condition x
division, two source regions per page (`scripts/brain_graph_atlas.py`: each source as a row of 3D seed maps over a row of circles, one
column per state).

Order: 200 ms jitter, then 25 ms; within each, spontaneous, flash, click, puff, endogenous events, their matched random moments, persistent
endogenous events and theirs; within each, thalamus, cortex, hippocampus, midbrain. Sources: regions of the division with >= MIN_EDGES
connections to other regions in every state (recorded in >= MIN_MICE mice), at most MAX_SEEDS per division, most mice first.
Output (git-ignored): outputs/brain_graph_atlas/brain_graph_atlas.pdf
Run: NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 outputs/bin/ctxflow_atlaspdf -B scripts/brain_graph_atlas_pdf.py
"""
import argparse, sys, textwrap, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brain_graph_atlas as BG                                            # noqa: E402

OUT = BG.OUT / "brain_graph_atlas" / "brain_graph_atlas.pdf"
MIN_MICE, MIN_EDGES, MAX_SEEDS, PER_PAGE, DPI = 1, 10, 20, 2, 220
PAGE = (8.5, 11.0)
KINDS = [("slow", "events_slow", "200 ms jitter"), ("fast", "events_fast", "25 ms jitter")]
CONDS = [("base", "free", "Spontaneous"), ("base", "flash", "Flash"), ("base", "click", "Click"), ("base", "puff", "Puff"),
         ("ev", "events", "Endogenous events"), ("ev", "events_ctrl", "Random moments matched to the endogenous events"),
         ("ev", "events_persist", "Persistent endogenous events"), ("ev", "events_persist_ctrl", "Random moments matched to the persistent events")]
DIVS = [("TH", "Thalamus"), ("Isocortex", "Cortex"), ("HPF", "Hippocampus"), ("MB", "Midbrain")]
INTRO = """Every source region seen against the rest of the brain, state by state, for each timescale and condition; all mice in one atlas space.

Connections. Jia et al. (2022) directed jitter-corrected cross-correlograms between every pair of simultaneously recorded units. A pair is a connection when its directed weight is among the strongest 1 % (|weight|) in both the odd and the even half of the data with the same sign; the unit that fires first leads. Per session, the strongest n connections of each state are kept, n = that session's smallest state's count (sessions with connections in all three states), so wake, NREM and REM show the same number of connections from the same sessions. Units sit at random points inside their own Allen region (one hemisphere); positions within a region are schematic. Region names follow Allen (histology spellings of the subiculum merged into SUB; collicular layers into SCm, motor-related, and SCs, sensory-related).

Timescale. The jitter correction redistributes each unit's spikes within windows of L ms, keeping their number in every window and the condition's average time course within it, and subtracts the correlogram expected from that: any co-modulation slower than about L ms is removed and only spike timing finer than L remains. 200 ms jitter removes co-modulation slower than ~200 ms (slow shared changes in rate, the slow envelope of a stimulus response, state-level fluctuations) and keeps lead-lag up to +-100 ms. 25 ms jitter removes everything slower than ~25 ms (slow oscillations, up/down transitions, theta-scale co-modulation and response envelopes included) and keeps only spike timing within +-13 ms.

Conditions. Spontaneous = the stimulus-free periods of each state. Flash, click, puff = the 1 s after each stimulus of that type, in each state, never pooled. Endogenous events = the co-activation events of the cortical populations (one area on one probe; peaks of population co-activation above the 99.9th percentile of the same with each unit circularly shifted, >= 300 ms apart, stimulus-free periods), found by half of each population's units, pooled over a session's populations and thinned to >= 400 ms apart; +-200 ms around each event; connections involving a unit that helped find the events are left out. Persistent events = the more persistent half of each population's events (cosine retention of the population vector 100-300 ms after the peak minus its unit-shuffle floor). Each event set has an equal number of matched random moments from the same periods.

How to read a row. Black dots = the source region's units; darker surface = the source region; translucent surface = the brain, seen from the midline side, anterior to the right. Every connection between the source and a unit of another region is drawn straight: red where the source fires first (it drives that unit), blue where the other unit fires first (it drives the source). Intensity = how consistently the source and that unit's region point one way in that state (|source first - other first| / all, pooled over mice; region pairs with fewer than 4 connections count as balanced). Grey dots = the other units. Under each brain, the same as a circle: the regions connected to the source (>= 3 connections over all states) on a ring grouped by division (arcs: cortex dark grey, hippocampus teal, thalamus purple, midbrain orange, others light grey; front to back within a division), one curve per region in its dominant direction, width proportional to its connections with the source (one scale per row), the same colour and intensity rule.

Sources: regions of each division with >= 10 connections to other regions in every state (recorded in >= 1 mouse), at most 20 per division, most mice first."""


def plan():
    """Sections and their sources, before drawing, so the contents page can give page numbers."""
    secs = []
    for base, ev, kname in KINDS:
        for typ, cond, cname in CONDS:
            kind = base if typ == "base" else ev
            try:
                E = BG.edge_set(kind, cond)
            except Exception:
                E = None
            for div, dname in DIVS:
                S = BG.seeds(E, div, min_mice=MIN_MICE, min_edges=MIN_EDGES)[:MAX_SEEDS] if E is not None and len(E) else []
                secs.append(dict(kname=kname, cname=cname, dname=dname, kind=kind, cond=cond, E=E, S=S))
    return secs


def header(fig, s, part, parts, page):
    fig.text(0.07, 0.975, f"{s['kname']}  ·  {s['cname']}  ·  {s['dname']}", fontsize=11, fontweight="bold", va="top")
    E = s["E"]
    sub = (f"sources {part * PER_PAGE + 1}–{min((part + 1) * PER_PAGE, len(s['S']))} of {len(s['S'])}   ·   {E.session.nunique()} sessions, "
           f"{E.mouse.nunique()} mice   ·   connections between regions per state: " + ", ".join(f"{BG.SNAME[k]} {v:,}" for k, v in E.groupby('state').size().reindex(BG.STATES).fillna(0).astype(int).items()))
    fig.text(0.07, 0.955, sub, fontsize=7, color="0.35", va="top")
    fig.text(0.93, 0.02, str(page), fontsize=7, color="0.4", ha="right")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); a = ap.parse_args()
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "custom"})
    secs = [s for s in plan() if a.only.lower() in f"{s['kname']} {s['cname']} {s['dname']}".lower()]
    page = 3; toc = []
    for s in secs:
        s["pages"] = (len(s["S"]) + PER_PAGE - 1) // PER_PAGE; toc.append((s, page if s["pages"] else None)); page += s["pages"]
    OUT.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with PdfPages(OUT) as pdf:
        fig = plt.figure(figsize=PAGE)                                         # title page
        fig.text(0.08, 0.93, "Brain-wide graph atlas", fontsize=20, fontweight="bold")
        fig.text(0.08, 0.905, "who drives whom, region by region, in wake, NREM and REM", fontsize=11, color="0.3")
        y = 0.86
        for para in INTRO.split("\n\n"):
            for line in textwrap.wrap(para, 118):
                fig.text(0.08, y, line, fontsize=7.4, va="top"); y -= 0.0145
            y -= 0.012
        fig.text(0.93, 0.02, "1", fontsize=7, color="0.4", ha="right"); pdf.savefig(fig); plt.close(fig)
        fig = plt.figure(figsize=PAGE); fig.text(0.08, 0.95, "Contents", fontsize=16, fontweight="bold"); y = 0.915; last = None
        for s, p in toc:                                                        # contents page
            if (s["kname"], s["cname"]) != last:
                if s["kname"] != (last or ("",))[0]:
                    y -= 0.008; fig.text(0.08, y, s["kname"], fontsize=10, fontweight="bold"); y -= 0.018
                fig.text(0.1, y, s["cname"], fontsize=8, fontweight="bold"); y -= 0.0145; last = (s["kname"], s["cname"])
            fig.text(0.13, y, s["dname"], fontsize=7.5)
            fig.text(0.6, y, f"{len(s['S'])} sources" if s["S"] else "no region with enough connections", fontsize=7.5, color="0.35")
            if p: fig.text(0.9, y, str(p), fontsize=7.5, ha="right")
            y -= 0.0128
        fig.text(0.93, 0.02, "2", fontsize=7, color="0.4", ha="right"); pdf.savefig(fig); plt.close(fig)
        page = 3
        for s in secs:
            for part in range(s["pages"]):
                fig = plt.figure(figsize=PAGE)
                header(fig, s, part, s["pages"], page)
                BG.draw_sources(fig, s["E"], s["S"][part * PER_PAGE:(part + 1) * PER_PAGE], 0.905, 0.04)
                pdf.savefig(fig, dpi=DPI); plt.close(fig); page += 1
                print(f"page {page - 1}: {s['kname']} / {s['cname']} / {s['dname']} ({time.time() - t0:.0f}s)", flush=True)
    print(f"{OUT}: {page - 1} pages")


if __name__ == "__main__":
    main()
