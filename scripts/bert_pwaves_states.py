"""Pontine P-waves in wake, NREM and REM (ANPIX44-Bert imec2), and SNr, pontine and cortical activity around them.

Signal: outputs/pwaves/<session>_pons_signal.npz (`scripts/bert_pons_signal.py`), band-passed 5-30 Hz and z-scored by REM's mean and SD
(as `scripts/bert_pwaves.py`), so every state is judged against REM's absolute bar: troughs below -4 SD, 100 ms apart, in stimulus-free
state windows (2 s margins).
Sets: REM; wake (all stimulus-free wake windows); clean wake (wake windows whose two flanking trials on each side are wake, and P-waves
whose 300 ms waveform correlates >= 0.6 with the REM mean waveform of that day and with no common-mode deflection above 6 robust SD of
REM within +-100 ms); NREM.
Around P-waves: population firing (spikes summed over units, 10 ms bins, relative to 1.0-0.5 s before the trough) of SNr units excited or
paused by stimuli (outputs/snr_unit_subsets), other SNr units, pontine units (imec2 P, PRNc, CS) and isocortical units, against 500 draws
of as many random moments of the same set's windows (>= 0.6 s from any P-wave).
Around cortical endogenous events (persistent events merged across populations, 0.5 s before onset free of events, -1..+1 s inside one
window): P-waves within +-0.3 s and the P-wave rate in 100 ms bins; SNr-riser change 0.3-0 s before onset, events with and without a
P-wave. Around stimuli (flash, click, puff, by state): P-waves passing the same checks, -1..+1.5 s, 0-30 and 180-230 ms after onset left out.
Output (git-ignored): outputs/pwaves_states/{sets.parquet, pwaves.parquet, waves.npz, traces.pkl, events.pkl, stimuli.parquet}.
Run (process name ctxflow_pwavewake):
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_pwavewake -B scripts/bert_pwaves_states.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flowccg import data as D                                             # noqa: E402
import all_pairs as AP                                                    # noqa: E402

O = ROOT / "outputs"; OUT = O / "pwaves_states"
Z_THR, REFR, FS, TPL_R, CM_K, HALF_S = 4.0, 0.1, 625.0, 0.6, 6.0, 0.15
EDG = np.round(np.arange(-1.0, 1.0001, 0.01), 3); LAG = (EDG[:-1] + EDG[1:]) / 2; BASE = (LAG >= -1.0) & (LAG < -0.5)
SETS = ("REM", "wake", "clean wake", "NREM")


def troughs(t, zx, lo, hi):
    out = []
    for a, b in zip(lo, hi):
        i, j = np.searchsorted(t, a), np.searchsorted(t, b); x = zx[i:j]
        if len(x) < 3: continue
        loc = np.flatnonzero((x[1:-1] < x[:-2]) & (x[1:-1] <= x[2:]) & (x[1:-1] < -Z_THR)) + 1; keep = []
        for k in loc[np.argsort(x[loc])]:
            if all(abs(k - q) >= REFR * FS for q in keep): keep.append(k)
        out += [(t[i + k], x[k]) for k in sorted(keep)]
    return np.array(out).reshape(-1, 2)


def binned(xs, tt):
    M = np.zeros((len(tt), len(LAG)))
    for x in xs:
        a, b = np.searchsorted(x, tt - 1.0), np.searchsorted(x, tt + 1.0)
        for k, (i, j) in enumerate(zip(a, b)):
            if j > i: M[k] += np.histogram(x[i:j] - tt[k], bins=EDG)[0]
    return M


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(5)
    STIM = pd.concat([pd.read_parquet(f, columns=["session", "unit", "stim"]) for f in sorted((O / "snr_unit_subsets").glob("*.parquet"))]).dropna().drop_duplicates(["session", "unit"])
    SROWS, PROWS, WAVES, TR, EV, ST = [], [], {}, [], [], []
    for day in ("day1", "day2"):
        ses = f"ANPIX44-Bert_discoflow-{day}"; s, e = ses.split("_"); ti = D.trial_info(s, e).sort_values("ephys_time").reset_index(drop=True)
        Z = np.load(O / "pwaves" / f"{ses}_pons_signal.npz"); t = Z["t"]
        x = sosfiltfilt(butter(3, (5.0, 30.0), btype="band", fs=FS, output="sos"), Z["pons"].astype(np.float64))
        cmh = sosfiltfilt(butter(3, 1.0, btype="high", fs=FS, output="sos"), Z["cm"].astype(np.float64))
        Wn = {st: D.state_windows(ti, st) for st in ("W", "R", "N")}
        ir = np.concatenate([np.arange(np.searchsorted(t, a), np.searchsorted(t, b)) for a, b in zip(*Wn["R"])])
        zx = (x - x[ir].mean()) / x[ir].std(); cm_sd = 1.4826 * np.median(np.abs(cmh[ir] - np.median(cmh[ir]))); half = int(HALF_S * FS)
        seg = lambda q: zx[np.searchsorted(t, q) - half: np.searchsorted(t, q) + half]
        TPL = np.mean([seg(q) for q in troughs(t, zx, *Wn["R"])[:, 0] if len(seg(q)) == 2 * half], 0)

        def checks(pw):
            sh = np.array([len(seg(q)) == 2 * half and np.corrcoef(seg(q), TPL)[0, 1] >= TPL_R for q in pw[:, 0]], bool)
            cmok = np.array([np.abs(cmh[max(np.searchsorted(t, q) - int(0.1 * FS), 0): np.searchsorted(t, q) + int(0.1 * FS)]).max() < CM_K * cm_sd for q in pw[:, 0]], bool)
            return sh, cmok
        tt_, sst = ti.ephys_time.to_numpy(), ti.state.to_numpy(); lw, hw = Wn["W"]; keep = []
        for a, b in zip(lw, hw):
            i, j = np.searchsorted(tt_, a) - 1, np.searchsorted(tt_, b)
            keep.append(i >= 1 and j + 1 < len(tt_) and all(sst[k] == "W" for k in (i - 1, i, j, j + 1)))
        keep = np.array(keep, bool)
        WIN = {"REM": Wn["R"], "wake": (lw, hw), "clean wake": (lw[keep], hw[keep]), "NREM": Wn["N"]}; PW = {}
        for name in SETS:
            lo, hi = WIN[name]; pw = troughs(t, zx, lo, hi)
            if name == "clean wake" and len(pw): sh, cmok = checks(pw); pw = pw[sh & cmok]
            PW[name] = pw; mins = float((hi - lo).sum() / 60)
            SROWS.append(dict(day=day, set=name, minutes=mins, n=len(pw), per_min=len(pw) / max(mins, 1e-9), depth_median=float(np.median(pw[:, 1])) if len(pw) else np.nan))
            PROWS += [dict(day=day, set=name, t=float(q), z=float(zz)) for q, zz in pw]
            W = [seg(q) for q in pw[:, 0] if len(seg(q)) == 2 * half]
            if W: WAVES[f"{day}|{name}"] = np.mean(W, 0)
        F = pd.read_parquet(O / "fast_edges" / f"{ses}_units.parquet").reset_index(drop=True); cls = STIM[STIM.session == ses].set_index("unit").stim
        snr = np.flatnonzero(F.region == "SNr")
        G = {"SNr risers": [u for u in snr if cls.get(u) == "excited"], "SNr dippers": [u for u in snr if cls.get(u) == "pausing"],
             "SNr other": [u for u in snr if cls.get(u) not in ("excited", "pausing")],
             "pons": list(np.flatnonzero((F.probe == "imec2") & F.region.isin(["P", "PRNc", "CS"]))), "cortex": list(np.flatnonzero(F.division == "Isocortex"))}
        sp = {}
        for p, gg in F.iloc[sorted(set(sum(G.values(), [])))].groupby("probe"):
            got = AP.spikes_for(s, e, p, gg.cluster_id.astype(int).tolist()); sp.update({u: np.asarray(got[int(c)], float) for u, c in zip(gg.index, gg.cluster_id)})
        X = {k: [sp[u] for u in v] for k, v in G.items() if v}
        for name in ("REM", "wake", "clean wake"):
            pw = PW[name]; lo, hi = WIN[name]
            if len(pw) < 5: continue
            ok = (hi - lo) > 2.0; pool = np.concatenate([rng.uniform(a + 1.0, b - 1.0, 200) for a, b in zip(lo[ok], hi[ok])])
            pool = pool[np.min(np.abs(pool[:, None] - pw[None, :, 0]), axis=1) > 0.6][:4000]
            for g, xs in X.items():
                Mo, Mp = binned(xs, pw[:, 0]), binned(xs, pool); b0 = Mo[:, BASE].mean()
                if b0 <= 0: continue
                idx = rng.integers(0, len(Mp), size=(500, len(pw))); Mn = Mp[idx].mean(1); Mn = Mn / Mn[:, BASE].mean(1, keepdims=True) - 1
                TR.append(dict(day=day, set=name, group=g, units=len(xs), n_pw=len(pw), trace=(Mo.mean(0) / b0 - 1).astype(np.float32), null=Mn.astype(np.float32)))
        P = pd.read_parquet(O / "persistent_events" / f"{ses}.parquet"); P = P[P.kind == "event"]
        for st, name in (("R", "REM"), ("W", "clean wake")):
            pw = PW[name]; lo, hi = WIN[name]; A = P[P.state == st].sort_values("onset"); on = []
            for q in A.onset.to_numpy():
                if on and q - on[-1] < 0.2: continue
                on.append(q)
            on = np.array(on); w = np.searchsorted(lo, on - 1.0, side="right") - 1
            ok = (w >= 0) & (on + 1.0 <= hi[np.clip(w, 0, len(hi) - 1)]) & np.array([not np.any((A.onset.to_numpy() < q - 1e-6) & (A.offset.to_numpy() > q - 0.5)) for q in on], bool)
            on = on[ok]; okw = (hi - lo) > 2.0; R_ = np.concatenate([rng.uniform(a + 1.0, b - 1.0, 100) for a, b in zip(lo[okw], hi[okw])])
            has = lambda tt: np.array([np.any(np.abs(pw[:, 0] - q) <= 0.3) for q in tt], bool) if len(pw) else np.zeros(len(tt), bool)
            hp = has(on); r = dict(day=day, state=name, events=len(on), with_pw=int(hp.sum()), chance=float(has(R_).mean()),
                                   pw_rate=len(pw) / max(float((hi - lo).sum()), 1e-9),
                                   pw_rel=np.concatenate([pw[:, 0] - q for q in on]) if len(on) and len(pw) else np.zeros(0))
            if "SNr risers" in X and len(on):
                M = binned(X["SNr risers"], on); mb = M[:, BASE].mean(); d = (M[:, (LAG >= -0.3) & (LAG < 0)].mean(1) - M[:, BASE].mean(1)) / max(mb, 1e-9)
                r["snr_with"], r["snr_without"] = d[hp], d[~hp]
            EV.append(r)
            T = ti[(ti.state == st) & ti.stimulus.isin(["click", "flash", "puff"])]
            for mod, gm in T.groupby("stimulus"):
                on_s = gm.ephys_time.to_numpy(); pws = troughs(t, zx, on_s - 1.0, on_s + 1.5)
                if len(pws): sh, cmok = checks(pws); pws = pws[sh & cmok]
                rel = np.concatenate([pws[:, 0][(pws[:, 0] >= q - 1.0) & (pws[:, 0] <= q + 1.5)] - q for q in on_s]) if len(pws) else np.zeros(0)
                rel = rel[~(((rel >= 0) & (rel < 0.03)) | ((rel >= 0.18) & (rel < 0.23)))]
                ST.append(dict(day=day, state="REM" if st == "R" else "wake", stimulus=mod, stimuli=len(on_s), pre=int(((rel >= -1.0) & (rel < 0)).sum()),
                               post=int(((rel >= 0) & (rel < 0.5)).sum()), pre_rate=((rel >= -1.0) & (rel < 0)).sum() / len(on_s), post_rate=((rel >= 0) & (rel < 0.5)).sum() / len(on_s) / 0.42))
        print(ses, "done", flush=True)
    pd.DataFrame(SROWS).to_parquet(OUT / "sets.parquet", index=False); pd.DataFrame(PROWS).to_parquet(OUT / "pwaves.parquet", index=False)
    np.savez(OUT / "waves.npz", t_ms=(np.arange(2 * int(HALF_S * FS)) - int(HALF_S * FS)) / FS * 1000, **WAVES)
    pd.DataFrame(TR).to_pickle(OUT / "traces.pkl"); pd.DataFrame(EV).to_pickle(OUT / "events.pkl"); pd.DataFrame(ST).to_parquet(OUT / "stimuli.parquet", index=False)
    print(pd.DataFrame(SROWS).to_string(index=False))


if __name__ == "__main__":
    main()
