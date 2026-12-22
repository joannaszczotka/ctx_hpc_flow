"""REM: no order, or a different order in each episode? Gap-to-gap agreement of directed weights within vs between episodes.

Per session, stimulus-free gaps (one block of scripts/all_pairs.py = one gap between consecutive same-state stimuli) of REM and, as the
control, NREM. Episodes = runs of consecutive gaps of the state (a new episode starts when the next gap does not follow the previous
one within MAX_STEP_S, i.e. another state intervened). Per gap, every pair's directed weight from that gap alone (rates from all gaps
of the state; 200 and 50 ms jitter), and each unit's mean weight to all others (its rank-like position). For every pair of gaps of the
state: correlation of the unit mean weights and of the pair weights, same episode or not, and the time between the gaps.
Units >= MIN_HZ over the state. Outputs (git-ignored) in outputs/rem_episodes/<session>.parquet.
Process name ctxflow_remep:
    NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 outputs/bin/ctxflow_remep -B \\
        scripts/rem_episodes.py --workers 8 > outputs/rem_episodes/run.log 2>&1
"""
import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowccg import data as D                                             # noqa: E402
from flowccg.jitter_ccg import WEIGHT_WIN                                  # noqa: E402

RUN, RUN50, OUT = ROOT / "outputs" / "all_pairs", ROOT / "outputs" / "all_pairs_j50", ROOT / "outputs" / "rem_episodes"
MIN_HZ, MAX_STEP_S = 0.5, 6.0


def one_session(f):
    t0 = time.time(); s, e = f.stem.split("_")
    try:
        z = np.load(f); n = len(z["units_probe"]); ia, ib = np.triu_indices(n, 1); st_, ntr, spk = z["free_state"], z["free_ntr"], z["free_spk"]
        if (st_ == "R").sum() < 6: return f.stem, "fewer than 6 REM gaps"
        ti = D.trial_info(s, e); z50 = np.load(RUN50 / f.name) if (RUN50 / f.name).exists() else None; rows = []
        for stt in ("R", "N"):
            blk = np.flatnonzero(st_ == stt); lo, hi = D.state_windows(ti, stt)
            keep = [i for i, (l, h) in enumerate(zip(lo, hi)) if D.pseudo_trials([l], [h]).size]; lo, hi = lo[keep], hi[keep]
            if len(lo) != len(blk): return f.stem, f"window mismatch in {stt}"
            ep = np.r_[0, np.cumsum(lo[1:] - hi[:-1] > MAX_STEP_S)]; tc = (lo + hi) / 2
            fr = spk[blk].sum(0) / ntr[blk].sum(); uok = fr >= MIN_HZ; pok = uok[ia] & uok[ib]
            if uok.sum() < 20: continue
            for L, src in ((200, z), (50, z50)):
                if src is None: continue
                d = src[f"free_d{L}"][blk][:, pok].astype(np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    Wg = d / ntr[blk][:, None] / np.sqrt(fr[ia[pok]] * fr[ib[pok]])[None, :] / WEIGHT_WIN[L]
                Wg = np.nan_to_num(Wg)
                # unit mean weights per gap
                idx = np.flatnonzero(uok); pos = -np.ones(n, int); pos[idx] = np.arange(len(idx)); ii, jj = pos[ia[pok]], pos[ib[pok]]
                Mg = np.zeros((len(blk), len(idx))); cnt = np.zeros(len(idx))
                np.add.at(cnt, ii, 1); np.add.at(cnt, jj, 1)
                for g in range(len(blk)):
                    m = np.zeros(len(idx)); np.add.at(m, ii, Wg[g]); np.add.at(m, jj, -Wg[g]); Mg[g] = m / np.maximum(cnt, 1)
                def corr_matrix(X):
                    X = X - X.mean(1, keepdims=True); nrm = np.sqrt((X ** 2).sum(1)); nrm[nrm == 0] = np.nan
                    return (X @ X.T) / np.outer(nrm, nrm)
                Cu, Cp = corr_matrix(Mg), corr_matrix(Wg)
                g1, g2 = np.triu_indices(len(blk), 1)
                rows.append(pd.DataFrame(dict(session=f.stem, state=stt, L=L, g1=g1, g2=g2, same_episode=ep[g1] == ep[g2], dt=np.abs(tc[g2] - tc[g1]),
                                              ep1=ep[g1], ep2=ep[g2], r_unit=Cu[g1, g2], r_pair=Cp[g1, g2], units=int(uok.sum()), trials1=ntr[blk][g1], trials2=ntr[blk][g2])))
        if not rows: return f.stem, "nothing computed"
        OUT.mkdir(parents=True, exist_ok=True); D_ = pd.concat(rows, ignore_index=True); D_.to_parquet(OUT / f"{f.stem}.parquet")
        nr = D_[(D_.state == "R") & (D_.L == 200)]
        return f.stem, f"ok, REM gaps {nr[['g1','g2']].max().max() + 1}, REM episodes {nr.ep2.max() + 1} ({time.time() - t0:.0f} s)"
    except Exception:
        return f.stem, "ERROR " + traceback.format_exc()[-500:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); fs = sorted(RUN.glob("*.npz"))
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one_session, f) for f in fs]), 1):
            s, msg = fu.result(); print(time.strftime("%H:%M:%S"), f"[{i}/{len(fs)}] {s}: {msg}", flush=True)


if __name__ == "__main__":
    main()
