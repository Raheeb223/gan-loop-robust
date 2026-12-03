"""Revision: refit the GP surrogate with the direct physical-tolerance runs added to its training set.

Why: the EPC2015C datasheet gives the solder-bar height as 100 +- 20 um (die outline, side view), wider
than the +-10 um the first campaign sampled.  The physical-tolerance campaign (p10_physical.py) samples
the datasheet range, so its runs extend the surrogate's training data to 80-120 um.  Every fourth
direct run is held out as an extra test set; the conformal calibration set is unchanged.
Die rotation, bump non-uniformity, etch and the L2 residual-copper ratio are not surrogate inputs
(the last enters through the prepreg thickness); their effect stays in the GP noise term and is
quantified from the direct one-at-a-time runs instead.
Output: results/revision/gp_model_rev.pkl, results/revision/gp_rev_accuracy.csv
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import p10_physical as P  # noqa: E402
import p4_campaign as C  # noqa: E402
import p4_uq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"


def phys_table():
    R = pd.read_csv(OUT / "phys_runs.csv")
    R = R[(R.err.isna()) & R.stage.str.startswith("mc")].reset_index(drop=True)
    X = np.array([[P.to_campaign(str(r.style), {v: getattr(r, v) for v in P.PV})[c] for c in C.VARS]
                  for r in R.itertuples()])
    return R, X


def load_rev():
    with open(OUT / "gp_model_rev.pkl", "rb") as fh:
        return pickle.load(fh)


def main():
    A = p4_uq.load()
    tr, ca, te = (A[A.set == s] for s in ("train", "cal", "test"))
    R, Xp = phys_table()
    hold = (np.arange(len(R)) % 4) == 3
    Xtr = np.vstack([tr[C.VARS].values, Xp[~hold]])
    Ltr = np.concatenate([tr.L_nH.values, R.L_nH.values[~hold]])
    sur = p4_uq.Surrogate().fit(Xtr, Ltr)
    sur.calibrate(ca[C.VARS].values, ca.L_nH.values)
    rows = []
    for name, X, L in (("train", Xtr, Ltr), ("cal", ca[C.VARS].values, ca.L_nH.values),
                       ("test", te[C.VARS].values, te.L_nH.values),
                       ("phys_holdout", Xp[hold], R.L_nH.values[hold])):
        lo, mid, hi = sur.interval(X, 0.05)
        e = 100 * (mid / L - 1)
        rows.append(dict(set=name, n=len(L), rmse_pct=float(np.sqrt(np.mean(e ** 2))),
                         max_abs_pct=float(np.abs(e).max()), cov95=float(np.mean((L >= lo) & (L <= hi)))))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "gp_rev_accuracy.csv", index=False)
    print(S.round(3).to_string(), "\nq:", sur.q, "\nkernel:", sur.gp.kernel_, flush=True)
    with open(OUT / "gp_model_rev.pkl", "wb") as fh:
        pickle.dump(sur, fh)


if __name__ == "__main__":
    main()
