"""Revision: variance decomposition from the direct FastHenry runs alone (no surrogate).

Answers the question whether the small sensitivity indices are resolved: the surrogate test error
(about 0.5 %) is larger than the effect of several variables, so each share is also estimated from the
solver runs themselves.

(a) OAT     : one-at-a-time effects at the nominal 3313 design, low-to-high change of L in percent.
              These resolve effects far below the surrogate error (the solver is deterministic and the
              mesh is fixed, so a run-to-run difference of 0.01 % is real).
(b) additive: per prepreg style, log L is fitted with a per-variable quadratic (1 + 2 x 10 terms) on the
              Sobol samples.  For independent inputs the variance of each fitted term divided by the
              variance of log L is that variable's first-order index; 1 - R^2 is what the additive model
              misses (interactions + higher order).  Bootstrap (2000 resamples) gives 95 % intervals.
              An F-test against the model with all pairwise products checks for interactions.
(c) spread  : empirical mean, standard deviation and 2.5/97.5 % quantiles of the direct runs.
Output: results/revision/oat_effects.csv, direct_shares.csv, direct_spread.csv
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as fdist

sys.path.insert(0, str(Path(__file__).parent))
import p10_physical as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"


def design(U, pairs=False):
    cols = [np.ones(len(U))]
    for j in range(U.shape[1]):
        cols += [U[:, j] - 0.5, (U[:, j] - 0.5) ** 2 - 1 / 12]
    if pairs:
        for a, b in combinations(range(U.shape[1]), 2):
            cols.append((U[:, a] - 0.5) * (U[:, b] - 0.5))
    return np.column_stack(cols)


def shares(U, y):
    X = design(U)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    vy = np.var(y)
    s = [np.var(X[:, 1 + 2 * j:3 + 2 * j] @ beta[1 + 2 * j:3 + 2 * j]) / vy for j in range(U.shape[1])]
    r2 = 1 - np.var(y - X @ beta) / vy
    return np.array(s), r2, X, beta


def main():
    R = pd.read_csv(OUT / "phys_runs.csv")
    R = R[R.err.fillna("") == ""]
    span = P.PHI - P.PLO
    # (a) OAT
    O = R[R.stage == "oat"].sort_values("idx")
    L0 = float(O[O.idx == 0].L_nH.iloc[0])
    rows = []
    for j, v in enumerate(P.PV):
        d = O[O.idx.between(1 + 4 * j, 4 + 4 * j)].sort_values(v)
        lo, hi = d.L_nH.iloc[0], d.L_nH.iloc[-1]
        # variance of L under the uniform distribution, from the 5 OAT points (centre included) by a quadratic
        xs = np.concatenate([[(P.PNOM[j] - P.PLO[j]) / span[j]], (d[v].values - P.PLO[j]) / span[j]])
        ys = np.concatenate([[L0], d.L_nH.values])
        c = np.polyfit(xs, ys, 2)
        g = np.polyval(c, np.linspace(0, 1, 2001))
        rows.append(dict(var=v, low=P.PLO[j], high=P.PHI[j], L_low=lo, L_high=hi,
                         effect_pct=100 * (hi - lo) / L0, oat_sd_pct=100 * g.std() / L0))
    A = pd.DataFrame(rows)
    A["oat_share"] = A.oat_sd_pct ** 2 / (A.oat_sd_pct ** 2).sum()
    A.to_csv(OUT / "oat_effects.csv", index=False)
    print(f"nominal L = {L0:.5f} nH\n", A.round(5).to_string(), flush=True)

    # (b) additive decomposition with bootstrap, (c) spread
    rng = np.random.default_rng(7)
    srows, prow = [], []
    for st, d in R[R.stage.str.startswith("mc")].groupby("style"):
        U = (d[P.PV].values - P.PLO) / span
        y = np.log(d.L_nH.values)
        s, r2, X, _ = shares(U, y)
        B = np.array([shares(U[i], y[i])[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))])
        Xp = design(U, pairs=True)
        rss0 = np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2)
        rss1 = np.sum((y - Xp @ np.linalg.lstsq(Xp, y, rcond=None)[0]) ** 2)
        df1, df2 = Xp.shape[1] - X.shape[1], len(y) - Xp.shape[1]
        p_int = float(1 - fdist.cdf(((rss0 - rss1) / df1) / (rss1 / df2), df1, df2)) if df2 > 0 else np.nan
        for j, v in enumerate(P.PV):
            srows.append(dict(style=st, var=v, share=s[j], lo95=np.percentile(B[:, j], 2.5),
                              hi95=np.percentile(B[:, j], 97.5)))
        L = d.L_nH.values
        prow.append(dict(style=st, n=len(L), mean=L.mean(), sd=L.std(ddof=1), p2_5=np.percentile(L, 2.5),
                         p97_5=np.percentile(L, 97.5),
                         half95_pct=100 * (np.percentile(L, 97.5) - np.percentile(L, 2.5)) / 2 / np.median(L),
                         additive_R2=r2, interaction_p=p_int,
                         resid_sd_pct=100 * np.sqrt((1 - r2) * np.var(y))))
    S = pd.DataFrame(srows)
    S.to_csv(OUT / "direct_shares.csv", index=False)
    Pd = pd.DataFrame(prow)
    Pd.to_csv(OUT / "direct_spread.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.pivot(index="var", columns="style", values="share").round(4).to_string())
    print(S.round(4).to_string())
    print(Pd.round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
