"""Revision: direct FastHenry verification of the selected Pareto designs under the physical tolerance model,
120 samples per design (the first submission used 24, which cannot verify a 95th percentile).

Distribution-free check: with n = 120 i.i.d. runs, the k-th order statistic is an upper confidence bound on
the 95th percentile; and if the true 95th percentile exceeded the predicted bound, the chance that at most
j runs exceed the bound is a binomial tail (reported as p-value).
For n = 120 the bound is the 119th order statistic (confidence 98.4 % for i.i.d. runs).  The runs here are one
scrambled Sobol sequence shared by the three designs, so the stated confidence is approximate.
Output: results/revision/verify120_runs.csv, verify120.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, qmc

sys.path.insert(0, str(Path(__file__).parent))
import fhrun  # noqa: E402
import geom  # noqa: E402
import layouts  # noqa: E402
import p10_physical as P  # noqa: E402
import p4_campaign as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
RAW = ROOT / "results" / "raw" / "revision_verify"
N = 120


def job(a):
    pick, design, style, i, x = a
    d = P.to_campaign(style, x, design=design)
    p = replace(C.params(d), rot_deg=x["rot_deg"], bump_tilt=x["bump_tilt"], etch=x["etch"])
    base = dict(pick=pick, idx=i, **x, **{f"x_{k}": v for k, v in d.items()})
    try:
        r = fhrun.run(geom.to_fasthenry(layouts.build(p), (1e8, 1e8), max_fil_w=C.FW, nh=C.NH),
                      RAW / f"{pick}_{i:04d}", timeout=1800)
        return dict(base, L_nH=r["L"][0] * 1e9, err="")
    except Exception as ex:
        return dict(base, err=str(ex)[:200])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    picks = pd.read_csv(ROOT / "results" / "phase5" / "picks.csv")
    U = qmc.Sobol(len(P.PV), scramble=True, seed=211).random(N)
    jobs = []
    for r in picks.itertuples():
        design = dict(d1=r.d1, n_via=r.n_via, l_vin=r.l_vin, l_sw=r.l_sw, l_gnd=r.l_gnd)
        style = {0.076: "1080", 0.099: "3313", 0.116: "2116", 0.210: "7628"}[round(r.d1, 3)]
        for i, u in enumerate(U):
            jobs.append((r.pick, design, style, i, dict(zip(P.PV, P.PLO + u * (P.PHI - P.PLO)))))
    f = OUT / "verify120_runs.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame()
    done = set() if prev.empty else {(r.pick, r.idx) for r in prev[prev.err.isna()].itertuples()}
    rows = [] if prev.empty else prev[prev.err.isna()].to_dict("records")
    todo = [j for j in jobs if (j[0], j[3]) not in done]
    print("jobs:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(job, todo)):
            rows.append(r)
            if k % 16 == 0:
                pd.DataFrame(rows).to_csv(f, index=False)
                print(k + 1, "/", len(todo), r.get("L_nH"), r.get("err"), flush=True)
    V = pd.DataFrame(rows)
    V.to_csv(f, index=False)
    summarize(V)
    print("DONE", flush=True)


def summarize(V=None):
    import p5_opt
    import p12_uq_revision as Q
    V = pd.read_csv(OUT / "verify120_runs.csv") if V is None else V
    V = V[V.err.isna() | (V.err.astype(str) == "")]
    import p15_refit
    sur0 = p5_opt.load_sur()
    sur = p15_refit.load_rev() if (OUT / "gp_model_rev.pkl").exists() else sur0
    picks = pd.read_csv(ROOT / "results" / "phase5" / "picks.csv")
    rng = np.random.default_rng(31)
    Ut = Q.sample(4096, rng)
    rows = []
    for r in picks.itertuples():
        v = V[V.pick == r.pick].L_nH.values
        n = len(v)
        design = dict(d1=r.d1, n_via=r.n_via, l_vin=r.l_vin, l_sw=r.l_sw, l_gnd=r.l_gnd)
        style = {0.076: "1080", 0.099: "3313", 0.116: "2116", 0.210: "7628"}[round(r.d1, 3)]
        mu, sd = sur.predict(Q.X_phys(style, Ut, design=design))
        L95 = float(np.percentile(np.exp(mu + sur.q[0.05] * sd), 95))
        L95_point = float(np.percentile(np.exp(mu), 95))
        mu0, sd0 = sur0.predict(Q.X_phys(style, Ut, design=design))
        L95_orig = float(np.percentile(np.exp(mu0 + sur0.q[0.05] * sd0), 95))
        # distribution-free 95 %-confidence upper bound on the 95th percentile: smallest k with
        # P(Bin(n, 0.95) < k) >= 0.95
        k = int(np.searchsorted(binom.cdf(np.arange(n + 1), n, 0.95), 0.95)) + 1
        ub = float(np.sort(v)[min(k, n) - 1])
        j = int(np.sum(v > L95))
        X = np.array([[row[f"x_{c}"] for c in C.VARS] for _, row in V[V.pick == r.pick].iterrows()])
        lo, mid, hi = sur.interval(X, 0.05)
        rows.append(dict(pick=r.pick, n=n, fh_mean=v.mean(), fh_p95=np.percentile(v, 95), fh_max=v.max(),
                         fh_p95_ucb95=ub, ucb_order_stat=k, L95_robust_pred=L95, L95_point_pred=L95_point, L95_robust_pred_orig_gp=L95_orig,
                         n_above_orig=int(np.sum(v > L95_orig)),
                         n_above_pred=j, p_value_if_q95_above_pred=float(binom.cdf(j, n, 0.05)),
                         conformal_cov=float(np.mean((v >= lo) & (v <= hi))),
                         gp_rmse_pct=float(100 * np.sqrt(np.mean((mid / v - 1) ** 2)))))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "verify120.csv", index=False)
    print(S.round(4).to_string(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summarize()
    else:
        main()
