"""Revision 2: are the variance shares robust to the assumed tolerance distributions?

The baseline (p10/p16) treats all ten manufacturing variables as independent and uniform over their limits.
Several limits are assumptions.  This script tests the main conclusion (resin content and bump height
dominate, copper thickness is irrelevant) under alternative distributions.

Direct FastHenry scenarios (3313 prepreg, nominal layout, 128 scrambled-Sobol samples each), which go
beyond the baseline limits and therefore cannot be obtained from the baseline fit:
  asm2x : all ASSUMED ranges doubled - copper thickness x[0.8,1.2] (outer and inner), rho2 0.6-1.0,
          die offset +-0.15 mm, rotation +-2 deg, bump-height difference +-40 um.  Etch undercut stays
          0-35 um per edge (35 um = one copper thickness, etch factor 1, already a physical bound).
          Published ranges (resin content, hole, bump) unchanged.
  bump2x: bump (standoff) 60-140 um instead of 80-120 um, e.g. a wider post-reflow collapse; rest baseline.
Re-weighted scenarios (within the baseline limits, all three prepregs, from the baseline direct runs):
  normal3s : every variable truncated normal, limits = +-3 sigma (process-capability reading of a limit)
  normal2s : every variable truncated normal, limits = +-2 sigma
  bump_half: bump 90-110 um uniform (a tighter measured standoff), rest uniform
  rc_normal: resin content normal (limits = 3 sigma), rest uniform
For these the per-variable quadratic additive model of p16 (R^2 0.988-0.996, fitted inside the limits) is
integrated exactly over the new marginal; independence keeps the first-order shares additive.
Output: results/revision/tolsens_runs.csv, tolsens_shares.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc, truncnorm

sys.path.insert(0, str(Path(__file__).parent))
import p10_physical as P  # noqa: E402
import p16_decompose as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
RUNS = OUT / "tolsens_runs.csv"


def limits(scen):
    lo, hi = P.PLO.copy(), P.PHI.copy()
    ix = {v: j for j, v in enumerate(P.PV)}
    if scen == "asm2x":
        for v in ("t_cu", "t_cuin"):
            lo[ix[v]], hi[ix[v]] = 0.8, 1.2
        lo[ix["rho2"]] = 0.6
        for v in ("dx_die", "rot_deg", "bump_tilt"):
            lo[ix[v]], hi[ix[v]] = 2 * P.PLO[ix[v]], 2 * P.PHI[ix[v]]
    elif scen == "bump2x":
        lo[ix["bump"]], hi[ix["bump"]] = 0.060, 0.140
    return lo, hi


def jobs():
    out = []
    for scen, seed in (("asm2x", 301), ("bump2x", 302)):
        lo, hi = limits(scen)
        U = qmc.Sobol(len(P.PV), scramble=True, seed=seed).random(128)
        for i, u in enumerate(U):
            out.append((scen, i, "3313", dict(zip(P.PV, lo + u * (hi - lo)))))
    return out


def run():
    prev = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame()
    ok = prev[prev.err.fillna("") == ""] if not prev.empty else prev
    done = set() if prev.empty else {(r.stage, r.idx) for r in ok.itertuples()}
    todo = [j for j in jobs() if (j[0], j[1]) not in done]
    rows = [] if prev.empty else ok.to_dict("records")
    print("jobs to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for k, r in enumerate(ex.map(P.job, todo)):
            rows.append(r)
            if k % 12 == 0 or k == len(todo) - 1:
                pd.DataFrame(rows).to_csv(RUNS, index=False)
                print(k + 1, "/", len(todo), r["stage"], r.get("L_nH"), r.get("err"), flush=True)
    pd.DataFrame(rows).to_csv(RUNS, index=False)
    print("RUNS DONE", flush=True)


def _quad_moments(c1, c2, pdf_u):
    """variance of c1 (u-.5) + c2 ((u-.5)^2 - 1/12) for u with density pdf_u on [0,1] (numerical)."""
    u = np.linspace(0, 1, 4001)
    w = pdf_u(u)
    w = w / np.trapezoid(w, u)
    g = c1 * (u - 0.5) + c2 * ((u - 0.5) ** 2 - 1 / 12)
    m = np.trapezoid(w * g, u)
    return np.trapezoid(w * (g - m) ** 2, u)


def reweighted(R):
    span = P.PHI - P.PLO
    tn = lambda k: (lambda u: truncnorm.pdf((u - 0.5) * 2 * k, -k, k))  # noqa: E731  limits = +-k sigma
    flat = lambda u: np.ones_like(u)  # noqa: E731
    rows = []
    for st, d in R[R.stage.str.startswith("mc")].groupby("style"):
        U = (d[P.PV].values - P.PLO) / span
        y = np.log(d.L_nH.values)
        s0, r2, X, beta = D.shares(U, y)
        resid = np.var(y - X @ beta)
        jb = P.PV.index("bump")
        jr = P.PV.index("rc")
        for scen in ("uniform", "normal3s", "normal2s", "bump_half", "rc_normal"):
            v = []
            for j in range(len(P.PV)):
                c1, c2 = beta[1 + 2 * j], beta[2 + 2 * j]
                if scen in ("normal3s", "normal2s"):
                    pdf = tn(3.0 if scen == "normal3s" else 2.0)
                elif scen == "rc_normal" and j == jr:
                    pdf = tn(3.0)
                elif scen == "bump_half" and j == jb:
                    pdf = lambda u: ((u >= 0.25) & (u <= 0.75)).astype(float)  # noqa: E731
                else:
                    pdf = flat
                v.append(_quad_moments(c1, c2, pdf))
            v = np.array(v)
            tot = v.sum() + resid
            sd = np.sqrt(tot)
            rows.append(dict(style=st, scenario=scen, method="reweighted", sd_pct=100 * sd,
                             half95_pct=100 * 1.96 * sd, **{f"s_{p}": v[j] / tot for j, p in enumerate(P.PV)}))
    return rows


def direct(T):
    rows = []
    for scen, d in T.groupby("stage"):
        lo, hi = limits(scen)
        U = (d[P.PV].values - lo) / (hi - lo)
        y = np.log(d.L_nH.values)
        s, r2, X, beta = D.shares(U, y)
        rng = np.random.default_rng(11)
        B = np.array([D.shares(U[i], y[i])[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))])
        L = d.L_nH.values
        top2 = B[:, P.PV.index("rc")] + B[:, P.PV.index("bump")]
        rows.append(dict(style="3313", scenario=scen, method=f"direct n={len(L)}", sd_pct=100 * np.std(y, ddof=1),
                         half95_pct=100 * (np.percentile(L, 97.5) - np.percentile(L, 2.5)) / 2 / np.median(L),
                         R2=r2, top2_lo95=np.percentile(top2, 2.5), top2_hi95=np.percentile(top2, 97.5),
                         **{f"s_{p}": s[j] for j, p in enumerate(P.PV)}))
    return rows


def analyse():
    R = pd.read_csv(OUT / "phys_runs.csv")
    R = R[R.err.fillna("") == ""]
    rows = reweighted(R)
    if RUNS.exists():
        T = pd.read_csv(RUNS)
        T = T[T.err.fillna("") == ""]
        rows += direct(T)
    S = pd.DataFrame(rows)
    S["s_rc_bump"] = S.s_rc + S.s_bump
    S["s_cu"] = S.s_t_cu + S.s_t_cuin
    S.to_csv(OUT / "tolsens_shares.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["style", "scenario", "method", "half95_pct", "s_rc", "s_bump", "s_rc_bump", "s_cu", "s_dx_die",
            "s_rho2", "s_etch", "s_hole", "s_rot_deg", "s_bump_tilt"] + [c for c in ("R2", "top2_lo95", "top2_hi95")
                                                                        if c in S]
    print(S[cols].round(4).to_string(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
    analyse()
