"""Revision 2: leave-one-board-out (LOBO) cross-validation of the circuit calibration.

The first calibration used the three optimal-family boards only (cal_predictive.csv): its 95 % band holds
5 of 8 boards.  Here each of the eight boards is predicted from a posterior calibrated on the other seven
(same grid, flat priors, ESL marginalised, overshoot and dv/dt likelihoods with unknown sigma).
Two predictive bands are compared:
  plug-in : grid-point prediction + N(0, s^2), s = RMS calibration residual of that grid point
            (as in p11, ignores the uncertainty of s)
  full    : sigma^2 drawn from its Jeffreys posterior SSE / chi2(n) at that grid point (Student-t predictive)
Also: posterior 90 % intervals of the device-level (unfiltered) overshoot, dv/dt and ring frequency of
every board, from the all-board posterior.
Output: results/revision/cal_lobo.csv, cal_device_intervals.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
KEYS = ["r_pullup", "tau_ps", "bw_MHz", "esl_f"]


def loglik(g):
    out = 0.0
    for q in ("os", "dv"):
        e = (g[f"{q}_p"] - g[f"{q}_meas"]).dropna().values
        if len(e):
            out += -len(e) / 2 * np.log(np.sum(e ** 2) + 1e-12)
    return out


def main():
    G = pd.read_csv(OUT / "cal_grid.csv").replace([np.inf], np.nan)
    G["bw_MHz"] = G.bw_MHz.fillna(np.inf)
    G["board"] = G.family + " " + G.design
    rng = np.random.default_rng(5)
    rows = []
    for b in sorted(G.board.unique()):
        cal = G[G.board != b]
        P = cal.groupby(KEYS).apply(loglik).rename("logp").reset_index()
        P["w"] = np.exp(P.logp - P.logp.max())
        P["w"] /= P.w.sum()
        calk = cal.set_index(KEYS)
        tgt = G[G.board == b].set_index(KEYS)
        idx = rng.choice(len(P), size=4000, p=P.w.values)
        plug, full, mu_s = [], [], []
        for i in idx:
            k = tuple(P.iloc[i][c] for c in KEYS)
            mu = tgt.os_p.get(k, np.nan)
            e = (calk.loc[k].os_p - calk.loc[k].os_meas).dropna().values
            n, sse = len(e), np.sum(e ** 2)
            plug.append(mu + np.sqrt(sse / n) * rng.standard_normal())
            full.append(mu + np.sqrt(sse / rng.chisquare(n)) * rng.standard_normal())
            mu_s.append(mu)
        plug, full, mu_s = (np.array(a)[np.isfinite(a)] for a in (plug, full, mu_s))
        m = P.groupby(["r_pullup", "tau_ps", "bw_MHz"]).w.sum().idxmax()
        os_meas = float(G[G.board == b].os_meas.iloc[0])
        rows.append(dict(board=b, os_meas=os_meas, post_median=np.median(mu_s),
                         mode=f"{m[0]:g} ohm/{m[1]:g} ps/{m[2]:g} MHz",
                         plug_lo=np.percentile(plug, 2.5), plug_hi=np.percentile(plug, 97.5),
                         full_lo=np.percentile(full, 2.5), full_hi=np.percentile(full, 97.5)))
    L = pd.DataFrame(rows)
    L["err"] = L.post_median - L.os_meas
    L["in_plug"] = (L.os_meas >= L.plug_lo) & (L.os_meas <= L.plug_hi)
    L["in_full"] = (L.os_meas >= L.full_lo) & (L.os_meas <= L.full_hi)
    L.to_csv(OUT / "cal_lobo.csv", index=False)
    pd.set_option("display.width", 220)
    print(L.round(1).to_string())
    print("LOBO MAE", L.err.abs().mean().round(2), "RMS", np.sqrt((L.err ** 2).mean()).round(2),
          "| inside plug-in", int(L.in_plug.sum()), "/ 8 | inside full", int(L.in_full.sum()), "/ 8")

    # device-level intervals from the all-board posterior
    P = G.groupby(KEYS).apply(loglik).rename("logp").reset_index()
    P["w"] = np.exp(P.logp - P.logp.max())
    P["w"] /= P.w.sum()
    U = G[~np.isfinite(G.bw_MHz)].drop(columns="bw_MHz")
    pk = ["r_pullup", "tau_ps", "esl_f"]
    W = P.groupby(pk).w.sum().rename("w").reset_index()        # bandwidth does not act on the device level
    out = []
    for b, g in U.groupby("board"):
        g = g.merge(W, on=pk)
        for q in ("os_p", "dv_p", "f_ring"):
            g = g[np.isfinite(g[q])]
            o = np.argsort(g[q].values)
            v, c = g[q].values[o], np.cumsum(g.w.values[o])
            c /= c[-1]
            out.append(dict(board=b, quantity=q, p05=np.interp(0.05, c, v), p50=np.interp(0.5, c, v),
                            p95=np.interp(0.95, c, v)))
    I = pd.DataFrame(out)
    I.to_csv(OUT / "cal_device_intervals.csv", index=False)
    print(I.round(2).pivot(index="board", columns="quantity", values=["p05", "p50", "p95"]).to_string())


if __name__ == "__main__":
    main()
