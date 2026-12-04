"""Revision 3: is the layout RANKING robust to the calibration uncertainty?

The circuit model is used to compare layouts, not to predict absolute overshoot.  Over the all-board
posterior of p20 (flat priors, Jeffreys sigma, ESL marginalised), this script computes for every grid point
  * the Kendall rank correlation between predicted (filtered, as measured) and measured overshoot of the
    eight boards, and the fraction of the 28 board pairs ordered as measured;
  * at device level (unfiltered), whether the optimal loop has a lower overshoot than the lateral and the
    vertical loop on the same board thickness;
and reports posterior-weighted summaries.  It also checks the 100 V device comparison: is the vertical loop's
peak higher than the optimal loop's for every device model (datasheet-derived, vendor), drive and Tj?
Output: results/revision/ranking.csv (posterior summaries), ranking_devices.csv
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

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
    P = G.groupby(KEYS).apply(loglik).rename("logp").reset_index()
    P["w"] = np.exp(P.logp - P.logp.max())
    P["w"] /= P.w.sum()
    meas = G.groupby("board").os_meas.first()
    pairs = list(combinations(sorted(meas.index), 2))
    rows = []
    for _, p in P.iterrows():
        g = G[(G.r_pullup == p.r_pullup) & (G.tau_ps == p.tau_ps) & (G.bw_MHz == p.bw_MHz) & (G.esl_f == p.esl_f)]
        pred = g.set_index("board").os_p.reindex(meas.index)
        if pred.isna().any():
            continue
        tau = kendalltau(pred.values, meas.values).statistic
        conc = np.mean([np.sign(pred[a] - pred[b]) == np.sign(meas[a] - meas[b]) for a, b in pairs])
        rows.append(dict(w=p.w, tau=tau, concordant=conc))
    R = pd.DataFrame(rows)
    R["w"] /= R.w.sum()

    # device level: unfiltered grid points, weights summed over bandwidth
    U = G[~np.isfinite(G.bw_MHz)]
    W = P.groupby(["r_pullup", "tau_ps", "esl_f"]).w.sum()
    dev = {}
    for th, fams in (("31", ("optimal", "lateral", "vertical")), ("62", ("optimal", "lateral", "vertical"))):
        for other in fams[1:]:
            ok, wt = 0.0, 0.0
            for k, g in U.groupby(["r_pullup", "tau_ps", "esl_f"]):
                gi = g.set_index("board").os_p
                a = [b for b in gi.index if b.startswith("optimal " + th)]
                o = [b for b in gi.index if b.startswith(other + " " + th)]
                if not a or not o:
                    continue
                w = W.get(k, 0.0)
                ok += w * float(np.all([gi[x] < gi[y] for x in a for y in o]))
                wt += w
            if wt > 0:
                dev[f"P(optimal<{other}, {th} mil, device level)"] = ok / wt
    out = {"posterior mean Kendall tau (8 boards)": np.sum(R.w * R.tau),
           "posterior P(tau > 0.5)": np.sum(R.w * (R.tau > 0.5)),
           "posterior mean fraction of 28 pairs ordered as measured": np.sum(R.w * R.concordant),
           "worst grid point (w > 1e-3): fraction ordered": R[R.w > 1e-3].concordant.min(), **dev}
    S = pd.Series(out, name="value")
    S.to_csv(OUT / "ranking.csv")
    print(S.round(3).to_string())

    # 100 V devices: vertical peak above optimal peak for every model / drive / Tj?
    V = pd.read_csv(OUT / "vendor_switching.csv")
    vin = V.device.map({"EPC2015C": 12.0, "EPC2218": 48.0, "EPC2302": 48.0})
    rows = []
    for model, col in (("vendor", "overshoot_pct"), ("datasheet", "overshoot_pct_ours")):
        V["peak"] = vin * (1 + V[col] / 100)
        for (tj, d, drv), g in V.groupby(["Tj", "device", "drive"]):
            opt = g[(g.family == "optimal")].peak.max()
            ver = g[(g.family == "vertical")].peak.min()
            rows.append(dict(model=model, Tj=tj, device=d, drive=drv, opt_peak_max=opt, vert_peak_min=ver,
                             vertical_higher=bool(ver > opt), margin_V=ver - opt))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "ranking_devices.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.round(2).to_string())
    print("vertical above optimal in", int(D.vertical_higher.sum()), "of", len(D), "model/drive/Tj cases")


if __name__ == "__main__":
    main()
