"""Revision: circuit model with a load-current-free damping term, Bayesian calibration, and
propagation of fabrication tolerances to switching metrics.

Why: the first submission lumped all high-frequency damping into a series loop resistance R_damp
(calibrated 0.1 ohm).  That resistor also carries the load current, so it drops 2 V at 20 A and 4 V at
40 A: the switch node settles below VIN and the overshoot falls with load current -- the 'stronger drive
lowers overshoot' anomaly of the stress case (it is the 40 A, not the 1 ohm drive).  Here
  * the loop resistance is the extracted copper resistance at 100 MHz (+ MLCC ESR), and
  * damping is a constant-time-constant output-capacitance loss: Coss(V) of both devices in series with
    tau_oss / Coss(V) (spice_sim.Bench.tau_oss), which carries no load current.
Unknowns: gate pull-up r_pullup and tau_oss.  The assumed MLCC ESL is a nuisance parameter
(factor 0.7-1.3 on 0.35 nH per 0402).

Stages
  grid      : every measured board on r_pullup x tau_oss x ESL factor (resume-safe)
  calibrate : (i) point calibration on the optimal family (ESL nominal) and leave-one-family-out;
              (ii) Bayesian posterior on the grid, Gaussian overshoot likelihood with unknown sigma
              (Jeffreys prior, integrated out: p ~ SSE^(-n/2)), flat priors on the grid, ESL factor
              marginalised; posterior-predictive overshoot of the hold-out boards.
Outputs: results/revision/cal_grid.csv, calibration.json, cal_validation.csv, cal_posterior.csv
"""
from __future__ import annotations

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import spice_sim as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
RUP = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
TAU = [0.0, 50e-12, 150e-12]
ESLF = [0.7, 1.0, 1.3]
BW = [100e6, 150e6, 200e6, 300e6, 400e6, 500e6, 700e6, 1000e6, np.inf]   # measurement-chain bandwidth (Hz)
N_CAPS = {"optimal": 4, "vertical": 4, "lateral": 2}
ESL_0402 = 0.35e-9
DT = 5e-12
WAVE = ROOT / "results" / "raw" / "revision_waves"


def boards():
    """Measured boards with the copper L and R at 100 MHz from the (stackup-corrected) WP010 sweep."""
    import circuit_validation as cv
    B = pd.read_csv(ROOT / "results" / "tables" / "circuit_validation.csv")
    B = B[["family", "design", "os_meas", "dv_meas"]].copy()
    sweep = pd.read_csv(ROOT / "results" / "tables" / "epc_sweep_hf.csv")
    LR = [cv.our_L(sweep, r.family, *map(int, r.design.split("/"))) for r in B.itertuples()]
    B["L_cu_nH"], B["R_cu_mohm"] = [x[0] for x in LR], [x[1] for x in LR]
    return B


def gauss_filter(v, bw):
    """Gaussian measurement-chain response with -3 dB bandwidth bw (10-90 % rise 0.34/bw), on a DT grid."""
    if not np.isfinite(bw):
        return v
    sig = 0.1325 / bw / DT
    k = np.arange(-int(6 * sig) - 1, int(6 * sig) + 2)
    h = np.exp(-0.5 * (k / sig) ** 2)
    h /= h.sum()
    vp = np.concatenate([np.full(len(k), v[0]), v, np.full(len(k), v[-1])])
    return np.convolve(vp, h, mode="same")[len(k):-len(k)]


def wave_metrics(t, v, vin=12.0, t_on=15e-9):
    m = ss.metrics(t, v, np.zeros_like(v), vin, t_on)
    return m["overshoot_pct"], m["dvdt_V_per_ns"], m["f_ring"]


def sim(a):
    L, R, rup, tau, tag = a
    f = WAVE / f"{tag}.npy"
    if not f.exists():
        for _ in range(2):
            try:
                o = ss.run_bench(ss.Bench(L_loop=L, R_loop=R, r_pullup=rup, tau_oss=tau, t_stop=150e-9))
                t = np.arange(0, 150e-9, DT)
                tt, idx = np.unique(o["t"], return_index=True)
                np.save(f, np.interp(t, tt, o["vsw"][idx]).astype(np.float32))
                break
            except Exception:
                continue
    if not f.exists():
        return [(np.nan,) * 3] * len(BW)
    v = np.load(f).astype(float)
    t = np.arange(len(v)) * DT
    return [wave_metrics(t, gauss_filter(v, bw)) for bw in BW]


def grid():
    OUT.mkdir(parents=True, exist_ok=True)
    WAVE.mkdir(parents=True, exist_ok=True)
    B = boards()
    jobs, meta = [], []
    for a, b, c in itertools.product(RUP, TAU, ESLF):
        for r in B.itertuples():
            tag = f"{r.family}_{r.design.replace('/', '-')}_r{a:g}_t{b * 1e12:g}_e{c:g}"
            jobs.append((r.L_cu_nH * 1e-9 + c * ESL_0402 / N_CAPS[r.family], r.R_cu_mohm * 1e-3, a, b, tag))
            meta.append(dict(r_pullup=a, tau_ps=b * 1e12, esl_f=c, family=r.family, design=r.design,
                             os_meas=r.os_meas, dv_meas=r.dv_meas))
    print("sims:", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for n, (m, res) in enumerate(zip(meta, ex.map(sim, jobs, chunksize=2))):
            for bw, x in zip(BW, res):
                rows.append(dict(m, bw_MHz=bw / 1e6, os_p=x[0], dv_p=x[1], f_ring=x[2]))
            if n % 50 == 0:
                print(n + 1, "/", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cal_grid.csv", index=False)


KEYS = ["r_pullup", "tau_ps", "bw_MHz", "esl_f"]


def _cost(g):
    e = list((g.os_p - g.os_meas).dropna() / 10.0) + list((g.dv_p - g.dv_meas).dropna() / 1.0)
    return float(np.sqrt(np.mean(np.square(e)))) if e else np.nan


def _loglik(g):
    """Gaussian likelihood with unknown sigma per quantity, Jeffreys prior integrated out."""
    out = 0.0
    for q in ("os", "dv"):
        e = (g[f"{q}_p"] - g[f"{q}_meas"]).dropna().values
        if len(e):
            out += -len(e) / 2 * np.log(np.sum(e ** 2) + 1e-12)
    return out


def calibrate():
    G = pd.read_csv(OUT / "cal_grid.csv").replace([np.inf], np.nan)
    G["bw_MHz"] = G.bw_MHz.fillna(np.inf)
    out = {}
    g1 = G[G.esl_f == 1.0]
    pkeys = ["r_pullup", "tau_ps", "bw_MHz"]
    # ---- (i) point calibration (ESL nominal) + leave-one-family-out, two objectives
    lofo = []
    for fam in ("optimal", "lateral", "vertical"):
        for obj in ("overshoot+dvdt", "overshoot"):
            gg = g1 if obj == "overshoot+dvdt" else g1.assign(dv_meas=np.nan)
            c = gg[gg.family == fam].groupby(pkeys).apply(_cost)
            k = c.idxmin()
            h = g1.set_index(pkeys).loc[k]
            h = h[h.family != fam]
            lofo.append(dict(calibration_family=fam, objective=obj, r_pullup=k[0], tau_ps=k[1], bw_MHz=k[2],
                             cal_cost=c.min(), holdout_os_MAE=float(np.mean(np.abs(h.os_p - h.os_meas))),
                             holdout_dv_MAE=float(np.nanmean(np.abs(h.dv_p - h.dv_meas)))))
    L = pd.DataFrame(lofo)
    L.to_csv(OUT / "cal_lofo.csv", index=False)
    print(L.round(3).to_string(), flush=True)
    # downstream point: mode of the optimal-family posterior with the capacitor ESL marginalised (the
    # least-squares optimum of the combined objective sits at the 1-Ohm grid edge; the posterior mode,
    # 2 Ohm, matches the 2.1-Ohm pull-up of the LM5113 driver on the EPC boards)
    Po = G[G.family == "optimal"].groupby(KEYS).apply(_loglik).rename("logp").reset_index()
    Po["w"] = np.exp(Po.logp - Po.logp.max())
    m = Po.groupby(pkeys).w.sum().idxmax()
    best = pd.Series(dict(r_pullup=m[0], tau_ps=m[1], bw_MHz=m[2]))
    k = (best.r_pullup, best.tau_ps, best.bw_MHz)
    V = g1.set_index(pkeys).loc[k].reset_index()
    V["role"] = np.where(V.family == "optimal", "calibration", "hold-out")
    unc = g1[(g1.r_pullup == 3.0) & (g1.tau_ps == 0) & ~np.isfinite(g1.bw_MHz)].set_index(["family", "design"])
    V["os_uncal"] = [unc.os_p.get((r.family, r.design), np.nan) for r in V.itertuples()]
    V["os_true"] = [g1[(g1.r_pullup == best.r_pullup) & (g1.tau_ps == best.tau_ps) & ~np.isfinite(g1.bw_MHz)
                       & (g1.family == r.family) & (g1.design == r.design)].os_p.iloc[0] for r in V.itertuples()]
    V.to_csv(OUT / "cal_validation.csv", index=False)
    print(V[["family", "design", "role", "os_meas", "os_p", "os_true", "os_uncal", "dv_meas", "dv_p", "f_ring"]]
          .round(2).to_string(), flush=True)
    out["point"] = dict(r_pullup=float(best.r_pullup), tau_oss=float(best.tau_ps) * 1e-12, bw_Hz=float(best.bw_MHz) * 1e6)
    # ---- (ii) Bayesian posterior, flat priors on the grid, ESL marginalised
    for name, fams in (("optimal", ["optimal"]), ("all", ["optimal", "lateral", "vertical"])):
        P = G[G.family.isin(fams)].groupby(KEYS).apply(_loglik).rename("logp").reset_index()
        P["w"] = np.exp(P.logp - P.logp.max())
        P["w"] /= P.w.sum()
        P.to_csv(OUT / f"cal_posterior_{name}.csv", index=False)
        print(f"--- posterior ({name}) marginals", flush=True)
        for kk in KEYS:
            print(kk, P.groupby(kk).w.sum().round(3).to_dict(), flush=True)
        out[f"posterior_{name}"] = {kk: P.groupby(kk).w.sum().to_dict() for kk in KEYS}
        if name == "optimal":
            # posterior predictive of every board: grid-point prediction + residual noise of that grid point
            rng = np.random.default_rng(7)
            idx = rng.choice(len(P), size=4000, p=P.w.values)
            Gi = G.set_index(KEYS + ["family", "design"])
            cal = G[G.family == "optimal"].set_index(KEYS)
            pp = []
            for (fam, des), g in G.groupby(["family", "design"]):
                d = []
                for i in idx:
                    r = P.iloc[i]
                    kk = tuple(r[c] for c in KEYS)
                    mu = Gi.os_p.get(kk + (fam, des), np.nan)
                    e = (cal.loc[kk].os_p - cal.loc[kk].os_meas).values
                    d.append(mu + np.sqrt(np.mean(e ** 2)) * rng.standard_normal())
                d = np.array(d)
                d = d[np.isfinite(d)]
                pp.append(dict(family=fam, design=des, os_meas=g.os_meas.iloc[0], pp_median=np.median(d),
                               pp_lo=np.percentile(d, 2.5), pp_hi=np.percentile(d, 97.5)))
            PP = pd.DataFrame(pp)
            PP["inside95"] = (PP.os_meas >= PP.pp_lo) & (PP.os_meas <= PP.pp_hi)
            PP.to_csv(OUT / "cal_predictive.csv", index=False)
            print(PP.round(1).to_string(), flush=True)
    (OUT / "calibration.json").write_text(json.dumps(out, indent=1, default=float))
    print(out["point"], flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1:] or ["grid", "calibrate"]
    if "grid" in what:
        grid()
    if "calibrate" in what:
        calibrate()
