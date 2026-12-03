"""Revision: propagate fabrication tolerances to circuit-level metrics (overshoot, ringing frequency, peak
off-state gate voltage), and compare with the effect of the assumed MLCC ESL and of the switch-node copper
capacitance.

Inputs : results/revision/phys_runs.csv (direct FastHenry tolerance samples, physical prepreg model),
         results/revision/calibration.json (drive, Coss loss), results/phase6/coupled_L100.csv (gate loops).
Bench  : EPC2015C, 12 V / 20 A, calibrated drive, extracted copper resistance, Kelvin gate returns with the
         extracted coupling of the 3313 optimal layout (held fixed), no measurement filter (device-level).
Switch-node capacitance: SW copper (die-centre to die-centre, (fet_l + l_sw - 0.2 mm) x W = 2.435 x 4.1 mm)
over L2 at d1 = 99 um, eps_r = 4.6 (Shengyi S1000-2M, 1 GHz): parallel plate 4.1 pF; 6 pF is used as a
bound including fringing and coplanar terms.
Output : results/revision/propagate.csv, propagate_summary.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import spice_sim as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
ESL = 0.35e-9 / 4
R_CU = 8.05e-3          # 100 MHz copper resistance of the 3313 optimal loop (phase6 extraction)
EPS0, EPSR = 8.854e-12, 4.6


def c_sw(d1=0.099e-3):
    return EPS0 * EPSR * (2.435e-3 * 4.1e-3) / d1


def job(kw):
    err = ""
    for _ in range(2):                     # one retry: ngspice occasionally exits without output under load
        try:
            o = ss.run_bench(ss.Bench(t_stop=150e-9, **kw))
            return dict(overshoot_pct=o["overshoot_pct"], f_ring_MHz=o["f_ring"] / 1e6, dvdt=o["dvdt_V_per_ns"],
                        vgs_ls_peak=o.get("vgs_ls_peak", np.nan))
        except Exception as ex:
            err = str(ex)[:100]
    return dict(err=err)


def main():
    cal = ss.calibration()
    R = pd.read_csv(OUT / "phys_runs.csv")
    R = R[R.err.isna() & R.stage.str.startswith("mc")]
    g = pd.read_csv(ROOT / "results" / "phase6" / "coupled_L100.csv")
    g = g[(g.device == "EPC2015C") & (g.family == "optimal") & (g.gate == "kelvin")].iloc[0]
    L22, L33 = g.L22_nH * 1e-9, g.L33_nH * 1e-9
    k23 = g.M23_nH / np.sqrt(g.L22_nH * g.L33_nH)

    def bench(L, esl_f=1.0, csw=0.0):
        L1 = L * 1e-9 + esl_f * ESL
        kw = dict(cal, L_loop=L1, R_loop=R_CU, L_gate_hs=L22, L_gate_ls=L33,
                  k_p_hs=g.M12_nH * 1e-9 / np.sqrt(L1 * L22), k_p_ls=g.M13_nH * 1e-9 / np.sqrt(L1 * L33),
                  k_hs_ls=k23)
        if csw:
            kw.pop("L_loop")
            kw["ploop_netlist"] = f"Lloop vc dh {L1:.6e}\nRloop dh dh2 {R_CU:.6e}\nCsw sw 0 {csw:.4e}"
        return kw

    extras_only = sys.argv[1:] == ["extras"]      # rerun only the ESL / C_sw comparison, keep the tolerance runs
    jobs, meta = [], []
    for r in ([] if extras_only else R.itertuples()):
        jobs.append(bench(r.L_nH))
        meta.append(dict(case="fab_tolerance", style=r.style, L_nH=r.L_nH))
    Lnom = float(R[R["style"].astype(str) == "3313"].L_nH.median())
    for f in (0.7, 0.85, 1.0, 1.15, 1.3):
        jobs.append(bench(Lnom, esl_f=f))
        meta.append(dict(case="esl_factor", style="3313", L_nH=Lnom, esl_f=f))
    for c in (0.0, c_sw(), 6e-12):
        jobs.append(bench(Lnom, csw=c))
        meta.append(dict(case="c_sw", style="3313", L_nH=Lnom, csw_pF=c * 1e12))
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(job, jobs, chunksize=4))
    P = pd.DataFrame([dict(m, **x) for m, x in zip(meta, res)])
    if extras_only:
        old = pd.read_csv(OUT / "propagate.csv")
        P = pd.concat([old[old.case == "fab_tolerance"], P], ignore_index=True)
    P.to_csv(OUT / "propagate.csv", index=False)
    pd.set_option("display.width", 220)
    F = P[P.case == "fab_tolerance"]
    rows = []
    for st, d in F.groupby("style"):
        for q in ("L_nH", "overshoot_pct", "f_ring_MHz", "vgs_ls_peak", "dvdt"):
            v = d[q].dropna()
            rows.append(dict(style=st, quantity=q, n=len(v), median=v.median(), p2_5=np.percentile(v, 2.5),
                             p97_5=np.percentile(v, 97.5), half95=(np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "propagate_summary.csv", index=False)
    print(S.round(3).to_string(), flush=True)
    print(P[P.case != "fab_tolerance"].round(3).to_string(), flush=True)
    print("C_sw parallel plate (pF):", round(c_sw() * 1e12, 2), flush=True)


if __name__ == "__main__":
    main()
