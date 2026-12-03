"""Revision study: a physical prepreg-thickness model and direct-solver variance decomposition.

Plain language: the first submission applied the finished-board thickness tolerance (+-10 %) to the
L1-L2 prepreg alone.  Here the prepreg thickness is built from its physical causes instead:

  d1 = d1_nom + s_style * dRC  -  t_cuin * (1 - rho2)  +  t_cuin,nom * (1 - rho_ref)

  * dRC: resin-content deviation of the prepreg, +-3 percentage points (Shengyi S1000-2M prepreg
    table, the FR-4 family JLCPCB uses: "resin content 65+-3 %" etc.).  The same table gives the cured
    thickness at two resin contents for 106, 1080 and 2116: +10 um per +4 points, +10 um per +4 points
    and +15 um per +6 points, i.e. s = 2.5 um per point for the thin styles.  For 7628 (one table row)
    s follows from the glass/resin volume balance t = a + b RC/(1-RC) with the 2116 ratio a/b.
  * resin fill: resin flowing into the voids of the patterned inner layer L2 (residual copper ratio
    rho2) thins the dielectric above its copper by t_cuin (1 - rho2); this couples d1 to the inner
    copper thickness.  rho2 = 0.8-1.0 under the loop (ground plane with via antipads, ASSUMPTION),
    reference 0.9.  Outer layer L1 is unpatterned foil during lamination, so it causes no fill.
  * the finished-board tolerance (+-10 % of 1.6 mm = +-160 um) is far looser than the +-7.5 um the
    resin content allows, so it does not constrain d1 and is no longer used for it.

Further fabrication/assembly variables (all independent, uniform):
  t_cu, t_cuin x[0.9,1.1] (assumption), hole 0.22-0.43 mm (JLCPCB), bump 80-120 um (EPC2015C
  datasheet, die outline side view: solder bar height 100 +- 20 um), dx_die +-75 um,
  NEW: die rotation +-1 deg (assumption), bump non-uniformity = linear height difference across the
  die width +-20 um (the same datasheet tolerance used as an end-to-end difference), etch undercut 0-35 um
  per edge (0 to one copper thickness, i.e. etch factor >= 1; equal-area rectangle of the trapezoid).

Stages (resume-safe, FastHenry at the converged settings, 4 workers):
  oat   : one-at-a-time, 4 off-centre levels per variable at the nominal 3313 design (+ centre)
  mc3313: 256 scrambled-Sobol samples of all 10 variables at the nominal design, 3313 prepreg
  mc1080, mc7628: 128 samples each at the same layout on 1080 / 7628 prepreg
Output: results/revision/phys_runs.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))
import fhrun  # noqa: E402
import geom  # noqa: E402
import layouts  # noqa: E402
import p4_campaign as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
RAW = ROOT / "results" / "raw" / "revision"

# ---- prepreg styles: nominal pressed thickness (JLCPCB) and thickness per resin-content point (mm)
_r = lambda rc: rc / (1 - rc)                                    # noqa: E731
AB_2116 = (110 - 52.7 * _r(0.51)) / 52.7                        # a/b of 2116 from (51 %, 110 um), (57 %, 125 um)
B_7628 = 200 / (_r(0.49) + AB_2116)                             # um; 7628 row: 49 %, 200 um
S_7628 = B_7628 / (1 - 0.49) ** 2 / 100 * 1e-3                  # mm per point
STYLE = {"1080": (0.076, 2.5e-3), "3313": (0.099, 2.5e-3), "2116": (0.116, 2.5e-3), "7628": (0.210, S_7628)}
RC_TOL, RHO_REF = 3.0, 0.9

PV = ["rc", "t_cu", "t_cuin", "rho2", "hole", "bump", "dx_die", "rot_deg", "bump_tilt", "etch"]
PLO = np.array([-RC_TOL, 0.9, 0.9, 0.8, 0.22, 0.080, -0.075, -1.0, -0.020, 0.0])
PHI = np.array([RC_TOL, 1.1, 1.1, 1.0, 0.43, 0.120, 0.075, 1.0, 0.020, 0.035])
PNOM = np.array([0.0, 1.0, 1.0, RHO_REF, 0.30, 0.100, 0.0, 0.0, 0.0, 0.0])


def d1_phys(style, rc, t_cuin, rho2):
    d1n, s = STYLE[style]
    return d1n + s * rc - C.CU_IN * t_cuin * (1 - rho2) + C.CU_IN * (1 - RHO_REF)


def to_campaign(style, x: dict, design=None) -> dict:
    """Map physical variables to the campaign/surrogate inputs (t_d1 multiplies the nominal d1)."""
    d = dict(C.NOMINAL if design is None else design)
    d1n = STYLE[style][0]
    d["d1"] = d1n
    d.update(t_d1=d1_phys(style, x["rc"], x["t_cuin"], x["rho2"]) / d1n, t_cu=x["t_cu"], t_cuin=x["t_cuin"],
             hole=x["hole"], bump=x["bump"], dx_die=x["dx_die"])
    return d


def job(a):
    stage, i, style, x = a
    d = to_campaign(style, x)
    p = replace(C.params(d), rot_deg=x["rot_deg"], bump_tilt=x["bump_tilt"], etch=x["etch"])
    base = dict(stage=stage, idx=i, style=style, **x, d1_mm=d["d1"] * d["t_d1"])
    try:
        r = fhrun.run(geom.to_fasthenry(layouts.build(p), (1e8, 1e8), max_fil_w=C.FW, nh=C.NH),
                      RAW / f"{stage}_{i:04d}", timeout=1800)
        return dict(base, L_nH=r["L"][0] * 1e9, runtime_s=r["runtime_s"], err="")
    except Exception as ex:
        return dict(base, err=str(ex)[:200])


def jobs():
    out = []
    k = 0
    out.append(("oat", k, "3313", dict(zip(PV, PNOM))))
    for j, v in enumerate(PV):
        for u in (0.0, 0.25, 0.75, 1.0):
            k += 1
            x = dict(zip(PV, PNOM))
            x[v] = PLO[j] + u * (PHI[j] - PLO[j])
            out.append(("oat", k, "3313", x))
    for stage, style, n, seed in (("mc3313", "3313", 256, 101), ("mc1080", "1080", 128, 102),
                                  ("mc7628", "7628", 128, 103)):
        U = qmc.Sobol(len(PV), scramble=True, seed=seed).random(n)
        for i, u in enumerate(U):
            out.append((stage, i, style, dict(zip(PV, PLO + u * (PHI - PLO)))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "phys_runs.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame()
    ok = prev[prev.err.fillna("") == ""] if not prev.empty else prev
    done = set() if prev.empty else {(r.stage, r.idx) for r in ok.itertuples()}
    todo = [j for j in jobs() if (j[0], j[1]) not in done]
    rows = [] if prev.empty else ok.to_dict("records")
    print("jobs to run:", len(todo), "| 7628 slope um/pt:", round(S_7628 * 1e3, 2), flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for k, r in enumerate(ex.map(job, todo)):
            rows.append(r)
            if k % 16 == 0 or k == len(todo) - 1:
                pd.DataFrame(rows).to_csv(f, index=False)
                print(k + 1, "/", len(todo), r["stage"], r.get("L_nH"), r.get("err"), flush=True)
    pd.DataFrame(rows).to_csv(f, index=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
