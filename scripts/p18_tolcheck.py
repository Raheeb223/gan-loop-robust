"""Revision: effect of the FastHenry GMRES tolerance (-t) on production models.

Every production run used the FastHenry default tolerance 1e-3 (now passed explicitly by fhrun).  This
repeats representative production models at 1e-5 and reports the change of every impedance-matrix
entry at 100 MHz: the four EPC loop families (31/4 mil, 2 oz), the campaign nominal layout, six
physical-tolerance samples, and three coupled three-port models (power loop + both gate loops), whose
small Kelvin-return mutual inductances are the most sensitive quantities.
The canonical cases are repeated separately: FH_TOL=1e-5 python scripts/canonical_fh.py.
Output: results/revision/tol_check.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fhrun  # noqa: E402
import geom  # noqa: E402
import layouts  # noqa: E402
import p10_physical as P  # noqa: E402
import p4_campaign as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
RAW = ROOT / "results" / "raw" / "revision_tol"
MIL = 0.0254
FW, NH = 0.2, 5


def models():
    out = []
    for fam in ("optimal", "vertical", "lateral", "lateral_stitched"):
        out.append((f"epc_{fam}", layouts.Params(family=fam, T=31 * MIL, d1=4 * MIL, pitch=0.15)))
    out.append(("campaign_nominal", C.params(P.to_campaign("3313", dict(zip(P.PV, P.PNOM))))))
    for stage, i, style, x in [j for j in P.jobs() if j[0] == "mc3313"][:6]:
        p = replace(C.params(P.to_campaign(style, x)), rot_deg=x["rot_deg"], bump_tilt=x["bump_tilt"],
                    etch=x["etch"])
        out.append((f"phys_{i}", p))
    for fam, gate in (("optimal", "kelvin"), ("optimal", "common"), ("vertical", "kelvin")):
        out.append((f"coupled_{fam}_{gate}",
                    layouts.Params(family=fam, gate=gate, T=31 * MIL, d1=4 * MIL, pitch=0.15)))
    return out


def job(a):
    name, p, tol = a
    r = fhrun.run(geom.to_fasthenry(layouts.build(p), (1e8, 1e8), max_fil_w=FW, nh=NH),
                  RAW / f"{name}_t{tol}", tol=tol)
    Z = r["Z"][0]
    w = 2 * np.pi * 1e8
    return [dict(model=name, tol=tol, i=i, j=j, L_nH=Z[i, j].imag / w * 1e9, R_mohm=Z[i, j].real * 1e3,
                 runtime_s=r["runtime_s"]) for i in range(Z.shape[0]) for j in range(Z.shape[1])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, p, t) for n, p in models() for t in ("1e-3", "1e-5")]
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = [r for res in ex.map(job, jobs) for r in res]
    D = pd.DataFrame(rows)
    W = D.pivot_table(index=["model", "i", "j"], columns="tol", values=["L_nH", "R_mohm", "runtime_s"]).reset_index()
    W.columns = ["_".join(c).strip("_") for c in W.columns]
    W["dL_pct"] = 100 * (W["L_nH_1e-5"] / W["L_nH_1e-3"] - 1)
    W["dL_abs_nH"] = W["L_nH_1e-5"] - W["L_nH_1e-3"]
    W["dR_pct"] = 100 * (W["R_mohm_1e-5"] / W["R_mohm_1e-3"] - 1)
    W.to_csv(OUT / "tol_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(W.round(5).to_string(), flush=True)
    d = W[W.i == W.j]
    print("max |dL| self terms (%):", d.dL_pct.abs().max(), "| max |dL| mutual (nH):",
          W[W.i != W.j].dL_abs_nH.abs().max(), flush=True)


if __name__ == "__main__":
    main()
