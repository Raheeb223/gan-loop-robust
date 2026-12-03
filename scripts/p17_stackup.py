"""Revision: physically valid stackups for the EPC/WP010 study boards.

With 2 oz copper on all four layers, the 31 mil / 12 mil board has a negative core (-0.032 mm) and the
62 mil / 26 mil board a 0.044 mm core (T = L1-L4 copper-centre distance).  Both are rebuilt with the
JLCPCB standard copper (1 oz outer, 0.5 oz inner; cores 0.112 and 0.189 mm), see layouts.epc_copper.
This script extracts the rebuilt solver models of all four loop families, replaces the 62/26 2 oz rows
in results/tables/epc_sweep_hf.csv (a backup of the old table is kept), adds the 31/12 rows that were
missing (the circuit validation used to substitute the nearest feasible thickness), and reports how
much L changed.
Output: results/revision/stackup_fix.csv, updated results/tables/epc_sweep_hf.csv
"""
from __future__ import annotations

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import layouts  # noqa: E402
import sweep_epc as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
MIL = 0.0254


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for fam in S.FAMS:
        for t, d in ((31, 12), (62, 26)):
            cu, cu_in, flag = layouts.epc_copper(t * MIL, d * MIL)
            p = layouts.Params(family=fam, T=t * MIL, d1=d * MIL, pitch=S.PITCH, cu=cu, cu_in=cu_in)
            jobs.append((p, S.FW, S.NH, f"{p.tag()}_nh{S.NH}"))
    with ProcessPoolExecutor(max_workers=2) as ex:
        new = pd.DataFrame(list(ex.map(S.job, jobs)))
    assert not new.err.fillna("").astype(bool).any(), new.err
    f = S.TAB / "epc_sweep_hf.csv"
    bak = S.TAB / "epc_sweep_hf_2oz_all.csv"
    if not bak.exists():
        shutil.copy(f, bak)
    old = pd.read_csv(bak)
    key = lambda d: (d["T"] / MIL).round().astype(int).astype(str) + "/" + (d.d1 / MIL).round().astype(int).astype(str)
    old["design"], new["design"] = key(old), key(new)
    rows = []
    for r in new.itertuples():
        o = old[(old.family == r.family) & (old.design == r.design)]
        if r.design == "31/12":   # was substituted by the nearest feasible thickness (same d1, 2 oz)
            o = old[(old.family == r.family) & ((old.d1 / MIL).round() == 12)].sort_values("T")
        L_old = float(o["L_1e+08_nH"].iloc[0]) if len(o) else float("nan")
        rows.append(dict(family=r.family, design=r.design, cu=r.cu, cu_in=r.cu_in,
                         core_mm=layouts.core_thickness(r.T, r.d1, r.cu, r.cu_in),
                         L_old_nH=L_old, old_source="62/26 2 oz (core 0.044 mm)" if r.design == "62/26"
                         else f"substituted T={o['T'].iloc[0] / MIL:.0f} mil, 2 oz"))
    R = pd.DataFrame(rows)
    R["L100_new_nH"] = new["L_1e+08_nH"].values
    R["change_pct"] = 100 * (R.L100_new_nH / R.L_old_nH - 1)
    R.to_csv(OUT / "stackup_fix.csv", index=False)
    keep = old[old.design != "62/26"].drop(columns="design")
    pd.concat([keep, new.drop(columns="design")], ignore_index=True).to_csv(f, index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
