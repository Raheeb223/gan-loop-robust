"""Revision 2: hot-junction case of the device comparison (Table IV, Section IX).

The switching runs of p6 use 25 degC device data.  EPC2015C datasheet Figs. 8 and 9: at TJ = 125 degC
the on-resistance is about 1.6 times and the threshold voltage about 0.88 times its 25 degC value
(read from the normalized curves).  Here every device model (EPC2015C, and - an ASSUMPTION - the same
normalized factors for EPC2218 and EPC2302) gets R_DS(on) x 1.6 and its threshold x 0.88; capacitances are
kept (GaN capacitances vary little with temperature, also an assumption).  The minimum threshold becomes
0.8 x 0.88 = 0.70 V.  Same extraction, drives and benches as p6 (optimal Kelvin/common, vertical Kelvin;
posterior mode and damped drive).
Output: results/revision/hot_switching.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import devices  # noqa: E402
import epc_model  # noqa: E402
import p6_devices as P6  # noqa: E402
import spice_sim as ss  # noqa: E402

K_RON, K_VTH = 1.6, 0.88
VTH_MIN_HOT = 0.8 * K_VTH
_epc_sub, _dev_sub = epc_model.subckt, devices.subckt


def _epc_hot(name="EPC2015C_DS", coss_scale=1.0, tau_oss=0.0):
    s = _epc_sub(name, coss_scale=coss_scale, tau_oss=tau_oss)
    vt = 2.25 - (1 - K_VTH) * 1.4
    n = s.count("3.2e-3") + s.count("-2.25")
    s = s.replace("3.2e-3", f"{3.2e-3 * K_RON:.4g}").replace("-2.25", f"-{vt:.4g}")
    assert n >= 4, "EPC2015C model text changed"
    return s


def _dev_hot(name, coss_scale=1.0, tau_oss=0.0):
    d = devices.DEV[name]
    keep = dict(ron=d["ron"], vth=d["vth"])
    d["ron"] = keep["ron"] * K_RON
    d["vth"] = (d["vth"][0] * K_VTH, d["vth"][1] - (1 - K_VTH) * d["vth"][1], d["vth"][2])
    try:
        return _dev_sub(name, coss_scale=coss_scale, tau_oss=tau_oss)
    finally:
        d.update(keep)


epc_model.subckt = _epc_hot          # applied in every worker (spawned workers re-import this module)
devices.subckt = _dev_hot


def main():
    L = pd.read_csv(P6.OUT / "coupled_L100.csv")
    CAL = ss.calibration()
    sj, meta = [], []
    for _, r in L.iterrows():
        L1 = r.L11_nH * 1e-9 + P6.ESL
        k12 = r.M12_nH * 1e-9 / np.sqrt(L1 * r.L22_nH * 1e-9)
        k13 = r.M13_nH * 1e-9 / np.sqrt(L1 * r.L33_nH * 1e-9)
        k23 = r.M23_nH / np.sqrt(r.L22_nH * r.L33_nH)
        for drive, kw in (("calibrated_20A", dict(r_pullup=CAL["r_pullup"], iload=20.0, tau_oss=CAL["tau_oss"])),
                          ("damped_20A", dict(r_pullup=4.0, iload=20.0, tau_oss=150e-12))):
            sj.append(dict(device=r.device, vin=P6.BUS[r.device], L_loop=L1, R_loop=r.R11_mohm * 1e-3,
                           L_gate_hs=r.L22_nH * 1e-9, L_gate_ls=r.L33_nH * 1e-9, k_p_hs=k12, k_p_ls=k13,
                           k_hs_ls=k23, **kw))
            meta.append(dict(device=r.device, family=r.family, gate=r.gate, drive=drive))
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(P6.sp_job, sj))
    S = pd.DataFrame([dict(m, **x) for m, x in zip(meta, res)])
    S["margin_hot_V"] = VTH_MIN_HOT - S.vgs_ls_peak
    S25 = pd.read_csv(P6.OUT / "switching.csv")
    S = S.merge(S25[["device", "family", "gate", "drive", "vgs_ls_peak", "overshoot_pct"]],
                on=["device", "family", "gate", "drive"], suffixes=("", "_25C"), how="left")
    S.to_csv(P6.ROOT / "results" / "revision" / "hot_switching.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
