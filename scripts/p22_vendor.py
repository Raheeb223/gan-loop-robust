"""Revision 2: datasheet-derived device models versus the EPC vendor SPICE models.

The vendor library (EPCGaNLibrary.lib, LTspice, (C) EPC) is NOT redistributed: download it from
epc-co.com and unzip it into data/vendor/epc_models/.  This script reads the EPC2015C, EPC2218 and
EPC2302 subcircuits and re-implements them for ngspice with identical equations and parameters:
  channel   I = A1 ln(1+exp((Vgs-k2)/k3)) Vds / (1 + (x0_0 + x0_1 Vgs) Vds), symmetric for Vds < 0,
            with the vendor temperature coefficients (aITc, k2Tc, x0_*_TC, arTc) evaluated at Tj;
  placement the vendor charges sit on the internal nodes behind rd and rs (0.2-2 mohm); here they are applied at
            the outer drain/source pins (time constant rd*C < 2 ps): on the internal nodes the stiff capacitance
            multiplier made ngspice fail at the first time step of the switching bench;
  charges   the vendor Q(V) expressions (sums of softplus terms) are differentiated analytically and
            applied as C(V) dV/dt in the capacitance-multiplier form of epc_model.py (ngspice's
            nonlinear-charge elements were unstable in this bench); the optional Coss loss tau_oss is
            the same series-R form as in the datasheet models.
Checks and outputs (results/revision/):
  vendor_static.csv    Coss, Crss, Ciss at the datasheet test voltage, Qoss, RDS(on) at VGS = 5 V and
                       the threshold (VDS = VGS, datasheet test current) at 25 and 125 degC, for the
                       vendor and the datasheet-derived models; translation check (ngspice Coss ramp of
                       the translated vendor model against its analytic Coss)
  vendor_coss.csv      Coss(V) and Crss(V) of both models over 0..0.9 V_DS,max
  vendor_switching.csv the coupled switching benches of p6/p21 with the vendor models at 25 and 125 degC
"""
from __future__ import annotations

import ast
import operator
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).parent))
import devices  # noqa: E402
import epc_model  # noqa: E402
import p6_devices as P6  # noqa: E402
import spice_sim as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "data" / "vendor" / "epc_models" / "EPCGaNLibrary.lib"
OUT = ROOT / "results" / "revision"
NAMES = ("EPC2015C", "EPC2218", "EPC2302")
ITH = {"EPC2015C": 9e-3, "EPC2218": 7e-3, "EPC2302": 14e-3}       # datasheet VGS(TH) test currents
TJ = 25.0                                                          # set per job in the worker

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(expr, env):
    """Arithmetic only (numbers, names already resolved, + - * /): the library text is not executed."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"unsupported parameter expression: {expr}")
    return ev(ast.parse(expr.replace("E", "e"), mode="eval"))


def params(name):
    lines = LIB.read_text(errors="replace").splitlines()
    i = next(k for k, s in enumerate(lines) if s.lower().split()[:2] == [".subckt", name.lower()])
    raw, on = {}, False
    for s in lines[i + 1:]:
        t = s.strip()
        if t.lower().startswith(".ends"):
            break
        if t.lower().startswith(".param"):
            on, t = True, t[6:]
        elif t.startswith("+") and on:
            t = t[1:]
        else:
            on = False
            continue
        for tok in t.split():
            k, v = tok.split("=", 1)
            raw[k] = v.strip("{}")
    p = {}
    for _ in range(10):                                   # resolve forward references
        for k, v in raw.items():
            if k not in p:
                try:
                    p[k] = _eval(v, p)
                except KeyError:
                    pass
    missing = set(raw) - set(p)
    assert not missing, missing
    for k in ("asd8", "agd8", "ags5"):
        p.setdefault(k, 0.0)
    p.setdefault("asd9", -80.0); p.setdefault("asd10", 5.0)
    return p


def tparams(p, tj):
    d = tj - 25.0
    return dict(A1=p["A1"] * (1 - p["aITc"] * d), k2=p["k2"] * (1 - p["k2Tc"] * d),
                x00=p["x0_0"] * (1 - p["x0_0_TC"] * d), x01=p["x0_1"] * (1 - p["x0_1_TC"] * d),
                rp=p["rpara"] * (1 - p["arTc"] * d))


def _sig(v, c, w):
    return 1.0 / (1.0 + np.exp(-(v - c) / w))


def caps(p, V):
    """(Cgs, Cgd, Csd) in F at VGS = 0, VDS = V (dQ/dV of the vendor charge expressions)."""
    V = np.asarray(V, float)
    cgs = p["ags1"] + 0.5 * p["ags2"] * _sig(0.0, p["ags3"], p["ags4"]) + 0 * V
    vgd = -V
    cgd = (p["agd1"] + 0.5 * p["ags2"] * _sig(vgd, p["ags3"], p["ags4"]) + p["agd2"] * _sig(vgd, p["agd3"], p["agd4"])
           + p["agd5"] * _sig(vgd, p["agd6"], p["agd7"]) + p["agd8"] * _sig(vgd, p["agd9"], p["agd10"]))
    vsd = -V
    csd = (p["asd1"] + p["asd2"] * _sig(vsd, p["asd3"], p["asd4"]) + p["asd5"] * _sig(vsd, p["asd6"], p["asd7"])
           + p["asd8"] * _sig(vsd, p["asd9"], p["asd10"]))
    return cgs, cgd, csd


def i_vendor(p, tj, vgs, vds):
    t = tparams(p, tj)
    sp = np.log1p(np.exp((vgs - t["k2"]) / p["k3"]))
    return t["A1"] * sp * vds / (1 + (t["x00"] + t["x01"] * vgs) * vds)


def ron_vendor(p, tj, vgs=5.0):
    t = tparams(p, tj)
    g = t["A1"] * np.log1p(np.exp((vgs - t["k2"]) / p["k3"]))
    return t["rp"] + 1.0 / g


def vth_vendor(p, tj, ith):
    return brentq(lambda v: i_vendor(p, tj, v, v) - ith, 0.05, 5.0)


def _ours(name):
    """(gm, vt0, ron) of the datasheet-derived channel law (epc_model.py / devices.py)."""
    if name == "EPC2015C":
        return 150.0, 2.25, 3.2e-3
    d = devices.DEV[name]
    return 150.0 * 3.2e-3 / d["ron"], 2.25 + (d["vth"][1] - 1.4), d["ron"]


def vth_ours(name, ith):
    gm, vt0, ron = _ours(name)
    def i(v):
        isat = gm * 0.15 * np.log1p(np.exp((v - vt0) / 0.15))
        r = ron * np.sqrt(2.75 / max(v - vt0, 0.05))
        return isat * np.tanh(v / np.sqrt((isat * r) ** 2 + 4e-4))
    return brentq(lambda v: i(v) - ith, 0.05, 5.0)


def vendor_subckt(name, sn, tj=25.0, tau_oss=0.0):
    p = params(name)
    t = tparams(p, tj)
    rd, rs = (1 - p["rpara_s_factor"]) * t["rp"], p["rpara_s_factor"] * t["rp"]
    g = lambda x: f"{x:.6g}"  # noqa: E731

    def sig(v, c, w):
        return f"(1/(1+exp(-({v}-({g(c)}))/{g(w)})))"

    def ch(vg, vd):
        return (f"({g(t['A1'])}*ln(1+exp(({vg}-{g(t['k2'])})/{g(p['k3'])}))*{vd}"
                f"/(1+({g(t['x00'])}+{g(t['x01'])}*{vg})*{vd}))")

    def dio(v):
        k = 0.125 * p["aWg"] / 1077
        return (f"({g(k)}*({g(p['dgs1'])}*(exp(min({v},10)/{g(p['dgs3'])})-1)"
                f"+{g(p['dgs2'])}*(exp(min({v},10)/{g(p['dgs4'])})-1)))")
    vgs, vgd, vsd = "V(gi,sn)", "V(gi,dn)", "V(sn,dn)"
    cgs_v, cgd_v, csd_v = "V(gi,s)", "V(gi,d)", "V(s,d)"      # capacitances at the outer pins (see header)
    cgs = (f"({g(p['ags1'] / 1e-9)}+{g(0.5 * p['ags2'] / 1e-9)}*{sig(cgs_v, p['ags3'], p['ags4'])})*i(Vxgs)"
           f"+{g(p['ags5'] / 1e-9)}*{sig(csd_v, p['ags6'], p['ags7'])}*i(Vxsd)")
    cgd = (f"({g(p['agd1'] / 1e-9)}+{g(0.5 * p['ags2'] / 1e-9)}*{sig(cgd_v, p['ags3'], p['ags4'])}"
           f"+{g(p['agd2'] / 1e-9)}*{sig(cgd_v, p['agd3'], p['agd4'])}+{g(p['agd5'] / 1e-9)}*{sig(cgd_v, p['agd6'], p['agd7'])}"
           f"+{g(p['agd8'] / 1e-9)}*{sig(cgd_v, p['agd9'], p['agd10'])})*i(Vxgd)")
    csd = (f"({g(p['asd1'] / 1e-9)}+{g(p['asd2'] / 1e-9)}*{sig(csd_v, p['asd3'], p['asd4'])}"
           f"+{g(p['asd5'] / 1e-9)}*{sig(csd_v, p['asd6'], p['asd7'])}"
           f"+{g(p['asd8'] / 1e-9)}*{sig(csd_v, p['asd9'], p['asd10'])})*i(Vxsd)")
    return f"""* {sn}: EPC vendor model {name} (EPCGaNLibrary.lib) translated for ngspice, Tj = {tj:g} degC
.subckt {sn} d g s
rd d dn {g(rd)}
rs s sn {g(rs)}
RG g gi {g(p['rg_value'])}
Rcsd dn sn {g(1e11 / p['aWg'])}
Rcgs gi sn {g(1e11 / p['aWg'])}
Rcgd gi dn {g(1e11 / p['aWg'])}
Bch dn sn I = V(dn,sn) > 0 ? {ch(vgs, 'V(dn,sn)')} : -{ch(vgd, 'V(sn,dn)')}
Bgs gi sn I = {dio(vgs)}
Bgd gi dn I = {dio(vgd)}
Egs xgs 0 gi s 1
Rxgs xgs xgs2 1e-4
Cxgs xgs2 ygs 1n
Vxgs ygs 0 0
Egd xgd 0 gi d 1
Rxgd xgd xgd2 1e-4
Cxgd xgd2 ygd 1n
Vxgd ygd 0 0
Esd xsd 0 s d 1
Rxsd xsd xsd2 {max(tau_oss / 1e-9, 1e-4):.6g}
Cxsd xsd2 ysd 1n
Vxsd ysd 0 0
Bcgs gi s I = {cgs}
Bcgd gi d I = {cgd}
Bcsd s d I = {csd}
.ends {sn}
"""


def _epc_vendor(name="EPC2015C_DS", coss_scale=1.0, tau_oss=0.0):
    assert coss_scale == 1.0
    return vendor_subckt("EPC2015C", name, TJ, tau_oss)


def _dev_vendor(name, coss_scale=1.0, tau_oss=0.0):
    assert coss_scale == 1.0
    sn = f"V_{name}"
    return sn, vendor_subckt(name, sn, TJ, tau_oss)


def sw_job(a):
    global TJ
    TJ, kw = a
    epc_model.subckt, devices.subckt = _epc_vendor, _dev_vendor
    o = P6.sp_job(kw)
    if "err" in o or not np.isfinite(o.get("overshoot_pct", np.nan)):
        # startup aid: load current ramped in over 2 ns (settled 3 ns before the first edge) when the
        # instantaneous 20 A start fails; marked in the 'note' column
        o = dict(P6.sp_job(dict(kw, iload_ramp=2e-9)), note="iload ramp 2 ns")
    if "err" in o or not np.isfinite(o.get("overshoot_pct", np.nan)):
        ss.run_deck = P6._relaxed_run_deck          # last resort: reltol 3e-4 (as the p6 timeout retry)
        try:
            o = dict(P6.sp_job(dict(kw, iload_ramp=2e-9)), note="iload ramp 2 ns, reltol 3e-4")
        finally:
            ss.run_deck = P6._RUN_DECK
    return o


def ramp_job(name):
    epc_model.subckt, devices.subckt = _epc_vendor, _dev_vendor
    if name == "EPC2015C":
        sn, sub = "EPC2015C_DS", _epc_vendor()
    else:
        sn, sub = _dev_vendor(name)
    vmax = 0.9 * devices.DEV[name]["vds"]
    deck = f"""* coss ramp
{sub}
VD d 0 PWL(0 0 400n {vmax})
VG g 0 0
X1 d g 0 {sn}
.control
tran 0.5n 400n
let idd = -i(VD)
wrdata out.txt v(d) idd
.endc
.end
"""
    a = ss.run_deck(deck)["raw"]
    return a[:, 1], a[:, 3] / (vmax / 400e-9) * 1e12


def static():
    rows, curves = [], []
    with ProcessPoolExecutor(max_workers=3) as ex:
        ramps = dict(zip(NAMES, ex.map(ramp_job, NAMES)))
    for name in NAMES:
        p, d = params(name), devices.DEV[name]
        vt = d["v_test"]
        V = np.linspace(0, 0.9 * d["vds"], 361)
        cgs, cgd, csd = caps(p, V)
        coss_v, crss_v = (cgd + csd) * 1e12, cgd * 1e12
        if name == "EPC2015C":
            Vo, co, cr, cg = epc_model.V_PTS, epc_model.COSS_PF, epc_model.CRSS_PF, np.full(10, epc_model.CGS_PF)
        else:
            Vo, co, cr, cg = devices.curves(name)
            C0, Vj, mm, _ = devices.fit_coss(d["coss"], d["coss_er"], d["coss_tr"], d["v_test"])
            Vo = np.linspace(0, Vo[-1], 801)
            cr = np.interp(Vo, devices.curves(name)[0], cr)
            co = devices.coss_eq(Vo, C0, Vj, mm)                  # the Coss(V) used in the ngspice model
        coss_o, crss_o = np.interp(V, Vo, co), np.interp(V, Vo, cr)
        vr, cr_ramp = ramps[name]
        m = (vr > 0.05 * V[-1]) & (vr < 0.98 * V[-1])
        tr_err = 100 * np.max(np.abs(cr_ramp[m] / np.interp(vr[m], V, coss_v) - 1))
        Vq = np.linspace(0, vt, 2001)
        q_v = np.trapezoid((caps(p, Vq)[1] + caps(p, Vq)[2]), Vq)
        q_o = np.trapezoid(np.interp(Vq, Vo, co) * 1e-12, Vq)
        i = np.searchsorted(V, vt)
        cg_v = float(caps(p, [vt])[0][0] + caps(p, [vt])[1][0]) * 1e12
        cg_o = float(np.interp(vt, Vo, np.broadcast_to(cg, np.shape(Vo))) + np.interp(vt, Vo, cr))
        rows.append(dict(
            device=name, v_test=vt,
            coss_ds=d["coss"], coss_vendor=coss_v[i], coss_ours=coss_o[i],
            crss_ds=d["crss"], crss_vendor=crss_v[i], crss_ours=crss_o[i],
            ciss_ds=d["ciss"], ciss_vendor=cg_v, ciss_ours=cg_o,
            qoss_ds_nC=d["qoss"] * 1e9, qoss_vendor_nC=q_v * 1e9, qoss_ours_nC=q_o * 1e9,
            coss_vendor_vs_ours_maxdev_pct=100 * np.max(np.abs(coss_v[V > 1] / coss_o[V > 1] - 1)),
            coss_vendor_vs_ours_rmsdev_pct=100 * np.sqrt(np.mean((coss_v[V > 1] / coss_o[V > 1] - 1) ** 2)),
            translation_maxerr_pct=tr_err,
            ron_ds_mohm=d["ron"] * 1e3, ron_vendor_25=ron_vendor(p, 25) * 1e3, ron_vendor_125=ron_vendor(p, 125) * 1e3,
            ron_ratio_vendor=ron_vendor(p, 125) / ron_vendor(p, 25),
            vth_ds_typ=d["vth"][1], vth_vendor_25=vth_vendor(p, 25, ITH[name]), vth_vendor_125=vth_vendor(p, 125, ITH[name]),
            vth_ours_25=vth_ours(name, ITH[name])))
        rows[-1]["vth_ratio_vendor"] = rows[-1]["vth_vendor_125"] / rows[-1]["vth_vendor_25"]
        for k in range(0, len(V), 10):
            curves.append(dict(device=name, V=V[k], coss_vendor=coss_v[k], coss_ours=coss_o[k],
                               crss_vendor=crss_v[k], crss_ours=crss_o[k]))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "vendor_static.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "vendor_coss.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).T.to_string(), flush=True)


def i_ours(name, vgs, vds, hot=False):
    """channel current of the datasheet-derived model (hot: p21 factors R x1.6, threshold x0.88)."""
    gm, vt0, ron = _ours(name)
    vtyp = 1.4 if name == "EPC2015C" else devices.DEV[name]["vth"][1]
    if hot:
        ron, vt0 = ron * 1.6, vt0 - 0.12 * vtyp
    isat = gm * 0.15 * np.log1p(np.exp((vgs - vt0) / 0.15))
    r = ron * np.sqrt(2.75 / np.maximum(vgs - vt0, 0.05))
    return isat * np.tanh(vds / np.sqrt((isat * r) ** 2 + 4e-4))


def iv():
    """output (VGS = 5 V) and transfer (VDS = 3 V, datasheet conditions) characteristics."""
    rows = []
    for name in NAMES:
        p = params(name)
        for tj, hot in ((25.0, False), (125.0, True)):
            t = tparams(p, tj)
            def iv_v(vgs, vds):                       # vendor, including rd + rs (solve the series drop)
                from scipy.optimize import brentq as bq
                f = lambda i: i - i_vendor(p, tj, vgs - i * p["rpara_s_factor"] * t["rp"], vds - i * t["rp"])  # noqa: E731
                return bq(f, 0.0, 0.999999 * vds / t["rp"])
            vds = np.linspace(0.05, 3.0, 60)
            out_v = np.array([iv_v(5.0, v) for v in vds]); out_o = i_ours(name, 5.0, vds, hot)
            vf = np.linspace(0.005, 0.3, 60)                 # operating range: up to 60 A (3 x load)
            of_v = np.array([iv_v(5.0, v) for v in vf]); of_o = i_ours(name, 5.0, vf, hot)
            k = of_v <= 60.0
            dev60 = 100 * np.max(np.abs(of_o[k] / of_v[k] - 1))
            vg = np.linspace(0.5, 5.0, 91)
            tr_v = np.array([iv_v(v, 3.0) for v in vg]); tr_o = i_ours(name, vg, 3.0, hot)
            def vg_at(i_t, tr):
                return float(np.interp(i_t, tr, vg))
            m = (tr_v > 1.0) & (tr_v < 0.5 * tr_v.max())
            rows.append(dict(device=name, Tj=tj,
                             out_maxdev_to60A_pct=dev60,
                             out_rms_dev_pct=100 * np.sqrt(np.mean((out_o / out_v - 1) ** 2)),
                             out_I1V_vendor=float(np.interp(1.0, vds, out_v)), out_I1V_ours=float(np.interp(1.0, vds, out_o)),
                             vgs_at_10A_vendor=vg_at(10, tr_v), vgs_at_10A_ours=vg_at(10, tr_o),
                             vgs_at_Ith_vendor=vg_at(ITH[name], tr_v), vgs_at_Ith_ours=vg_at(ITH[name], tr_o),
                             transfer_vgs_rms_dev_V=float(np.sqrt(np.mean([(vg_at(i, tr_o) - vg_at(i, tr_v)) ** 2
                                                                           for i in tr_v[m]]))) if m.any() else np.nan))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "vendor_iv.csv", index=False)
    pd.set_option("display.width", 250)
    print(D.round(3).to_string(), flush=True)


def switching(only_failed=False):
    L = pd.read_csv(P6.OUT / "coupled_L100.csv")
    CAL = ss.calibration()
    jobs, meta = [], []
    for tj in (25.0, 125.0):
        for _, r in L.iterrows():
            L1 = r.L11_nH * 1e-9 + P6.ESL
            k12 = r.M12_nH * 1e-9 / np.sqrt(L1 * r.L22_nH * 1e-9)
            k13 = r.M13_nH * 1e-9 / np.sqrt(L1 * r.L33_nH * 1e-9)
            k23 = r.M23_nH / np.sqrt(r.L22_nH * r.L33_nH)
            for drive, kw in (("calibrated_20A", dict(r_pullup=CAL["r_pullup"], iload=20.0, tau_oss=CAL["tau_oss"])),
                              ("damped_20A", dict(r_pullup=4.0, iload=20.0, tau_oss=150e-12))):
                jobs.append((tj, dict(device=r.device, vin=P6.BUS[r.device], L_loop=L1, R_loop=r.R11_mohm * 1e-3,
                                      L_gate_hs=r.L22_nH * 1e-9, L_gate_ls=r.L33_nH * 1e-9, k_p_hs=k12, k_p_ls=k13,
                                      k_hs_ls=k23, **kw)))
                meta.append(dict(Tj=tj, device=r.device, family=r.family, gate=r.gate, drive=drive))
    old = pd.read_csv(OUT / "vendor_switching.csv") if only_failed else None
    if old is not None:             # rerun only rows without a result (same deterministic job order)
        key6 = ["Tj", "device", "family", "gate", "drive"]
        o = old.set_index(key6)
        idx = [k for k, m in enumerate(meta) if not np.isfinite(o.loc[tuple(m[c] for c in key6), "overshoot_pct"])]
    else:
        idx = list(range(len(jobs)))
    print("runs:", len(idx), flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        new = dict(zip(idx, ex.map(sw_job, [jobs[k] for k in idx])))
    res = []
    for k, m in enumerate(meta):
        if k in new:
            res.append(new[k])
        else:
            r = o.loc[tuple(m[c] for c in key6)]
            res.append({c: r[c] for c in ("overshoot_pct", "dvdt_V_per_ns", "f_ring", "vgs_ls_peak", "note")
                        if c in r.index and not (isinstance(r[c], float) and np.isnan(r[c]))})
    S = pd.DataFrame([dict(m, **x) for m, x in zip(meta, res)])
    key = ["device", "family", "gate", "drive"]
    S25 = pd.read_csv(P6.OUT / "switching.csv")[key + ["overshoot_pct", "dvdt_V_per_ns", "f_ring", "vgs_ls_peak"]]
    SH = pd.read_csv(OUT / "hot_switching.csv")[key + ["overshoot_pct", "dvdt_V_per_ns", "f_ring", "vgs_ls_peak"]]
    S = pd.concat([S[S.Tj == 25].merge(S25, on=key, suffixes=("", "_ours"), how="left"),
                   S[S.Tj == 125].merge(SH, on=key, suffixes=("", "_ours"), how="left")])
    S["vth_min_V"] = np.where(S.Tj == 25, 0.8, np.nan)
    S.to_csv(OUT / "vendor_switching.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(), flush=True)


if __name__ == "__main__":
    if not LIB.exists():
        sys.exit(f"vendor library not found: {LIB} (download EPCGaNLibrary.zip from epc-co.com)")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("static", "all"):
        static()
    if what in ("iv", "all"):
        iv()
    if what in ("switching", "all"):
        switching()
    if what == "refail":
        switching(only_failed=True)
