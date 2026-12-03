"""Revision analyses on the Phase-4 surrogate (no new solver runs; direct-solver checks are in p10_physical.py).

 (a) sobol  : Sobol indices of the PHYSICAL root causes (resin content, copper thicknesses, L2 residual
              copper, via hole, bump height, die offset) for the four JLCPCB prepregs; prepreg thickness is
              derived from them (p10_physical.d1_phys), so the inputs are independent.
 (b) map    : share of the variance due to the prepreg versus the bump height over nominal prepreg
              thickness (0.076-0.21 mm) and resin-content tolerance (+-1 to +-5 points).
 (c) yield  : inverse tolerance budget.  Yield P(L <= L_spec) versus resin-content tolerance, with every
              surrogate sample raised to its 95 % conformal upper bound (conservative), 2e5 samples;
              L_spec = 1.05 x nominal-design L at nominal tolerances.
 (d) robust : nominal- vs robust-optimal layouts.  NSGA-II on the nominal L (tolerances at nominal) and on
              the robust L95 (physical tolerance model); both fronts evaluated with the robust metric.
 (e) bench  : surrogate benchmark at equal budget (256 training runs): GP, polynomial chaos (total-degree
              Legendre, least squares with LOO-selected degree 1-3), neural net (MLP, 2x32).
 (f) jack   : jackknife+ intervals for the GP (fixed hyperparameters, 320 train+cal runs) and their
              coverage on the test set and on the 72 direct verification runs of the Pareto designs.
Outputs: results/revision/{sobol_phys,share_map,yield,robust_vs_nominal,surrogate_bench,jackknife}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import p10_physical as P  # noqa: E402
import p4_campaign as C  # noqa: E402
import p5_opt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
PHYS = ["rc", "t_cu", "t_cuin", "rho2", "hole", "bump", "dx_die"]
PI = [P.PV.index(v) for v in PHYS]


def X_phys(style, U, design=None, rc_tol=P.RC_TOL, d1n=None):
    """U: (n, 7) physical samples -> surrogate input matrix."""
    d = dict(C.NOMINAL if design is None else design)
    if d1n is None:
        d1n, s = P.STYLE[style]
    else:
        s = 2.5e-3 if d1n < 0.15 else P.S_7628
    rc = U[:, 0]
    d1 = d1n + s * rc - C.CU_IN * U[:, 2] * (1 - U[:, 3]) + C.CU_IN * (1 - P.RHO_REF)
    n = len(U)
    X = np.column_stack([np.full(n, d1n), np.full(n, d["n_via"]), np.full(n, d["l_vin"]), np.full(n, d["l_sw"]),
                         np.full(n, d["l_gnd"]), d1 / d1n, U[:, 1], U[:, 2], U[:, 4], U[:, 5], U[:, 6]])
    X[:, 5] = np.clip(X[:, 5], 0.9, 1.1)          # surrogate training range (only reached at +-4-5 points)
    return X


def bounds(rc_tol=P.RC_TOL):
    lo, hi = P.PLO[PI].copy(), P.PHI[PI].copy()
    lo[0], hi[0] = -rc_tol, rc_tol
    return lo, hi


def sample(n, rng, rc_tol=P.RC_TOL):
    lo, hi = bounds(rc_tol)
    return lo + rng.random((n, len(PHYS))) * (hi - lo)


def sobol(sur):
    from SALib.analyze import sobol as sa
    from SALib.sample import sobol as ss
    lo, hi = bounds()
    prob = dict(num_vars=len(PHYS), names=PHYS, bounds=[[a, b] for a, b in zip(lo, hi)])
    Xs = ss.sample(prob, 4096, calc_second_order=False, seed=3)
    rows = []
    for st in P.STYLE:
        mu, _ = sur.predict(X_phys(st, Xs))
        L = np.exp(mu)
        Si = sa.analyze(prob, L, calc_second_order=False, seed=3)
        q = np.percentile(L, [2.5, 50, 97.5])
        for k, v in enumerate(PHYS):
            rows.append(dict(style=st, variable=v, S1=Si["S1"][k], ST=Si["ST"][k], ST_conf=Si["ST_conf"][k],
                             L_med_nH=q[1], half95_pct=50 * (q[2] - q[0]) / q[1],
                             d1_half_range_pct=100 * P.STYLE[st][1] * P.RC_TOL / P.STYLE[st][0]))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "sobol_phys.csv", index=False)
    print(S.pivot_table(index="style", columns="variable", values="ST").round(3).to_string(), flush=True)
    print(S.groupby("style")[["L_med_nH", "half95_pct", "d1_half_range_pct"]].first().round(3), flush=True)


def share_map(sur):
    """Variance shares from an additive (first-order) decomposition: conditional-variance by binning."""
    rng = np.random.default_rng(5)
    rows = []
    for d1n in (0.076, 0.099, 0.116, 0.150, 0.210):
        for tol in (1.0, 2.0, 3.0, 4.0, 5.0):
            U = sample(40000, rng, tol)
            L = np.exp(sur.predict(X_phys(None, U, d1n=d1n))[0])
            V = L.var()
            sh = {}
            for k, v in ((0, "rc"), (5, "bump"), (6, "dx_die"), (4, "hole")):
                b = np.digitize(U[:, k], np.quantile(U[:, k], np.linspace(0, 1, 41)[1:-1]))
                m = pd.Series(L).groupby(b).mean()
                sh[v] = m.var() / V
            rows.append(dict(d1_nom_mm=d1n, rc_tol_pts=tol, **{f"share_{k}": x for k, x in sh.items()},
                             half95_pct=50 * np.ptp(np.percentile(L, [2.5, 97.5])) / np.median(L)))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "share_map.csv", index=False)
    print(M.round(3).to_string(), flush=True)


def yield_curve(sur):
    rng = np.random.default_rng(9)
    q = sur.q[0.05]
    rows = []
    for st in P.STYLE:
        Xn = X_phys(st, np.array([[0, 1, 1, P.RHO_REF, 0.30, 0.100, 0.0]]))
        Lnom = float(np.exp(sur.predict(Xn)[0][0]))
        for spec in (1.03, 1.05):
            for tol in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
                U = sample(200_000, rng, tol)
                mu, sd = sur.predict(X_phys(st, U))
                Lup, Lmid = np.exp(mu + q * sd), np.exp(mu)
                rows.append(dict(style=st, L_nom_nH=Lnom, spec=spec, rc_tol_pts=tol,
                                 yield_conservative=float(np.mean(Lup <= spec * Lnom)),
                                 yield_point=float(np.mean(Lmid <= spec * Lnom))))
    Y = pd.DataFrame(rows)
    Y.to_csv(OUT / "yield.csv", index=False)
    print(Y.round(4).to_string(), flush=True)


def robust_vs_nominal(sur):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize
    rng = np.random.default_rng(31)
    Ut = sample(256, rng)
    q95 = sur.q[0.05]
    nom_u = np.array([[0, 1, 1, P.RHO_REF, 0.30, 0.100, 0.0]])

    def robust(d):
        st = p5_opt.PREPREG_NAME[p5_opt.PREPREG.index(d["d1"])]
        mu, sd = sur.predict(X_phys(st, Ut, design=d))
        return float(np.percentile(np.exp(mu + q95 * sd), 95))

    def nominal(d):
        st = p5_opt.PREPREG_NAME[p5_opt.PREPREG.index(d["d1"])]
        return float(np.exp(sur.predict(X_phys(st, nom_u, design=d))[0][0]))

    fronts = {}
    for name, fobj in (("robust", robust), ("nominal", nominal)):
        class Prob(ElementwiseProblem):
            def __init__(self):
                super().__init__(n_var=5, n_obj=2, xl=np.array([0, 3, 0.8, 0.6, 0.8]),
                                 xu=np.array([3, 7, 1.8, 1.6, 1.8]))

            def _evaluate(self, x, out, *a, **k):
                d = p5_opt.decode(x)
                out["F"] = [fobj(d), -p5_opt.W * (d["l_vin"] + d["l_sw"] + d["l_gnd"])]
        res = minimize(Prob(), NSGA2(pop_size=60), ("n_gen", 80), seed=5, verbose=False)
        rows = []
        for x in res.X:
            d = p5_opt.decode(x)
            rows.append(dict(front=name, **d, area=p5_opt.W * (d["l_vin"] + d["l_sw"] + d["l_gnd"]),
                             L_nominal=nominal(d), L95_robust=robust(d)))
        fronts[name] = pd.DataFrame(rows).drop_duplicates().sort_values("area")
    R = pd.concat(fronts.values())
    R.to_csv(OUT / "robust_vs_nominal.csv", index=False)
    # compare at equal copper area: interpolate each front's robust L95 on a common area grid
    a = np.linspace(max(f.area.min() for f in fronts.values()), min(f.area.max() for f in fronts.values()), 25)
    lr = np.interp(a, fronts["robust"].area, fronts["robust"].L95_robust)
    ln = np.interp(a, fronts["nominal"].area, fronts["nominal"].L95_robust)
    print("robust-L95 of nominal-optimal minus robust-optimal designs at equal area: max %.4f nH (%.2f %%), "
          "mean %.4f nH" % ((ln - lr).max(), 100 * ((ln - lr) / lr).max(), (ln - lr).mean()), flush=True)
    print("prepregs/vias used:", R.groupby("front")[["d1", "n_via"]].agg(lambda s: sorted(set(s))).to_string())


def bench(sur):
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    Cm = pd.read_csv(ROOT / "results" / "phase4" / "campaign.csv")
    Cm = Cm[Cm.err.isna()]
    tr, te = Cm[Cm.set == "train"], Cm[Cm.set == "test"]
    sc = lambda X: 2 * (np.asarray(X, float) - C.LO) / (C.HI - C.LO) - 1     # noqa: E731
    Xtr, ytr, Xte, yte = sc(tr[C.VARS]), np.log(tr.L_nH.values), sc(te[C.VARS]), te.L_nH.values

    def leg(X, deg):
        # total-degree Legendre basis via polynomial features of Legendre polynomials P1..Pdeg per variable
        from numpy.polynomial import legendre
        cols = [np.ones(len(X))]
        import itertools
        n = X.shape[1]
        Pk = [[legendre.legval(X[:, j], [0] * k + [1]) for k in range(deg + 1)] for j in range(n)]
        for tot in range(1, deg + 1):
            for comb in itertools.combinations_with_replacement(range(n), tot):
                cnt = np.bincount(comb, minlength=n)
                v = np.ones(len(X))
                for j in range(n):
                    if cnt[j]:
                        v = v * Pk[j][cnt[j]]
                cols.append(v)
        return np.column_stack(cols)

    rows = []
    mu, _ = sur.predict(te[C.VARS].values)
    e = 100 * (np.exp(mu) / yte - 1)
    rows.append(dict(model="GP (Matern 5/2, ARD)", n_terms=np.nan, rmse_pct=np.sqrt(np.mean(e ** 2)),
                     max_pct=np.abs(e).max()))
    best = None
    for deg in (1, 2, 3):
        A = leg(Xtr, deg)
        if A.shape[1] >= len(Xtr):
            continue
        H = A @ np.linalg.pinv(A)
        r = ytr - H @ ytr
        loo = np.sqrt(np.mean((r / (1 - np.diag(H))) ** 2))
        if best is None or loo < best[0]:
            best = (loo, deg)
    deg = best[1]
    coef = np.linalg.lstsq(leg(Xtr, deg), ytr, rcond=None)[0]
    e = 100 * (np.exp(leg(Xte, deg) @ coef) / yte - 1)
    rows.append(dict(model=f"PCE (Legendre, total degree {deg}, LOO-selected)", n_terms=leg(Xtr, deg).shape[1],
                     rmse_pct=np.sqrt(np.mean(e ** 2)), max_pct=np.abs(e).max()))
    errs = []
    for seed in range(5):
        nn = MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=1e-4, max_iter=20000, tol=1e-9, random_state=seed)
        ym, ys = ytr.mean(), ytr.std()
        nn.fit(Xtr, (ytr - ym) / ys)
        errs.append(100 * (np.exp(nn.predict(Xte) * ys + ym) / yte - 1))
    e = np.array(errs)
    rows.append(dict(model="MLP 2x32 tanh (mean of 5 seeds)", n_terms=np.nan,
                     rmse_pct=float(np.mean(np.sqrt(np.mean(e ** 2, axis=1)))), max_pct=float(np.abs(e).max())))
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "surrogate_bench.csv", index=False)
    print(B.round(3).to_string(), flush=True)


def jackknife(sur):
    from sklearn.base import clone
    Cm = pd.read_csv(ROOT / "results" / "phase4" / "campaign.csv")
    Cm = Cm[Cm.err.isna()]
    tr = Cm[Cm.set.isin(["train", "cal"])]
    te = Cm[Cm.set == "test"]
    V = pd.read_csv(ROOT / "results" / "phase5" / "verify_runs.csv")
    V = V[V.err.isna()]
    X, y = sur._x(tr[C.VARS].values), np.log(tr.L_nH.values)
    gp = clone(sur.gp).set_params(kernel=sur.gp.kernel_, optimizer=None)
    n = len(X)
    Xq = {"test": sur._x(te[C.VARS].values), **{f"verify_{p}": sur._x(V[V.pick == p][C.VARS].values)
                                                for p in V.pick.unique()}}
    yq = {"test": te.L_nH.values, **{f"verify_{p}": V[V.pick == p].L_nH.values for p in V.pick.unique()}}
    preds = {k: np.zeros((n, len(v))) for k, v in Xq.items()}
    R = np.zeros(n)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        g = clone(gp).fit(X[m], y[m])
        R[i] = abs(y[i] - g.predict(X[i:i + 1])[0])
        for k, v in Xq.items():
            preds[k][i] = g.predict(v)
    rows = []
    for a in (0.10, 0.05):
        for k in Xq:
            lo = np.quantile(preds[k] - R[:, None], a, axis=0, method="lower")
            hi = np.quantile(preds[k] + R[:, None], 1 - a, axis=0, method="higher")
            yy = np.log(yq[k])
            rows.append(dict(alpha=a, set=k, n=len(yy), coverage=float(np.mean((yy >= lo) & (yy <= hi))),
                             mean_halfwidth_pct=float(100 * np.mean((np.exp(hi) - np.exp(lo)) / 2 / np.exp((hi + lo) / 2)))))
            if a == 0.05:
                lo2, mid2, hi2 = sur.interval(C_inv(sur, Xq[k]), 0.05)
                rows[-1]["split_conformal_coverage"] = float(np.mean((yq[k] >= lo2) & (yq[k] <= hi2)))
    J = pd.DataFrame(rows)
    J.to_csv(OUT / "jackknife.csv", index=False)
    print(J.round(3).to_string(), flush=True)


def C_inv(sur, Xs):
    return Xs * (C.HI - C.LO) + C.LO


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    import p15_refit
    sur0 = p5_opt.load_sur()            # first-submission surrogate (campaign data only)
    # revised surrogate: trained also on the direct physical runs, which cover the datasheet bump range
    sur = p15_refit.load_rev() if (OUT / "gp_model_rev.pkl").exists() else sur0
    what = sys.argv[1:] or ["sobol", "map", "yield", "robust", "bench", "jack"]
    for name, fn, s_ in (("sobol", sobol, sur), ("map", share_map, sur), ("yield", yield_curve, sur),
                         ("robust", robust_vs_nominal, sur), ("bench", bench, sur0), ("jack", jackknife, sur0)):
        if name in what:
            print(f"==== {name}", flush=True)
            fn(s_)
