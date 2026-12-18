"""Uncertainty quantification of the SCC in stochastic CDICE with uncertain (rho, psi_2).

Uses the parameterized stochastic DEQN (results/deqn_stoch.*). For a parameter vector
theta, the quantity of interest is m_t(theta) = E[SCC_t | theta], the expectation over
productivity shocks, estimated from N_MC simulated paths with common random numbers
(the same shocks for every theta). Steps:

1. Gaussian-process surrogates of m_t for 2020, 2050, 2100: a Latin-hypercube start and
   Bayesian active learning (posterior-variance acquisition), with leave-one-out errors
   and errors on independent test points.
2. Sobol and Shapley indices of the parameters from the GP means (exact 2-D quadrature),
   checked against direct simulation on the same quadrature grid.
3. Law of total variance over time, Var(SCC_t) = Var_theta(m_t) + E_theta[Var(SCC_t | theta)],
   and the split of the parameter part into rho, psi_2, and interaction (direct simulation).
4. Quantiles of SCC_t across productivity shocks at three fixed parameter values.
5. Univariate effects U_i(theta_i) = E[m_t(theta) | theta_i] from the GP means.
6. A one-dimensional illustration of GP regression and BAL in rho (Figure 12).
7. First-order Sobol indices on the GP for narrower ranges of psi_2.
"""
from __future__ import annotations

import csv
import json
import sys
import time

import numpy as np
from scipy.stats import qmc

from cdice_core import BASE_PARAMS, OUT, PARAM_HI, PARAM_LO, TEST_SEEDS, save_csv
from deqn_cdice import load
from gp_surrogate import Matern52GP, gauss_legendre_2d, sobol_shapley_2d

LO, HI = np.asarray(PARAM_LO, float), np.asarray(PARAM_HI, float)
N_MC = 1000
YEARS = 86                      # 2015-2100
QOI = {"2020": 5, "2050": 35, "2100": 85}
N_START, N_MAX = 8, 40
N_TEST = 200
N_NEW = 20                      # independent sets of shocks in the test with new shocks
GL_ORDER = 24
SEED = 2026


def to_theta(u: np.ndarray) -> np.ndarray:
    return LO + (HI - LO) * np.atleast_2d(u)


class Evaluator:
    """Monte Carlo SCC statistics under the stochastic DEQN with common random numbers."""

    def __init__(self, tag: str = "stoch", n_mc: int = N_MC) -> None:
        self.net, self.model = load(tag)
        rng = np.random.default_rng(SEED)
        self.eps = rng.normal(size=(n_mc, YEARS))
        self.n_mc = n_mc
        self.calls = 0

    def paths(self, theta: np.ndarray) -> np.ndarray:
        """SCC paths, array (n_theta, n_mc, YEARS)."""
        theta = np.atleast_2d(theta)
        out = []
        for chunk in np.array_split(theta, max(1, len(theta) // 16)):
            th = np.repeat(chunk, self.n_mc, axis=0)
            eps = np.tile(self.eps, (len(chunk), 1))
            scc = self.model.simulate(self.net, th, YEARS, eps)["scc"]
            out.append(scc.reshape(len(chunk), self.n_mc, YEARS))
        self.calls += len(theta)
        return np.concatenate(out, 0)

    def moments(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.paths(theta)
        return p.mean(1), p.var(1)


def fit_gps(u: np.ndarray, y: dict[str, np.ndarray]) -> dict[str, Matern52GP]:
    return {k: Matern52GP(u, v).fit() for k, v in y.items()}


def surrogate(ev: Evaluator) -> tuple[dict[str, Matern52GP], list[dict], list[dict], np.ndarray]:
    sampler = qmc.LatinHypercube(d=2, seed=SEED)
    u = sampler.random(N_START)
    m, _ = ev.moments(to_theta(u))
    y = {k: m[:, t] for k, t in QOI.items()}
    phase = ["LHS"] * N_START
    test_u = np.random.default_rng(SEED + 1).random((N_TEST, 2))
    test_m, _ = ev.moments(to_theta(test_u))
    cand = qmc.Sobol(d=2, seed=SEED + 2).random(1024)
    log = []
    while True:
        gps = fit_gps(u, y)
        row = {"n": len(u)}
        for k, gp in gps.items():
            loo = gp.loo_residuals()
            truth = test_m[:, QOI[k]]
            row[f"loo_rel_{k}"] = float(np.sqrt(np.mean((loo / y[k]) ** 2)))
            row[f"test_rel_{k}"] = float(np.sqrt(np.mean((gp.predict(test_u) / truth - 1.0) ** 2)))
            row[f"test_max_{k}"] = float(np.max(np.abs(gp.predict(test_u) / truth - 1.0)))
        log.append(row)
        if len(u) >= N_MAX:
            break
        # acquisition: posterior variance (sigma_m = 0), summed over QoIs after scaling
        score = sum(gp.predict(cand, return_var=True)[1] / np.var(y[k]) for k, gp in gps.items())
        j = int(np.argmax(score))
        new = cand[j:j + 1]
        cand = np.delete(cand, j, axis=0)
        mn, _ = ev.moments(to_theta(new))
        u = np.vstack((u, new))
        for k, t in QOI.items():
            y[k] = np.append(y[k], mn[0, t])
        phase.append("BAL")
    design = [{"order": i, "phase": phase[i], "u_rho": u[i, 0], "u_psi2": u[i, 1],
               "rho": to_theta(u[i])[0, 0], "psi2": to_theta(u[i])[0, 1],
               **{f"scc{k}": y[k][i] for k in QOI}} for i in range(len(u))]
    return gps, design, log, u, test_u, test_m


def save_test(gps: dict[str, Matern52GP], test_u: np.ndarray, test_m: np.ndarray) -> None:
    """Held-out test points (never used to fit the GPs): simulated values and GP predictions."""
    th = to_theta(test_u)
    rows = []
    for i in range(len(test_u)):
        row = {"u_rho": test_u[i, 0], "u_psi2": test_u[i, 1], "rho": th[i, 0], "psi2": th[i, 1]}
        for k, t in QOI.items():
            row[f"scc{k}"] = test_m[i, t]
            row[f"gp{k}"] = float(gps[k].predict(test_u[i:i + 1])[0])
        rows.append(row)
    save_csv("uq_test.csv", rows)


def univariate_effects(gps: dict[str, Matern52GP]) -> list[dict]:
    """E[SCC_t | rho] and E[SCC_t | psi_2] on 41 values of each parameter, and the mean E[SCC_t]."""
    grid = np.linspace(0, 1, 41)
    xq, wq = gauss_legendre_2d(GL_ORDER)
    nodes = xq.reshape(GL_ORDER, GL_ORDER, 2)[0, :, 1]
    w2 = np.outer(wq, wq).ravel()
    uni = []
    for k in QOI:
        eff_rho = gps[k].predict(np.array([[a, b] for a in grid for b in nodes])).reshape(41, GL_ORDER) @ wq
        eff_psi = gps[k].predict(np.array([[a, b] for b in grid for a in nodes])).reshape(41, GL_ORDER) @ wq
        mean = float(w2 @ gps[k].predict(xq))
        uni += [{"qoi": k, "u": g, "rho": LO[0] + (HI[0] - LO[0]) * g, "psi2": LO[1] + (HI[1] - LO[1]) * g,
                 "effect_rho": a, "effect_psi2": b, "mean": mean} for g, a, b in zip(grid, eff_rho, eff_psi)]
    return uni


def new_shock_test() -> list[dict]:
    """The test at the 200 held-out points (uq_test.csv) repeated with N_NEW independent sets of new shocks. With the
    shocks of the fit, the test measures how well the GP interpolates one simulated surface; new shocks add the Monte
    Carlo error of the simulated means. All points share one set of shocks, so this error is nearly the same at every
    point and differs between sets; the reported value is the root mean square over points and sets."""
    with (OUT / "uq_test.csv").open(encoding="utf-8") as fh:
        stored = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    gp = {k: np.array([r[f"gp{k}"] for r in stored]) for k in QOI}
    old = {k: np.array([r[f"scc{k}"] for r in stored]) for k in QOI}
    theta = to_theta(np.array([[r["u_rho"], r["u_psi2"]] for r in stored]))
    ev = Evaluator()
    msq = lambda a, b: float(np.mean((a / b - 1.0) ** 2))
    err: dict = {k: {"gp": [], "old": [], "se": []} for k in QOI}
    for i in range(N_NEW):
        ev.eps = np.random.default_rng([TEST_SEEDS["gp_shocks"], i]).normal(size=ev.eps.shape)
        new, var = ev.moments(theta)
        for k, t in QOI.items():
            err[k]["gp"].append(msq(gp[k], new[:, t]))
            err[k]["old"].append(msq(old[k], new[:, t]))
            err[k]["se"].append(float(np.mean(var[:, t] / ev.n_mc / new[:, t] ** 2)))
        print(i + 1, {k: round(float(np.sqrt(err[k]["gp"][-1])), 5) for k in QOI}, flush=True)
    rows = []
    for k in QOI:
        e = {name: np.array(v) for name, v in err[k].items()}
        rows.append({"qoi": k, "gp_vs_same_shocks": float(np.sqrt(msq(gp[k], old[k]))),
                     "gp_vs_new_shocks": float(np.sqrt(e["gp"].mean())), "old_vs_new_shocks": float(np.sqrt(e["old"].mean())),
                     "mc_standard_error": float(np.sqrt(e["se"].mean())), "shock_sets": N_NEW,
                     "gp_vs_new_shocks_min": float(np.sqrt(e["gp"].min())),
                     "gp_vs_new_shocks_max": float(np.sqrt(e["gp"].max()))})
        print(" ".join(f"{a} {b:.4g}" if a != "qoi" else b for a, b in rows[-1].items()), flush=True)
    save_csv("uq_test_new_shocks.csv", rows)
    return rows


def cap_shares(ev: Evaluator) -> list[dict]:
    """Share of the simulated paths on which abatement is at its upper bound, at the corners of the box and the baseline."""
    rows = []
    for th in (BASE_PARAMS, (LO[0], LO[1]), (LO[0], HI[1]), (HI[0], LO[1]), (HI[0], HI[1])):
        mu = ev.model.simulate(ev.net, np.tile(th, (ev.n_mc, 1)), YEARS, ev.eps)["mu"]
        rows += [{"rho": th[0], "psi2": th[1], "year": int(k), "share_at_bound": float((mu[:, t] >= 1.0).mean())}
                 for k, t in QOI.items()]
    return rows


def main() -> None:
    t0 = time.perf_counter()
    ev = Evaluator()
    meta: dict = {"n_mc": N_MC, "n_start": N_START, "n_max": N_MAX, "gl_order": GL_ORDER}

    # 1. GP + BAL surrogates
    gps, design, log, u, test_u, test_m = surrogate(ev)
    save_csv("uq_design.csv", design)
    save_test(gps, test_u, test_m)
    save_csv("uq_convergence.csv", log)
    print(json.dumps(log[-1], indent=1), flush=True)

    # 2. Sobol/Shapley from the GP and directly
    xq, wq = gauss_legendre_2d(GL_ORDER)
    m_q, v_q = ev.moments(to_theta(xq))
    idx_rows = []
    for k, t in QOI.items():
        for src, vals in (("gp", gps[k].predict(xq)), ("direct", m_q[:, t])):
            idx_rows.append({"qoi": k, "source": src, **sobol_shapley_2d(vals, wq, ("rho", "psi2"))})
    save_csv("uq_indices.csv", idx_rows)
    for r in idx_rows:
        print(f"{r['qoi']} {r['source']:6s} mean {r['mean']:7.2f}  S_rho {r['S_rho']:.3f}  S_psi2 {r['S_psi2']:.3f}"
              f"  S_int {r['S_interaction']:.3f}", flush=True)

    # 3. law of total variance over time (direct, on the quadrature grid)
    w2 = np.outer(wq, wq).ravel()
    split = []
    for t in range(5, YEARS):
        mean = float(w2 @ m_q[:, t])
        var_par = float(w2 @ (m_q[:, t] - mean) ** 2)
        var_shock = float(w2 @ v_q[:, t])
        s = sobol_shapley_2d(m_q[:, t], wq, ("rho", "psi2"))
        split.append({"year": 2015 + t, "mean": mean, "var_params": var_par, "var_shocks": var_shock,
                      "share_params": var_par / (var_par + var_shock), "S_rho": s["S_rho"], "S_psi2": s["S_psi2"],
                      "S_interaction": s["S_interaction"]})
    save_csv("uq_variance_split.csv", split)

    # 4. SCC paths under productivity shocks at three fixed parameter values (theta is fixed along
    #    every path, as in the model): the baseline and the corners with the lowest and highest SCC
    cases = {"baseline": BASE_PARAMS, "high": (LO[0], HI[1]), "low": (HI[0], LO[1])}
    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    fan, sims = [], {}
    for name, th in cases.items():
        sims[name] = ev.paths(np.array([th]))[0]
        fan += [{"case": name, "rho": th[0], "psi2": th[1], "year": 2015 + t,
                 **{f"q{int(q * 100)}": float(np.quantile(sims[name][:, t], q)) for q in qs}} for t in range(5, YEARS)]
    save_csv("uq_fan.csv", fan)
    base = sims["baseline"]

    # 5. univariate effects from the GP means, integrated over the other parameter with the same rule as the indices
    save_csv("uq_univariate.csv", univariate_effects(gps))
    save_csv("uq_cap_shares.csv", cap_shares(ev))

    # surface of E[SCC_2020] for the figure
    gs = np.linspace(0, 1, 61)
    uu = np.array([[a, b] for a in gs for b in gs])
    mean20, var20 = gps["2020"].predict(uu, return_var=True)
    save_csv("uq_surface.csv", [{"u_rho": a, "u_psi2": b, "rho": to_theta([a, b])[0, 0], "psi2": to_theta([a, b])[0, 1],
                                 "scc2020": m, "sd2020": np.sqrt(v)} for (a, b), m, v in zip(uu, mean20, var20)])

    # 6. one-dimensional GP/BAL illustration in rho (psi_2 at its baseline)
    ub = (BASE_PARAMS[1] - LO[1]) / (HI[1] - LO[1])
    line = np.linspace(0, 1, 101)
    truth = ev.moments(to_theta(np.column_stack((line, np.full(101, ub)))))[0][:, QOI["2020"]]
    steps = one_dim_bal(ev, ub, line, truth)
    save_csv("uq_bal1d.csv", steps)

    # 7. first-order Sobol indices on the GP surrogate when the psi_2 range is narrowed to
    #    [psi_lo, psi_bar] (rho keeps its full range); milliseconds per range
    t7 = time.perf_counter()
    ranges = []
    for frac in np.linspace(0.1, 1.0, 37):
        sub = xq.copy()
        sub[:, 1] *= frac
        for k in ("2020", "2100"):
            r = sobol_shapley_2d(gps[k].predict(sub), wq, ("rho", "psi2"))
            ranges.append({"qoi": k, "psi2_upper": LO[1] + frac * (HI[1] - LO[1]), "S_rho": r["S_rho"],
                           "S_psi2": r["S_psi2"], "S_interaction": r["S_interaction"]})
    meta["range_seconds"] = time.perf_counter() - t7
    save_csv("uq_ranges.csv", ranges)

    meta.update({"evaluations": ev.calls, "seconds": time.perf_counter() - t0,
                 "final": log[-1], "baseline_mean2020": float(base[:, 5].mean()),
                 "baseline_sd2100_rel": float(base[:, 85].std() / base[:, 85].mean())})
    (OUT / "uq_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


class GP1D:
    """One-dimensional Matern-5/2 GP with a linear trend for the illustration (fixed length scale)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, ell: float = 0.35) -> None:
        self.x, self.ell = np.asarray(x, float), ell
        A = np.column_stack((np.ones_like(self.x), self.x))
        self.beta = np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - A @ self.beta
        self.amp = max(float(np.std(r)), 1e-3 * float(np.abs(y).mean()))
        K = self.k(self.x, self.x) + 1e-10 * np.eye(len(self.x))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, r))

    def k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        r = np.sqrt(5.0) * np.abs(a[:, None] - b[None, :]) / self.ell
        return self.amp ** 2 * (1 + r + r * r / 3) * np.exp(-r)

    def predict(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ks = self.k(xs, self.x)
        mean = self.beta[0] + self.beta[1] * xs + ks @ self.alpha
        v = np.linalg.solve(self.L, ks.T)
        return mean, np.maximum(self.amp ** 2 - (v * v).sum(0), 0.0)


def one_dim_bal(ev: Evaluator, ub: float, line: np.ndarray, truth: np.ndarray) -> list[dict]:
    xs = [0.05, 0.5, 0.95]
    rows = []
    for step in range(3):
        y = ev.moments(to_theta(np.column_stack((xs, np.full(len(xs), ub)))))[0][:, QOI["2020"]]
        gp = GP1D(np.array(xs), y)
        mean, var = gp.predict(line)
        rows += [{"step": step, "u": a, "rho": LO[0] + (HI[0] - LO[0]) * a, "truth": tr, "mean": m, "sd": np.sqrt(v),
                  "is_data": int(np.any(np.isclose(a, xs, atol=1e-9)))} for a, tr, m, v in zip(line, truth, mean, var)]
        rows += [{"step": step, "u": a, "rho": LO[0] + (HI[0] - LO[0]) * a, "truth": np.nan, "mean": b, "sd": 0.0,
                  "is_data": 2} for a, b in zip(xs, y)]
        xs.append(float(line[int(np.argmax(var))]))
    return rows


if __name__ == "__main__":
    if sys.argv[1:] != ["new-shocks"]:      # with this argument, only the test with new shocks, from the stored results
        main()
    new_shock_test()
