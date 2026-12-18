"""Compare the deterministic (parameterized) CDICE DEQN with exact Newton solutions.

Evaluates the network at 20 parameter values (baseline, the four corners of the box,
and 15 random interior points) and writes
  results/cdice_det_vs_exact.csv        summary per parameter value
  results/cdice_det_paths.csv           baseline paths 2015-2150 (exact, DEQN, BAU)
  results/cdice_det_scc_errors.csv      relative SCC error per year and parameter value
"""
from __future__ import annotations

import sys

import numpy as np

from cdice_core import BASE_PARAMS, PARAM_HI, PARAM_LO, Planner, save_csv
from deqn_cdice import load, residual_stats

YEARS = 300
SHOW = 136   # 2015-2150


def exact(rho: float, psi2: float, bau: bool = False) -> dict:
    sol = Planner(rho, psi2, H=2000 if rho < 0.01 else 1200, bau=bau).solve()
    p = sol.prices()
    return {"scc": p["flow"][:YEARS], "mu": sol.mu[:YEARS], "T": sol.y[:YEARS, 4], "k": sol.y[:YEARS, 0]}


def points() -> np.ndarray:
    pts = [BASE_PARAMS] + [(a, b) for a in (PARAM_LO[0], PARAM_HI[0]) for b in (PARAM_LO[1], PARAM_HI[1])]
    rng = np.random.default_rng(11)
    pts += list(PARAM_LO + (PARAM_HI - PARAM_LO) * rng.random((15, 2)))
    return np.array(pts)


def compare(tag: str, pts: np.ndarray, verbose: bool = True) -> list[dict]:
    net, model = load(tag)
    sim = model.simulate(net, pts, YEARS)
    rows, err_rows = [], []
    for i, (rho, psi2) in enumerate(pts):
        ex = exact(rho, psi2)
        scc, mu, T = sim["scc"][i], sim["mu"][i], sim["x"][i, :, 4]
        rel = scc / ex["scc"] - 1.0
        row = {"rho": rho, "psi2": psi2, "scc2020": ex["scc"][5], "scc2050": ex["scc"][35], "scc2100": ex["scc"][85], "err2020": rel[5], "err2050": rel[35],
               "err2100": rel[85], "max_err_2015_2150": np.max(np.abs(rel[:SHOW])),
               "mu_err_max": np.max(np.abs(mu[:SHOW] - ex["mu"][:SHOW])),
               "T_err_max": np.max(np.abs(T[:SHOW] - ex["T"][:SHOW]))}
        rows.append(row)
        err_rows += [{"point": i, "rho": rho, "psi2": psi2, "year": 2015 + t, "rel_err": rel[t]} for t in range(SHOW)]
        if i == 0:
            bau = exact(rho, psi2, bau=True)
            save_csv("cdice_det_paths.csv", [
                {"year": 2015 + t, "mu_exact": ex["mu"][t], "mu_deqn": mu[t], "T_exact": ex["T"][t], "T_deqn": T[t],
                 "T_bau": bau["T"][t], "scc_exact": ex["scc"][t], "scc_deqn": scc[t]} for t in range(SHOW)])
        if verbose:
            print("rho %.4f psi2 %.5f  SCC20 %7.2f  err20 %+.4f err50 %+.4f err100 %+.4f max %.4f  mu %.4f  T %.4f" % (
                rho, psi2, row["scc2020"], row["err2020"], row["err2050"], row["err2100"],
                row["max_err_2015_2150"], row["mu_err_max"], row["T_err_max"]), flush=True)
    save_csv("cdice_det_vs_exact.csv", rows)
    save_csv("cdice_det_scc_errors.csv", err_rows)
    res = residual_stats(model, net, pts, 200)
    print("residuals (max over paths, years 0-150) per equation:", np.round(res[:, :151].max((0, 1)), 6))
    print("max |SCC error| 2015-2150 over all points: %.4f; median over points: %.4f" % (
        max(r["max_err_2015_2150"] for r in rows), np.median([r["max_err_2015_2150"] for r in rows])))
    return rows


if __name__ == "__main__":
    compare(sys.argv[1] if len(sys.argv) > 1 else "det", points())
