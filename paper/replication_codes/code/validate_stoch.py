"""Pointwise validation of the parameterized stochastic CDICE DEQN.

At each parameter point theta_i of POINTS, a separate network is trained with theta fixed
(tag fix{i}, same recipe). The parameterized network (tag stoch) is judged against it, point
by point, as in Scheidegger and Surbek (Kritik der Neuronalen Vernunft): expected SCC in
2020, 2050, 2100 under common random shocks, the SCC along each shock path, and the
residuals of both networks at that point with an 11-node quadrature rule.

Usage:  python3 validate_stoch.py train          # prints the independent training commands
        python3 validate_stoch.py continuation   # prints the continuation run (after train)
        python3 validate_stoch.py         # compares, writes results/uq_pointwise.csv
        python3 validate_stoch.py TAG OUT # same for the network TAG, writes results/OUT
"""
from __future__ import annotations

import sys

import numpy as np

from cdice_core import BASE_PARAMS, PARAM_HI, PARAM_LO, save_csv
from deqn_cdice import load, residual_stats

POINTS = np.array([BASE_PARAMS,
                   (PARAM_LO[0], PARAM_LO[1]), (PARAM_LO[0], PARAM_HI[1]),
                   (PARAM_HI[0], PARAM_LO[1]), (PARAM_HI[0], PARAM_HI[1]),
                   (0.008, 0.006)])
YEARS = 86
N_MC = 500
IDX = {"2020": 5, "2050": 35, "2100": 85}


CONTINUATION = {2: 1}   # fix2 (low discounting, steep damages) starts from fix1; a run from scratch (fix2_scratch) agrees to 0.23%


def commands(stage: str = "train") -> list[str]:
    """stage 'train': independent runs (in parallel); stage 'continuation': runs that start from another point."""
    out = []
    for i, (r, p) in enumerate(POINTS):
        base = f"python3 -u code/deqn_cdice.py --tag fix{i} --sigma-z 0.0125 --unit-root --fixed {r} {p} --threads 2"
        if i in CONTINUATION and stage == "continuation":
            out.append(f"{base} --init fix{CONTINUATION[i]} --adam 0 --lm 400 > results/logs/fix{i}.log 2>&1")
        elif i not in CONTINUATION and stage == "train":
            out.append(f"{base} --adam 5000 --lm 300 > results/logs/fix{i}.log 2>&1")
    return out


def main(tag: str = "stoch", out: str = "uq_pointwise.csv") -> None:
    net_s, mod_s = load(tag)
    eps = np.random.default_rng(99).normal(size=(N_MC, YEARS))
    rows = []
    for i, theta in enumerate(POINTS):
        net_f, mod_f = load(f"fix{i}")
        th = np.tile(theta, (N_MC, 1))
        a = mod_s.simulate(net_s, th, YEARS, eps)["scc"]
        b = mod_f.simulate(net_f, th, YEARS, eps)["scc"]
        path_err = np.abs(a[:, 5:] / b[:, 5:] - 1.0).max(1)
        res_s = residual_stats(mod_s, net_s, th[:64], 150, n_quad=11).reshape(-1, 7)
        res_f = residual_stats(mod_f, net_f, th[:64], 150, n_quad=11).reshape(-1, 7)
        row = {"rho": theta[0], "psi2": theta[1]}
        for k, t in IDX.items():
            row[f"scc{k}_fixed"] = b[:, t].mean()
            row[f"err{k}"] = a[:, t].mean() / b[:, t].mean() - 1.0
        row.update({"path_err_median": np.median(path_err), "path_err_max": path_err.max(),
                    "res_mean_param": res_s.mean(), "res_q999_param": np.quantile(res_s, 0.999),
                    "res_mean_fixed": res_f.mean(), "res_q999_fixed": np.quantile(res_f, 0.999)})
        rows.append(row)
        print(" ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    save_csv(out, rows)
    errs = np.array([[r[f"err{k}"] for k in IDX] for r in rows])
    print("max |error| of E[SCC] over points and years: %.4f" % np.abs(errs).max())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("train", "continuation"):
        print("\n".join(commands(sys.argv[1])))
    elif len(sys.argv) > 2:
        main(sys.argv[1], sys.argv[2])
    else:
        main()
