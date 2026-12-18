"""Length of the training paths (Section 4.2): 300 against 1,500 annual time steps.

A DEQN has no terminal condition. At the end of a simulated path, no later state constrains the multipliers, and the
recursions carry an error made there back to earlier dates, discounted over the distance. How long the paths must be
therefore depends on discounting, as the horizon of the Newton benchmark does. The test trains four networks for
deterministic CDICE with fixed parameters and the same number of training steps,

    baseline parameters (rho, psi2) = (0.015, 0.00236)     128 paths of 300 steps,  64 paths of 1,500 steps
    low discounting, steep damages    (0.005, 0.008)       128 paths of 300 steps,  64 paths of 1,500 steps

and compares the SCC of each with the Newton benchmark. One seed per case.

Usage: python3 code/path_length.py train | xargs -P 4 -I CMD bash -c CMD     trains the networks (about 11 min on eight cores)
       python3 code/path_length.py                                           writes results/path_length.csv
"""
from __future__ import annotations

import sys

import numpy as np

from cdice_core import BASE_PARAMS, PARAM_HI, PARAM_LO, Planner, save_csv
from deqn_cdice import load, residual_stats

BASE = (float(BASE_PARAMS[0]), float(BASE_PARAMS[1]))
CORNER = (float(PARAM_LO[0]), float(PARAM_HI[1]))
RUNS = (  # tag, parameters, steps per path, number of paths
    ("pl_base_300", BASE, 300, 128),
    ("pl_base_1500", BASE, 1500, 64),
    ("pl_low_300", CORNER, 300, 128),
    ("pl_low_1500", CORNER, 1500, 64),
)
YEARS = 300          # years compared with the benchmark (2015-2314)
SHOW = 136           # 2015-2150, the years reported in the article
IDX = {"2020": 5, "2050": 35, "2100": 85, "2150": 135, "2200": 185, "2300": 285}


def commands() -> list[str]:
    return [f"python3 -u code/deqn_cdice.py --tag {tag} --fixed {rho} {psi2} --adam 5000 --lm 300 --years {years} "
            f"--paths {paths} --threads 2 > results/logs/{tag}.log 2>&1" for tag, (rho, psi2), years, paths in RUNS]


def exact(rho: float, psi2: float) -> dict:
    sol = Planner(rho, psi2, H=2000 if rho < 0.01 else 1200).solve()
    return {"scc": sol.prices()["flow"][:YEARS], "mu": sol.mu[:YEARS], "T": sol.y[:YEARS, 4]}


def main() -> None:
    rows = []
    for tag, (rho, psi2), years, paths in RUNS:
        net, model = load(tag)
        cfg = model.cfg
        if (cfg.years, cfg.n_paths, tuple(cfg.fixed)) != (years, paths, (rho, psi2)) or cfg.sigma_z != 0.0:
            raise ValueError(f"deqn_{tag} was not trained with the settings of this test")
        theta = np.array([[rho, psi2]])
        ex, sim = exact(rho, psi2), model.simulate(net, theta, YEARS)
        rel = sim["scc"][0] / ex["scc"] - 1.0
        res = residual_stats(model, net, theta, SHOW)[0]
        row = {"tag": tag, "rho": rho, "psi2": psi2, "steps": years, "paths": paths}
        row.update({f"err{y}": float(rel[i]) for y, i in IDX.items()})
        row.update({"max_err_2015_2150": float(np.abs(rel[:SHOW]).max()),
                    "mu_err_max": float(np.abs(sim["mu"][0, :SHOW] - ex["mu"][:SHOW]).max()),
                    "T_err_max": float(np.abs(sim["x"][0, :SHOW, 4] - ex["T"][:SHOW]).max()),
                    "residual_median": float(np.median(res)), "residual_q999": float(np.quantile(res, 0.999))})
        rows.append(row)
        print(f"{tag:13s} rho {rho} psi2 {psi2} {paths:3d} paths of {years:4d} steps: SCC error "
              + " ".join(f"{y} {100 * row[f'err{y}']:+.2f}%" for y in IDX)
              + f"  largest 2015-2150 {100 * row['max_err_2015_2150']:.2f}%", flush=True)
    save_csv("path_length.csv", rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        print("\n".join(commands()))
    else:
        main()
