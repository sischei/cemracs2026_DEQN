"""Check of the dependence on the TFP level in the CDICE network with random-walk TFP (Section 4.5).

With a permanent shock, an economy that starts at log TFP level zeta, with the same capital per efficiency
unit, is the deterministic economy with effective labor scaled by exp(zeta / (1 - alpha)). The Newton
benchmark solves that economy exactly. The one-period residuals pin the network's dependence on zeta only
weakly, because zeta moves slowly, so this check compares the network's SCC at shifted TFP levels, with the
shocks switched off from 2015 on, to the benchmark. The network includes the (small) effect of risk on the
SCC, which is common to all levels; the check therefore compares the SCC relative to its value at zeta = 0.

  python3 code/check_tfp_level.py [tag]     -> results/tfp_level_check.csv
"""
from __future__ import annotations

import sys

import numpy as np

from cdice_core import ALPHA, BASE_PARAMS, Planner, save_csv
from deqn_cdice import load

LEVELS = (-0.2, -0.1, 0.0, 0.1, 0.2)
YEARS = (2015, 2030, 2050, 2100)


def benchmark(zeta: float, rho: float, psi2: float) -> np.ndarray:
    p = Planner(rho, psi2)
    p.d["al"] = p.d["al"] * np.exp(zeta / (1.0 - ALPHA))
    p.solve()
    return p.prices()["flow"]


def main(tag: str = "stoch") -> None:
    net, model = load(tag)
    rho, psi2 = BASE_PARAMS
    th = np.tile([rho, psi2], (len(LEVELS), 1))
    sim = model.simulate(net, th, 90, zeta0=np.array(LEVELS))["scc"]
    bench = {z: benchmark(z, rho, psi2) for z in LEVELS}
    i0 = LEVELS.index(0.0)
    rows = []
    for j, z in enumerate(LEVELS):
        for yr in YEARS:
            t = yr - 2015
            rel_net = sim[j, t] / sim[i0, t]
            rel_bench = bench[z][t] / bench[0.0][t]
            rows.append({"zeta": z, "year": yr, "scc_net": float(sim[j, t]), "scc_bench": float(bench[z][t]),
                         "rel_net": float(rel_net), "rel_bench": float(rel_bench),
                         "rel_err": float(rel_net / rel_bench - 1.0)})
            print(f"zeta {z:+.1f} {yr}: SCC net {sim[j, t]:7.1f}  Newton {bench[z][t]:7.1f}   "
                  f"relative to zeta = 0: {rel_net:.3f} vs {rel_bench:.3f}")
    save_csv("tfp_level_check.csv", rows)
    print("max |relative error| of the level dependence:", max(abs(r["rel_err"]) for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
