"""Forward check of the level of the climate shadow values in the Epstein-Zin model (Section 4.6).

The one-period residuals l3-l7 pin down the shadow values only up to the accumulation of their errors over
the effective horizon. This check recomputes the start-of-period value of atmospheric carbon from the accumulated
damages: a unit of carbon is added in 2005, its effect on temperature is propagated through the climate
equations along simulated paths, holding the policy fixed (envelope theorem), and the resulting losses of
output are discounted with the network's stochastic discount factor and growth factors,

    p^A_0 = E_0[ sum_{s>=1} (prod_{j=1}^{s} D_j G_j) dY_s/dM^A_0 ],

and compared with the network's p^A_0 (and the SCC, -p^A_0 / p^k_0, in USD per tC). The two prices share the
policy, the stochastic discount factor, and the marginal value of capital p^k_0, which depends on the network's
q^A_0. Their difference measures how well the one-period recursions for carbon and temperature reproduce the
accumulated discounted damages given these inputs; an error in the shared inputs passes unnoticed. Shocks are discretized
with the 7 x 7 Gauss-Hermite rule, and paths are drawn under the risk-adjusted measure, so that every step
multiplies the weight by the conditional expectation E_t[D G] rather than by a heavy-tailed realization.

The same check from 2005 and from later states (--later): states on simulated paths in 2050 and 2100 at the 5, 25, 50, 75 and
95% quantiles of the network's SCC, which tests the SCC path over time and across the distribution. Every state
has BATCHES independent batches of 600 paths, each with its own random stream, so that the result for a state does
not depend on which other states are computed with it. The batches run in parallel processes.

Usage: python3 check_ez_forward.py TAG [TAG ...]
       python3 check_ez_forward.py --later TAG      (about 20 min on four cores)
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

import dsice_ez as m
from dsice_ez import ALPHA, BETA, ETA, HA, HO, LN2, PHI_M, PI2, TEN, X0, XI1, XI2, allocate, exog, step
from cdice_core import OUT, TEST_SEEDS

N_PATHS, YEARS, SEED = 2000, 1000, 7
BATCHES, BATCH_PATHS = 4, 600


@torch.no_grad()
def forward_value(tag: str, x0: np.ndarray | None = None, n_paths: int = N_PATHS, nodes: int = 7,
                  seed: int = SEED) -> dict | list[dict]:
    """Forward value of atmospheric carbon from 2005 (x0 None) or from each row of x0, n_paths paths per row."""
    net, model = m.load(tag)
    cfg = model.cfg
    model.set_quadrature(nodes)
    psi, gam = cfg.psi, cfg.gamma
    w_q, eps_q = model.w, model.eps
    nq = len(w_q)
    gen = torch.Generator().manual_seed(seed)
    starts = np.atleast_2d(X0 if x0 is None else x0)
    n_all = len(starts) * n_paths
    x = TEN(np.repeat(starts, n_paths, 0))
    e = exog(x[:, 6], cfg.xi)
    al = allocate(x, *net(x), e)
    al0 = al
    dM = torch.zeros(n_all, 3)
    dM[:, 0] = 1.0                                   # one unit (1000 GtC) of atmospheric carbon in 2005
    dTa = torch.zeros(n_all)
    dTo = torch.zeros(n_all)
    logw = torch.zeros(n_all)                      # log of prod D_j G_j
    total = torch.zeros(n_all)
    partial = {}
    for t in range(YEARS):
        # tangent of the climate states from t to t+1, holding emissions fixed
        dforc = ETA / (LN2 * x[:, 1]) * dM[:, 0]
        dTa, dTo = (1.0 - HA - XI2) * dTa + HA * dTo + XI1 * dforc, HO * dTa + (1.0 - HO) * dTo
        dM = dM @ PHI_M.T
        # all quadrature successors of x, the certainty equivalent, and the SDF at each node; the path then
        # moves to one node drawn with probabilities proportional to w_q D_q G_q (the risk-adjusted measure),
        # and the weight grows by the conditional expectation E_t[D G] (importance sampling with discrete shocks)
        rep = lambda v: v.repeat_interleave(nq, 0)
        xq, lgq = step(rep(x), {k: rep(v) for k, v in al.items()}, {k: rep(v) for k, v in e.items()}, cfg.xi,
                       eps_q[:, 0].repeat(n_all), eps_q[:, 1].repeat(n_all))
        eq = exog(xq[:, 6], cfg.xi)
        alq = allocate(xq, *net(xq), eq)
        lgq = lgq.reshape(n_all, nq)
        lgv = lgq + alq["lv"].reshape(n_all, nq)
        log_r = torch.logsumexp(torch.log(w_q)[None, :] + (1.0 - gam) * lgv, 1) / (1.0 - gam)
        log_d = (np.log(BETA) - (lgq + alq["lc"].reshape(n_all, nq) - al["lc"][:, None]) / psi
                 + (1.0 / psi - gam) * (lgv - log_r[:, None]))
        log_dg = torch.log(w_q)[None, :] + log_d + lgq + torch.log(e["n"])[:, None]
        log_mass = torch.logsumexp(log_dg, 1)
        pick = torch.multinomial(torch.exp(log_dg - log_mass[:, None]), 1, generator=gen)[:, 0]
        idx = torch.arange(n_all) * nq + pick
        xn, en = xq[idx], {k: v[idx] for k, v in eq.items()}
        aln = {k: v[idx] for k, v in alq.items()}
        logw = logw + log_mass
        # loss of output at t+1 from the extra warming, per efficiency unit of t+1
        ka = xn[:, 0] ** ALPHA
        netshare = 1.0 - en["th1"] * aln["mu"] ** m.TH2
        dy = -2.0 * PI2 * xn[:, 4] * aln["om"] ** 2 * ka * netshare * dTa
        total = total + torch.exp(logw) * dy
        if t + 1 in (100, 200, 300, 400, 600, 800, 1000):
            partial[t + 1] = total.reshape(len(starts), n_paths).mean(1).numpy()
        x, al, e = xn, aln, en
    rows = []
    for s in range(len(starts)):
        i = s * n_paths
        p_net, pk_net, scale = float(al0["p"][i, 0]), float(al0["pk"][i]), float(al0["zl"][i])
        tot = total[i:i + n_paths]
        est, se = float(tot.mean()), float(tot.std() / np.sqrt(n_paths))
        rows.append({"tag": tag, "year": 2005 + int(round(-np.log1p(-starts[s, 6]) / cfg.xi)),
                     "p_net": p_net, "p_forward": est, "p_forward_se": se, "ratio_net_to_forward": p_net / est,
                     "scc_net": -scale * p_net / pk_net, "scc_forward": -scale * est / pk_net,
                     "scc_forward_se": scale * se / pk_net,
                     "partial_sums": {k: float(v[s]) for k, v in partial.items()}})
    return rows[0] if x0 is None else rows


def later_states(tag: str, years=(2050, 2100), n_sim: int = 4000, seed: int = 11) -> np.ndarray:
    """The initial state, and states on simulated paths in the given years at the 5, 25, 50, 75 and 95% quantiles
    of the network's SCC."""
    net, model = m.load(tag)
    eps = np.random.default_rng(seed).normal(size=(n_sim, max(years) - 2005 + 1, 2))
    sim = model.simulate(net, eps.shape[1], eps)
    rows = [X0]
    for yr in years:
        scc = sim["scc"][:, yr - 2005]
        order = np.argsort(scc)
        for q in (0.05, 0.25, 0.5, 0.75, 0.95):
            rows.append(sim["x"][order[int(q * (n_sim - 1))], yr - 2005])
    return np.array(rows)


def batch(job: tuple[str, np.ndarray, int]) -> dict:
    tag, x0, seed = job
    torch.set_num_threads(1)
    return forward_value(tag, x0[None], n_paths=BATCH_PATHS, seed=seed)[0]


def later_check(tag: str) -> list[dict]:
    states = later_states(tag)
    jobs = [(tag, x0, TEST_SEEDS["dsice_forward"] + BATCHES * s + b) for s, x0 in enumerate(states) for b in range(BATCHES)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        res = list(pool.map(batch, jobs))
    rows = []
    for s, q in enumerate(["initial"] + ["q05", "q25", "q50", "q75", "q95"] * 2):
        part = res[BATCHES * s: BATCHES * (s + 1)]
        fwd = float(np.mean([r["scc_forward"] for r in part]))
        se = float(np.sqrt(np.sum([r["scc_forward_se"] ** 2 for r in part])) / BATCHES)
        rows.append({"tag": tag, "year": part[0]["year"], "quantile": q, "scc_net": part[0]["scc_net"], "scc_forward": fwd,
                     "scc_forward_se": se, "ratio_net_to_forward": part[0]["scc_net"] / fwd,
                     "gap_in_se": (part[0]["scc_net"] - fwd) / se, "paths": BATCHES * BATCH_PATHS,
                     "scc_forward_batches": [r["scc_forward"] for r in part],
                     "seeds": [jobs[BATCHES * s + b][2] for b in range(BATCHES)]})
    return rows


def main() -> None:
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", 3)))
    if sys.argv[1].startswith("--nodes="):
        nodes = int(sys.argv[1].split("=")[1])
        for tag in sys.argv[2:]:
            r = forward_value(tag, nodes=nodes)
            print(f"{tag} with {nodes} x {nodes} nodes: SCC2005 net {r['scc_net']:.2f} forward {r['scc_forward']:.2f} "
                  f"ratio {r['ratio_net_to_forward']:.4f}")
        return
    if sys.argv[1] == "--later":
        tag = sys.argv[2]
        rows = later_check(tag)
        for r in rows:
            print(f"{r['year']} {r['quantile']:7s}: SCC net {r['scc_net']:8.2f}  forward {r['scc_forward']:8.2f} "
                  f"+- {r['scc_forward_se']:.2f}  ratio {r['ratio_net_to_forward']:.4f}  gap {r['gap_in_se']:+.1f} se  batches "
                  + " ".join(f"{v:.1f}" for v in r["scc_forward_batches"]))
        (OUT / f"dsice_{tag}_forward_later.json").write_text(json.dumps(rows, indent=1) + "\n")
        return
    rows = [forward_value(tag) for tag in sys.argv[1:]]
    for r in rows:
        print(json.dumps(r, indent=1))
    (OUT / "dsice_ez_forward_check.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
