"""Checks of the DSICE deep equilibrium nets against the deterministic benchmark and Cai and Lontzek (2019).

  python3 eval_dsice.py det   deterministic network vs. dsice_det_psi1.5.csv (SCC path, abatement, C0, I0)
  python3 eval_dsice.py ez    stochastic network: SCC statistics from simulated paths vs. their Table 2,
                              residuals on fresh paths with the training rule and a finer one
  python3 eval_dsice.py fan TAG     percentiles of the SCC across 10,000 paths, 2005-2100 (figure data)
  python3 eval_dsice.py gamma TAG   network with gamma as a pseudo-state: SCC_2005 over gamma vs. their
                              Table 6, statistics at gamma = 10 vs. Table 2, residuals over the gamma range
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np
import torch

from cdice_core import OUT, save_csv
from dsice_ez import ALPHA, DELTA, X0, allocate, exog, load

CL_TABLE2 = {2020: (87, 18, 1.924, 0.087), 2050: (158, 71, 2.153, 0.184), 2100: (357, 247, 2.457, 0.279)}
CL_SCC2005 = {"det": 94, "ez": 61}
CL_TABLE6 = {1.5: {"DICE-CJL": 94, 2: 86, 5: 71, 10: 61, 15: 57, "inf": 45},
             0.5: {"DICE-CJL": 37, 2: 39, 5: 49, 10: 60, 15: 66, "inf": 76}}


def first_period(net, model, gamma=None) -> dict:
    x = torch.as_tensor(X0[None, :])
    if model.cfg.gamma_range:
        x = torch.cat((x, torch.full((1, 1), float(gamma))), 1)
    with torch.no_grad():
        e = exog(x[:, 6], model.cfg.xi)
        al = allocate(x, *net(x), e)
    zl = float(al["zl"][0])
    k = float(x[0, 0])
    y = float(al["om"][0]) * k ** ALPHA
    inv = float(al["kend"][0]) - (1.0 - DELTA) * k
    return {"C0": float(al["c"][0]) * zl, "I0": inv * zl, "I_Y0": inv / y, "mu0": float(al["mu"][0]),
            "scc2005": float(-al["zl"][0] * al["p"][0, 0] / al["pk"][0])}


def check_det(tag: str = "det") -> None:
    net, model = load(tag)
    bench = list(csv.DictReader(open(OUT / f"dsice_det_psi{model.cfg.psi:g}.csv")))
    years = 400
    sim = model.simulate(net, years)
    rows, err = [], []
    for t in range(years):
        b = bench[t]
        s, sb = float(sim["scc"][0, t]), float(b["scc"])
        rows.append({"year": 2005 + t, "scc_deqn": s, "scc_bench": sb, "rel_err": s / sb - 1.0,
                     "mu_deqn": float(sim["mu"][0, t]), "mu_bench": float(b["mu"])})
        err.append(s / sb - 1.0)
    err = np.abs(np.array(err))
    save_csv(f"dsice_{tag}_vs_bench.csv", rows)
    fp = first_period(net, model)
    with torch.no_grad():
        xs = torch.as_tensor(sim["x"][0, :300])
        res = model.residuals(net, xs).abs()
    out = {"scc2005": fp["scc2005"], "bench_scc2005": float(bench[0]["scc"]), "C0": fp["C0"], "I0": fp["I0"],
           "max_rel_err_2005_2100": float(err[:96].max()), "max_rel_err_2005_2200": float(err[:196].max()),
           "max_rel_err_2005_2404": float(err.max()), "max_abs_mu_err_2005_2200":
           float(max(abs(r["mu_deqn"] - r["mu_bench"]) for r in rows[:196])),
           "residual_mean_on_path": float(res.mean()), "residual_max_on_path": float(res.max())}
    (OUT / f"dsice_{tag}_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def check_ez(tag: str = "ez", n_paths: int = 10000, seed: int = 11) -> None:
    net, model = load(tag)
    rng = np.random.default_rng(seed)
    years = 96
    eps = rng.normal(size=(n_paths, years, 2))
    sim = model.simulate(net, years, eps, keep=False)
    stats = scc_stats(sim["scc"])
    save_csv(f"dsice_{tag}_scc_stats.csv", stats)
    fp = first_period(net, model)
    # residuals on fresh paths, training rule and a finer product rule
    small = model.simulate(net, 300, rng.normal(size=(32, 300, 2)))["x"].reshape(-1, 9)
    xs = torch.as_tensor(small)
    with torch.no_grad():
        r_train = model.residuals(net, xs).abs()
        model.set_quadrature(7)
        r_fine = model.residuals(net, xs).abs()
        model.set_quadrature(model.cfg.n_quad)
    out = {"scc2005": fp["scc2005"], "cl_scc2005": CL_SCC2005["ez"], "I_Y0": fp["I_Y0"], "C0": fp["C0"], "I0": fp["I0"],
           "mu0": fp["mu0"], "residual_mean_train_rule": float(r_train.mean()),
           "residual_max_train_rule": float(r_train.max()), "residual_mean_7x7": float(r_fine.mean()),
           "residual_max_7x7": float(r_fine.max()),
           "residual_mean_by_eq_7x7": r_fine.mean(0).tolist()}
    (OUT / f"dsice_{tag}_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    for r in stats:
        print(r)


def fan(tag: str, n_paths: int = 10000, seed: int = 11, years: int = 96, gamma=None) -> None:
    """Percentiles of the SCC across simulated paths, 2005-2100, for the figure of Section 4.6."""
    net, model = load(tag)
    eps = np.random.default_rng(seed).normal(size=(n_paths, years, 2))
    scc = model.simulate(net, years, eps, keep=False, gamma=gamma)["scc"]
    q = np.percentile(scc, [5, 25, 50, 75, 95], axis=0)
    rows = [{"year": 2005 + t, "mean": float(scc[:, t].mean()), "sd": float(scc[:, t].std()), "p5": q[0, t], "p25": q[1, t], "p50": q[2, t],
             "p75": q[3, t], "p95": q[4, t], "sd_log10": float(np.log10(scc[:, t]).std())} for t in range(years)]
    save_csv(f"dsice_{tag}_fan.csv", rows)
    for r in rows[::15]:
        print({k: round(float(v), 3) for k, v in r.items()})


def scc_stats(sim_scc: np.ndarray) -> list[dict]:
    stats = []
    for yr in (2005, 2020, 2050, 2100):
        s = sim_scc[:, yr - 2005]
        row = {"year": yr, "mean": float(s.mean()), "sd": float(s.std()), "mean_log10": float(np.log10(s).mean()),
               "sd_log10": float(np.log10(s).std()), "p10": float(np.percentile(s, 10)),
               "p50": float(np.percentile(s, 50)), "p90": float(np.percentile(s, 90))}
        cl = CL_TABLE2.get(yr, (float("nan"),) * 4)
        row.update({"cl_mean": cl[0], "cl_sd": cl[1], "cl_mean_log10": cl[2], "cl_sd_log10": cl[3]})
        stats.append(row)
    return stats


def check_gamma(tag: str, n_paths: int = 10000, seed: int = 11) -> None:
    net, model = load(tag)
    psi = model.cfg.psi
    lo, hi = model.cfg.gamma_range
    grid = np.linspace(lo, hi, 53)
    curve = [{"gamma": g, "scc2005": first_period(net, model, g)["scc2005"]} for g in grid]
    save_csv(f"dsice_{tag}_scc_gamma.csv", curve)
    table = []
    for g in (2, 5, 10, 15):
        fp = first_period(net, model, g)
        table.append({"gamma": g, "scc2005": fp["scc2005"], "cl": CL_TABLE6[psi][g],
                      "rel_diff": fp["scc2005"] / CL_TABLE6[psi][g] - 1.0, "I_Y0": fp["I_Y0"], "mu0": fp["mu0"]})
    save_csv(f"dsice_{tag}_table6.csv", table)
    rng = np.random.default_rng(seed)
    out = {"psi": psi, "table6": table}
    for g in (2.0, 10.0, 15.0):
        sim = model.simulate(net, 96, rng.normal(size=(n_paths, 96, 2)), keep=False, gamma=g)
        st = scc_stats(sim["scc"])
        save_csv(f"dsice_{tag}_scc_stats_g{g:g}.csv", st)
        out[f"stats_gamma{g:g}"] = st
    resid = {}
    for g in (lo, 0.5 * (lo + hi), hi):
        xs = torch.as_tensor(model.simulate(net, 300, rng.normal(size=(16, 300, 2)), gamma=g)["x"])
        xs = xs.reshape(-1, xs.shape[-1])
        with torch.no_grad():
            r3 = model.residuals(net, xs).abs()
            model.set_quadrature(7)
            r7 = model.residuals(net, xs).abs()
            model.set_quadrature(model.cfg.n_quad)
        resid[f"{g:g}"] = {"mean_train_rule": float(r3.mean()), "max_train_rule": float(r3.max()),
                           "mean_7x7": float(r7.mean()), "max_7x7": float(r7.max())}
    out["residuals"] = resid
    (OUT / f"dsice_{tag}_check.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in table:
        print(f"psi {psi} gamma {r['gamma']:>4}: SCC2005 {r['scc2005']:6.1f}  C-L {r['cl']:3d}  ({100 * r['rel_diff']:+.1f}%)")
    for r in out["stats_gamma10"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print(json.dumps(resid, indent=1))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "det"
    tag = sys.argv[2] if len(sys.argv) > 2 else which
    {"det": check_det, "ez": check_ez, "gamma": check_gamma, "fan": fan}[which](tag)
