"""Validation ladder for stochastic CDICE (Section 4.5): five steps that test whether a DEQN is correct.

  1. Known case     the network without shocks against the Newton benchmark
  2. Residuals      median and 99.9% quantile on fresh paths, with 5 (training) and 11 quadrature nodes
  3. One more ton   the SCC from its definition: a ton of carbon is added in year t0 of every simulated path, its
                    effect on temperature is propagated with the policy held fixed (envelope theorem), and the
                    discounted damages are averaged over the paths. By iterated expectations the mean is E[SCC_t0],
                    which is compared with the mean of the SCC that the network reports. Neither the network's
                    shadow values of carbon and temperature nor a benchmark enter.
  4. Try to beat it welfare when consumption or abatement is a few percent higher or lower than the network's policy
                    during the first decades, on the same shocks; at the optimum every such change lowers welfare
  5. Repeat         other seeds, a network with twice as many weights, longer training

One of the wider networks (vl_wide) stalled during training; steps 2 to 5 flag it, and two further seeds of the same
width train normally. The stalled run stays in the table. The last network is a wrong solution (a bubble in the carbon
multipliers) that the ladder has to catch. It starts from a network that found the bubble in an earlier version of the
model with mean-reverting shocks (results/bubble/deqn_fix2) and is trained further on the model of Section 4.5.

The main run also applies step 3 to the fixed-parameter networks of Section 5.2 and to the parameterized network at the
same parameter values (results/pulse_check_uq.csv), where low discounting makes a bubble most likely.

Usage: python3 code/validation_ladder.py train | bash     trains the networks (about 70 min on four cores)
       python3 code/validation_ladder.py                  writes results/validation_ladder.csv, results/validation_ladder.json,
                                                          and tables/tab_ladder.tex
       python3 code/validation_ladder.py diagnose         writes results/validation_ladder_diagnostics.json only
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np
import torch

from cdice_core import (ALPHA, BASE_PARAMS, C1, C3, C4, ECS, F2X, MASS_RATIO, OUT, P_CARBON, PARAM_HI, PARAM_LO, PSI,
                        X0, Planner, save_csv)
from deqn_cdice import Model, Net, controls, exog, load, residual_stats, transition, with_tfp
from validate_stoch import POINTS

BASE = np.array(BASE_PARAMS)
CORNER = np.array([PARAM_LO[0], PARAM_HI[1]])
RUNS = (  # tag, label in the table, parameters, training options after the common ones
    ("vl_det", "no shocks", BASE, "--adam 5000 --lm 300"),
    ("fix0", "base run", BASE, None),      # trained by validate_stoch.py
    ("vl_s1", "second seed", BASE, "--sigma-z 0.0125 --adam 5000 --lm 300 --seed 1"),
    ("vl_s2", "third seed", BASE, "--sigma-z 0.0125 --adam 5000 --lm 300 --seed 2"),
    ("vl_wide", "twice as many weights (stalled)", BASE, "--sigma-z 0.0125 --adam 5000 --lm 300 --width 48"),
    ("vl_wide_s1", "twice as many weights, second seed", BASE, "--sigma-z 0.0125 --adam 5000 --lm 300 --width 48 --seed 1"),
    ("vl_wide_s2", "twice as many weights, third seed", BASE, "--sigma-z 0.0125 --adam 5000 --lm 300 --width 48 --seed 2"),
    ("vl_long", "longer training", BASE, "--sigma-z 0.0125 --init fix0 --adam 0 --lm 300 --seed 3"),
    ("fix2", "correct solution", CORNER, None),
    ("vl_plant", "incorrect solution (bubble)", CORNER, "--sigma-z 0.0125 --init vl_plant0 --adam 0 --lm 300"),
)
STALLED = "vl_wide"
REPEATS = ("vl_s1", "vl_s2", "vl_wide_s1", "vl_wide_s2", "vl_long")
IDX = {"2020": 5, "2050": 35, "2100": 85}
N_PULSE, PULSE_YEARS = 400, 2000
N_DEV, DEV_YEARS, DEV_T = 100, 1200, 30
DEVIATIONS = {"c_up": (1.02, 1.0), "c_down": (0.98, 1.0), "mu_up": (1.0, 1.05), "mu_down": (1.0, 0.95)}
GAMMA = 1.0 / PSI


def commands() -> list[str]:
    out = ["cp results/bubble/deqn_fix2.pt results/deqn_vl_plant0.pt", "cp results/bubble/deqn_fix2.json results/deqn_vl_plant0.json"]
    for tag, _, (rho, psi2), opts in RUNS:
        if opts is not None:
            out.append(f"python3 -u code/deqn_cdice.py --tag {tag} --unit-root --fixed {rho} {psi2} --threads 3 {opts} "
                       f"> results/logs/{tag}.log 2>&1")
    return out


def population(t: np.ndarray | int):
    return 11500.0 - 4097.0 * np.exp(-0.0268 * t)


def shocks(n: int, years: int, seed: int) -> np.ndarray:
    e = np.random.default_rng(seed).normal(size=(n // 2, years))
    return np.vstack((e, -e))


# ------------------------------------------------------------------------------------------- step 3
def pulse_value(rho: float, psi2: float, cons: np.ndarray, gross: np.ndarray, ma: np.ndarray, ta: np.ndarray,
                t0: int) -> np.ndarray:
    """Discounted damages of one ton of CO2 emitted in year t0, in USD of year t0, for each path (rows).

    The ton enters the atmosphere at the end of year t0, as in the law of motion. Along a path with the given
    consumption, gross output, atmospheric carbon, and temperature, the carbon cycle is linear and the energy
    balance is linearized; the damages are 2 psi2 T dT Y and are discounted with exp(-rho) and marginal utility."""
    n, years = cons.shape
    pop = population(np.arange(years))
    mu_c = (cons / pop) ** (-GAMMA)
    dm = np.zeros((n, 3))
    dm[:, 0] = 1.0
    d_at, d_oc, total = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in range(t0 + 1, years):
        total += np.exp(-rho * (s - t0)) * mu_c[:, s] / mu_c[:, t0] * 2.0 * psi2 * ta[:, s] * gross[:, s] * d_at
        forc = F2X * dm[:, 0] / (ma[:, s] * np.log(2.0))
        d_at, d_oc = d_at + C1 * (forc - F2X / ECS * d_at - C3 * (d_at - d_oc)), d_oc + C4 * (d_at - d_oc)
        dm = dm @ P_CARBON.T
    return total * MASS_RATIO


def pulse_scc(net: Net, model: Model, theta: np.ndarray, years: tuple[int, ...] = tuple(IDX.values())) -> dict:
    """Mean over simulated paths of the SCC the network reports and of the discounted damages of one more ton."""
    n = N_PULSE if model.cfg.sigma_z > 0 else 2
    sim = model.simulate(net, np.tile(theta, (n, 1)), PULSE_YEARS, shocks(n, PULSE_YEARS, 5))
    x = torch.as_tensor(sim["x"]).reshape(-1, 10)
    e = with_tfp(exog(x[:, 6], x[:, 8], model.cfg.xi), x[:, 7], model.cfg.unit_root)
    gross = (e["al"] * e["tfp"] * x[:, 0] ** ALPHA).numpy().reshape(n, -1)
    out = {}
    for t0 in years:
        val = pulse_value(*theta, sim["c"], gross, sim["x"][:, :, 1], sim["x"][:, :, 4], t0)
        ref = sim["scc"][:, t0]
        pair = 0.5 * ((val - ref)[: n // 2] + (val - ref)[n // 2:])
        out[t0] = {"network": float(ref.mean()), "pulse": float(val.mean()), "rel": float(ref.mean() / val.mean() - 1.0),
                   "se": float(pair.std() / np.sqrt(len(pair)) / val.mean())}
    return out


def pulse_newton(theta: np.ndarray, t0: int) -> float:
    """Relative error of pulse_value on the path of the Newton benchmark, against the benchmark's own SCC."""
    sol = Planner(*theta, H=PULSE_YEARS).solve()
    al = sol.d["al"]
    val = pulse_value(*theta, (sol.y[:, 6] ** (-PSI) * al)[None], (al * sol.y[:, 0] ** ALPHA)[None], sol.y[None, :, 1],
                      sol.y[None, :, 4], t0)[0]
    return float(val / sol.prices()["flow"][t0] - 1.0)


# ------------------------------------------------------------------------------------------- step 4
@torch.no_grad()
def welfare(net: Net, model: Model, theta: np.ndarray, f_c: float = 1.0, f_mu: float = 1.0, n: int = N_DEV) -> float:
    """Expected welfare when consumption and abatement are f_c and f_mu times the network's policy for DEV_T years."""
    cfg = model.cfg
    eps = torch.as_tensor(shocks(n, DEV_YEARS, 5))
    x = torch.as_tensor(np.column_stack((np.tile(X0, (n, 1)), np.zeros((n, 2)), np.tile(theta, (n, 1)))))
    total = torch.zeros(n, dtype=torch.float64)
    for t in range(DEV_YEARS):
        e = with_tfp(exog(x[:, 6], x[:, 8], cfg.xi), x[:, 7], cfg.unit_root)
        _, q, z = net(x)
        if t < DEV_T:
            q = torch.cat((q[:, :1] * f_c ** (-1.0 / PSI), q[:, 1:]), dim=1)      # c = lambda^(-psi)
            z = 1.0 - torch.clamp((1.0 - torch.clamp(z, 0.0, 1.0)) * f_mu, max=1.0)
        cons = controls(x, q, z, e)[4] * e["al"]
        pop = population(t)
        total += np.exp(-theta[0] * t) * pop * (cons / pop) ** (1.0 - GAMMA) / (1.0 - GAMMA)
        x = transition(x, q, z, e, cfg.xi, cfg.rho_z * x[:, 7] + cfg.sigma_z * eps[:, t], cfg.unit_root)
    return float(total.mean())


def deviation_gain(net: Net, model: Model, theta: np.ndarray, n: int = N_DEV) -> dict[str, float]:
    """Welfare change of each deviation, in percent of consumption at all dates (negative: the deviation is worse)."""
    w0 = welfare(net, model, theta, n=n)
    return {k: 100.0 * ((welfare(net, model, theta, *f, n=n) / w0) ** (1.0 / (1.0 - GAMMA)) - 1.0)
            for k, f in DEVIATIONS.items()}


# ------------------------------------------------------------------------------------------- all steps
def evaluate(tag: str, theta: np.ndarray) -> dict:
    net, model = load(tag)
    risky = model.cfg.sigma_z > 0
    n = 2000 if risky else 1
    scc = model.simulate(net, np.tile(theta, (n, 1)), 86, shocks(n, 86, 99) if risky else None)["scc"]
    row = {"tag": tag, "weights": sum(p.numel() for p in net.parameters())}
    row.update({f"scc{y}": float(scc[:, t].mean()) for y, t in IDX.items()})
    for nodes in (model.cfg.n_quad, 11):
        res = residual_stats(model, net, np.tile(theta, (64, 1)), 300, n_quad=nodes)
        row.update({f"res_median_q{nodes}": float(np.median(res)), f"res_q999_q{nodes}": float(np.quantile(res, 0.999))})
    for t0, v in pulse_scc(net, model, theta).items():
        row.update({f"pulse{2015 + t0}": v["pulse"], f"pulse_err{2015 + t0}": v["rel"], f"pulse_se{2015 + t0}": v["se"]})
    row.update({f"gain_{k}": v for k, v in deviation_gain(net, model, theta).items()})
    row["gain_best"] = max(row[f"gain_{k}"] for k in DEVIATIONS)
    return row


def pulse_uq() -> list[dict]:
    """Step 3 for the six fixed-parameter networks of Section 5.2 and for the parameterized network at the same points."""
    net_p, model_p = load("stoch")
    rows = []
    for i, theta in enumerate(POINTS):
        row = {"rho": theta[0], "psi2": theta[1]}
        for name, (net, model) in (("fixed", load(f"fix{i}")), ("param", (net_p, model_p))):
            for t0, v in pulse_scc(net, model, np.array(theta)).items():
                row.update({f"{name}_scc{2015 + t0}": v["network"], f"{name}_pulse{2015 + t0}": v["pulse"],
                            f"{name}_err{2015 + t0}": v["rel"], f"{name}_se{2015 + t0}": v["se"]})
        rows.append(row)
        print(f"theta {theta}: pulse error % " + " | ".join(
            f"{n} " + " ".join(f"{100 * row[f'{n}_err{y}']:+.2f}" for y in IDX) for n in ("fixed", "param")), flush=True)
    return rows


def implied_change(up: float, down: float, d: float) -> float | None:
    """Change of the policy, in percent, that maximizes welfare in the direction of a deviation, if welfare is quadratic
    in the relative change: up and down are the welfare changes for +d and -d percent. If both are negative, the result
    is smaller than d / 2 in absolute value. None when the upper bound on abatement blocks the change +d."""
    return 0.5 * d * (up - down) / abs(up + down) if up + down < 0.0 and up != 0.0 else None


def diagnostics(rows: list[dict]) -> dict:
    """Policy errors implied by step 4 for every network, and what the stalled run looks like on its own."""
    out: dict = {"implied_change_percent": {
        r["tag"]: {"consumption": implied_change(r["gain_c_up"], r["gain_c_down"], 2.0),
                   "abatement": implied_change(r["gain_mu_up"], r["gain_mu_down"], 5.0)} for r in rows}}
    for tag in (STALLED, "fix0"):
        net, model = load(tag)
        res = residual_stats(model, net, np.tile(BASE, (64, 1)), 300)
        mu = model.simulate(net, np.tile(BASE, (2000, 1)), DEV_T, shocks(2000, DEV_T, 99))["mu"]
        out[tag] = {"equations": ["l1", "l3", "l4", "l5", "l6", "l7", "l8"],
                    "median_until_2100": np.median(res[:, :86], (0, 1)).tolist(),
                    "q999": np.quantile(res, 0.999, (0, 1)).tolist(), "abatement_2020": float(mu[:, 5].mean()),
                    "abatement_first_30_years": float(mu.mean())}
    (OUT / "validation_ladder_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    return out


def sci(v: float) -> str:
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def table(rows: list[dict]) -> None:
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Verification of the stochastic CDICE solution, one network per row. Residuals are absolute and scaled, pooled "
             r"over the seven equations, on fresh paths of 300 annual steps with 11 quadrature nodes. ``One more ton'' is the mean "
             r"SCC reported by the network relative to the mean discounted damages of an additional ton of \co{} along its "
             r"simulated paths, minus one, at the date (2020, 2050, or 2100) with the largest difference. ``Deviations'' reports whether welfare falls under each of four changes of the policy that last 30 "
             r"years, consumption $2\%$ and abatement $5\%$ higher or lower, or the largest gain, in percent of consumption at "
             r"all dates.}",
             r"\label{tab:ladder}", r"\begin{tabular}{@{}lrrrrrl@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Residuals} & \multicolumn{2}{c}{$\E[\SCC_t]$, USD/t\co{}} & One more & Welfare under \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Network & median & $99.9\%$ & 2020 & 2100 & ton & deviations \\", r"\midrule",
             r"\multicolumn{7}{@{}l}{\emph{Baseline parameters, $(\rho,\psi_2)=(0.015,0.00236)$}}\\"]
    for (tag, label, theta, _), r in zip(RUNS, rows):
        if tag == "fix2":
            lines += [r"\addlinespace", r"\multicolumn{7}{@{}l}{\emph{Low discounting, steep damages, $(\rho,\psi_2)=(0.005,0.008)$}}\\"]
        worst = max((r[f"pulse_err{y}"] for y in IDX), key=abs)
        d = 2 if r["scc2020"] < 100 else 0
        num = lambda v: f"{v:,.{d}f}".replace(",", "{,}")
        ton = f"${100 * worst:+.2f}\\%$" if abs(worst) < 0.1 else f"${100 * worst:+,.0f}\\%$".replace(",", "{,}")
        gain = r"falls" if r["gain_best"] < 0.0 else f"rises by ${r['gain_best']:.2g}\\%$"
        lines.append(f"{label} & {sci(r['res_median_q11'])} & {sci(r['res_q999_q11'])} & {num(r['scc2020'])} & "
                     f"{num(r['scc2100'])} & {ton} & {gain} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT.parent / "tables" / "tab_ladder.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    rows = []
    for tag, label, theta, _ in RUNS:
        rows.append(evaluate(tag, theta))
        r = rows[-1]
        print(f"{tag:9s} res {r['res_median_q11']:.1e} {r['res_q999_q11']:.1e} (5 nodes {r.get('res_q999_q5', float('nan')):.1e}) | SCC "
              + " ".join(f"{r[f'scc{y}']:.2f}" for y in IDX) + " | pulse err % "
              + " ".join(f"{100 * r[f'pulse_err{y}']:+.2f} (se {100 * r[f'pulse_se{y}']:.2f})" for y in IDX)
              + " | deviations % " + " ".join(f"{k} {r[f'gain_{k}']:+.5f}" for k in DEVIATIONS), flush=True)
    by = {r["tag"]: r for r in rows}
    flow = Planner(*BASE, H=PULSE_YEARS).solve().prices()["flow"]
    summary = {
        "newton_scc": {y: float(flow[t]) for y, t in IDX.items()},
        "step1_error_vs_newton": {y: by["vl_det"][f"scc{y}"] / float(flow[t]) - 1.0 for y, t in IDX.items()},
        "pulse_on_newton_path": {str(2015 + t): pulse_newton(th, t) for th in (BASE,) for t in IDX.values()},
        "pulse_on_newton_path_corner": {str(2015 + t): pulse_newton(CORNER, t) for t in IDX.values()},
        "step5_change_vs_base": {t: {y: by[t][f"scc{y}"] / by["fix0"][f"scc{y}"] - 1.0 for y in IDX} for t in (*REPEATS, STALLED)},
        "shock_effect_base": {y: by["fix0"][f"scc{y}"] / float(flow[t]) - 1.0 for y, t in IDX.items()},
    }
    summary["step5_max_change_without_stalled_run"] = max(abs(v) for t in REPEATS
                                                          for v in summary["step5_change_vs_base"][t].values())
    summary["step5_max_change_stalled_run"] = max(abs(v) for v in summary["step5_change_vs_base"][STALLED].values())
    print(json.dumps(summary, indent=1))
    save_csv("pulse_check_uq.csv", pulse_uq())
    save_csv("validation_ladder.csv", rows)
    (OUT / "validation_ladder.json").write_text(json.dumps(summary, indent=2) + "\n")
    table(rows)
    diagnostics(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        print("\n".join(commands()))
    elif sys.argv[1:] == ["diagnose"]:      # from the stored results, without repeating the evaluation
        with (OUT / "validation_ladder.csv").open(encoding="utf-8") as fh:
            diagnostics([{k: (v if k == "tag" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)])
    else:
        main()
