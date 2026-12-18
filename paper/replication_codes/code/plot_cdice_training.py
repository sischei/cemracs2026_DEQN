"""CDICE DEQN training and accuracy (convergence figure and error statistics).

(a) training loss against iteration for the deterministic and the stochastic network,
    Adam followed by Levenberg-Marquardt, with the mean squared residual on fresh
    validation paths;
(b) distribution of the absolute scaled residuals of each equation on fresh paths
    (as in Table 11 of Folini et al., online appendix D.3). The parameters and shocks of these paths come from
    the test streams in cdice_core.TEST_SEEDS, which no training or validation sample uses.

Writes figures/fig_cdice_training.pdf, tables/tab_errors.tex, results/cdice_error_stats.csv (mean, std, min,
quartiles, 99.9% quantile, sample maximum), and results/cdice_abatement_stats.json (the abatement condition split
into states below the upper bound, where MAC = SCC must hold, and states at the bound, where MAC <= SCC suffices).
"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

import style
from cdice_core import OUT, PARAM_HI, PARAM_LO, TEST_SEEDS, file_hash, save_csv
from deqn_cdice import load

EQS = (r"$\ell_1$", r"$\ell_3$", r"$\ell_4$", r"$\ell_5$", r"$\ell_6$", r"$\ell_7$", r"$\ell_8$")
EQ_NAMES = ("l1", "l3", "l4", "l5", "l6", "l7", "l8")
RUNS = (("det", "deterministic", style.SEA), ("stoch", "stochastic", style.CLAY))
YEARS = 300          # annual steps from 2015
N_PATHS = 64


def read_log(tag: str) -> list[dict]:
    """Training history; a refinement run (config 'init') is appended to the run it started from,
    with its LM steps numbered on and its phase marked 'lm2'."""
    with (OUT / f"deqn_{tag}_training.csv").open(encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    init = json.loads((OUT / f"deqn_{tag}.json").read_text()).get("init")
    if not init:
        return log
    first = read_log(init)
    last_step = max(int(r["step"]) for r in first if r["phase"] != "adam") + 1
    last_it = int(first[-1]["iteration"])
    for r in log:
        r["phase"] = "lm2"
        r["step"] = str(int(r["step"]) + last_step)
        r["iteration"] = str(int(r["iteration"]) + last_it)
    return first + log


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return y
    pad = np.r_[np.full(n - 1, y[0]), y]
    return np.exp(np.convolve(np.log(pad), np.ones(n) / n, mode="valid"))


@torch.no_grad()
def test_residuals(tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Signed scaled residuals (n, 7) and the Garcia-Zangwill variable (n,) on the test paths."""
    cache = OUT / f"cdice_residuals_{tag}.npz"
    net, model = load(tag)
    risky = model.cfg.sigma_z > 0
    meta = json.dumps({"checkpoint": file_hash(OUT / f"deqn_{tag}.pt"), "paths": N_PATHS, "years": YEARS,
                       "nodes": 11 if risky else 1, "theta_seed": TEST_SEEDS["cdice_theta"],
                       "shock_seed": TEST_SEEDS["cdice_shocks"]}, sort_keys=True)
    if cache.exists():
        old = np.load(cache)
        if str(old["meta"]) == meta:
            return old["residuals"], old["chi"]
    theta = PARAM_LO + (PARAM_HI - PARAM_LO) * np.random.default_rng(TEST_SEEDS["cdice_theta"]).random((N_PATHS, 2))
    eps = np.random.default_rng(TEST_SEEDS["cdice_shocks"]).normal(size=(N_PATHS, YEARS)) if risky else None
    sim = model.simulate(net, theta, YEARS, eps)
    if risky:
        model.set_quadrature(11)
    res = model.residuals(net, torch.as_tensor(sim["x"]).reshape(-1, 10)).numpy()
    chi = sim["z"].reshape(-1)
    np.savez(cache, residuals=res, chi=chi, meta=meta)
    return res, chi


def abatement_stats(res: np.ndarray, chi: np.ndarray) -> dict:
    """The scaled l8 is MAC/SCC + max(-chi, 0) - 1. Below the bound it is the relative gap between MAC and SCC; at
    the bound MAC may lie below the SCC, and only MAC > SCC violates the optimality conditions."""
    r8, capped = res[:, 6], chi <= 0.0
    ratio = 1.0 + r8 - np.maximum(-chi, 0.0)          # MAC / SCC
    gap = np.abs(ratio[~capped] - 1.0)
    over = np.maximum(ratio[capped] - 1.0, 0.0)
    return {"share_at_bound": float(capped.mean()), "interior_gap_q999": float(np.quantile(gap, 0.999)),
            "interior_gap_max": float(gap.max()), "mac_over_scc_at_bound_min": float(ratio[capped].min()),
            "mac_over_scc_at_bound_median": float(np.median(ratio[capped])),
            "violation_at_bound_q999": float(np.quantile(over, 0.999)), "violation_at_bound_max": float(over.max()),
            "l8_q999": float(np.quantile(np.abs(r8), 0.999)), "l8_max": float(np.abs(r8).max()),
            "chi_max": float(chi.max())}


def error_stats(tag: str) -> tuple[np.ndarray, list[dict], dict]:
    signed, chi = test_residuals(tag)
    res = np.abs(signed)
    rows = []
    for j, name in enumerate(EQ_NAMES):
        r = res[:, j]
        rows.append({"model": tag, "equation": name, "mean": r.mean(), "std": r.std(), "min": r.min(),
                     "q25": np.quantile(r, 0.25), "median": np.median(r), "q75": np.quantile(r, 0.75),
                     "q999": np.quantile(r, 0.999), "max": r.max(), "signed_mean": signed[:, j].mean()})
    return res, rows, abatement_stats(signed, chi)


def sci(v: float) -> str:
    if v < 1e-12:
        return "$<10^{-12}$"
    m, e = f"{v:.1e}".split("e")
    return f"${m}{{\\cdot}}10^{{{int(e)}}}$"


def write_table(rows: list[dict]) -> None:
    """LaTeX table of error statistics in the layout of Folini et al. (online appendix, Table 11)."""
    stats = (("mean", "mean"), ("std", "std.\\ dev."), ("median", "50\\%"), ("q75", "75\\%"),
             ("q999", "99.9\\%"))
    lines = [r"\begin{table}[p]", r"\centering\small",
             r"\caption{Absolute scaled residuals of the CDICE networks on fresh paths, " + f"{N_PATHS} paths of {YEARS} annual steps "
             r"from 2015 with parameters drawn uniformly from $\Theta$; the stochastic network "
             r"is evaluated with 11-node quadrature. The rows 50\%, 75\%, and 99.9\% are quantiles; we summarize the largest "
             r"residuals by the 99.9\% quantile, as in \cite{brumm2017sparse,folini2024cdiceapp}. The resource constraint "
             r"$\ell_2$ holds exactly.}",
             r"\label{tab:errors}", r"\begin{tabular}{@{}ll" + "r" * 7 + "@{}}", r"\toprule",
             " & & " + " & ".join(EQS) + r" \\", r"\midrule"]
    for tag, label, _ in RUNS:
        sub = [r for r in rows if r["model"] == tag]
        for i, (key, name) in enumerate(stats):
            head = (r"\multirow{" + str(len(stats)) + "}{*}{" + label + "}") if i == 0 else ""
            lines.append(f"{head} & {name} & " + " & ".join(sci(r[key]) for r in sub) + r" \\")
        lines.append(r"\midrule" if tag != RUNS[-1][0] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    out = style.ROOT / "tables" / "tab_errors.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    style.apply()
    fig = plt.figure(figsize=(style.FULL, 2.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.28)
    inner = outer[0].subgridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.06)
    ax1 = fig.add_subplot(inner[0])
    ax1b = fig.add_subplot(inner[1], sharey=ax1)
    ax2 = fig.add_subplot(outer[1])

    for tag, label, color in RUNS:
        log = read_log(tag)
        it = np.array([int(r["iteration"]) for r in log])
        step = np.array([int(r["step"]) for r in log])
        loss = np.array([float(r["loss"]) for r in log])
        adam = np.array([r["phase"] == "adam" for r in log])
        val = np.array([float(r["val_rms"]) for r in log]) ** 2
        ok = np.isfinite(val)
        ax1.plot(it[adam], smooth(loss[adam], 5), color=color, lw=1.0, label=label)
        ax1.plot(it[adam & ok], val[adam & ok], "o", ms=2.2, mfc="white", mec=color, mew=0.7)
        ax1b.plot(step[~adam], smooth(loss[~adam], 5), color=color, lw=1.0)
        ax1b.plot(step[~adam & ok], val[~adam & ok], "o", ms=2.2, mfc="white", mec=color, mew=0.7)
        lm2 = np.array([r["phase"] == "lm2" for r in log])
        if lm2.any():
            ax1b.axvline(step[lm2].min(), color=color, lw=0.6, ls=":")
    ax1.plot([], [], "o", ms=2.2, mfc="white", mec=style.INK, mew=0.7, label="fresh paths")
    for ax, name in ((ax1, "Adam"), (ax1b, "LM")):
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 1.0)
        ax.text(0.5, 0.97, name, transform=ax.transAxes, ha="center", va="top", fontsize=7, color=style.SLATE)
    ax1.set_xlim(0, None)
    ax1b.set_xlim(0, None)
    ax1b.spines["left"].set_linestyle((0, (3, 2)))
    plt.setp(ax1b.get_yticklabels(), visible=False)
    ax1.set_xlabel("Adam step")
    ax1b.set_xlabel("LM step")
    ax1.set_ylabel("mean squared residual")
    ax1.legend(loc="lower left", fontsize=6.5)
    style.panel(ax1, "a", "Training loss")

    rows, abatement = [], {}
    width = 0.34
    for k, (tag, label, color) in enumerate(RUNS):
        res, stats, abatement[tag] = error_stats(tag)
        rows += stats
        pos = np.arange(7) + (k - 0.5) * width
        lo, q1, md, q3, hi = (np.quantile(res, q, axis=0) for q in (0.001, 0.25, 0.5, 0.75, 0.999))
        ax2.vlines(pos, lo, hi, color=color, lw=0.8)
        ax2.bar(pos, q3 - q1, bottom=q1, width=width * 0.85, color=color, alpha=0.35, lw=0)
        ax2.hlines(md, pos - width * 0.42, pos + width * 0.42, color=color, lw=1.2)
        ax2.plot(pos, hi, "_", color=color, ms=4)
    ax2.set_yscale("log")
    ax2.set_xticks(range(7), EQS)
    ax2.set_ylabel(r"absolute scaled residual")
    ax2.set_ylim(1e-8, 1e-1)
    style.panel(ax2, "b", "Residuals on fresh paths")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.9)
    style.save(fig, "fig_cdice_training.pdf")
    save_csv("cdice_error_stats.csv", rows)
    (OUT / "cdice_abatement_stats.json").write_text(json.dumps(abatement, indent=2) + "\n")
    print(json.dumps(abatement, indent=1))
    write_table(rows)
    for r in rows:
        print(f"{r['model']:6s} {r['equation']}  mean {r['mean']:.2e}  median {r['median']:.2e}  "
              f"q75 {r['q75']:.2e}  q999 {r['q999']:.2e}  max {r['max']:.2e}")


if __name__ == "__main__":
    main()
