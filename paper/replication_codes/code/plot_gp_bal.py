"""Figure 12: Gaussian-process regression and Bayesian active learning (reads results/uq_bal1d.csv,
results/uq_convergence.csv written by uq_stochastic.py)."""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

import style
from cdice_core import OUT


def read(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows])


def main() -> None:
    style.apply()
    bal = read("uq_bal1d.csv")
    conv = read("uq_convergence.csv")
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.15))
    for ax, step, letter, title in ((axes[0], 0, "a", "Three evaluations"), (axes[1], 2, "b", "After two BAL steps")):
        line = [r for r in bal if int(r["step"]) == step and r["is_data"] != "2"]
        pts = [r for r in bal if int(r["step"]) == step and r["is_data"] == "2"]
        rho = col(line, "rho") * 100
        m, sd = col(line, "mean"), col(line, "sd")
        ax.fill_between(rho, m - 2 * sd, m + 2 * sd, color=style.SEA, alpha=0.2, lw=0, label=r"$\pm2$ std. dev.")
        ax.plot(rho, col(line, "truth"), color=style.INK, lw=1.0, ls=(0, (3, 2)), label="direct simulation")
        ax.plot(rho, m, color=style.SEA, lw=1.1, label="GP mean")
        ax.plot(col(pts, "rho") * 100, col(pts, "mean"), "o", color=style.CLAY, ms=3.5, label="evaluations")
        nxt = rho[int(np.argmax(sd))]
        if step == 0:
            ax.axvline(nxt, color=style.SLATE, lw=0.7, ls=":")
            ax.annotate("next query", xy=(nxt, 17.5), xytext=(nxt + 0.06, 17.5), fontsize=6.5, color=style.SLATE,
                        va="center")
        ax.set_xlabel(r"rate of time preference $\rho$ (%)")
        ax.set_ylabel(r"$\mathbb{E}[\mathrm{SCC}_{2020}]$ (USD per tCO$_2$)")
        if step == 0:
            ax.legend(loc="upper right", fontsize=6.3)
        style.panel(ax, letter, title)

    ax = axes[2]
    n = col(conv, "n")
    for k, color in (("2020", style.SEA), ("2050", style.CLAY), ("2100", style.INK)):
        ax.plot(n, col(conv, f"loo_rel_{k}"), color=color, lw=1.0, label=f"{k}")
        ax.plot(n, col(conv, f"test_rel_{k}"), color=color, lw=0.8, ls=(0, (3, 2)))
    ax.plot([], [], color=style.SLATE, lw=1.0, label="leave-one-out")
    ax.plot([], [], color=style.SLATE, lw=0.8, ls=(0, (3, 2)), label="test points")
    ax.set_yscale("log")
    ax.set_xlabel("number of evaluations")
    ax.set_ylabel("relative root-mean-square error")
    ax.set_ylim(5e-4, 3.0)
    ax.legend(loc="upper right", fontsize=6.0, ncol=2, columnspacing=0.8, handlelength=1.6)
    style.panel(ax, "c", "Convergence, two-dimensional")
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "fig_gp_bal.pdf")


if __name__ == "__main__":
    main()
