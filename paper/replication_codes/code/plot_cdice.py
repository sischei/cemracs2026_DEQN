"""Figure 8: deterministic CDICE solved with a DEQN, compared with the Newton benchmark.

(a) abatement rate, (b) warming on the optimal and BAU paths, (c) social cost of carbon,
(d) relative error of the DEQN SCC at 20 parameter values in the (rho, psi_2) box.
Reads results/cdice_det_paths.csv and results/cdice_det_scc_errors.csv (written by eval_det.py).
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

import style
from cdice_core import OUT


def read(name: str) -> dict[str, np.ndarray]:
    with (OUT / name).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main() -> None:
    style.apply()
    p = read("cdice_det_paths.csv")
    e = read("cdice_det_scc_errors.csv")
    yr = p["year"]
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL, 1.95))
    exact_kw = dict(color=style.INK, lw=1.1)
    deqn_kw = dict(color=style.CLAY, lw=1.1, ls=(0, (3, 2)))

    ax = axes[0]
    ax.plot(yr, p["mu_exact"], label="Newton benchmark, optimal", **exact_kw)
    ax.plot(yr, p["mu_deqn"], label="DEQN, optimal", **deqn_kw)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"abatement rate $\mu_t$")
    style.panel(ax, "a", "Abatement")

    ax = axes[1]
    ax.plot(yr, p["T_bau"], color=style.SLATE, lw=1.1, label="Newton benchmark, BAU")
    ax.plot(yr, p["T_exact"], **exact_kw)
    ax.plot(yr, p["T_deqn"], **deqn_kw)
    ax.text(2100, p["T_bau"][yr == 2100][0] + 0.18, "BAU", fontsize=6.8, ha="right", color=style.SLATE)
    ax.text(2140, p["T_exact"][yr == 2140][0] - 0.35, "optimal", fontsize=6.8, ha="right", color=style.INK)
    ax.set_ylabel(r"warming $T^{\mathrm{AT}}_t$ ($^\circ$C)")
    style.panel(ax, "b", "Temperature")

    ax = axes[2]
    ax.plot(yr, p["scc_exact"], **exact_kw)
    ax.plot(yr, p["scc_deqn"], **deqn_kw)
    ax.set_ylabel(r"USD per tCO$_2$")
    style.panel(ax, "c", "SCC")

    ax = axes[3]
    for i in np.unique(e["point"]):
        m = e["point"] == i
        ax.plot(e["year"][m], np.abs(e["rel_err"][m]), color=style.SEA if i else style.INK,
                lw=1.1 if i == 0 else 0.5, alpha=1.0 if i == 0 else 0.55, zorder=3 if i == 0 else 2)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1e-1)
    ax.set_ylabel(r"$|\mathrm{SCC}^{\mathrm{DEQN}}_t/\mathrm{SCC}^{\mathrm{Newton}}_t-1|$")
    style.panel(ax, "d", "Accuracy")
    for a in axes:
        a.set_xlim(2015, 2150)
        a.set_xticks([2020, 2060, 2100, 2140])
    handles = [axes[0].lines[0], axes[0].lines[1], axes[1].lines[0]]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", ncol=3, fontsize=7.2,
               bbox_to_anchor=(0.4, 1.07), columnspacing=1.6)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, "fig_cdice.pdf")


if __name__ == "__main__":
    main()
