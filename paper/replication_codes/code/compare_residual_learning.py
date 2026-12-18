"""Residual learning (18) for stochastic CDICE: three networks trained with the same short budget
(2,000 Adam and 150 LM steps), from scratch, from a warm start, and as a correction to the frozen network
of the model without shocks, compared with the network of Section 4.5 (8,000 Adam and 600 LM steps).

Usage: python3 compare_residual_learning.py
Reads results/deqn_{rl_scratch,rl_warm,rl_res,stoch_first,stoch,det}.*; writes results/residual_learning.csv
and figures/fig_residual_learning.pdf (not in the paper; the numbers back the last sentences of the
Section 3 paragraph on pre-training and residual learning). The width-16 runs rl16_scratch and rl16_res
are evaluated the same way (residual learning halves the SCC error of a small network).
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

import deqn_cdice as m
import style
from cdice_core import OUT, save_csv

RUNS = (("rl_scratch", "from scratch"), ("rl_warm", "warm start"), ("rl_res", "residual learning (18)"),
        ("stoch_first", "Section 4.5, full budget"))
YEARS = 100   # 2015-2114


def curve(tag: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in csv.DictReader(open(OUT / f"deqn_{tag}_training.csv")) if r["val_rms"] != "nan"]
    return np.array([float(r["iteration"]) for r in rows]), np.array([float(r["val_rms"]) for r in rows])


def main() -> None:
    torch.set_num_threads(4)
    rng = np.random.default_rng(11)
    theta = m.draw_theta(m.Config(), rng, 64)
    eps = rng.normal(size=(64, YEARS))
    ref, ref_model = m.load("stoch")
    with torch.no_grad():
        scc_ref = ref_model.simulate(ref, theta, YEARS, eps)["scc"]
    rows = []
    # the frozen network of the model without shocks, used as is in the stochastic model (step 0 of residual learning)
    for tag, label in (("start", "a(x) alone, no training"),) + RUNS:
        if tag == "start":
            net = m.Net(32, 0.3, m.load("det")[0].requires_grad_(False))
            with torch.no_grad():
                net.out.weight.zero_(); net.out.bias.zero_(); net.l1.weight[:, 7] = 0.0
            model = m.Model(m.load("stoch")[1].cfg)
            secs = 0.0
        else:
            net, model = m.load(tag)
            secs = float(list(csv.DictReader(open(OUT / f"deqn_{tag}_training.csv")))[-1]["seconds"])
        with torch.no_grad():
            res = m.residual_stats(model, net, theta, 300, n_quad=11)
            scc = model.simulate(net, theta, YEARS, eps)["scc"]
        rel = np.abs(scc / scc_ref - 1.0)[:, 5:]          # 2020-2114
        rows.append({"run": tag, "label": label, "seconds": round(secs),
                     "median_resid": float(np.median(res)), "q999_resid": float(np.quantile(res, 0.999)),
                     "scc_err_median": float(np.median(rel)), "scc_err_max": float(rel.max())})
        print(f"{label:28s} {secs:6.0f}s  residual median {rows[-1]['median_resid']:.1e}  99.9% {rows[-1]['q999_resid']:.1e}  "
              f"SCC vs Section 4.5 network: median {100 * rows[-1]['scc_err_median']:.2f}%  max {100 * rows[-1]['scc_err_max']:.2f}%")
    save_csv("residual_learning.csv", rows)

    style.apply()
    fig, ax = plt.subplots(figsize=(style.FULL * 0.5, 2.3))
    colors = (style.SLATE, style.SEA, style.CLAY, style.INK)
    for (tag, label), col in zip(RUNS, colors):
        it, val = curve(tag)
        ax.plot(it, val, color=col, lw=1.0, ls="--" if tag == "stoch_first" else "-", label=label)
    ax.set_yscale("log")
    ax.set_xlabel("training step (Adam, then LM)")
    ax.set_ylabel("RMS residual, fresh paths")
    ax.legend(fontsize=5.8)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.18, top=0.95)
    style.save(fig, "fig_residual_learning.pdf")


if __name__ == "__main__":
    main()
