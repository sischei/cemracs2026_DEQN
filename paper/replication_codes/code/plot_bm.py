"""Figure 6: Brock-Mirman DEQN (training loss, policy, Euler errors on and off the simulated path)."""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

import style
from brock_mirman import ADAM_STEPS, ALPHA, BOX_LNK, BOX_LNZ, LBFGS_STEPS, LNK_STAR, RHO_Z, S_STAR, SIG_Z

RUNS = (("box", style.SLATE, "box"), ("path", style.SEA, "simulated"), ("mixed", style.CLAY, "mixed"))
from cdice_core import OUT


def read(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def smooth(y: np.ndarray, n: int = 25) -> np.ndarray:
    pad = np.r_[np.full(n - 1, y[0]), y]
    return np.exp(np.convolve(np.log(pad), np.ones(n) / n, mode="valid"))


def main() -> None:
    style.apply()
    log = read("bm_training.csv")
    sl = read("bm_slices.csv")
    summ = {r["run"]: r for r in read("bm_summary.csv")}
    k_lo, k_hi = np.exp(float(summ["path"]["lnk_on_min"])), np.exp(float(summ["path"]["lnk_on_max"]))

    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.2))
    ax = axes[0]
    for run, color, label in RUNS:
        step = np.array([int(r["step"]) for r in log if r["run"] == run])
        loss = np.array([float(r["loss"]) for r in log if r["run"] == run])
        adam = step < ADAM_STEPS
        ax.plot(step[adam], smooth(loss[adam]), color=color, lw=1.0, label=label)
        ax.plot(step[~adam], loss[~adam], color=color, lw=1.0)
    end = ADAM_STEPS + LBFGS_STEPS
    ax.axvline(end, color=style.SLATE, lw=0.7, ls=(0, (3, 2)))
    ax.text(end * 0.5, 2e-1, "Adam", ha="center", fontsize=7, color=style.SLATE)
    ax.text(end * 1.02, 2e-1, "LM", ha="left", fontsize=7, color=style.SLATE)
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 1.0)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=1.2, fontsize=6.8)
    style.panel(ax, "a", "Training loss")

    ax = axes[1]
    rng = np.random.default_rng(3)
    lnk, lnz = np.full(400, LNK_STAR), np.zeros(400)
    pts = []
    for t in range(300):
        lnk = np.log(S_STAR) + lnz + ALPHA * lnk
        lnz = RHO_Z * lnz + SIG_Z * rng.normal(size=400)
        if t >= 100 and t % 20 == 0:
            pts.append(np.column_stack((lnk, lnz)))
    pts = np.concatenate(pts)
    ax.add_patch(plt.Rectangle((np.exp(BOX_LNK[0]), np.exp(BOX_LNZ[0])), np.exp(BOX_LNK[1]) - np.exp(BOX_LNK[0]),
                               np.exp(BOX_LNZ[1]) - np.exp(BOX_LNZ[0]), color=style.LIGHT, lw=0, label="box"))
    ax.plot(np.exp(pts[:, 0]), np.exp(pts[:, 1]), ".", ms=1.2, color=style.SEA, alpha=0.5, label="simulated states")
    ax.set_xscale("log")
    ax.set_xlim(np.exp(BOX_LNK[0]) * 0.9, np.exp(BOX_LNK[1]) * 1.1)
    ax.set_ylim(np.exp(BOX_LNZ[0]) * 0.97, np.exp(BOX_LNZ[1]) * 1.03)
    ax.set_xlabel(r"capital $K$")
    ax.set_ylabel(r"productivity $z$")
    style.panel(ax, "b", "Box and simulated states")

    ax = axes[2]
    for run, color, label in RUNS:
        rows = [r for r in sl if r["run"] == run and int(r["slice"]) == 1]
        ax.plot([float(r["K"]) for r in rows], [abs(float(r["euler"])) for r in rows], color=color, lw=1.1, label=label)
    ax.axvspan(k_lo, k_hi, color=style.LIGHT, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-1)
    ax.set_xlabel(r"capital $K$")
    ax.set_ylabel(r"Euler error $|e|$")
    ax.set_xlim(np.exp(BOX_LNK[0]) * 0.9, np.exp(BOX_LNK[1]) * 1.1)
    style.panel(ax, "c", "Euler error at $z=1$")
    axes[2].text(np.sqrt(k_lo * k_hi), 1.5e-2, "simulated\nrange", ha="center", va="top", fontsize=6.5, color=style.SLATE)
    for a in axes[1:]:
        a.set_xticks([0.1, 0.2, 0.5], ["0.1", "0.2", "0.5"])
        a.minorticks_off()
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "fig_bm.pdf")


if __name__ == "__main__":
    main()
