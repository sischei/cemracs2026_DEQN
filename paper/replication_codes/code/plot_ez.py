"""Figure for Section 4.6: DSICE of Cai and Lontzek without tipping points (gamma = 10, EIS 1.5).

(a) SCC across simulated paths: central 50% and 90% bands and mean, the SCC without shocks, and the forward
    check of Section 4.6 from the initial state and from states at the 5, 25, 50, 75 and 95% quantiles of the
    SCC in 2050 and 2100
(b) distribution of the absolute residuals of each equation on fresh paths under the physical measure and
    under the risk-adjusted measure, evaluated with a 7 x 7 Gauss-Hermite rule (training uses 3 x 3)

Usage: python3 plot_ez.py
Reads results/dsice_TAG_fan.csv (eval_dsice.py fan TAG), dsice_TAG_forward_later.json
(check_ez_forward.py --later TAG) and dsice_det_psi1.5.csv. The training loss of this network is not shown: it is
the last stage of a continuation from an already trained network, and Figure 9(a) shows the loss of a DEQN from scratch.
Writes figures/fig_ez.pdf and results/dsice_ez_error_stats.csv.
"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

import dsice_ez as m
import style
from cdice_core import OUT, TEST_SEEDS, file_hash, save_csv
from dsice_ez import X0

EQS = (r"$\ell_1$", r"$\ell_3$", r"$\ell_4$", r"$\ell_5$", r"$\ell_6$", r"$\ell_7$", r"$\ell_8$", r"$\ell_9$")
TAG = "ez_tD3"                    # the final network
YEARS, N_PATHS = 300, 64          # fresh paths under the physical measure, 2005-2304
TILT_YEARS, N_TILT = 100, 64      # fresh paths under the risk-adjusted measure, 2005-2104


def read(name: str) -> dict[str, np.ndarray] | None:
    path = OUT / name
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) if r[k] not in ("adam", "lm") else float(r[k] == "adam") for r in rows])
            for k in rows[0]}


def residuals(tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Signed residuals l1, l3-l9 with a 7 x 7 rule at the states of fresh paths under the physical and under the
    risk-adjusted measure, ordered by path and then by year. The shocks come from the test streams
    in cdice_core.TEST_SEEDS; the choice of the checkpoint used other paths."""
    cache = OUT / f"dsice_{tag}_residuals.npz"
    meta = json.dumps({"checkpoint": file_hash(OUT / f"dsice_{tag}.pt"), "nodes": 7, "years": [YEARS, TILT_YEARS],
                       "paths": [N_PATHS, N_TILT], "torch": torch.__version__,
                       "seeds": [TEST_SEEDS["dsice_shocks"], TEST_SEEDS["dsice_tilted"]]}, sort_keys=True)
    if cache.exists():
        z = np.load(cache)
        if "meta" in z and str(z["meta"]) == meta:
            return z["physical"], z["tilted"]
    torch.set_num_threads(3)
    net, model = m.load(tag)
    model.blend = 1.0
    eps = np.random.default_rng(TEST_SEEDS["dsice_shocks"]).normal(size=(N_PATHS, YEARS, 2))
    xs = torch.as_tensor(model.simulate(net, YEARS, eps)["x"].reshape(-1, 9))
    model.set_quadrature(7)
    with torch.no_grad():
        xt = model.simulate_tilted(net, TILT_YEARS, np.tile(X0, (N_TILT, 1)),
                                  torch.Generator().manual_seed(TEST_SEEDS["dsice_tilted"]))
        out = [torch.cat([model.residuals(net, xb)[:, :8] for xb in x.split(4096)]).numpy()
               for x in (xs, xt.reshape(-1, 9))]
    np.savez(cache, physical=out[0], tilted=out[1], meta=meta)
    return out[0], out[1]


def main() -> None:
    tag = TAG
    style.apply()
    fig, (ax_a, ax_c) = plt.subplots(1, 2, figsize=(style.FULL * 0.78, 2.45), gridspec_kw={"wspace": 0.3})

    # (a) SCC fan in levels, with the forward check
    fan, det = read(f"dsice_{tag}_fan.csv"), read("dsice_det_psi1.5.csv")
    yr = fan["year"]
    ax_a.fill_between(yr, fan["p5"], fan["p95"], color=style.SEA, alpha=0.18, lw=0, label="central 90%")
    ax_a.fill_between(yr, fan["p25"], fan["p75"], color=style.SEA, alpha=0.32, lw=0, label="central 50%")
    ax_a.plot(yr, fan["mean"], color=style.SEA, lw=1.3, label="mean")
    keep = det["year"] <= yr.max()
    ax_a.plot(det["year"][keep], det["scc"][keep], color=style.INK, lw=0.9, ls="--", label="no shocks")
    fwd_path = OUT / f"dsice_{tag}_forward_later.json"
    if not fwd_path.exists():
        raise FileNotFoundError(f"{fwd_path.name} is missing: run python3 code/check_ez_forward.py --later {tag}")
    fwd = json.loads(fwd_path.read_text())
    ax_a.errorbar([r["year"] for r in fwd], [r["scc_forward"] for r in fwd], yerr=[2 * r["scc_forward_se"] for r in fwd],
                  fmt="o", ms=3.0, mfc="white", mec=style.CLAY, mew=0.9, ecolor=style.CLAY, elinewidth=0.9,
                  capsize=1.6, label="forward check", zorder=5)
    ax_a.set_xlim(2003, yr.max() + 3)
    ax_a.set_xticks([2005, 2050, 2100])
    ax_a.set_ylim(0, None)
    ax_a.set_xlabel("year")
    ax_a.set_ylabel("SCC (USD per tC)")
    ax_a.legend(loc="upper left", fontsize=5.8)
    style.panel(ax_a, "a", "SCC across simulated paths")

    # (b) residuals on fresh paths under the two measures
    rows, width = [], 0.36
    for k, (signed, label, color) in enumerate(zip(residuals(tag), ("model probabilities", "risk-adjusted probabilities"),
                                                 (style.SEA, style.CLAY))):
        res = np.abs(signed)
        pos = np.arange(8) + (k - 0.5) * width
        lo, q1, md, q3, hi = (np.quantile(res, q, axis=0) for q in (0.001, 0.25, 0.5, 0.75, 0.999))
        ax_c.vlines(pos, lo, hi, color=color, lw=0.8)
        ax_c.bar(pos, q3 - q1, bottom=q1, width=width * 0.85, color=color, alpha=0.35, lw=0, label=label)
        ax_c.hlines(md, pos - width * 0.42, pos + width * 0.42, color=color, lw=1.2)
        for j, name in enumerate(EQS):
            r = res[:, j]
            rows.append({"paths": label, "equation": name.strip("$\\"), "mean": r.mean(), "median": np.median(r),
                         "q75": np.quantile(r, 0.75), "q999": np.quantile(r, 0.999), "max": r.max(),
                         "signed_mean": signed[:, j].mean()})
    ax_c.set_yscale("log")
    ax_c.set_xticks(range(8), EQS)
    ax_c.set_ylabel("absolute residual")
    ax_c.set_ylim(1e-7, 1.0)
    ax_c.legend(loc="upper left", fontsize=5.8, title="fresh paths drawn with", title_fontsize=5.8)
    style.panel(ax_c, "b", "Residuals on fresh paths")

    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.17, top=0.9)
    style.save(fig, "fig_ez.pdf")
    save_csv("dsice_ez_error_stats.csv", rows)
    for r in rows:
        print(f"{r['paths']:20s} {r['equation']:5s} mean {r['mean']:.2e}  median {r['median']:.2e}  "
              f"q75 {r['q75']:.2e}  q999 {r['q999']:.2e}  signed mean {r['signed_mean']:+.2e}")


if __name__ == "__main__":
    main()
