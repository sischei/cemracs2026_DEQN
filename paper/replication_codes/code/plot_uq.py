"""Figure: uncertainty quantification of the SCC in stochastic CDICE (reads results/uq_*.csv).

Every panel is labeled so that it reads without the caption:
(a) Step 2: GP mean of E[SCC_2020 | theta] over the parameter box, with the evaluations it interpolates
    (each simulated with the parameterized DEQN of Step 1) and the baseline;
(b) Step 1 against benchmarks: signed relative error of the parameterized DEQN against Newton solutions of the
    deterministic model and against DEQNs trained at fixed theta for the stochastic model;
(c) univariate effects E[SCC_t | one parameter] / E[SCC_t], with the parameter values on two colored rows;
(d) median and 90% band across TFP shocks at three fixed parameter values;
(e) the two terms of the law of total variance, as standard deviations;
(f) first-order Sobol indices and the interaction on the GP, as bars: the full ranges in three years and two narrower
    ranges of psi_2 in 2020.

Teal and rust stand for rho and psi_2 in panels (c) and (f); panel (e) therefore uses the two neutral colors.
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from scipy.interpolate import RegularGridInterpolator

import style
from cdice_core import BASE_PARAMS, OUT

SMALL = 6.3                                    # legend and annotation font size
N_SHOWN = 20                                   # held-out points drawn in panel (a)
DASH = (0, (3, 2))


def read(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows])


def validation(ax) -> None:
    """(b) signed relative error 100 (SCC_param / SCC_ref - 1) of the parameterized DEQN."""
    years = (("2020", "o"), ("2050", "s"), ("2100", "D"))
    det = read("cdice_det_vs_exact.csv")
    for k, mk in years:
        ax.plot(col(det, f"scc{k}"), 100 * col(det, f"err{k}"), mk, ms=2.6, mfc="white", mec=style.SEA, mew=0.6,
                ls="none")
    pw = read("uq_pointwise.csv")
    for k, mk in years:
        ax.plot(col(pw, f"scc{k}_fixed"), 100 * col(pw, f"err{k}"), mk, ms=3.0, color=style.CLAY, ls="none")
    worst = max(np.abs(col(det, f"err{k}")).max() for k, _ in years), max(np.abs(col(pw, f"err{k}")).max() for k, _ in years)
    print(f"(b) largest |error|: deterministic {100 * worst[0]:.2f}%, stochastic {100 * worst[1]:.2f}%")
    ax.axhspan(-1, 1, color=style.LIGHT, lw=0)
    ax.axhline(0, color=style.SLATE, lw=0.6)
    h_det, = ax.plot([], [], "o", mfc="white", mec=style.SEA, ms=3, ls="none")
    h_sto, = ax.plot([], [], "o", color=style.CLAY, ms=3, ls="none")
    leg = ax.legend([h_sto, h_det], ["stochastic model:\nDEQN trained at fixed $\\theta$",
                                     "deterministic version:\nNewton benchmark"],
                    title="parameterized DEQN vs.", title_fontsize=SMALL, loc="lower right", fontsize=SMALL, handletextpad=0.3,
                    labelspacing=0.4, framealpha=0.9, borderaxespad=0.3)
    leg._legend_box.align = "left"
    ax.add_artist(leg)
    hy = [ax.plot([], [], mk, mfc="white", mec=style.SLATE, mew=0.6, ms=3, ls="none")[0] for _, mk in years]
    ax.legend(hy, [f"SCC {k}" if i == 0 else k for i, (k, _) in enumerate(years)], loc="upper left", ncol=3,
              fontsize=SMALL, handletextpad=0.1, columnspacing=0.6, framealpha=0.9, borderaxespad=0.3)
    ax.text(1.3e3, 1.0, r"$\pm1\%$", fontsize=SMALL, color=style.SLATE, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(12, 2000)
    ax.set_xlabel(r"benchmark SCC (USD per tCO$_2$)")
    ax.set_ylabel("error of parameterized DEQN (%)")
    ax.set_ylim(-3.1, 1.75)
    ax.set_yticks([-1, 0, 1])
    style.panel(ax, "b", "Step 1 vs. benchmarks")


def univariate(ax) -> None:
    """(c) E[SCC_t | rho] and E[SCC_t | psi_2] relative to E[SCC_t], against the value of the parameter."""
    uni = read("uq_univariate.csv")
    for k, ls in (("2020", "-"), ("2100", DASH)):
        rows = [r for r in uni if r["qoi"] == k]
        u = col(rows, "u")
        mean = col(rows, "mean")[0]
        ax.plot(u, col(rows, "effect_rho") / mean, color=style.SEA, ls=ls, lw=1.1,
                label=rf"$\mathbb{{E}}[\mathrm{{SCC}}_t\mid\rho]$, {k}")
        ax.plot(u, col(rows, "effect_psi2") / mean, color=style.CLAY, ls=ls, lw=1.1,
                label=rf"$\mathbb{{E}}[\mathrm{{SCC}}_t\mid\psi_2]$, {k}")
    ax.axhline(1.0, color=style.SLATE, lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.35, 2.25)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    # the x-axis runs over each parameter's range: two colored rows of tick labels
    ax.set_xticks([0, 0.5, 1], ["", "", ""])
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    rows = ((style.SEA, ("0.5%", r"$\rho=1.5\%$", "2.5%"), -0.045),
            (style.CLAY, ("0.002", r"$\psi_2=0.005$", "0.008"), -0.15))
    for color, ticks, y in rows:
        for x, t in zip((0, 0.5, 1), ticks):
            ax.text(x, y, t, transform=tr, color=color, ha="center", va="top", fontsize=7.5)
    ax.set_ylabel(r"relative to the mean $\mathbb{E}[\mathrm{SCC}_t]$")
    h, lab = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]  # rho 2020, rho 2100, psi2 2020, psi2 2100
    # one column in the empty wedge between the two curves
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", ncol=1, fontsize=SMALL,
              handlelength=2.2, labelspacing=0.3, borderaxespad=0.3)
    style.panel(ax, "c", "Univariate effects")


def fans(ax) -> None:
    """(d) SCC across TFP shocks at three fixed parameter values (theta fixed along each path)."""
    fan = read("uq_fan.csv")
    rho_b, psi_b = BASE_PARAMS
    cases = (("high", style.CLAY, r"$\rho=0.5\%$, $\psi_2=0.008$"),
             ("baseline", style.SEA, rf"baseline: $\rho={100 * rho_b:.1f}\%$, $\psi_2={psi_b:.5f}$"),
             ("low", style.INK, r"$\rho=2.5\%$, $\psi_2=0.002$"))
    handles, labels = [], []
    for name, color, lab in cases:
        rows = [r for r in fan if r["case"] == name]
        yr = col(rows, "year")
        band = ax.fill_between(yr, col(rows, "q5"), col(rows, "q95"), color=color, alpha=0.22, lw=0)
        line, = ax.plot(yr, col(rows, "q50"), color=color, lw=1.1)
        handles.append((band, line))
        labels.append(lab)
    handles += [ax.plot([], [], color=style.SLATE, lw=1.1)[0], Patch(color=style.SLATE, alpha=0.3, lw=0)]
    labels += ["median", "90% band across TFP shocks"]
    ax.legend(handles, labels, loc="upper left", fontsize=SMALL, handlelength=1.6, framealpha=0.9,
              borderaxespad=0.3)
    ax.set_xlim(2020, 2100)
    ax.set_ylim(0, 2400)
    ax.set_xlabel("year")
    ax.set_ylabel(r"SCC (USD per tCO$_2$)")
    style.panel(ax, "d", r"TFP shocks at fixed $\theta$")


def variance(ax) -> None:
    """(e) the two terms of the law of total variance, as standard deviations."""
    sp = read("uq_variance_split.csv")
    yr = col(sp, "year")
    sd_par, sd_shock = np.sqrt(col(sp, "var_params")), np.sqrt(col(sp, "var_shocks"))
    ax.plot(yr, sd_par, color=style.INK, lw=1.2,
            label="parameter uncertainty\n" + r"$\mathrm{Var}(\mathbb{E}[\mathrm{SCC}_t\mid\theta])^{1/2}$")
    ax.plot(yr, sd_shock, color=style.SLATE, lw=1.2,
            label="TFP shocks\n" + r"$\mathbb{E}[\mathrm{Var}(\mathrm{SCC}_t\mid\theta)]^{1/2}$")
    # the wedge between the curves is too narrow for labels; the upper left is empty
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.6, labelspacing=0.8, framealpha=0.9,
              borderaxespad=0.3)
    ax.set_xlim(2020, 2100)
    ax.set_ylim(0, None)
    ax.set_xlabel("year")
    ax.set_ylabel(r"std. dev. of SCC$_t$ (USD per tCO$_2$)")
    style.panel(ax, "e", "Two sources of variance")
    print(f"(e) sd params {sd_par[0]:.1f} -> {sd_par[-1]:.1f}; sd shocks {sd_shock[0]:.2f} -> {sd_shock[-1]:.2f}; "
          f"risk share of variance {100 * (1 - col(sp, 'share_params'))[[0, -1]]}")


def indices(ax) -> None:
    """(f) first-order Sobol indices and the interaction, as shares of the parameter variance (all on the GP): the full
    ranges in three years, and two narrower ranges of psi_2 in 2020."""
    idx, rg = read("uq_indices.csv"), read("uq_ranges.csv")
    rows = []
    for k in ("2020", "2050", "2100"):
        d = next(x for x in idx if x["qoi"] == k and x["source"] == "gp")
        rows.append((k, float(d["S_rho"]), float(d["S_psi2"])))
    for up in (0.005, 0.0026):                 # upper end of the narrower range [0.002, up]
        d = min((x for x in rg if x["qoi"] == "2020"), key=lambda x: abs(float(x["psi2_upper"]) - up))
        rows.append((rf"$\psi_2\leq{up:g}$", float(d["S_rho"]), float(d["S_psi2"])))
    ypos = [0, 1, 2, 3.9, 4.9]
    parts = ((style.SEA, r"$S_\rho$"), (style.CLAY, r"$S_{\psi_2}$"), (style.SAND, "interaction"))
    for y, (name, s_rho, s_psi) in zip(ypos, rows):
        left = 0.0
        for (color, _), width in zip(parts, (s_rho, s_psi, 1 - s_rho - s_psi)):
            ax.barh(y, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8)
            if width >= 0.1:                   # the value is printed where the segment is wide enough
                ax.text(left + width / 2, y, f"{width:.2f}", ha="center", va="center", fontsize=7, color="white")
            left += width
        print(f"(f) {name}: S_rho {s_rho:.3f}, S_psi2 {s_psi:.3f}, interaction {1 - s_rho - s_psi:.3f}")
    ax.set_yticks(ypos, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.text(0.0, -0.62, "full ranges", fontsize=SMALL, ha="left", va="bottom")
    ax.text(0.0, 3.28, r"narrower range of $\psi_2$, in 2020", fontsize=SMALL, ha="left", va="bottom")
    ax.set_ylim(5.45, -1.75)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("share of parameter variance")
    ax.spines["left"].set_visible(False)
    ax.legend([Patch(facecolor=c, edgecolor="none") for c, _ in parts], [lab for _, lab in parts], loc="upper center",
              ncol=3, fontsize=SMALL, handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    style.panel(ax, "f", "Sobol indices")


def surface(fig, slot) -> None:
    """(a) GP surrogate of E[SCC_2020] as a surface over the parameter box, with the evaluations it interpolates."""
    pos = slot.get_position()
    slot.remove()
    ax = fig.add_axes([pos.x0 - 0.03, pos.y0 - 0.05, pos.width + 0.035, pos.height + 0.08], projection="3d")
    ax.computed_zorder = False
    surf = read("uq_surface.csv")
    n = int(round(np.sqrt(len(surf))))
    rho = col(surf, "rho").reshape(n, n)
    psi = col(surf, "psi2").reshape(n, n)
    Z = col(surf, "scc2020").reshape(n, n)
    R, P = rho * 100, psi * 1000
    ramp = LinearSegmentedColormap.from_list("clay", ["#F7ECE4", "#E2A47F", style.CLAY, "#5C240C"])
    ax.plot_surface(R, P, Z, cmap=ramp, rstride=2, cstride=2, linewidth=0.15, edgecolor=(1, 1, 1, 0.35),
                    antialiased=True, alpha=0.95, zorder=1)
    des = read("uq_design.csv")
    handles = [Patch(facecolor="#E2A47F", edgecolor="none")]  # the surface
    for ph, mk, face in (("LHS", "o", "white"), ("BAL", "^", style.SEA)):
        rows = [r for r in des if r["phase"] == ph]
        ax.scatter(col(rows, "rho") * 100, col(rows, "psi2") * 1000, col(rows, "scc2020"), marker=mk, s=9,
                   c=face, edgecolors=style.INK, linewidths=0.5, depthshade=False, zorder=3)
        handles.append(plt.Line2D([], [], marker=mk, ms=3.2, mfc=face, mec=style.INK, mew=0.5, ls="none"))
    test = read("uq_test.csv")
    shown = test[:N_SHOWN]                      # the first N_SHOWN held-out points (random draws)
    ax.scatter(col(shown, "rho") * 100, col(shown, "psi2") * 1000, col(shown, "scc2020"), marker="x", s=10,
               c=style.INK, linewidths=0.7, depthshade=False, zorder=4)
    handles.append(plt.Line2D([], [], marker="x", ms=3.2, mec=style.INK, mew=0.7, ls="none"))
    rel = col(test, "gp2020") / col(test, "scc2020") - 1.0
    held = "held out, not used in fit"
    ax.text2D(0.99, -0.17, f"GP error at {len(test)} held-out points:\nroot-mean-square {100 * np.sqrt(np.mean(rel ** 2)):.1f}%, "
              f"max {100 * np.abs(rel).max():.1f}%", transform=ax.transAxes, fontsize=SMALL, color=style.INK,
              ha="right", va="bottom", linespacing=1.3)
    print(f"(a) held-out 2020: rms {100 * np.sqrt(np.mean(rel ** 2)):.2f}%, max {100 * np.abs(rel).max():.2f}%")
    base = RegularGridInterpolator((rho[:, 0], psi[0, :]), Z)([BASE_PARAMS])[0]
    star = ax.scatter([BASE_PARAMS[0] * 100], [BASE_PARAMS[1] * 1000], [base], marker="*", s=40, c=style.INK,
                      depthshade=False, zorder=4)
    # the baseline is named in the legend: a label next to the star would sit on the surface
    ax.legend(handles + [star], ["GP mean", "used in fit: Latin hypercube", "used in fit: added by BAL", held,
                                 "baseline"],
              loc="upper right", bbox_to_anchor=(1.03, 0.9), fontsize=SMALL, handletextpad=0.3, labelspacing=0.2,
              framealpha=0.9, borderpad=0.3)
    ax.view_init(elev=24, azim=-122)
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(2, 8)
    ax.set_zlim(0, 290)
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_yticks([2, 5, 8])
    ax.set_zticks([0, 100, 200])
    ax.tick_params(axis="both", labelsize=6.5, pad=-2)
    ax.set_xlabel(r"$\rho$ (%)", labelpad=-6, fontsize=7.5)
    ax.set_ylabel(r"$\psi_2\times10^3$", labelpad=-4, fontsize=7.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor(style.LIGHT)
        axis._axinfo["grid"]["color"] = style.LIGHT
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax.text2D(0.04, 0.97, r"(a)  Step 2: GP of $\mathbb{E}[\mathrm{SCC}_{2020}\mid\theta]$", transform=ax.transAxes,
              fontsize=8.5, va="top")
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel(r"USD per tCO$_2$", labelpad=-7, fontsize=6.5, rotation=90)


def main() -> None:
    style.apply()
    fig, axes = plt.subplots(2, 3, figsize=(style.FULL, 4.9))
    validation(axes[0, 1])
    univariate(axes[0, 2])
    fans(axes[1, 0])
    variance(axes[1, 1])
    indices(axes[1, 2])
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    surface(fig, axes[0, 0])
    style.save(fig, "fig_uq.pdf")


if __name__ == "__main__":
    main()
