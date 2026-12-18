"""Figure: the four computational challenges of a global solution, as schematics.

Every panel is computed from the elementary objects it shows; no model solution is used.
(a) expectations: nodes per expectation, for a product rule with five nodes per shock (5^n) and for
    random draws (Monte Carlo) with a standard error of 1% and 0.1% of the standard deviation of the
    variable that is averaged (10^4 and 10^6 draws, for any number of shocks);
(b) many state variables: points of a grid with ten points per state variable, labeled with the time of
    one sweep at one second per point;
(c) kinks: a policy p(x) = min{1, g(x)} with smooth increasing g, and a least-squares polynomial of
    degree DEG fitted to it;
(d) visited region: a grid with ten points per state variable on the unit square and a thin curved band
    of states that the economy visits; grid points inside the band are counted.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.polynomial import Chebyshev

import style

DEG, X_KINK = 8, 0.45          # (c) polynomial degree and location of the kink
N_GRID, HALF_WIDTH = 10, 0.05  # (d) grid points per dimension and half-width of the band


SMALL = 7.8  # font size of the labels inside the panels


def expectations(ax) -> None:
    n = np.arange(1, 11)
    ax.semilogy(n, 5.0 ** n, color=style.INK, lw=1.3)
    for x in (1, 10):
        ax.plot([x], [5.0 ** x], "o", color=style.INK, ms=3)
    ax.text(5.0, 40, "grid with\n5 nodes per shock", fontsize=SMALL, color=style.INK, ha="left", va="center")
    for level, label in ((1e4, "random draws, 1% error"), (1e6, "random draws, 0.1% error")):
        ax.axhline(level, color=style.CLAY, lw=1.0, ls=(0, (3, 1.5)))
        ax.text(0.7, level * 1.5, label, fontsize=SMALL, color=style.CLAY, ha="left", va="bottom")
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(1, 1e8)
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8])
    ax.set_xlabel("number of shocks")
    ax.set_ylabel("nodes for one expectation")
    style.panel(ax, "a", "Expectations")


def dimension(ax) -> None:
    d = np.arange(1, 13)
    ax.semilogy(d, 10.0 ** d, color=style.INK, lw=1.3)
    for x, label in ((1, "10 seconds"), (5, "1 day"), (7, "4 months (DICE)"), (10, "300 years")):
        ax.plot([x], [10.0 ** x], "o", color=style.INK, ms=3)
        ax.text(x + 0.45, 10.0 ** (x - 0.4), label, fontsize=SMALL, color=style.INK, ha="left", va="center")
    ax.text(0.9, 10.0 ** 10.6, "time for one sweep,\n1 second per point", fontsize=SMALL, color=style.INK, ha="left", va="center")
    ax.set_xlim(0.4, 13)
    ax.set_ylim(1, 1e12)
    ax.set_yticks([1, 1e3, 1e6, 1e9, 1e12])
    ax.set_xticks([1, 3, 5, 7, 10, 12])
    ax.set_xlabel("number of state variables")
    ax.set_ylabel("grid points")
    style.panel(ax, "b", "Many state variables")
    # one sweep at one second per point
    for x in (1, 5, 7, 10):
        t = 10.0 ** x
        print(f"d={x}: {t:.3g} s = {t / 86400:.3g} days = {t / 86400 / 30.44:.3g} months = {t / 3.156e7:.3g} years")


def kinks(ax) -> None:
    x = np.linspace(0.0, 1.0, 400)
    policy = np.minimum(1.0, 0.05 + 0.95 * (x / X_KINK) ** 2.5)
    fit = Chebyshev.fit(x, policy, DEG)(x)
    line = dict(arrowstyle="-", color=style.SLATE, lw=0.6, shrinkA=1, shrinkB=2)
    ax.axvspan(X_KINK, 1.0, color=style.LIGHT, alpha=0.6, lw=0)
    ax.plot(x, policy, color=style.INK, lw=1.3)
    ax.plot(x, fit, color=style.CLAY, lw=1.1, ls=(0, (3, 1.5)))
    ax.plot([X_KINK], [1.0], "o", color=style.INK, ms=3)
    ax.annotate("kink", (X_KINK, 1.0), xytext=(0.27, 1.07), fontsize=SMALL, ha="center", va="center", arrowprops=line)
    ax.text(0.725, 0.12, "constraint binds", fontsize=SMALL, ha="center", color=style.INK)
    ax.annotate("policy", (0.32, np.interp(0.32, x, policy)), xytext=(0.12, 0.6), fontsize=SMALL, ha="center", va="center", arrowprops=line)
    i = np.argmax(fit * (x < 0.8))
    ax.annotate("fitted polynomial\nexceeds the bound", (x[i], fit[i]), xytext=(0.725, 0.72), fontsize=SMALL, ha="center", va="center",
                color=style.CLAY, arrowprops=dict(arrowstyle="-", color=style.CLAY, lw=0.6, shrinkA=1, shrinkB=2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.set_xticks([])
    ax.set_yticks([0, 1.0])
    ax.set_yticklabels(["0", "upper\nbound"])
    ax.set_xlabel("state")
    ax.set_ylabel("policy", labelpad=-8)
    style.panel(ax, "c", "Kinks")
    print(f"kinks: polynomial max {fit.max():.3f} (bound 1), max abs error {np.abs(fit - policy).max():.3f}")


def geometry(ax) -> None:
    def centre(x):
        return 0.08 + 0.84 * x ** 2.2

    g = (np.arange(N_GRID) + 0.5) / N_GRID
    gx, gy = np.meshgrid(g, g)
    inside = np.abs(gy - centre(gx)) <= HALF_WIDTH
    x = np.linspace(0.0, 1.0, 300)
    upper = np.minimum(centre(x) + HALF_WIDTH, 1.0)
    keep = centre(x) - HALF_WIDTH < 1.0
    ax.fill_between(x[keep], centre(x[keep]) - HALF_WIDTH, upper[keep], color=style.SEA, alpha=0.25, lw=0)
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=style.INK, lw=0.6))
    ax.scatter(gx[~inside], gy[~inside], s=11, facecolor="none", edgecolor=style.SLATE, lw=0.6)
    ax.scatter(gx[inside], gy[inside], s=13, color=style.SEA, lw=0, zorder=3)
    x0 = 0.985
    line = lambda c: dict(arrowstyle="-", color=c, lw=0.6, shrinkA=1, shrinkB=1)
    ax.annotate("region that the\neconomy visits", (x0, centre(x0) + 0.01), xytext=(1.1, 0.88), fontsize=SMALL, ha="left", va="center", color=style.SEA, arrowprops=line(style.SEA))
    ax.annotate("10 grid points\ninside the region", (0.75, 0.55), xytext=(1.1, 0.55), fontsize=SMALL, ha="left", va="center", color=style.SEA, arrowprops=line(style.SEA))
    ax.annotate("90 grid points\noutside", (0.95, 0.15), xytext=(1.1, 0.2), fontsize=SMALL, ha="left", va="center", color=style.SLATE, arrowprops=line(style.SLATE))
    ax.text(0.5, -0.05, "first state", ha="center", va="top")
    ax.text(-0.05, 0.5, "second state", ha="right", va="center", rotation=90)
    ax.set_xlim(-0.02, 1.75)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", anchor="NW")
    ax.axis("off")
    ax.set_title("(d)  Small visited region", loc="left", x=-0.02, pad=4.0)
    print(f"geometry: {int(inside.sum())} of {N_GRID ** 2} grid points lie in the band")


def main() -> None:
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL * 0.92, 4.1))
    expectations(axes[0, 0])
    dimension(axes[0, 1])
    kinks(axes[1, 0])
    geometry(axes[1, 1])
    fig.tight_layout(w_pad=2.0, h_pad=1.2)
    style.save(fig, "fig_challenges.pdf")


if __name__ == "__main__":
    main()
