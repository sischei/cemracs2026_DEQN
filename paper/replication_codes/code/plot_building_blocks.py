"""Figure 3: climate and damage building blocks.

(a) fraction of a 100 GtC pulse that remains in the atmosphere (carbon cycle alone; the linear
    emulator's pulse response does not depend on the background state), DICE-2016 (5-year step)
    vs CDICE (annual), with the extreme CDICE calibrations to MESMO and LOVECLIM as separate
    lines (as in Folini et al. 2025, Fig. 2) and the multi-model-mean impulse-response fit of
    Joos et al. (2013, present-day 100 GtC pulse), the target CDICE is calibrated to;
(b) warming after an abrupt quadrupling of CO2 (energy balance alone), DICE-2016 vs CDICE,
    with the extreme CDICE calibrations to HadGEM2-ES and GISS-E2-R as separate lines (they
    cross after about three years, so they are not drawn as a band);
(c) damage functions: DICE-2016, DICE-2023, Weitzman (2012), and the psi_2 range of Section 5.

All emulator parameters are those of the calibration tables in Folini et al. (2025); DICE-2016
values are the 5-year parameters of Nordhaus (2017) converted to annual rates.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import style
from cdice_core import save_csv

# carbon cycle: (b12, b23, M_eq (GtC), time step) with annual b's
CARBON = {
    "DICE-2016": (0.024, 0.0014, (588.0, 360.0, 1720.0), 5),
    "CDICE": (0.054, 0.0082, (607.0, 489.0, 1281.0), 1),
    "CDICE-MESMO": (0.059, 0.008, (607.0, 305.0, 865.0), 1),
    "CDICE-LOVECLIM": (0.067, 0.0095, (607.0, 600.0, 1385.0), 1),
}
# energy balance: (c1, c3, c4, F2x, ECS, time step), c1 and c4 annual values
TEMP = {
    "DICE-2016": (0.0201, 0.088, 0.005, 3.6813, 3.1, 5),
    "CDICE": (0.137, 0.73, 0.00689, 3.45, 3.25, 1),
    "CDICE-HadGEM2-ES": (0.154, 0.55, 0.00671, 2.95, 4.55, 1),
    "CDICE-GISS-E2-R": (0.213, 1.16, 0.00921, 3.65, 2.15, 1),
}
JOOS = (0.2173, (0.2240, 0.2824, 0.2763), (394.4, 36.54, 4.304))
YEARS = 300


def pulse(name: str) -> tuple[np.ndarray, np.ndarray]:
    b12, b23, meq, dt = CARBON[name]
    a, u, l = meq
    P = np.array([[1 - dt * b12, dt * b12 * a / u, 0.0],
                  [dt * b12, 1 - dt * b12 * a / u - dt * b23, dt * b23 * u / l],
                  [0.0, dt * b23, 1 - dt * b23 * u / l]])
    m = np.array(meq) + np.array([100.0, 0.0, 0.0])
    t, frac = [0], [1.0]
    for k in range(1, YEARS // dt + 1):
        m = P @ m
        t.append(k * dt)
        frac.append((m[0] - meq[0]) / 100.0)
    return np.array(t), np.array(frac)


def quadrupling(name: str) -> tuple[np.ndarray, np.ndarray]:
    c1, c3, c4, f2x, ecs, dt = TEMP[name]
    forcing = 2.0 * f2x
    ta, to = 0.0, 0.0
    t, out = [0], [0.0]
    for k in range(1, 150 // dt + 1):
        ta, to = (ta + dt * c1 * (forcing - f2x / ecs * ta - c3 * (ta - to)), to + dt * c4 * (ta - to))
        t.append(k * dt)
        out.append(ta)
    return np.array(t), np.array(out)


def main() -> None:
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.1))
    rows = []

    ax = axes[0]
    for name, ls, dy in (("CDICE-MESMO", (0, (1, 1.2)), 0.035), ("CDICE-LOVECLIM", (0, (4, 1.5, 1, 1.5)), -0.075)):
        t1, f1 = pulse(name)
        ax.plot(t1, f1, color=style.SEA, lw=0.8, ls=ls)
        ax.text(235, np.interp(235, t1, f1) + dy, name.replace("CDICE-", ""), fontsize=5.8, color=style.INK,
                ha="center")
        rows += [{"panel": "a", "model": name, "t": a, "value": b} for a, b in zip(t1, f1)]
    tj = np.arange(YEARS + 1)
    joos = JOOS[0] + sum(a * np.exp(-tj / tau) for a, tau in zip(JOOS[1], JOOS[2]))
    ax.plot(tj, joos, color=style.SLATE, lw=1.0, ls=(0, (3, 2)), label="Joos et al. multi-model mean")
    tc, fc = pulse("CDICE")
    td, fd = pulse("DICE-2016")
    ax.plot(tc, fc, color=style.SEA, lw=1.2, label="CDICE")
    ax.plot(td, fd, color=style.CLAY, lw=1.2, label="DICE-2016")
    rows += [{"panel": "a", "model": "CDICE", "t": a, "value": b} for a, b in zip(tc, fc)]
    rows += [{"panel": "a", "model": "DICE-2016", "t": a, "value": b} for a, b in zip(td, fd)]
    ax.set_xlim(0, YEARS)
    ax.set_ylim(0, 1)
    ax.set_xlabel("years after the pulse")
    ax.set_ylabel("airborne fraction")
    ax.legend(loc="upper right", fontsize=6.3)
    style.panel(ax, "a", "100 GtC pulse")

    ax = axes[1]
    for name, ls, dy in (("CDICE-HadGEM2-ES", (0, (1, 1.2)), 0.3), ("CDICE-GISS-E2-R", (0, (4, 1.5, 1, 1.5)), -0.6)):
        t1, f1 = quadrupling(name)
        ax.plot(t1, f1, color=style.SEA, lw=0.8, ls=ls)
        ax.text(105, np.interp(105, t1, f1) + dy, name.replace("CDICE-", ""), fontsize=5.8, color=style.INK,
                ha="center")
        rows += [{"panel": "b", "model": name, "t": a, "value": b} for a, b in zip(t1, f1)]
    tc, fc = quadrupling("CDICE")
    td, fd = quadrupling("DICE-2016")
    ax.plot(tc, fc, color=style.SEA, lw=1.2, label="CDICE")
    ax.plot(td, fd, color=style.CLAY, lw=1.2, label="DICE-2016")
    rows += [{"panel": "b", "model": "CDICE", "t": a, "value": b} for a, b in zip(tc, fc)]
    rows += [{"panel": "b", "model": "DICE-2016", "t": a, "value": b} for a, b in zip(td, fd)]
    ax.set_xlim(0, 150)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"years after quadrupling CO$_2$")
    ax.set_ylabel(r"warming ($^\circ$C)")
    ax.legend(loc="lower right", fontsize=6.3)
    style.panel(ax, "b", r"Abrupt 4$\times$CO$_2$")

    ax = axes[2]
    T = np.linspace(0, 6, 121)
    ax.fill_between(T, 100 * 0.002 * T ** 2, 100 * 0.008 * T ** 2, color=style.LIGHT, lw=0,
                    label=r"$\psi_2\in[0.002,0.008]$")
    ax.plot(T, 100 * 0.00236 * T ** 2, color=style.SEA, lw=1.2, label="DICE-2016")
    ax.plot(T, 100 * 0.00347 * T ** 2, color=style.INK, lw=1.0, ls=(0, (3, 2)), label="DICE-2023")
    weitz = 1.0 - 1.0 / (1.0 + (T / 20.46) ** 2 + (T / 6.081) ** 6.754)
    ax.plot(T, 100 * weitz, color=style.CLAY, lw=1.2, label="Weitzman")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 55)
    ax.set_xlabel(r"warming $T$ ($^\circ$C)")
    ax.set_ylabel("damages (% of output)")
    ax.legend(loc="upper left", fontsize=6.3)
    style.panel(ax, "c", "Damage functions")
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "fig_blocks.pdf")
    save_csv("blocks.csv", rows)
    for name in CARBON:
        t, f = pulse(name)
        print(f"{name:16s} airborne fraction after 20y {np.interp(20, t, f):.2f}, 100y {np.interp(100, t, f):.2f}")
    for name in TEMP:
        t, f = quadrupling(name)
        print(f"{name:16s} 4xCO2 warming after 10y {np.interp(10, t, f):.2f}, 100y {np.interp(100, t, f):.2f}")
    print("Joos MMM 20y %.2f 100y %.2f" % (np.interp(20, tj, joos), np.interp(100, tj, joos)))


if __name__ == "__main__":
    main()
