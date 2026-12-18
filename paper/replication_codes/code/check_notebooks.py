"""Compare the notebooks in notebooks/ with the code of the paper.

The notebooks are self-contained and repeat the model equations and the training code. This script runs the cells of
each notebook that define the model, and checks at random states that residuals, simulated paths, training batches,
and Jacobians agree with the code of the paper to rounding error, for the networks used in the paper. It also compares
the figures that the notebooks saved in notebooks/figures/ with those of the paper, pixel by pixel, and checks that the
equation numbers cited in the notebooks still belong to the same equations (only if main.aux, written by LaTeX from the
sources of the article, is in this folder; otherwise that check is skipped).

Usage: python3 code/check_notebooks.py        (a few minutes; trains nothing; needs pdftoppm for the figures)
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import warnings
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
warnings.filterwarnings("ignore", message=".*non-interactive.*")

import matplotlib.pyplot as plt
import numpy as np
import torch

import brock_mirman as bm
import cdice_core as core
import deqn_cdice as cdice
import dsice_ez as dsice
import uq_stochastic as uq
from cdice_core import OUT, ROOT
from gp_surrogate import Matern52GP

NOTEBOOKS = ROOT / "notebooks"
TOL = 1e-11
failures = 0


def definitions(name: str, last: str) -> dict:
    """Run the code cells of a notebook up to and including the first one that contains `last`."""
    nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__"}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        exec(compile(re.sub(r"(?m)^%.*$", "", src), name, "exec"), ns)
        plt.close("all")
        if last in src:
            return ns
    raise ValueError(f"{name}: no cell contains {last!r}")


def check(label: str, a, b, tol: float = TOL) -> None:
    global failures
    a, b = np.asarray(a), np.asarray(b)
    gap = float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
    failures += gap > tol
    print(f"  {'ok  ' if gap <= tol else 'FAIL'} {label:45s} {gap:.1e}")


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def check_brock_mirman() -> None:
    print("01_brock_mirman.ipynb")
    ns = definitions("01_brock_mirman.ipynb", "def train(")
    torch.manual_seed(7)
    mine = ns["Policy"]()
    torch.manual_seed(7)
    paper = bm.Policy()
    for order in (5, 11):
        check(f"Euler error, {order} nodes", *(f(n, *bm.box(500, gen(1)), order=order).detach()
                                              for f, n in ((ns["euler_error"], mine), (bm.euler_error, paper))))
    check("simulated states", torch.stack(ns["simulate"](mine, 64, 40, gen(2))), torch.stack(bm.simulate(paper, 64, 40, gen(2))))
    check("box", torch.stack(ns["box"](100, gen(3))), torch.stack(bm.box(100, gen(3))))


def check_cdice() -> None:
    print("02_cdice.ipynb")
    ns = definitions("02_cdice.ipynb", "def train(")
    for theta, horizon in ((core.BASE_PARAMS, 1200), ((0.005, 0.008), 2000)):
        a, b = ns["Newton"](*theta, horizon).solve(), core.Planner(*theta, H=horizon).solve()
        check(f"Newton benchmark at {theta}", a.y, b.y)
    for tag in ("vl_det", "fix0", "fix2", "vl_plant"):
        net_p, model_p = cdice.load(tag)
        cfg = model_p.cfg
        s = ns["Settings"](sigma=cfg.sigma_z, parameters=tuple(cfg.fixed), path_length=300)
        cfg.years = 300
        net, model = ns["Net"](), ns["Model"](s)
        net.load_state_dict(net_p.state_dict())
        rng = np.random.default_rng(1)
        eps = rng.normal(size=(8, 300)) if s.sigma > 0 else None
        sim = model.simulate(net, 300, eps, s.parameters, n=8)
        sim_p = model_p.simulate(net_p, np.tile(cfg.fixed, (8, 1)), 300, eps)
        for key, key_p in (("x", "x"), ("scc", "scc"), ("C", "c")):
            check(f"{tag}: simulated {key}", sim[key], sim_p[key_p])
        x = ns["draw_batch"](ns["sample_states"](model, net, np.random.default_rng(5)), 200, gen(2))
        x_p = cdice.draw(cdice.sample_pool(model_p, net_p, np.random.default_rng(5)), 200, gen(2), cfg.xi)
        check(f"{tag}: training batch", x, x_p)
        for label, a, b in zip(("residuals", "Jacobian"), ns["linearize"](model, net, x), cdice.linearize(model_p, net_p, x_p)):
            check(f"{tag}: {label}", a, b)


def check_dsice() -> None:
    print("03_dsice.ipynb")
    ns = definitions("03_dsice.ipynb", "def load(")
    stages = dict(zip(ns["STAGES"], ("det", "ez_a", "ez", "ez_tD", "ez_tD2", "ez_tD3")))
    for stage, tag in stages.items():
        net_p, model_p = dsice.load(tag)
        cfg, s = model_p.cfg, ns["STAGES"][stage]
        for mine, paper in ((s.adam_steps, cfg.adam_steps), (s.lm_steps, cfg.lm_steps if tag != "ez_a" else 0),
                            (s.paths, cfg.n_paths), (s.risk_adjusted, cfg.tilt_share), (s.lm_batch, cfg.lm_batch if tag != "ez_a" else s.lm_batch)):
            check(f"{stage}: setting", mine, paper)
        net, model = ns["load"](stage)
        for k, v in net_p.state_dict().items():
            check(f"{stage}: stored weights {k}", net.state_dict()[k], v)
        cfg.years = 300
        model.s = ns["replace"](s, path_length=300)
        eps = np.random.default_rng(3).normal(size=(8, 300, 2)) if s.shocks else None
        sim, sim_p = model.simulate(net, 300, eps), model_p.simulate(net_p, 300, eps)
        for key in ("x", "scc"):
            check(f"{stage}: simulated {key}", sim[key], sim_p[key])
        if s.shocks:
            x0 = np.tile(dsice.X0, (16, 1))
            check(f"{stage}: risk-adjusted paths", model.simulate_risk_adjusted(net, 100, x0, gen(4)), model_p.simulate_tilted(net_p, 100, x0, gen(4)))
        x = ns["draw_batch"](ns["sample_states"](model, net, np.random.default_rng(1)), 60, gen(2), s.risk_adjusted)
        x_p = dsice.draw(dsice.sample_pool(model_p, net_p, np.random.default_rng(1)), 60, gen(2), cfg.xi)
        check(f"{stage}: training batch", x, x_p)
        for label, a, b in zip(("residuals", "Jacobian"), ns["linearize"](model, net, x), dsice.linearize(model_p, net_p, x_p)):
            check(f"{stage}: {label}", a, b)


def check_surrogates() -> None:
    print("04_surrogates_uq.ipynb")
    ns = definitions("04_surrogates_uq.ipynb", "class GP:")
    rng = np.random.default_rng(6)
    theta = uq.to_theta(rng.random((6, 2)))
    ev = uq.Evaluator()
    for label, a, b in zip(("mean", "variance"), ns["moments"](theta), ev.moments(theta)):
        check(f"{label} of the SCC across paths", a, b)
    net, model = cdice.load("det")
    check("simulated SCC without shocks", ns["simulate"](ns["load"]("cdice_range_no_shocks.pt"), theta, 86)[0],
          model.simulate(net, theta, 86)["scc"])
    u, new = rng.random((20, 2)), rng.random((100, 2))
    y = np.exp(u @ [1.0, -0.5]) + u[:, 0] * u[:, 1]
    mine, paper = ns["GP"](u, y).fit(), Matern52GP(u, y).fit()
    mean, variance = paper.predict(new, return_var=True)
    check("GP: prediction", mine.mean(new), mean, 1e-8)               # both fits stop at a tolerance of the optimizer
    check("GP: standard deviation", mine.sd(new), np.sqrt(variance), 1e-6)
    check("GP: leave-one-out errors", mine.leave_one_out()[0], paper.loo_residuals(), 1e-6)


def check_figures() -> None:
    """Share of pixels that differ by more than 10 percent between the printed figure and the one of the notebook."""
    print("figures/")
    names = {3: "blocks", 4: "challenges", 6: "bm", 8: "cdice", 9: "cdice_training", 10: "ez", 12: "gp_bal", 13: "uq"}
    for number, name in names.items():
        with tempfile.TemporaryDirectory() as tmp:
            images = []
            for k, pdf in enumerate((NOTEBOOKS / "figures" / f"figure_{number:02d}.pdf", ROOT / "figures" / f"fig_{name}.pdf")):
                subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(pdf), f"{tmp}/{k}"], check=True)
                images.append(plt.imread(Path(tmp) / f"{k}.png")[..., :3])
        a, b = images
        share = 1.0 if a.shape != b.shape else (np.abs(a - b).max(-1) > 0.1).mean()
        check(f"Figure {number}", share, 0.0, 2e-2 if number == 6 else 1e-4)     # notebook 01 trains the networks of Figure 6 anew


def check_weights() -> None:
    print("weights/")
    files = {"cdice_corner_correct": "deqn_fix2", "cdice_corner_bubble": "deqn_vl_plant", "dsice_wrong_bubble": "dsice_ez_bubble",
             "dsice_wrong_tilt": "dsice_ez_tilt_adam", "dsice_wrong_overaccumulation": "unused/dsice_ez_overaccum",
             "dsice_wrong_value_bubble": "unused/dsice_ez_final",
             "cdice_table1_no_shocks": "deqn_vl_det", "cdice_table1_second_seed": "deqn_vl_s1",
             "cdice_table1_third_seed": "deqn_vl_s2", "cdice_table1_wide_stalled": "deqn_vl_wide",
             "cdice_table1_wide_second_seed": "deqn_vl_wide_s1", "cdice_table1_wide_third_seed": "deqn_vl_wide_s2",
             "cdice_table1_longer_training": "deqn_vl_long",
             "cdice_range_no_shocks": "deqn_det", "cdice_range_shocks": "deqn_stoch", "cdice_fixed_rho0.015_psi0.00236": "deqn_fix0",
             "cdice_fixed_rho0.005_psi0.002": "deqn_fix1", "cdice_fixed_rho0.025_psi0.002": "deqn_fix3",
             "cdice_fixed_rho0.025_psi0.008": "deqn_fix4", "cdice_fixed_rho0.008_psi0.006": "deqn_fix5"}
    for copy, original in files.items():
        a, b = (torch.load(p, map_location="cpu", weights_only=True)
                for p in (NOTEBOOKS / "weights" / f"{copy}.pt", OUT / f"{original}.pt"))
        check(copy, torch.cat([v.flatten() for v in a.values()]), torch.cat([v.flatten() for v in b.values()]))
    with (NOTEBOOKS / "weights" / "dsice_forward_check.csv").open() as file:
        copy = [[float(r[k]) for k in ("scc_network", "scc_forward", "standard_error")] for r in csv.DictReader(file)]
    original = json.loads((OUT / "dsice_ez_tD3_forward_later.json").read_text())
    same = (NOTEBOOKS / "weights" / "cdice_one_more_ton.csv").read_text() == (OUT / "pulse_check_uq.csv").read_text()
    check("cdice_one_more_ton", float(not same), 0.0)
    check("dsice_forward_check", copy, [[r[k] for k in ("scc_net", "scc_forward", "scc_forward_se")] for r in original])


# equation numbers as the notebooks use them, and the labels of these equations in the article
EQUATIONS = {
    "4": "carbon", "5": "forcing", "6": "temp", "9": "damage", "12": "nn", "13": "loss", "14": "bm", "15a": "bm_head", "15b": "bm_alloc",
    "15c": "bm_err", "17": "lm", "19": "clock", "20": "dice_state", "21": "lagrangian", "22": "dice_out", "23": "dice_gz", "24": "dice_lom",
    "25": "l1", "26": "l2", "27": "l3", "28": "l4", "29": "l45", "30": "l6", "31": "l7", "32": "l78", "33": "dice_loss_full", "34": "scc",
    "35": "tfp", "36": "dice_risk_state", "37": "beta_risk", "38": "l1_risk", "39": "l3_risk", "40": "lrr", "41": "ez_state", "42": "ez",
    "43": "ez_lagrangian", "45": "sdf", "46": "ez_l3", "47": "ez_l1", "48": "ez_l8", "49": "ez_l9", "50": "ez_scc", "51": "ez_scc_parts",
    "52": "ez_outputs", "53": "ez_lom", "54": "chistar", "55": "ez_loss", "56": "pseudo", "59": "gp", "60": "matern", "61": "acq",
    "62": "uq_state", "63": "mt", "64": "totvar", "65": "sobol", "66": "pareto"}


def check_equation_numbers() -> None:
    """Equation numbers in the text and in the comments of the notebooks, against the labels of the compiled article."""
    print("equation numbers")
    aux = ROOT / "main.aux"
    if not aux.exists():
        print("  skipped: main.aux of the compiled article is not in this folder")
        return
    labels = dict(re.findall(r"newlabel\{eq:([^}]*)\}\{\{([^}]*)\}", aux.read_text(encoding="utf-8")))
    check("numbers of the cited equations", float(any(labels.get(label) != number for number, label in EQUATIONS.items())), 0.0)
    for path in sorted(NOTEBOOKS.glob("0*.ipynb")):
        cited = set()
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            text = "".join(cell["source"])
            if cell["cell_type"] == "code":                       # comments and docstrings
                text = "\n".join(re.findall(r"#\s.*|\"\"\".*", text))
            text = re.sub(r"```.*?```", "", text, flags=re.S)
            cited |= {a or b for a, b in re.findall(r"\\tag\{(\d+[abc]?)\}|(?<![\w\\])\((\d{1,2}[abc]?)\)", text)}
        unknown = cited - set(EQUATIONS)
        check(f"{path.name}: {len(cited)} cited, unknown: {', '.join(sorted(unknown)) or 'none'}", len(unknown), 0.0)


if __name__ == "__main__":
    os.chdir(NOTEBOOKS)
    check_weights()
    check_brock_mirman()
    check_cdice()
    check_dsice()
    check_surrogates()
    check_figures()
    check_equation_numbers()
    print("All comparisons passed." if failures == 0 else f"{failures} comparisons failed.")
    raise SystemExit(failures > 0)
