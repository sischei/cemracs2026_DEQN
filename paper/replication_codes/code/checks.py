"""Verification suite for the CEMRACS 2026 article (run after the steps bm, cdice, stoch, validate, and uq of the README).

Every check either verifies an identity used in the text or compares a computed result with an
independent benchmark, and the tolerances are the claims made in the text. The checks write
results/checks.json with "status": "passed" if all hold.

  1. Brock-Mirman: closed-form saving rate, Euler errors on and off the simulated path.
  2. Gauss-Hermite quadrature is exact for polynomials of degree 2Q-1.
  3. Carbon cycle: mass conservation (P^T 1 = 1), preindustrial fixed point, bubble direction.
  4. Garcia-Zangwill: complementarity holds exactly for every network output.
  5. The Newton benchmark for CDICE reproduces Folini et al. (2025), Figs. 13-14.
  6. Parameterized deterministic DEQN vs Newton benchmarks at 20 parameter values.
  7. Residual statistics of both CDICE networks on test paths; gap between the abatement cost and the SCC where the
     bound on abatement is slack, and violations where it binds.
  8. Stochastic network vs fixed-parameter networks (pointwise validation).
  9. GP: closed-form leave-one-out errors equal refitting without each point; surrogate accuracy.
 10. Sobol indices from the GP agree with direct simulation; Shapley effects add up to one.
 11. Units: the marginal cost of full abatement equals the backstop price (CDICE and DSICE).
 12. Worked example of Section 4.4: one more ton in 2020, and the bound on abatement in 2150.
 13. Test seeds differ from every training and validation seed.
 14. Validation ladder: correct networks pass, the stalled run and the planted wrong solution fail.
 15. DSICE: the SCC of the network against the forward check.
 16. Length of the training paths (Section 4.2): paths of 300 and of 1,500 steps against the Newton benchmark.
"""
from __future__ import annotations

import csv
import json
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from cdice_core import (BASE_PARAMS, M_EQ, MASS_RATIO, OUT, P_CARBON, TEST_SEEDS, THETA2, Planner,
                        forward_pulse_decomposition, trends)
from dsice_benchmark import TH2, trends as dsice_trends
from gp_surrogate import Matern52GP

LOG: dict[str, object] = {}


def rows(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def at_most(key: str, value: float, bound: float) -> None:
    value = float(value)
    LOG[key] = {"value": value, "bound": bound}
    if not np.isfinite(value) or value > bound:
        raise AssertionError(f"check '{key}' failed: {value:.3e} > {bound:.3e}")


def check_brock_mirman() -> None:
    meta = json.loads((OUT / "bm_meta.json").read_text())
    summ = {r["run"]: r for r in rows("bm_summary.csv")}
    at_most("bm_saving_rate_error", max(float(r["saving_on_max_abs"]) for r in summ.values()), 1e-4)
    at_most("bm_loss_last", meta["loss_last"], 1e-11)
    # the states are resampled with the weights of the last accepted LM step
    at_most("bm_lm_refresh_gap", meta["lm_refresh_gap"], 0.0)
    at_most("bm_box_euler_off_max", float(summ["box"]["euler_off_max"]), 1e-5)
    at_most("bm_mixed_euler_off_max", float(summ["mixed"]["euler_off_max"]), 1e-5)
    # the text claims that path-only training is accurate on the path but not off it
    at_most("bm_path_euler_on_median", float(summ["path"]["euler_on_median"]), 1e-6)
    if float(summ["path"]["euler_off_max"]) < 1e-3:
        raise AssertionError("path-only training should fail off the ergodic set")
    LOG["bm_path_euler_off_max"] = float(summ["path"]["euler_off_max"])


def check_quadrature() -> None:
    for q in (5, 11):
        x, w = np.polynomial.hermite_e.hermegauss(q)
        w = w / w.sum()
        for deg in range(2 * q):
            exact = 0.0 if deg % 2 else float(np.prod(np.arange(deg - 1, 0, -2)) if deg else 1.0)
            if abs(w @ x ** deg - exact) > 1e-12 * (w @ np.abs(x) ** deg + 1.0):
                raise AssertionError(f"Gauss-Hermite with {q} nodes not exact for degree {deg}")
    LOG["gauss_hermite_exactness"] = "passed"


def check_carbon_cycle() -> None:
    at_most("carbon_mass_conservation", np.abs(P_CARBON.sum(axis=0) - 1.0).max(), 1e-12)
    at_most("carbon_fixed_point", np.abs(P_CARBON @ M_EQ - M_EQ).max(), 1e-12)
    # a constant present-value price for carbon solves the homogeneous costate recursion
    at_most("carbon_bubble_direction", np.abs(P_CARBON.T @ np.ones(3) - 1.0).max(), 1e-12)


def check_garcia_zangwill() -> None:
    z = np.random.default_rng(0).normal(0.0, 2.0, 100_000)
    one_minus_mu = np.clip(z, 0.0, 1.0)
    lam = np.maximum(-z, 0.0)
    mu = 1.0 - one_minus_mu
    if mu.min() < 0.0 or mu.max() > 1.0 or lam.min() < 0.0:
        raise AssertionError("Garcia-Zangwill bounds violated")
    at_most("gz_complementarity", np.abs(one_minus_mu * lam).max(), 0.0)


def check_exact_cdice() -> None:
    path = {int(r["year"]): r for r in rows("cdice_det_paths.csv")}
    scc = {y: float(path[y]["scc_exact"]) for y in (2015, 2025, 2035, 2045, 2055, 2064)}
    paper = {2015: 25.0, 2025: 33.0, 2035: 44.0, 2045: 58.0, 2055: 74.0, 2064: 91.0}
    at_most("cdice_scc_vs_paper_rel", max(abs(scc[y] / paper[y] - 1.0) for y in paper), 0.05)
    at_most("cdice_mu2015_vs_paper", abs(float(path[2015]["mu_exact"]) - 0.14), 0.01)
    full = min(y for y, r in path.items() if float(r["mu_exact"]) > 0.9999)
    at_most("cdice_full_abatement_year_vs_paper", abs(full - 2130), 3)
    at_most("cdice_T2150_vs_paper", abs(float(path[2150]["T_exact"]) - 3.1), 0.05)


def check_det_deqn() -> None:
    det = rows("cdice_det_vs_exact.csv")
    if len(det) != 20:
        raise AssertionError("expected 20 test points")
    err = [float(r["max_err_2015_2150"]) for r in det]
    at_most("det_scc_max_rel_error", max(err), 0.01)
    at_most("det_scc_median_rel_error", float(np.median(err)), 0.005)
    at_most("det_mu_max_abs_error", max(float(r["mu_err_max"]) for r in det), 0.01)
    at_most("det_T_max_abs_error", max(float(r["T_err_max"]) for r in det), 0.01)


def check_residuals() -> None:
    stats = rows("cdice_error_stats.csv")
    for model in ("det", "stoch"):
        sub = [r for r in stats if r["model"] == model]
        at_most(f"{model}_median_residual", max(float(r["median"]) for r in sub), 2e-4)
        at_most(f"{model}_max_q999_residual", max(float(r["q999"]) for r in sub), 1e-2)
    ab = json.loads((OUT / "cdice_abatement_stats.json").read_text())
    for model, gap, viol in (("det", 0.0115, 0.0125), ("stoch", 0.004, 0.0015)):
        at_most(f"{model}_interior_mac_scc_gap_max", ab[model]["interior_gap_max"], gap)
        at_most(f"{model}_violation_at_bound_max", ab[model]["violation_at_bound_max"], viol)


def check_pointwise() -> None:
    pw = rows("uq_pointwise.csv")
    err = [abs(float(r[f"err{y}"])) for r in pw for y in (2020, 2050, 2100)]
    at_most("stoch_vs_fixed_max_rel_error", max(err), 0.01)


def check_gp() -> None:
    design = rows("uq_design.csv")
    conv = rows("uq_convergence.csv")[-1]
    for y in (2020, 2050, 2100):
        at_most(f"gp_test_rel_{y}", float(conv[f"test_rel_{y}"]), 0.01)
    for r in rows("uq_test_new_shocks.csv"):
        at_most(f"gp_test_new_shocks_{r['qoi']}", float(r["gp_vs_new_shocks"]), 0.01)
    # closed-form leave-one-out errors equal refitting without each point (for given hyperparameters)
    u = np.array([[float(r["u_rho"]), float(r["u_psi2"])] for r in design])
    y = np.array([float(r["scc2020"]) for r in design])
    gp = Matern52GP(u, y).fit()
    direct = []
    for i in range(len(u)):
        keep = np.arange(len(u)) != i
        w = solve(gp.C[keep][:, keep], gp.y[keep], assume_a="pos")
        direct.append(gp.scale * (gp.y[i] - gp.C[i, keep] @ w))
    at_most("gp_loo_formula", np.abs(gp.loo_residuals() - np.array(direct)).max(), 1e-6 * np.abs(y).max())


def check_sobol() -> None:
    idx = rows("uq_indices.csv")
    for r in idx:
        sh = float(r["Sh_rho"]) + float(r["Sh_psi2"])
        at_most(f"shapley_sum_{r['qoi']}_{r['source']}", abs(sh - 1.0), 1e-10)
    for y in ("2020", "2050", "2100"):
        gp = next(r for r in idx if r["qoi"] == y and r["source"] == "gp")
        di = next(r for r in idx if r["qoi"] == y and r["source"] == "direct")
        at_most(f"sobol_gp_vs_direct_{y}",
                max(abs(float(gp[k]) - float(di[k])) for k in ("S_rho", "S_psi2", "S_interaction")), 0.001)


def check_units() -> None:
    """At full abatement the marginal cost per ton equals the price of the backstop technology, and the rounded values
    of Table 2 reproduce the coefficient of the abatement cost function."""
    d = trends(0)
    # output in 10^12 USD, carbon in 10^12 t: theta * theta_2 * Y / (sigma * Y) is in USD per ton of carbon
    at_most("cdice_full_abatement_cost_vs_550", abs(d["theta"] * THETA2 / d["sig"] * MASS_RATIO / 550.0 - 1.0), 1e-3)
    at_most("cdice_table_coefficient", abs(550.0 * 3.666 * 0.09556 / (1000.0 * 2.6) - float(d["theta"])), 1e-5)
    _, _, sig, th1, _, _ = dsice_trends(0)      # emissions intensity in GtC per 10^12 USD
    at_most("dsice_full_abatement_cost_vs_1170", abs(1000.0 * th1[0] * TH2 / sig[0] / 1170.0 - 1.0), 1e-12)


def check_worked_example() -> None:
    b = Planner(*BASE_PARAMS).solve()
    p = b.prices()
    pulse = forward_pulse_decomposition(b, t_pulse=5)
    at_most("pulse_2020_vs_scc", abs(pulse["total"] / p["flow"][5] - 1.0), 1e-9)
    at_most("pulse_2020_vs_abatement_cost", abs(p["mac"][5] / p["flow"][5] - 1.0), 1e-9)
    for key, value, printed in (("through2050", pulse["through2050"], 11.40), ("through2100", pulse["through2100"], 22.15),
                                ("total", pulse["total"], 29.21), ("scc2150", p["flow"][135], 410.0),
                                ("mac2150", p["mac"][135], 280.0)):
        at_most(f"worked_example_{key}", abs(value - printed), 0.5 if printed > 100 else 0.005)
    at_most("bound_binds_2150", abs(b.mu[135] - 1.0), 0.0)
    long = Planner(0.005, 0.008, H=3000).solve().prices()["flow"][:136]
    short = Planner(0.005, 0.008, H=2000).solve().prices()["flow"][:136]
    at_most("horizon_effect_corner", np.abs(long / short - 1.0).max(), 5e-5)
    # footnote on the horizon: share of the SCC due to damages before 2100, and the effect of a horizon of 300 years
    at_most("share_of_scc_before_2100", abs(pulse["through2100"] / pulse["total"] - 0.75), 0.01)
    for th, full, printed in ((BASE_PARAMS, p["flow"][5], -0.005), ((0.005, 0.008), short[5], -0.09)):
        cut = Planner(*th, H=300).solve().prices()["flow"][5] / full - 1.0
        at_most(f"horizon_300_years_rho_{th[0]}", abs(cut - printed), 0.1 * abs(printed))


def check_seeds() -> None:
    used = set()
    for f in OUT.glob("*.json"):
        meta = json.loads(f.read_text())
        if isinstance(meta, dict) and isinstance(meta.get("seed"), int):
            used |= {meta["seed"], meta["seed"] + 1}      # training and validation streams
    tests = list(TEST_SEEDS.values())
    if len(set(tests)) != len(tests) or used & set(tests):
        raise AssertionError("a test seed is also used for training, for validation, or for another test")
    LOG["seeds_used_in_training_and_validation"] = sorted(used)


def check_ladder() -> None:
    lad = {r["tag"]: r for r in rows("validation_ladder.csv")}
    years = (2020, 2050, 2100)
    pulse = lambda tag: max(abs(float(lad[tag][f"pulse_err{y}"])) for y in years)
    for tag in lad:
        bad = tag in ("vl_wide", "vl_plant")
        if bad:
            if pulse(tag) < 0.5 or float(lad[tag]["gain_best"]) <= 0.0:
                raise AssertionError(f"{tag} should fail the extra ton and the deviation test")
            continue
        at_most(f"ladder_extra_ton_{tag}", pulse(tag), 0.01)
        at_most(f"ladder_deviation_gain_{tag}", float(lad[tag]["gain_best"]), 0.0)
    if float(lad["vl_plant"]["res_q999_q11"]) > 5e-3 or float(lad["vl_wide"]["res_q999_q11"]) < 1e-2:
        raise AssertionError("residuals should accept the planted solution and reject the stalled run")
    s = json.loads((OUT / "validation_ladder.json").read_text())
    at_most("ladder_no_shock_vs_newton", max(abs(v) for v in s["step1_error_vs_newton"].values()), 0.002)
    at_most("ladder_repeats", s["step5_max_change_without_stalled_run"], 0.01)
    diag = json.loads((OUT / "validation_ladder_diagnostics.json").read_text())
    for tag, e in diag["implied_change_percent"].items():
        if tag not in ("vl_wide", "vl_plant"):
            at_most(f"ladder_implied_consumption_error_{tag}", abs(e["consumption"]), 0.01)
            at_most(f"ladder_implied_abatement_error_{tag}", abs(e["abatement"]), 0.14)
    at_most("stalled_median_residual_until_2100", max(diag["vl_wide"]["median_until_2100"]), 3e-4)
    uq = rows("pulse_check_uq.csv")
    at_most("extra_ton_parameter_points", max(abs(float(r[f"{n}_err{y}"])) for r in uq for n in ("fixed", "param")
                                              for y in years), 0.01)


def check_dsice_forward() -> None:
    """The DSICE network against the forward value of carbon at eleven states."""
    fwd = json.loads((OUT / "dsice_ez_tD3_forward_later.json").read_text())
    if len(fwd) != 11:
        raise AssertionError("expected the initial state and five quantiles in 2050 and 2100")
    at_most("dsice_forward_max_gap", max(abs(r["ratio_net_to_forward"] - 1.0) for r in fwd), 0.03)
    at_most("dsice_forward_max_rel_se", max(r["scc_forward_se"] / r["scc_forward"] for r in fwd), 0.004)


def check_path_length() -> None:
    """Section 4.2: networks trained on paths of 300 and of 1,500 steps against the Newton benchmark."""
    pl = {r["tag"]: r for r in rows("path_length.csv")}
    at_most("path_length_baseline_300_steps", float(pl["pl_base_300"]["max_err_2015_2150"]), 0.00035)
    # with low discounting, paths of 300 steps give an SCC that is too low, by 0.9% in 2020 and by 2.9% in 2150
    low = pl["pl_low_300"]
    at_most("path_length_low_300_steps_2020", abs(float(low["err2020"]) + 0.009), 0.0005)
    at_most("path_length_low_300_steps_2150", abs(float(low["err2150"]) + 0.029), 0.0005)
    at_most("path_length_low_1500_steps", float(pl["pl_low_1500"]["max_err_2015_2150"]), 0.003)


def main() -> None:
    t0 = perf_counter()
    for check in (check_brock_mirman, check_quadrature, check_carbon_cycle, check_garcia_zangwill,
                  check_exact_cdice, check_det_deqn, check_residuals, check_pointwise, check_gp, check_sobol,
                  check_units, check_worked_example, check_seeds, check_ladder,
                  check_dsice_forward, check_path_length):
        check()
        print(f"{check.__name__:24s} passed", flush=True)
    LOG["elapsed_seconds"] = perf_counter() - t0
    LOG["status"] = "passed"
    (OUT / "checks.json").write_text(json.dumps(LOG, indent=2) + "\n", encoding="utf-8")
    print(f"All checks passed in {LOG['elapsed_seconds']:.1f} s.")


if __name__ == "__main__":
    main()
