"""Deep equilibrium net for DSICE (Cai and Lontzek 2019) without tipping: Epstein-Zin preferences and
long-run TFP shocks.

State (9 inputs): x = (k, M^AT, M^UO, M^LO, T^AT, T^OC, d, lz, chi)
  k     capital per efficiency unit, K / (Z L), with Z = (zeta A)^(1/(1-alpha))
  M     carbon stocks in 1000 GtC; T temperatures in degrees C above preindustrial
  d     compactified clock d_t = 1 - exp(-xi t), t = years since 2005
  lz    log zeta, a random walk with persistent drift chi (Bansal-Yaron long-run risk):
        lz' = lz + chi + varrho eps_z,  chi' = r chi + varsigma eps_chi
Network outputs (8): consumption as a share of cash on hand (sigmoid); log magnitudes of the five
  end-of-period climate shadow values q (in units of date-t consumption, per Z L); the
  Garcia-Zangwill variable z with 1 - mu = min(max(z, 0), 1) and multiplier max(-z, 0); and
  log(v / c), the Epstein-Zin value relative to consumption, both per Z L.
Residuals (8): consumption Euler equation, five climate shadow-value recursions, abatement condition,
  and the Epstein-Zin recursion
      v^rho = (1 - beta) c^rho + beta n' R(g' v')^rho,  rho = 1 - 1/psi,  R(X) = E[X^(1-gamma)]^(1/(1-gamma)).
  Every expectation of a shadow value is taken with the stochastic discount factor
      m' = beta (g' c'/c)^(-1/psi) (g' v' / R(g' v'))^(1/psi - gamma),
  which reduces to the CRRA factor for gamma = 1/psi and drops the risk adjustment without shocks.
Expectations use a product Gauss-Hermite rule over (eps_z, eps_chi).
With --gamma-range lo hi, the risk-aversion coefficient gamma is a tenth input (a pseudo-state), drawn
for every simulated path from [lo, hi] and constant along it, so that one network covers all its values.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cdice_core import OUT, save_csv

torch.set_default_dtype(torch.float64)
TEN = torch.as_tensor

# ---------------------------------------------------------------- calibration (Cai and Lontzek 2019, app. A)
BETA, ALPHA, DELTA = 0.985, 0.3, 0.1
A0, A1, A2 = 0.0272, 0.0092, 0.001
L0, L_INF = 6514.0, 8600.0
PI2, TH2, SIG0 = 0.0028388, 2.8, 0.13418
P12, P23, P21, P32 = 0.019, 0.0054, 0.01, 0.00034
XI1, ETA, XI3 = 0.037, 3.8, 3.0
XI2 = XI1 * ETA / XI3
HA, HO = 0.010, 0.0048          # heat exchange: atmosphere row, ocean row of Phi_T
MSTAR = 596.4                   # GtC
K0, M0_GTC, T0 = 137.0, (808.9, 1255.0, 18365.0), (0.7307, 0.0068)
VARRHO, R_CHI, S_CHI = 0.035, 0.775, 0.008
PHI_M = TEN([[1 - P12, P21, 0.0], [P12, 1 - P21 - P23, P32], [0.0, P23, 1 - P32]])
LN2 = float(np.log(2.0))
Z0L0 = A0 ** (1 / (1 - ALPHA)) * L0
X0 = np.array([K0 / Z0L0, M0_GTC[0] / 1e3, M0_GTC[1] / 1e3, M0_GTC[2] / 1e3, T0[0], T0[1], 0.0, 0.0, 0.0])


@dataclass
class Config:
    tag: str = "ez"
    psi: float = 1.5
    gamma: float = 10.0
    shocks: bool = True
    n_quad: int = 3                    # Gauss-Hermite nodes per shock (product rule: n_quad^2 nodes)
    xi: float = 0.005
    years: int = 1200
    width: int = 32
    n_paths: int = 64
    adam_steps: int = 8000
    lm_steps: int = 600
    batch: int = 512
    lm_batch: int = 768
    seed: int = 2026
    threads: int = 4
    init: str | None = None
    gamma_range: list | None = None    # [lo, hi]: gamma as a pseudo-state
    gamma_start: float = 2.0           # risk-aversion homotopy: gamma rises from here to its target value
    ramp: float = 0.4                  # ... over this share of the Adam steps
    c_floor: float = 0.0               # consumption share of cash on hand in [c_floor, 1 - c_floor]
    lr: float = 2e-3                   # Adam learning rate (cosine decay)
    residual_from: str | None = None   # residual learning: frozen network a(x) of this tag plus a bounded correction
    res_bound: float = 1.0             # bound on the correction of every raw output (log or logit units)
    lm_min_damping: float = 1e-10      # floor on the Levenberg-Marquardt damping (a trust region)
    lz_input: bool = True              # False: the TFP level is not a network input (acts via emissions only)
    q_bound: float | None = None       # bound on log|q| around its deterministic magnitude (rules out bubbles)
    v_center: float | None = None      # bound log(V/c) within q_bound of this value: rules out a bubble in V
    k_ub: float | None = None          # penalty on capital above which the gross return is below one in
                                       # every state (Scheidegger and Surbek, eq. 40): (alpha/delta)^(1/(1-alpha))
    t_full: float = 163.0              # year (after 2005) of full abatement in the benchmark, for the z prior
    lz_shift: bool | None = None       # analytic GZ shift with the TFP level (default: when lz is not an input)
    tilt_share: float = 0.0            # share of training states from paths under the risk-adjusted measure
    tilt_years: int = 120              # length of those paths

    @property
    def n_in(self) -> int:
        return 10 if self.gamma_range else 9


# ---------------------------------------------------------------- exogenous trends
def exog(d: torch.Tensor, xi: float) -> dict[str, torch.Tensor]:
    t = -torch.log1p(-d) / xi

    def log_a(s):
        return np.log(A0) + A1 * (1.0 - torch.exp(-A2 * s)) / A2

    def lab(s):
        return L0 * torch.exp(-0.035 * s) + L_INF * (1.0 - torch.exp(-0.035 * s))

    sig = SIG0 * torch.exp(-0.0073 * (1.0 - torch.exp(-0.003 * t)) / 0.003)
    return {
        "t": t,
        "log_a": log_a(t),
        "dlog_a": log_a(t + 1.0) - log_a(t),
        "l": lab(t),
        "n": lab(t + 1.0) / lab(t),
        "sig": sig,
        "th1": 1.17 * sig * (1.0 + torch.exp(-0.005 * t)) / (2 * TH2),
        "land": 1.1e-3 * torch.exp(-0.01 * t),
        "fex": torch.where(t <= 100, -0.06 + 0.0036 * t, torch.full_like(t, 0.3)),
    }


# ---------------------------------------------------------------- network
def z_star(s: torch.Tensor) -> torch.Tensor:
    """Garcia-Zangwill variable that solves the abatement condition for a given benefit/cost ratio s:
    interior mu = s^(1/(theta2-1)) for s < 1, otherwise mu = 1 with multiplier 1 - 1/s."""
    s = s.clamp_min(1e-12)
    return torch.where(s < 1.0, 1.0 - s.clamp(max=1.0) ** (1.0 / (TH2 - 1.0)), -(1.0 - 1.0 / s.clamp_min(1.0)))


class Net(nn.Module):
    def __init__(self, width: int = 32, mag: list | None = None, xi: float = 0.005, n_in: int = 9,
                 t_full: float = 163.0, c_floor: float = 0.0, lz_input: bool = True,
                 q_bound: float | None = None, lz_shift: bool | None = None, v_center: float | None = None) -> None:
        super().__init__()
        self.xi, self.t_full, self.c_floor, self.lz_input, self.q_bound = xi, t_full, c_floor, lz_input, q_bound
        self.v_center = v_center
        self.lz_shift = (not lz_input) if lz_shift is None else lz_shift
        # without lz among the inputs, the TFP level acts only where the model puts it: through the
        # emission intensity, which shifts the Garcia-Zangwill variable analytically (see heads)
        mask = torch.ones(n_in)
        if not lz_input:
            mask[7] = 0.0
        self.register_buffer("mask", mask, persistent=False)
        self.l1 = nn.Linear(n_in, width)
        self.l2 = nn.Linear(width, width)
        self.out = nn.Linear(width, 8)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.zero_()
        self.register_buffer("center", TEN([3.5, 1.2, 1.5, 18.8, 2.0, 1.0, 0.5, 0.0, 0.0, 8.5][:n_in]))
        self.register_buffer("scale", TEN([1.0, 0.5, 0.3, 0.5, 1.2, 1.0, 0.5, 1.0, 0.013, 6.5][:n_in]))
        # c share logit, log |q| (MA, MU, ML, TAT, TOC), z offset, log(v/c)
        mag = mag or [np.log(0.21 / 0.79), np.log(2.4), np.log(1.0), np.log(0.1), np.log(0.3), np.log(0.3), 0.75, 3.0]
        self.register_buffer("mag", TEN(mag))

    def layers(self, x: torch.Tensor):
        a = (x - self.center) / self.scale * self.mask
        b = self.l1(a).tanh()
        c = self.l2(b).tanh()
        return a, b, c, self.out(c)

    def heads(self, x: torch.Tensor, r: torch.Tensor):
        o = r + self.mag
        # prior for the Garcia-Zangwill variable: abatement rising to its upper bound after t_full
        # years, as in the deterministic benchmark, then a multiplier of about half the SCC
        t = -torch.log1p(-x[:, 6]) / self.xi
        u = t / self.t_full
        z_prior = 0.75 * torch.relu(1.0 - u ** 1.5) - 0.6 * torch.clamp(u - 1.0, 0.0, 1.0)
        # homothetic preferences make every residual invariant to the level of consumption; the floor
        # rules out the spurious solution with consumption near zero and unbounded capital
        share = self.c_floor + (1.0 - 2.0 * self.c_floor) * torch.sigmoid(o[:, 0])
        if self.q_bound:
            # shadow values within a factor exp(q_bound) of their deterministic magnitude: a bubble, in which
            # the carbon shadow values grow without bound and abatement sits at its upper bound, is excluded
            q = -torch.exp(self.mag[1:6] + self.q_bound * torch.tanh(r[:, 1:6] / self.q_bound))
        else:
            q = -o[:, 1:6].exp()
        z = o[:, 6] - self.mag[6] + z_prior
        if self.lz_shift:
            # the emission intensity, and with it the abatement benefit s of the GZ residual, scales with
            # exp(lz / (1 - alpha)); move z by the change of the analytic solution z*(s) from lz = 0 to lz
            e = exog(x[:, 6], self.xi)
            s0 = -q[:, 0] * e["sig"] * torch.exp(e["log_a"] / (1.0 - ALPHA)) * e["l"] / 1e3 \
                * (1.0 + PI2 * x[:, 4] ** 2) / (e["th1"] * TH2)
            z = z + z_star(s0 * torch.exp(x[:, 7] / (1.0 - ALPHA))) - z_star(s0)
        if self.v_center is not None and self.q_bound:
            # log(V/c) within q_bound of the value without shocks: with a clock among the inputs, V/c can grow
            # along the paths without bound and still satisfy the one-period value recursion
            vc = self.v_center
            return share, q, z, vc + self.q_bound * torch.tanh((o[:, 7] - vc) / self.q_bound)
        return share, q, z, o[:, 7]

    def forward(self, x: torch.Tensor):
        return self.heads(x, self.layers(x)[3])


class ResidualNet(Net):
    """Residual learning: raw outputs a(x) of a frozen network plus a bounded correction,
    r(x) = r_a(x) + B tanh(N(x) / B). The correction starts at zero."""

    def __init__(self, base: Net, width: int, n_in: int, bound: float = 1.0, lz_input: bool = True,
                 q_bound: float | None = None) -> None:
        super().__init__(width, None, base.xi, n_in, base.t_full, base.c_floor, lz_input, q_bound)
        object.__setattr__(self, "_base", base.eval())       # not a submodule: not trained, not saved
        for prm in base.parameters():
            prm.requires_grad_(False)
        self.bound = bound
        with torch.no_grad():
            self.mag.copy_(base.mag)
            self.out.weight.zero_()

    def heads(self, x: torch.Tensor, r: torch.Tensor):
        with torch.no_grad():
            ra = self._base.layers(x[:, : self._base.l1.in_features])[3]
        return super().heads(x, ra + self.bound * torch.tanh(r / self.bound))


def clear_unseen_inputs(sd: dict, tag: str) -> dict:
    """A network trained without shocks never saw lz or chi vary, so its weights on them are leftovers of
    the random initialization. They set how the normalized policies change with the TFP level, a random
    walk: the one-period residuals pin this dependence only weakly, and training with shocks keeps what
    the initialization implies. Zeroing them starts from policies that do not depend on the shocks."""
    src = json.loads((OUT / f"dsice_{tag}.json").read_text())
    cols = [7, 8] if not src.get("shocks", True) else ([7] if src.get("lz_input") is False else [])
    if cols:
        sd = dict(sd)
        w = sd["l1.weight"].clone()
        w[:, cols] = 0.0
        sd["l1.weight"] = w
    return sd


def make_net(cfg: Config, mag: list | None = None) -> Net:
    if cfg.residual_from:
        base, _ = load(cfg.residual_from)
        base.load_state_dict(clear_unseen_inputs(base.state_dict(), cfg.residual_from))
        return ResidualNet(base, cfg.width, cfg.n_in, cfg.res_bound, cfg.lz_input, cfg.q_bound)
    return Net(cfg.width, mag, cfg.xi, cfg.n_in, cfg.t_full, cfg.c_floor, cfg.lz_input, cfg.q_bound, cfg.lz_shift,
               cfg.v_center)


def allocate(x: torch.Tensor, share, q, z, lvc, e: dict) -> dict[str, torch.Tensor]:
    """Allocations at the states x given the network heads."""
    k, ma, ta, lz = x[:, 0], x[:, 1], x[:, 4], x[:, 7]
    one_m_mu = torch.clamp(z, 0.0, 1.0)
    mu = 1.0 - one_m_mu
    om = 1.0 / (1.0 + PI2 * ta * ta)
    ka = k ** ALPHA
    netshare = 1.0 - e["th1"] * mu ** TH2
    cash = (1.0 - DELTA) * k + om * ka * netshare
    c = share * cash
    zl = torch.exp((lz + e["log_a"]) / (1.0 - ALPHA)) * e["l"]
    e_int = e["sig"] * zl / 1e3                               # 1000 GtC per unit of k^alpha
    emis = e_int * one_m_mu * ka + e["land"]
    # start-of-period shadow values (envelope conditions), per Z L and in date-t consumption units
    qa, qu, qlo, qt, qo = q.unbind(1)
    pk = (1.0 - DELTA) + ALPHA * ka / k * (om * netshare + qa * e_int * one_m_mu)
    pma = (1.0 - P12) * qa + P12 * qu + qt * XI1 * ETA / (LN2 * ma)
    pmu = P21 * qa + (1.0 - P21 - P23) * qu + P23 * qlo
    pml = P32 * qu + (1.0 - P32) * qlo
    pta = -2.0 * PI2 * ta * om * om * ka * netshare + (1.0 - HA - XI2) * qt + HO * qo
    pto = HA * qt + (1.0 - HO) * qo
    return {"mu": mu, "lam_mu": torch.relu(-z), "om": om, "c": c, "lc": torch.log(c), "lv": torch.log(c) + lvc,
            "kend": cash - c, "emis": emis, "e_int": e_int, "zl": zl, "pk": pk,
            "p": torch.stack((pma, pmu, pml, pta, pto), 1)}


def step(x: torch.Tensor, al: dict, e: dict, xi: float, eps_z: torch.Tensor, eps_c: torch.Tensor):
    """Next state and log growth factor g' = Z'/Z for given shocks."""
    lz, chi = x[:, 7], x[:, 8]
    lzn = lz + chi + VARRHO * eps_z
    chin = R_CHI * chi + S_CHI * eps_c
    lg = (lzn - lz + e["dlog_a"]) / (1.0 - ALPHA)
    kn = al["kend"] / (torch.exp(lg) * e["n"])
    m = x[:, 1:4] @ PHI_M.T
    man = m[:, 0] + al["emis"]
    forc = ETA * torch.log2(x[:, 1] * 1e3 / MSTAR) + e["fex"]
    tan = (1.0 - HA - XI2) * x[:, 4] + HA * x[:, 5] + XI1 * forc
    ton = HO * x[:, 4] + (1.0 - HO) * x[:, 5]
    dn = 1.0 - np.exp(-xi) * (1.0 - x[:, 6])
    return torch.cat((torch.stack((kn, man, m[:, 1], m[:, 2], tan, ton, dn, lzn, chin), 1), x[:, 9:]), 1), lg


class Model:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.blend = 1.0                   # homotopy weight on the target gamma (1 after training)
        self.set_quadrature(cfg.n_quad if cfg.shocks else 1)

    def set_quadrature(self, n: int) -> None:
        nodes, weights = np.polynomial.hermite.hermgauss(n)
        nodes, weights = np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)
        if not self.cfg.shocks:
            nodes, weights = np.zeros(1), np.ones(1)
        ez, ec = np.meshgrid(nodes, nodes, indexing="ij")
        self.eps = TEN(np.column_stack((ez.ravel(), ec.ravel())))
        self.w = TEN(np.outer(weights, weights).ravel())

    def residuals(self, net: Net, x: torch.Tensor, cache: bool = False, detail: bool = False):
        cfg = self.cfg
        psi = cfg.psi
        rho = 1.0 - 1.0 / psi
        n, nq = len(x), len(self.w)
        gam = (x[:, 9] if cfg.gamma_range else torch.full((n,), cfg.gamma))[:, None]
        gam = cfg.gamma_start + self.blend * (gam - cfg.gamma_start)
        e = exog(x[:, 6], cfg.xi)
        a0, b0, c0, r0 = net.layers(x)
        share, q, z, lvc = net.heads(x, r0)
        al = allocate(x, share, q, z, lvc, e)
        rep = lambda v: v.repeat_interleave(nq, 0)
        xn, lg = step(rep(x), {k: rep(v) for k, v in al.items()}, {k: rep(v) for k, v in e.items()}, cfg.xi,
                      self.eps[:, 0].repeat(n), self.eps[:, 1].repeat(n))
        en = exog(xn[:, 6], cfg.xi)
        a1, b1, c1, r1 = net.layers(xn)
        aln = allocate(xn, *net.heads(xn, r1), en)
        lg, lcn, lvn = lg.reshape(n, nq), aln["lc"].reshape(n, nq), aln["lv"].reshape(n, nq)
        logw = torch.log(self.w)[None, :]
        # certainty equivalent of g' v' and the stochastic discount factor
        lgv = lg + lvn
        log_r = torch.logsumexp(logw + (1.0 - gam) * lgv, dim=1) / (1.0 - gam[:, 0])
        log_m = np.log(BETA) - (lg + lcn - al["lc"][:, None]) / psi + (1.0 / psi - gam) * (lgv - log_r[:, None])
        mw = torch.exp(log_m + logw)                                          # m' times quadrature weight
        euler = (mw * aln["pk"].reshape(n, nq)).sum(1).clamp_min(1e-3) ** (-psi) - 1.0   # relative consumption error
        growth = torch.exp(lg) * e["n"][:, None]
        pn = aln["p"].reshape(n, nq, 5)
        climate = (mw[:, :, None] * growth[:, :, None] * pn).sum(1) / q - 1.0
        lv_target = torch.logaddexp(np.log(1.0 - BETA) + rho * al["lc"], torch.log(BETA * e["n"]) + rho * log_r) / rho
        value = torch.exp(lv_target - al["lv"]) - 1.0
        s = -q[:, 0] * al["e_int"] / (e["th1"] * TH2 * al["om"])         # benefit / cost of abatement at mu = 1
        gz = al["mu"] ** (TH2 - 1.0) / s + al["lam_mu"] - 1.0
        parts = [euler[:, None], climate, gz[:, None], value[:, None]]
        if cfg.k_ub:
            # next period's normalized capital without shocks; zero times tomorrow's outputs keeps the
            # graph of both evaluations, which the Levenberg-Marquardt Jacobian expects
            k_next = al["kend"] / (torch.exp((x[:, 8] + e["dlog_a"]) / (1.0 - ALPHA)) * e["n"])
            parts.append((torch.relu(k_next / cfg.k_ub - 1.0) + 0.0 * r1.sum(1).reshape(n, nq).sum(1))[:, None])
        res = torch.cat(parts, 1)
        if detail:
            return res, al, e
        if cache:
            return res, (a0, b0, c0, r0), (a1, b1, c1, r1)
        return res

    # ------------------------------------------------------------ simulation
    @torch.no_grad()
    def simulate_tilted(self, net: Net, years: int, x0: np.ndarray, gen: torch.Generator) -> torch.Tensor:
        """States along paths drawn under the risk-adjusted measure: from each state, the next one is the
        quadrature successor q with probability proportional to w_q D_q G_q. With gamma = 10 this measure,
        under which the shadow values are expectations, puts its weight on low-productivity states that
        paths under the physical measure rarely visit."""
        cfg = self.cfg
        psi = cfg.psi
        gam = cfg.gamma_start + self.blend * (cfg.gamma - cfg.gamma_start)
        n, nq = len(x0), len(self.w)
        logw = torch.log(self.w)[None, :]
        x = TEN(x0)
        out = []
        for _ in range(years):
            out.append(x.clone())
            e = exog(x[:, 6], cfg.xi)
            al = allocate(x, *net(x), e)
            rep = lambda v: v.repeat_interleave(nq, 0)
            xq, lg = step(rep(x), {k: rep(v) for k, v in al.items()}, {k: rep(v) for k, v in e.items()}, cfg.xi,
                          self.eps[:, 0].repeat(n), self.eps[:, 1].repeat(n))
            alq = allocate(xq, *net(xq), exog(xq[:, 6], cfg.xi))
            lg = lg.reshape(n, nq)
            lgv = lg + alq["lv"].reshape(n, nq)
            log_r = torch.logsumexp(logw + (1.0 - gam) * lgv, 1) / (1.0 - gam)
            log_d = (np.log(BETA) - (lg + alq["lc"].reshape(n, nq) - al["lc"][:, None]) / psi
                     + (1.0 / psi - gam) * (lgv - log_r[:, None]))
            log_p = logw + log_d + lg
            pick = torch.multinomial(torch.softmax(log_p, 1), 1, generator=gen)[:, 0]
            x = xq[torch.arange(n) * nq + pick]
            x[:, 0] = torch.clamp(x[:, 0], min=0.5, max=10.0)
            x[:, 1] = torch.clamp(x[:, 1], min=0.3, max=5.0)
            x[:, 4] = torch.clamp(x[:, 4], max=12.0)
        return torch.stack(out, 1)

    @torch.no_grad()
    def simulate(self, net: Net, years: int, eps: np.ndarray | None = None, x0: np.ndarray | None = None,
                 n: int = 1, keep: bool = True, gamma=None) -> dict[str, np.ndarray]:
        """Roll the network forward from 2005. eps: (n, years, 2) standard normal shocks or None;
        gamma: scalar or (n,) values of the pseudo-state (parameterized networks only)."""
        cfg = self.cfg
        if eps is not None:
            n = len(eps)
        if x0 is None:
            x0 = np.tile(X0, (n, 1))
            if cfg.gamma_range:
                x0 = np.column_stack((x0, np.broadcast_to(np.asarray(gamma, float), (n,))))
        x = TEN(x0)
        out = {k: [] for k in ("x", "scc", "mu", "c_y", "i_y")}
        for t in range(years):
            e = exog(x[:, 6], cfg.xi)
            al = allocate(x, *net(x), e)
            if keep:
                out["x"].append(x.clone())
            y = al["om"] * x[:, 0] ** ALPHA
            out["scc"].append(-al["zl"] * al["p"][:, 0] / al["pk"])          # USD per tC
            out["mu"].append(al["mu"])
            out["c_y"].append(al["c"] / y)
            out["i_y"].append((al["kend"] - (1.0 - DELTA) * x[:, 0]) / y)
            if eps is None:
                ez = ec = torch.zeros(n)
            else:
                ez, ec = TEN(eps[:, t, 0]), TEN(eps[:, t, 1])
            x, _ = step(x, al, e, cfg.xi, ez, ec)
            x[:, 0] = torch.clamp(x[:, 0], min=0.5, max=10.0)
            x[:, 1] = torch.clamp(x[:, 1], min=0.3, max=5.0)
            x[:, 4] = torch.clamp(x[:, 4], max=12.0)
        return {k: torch.stack(v, 1).numpy() for k, v in out.items() if v}


# ---------------------------------------------------------------- training
def draw_gamma(cfg: Config, rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniform draws on [lo, hi], an eighth of them on the bounds."""
    lo, hi = cfg.gamma_range
    u = rng.random(n)
    u[: n // 8] = rng.integers(0, 2, n // 8)
    return lo + (hi - lo) * u


def sample_pool(model: Model, net: Net, rng: np.random.Generator) -> torch.Tensor:
    cfg = model.cfg
    n = cfg.n_paths
    x0 = np.tile(X0, (n, 1))
    x0[:, :6] *= 1.0 + rng.uniform(-1, 1, (n, 6)) * [0.08, 0.04, 0.03, 0.015, 0.12, 0.10]
    if cfg.gamma_range:
        x0 = np.column_stack((x0, draw_gamma(cfg, rng, n)))
    if cfg.shocks:
        x0[:, 8] = rng.normal(0.0, S_CHI / np.sqrt(1 - R_CHI ** 2), n)
    eps = rng.normal(size=(n, cfg.years, 2)) if cfg.shocks else None
    xs = TEN(model.simulate(net, cfg.years, eps, x0, n)["x"])       # (n, T, n_in)
    pert = xs.clone()
    pert[:, :, :6] *= 1.0 + TEN(rng.uniform(-1, 1, (*xs.shape[:2], 6))) * TEN([0.06, 0.03, 0.02, 0.01, 0.06, 0.08])
    if cfg.shocks:
        pert[:, :, 7] += TEN(rng.normal(0.0, 0.1, xs.shape[:2]))
        pert[:, :, 8] += TEN(rng.normal(0.0, 0.01, xs.shape[:2]))
    pool = torch.cat((xs, pert), 0)
    if cfg.tilt_share > 0:
        # start from states on the physical paths in their first 300 years, so that the tilted paths cover the
        # risk-adjusted continuation of every date, not only of 2005
        gen = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        starts = xs[rng.integers(n, size=n), rng.integers(min(300, xs.shape[1]), size=n)].numpy()
        xt = model.simulate_tilted(net, cfg.tilt_years, starts, gen)
        pt = xt.clone()
        pt[:, :, :6] *= 1.0 + TEN(rng.uniform(-1, 1, (*xt.shape[:2], 6))) * TEN([0.06, 0.03, 0.02, 0.01, 0.06, 0.08])
        pt[:, :, 7] += TEN(rng.normal(0.0, 0.1, xt.shape[:2]))
        return pool, torch.cat((xt, pt), 0), cfg.tilt_share
    return pool


def draw(pool, n: int, gen: torch.Generator, xi: float = 0.01) -> torch.Tensor:
    """A third of the states from the first century, a third uniform in the clock, a third uniform in time;
    with a tilted pool, a share of the states drawn uniformly from the paths under the risk-adjusted measure."""
    if isinstance(pool, tuple):
        phys, tilt, share = pool
        nt = int(round(share * n))
        i = torch.randint(len(tilt), (nt,), generator=gen)
        t = torch.randint(tilt.shape[1], (nt,), generator=gen)
        return torch.cat((draw(phys, n - nt, gen, xi), tilt[i, t]), 0)
    T = pool.shape[1]
    i = torch.randint(len(pool), (n,), generator=gen)
    t = torch.randint(T, (n,), generator=gen)
    m = n // 3
    t[:m] %= 100
    u = torch.rand(m, generator=gen) * (1.0 - np.exp(-xi * (T - 1)))
    t[m:2 * m] = torch.clamp((-torch.log1p(-u) / xi).long(), max=T - 1)
    return pool[i, t]


@torch.no_grad()
def jac_layer(net: Net, layer, weight: torch.Tensor) -> torch.Tensor:
    a, b, c, _ = layer
    db2 = (weight @ net.out.weight) * (1.0 - c[:, None, :] ** 2)
    db1 = (db2 @ net.l2.weight) * (1.0 - b[:, None, :] ** 2)

    def outer(dv: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return (dv[:, :, :, None] * h[:, None, None, :]).flatten(2)

    return torch.cat((outer(db1, a), db1, outer(db2, b), db2, outer(weight, c), weight), dim=2)


def linearize(model: Model, net: Net, x: torch.Tensor, chunk: int = 256):
    """Residuals and their Jacobian with respect to the weights, in chunks of states to bound the memory."""
    if len(x) > chunk:
        parts = [linearize(model, net, xb, chunk) for xb in x.split(chunk)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    res, today, tomorrow = model.residuals(net, x, cache=True)
    nr = res.shape[1]
    g0, g1 = zip(*(torch.autograd.grad(res[:, i].sum(), [today[3], tomorrow[3]], retain_graph=True)
                   for i in range(nr)))
    j = jac_layer(net, today, torch.stack(g0, 1))
    nq = len(model.w)
    j1 = jac_layer(net, tomorrow, torch.stack(g1, 1))
    j = j + j1.reshape(len(x), nq, nr, -1).sum(1)
    return res.detach().flatten(), j.flatten(0, 1)


def warm_start(net: Net, tag: str) -> None:
    """Load a trained network; inputs it did not have (the gamma pseudo-state) get zero weights, so the
    warm-started network starts as the old one for every value of the new input. A narrower network is
    embedded in a wider one: the new hidden units keep their random weights, but the weights from them to the
    old units and to the outputs are zero, so the wider network starts as the old one and all weights train."""
    old = clear_unseen_inputs(torch.load(OUT / f"dsice_{tag}.pt", map_location="cpu", weights_only=True), tag)
    new = net.state_dict()
    for k, v in old.items():
        if k in ("center", "scale") and v.shape != new[k].shape:
            new[k][: len(v)] = v
        elif v.shape != new[k].shape and v.dim() == 2:
            w = new[k].clone()
            w[: v.shape[0], : v.shape[1]] = v
            w[: v.shape[0], v.shape[1]:] = 0.0
            new[k] = w
        elif v.shape != new[k].shape and v.dim() == 1:
            new[k][: len(v)] = v
        else:
            new[k] = v
    net.load_state_dict(new)


@torch.no_grad()
def path_diag(model: Model, net: Net, pool: torch.Tensor) -> str:
    """Guard against the over-accumulating solution: investment rate in 2005 without shocks, mean
    capital in the training pool, and the share of pool states at the capital clamp."""
    g = None if not model.cfg.gamma_range else 0.5 * sum(model.cfg.gamma_range)
    sim = model.simulate(net, 2, gamma=g)
    k = (pool[0] if isinstance(pool, tuple) else pool)[..., 0]
    k_ub = model.cfg.k_ub or (ALPHA / DELTA) ** (1.0 / (1.0 - ALPHA))
    return (f"I/Y0 {float(sim['i_y'][0, 0]):.3f} k_pool {float(k.mean()):.2f} "
            f"above_kub {float((k > k_ub).float().mean()):.3f} at_clamp {float((k > 9.9).float().mean()):.3f}")


@torch.no_grad()
def validation_rms(model: Model, net: Net, eps: np.ndarray | None, years: int = 300, gamma=None) -> float:
    xs = TEN(model.simulate(net, years, eps, n=16, gamma=gamma)["x"])
    xs = xs.reshape(-1, xs.shape[-1])
    if model.cfg.tilt_share > 0:
        # the same number of states from fixed paths under the risk-adjusted measure
        xt = model.simulate_tilted(net, model.cfg.tilt_years, np.tile(X0, (24, 1)), torch.Generator().manual_seed(5))
        xs = torch.cat((xs, xt.reshape(-1, xt.shape[-1])), 0)
    return float(model.residuals(net, xs).square().mean().sqrt())


def train(cfg: Config, mag: list | None = None) -> tuple[Net, list[dict]]:
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = Model(cfg)
    net = make_net(cfg, mag)
    if cfg.init:
        warm_start(net, cfg.init)
    params = [prm for prm in net.parameters() if prm.requires_grad]
    log: list[dict] = []
    t0 = time.perf_counter()
    vrng = np.random.default_rng(cfg.seed + 1)
    v_eps = vrng.normal(size=(16, 300, 2)) if cfg.shocks else None
    v_gamma = draw_gamma(cfg, vrng, 16) if cfg.gamma_range else None
    it = 0

    def record(phase: str, stp: int, val: float, extra: float = 0.0, validate: bool = False) -> None:
        log.append({"phase": phase, "iteration": it, "step": stp, "loss": val, "damping": extra,
                    "val_rms": validation_rms(model, net, v_eps, gamma=v_gamma) if validate else float("nan"),
                    "seconds": time.perf_counter() - t0})

    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(cfg.adam_steps, 1), eta_min=5e-5)
    pool = sample_pool(model, net, rng)
    n_ramp = int(cfg.ramp * cfg.adam_steps)
    for i in range(cfg.adam_steps):
        model.blend = min(1.0, i / n_ramp) if n_ramp > 0 else 1.0
        if i % 250 == 0 and i > 0:
            pool = sample_pool(model, net, rng)
        x = draw(pool, cfg.batch, gen, cfg.xi)
        opt.zero_grad()
        loss = model.residuals(net, x).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        it += 1
        if i % 20 == 0:
            record("adam", i, float(loss), validate=(i % 200 == 0))
        if i % 1000 == 0:
            print(f"[{cfg.tag}] adam {i:5d} loss {float(loss):.3e} blend {model.blend:.2f} "
                  f"{path_diag(model, net, pool)} ({time.perf_counter() - t0:.0f}s)", flush=True)

    model.blend = 1.0
    OUT.mkdir(exist_ok=True)
    torch.save(net.state_dict(), OUT / f"dsice_{cfg.tag}_adam.pt")     # checkpoint before the second-order phase
    damping = 1e-3
    # Levenberg-Marquardt need not decrease the loss on fresh states: every step solves on a new batch and a
    # sequence of steps can walk along a nearly flat direction (into over-accumulation, or a corner solution).
    # Validate on fixed fresh paths every 20 steps and keep the best iterate.
    best_val = validation_rms(model, net, v_eps, gamma=v_gamma) if cfg.lm_steps else float("inf")
    best_state, best_step = {k: v.clone() for k, v in net.state_dict().items()}, -1
    for i in range(cfg.lm_steps):
        if i % 20 == 0:
            pool = sample_pool(model, net, rng)
        if i % 2 == 0:
            x = draw(pool, cfg.lm_batch, gen, cfg.xi)
        r, J = linearize(model, net, x)
        with torch.no_grad():
            gram = J.T @ J / len(r)
            rhs = -(J.T @ r) / len(r)
            diag = gram.diag().clamp_min(1e-10)
            before = nn.utils.parameters_to_vector(params)
            v0 = float(r.square().mean())
            v1 = v0
            for _ in range(14):
                stp = torch.linalg.solve(gram + torch.diag(diag * damping), rhs)
                nn.utils.vector_to_parameters(before + stp, params)
                v1 = float(model.residuals(net, x).square().mean())
                if np.isfinite(v1) and v1 < v0:
                    damping = max(cfg.lm_min_damping, damping / 3.0)
                    break
                damping = min(4.0 * damping, 1e8)
                nn.utils.vector_to_parameters(before, params)
                v1 = v0
        it += 1
        validate = i % 20 == 0 or i == cfg.lm_steps - 1
        record("lm", i, v1, damping, validate=validate)
        val = log[-1]["val_rms"]
        if np.isfinite(val) and val < best_val:
            best_val, best_step = val, i
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif validate and not val < 10.0 * best_val:
            # a step that fits its batch has left the solution elsewhere: return to the best iterate
            net.load_state_dict(best_state)
            damping = 1.0
        if i % 40 == 0 or i == cfg.lm_steps - 1:
            print(f"[{cfg.tag}] lm {i:4d} loss {v1:.3e} damping {damping:.1e} {path_diag(model, net, pool)} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    if cfg.lm_steps:
        net.load_state_dict(best_state)
        print(f"[{cfg.tag}] kept the LM iterate with the smallest validation residual: step {best_step}, "
              f"rms {best_val:.3e}", flush=True)
    return net, log


def save(net: Net, cfg: Config, log: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    torch.save(net.state_dict(), OUT / f"dsice_{cfg.tag}.pt")
    (OUT / f"dsice_{cfg.tag}.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    save_csv(f"dsice_{cfg.tag}_training.csv", log)


def load(tag: str) -> tuple[Net, Model]:
    cfg = Config(**json.loads((OUT / f"dsice_{tag}.json").read_text()))
    net = make_net(cfg)
    net.load_state_dict(torch.load(OUT / f"dsice_{tag}.pt", map_location="cpu", weights_only=True))
    return net.eval(), Model(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ez")
    ap.add_argument("--psi", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--no-shocks", action="store_true")
    for name in ("adam", "lm", "width", "years", "seed", "threads", "paths", "n-quad", "lm-batch", "batch"):
        ap.add_argument(f"--{name}", type=int, default=None)
    ap.add_argument("--xi", type=float, default=None)
    ap.add_argument("--init", default=None)
    ap.add_argument("--mag-from", default=None, help="benchmark CSV to set the output magnitudes")
    ap.add_argument("--gamma-range", type=float, nargs=2, default=None)
    ap.add_argument("--c-floor", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--residual-from", default=None)
    ap.add_argument("--res-bound", type=float, default=None)
    ap.add_argument("--lm-min-damping", type=float, default=None)
    ap.add_argument("--k-ub", action="store_true", help="penalty above (alpha/delta)^(1/(1-alpha))")
    ap.add_argument("--k-ub-factor", type=float, default=1.0, help="penalty above this multiple of that level")
    ap.add_argument("--no-lz-input", action="store_true", help="TFP level acts through emissions only")
    ap.add_argument("--q-bound", type=float, default=None, help="bound on log|q| around its magnitude")
    ap.add_argument("--lz-shift", action="store_true", help="analytic GZ shift with the TFP level also with lz as input")
    ap.add_argument("--v-center", type=float, default=None, help="bound log(V/c) within q-bound of this value")
    ap.add_argument("--tilt-share", type=float, default=None, help="share of states under the risk-adjusted measure")
    ap.add_argument("--tilt-years", type=int, default=None)
    ap.add_argument("--ramp", type=float, default=None, help="share of Adam steps over which gamma rises")
    a = ap.parse_args()
    cfg = Config(tag=a.tag, shocks=not a.no_shocks, lz_input=not a.no_lz_input, q_bound=a.q_bound,
                 lz_shift=True if a.lz_shift else None, v_center=a.v_center)
    for name, val in (("psi", a.psi), ("gamma", a.gamma), ("adam_steps", a.adam), ("lm_steps", a.lm),
                      ("width", a.width), ("years", a.years), ("seed", a.seed), ("threads", a.threads),
                      ("n_paths", a.paths), ("n_quad", a.n_quad), ("lm_batch", a.lm_batch), ("batch", a.batch),
                      ("xi", a.xi), ("init", a.init), ("gamma_range", list(a.gamma_range) if a.gamma_range else None),
                      ("c_floor", a.c_floor), ("lr", a.lr), ("residual_from", a.residual_from), ("res_bound", a.res_bound), ("lm_min_damping", a.lm_min_damping), ("tilt_share", a.tilt_share), ("tilt_years", a.tilt_years), ("ramp", a.ramp), ("k_ub", a.k_ub_factor * (ALPHA / DELTA) ** (1.0 / (1.0 - ALPHA)) if a.k_ub else None)):
        if val is not None:
            setattr(cfg, name, val)
    mag = None
    if a.mag_from:
        import csv
        rows = list(csv.DictReader(open(OUT / a.mag_from)))
        r = rows[0]
        u = (float(r["c_share"]) - cfg.c_floor) / (1.0 - 2.0 * cfg.c_floor)
        mag = [float(np.log(u / (1.0 - u)))]
        mag += [float(np.log(abs(float(r[k])))) for k in ("qMA", "qMU", "qML", "qTAT", "qTOC")]
        # log(v/c) at the start: large for psi > 1 (growth raises the value), near zero for psi < 1
        mag += [1.0 - float(r["mu"]), 3.0 if cfg.psi > 1 else 0.1]
        cfg.t_full = float(next(int(x["t"]) for x in rows if float(x["mu"]) > 0.999))
    net, log = train(cfg, mag)
    save(net, cfg, log)


if __name__ == "__main__":
    main()
