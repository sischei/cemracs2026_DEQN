"""Parameterized deep equilibrium net for annual CDICE with an AR(1) productivity shock.

State (10 inputs): x = (k, M^A, M^U, M^L, T^AT, T^OC, d, zeta, rho, psi_2)
  k       capital in efficiency units K / (A L)
  d       compactified clock d_t = 1 - exp(-xi t)
  zeta    log TFP shock, zeta' = rho_z zeta + sigma_z eps; with --unit-root a random walk
          (rho_z = 1), and capital is then measured in units of A exp(zeta/(1-alpha)) L, so that
          the shock acts as a random component of labor-augmenting growth
  rho     pure rate of time preference (pseudo-state)
  psi_2   damage coefficient (pseudo-state)

Network outputs (7): log-magnitudes of the six normalized costates
  (lambda, nu^A, nu^U, nu^L, eta^AT, eta^OC) and one Garcia-Zangwill variable z with
  1 - mu = min(max(z, 0), 1) and lambda^mu = max(-z, 0), the multiplier on mu <= 1
  measured relative to the SCC (so that z stays in [-1, 1]).
Consumption follows from c = lambda^(-psi), next-period capital from the resource
constraint (so the resource constraint holds exactly). The loss stacks six costate
recursions (relative errors, expectations by Gauss-Hermite quadrature) and the
abatement condition mu^(theta2-1) / s + lambda^mu - 1 = 0, where s = SCC / p_back.

sigma_z = 0 gives the deterministic model, which is compared with the exact solution.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cdice_core import (
    ALPHA,
    C1,
    C3,
    C4,
    C_TO_CO2_BACKSTOP,
    DELTA,
    ECS,
    F2X,
    MASS_RATIO,
    M_EQ,
    OUT,
    P_CARBON,
    PARAM_HI,
    PARAM_LO,
    PSI,
    THETA2,
    X0,
    save_csv,
)

torch.set_default_dtype(torch.float64)
TEN = torch.as_tensor
P_T = TEN(P_CARBON.copy())
H_AT = 1.0 - C1 * C3 - C1 * F2X / ECS
LN2 = float(np.log(2.0))


@dataclass
class Config:
    tag: str = "det"
    sigma_z: float = 0.0
    rho_z: float = 0.95
    unit_root: bool = False            # random-walk TFP (permanent shocks), rho_z = 1
    n_quad: int = 5
    fixed: list | None = None          # fixed (rho, psi2); None = parameterized over the box
    xi: float = 0.005                  # clock decay
    years: int = 1500                  # rollout length (clock reaches d = 1 - exp(-xi * years))
    width: int = 32
    n_paths: int = 64
    adam_steps: int = 8000
    lbfgs_steps: int = 0               # optional stage, off: the recipe is Adam -> Levenberg-Marquardt
    lm_steps: int = 600
    batch: int = 512
    lbfgs_batch: int = 4096
    lm_batch: int = 768
    seed: int = 2026
    threads: int = 2
    init: str | None = None            # warm start from results/deqn_{init}.pt (continuation)
    residual_from: str | None = None   # residual learning (18): frozen network a(x) of this tag plus a correction
    rho_weight: bool = False           # weight squared residuals by (1-exp(-rho))^-1, one at the baseline
    lo: list = field(default_factory=lambda: PARAM_LO.tolist())
    hi: list = field(default_factory=lambda: PARAM_HI.tolist())


# ---------------------------------------------------------------- exogenous trends
def exog(d: torch.Tensor, rho: torch.Tensor, xi: float) -> dict[str, torch.Tensor]:
    t = -torch.log1p(-d) / xi
    a = 0.010295 * torch.exp(0.0217 * (1.0 - torch.exp(-0.005 * t)) / 0.005)
    l = 11500.0 - 4097.0 * torch.exp(-0.0268 * t)
    ga = 0.0217 * torch.exp(-0.005 * t) * (1.0 - np.exp(-0.005)) / 0.005
    gl = torch.log((11500.0 - 4097.0 * torch.exp(-0.0268 * (t + 1.0))) / l)
    sig = 0.0000955592 * torch.exp(-0.0152 * (1.001 ** t - 1.0) / np.log(1.001))
    back = 550.0 * C_TO_CO2_BACKSTOP * torch.exp(-0.005 * t)
    return {
        "t": t,
        "al": a * l,
        "g": torch.exp(ga + gl),
        "beta": torch.exp(-rho + (1.0 - 1.0 / PSI) * ga + gl),
        "sig": sig,
        "theta": back * sig / THETA2,
        "back": back,
        "land": 0.00070922 * torch.exp(-0.023 * t),
        "fex": 0.5 + 0.5 * torch.clamp(t / 85.0, max=1.0),
    }


def with_tfp(e: dict[str, torch.Tensor], zeta: torch.Tensor, unit_root: bool) -> dict[str, torch.Tensor]:
    """Add the TFP level: a factor on output (AR(1) shock) or, for a random walk, part of the
    effective labor A exp(zeta/(1-alpha)) L that normalizes capital, output, and the costates."""
    e = dict(e)
    if unit_root:
        e["al"] = e["al"] * torch.exp(zeta / (1.0 - ALPHA))
        e["tfp"] = torch.ones_like(zeta)
    else:
        e["tfp"] = torch.exp(zeta)
    return e


# ---------------------------------------------------------------- network
class Net(nn.Module):
    SIGN = (1.0, -1.0, -1.0, -1.0, -1.0, -1.0)

    def __init__(self, width: int = 32, zeta_scale: float = 0.1, base: "Net | None" = None) -> None:
        super().__init__()
        self._base = [base] if base is not None else []   # a list keeps the frozen a(x) out of parameters()
        self.l1 = nn.Linear(10, width)
        self.l2 = nn.Linear(width, width)
        self.out = nn.Linear(width, 7)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.zero_()
        self.register_buffer("center", TEN([3.3, 1.0, 0.8, 1.6, 2.0, 1.5, 0.5, 0.0, 0.015, 0.005]))
        self.register_buffer("scale", TEN([1.0, 0.4, 0.3, 0.5, 1.2, 1.2, 0.5, zeta_scale, 0.01, 0.003]))
        self.register_buffer("mag", TEN([1.0, 1.3, 1.0, 0.15, 0.06, 0.30]).log())
        self.register_buffer("sign", TEN(self.SIGN))

    def layers(self, x: torch.Tensor):
        a = (x - self.center) / self.scale
        b = self.l1(a).tanh()
        c = self.l2(b).tanh()
        r = self.out(c)
        if self._base:
            # residual learning: raw outputs of the frozen network for the model without shocks, which never saw
            # the TFP level, are added before the output map; gradients still flow through its input x
            xb = torch.cat((x[:, :7], torch.zeros_like(x[:, 7:8]), x[:, 8:]), dim=1)
            r = r + self._base[0].layers(xb)[3]
        return a, b, c, r

    def heads(self, x: torch.Tensor, r: torch.Tensor):
        """Map raw outputs to signed costates q (6) and the Garcia-Zangwill variable z."""
        prior = -1.5 * torch.log((x[:, 8] + 0.01) / 0.025) + torch.log(x[:, 9] / 0.00236)
        off = torch.stack([-0.5 * torch.log(x[:, 0] / 3.0)] + [prior] * 5, dim=1)
        logq = r[:, :6] + off + self.mag
        return logq, self.sign * logq.exp(), 0.85 + r[:, 6]

    def forward(self, x: torch.Tensor):
        r = self.layers(x)[3]
        return self.heads(x, r)


def controls(x: torch.Tensor, q: torch.Tensor, z: torch.Tensor, e: dict[str, torch.Tensor]):
    k, ta, zeta, psi2 = x[:, 0], x[:, 4], x[:, 7], x[:, 9]
    one_m_mu = torch.clamp(z, 0.0, 1.0)
    mu = 1.0 - one_m_mu
    lam_mu = torch.relu(-z)
    y = e["tfp"] * k ** ALPHA
    net = 1.0 - psi2 * ta * ta - e["theta"] * mu ** THETA2
    cash = (1.0 - DELTA) * k + net * y
    c = torch.minimum(q[:, 0] ** (-PSI), 0.9 * cash)
    kp = (cash - c) / e["g"]
    return mu, lam_mu, y, net, c, kp


def transition(x: torch.Tensor, q: torch.Tensor, z: torch.Tensor, e: dict, xi: float, zeta_next: torch.Tensor,
               unit_root: bool = False):
    """Deterministic part of the law of motion; zeta_next supplies next period's shock."""
    mu, _, y, _, _, kp = controls(x, q, z, e)
    if unit_root:   # capital in units of next period's effective labor
        kp = kp * torch.exp(-(zeta_next - x[:, 7]) / (1.0 - ALPHA))
    m = x[:, 1:4] @ P_T.T
    ma = m[:, 0] + (1.0 - mu) * e["sig"] * e["al"] * y + e["land"]
    forc = F2X * torch.log2(x[:, 1] / M_EQ[0]) + e["fex"]
    ta = H_AT * x[:, 4] + C1 * C3 * x[:, 5] + C1 * forc
    to = C4 * x[:, 4] + (1.0 - C4) * x[:, 5]
    dn = 1.0 - np.exp(-xi) * (1.0 - x[:, 6])
    return torch.stack((kp, ma, m[:, 1], m[:, 2], ta, to, dn, zeta_next, x[:, 8], x[:, 9]), dim=1)


def envelopes(x: torch.Tensor, q: torch.Tensor, z: torch.Tensor, e: dict) -> torch.Tensor:
    """Date-t envelope terms (right-hand sides of the costate recursions before discounting)."""
    k, ma, ta, psi2 = x[:, 0], x[:, 1], x[:, 4], x[:, 9]
    mu, _, y, net, _, _ = controls(x, q, z, e)
    dq = ALPHA * y / k
    emi = (1.0 - mu) * e["sig"] * e["al"]
    lam, na, eat, eoc = q[:, 0], q[:, 1], q[:, 4], q[:, 5]
    ek = lam * (1.0 - DELTA + net * dq) + na * emi * dq
    em = q[:, 1:4] @ P_T
    ea = em[:, 0] + eat * C1 * F2X / (LN2 * ma)
    et = -lam * 2.0 * psi2 * ta * y + H_AT * eat + C4 * eoc
    eo = C1 * C3 * eat + (1.0 - C4) * eoc
    return torch.stack((ek, ea, em[:, 1], em[:, 2], et, eo), dim=1)


class Model:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        nodes, weights = np.polynomial.hermite.hermgauss(cfg.n_quad if cfg.sigma_z > 0 else 1)
        self.eps = TEN(np.sqrt(2.0) * nodes)
        self.w = TEN(weights / np.sqrt(np.pi))

    def set_quadrature(self, n: int) -> None:
        nodes, weights = np.polynomial.hermite.hermgauss(n)
        self.eps = TEN(np.sqrt(2.0) * nodes)
        self.w = TEN(weights / np.sqrt(np.pi))

    def weights(self, x: torch.Tensor) -> torch.Tensor:
        """Loss weight per state (Kritik): errors in the costate recursions accumulate over about
        1/(1-beta) periods, so parameter points with little discounting get more weight."""
        if not self.cfg.rho_weight:
            return torch.ones(len(x))
        return (1.0 - np.exp(-0.015)) / (1.0 - torch.exp(-x[:, 8]))

    def residuals(self, net: Net, x: torch.Tensor, cache: bool = False, weighted: bool = False):
        cfg = self.cfg
        n, nq = len(x), len(self.eps)
        e = with_tfp(exog(x[:, 6], x[:, 8], cfg.xi), x[:, 7], cfg.unit_root)
        a0, b0, c0, r0 = net.layers(x)
        _, q, z = net.heads(x, r0)
        zeta_next = (cfg.rho_z * x[:, 7:8] + cfg.sigma_z * self.eps[None, :]).reshape(-1)
        xn = transition(x.repeat_interleave(nq, 0), q.repeat_interleave(nq, 0),
                        z.repeat_interleave(nq, 0), {k: v.repeat_interleave(nq, 0) for k, v in e.items()},
                        cfg.xi, zeta_next, cfg.unit_root)
        en = with_tfp(exog(xn[:, 6], xn[:, 8], cfg.xi), xn[:, 7], cfg.unit_root)
        a1, b1, c1, r1 = net.layers(xn)
        _, qn, zn = net.heads(xn, r1)
        env = envelopes(xn, qn, zn, en).reshape(n, nq, 6)
        if cfg.unit_root:
            # the shock is a random component of growth: discount factors differ across nodes
            grow = torch.exp((zeta_next.reshape(n, nq) - x[:, 7:8]) / (1.0 - ALPHA))
            b = e["beta"][:, None] * grow ** (1.0 - 1.0 / PSI)
            disc = torch.cat(((b / (e["g"][:, None] * grow))[:, :, None], b[:, :, None].expand(n, nq, 5)), dim=2)
            costate = (env * disc * self.w[None, :, None]).sum(1) / q - 1.0
        else:
            expect = (env * self.w[None, :, None]).sum(1)
            disc = e["beta"][:, None] * torch.cat((1.0 / e["g"][:, None], torch.ones(n, 5)), dim=1)
            costate = disc * expect / q - 1.0
        mu, lam_mu = 1.0 - torch.clamp(z, 0.0, 1.0), torch.relu(-z)
        s = -q[:, 1] * e["al"] / (q[:, 0] * e["back"])
        gz = mu ** (THETA2 - 1.0) / s + lam_mu - 1.0   # MAC / SCC + multiplier - 1
        res = torch.cat((costate, gz[:, None]), dim=1)
        if weighted:
            res = res * self.weights(x).sqrt()[:, None]
        if cache:
            return res, (a0, b0, c0, r0), (a1, b1, c1, r1)
        return res

    # ------------------------------------------------------------ simulation
    @torch.no_grad()
    def simulate(self, net: Net, theta: np.ndarray, years: int, eps: np.ndarray | None = None,
                 x0: np.ndarray | None = None, zeta0: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Roll the network forward from 2015. theta: (n,2); eps: (n, years) shocks or None."""
        cfg = self.cfg
        theta = np.atleast_2d(theta)
        n = len(theta)
        x0 = np.tile(X0, (n, 1)) if x0 is None else x0
        z0 = np.zeros(n) if zeta0 is None else zeta0
        x = TEN(np.column_stack((x0, np.zeros(n), z0, theta)))
        keys = ("x", "mu", "scc", "c", "lam_mu", "z")
        out = {k: [] for k in keys}
        for t in range(years):
            e = with_tfp(exog(x[:, 6], x[:, 8], cfg.xi), x[:, 7], cfg.unit_root)
            _, q, z = net(x)
            mu, lam_mu, _, _, c, _ = controls(x, q, z, e)
            out["x"].append(x.clone())
            out["mu"].append(mu)
            out["lam_mu"].append(lam_mu)
            out["z"].append(z)
            out["c"].append(c * e["al"])
            out["scc"].append(-q[:, 1] / q[:, 0] * e["al"] * MASS_RATIO)
            shock = torch.zeros(n) if eps is None else TEN(eps[:, t])
            x = transition(x, q, z, e, cfg.xi, cfg.rho_z * x[:, 7] + cfg.sigma_z * shock, cfg.unit_root)
            x[:, 0] = torch.clamp(x[:, 0], min=0.3)
            x[:, 1] = torch.clamp(x[:, 1], min=0.3)
        return {k: torch.stack(v, 1).numpy() for k, v in out.items()}


# ---------------------------------------------------------------- training
def draw_theta(cfg: Config, rng: np.random.Generator, n: int) -> np.ndarray:
    if cfg.fixed is not None:
        return np.tile(cfg.fixed, (n, 1))
    lo, hi = np.array(cfg.lo), np.array(cfg.hi)
    u = rng.random((n, 2))
    u[: n // 8, 0] = rng.integers(0, 2, n // 8)   # extra weight on the faces of the box
    u[n // 8: n // 4, 1] = rng.integers(0, 2, n // 4 - n // 8)
    return lo + (hi - lo) * u


def sample_pool(model: Model, net: Net, rng: np.random.Generator) -> torch.Tensor:
    cfg = model.cfg
    n = cfg.n_paths
    theta = draw_theta(cfg, rng, n)
    x0 = np.tile(X0, (n, 1)) * (1.0 + rng.uniform(-1, 1, (n, 6)) * [0.08, 0.04, 0.03, 0.015, 0.12, 0.10])
    # spread of the initial shock and of the perturbations (ten years of shocks for a random walk)
    sd = cfg.sigma_z * np.sqrt(10.0) if cfg.unit_root else cfg.sigma_z / np.sqrt(1.0 - cfg.rho_z ** 2)
    zeta0 = rng.normal(0.0, sd, n) if cfg.sigma_z > 0 else np.zeros(n)
    eps = rng.normal(size=(n, cfg.years)) if cfg.sigma_z > 0 else None
    xs = TEN(model.simulate(net, theta, cfg.years, eps, x0, zeta0)["x"])  # (n, T, 10)
    pert = xs.clone()
    pert[:, :, :6] *= 1.0 + TEN(rng.uniform(-1, 1, (*xs.shape[:2], 6))) * TEN([0.06, 0.03, 0.02, 0.01, 0.06, 0.08])
    if cfg.sigma_z > 0:
        pert[:, :, 7] += TEN(rng.normal(0.0, sd, xs.shape[:2]))
    return torch.cat((xs, pert), 0)


def draw(pool: torch.Tensor, n: int, gen: torch.Generator, xi: float = 0.01) -> torch.Tensor:
    """Mixture over time: a third from the first century, a third uniform in the clock d,
    a third uniform in calendar time. The long tail pins down the costates (no bubbles)."""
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


def linearize(model: Model, net: Net, x: torch.Tensor):
    res, today, tomorrow = model.residuals(net, x, cache=True, weighted=True)
    nr = res.shape[1]
    g0, g1 = zip(*(torch.autograd.grad(res[:, i].sum(), [today[3], tomorrow[3]], retain_graph=True)
                   for i in range(nr)))
    j = jac_layer(net, today, torch.stack(g0, 1))
    nq = len(model.eps)
    j1 = jac_layer(net, tomorrow, torch.stack(g1, 1))
    j = j + j1.reshape(len(x), nq, nr, -1).sum(1)
    return res.detach().flatten(), j.flatten(0, 1)


@torch.no_grad()
def validation_rms(model: Model, net: Net, theta: np.ndarray, eps: np.ndarray | None, years: int = 300) -> float:
    """Root-mean-square residual on fresh on-policy paths (fixed parameters and shocks), years 0-299."""
    xs = TEN(model.simulate(net, theta, years, eps)["x"]).reshape(-1, 10)
    return float(model.residuals(net, xs).square().mean().sqrt())


def train(cfg: Config) -> tuple[Net, list[dict]]:
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = Model(cfg)
    base = load(cfg.residual_from)[0].requires_grad_(False) if cfg.residual_from else None
    net = Net(cfg.width, 0.3 if cfg.unit_root else 0.1, base)
    if base is not None:
        with torch.no_grad():   # the correction starts at zero, so training starts at a(x)
            net.out.weight.zero_()
            net.out.bias.zero_()
            net.l1.weight[:, 7] = 0.0
    elif cfg.init:
        net.load_state_dict(torch.load(OUT / f"deqn_{cfg.init}.pt", map_location="cpu", weights_only=True))
        if cfg.unit_root and json.loads((OUT / f"deqn_{cfg.init}.json").read_text())["sigma_z"] == 0.0:
            with torch.no_grad():   # warm start from the model without shocks: no dependence on the TFP level yet
                net.l1.weight[:, 7] = 0.0
                net.scale[7] = 0.3
    elif cfg.unit_root:
        # with a random walk, the one-period residuals pin the dependence on the TFP level only weakly,
        # so training keeps much of what the initialization implies: start from no dependence
        with torch.no_grad():
            net.l1.weight[:, 7] = 0.0
    params = list(net.parameters())
    log: list[dict] = []
    t0 = time.perf_counter()

    vrng = np.random.default_rng(cfg.seed + 1)
    v_theta = draw_theta(cfg, vrng, 16)
    v_eps = vrng.normal(size=(16, 300)) if cfg.sigma_z > 0 else None
    it = 0

    def record(phase: str, step: int, val: float, extra: float = 0.0, validate: bool = False) -> None:
        row = {"phase": phase, "iteration": it, "step": step, "loss": val, "damping": extra,
               "val_rms": validation_rms(model, net, v_theta, v_eps) if validate else float("nan"),
               "seconds": time.perf_counter() - t0}
        log.append(row)

    opt = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.adam_steps, eta_min=5e-5)
    pool = sample_pool(model, net, rng)
    for i in range(cfg.adam_steps):
        if i % 250 == 0 and i > 0:
            pool = sample_pool(model, net, rng)
        x = draw(pool, cfg.batch, gen, cfg.xi)
        opt.zero_grad()
        loss = model.residuals(net, x, weighted=True).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        it += 1
        if i % 20 == 0:
            record("adam", i, float(loss), validate=(i % 200 == 0))
        if i % 1000 == 0:
            print(f"[{cfg.tag}] adam {i:5d} loss {float(loss):.3e} ({time.perf_counter() - t0:.0f}s)", flush=True)

    if cfg.lbfgs_steps > 0:  # optional; the paper's recipe goes from Adam directly to LM
        pool = sample_pool(model, net, rng)
        x = draw(pool, cfg.lbfgs_batch, gen, cfg.xi)
        lbfgs = torch.optim.LBFGS(params, lr=1.0, max_iter=1, history_size=60,
                                  tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            val = model.residuals(net, x, weighted=True).square().mean()
            val.backward()
            return val

        for i in range(cfg.lbfgs_steps):
            val = float(lbfgs.step(closure))
            it += 1
            if i % 5 == 0 or i == cfg.lbfgs_steps - 1:
                record("lbfgs", i, val, validate=(i % 50 == 0 or i == cfg.lbfgs_steps - 1))
        print(f"[{cfg.tag}] lbfgs loss {val:.3e} ({time.perf_counter() - t0:.0f}s)", flush=True)

    damping = 1e-3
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
                step = torch.linalg.solve(gram + torch.diag(diag * damping), rhs)
                nn.utils.vector_to_parameters(before + step, params)
                v1 = float(model.residuals(net, x, weighted=True).square().mean())
                if np.isfinite(v1) and v1 < v0:
                    damping = max(1e-10, damping / 3.0)
                    break
                damping *= 4.0
                nn.utils.vector_to_parameters(before, params)
                v1 = v0
        it += 1
        record("lm", i, v1, damping, validate=(i % 20 == 0 or i == cfg.lm_steps - 1))
        if i % 40 == 0 or i == cfg.lm_steps - 1:
            print(f"[{cfg.tag}] lm {i:4d} loss {v1:.3e} damping {damping:.1e} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return net, log


def save(net: Net, cfg: Config, log: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    torch.save(net.state_dict(), OUT / f"deqn_{cfg.tag}.pt")
    (OUT / f"deqn_{cfg.tag}.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    save_csv(f"deqn_{cfg.tag}_training.csv", log)


def load(tag: str) -> tuple[Net, Model]:
    cfg = Config(**json.loads((OUT / f"deqn_{tag}.json").read_text()))
    base = load(cfg.residual_from)[0].requires_grad_(False) if cfg.residual_from else None
    net = Net(cfg.width, 0.3 if cfg.unit_root else 0.1, base)
    net.load_state_dict(torch.load(OUT / f"deqn_{tag}.pt", map_location="cpu", weights_only=True))
    return net.eval(), Model(cfg)


@torch.no_grad()
def residual_stats(model: Model, net: Net, theta: np.ndarray, years: int = 300, n_quad: int | None = None,
                   seed: int = 7) -> np.ndarray:
    """Absolute scaled residuals along simulated paths: array (n_paths, years, 7)."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(len(theta), years)) if model.cfg.sigma_z > 0 else None
    xs = TEN(model.simulate(net, theta, years, eps)["x"])
    if n_quad is not None and model.cfg.sigma_z > 0:
        model.set_quadrature(n_quad)
    res = model.residuals(net, xs.reshape(-1, 10)).abs().reshape(len(theta), years, 7)
    if model.cfg.sigma_z > 0:
        model.set_quadrature(model.cfg.n_quad)
    return res.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="det")
    ap.add_argument("--sigma-z", type=float, default=0.0)
    ap.add_argument("--fixed", type=float, nargs=2, default=None)
    ap.add_argument("--adam", type=int, default=None)
    ap.add_argument("--lm", type=int, default=None)
    ap.add_argument("--lbfgs", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--years", type=int, default=None)
    ap.add_argument("--xi", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--rho-weight", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--residual-from", default=None)
    ap.add_argument("--lm-batch", type=int, default=None)
    ap.add_argument("--paths", type=int, default=None)
    ap.add_argument("--unit-root", action="store_true", help="random-walk TFP (permanent shocks)")
    a = ap.parse_args()
    cfg = Config(tag=a.tag, sigma_z=a.sigma_z, fixed=list(a.fixed) if a.fixed else None)
    if a.unit_root:
        cfg.unit_root, cfg.rho_z = True, 1.0
    for name, val in (("adam_steps", a.adam), ("lm_steps", a.lm), ("lbfgs_steps", a.lbfgs), ("width", a.width), ("years", a.years),
                      ("xi", a.xi), ("seed", a.seed), ("threads", a.threads), ("rho_weight", a.rho_weight or None), ("init", a.init), ("residual_from", a.residual_from), ("lm_batch", a.lm_batch), ("n_paths", a.paths)):
        if val is not None:
            setattr(cfg, name, val)
    net, log = train(cfg)
    save(net, cfg, log)


if __name__ == "__main__":
    main()
