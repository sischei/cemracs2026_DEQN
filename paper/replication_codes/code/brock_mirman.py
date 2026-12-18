"""Brock-Mirman (1972) stochastic growth model solved with a deep equilibrium net (Section 3.3, Figure 6).

The network maps (ln K, ln z) into the saving rate through a sigmoid, so every candidate
policy is feasible. The loss is the squared relative Euler error with a five-node
Gauss-Hermite rule for the expectation. Training runs Adam for an initial guess and
then Levenberg-Marquardt (the same two stages as the CDICE solver). Two runs are compared:
training on simulated states only, and training on simulated states plus states drawn
from a wider box. Utility is logarithmic and depreciation is full, so that the closed-form
solution saves the constant fraction alpha * beta of output. Three sampling schemes are
compared: states drawn uniformly from a box, states on simulated paths, and both mixed.

All three networks are tested on the same draws, which no training run uses: 256 paths of 200
periods, of which the first 50 are dropped, and 20,000 states drawn uniformly from the box.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap

from cdice_core import OUT, save_csv

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

ALPHA, BETA, RHO_Z, SIG_Z = 0.36, 0.99, 0.90, 0.04
S_STAR = ALPHA * BETA
SD_LNZ = SIG_Z / np.sqrt(1.0 - RHO_Z ** 2)
LNK_STAR = np.log(S_STAR) / (1.0 - ALPHA)
WIDTH = 32
ADAM_STEPS = 3000
LBFGS_STEPS = 0     # optional stage, off: the recipe is Adam -> Levenberg-Marquardt
LM_STEPS = 150
BOX_LNK = (LNK_STAR - 1.2, LNK_STAR + 1.2)   # K from about 0.06 to 0.66
BOX_LNZ = (-4.0 * SD_LNZ, 4.0 * SD_LNZ)


class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))

    def forward(self, lnk: torch.Tensor, lnz: torch.Tensor) -> torch.Tensor:
        a = torch.stack(((lnk - LNK_STAR) / 0.5, lnz / (2.0 * SD_LNZ)), dim=-1)
        return torch.sigmoid(self.f(a).squeeze(-1))


def euler_error(net: Policy, lnk: torch.Tensor, lnz: torch.Tensor, order: int = 5) -> torch.Tensor:
    """Relative Euler error e = (beta E[alpha z' K'^(alpha-1) / C'])^(-1) / C - 1."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    nodes, weights = torch.as_tensor(np.sqrt(2.0) * nodes), torch.as_tensor(weights / np.sqrt(np.pi))
    s = net(lnk, lnz)
    y = torch.exp(lnz + ALPHA * lnk)
    c = (1.0 - s) * y
    lnkp = torch.log(s * y)
    lnzp = RHO_Z * lnz[:, None] + SIG_Z * nodes[None, :]
    lnkp_e = lnkp[:, None].expand_as(lnzp)
    sp = net(lnkp_e.reshape(-1), lnzp.reshape(-1)).reshape(lnzp.shape)
    yp = torch.exp(lnzp + ALPHA * lnkp_e)
    integrand = ALPHA * yp / torch.exp(lnkp_e) / ((1.0 - sp) * yp)
    return 1.0 / (BETA * c * (integrand @ weights)) - 1.0


@torch.no_grad()
def simulate(net: Policy, n_paths: int, horizon: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    lnk = LNK_STAR + 0.25 * (2.0 * torch.rand(n_paths, generator=gen) - 1.0)
    lnz = SD_LNZ * torch.randn(n_paths, generator=gen)
    ks, zs = [], []
    for _ in range(horizon):
        ks.append(lnk)
        zs.append(lnz)
        lnk = torch.log(net(lnk, lnz)) + lnz + ALPHA * lnk
        lnz = RHO_Z * lnz + SIG_Z * torch.randn(n_paths, generator=gen)
    return torch.cat(ks), torch.cat(zs)


def box(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    u = torch.rand(n, 2, generator=gen)
    return BOX_LNK[0] + (BOX_LNK[1] - BOX_LNK[0]) * u[:, 0], BOX_LNZ[0] + (BOX_LNZ[1] - BOX_LNZ[0]) * u[:, 1]


RUNS = ("box", "path", "mixed")


def train(scheme: str, seed: int = 7) -> tuple[Policy, list[dict], float]:
    """Trained network, training log, and the largest difference between the weights that simulate the training
    states of a Levenberg-Marquardt step and the accepted weights at that step (zero by construction)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = Policy()
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADAM_STEPS, eta_min=1e-4)
    log: list[dict] = []

    def sample(n: int):
        if scheme == "box":
            return box(64 * 40, gen)
        lnk, lnz = simulate(net, 64, 40, gen)
        if scheme == "mixed":
            bk, bz = box(len(lnk) // 2, gen)
            lnk, lnz = torch.cat((lnk, bk)), torch.cat((lnz, bz))
        return lnk, lnz

    data = sample(0)
    for step in range(ADAM_STEPS):
        if step % 50 == 0:
            data = sample(step)
        idx = torch.randint(len(data[0]), (256,), generator=gen)
        opt.zero_grad()
        loss = euler_error(net, data[0][idx], data[1][idx]).square().mean()
        loss.backward()
        opt.step()
        sched.step()
        log.append({"run": scheme, "step": step, "phase": "adam", "loss": float(loss)})

    data = sample(ADAM_STEPS)
    lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=1, history_size=50,
                              tolerance_grad=1e-14, tolerance_change=1e-18, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        val = euler_error(net, *data).square().mean()
        val.backward()
        return val

    for i in range(LBFGS_STEPS):
        val = lbfgs.step(closure)
        log.append({"run": scheme, "step": ADAM_STEPS + i, "phase": "lbfgs", "loss": float(val)})

    # Levenberg-Marquardt: Gauss-Newton steps with Marquardt's diagonal scaling
    names = [n for n, _ in net.named_parameters()]
    shapes = [p.shape for p in net.parameters()]
    sizes = [p.numel() for p in net.parameters()]

    def unflat(v: torch.Tensor) -> dict:
        return {n: t.reshape(sh) for n, t, sh in zip(names, torch.split(v, sizes), shapes)}

    def resid(v: torch.Tensor, lnk: torch.Tensor, lnz: torch.Tensor) -> torch.Tensor:
        pd = unflat(v)
        return euler_error(lambda a, b: functional_call(net, pd, (a, b)), lnk, lnz)

    def jacobian(v: torch.Tensor, lnk: torch.Tensor, lnz: torch.Tensor) -> torch.Tensor:
        """Per-state gradients of the residual (each residual depends on one state only)."""
        single = lambda w, a, b: resid(w, a[None], b[None])[0]
        return vmap(jacrev(single), in_dims=(None, 0, 0))(v, lnk, lnz)

    theta = nn.utils.parameters_to_vector(net.parameters()).detach()
    damping = 1e-3
    gap = 0.0
    for i in range(LM_STEPS):
        if i % 20 == 0:
            nn.utils.vector_to_parameters(theta, net.parameters())   # simulate under the last accepted weights
            gap = max(gap, float((nn.utils.parameters_to_vector(net.parameters()) - theta).abs().max()))
            data = sample(ADAM_STEPS + LBFGS_STEPS + i)
        r = resid(theta, *data).detach()
        J = jacobian(theta, *data).detach()
        gram, rhs = J.T @ J / len(r), -(J.T @ r) / len(r)
        diag = gram.diag().clamp_min(1e-12)
        v0 = float(r.square().mean())
        v1 = v0
        for _ in range(12):
            cand = theta + torch.linalg.solve(gram + torch.diag(damping * diag), rhs)
            v1 = float(resid(cand, *data).square().mean())
            if np.isfinite(v1) and v1 < v0:
                theta, damping = cand, max(1e-12, damping / 3.0)
                break
            damping *= 4.0
            v1 = v0
        log.append({"run": scheme, "step": ADAM_STEPS + LBFGS_STEPS + i, "phase": "lm",
                    "loss": v1})
    nn.utils.vector_to_parameters(theta, net.parameters())
    return net, log, gap


@torch.no_grad()
def evaluate(net: Policy, name: str, seed: int = 99) -> dict:
    gen = torch.Generator().manual_seed(seed)
    on = simulate(net, 256, 200, gen)
    on = (on[0][256 * 50:], on[1][256 * 50:])  # drop burn-in: ergodic states
    off = box(20000, gen)
    e_on = euler_error(net, *on, order=11).abs()
    e_off = euler_error(net, *off, order=11).abs()
    s_on = (net(*on) - S_STAR).abs()
    return {
        "run": name,
        "euler_on_median": float(e_on.median()),
        "euler_on_max": float(e_on.max()),
        "euler_off_median": float(e_off.median()),
        "euler_off_max": float(e_off.max()),
        "saving_on_max_abs": float(s_on.max()),
        "lnk_on_min": float(on[0].min()),
        "lnk_on_max": float(on[0].max()),
    }


@torch.no_grad()
def slices(net: Policy, name: str) -> list[dict]:
    lnk = torch.linspace(*BOX_LNK, 241)
    rows = []
    for j, lnz_val in enumerate((-2.0 * SD_LNZ, 0.0, 2.0 * SD_LNZ)):
        lnz = torch.full_like(lnk, lnz_val)
        s = net(lnk, lnz)
        e = euler_error(net, lnk, lnz, order=11)
        rows += [{"run": name, "slice": j, "lnz": lnz_val, "K": float(np.exp(a)), "saving": float(b), "euler": float(c)}
                 for a, b, c in zip(lnk, s, e)]
    return rows


def main() -> None:
    logs, stats, curves, gaps = [], [], [], []
    for name in RUNS:
        net, log, gap = train(name)
        logs += log
        gaps.append(gap)
        stats.append(evaluate(net, name))
        curves += slices(net, name)
        print(json.dumps(stats[-1], indent=1), flush=True)
    save_csv("bm_training.csv", logs)
    save_csv("bm_slices.csv", curves)
    save_csv("bm_summary.csv", stats)
    # smallest share of the box that holds 99.9% of the simulated states (exact policy, long simulation; states
    # outside the box are counted in its edge cells)
    gen = torch.Generator().manual_seed(98)
    lnk = torch.full((512,), LNK_STAR)
    lnz = torch.zeros(512)
    hist = torch.zeros(40, 40)
    for t in range(2000):
        lnk = np.log(S_STAR) + lnz + ALPHA * lnk
        lnz = RHO_Z * lnz + SIG_Z * torch.randn(512, generator=gen)
        if t >= 200:
            i = ((lnk - BOX_LNK[0]) / (BOX_LNK[1] - BOX_LNK[0]) * 40).long().clamp(0, 39)
            j = ((lnz - BOX_LNZ[0]) / (BOX_LNZ[1] - BOX_LNZ[0]) * 40).long().clamp(0, 39)
            hist.index_put_((i, j), torch.ones(512), accumulate=True)
    p = hist.flatten() / hist.sum()
    order = torch.sort(p, descending=True).values
    share_999 = float((torch.cumsum(order, 0) < 0.999).sum() + 1) / p.numel()
    first = np.mean([r["loss"] for r in logs if r["run"] == "path" and r["step"] < 10])
    end = ADAM_STEPS + LBFGS_STEPS + LM_STEPS
    last = np.mean([r["loss"] for r in logs if r["run"] == "path" and r["step"] >= end - 10])
    after_lbfgs = np.mean([r["loss"] for r in logs if r["run"] == "path"
                           and ADAM_STEPS + LBFGS_STEPS - 10 <= r["step"] < ADAM_STEPS + LBFGS_STEPS])
    after_adam = np.mean([r["loss"] for r in logs if r["run"] == "path" and ADAM_STEPS - 50 <= r["step"] < ADAM_STEPS])
    n_par = sum(p.numel() for p in Policy().parameters())
    meta = {"alpha": ALPHA, "beta": BETA, "rho_z": RHO_Z, "sigma_z": SIG_Z, "width": WIDTH, "parameters": n_par,
            "adam_steps": ADAM_STEPS, "lbfgs_steps": LBFGS_STEPS, "lm_steps": LM_STEPS, "loss_first": first,
            "loss_after_adam": after_adam, "loss_after_lbfgs": after_lbfgs, "loss_last": last,
            "orders_of_magnitude": float(np.log10(first / last)), "ergodic_box_share_999": share_999,
            "lm_refresh_gap": max(gaps)}
    (OUT / "bm_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
