"""Annual deterministic CDICE model, sparse-Newton solver, and verification routines.

Uncertain parameters theta = (rho, psi_2): pure rate of time preference and damage coefficient.
The climate sensitivity is fixed at its CMIP5 multi-model-mean value (ECS).

Units:
  - Capital and output: trillions of 2010 US dollars (10^12 USD)
  - Carbon stocks and flows: 1,000 GtC (10^12 tC), so price ratios in model
    units are in 2010 USD per tC; multiplying by 12/44 converts to 2010 USD/tCO2.
  - Temperature anomalies: K (or deg C) above pre-industrial equilibrium.

State-costate row layout at date t:
  (k, M^A, M^U, M^L, T^AT, T^OC, hat_lambda, hat_nu^A, hat_nu^U, hat_nu^L, hat_eta^AT, hat_eta^OC)
where all multipliers are signed and normalized by H_t = A_t^(1-1/psi) L_t
(with hat_lambda_t = A_t^(1/psi) lambda_t).
"""
from __future__ import annotations

import csv
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

# Experiment protocol constants (deterministic and reproducible)
MASTER_SEED = 2026
BASE_PARAMS = (0.015, 0.00236)  # (rho [1/yr], psi_2 [K^-2])
PARAM_LO = np.array([0.005, 0.002], dtype=float)
PARAM_HI = np.array([0.025, 0.008], dtype=float)
CORNERS = list(product(*zip(PARAM_LO, PARAM_HI)))
HORIZON = 1200
HORIZONS_CHECK = (900, 1200, 1500)
FINITE_DIFF_STEPS = ((2e-4, 1e-4), (6e-5, 3e-5))
ECS = 3.25

N_INITIAL_LHS = 15
N_SEQUENTIAL_BAL = 25
N_CANDIDATES = 8192
N_RESERVED_TESTS = 20
QUAD_ORDERS_GP = (32, 64, 128)
QUAD_ORDERS_DIRECT = (8, 12, 16)

SEEDS = {
    name: int(s.generate_state(1)[0])
    for name, s in zip(
        ("test", "validation", "anchors", "network", "lhs", "candidates", "offpath", "gp", "bm"),
        np.random.SeedSequence(MASTER_SEED).spawn(9),
    )
}

# Random streams of the final tests. No training run uses them: training uses the seed in the configuration file of
# each network, and the choice of the checkpoint and the validation losses use that seed plus one.
TEST_SEEDS = {"cdice_theta": 40001, "cdice_shocks": 40002, "dsice_shocks": 40003, "dsice_tilted": 40004,
              "dsice_forward": 40100, "gp_shocks": 40200}

# Annual CDICE MMM-MMM parameters (Folini et al., 2025, RESTUD)
X0 = np.array([2.926, 0.851, 0.628, 1.323, 1.10, 0.27], dtype=float)
M_EQ = np.array([0.607, 0.489, 1.281], dtype=float)
B12 = 0.054
B23 = 0.0082
B21 = B12 * M_EQ[0] / M_EQ[1]
B32 = B23 * M_EQ[1] / M_EQ[2]
P_CARBON = np.array(
    [
        [1.0 - B12, B21, 0.0],
        [B12, 1.0 - B21 - B23, B32],
        [0.0, B23, 1.0 - B32],
    ],
    dtype=float,
)
C1 = 0.137
C3 = 0.73
C4 = 0.00689
F2X = 3.45

PSI = 0.68965517
ALPHA = 0.30
RHO = 0.015
DELTA = 0.10
THETA2 = 2.6
C_TO_CO2_BACKSTOP = 3.666  # retained in abatement technology per Folini et al. (2025)
C_TO_CO2_EXACT = 44.0 / 12.0
MASS_RATIO = 12.0 / 44.0  # converts USD/tC to USD/tCO2



def file_hash(path: Path) -> str:
    """Short SHA-256 of a file, stored with cached test results."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def k_terminal(rho: float = RHO) -> float:
    """Steady-state capital in efficiency units once growth has died out, without climate damages. The terminal value
    of the Newton benchmark; the 2015-2150 path is insensitive to it because the horizon is at least 1,200 years."""
    return float((ALPHA / (np.exp(rho) - 1.0 + DELTA)) ** (1.0 / (1.0 - ALPHA)))


K_TERMINAL = k_terminal(RHO)
FIELDS = ["k", "mA", "mU", "mL", "Ta", "To", "lam", "nuA", "nuU", "nuL", "etaA", "etaO"]


def save_csv(name: str, rows: list[dict]) -> Path:
    OUT.mkdir(exist_ok=True)
    if not rows:
        raise ValueError(f"Empty dataset for {name}")
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def uniform_design(n: int, seed_key: str) -> np.ndarray:
    rng = np.random.default_rng(SEEDS[seed_key])
    return PARAM_LO + (PARAM_HI - PARAM_LO) * rng.random((n, 2))


def trends(t: np.ndarray | int, rho: float = RHO) -> dict[str, np.ndarray]:
    """Exact annual exogenous paths and annual log-difference growth rates."""
    t_arr = np.asarray(t, dtype=float)
    a = 0.010295 * np.exp(-0.0217 * np.expm1(-0.005 * t_arr) / 0.005)
    l = 11500.0 - 4097.0 * np.exp(-0.0268 * t_arr)
    ga = 0.0217 * np.exp(-0.005 * t_arr) * (-np.expm1(-0.005) / 0.005)
    gl = np.log1p((11500.0 / l - 1.0) * (-np.expm1(-0.0268)))
    sig = 0.0000955592 * np.exp(-0.0152 * np.expm1(np.log(1.001) * t_arr) / np.log(1.001))
    back = 550.0 * C_TO_CO2_BACKSTOP * np.exp(-0.005 * t_arr)
    theta1 = back * sig / THETA2
    return {
        "a": a,
        "l": l,
        "al": a * l,
        "g": np.exp(ga + gl),
        "beta": np.exp(-rho + (1.0 - 1.0 / PSI) * ga + gl),
        "sig": sig,
        "theta": theta1,
        "land": 0.00070922 * np.exp(-0.023 * t_arr),
        "fex": 0.5 + 0.5 * np.minimum(t_arr / 85.0, 1.0),
        "back": back,
    }


def mu_optimal(y: np.ndarray, d: dict[str, np.ndarray], bau: bool = False) -> np.ndarray:
    """Closed-form projection of industrial abatement onto [0, 1] (zero under BAU)."""
    if bau:
        return np.zeros(y.shape[:-1])
    ratio = -y[..., 7] * d["al"] / (y[..., 6] * d["back"])
    return np.clip(ratio, 0.0, 1.0) ** (1.0 / (THETA2 - 1.0))


def blocks(
    y: np.ndarray,
    psi2: float,
    d: dict[str, np.ndarray],
    mu: np.ndarray | None = None,
    ecs: float = ECS,
    bau: bool = False,
) -> np.ndarray:
    """One-step forward transitions (cols 0..5) and date-t envelopes (cols 6..11).

    Under BAU the capital envelope omits the shadow cost of induced emissions.
    """
    k, ma, _, _, ta, to, lam, na, _, _, ea, eo = y.T
    if mu is None:
        mu = mu_optimal(y, d, bau)
    q = k ** ALPHA
    dq = ALPHA * q / k
    net = 1.0 - psi2 * ta ** 2 - d["theta"] * mu ** THETA2
    emi = (1.0 - mu) * d["sig"] * d["al"]
    h = 1.0 - C1 * C3 - C1 * F2X / ecs

    w = np.empty_like(y)
    w[:, 0] = ((1.0 - DELTA) * k + net * q - lam ** (-PSI)) / d["g"]
    w[:, 1:4] = y[:, 1:4] @ P_CARBON.T
    w[:, 1] += emi * q + d["land"]
    w[:, 4] = h * ta + C1 * C3 * to + C1 * (F2X * np.log2(ma / M_EQ[0]) + d["fex"])
    w[:, 5] = C4 * ta + (1.0 - C4) * to

    w[:, 6] = lam * (1.0 - DELTA + net * dq) + (0.0 if bau else 1.0) * na * emi * dq
    w[:, 7:10] = y[:, 7:10] @ P_CARBON
    w[:, 7] += ea * C1 * F2X / (np.log(2.0) * ma)
    w[:, 10] = -lam * 2.0 * psi2 * ta * q + h * ea + C4 * eo
    w[:, 11] = ea * C1 * C3 + (1.0 - C4) * eo
    return w


def block_jacobian(
    y: np.ndarray, psi2: float, d: dict[str, np.ndarray], ecs: float = ECS, bau: bool = False
) -> np.ndarray:
    """Exact local Jacobians of blocks() after active-set elimination of mu_t."""
    k, ma, _, _, ta, _, lam, na, _, _, ea, _ = y.T
    b = np.zeros((len(k), 12, 12), dtype=float)
    mu = mu_optimal(y, d, bau)
    active = (mu > 0.0) & (mu < 1.0)
    dmu_dna = np.zeros_like(k)
    dmu_dna[active] = mu[active] / ((THETA2 - 1.0) * na[active])
    dmu_dlam = np.where(active, -mu / ((THETA2 - 1.0) * lam), 0.0)

    q = k ** ALPHA
    dq = ALPHA * q / k
    net = 1.0 - psi2 * ta ** 2 - d["theta"] * mu ** THETA2
    emi = d["sig"] * d["al"]
    g = d["g"]
    h = 1.0 - C1 * C3 - C1 * F2X / ecs
    theta_m = THETA2 * d["theta"] * mu ** (THETA2 - 1.0)

    b[:, 0, 0] = (1.0 - DELTA + net * dq) / g
    b[:, 0, 4] = -2.0 * psi2 * ta * q / g
    b[:, 0, 6] = (PSI * lam ** (-PSI - 1.0) - theta_m * q * dmu_dlam) / g
    b[:, 0, 7] = -theta_m * q * dmu_dna / g
    b[:, 1:4, 1:4] = P_CARBON
    b[:, 1, 0] = (1.0 - mu) * emi * dq
    b[:, 1, 6] = -emi * q * dmu_dlam
    b[:, 1, 7] = -emi * q * dmu_dna
    b[:, 4, 1] = C1 * F2X / (np.log(2.0) * ma)
    b[:, 4, 4], b[:, 4, 5] = h, C1 * C3
    b[:, 5, 4], b[:, 5, 5] = C4, 1.0 - C4

    price = 0.0 if bau else 1.0
    b[:, 6, 0] = (lam * net + price * na * (1.0 - mu) * emi) * (ALPHA - 1.0) * dq / k
    b[:, 6, 4] = -lam * 2.0 * psi2 * ta * dq
    b[:, 6, 6] = 1.0 - DELTA + net * dq
    b[:, 6, 7] = price * (1.0 - mu) * emi * dq
    b[:, 7:10, 7:10] = P_CARBON.T
    b[:, 7, 1] = -ea * b[:, 4, 1] / ma
    b[:, 7, 10] = b[:, 4, 1]
    b[:, 10, 0] = -lam * 2.0 * psi2 * ta * dq
    b[:, 10, 4] = -lam * 2.0 * psi2 * q
    b[:, 10, 6] = -2.0 * psi2 * ta * q
    b[:, 10, 10], b[:, 10, 11] = h, C4
    b[:, 11, 10], b[:, 11, 11] = C1 * C3, 1.0 - C4
    return b


def compute_prices(
    y: np.ndarray,
    mu: np.ndarray,
    psi2: float,
    d: dict[str, np.ndarray],
    mass: float = MASS_RATIO,
    ecs: float = ECS,
) -> dict[str, np.ndarray]:
    """Compute flow SCC, beginning-of-period stock SCC, and MAC in 2010 USD/tCO2."""
    w = blocks(y, psi2, d, mu, ecs)
    return {
        "flow": -y[:, 7] / y[:, 6] * d["al"] * mass,
        "stock": -w[:, 7] / w[:, 6] * d["al"] * mass,
        "mac": d["back"] * mu ** (THETA2 - 1.0) * mass,
    }


class Planner:
    """Sparse double-precision Newton solver for the annual CDICE boundary-value problem."""

    def __init__(
        self,
        rho: float,
        psi2: float,
        H: int = HORIZON,
        x0: np.ndarray = X0,
        pulse: float = 0.0,
        kt: float | None = None,
        ecs: float = ECS,
        bau: bool = False,
    ) -> None:
        self.rho = float(rho)
        self.psi2 = float(psi2)
        self.ecs = float(ecs)
        self.bau = bool(bau)
        self.H = int(H)
        self.x0 = np.asarray(x0, dtype=float)
        self.pulse = float(pulse)
        self.kt = k_terminal(self.rho) if kt is None else float(kt)
        self.t = np.arange(self.H)
        self.d = trends(self.t, self.rho)
        self.discount = np.repeat(self.d["beta"][:, None], 6, axis=1)
        self.discount[:, 0] /= self.d["g"]
        self.y: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.iterations: int = 0
        self.seconds: float = 0.0

    def residual(self, y: np.ndarray) -> np.ndarray:
        w = blocks(y, self.psi2, self.d, None, self.ecs, self.bau)
        r = y.copy()
        r[0, :6] -= self.x0
        r[1:, :6] -= w[:-1, :6]
        if self.pulse != 0.0:
            r[6, 1] -= self.pulse
        r[:-1, 6:] -= self.discount[:-1] * w[1:, 6:]
        r[-1, 6] = w[-1, 0] - self.kt
        return r

    def jacobian(self, y: np.ndarray):
        b = block_jacobian(y, self.psi2, self.d, self.ecs, self.bau)
        b[1:, 6:, :] *= self.discount[:-1, :, None]
        i, j, k = np.nonzero(b)
        ind = (i + (j < 6) - (j >= 6)) * 12 + j
        m = len(y) * 12
        valid = (ind >= 0) & (ind < m)
        diag = np.arange(m)
        return coo_matrix(
            (
                np.r_[-b[i[valid], j[valid], k[valid]], diag != m - 6, b[-1, 0]],
                (
                    np.r_[ind[valid], diag, np.full(12, m - 6)],
                    np.r_[12 * i[valid] + k[valid], diag, np.arange(m - 12, m)],
                ),
            ),
            shape=(m, m),
        ).tocsc()

    def initial_guess(self) -> np.ndarray:
        t = self.t
        y = np.zeros((self.H, 12), dtype=float)
        ramp = 1.0 - np.exp(-t / 90.0)
        y[:, 0] = 2.93 + 0.85 * (1.0 - np.exp(-t / 230.0))
        y[:, 1] = 0.851 + 0.31 * ramp
        y[:, 2] = 0.628 + 0.28 * ramp
        y[:, 3] = 1.323 + 0.70 * (1.0 - np.exp(-t / 240.0))
        y[:, 4] = 1.10 + 2.20 * ramp
        y[:, 5] = 0.27 + 3.00 * (1.0 - np.exp(-t / 175.0))
        y[:, 6] = 1.0 - 0.09 * ramp
        y[:, 7:] = (
            np.array([-1.35, -1.00, -0.16, -0.07, -0.32])[None, :]
            * (self.psi2 / 0.00236)
            * (self.ecs / 3.25) ** 0.9
            * ((RHO + 0.01) / (self.rho + 0.01)) ** 1.5
        )
        y[0, :6] = self.x0
        y[-1, 7:] = 0.0
        return y

    def solve(self, guess: np.ndarray | None = None, tol: float = 3e-12) -> "Planner":
        t0 = perf_counter()
        y = self.initial_guess() if guess is None else guess.copy()
        for it in range(45):
            r = self.residual(y)
            if np.max(np.abs(r)) < tol:
                self.y = y
                self.mu = mu_optimal(y, self.d, self.bau)
                self.iterations = it
                self.seconds = perf_counter() - t0
                return self
            dy = spsolve(self.jacobian(y), -r.ravel()).reshape(y.shape)
            norm_r = np.linalg.norm(r)
            for ls in range(24):
                z = y + dy * (2.0 ** (-ls))
                if (z[:, [0, 1, 2, 3, 6]] > 0.0).all() and np.linalg.norm(self.residual(z)) < norm_r:
                    y = z
                    break
            else:
                raise RuntimeError(f"Line search failed at {(self.rho, self.psi2, it, np.max(np.abs(r)))}")
        raise RuntimeError(f"Newton iteration did not converge at {(self.rho, self.psi2)}")

    def prices(self, mass: float = MASS_RATIO) -> dict[str, np.ndarray]:
        assert self.y is not None and self.mu is not None
        return compute_prices(self.y, self.mu, self.psi2, self.d, mass, self.ecs)

    def objective_change(self, other: "Planner") -> float:
        """Welfare change relative to `other` in 2020 consumption units."""
        assert self.y is not None and other.y is not None
        a, l = self.d["a"], self.d["l"]
        growth = a ** (1.0 - 1.0 / PSI) * l
        diff = (
            other.y[:, 6].astype(np.longdouble) ** (1.0 - PSI)
            - self.y[:, 6].astype(np.longdouble) ** (1.0 - PSI)
        ) / (1.0 - 1.0 / PSI)
        return float(np.sum(np.exp(-self.rho * (self.t - 5)) * growth * diff) / (self.y[5, 6] * a[5] ** (-1.0 / PSI)))


def verify_kkt(
    y: np.ndarray,
    mu: np.ndarray,
    psi2: float,
    d: dict[str, np.ndarray],
    x0: np.ndarray = X0,
    terminal: bool = True,
    pulse: float = 0.0,
    kt: float = K_TERMINAL,
    ecs: float = ECS,
    bau: bool = False,
) -> dict[str, float]:
    """Recompute all equilibrium equations term by term and return scaled max residuals."""
    k, a, b, c, T, O, l, nA, nU, nL, eA, eO = y.T
    prod = k ** ALPHA
    mpk = ALPHA * prod / k
    S = d["al"] * d["sig"]
    G, beta, theta = d["g"], d["beta"], d["theta"]
    net = 1.0 - theta * mu ** THETA2 - psi2 * T ** 2
    cons = l ** (-PSI)
    out: dict[str, float] = {}

    def record(label: str, *terms: np.ndarray) -> None:
        res = sum(terms)
        denom = 1.0 + sum(np.abs(u) for u in terms)
        out[label] = float(np.max(np.abs(res) / denom))

    record("initial", y[0, :6], -x0)
    k_next = np.r_[k[1:], kt] if terminal else k[1:]
    sl = slice(None) if terminal else slice(None, -1)
    record("resource", G[sl] * k_next, cons[sl], -(1.0 - DELTA) * k[sl], -net[sl] * prod[sl])

    mt = y[1:, 1:4] - y[:-1, 1:4] @ P_CARBON.T
    emissions = (1.0 - mu[:-1]) * S[:-1] * prod[:-1] + d["land"][:-1]
    if pulse != 0.0:
        emissions[5] += pulse
    record("carbon", mt, -emissions[:, None] * np.array([[1.0, 0.0, 0.0]]))
    record(
        "heat",
        T[1:],
        -T[:-1],
        -C1 * F2X * np.log2(a[:-1] / M_EQ[0]),
        -C1 * d["fex"][:-1],
        C1 * F2X / ecs * T[:-1],
        C1 * C3 * (T[:-1] - O[:-1]),
    )
    record("ocean", O[1:], -O[:-1], -C4 * (T[:-1] - O[:-1]))

    def record_adj(label: str, curr: np.ndarray, *rhs_terms: np.ndarray) -> None:
        record(label, curr[:-1], *[-beta[:-1] * term[1:] for term in rhs_terms])

    price = 0.0 if bau else 1.0
    record_adj("capital", G * l, (1.0 - DELTA) * l, l * mpk * net, price * nA * (1.0 - mu) * S * mpk)
    record_adj("nuA", nA, P_CARBON[0, 0] * nA, P_CARBON[1, 0] * nU, C1 * F2X * eA / (np.log(2.0) * a))
    record_adj("nuU", nU, P_CARBON[0, 1] * nA, P_CARBON[1, 1] * nU, P_CARBON[2, 1] * nL)
    record_adj("nuL", nL, P_CARBON[1, 2] * nU, P_CARBON[2, 2] * nL)
    record_adj("etaA", eA, -2.0 * psi2 * T * prod * l, (1.0 - C1 * C3 - C1 * F2X / ecs) * eA, C4 * eO)
    record_adj("etaO", eO, C1 * C3 * eA, (1.0 - C4) * eO)
    if terminal:
        record("terminal", y[-1, 7:])

    if bau:
        record("projection", mu)
    else:
        dmu = -(l * theta * THETA2 * mu ** (THETA2 - 1.0) + nA * S) * prod
        record("projection", mu, -np.clip(mu + dmu, 0.0, 1.0))
        hi = np.maximum(dmu, 0.0)
        lo = np.maximum(-dmu, 0.0)
        record("complementarity", hi * (1.0 - mu), lo * mu)

    out["bounds"] = float(max(0.0, -mu.min(), mu.max() - 1.0, -cons.min(), -y[:, :4].min(), -l.min()))
    out["max_scaled"] = float(max(out.values()))
    assert np.isfinite(y).all() and np.isfinite(mu).all()
    return out


def check_solution(sol: Planner, max_tol: float = 1e-8) -> dict[str, float]:
    assert sol.y is not None and sol.mu is not None
    stats = verify_kkt(
        sol.y, sol.mu, sol.psi2, sol.d, sol.x0, pulse=sol.pulse, kt=sol.kt, ecs=sol.ecs, bau=sol.bau
    )
    if stats["max_scaled"] >= max_tol:
        raise ArithmeticError(f"KKT residual tolerance exceeded at {(sol.rho, sol.psi2)}: {stats['max_scaled']}")
    if sol.bau:
        return stats
    p = sol.prices()
    interior = (sol.mu > 1e-6) & (sol.mu < 1.0 - 1e-6)
    stats["mac_gap_rel"] = float(np.max(np.abs(p["mac"][interior] / p["flow"][interior] - 1.0)))
    stats["timing_gap_rel"] = float(
        np.max(np.abs(p["flow"][:-1] - p["stock"][1:]) / (1.0 + np.abs(p["stock"][1:])))
    )
    assert max(stats["mac_gap_rel"], stats["timing_gap_rel"]) < 1e-5
    return stats


def forward_pulse_decomposition(sol: Planner, t_pulse: int = 5) -> dict[str, np.ndarray | float]:
    """Forward linear impulse response of consumption damages to a year-t emissions pulse."""
    assert sol.y is not None and sol.mu is not None
    al = sol.d["al"]
    k = sol.y[:, 0] * al
    ma, ta = sol.y[:, 1], sol.y[:, 4]
    ygross = k ** ALPHA * al ** (1.0 - ALPHA)
    k_end = sol.kt * al[-1] * sol.d["g"][-1]
    net = 1.0 - sol.psi2 * ta ** 2 - sol.d["theta"] * sol.mu ** THETA2
    cons = (1.0 - DELTA) * k + net * ygross - np.r_[k[1:], k_end]
    assert cons.min() > 0.0
    mu_c = (cons / sol.d["l"]) ** (-1.0 / PSI)
    sdf = np.exp(-sol.rho * (sol.t - t_pulse)) * mu_c / mu_c[t_pulse]

    dm = np.zeros((sol.H, 3), dtype=float)
    dt = np.zeros((sol.H, 2), dtype=float)
    dm[t_pulse + 1, 0] = 1.0
    for j in range(t_pulse + 1, sol.H - 1):
        dm[j + 1] = P_CARBON @ dm[j]
        df = F2X * dm[j, 0] / (ma[j] * np.log(2.0))
        dt[j + 1, 0] = dt[j, 0] + C1 * (df - F2X / sol.ecs * dt[j, 0] - C3 * (dt[j, 0] - dt[j, 1]))
        dt[j + 1, 1] = dt[j, 1] + C4 * (dt[j, 0] - dt[j, 1])

    loss = 2.0 * sol.psi2 * ta * ygross * dt[:, 0] * MASS_RATIO
    discounted = sdf * loss
    cum = np.cumsum(discounted)
    years = 2015 + sol.t
    return {
        "years": years,
        "airborne": dm[:, 0],
        "warming": dt[:, 0],
        "discounted": discounted,
        "cumulative": cum,
        "total": float(cum[-1]),
        "through2050": float(discounted[years <= 2050].sum()),
        "through2100": float(discounted[years <= 2100].sum()),
        "median_year": int(years[np.searchsorted(cum, 0.5 * cum[-1])]),
        "peak_year": int(years[np.argmax(discounted)]),
    }
