"""Two-dimensional ARD Matern-5/2 Gaussian Process surrogate and Sobol/Shapley integration."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


class Matern52GP:
    """Noiseless-plus-jitter ARD Matern-5/2 GP with quadratic mean trend."""

    jitter: float = 1e-10

    @staticmethod
    def trend_basis(x: np.ndarray) -> np.ndarray:
        a, b = np.asarray(x, dtype=float).T - 0.5
        return np.column_stack((np.ones(len(a)), a, b, a * b, a * a, b * b))

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.trend = np.linalg.lstsq(self.trend_basis(self.x), y_arr, rcond=None)[0]
        self.center = float(self.trend[0])
        resid = y_arr - self.trend_basis(self.x) @ self.trend
        self.scale = float(np.std(resid))
        if self.scale <= 0.0:
            raise ValueError("Non-positive residual standard deviation.")
        self.y = resid / self.scale
        self.eye = np.eye(len(self.x))
        self.d2 = (self.x[:, None, :] - self.x[None, :, :]) ** 2

        self.amp: float = 1.0
        self.ell: np.ndarray = np.ones(2)
        self.C: np.ndarray = self.eye.copy()
        self.L: np.ndarray = self.eye.copy()
        self.alpha: np.ndarray = np.zeros_like(self.y)
        self.inverse: np.ndarray = self.eye.copy()
        self.params: np.ndarray = np.zeros(3)
        self.nll: float = np.inf
        self.success: bool = False
        self.failed_starts: int = 0

    def kernel(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        r = np.sqrt(5.0) * cdist(x1 / self.ell, x2 / self.ell)
        return (self.amp ** 2) * (1.0 + r + (r * r) / 3.0) * np.exp(-r)

    def factor(self, log_params: np.ndarray) -> None:
        self.amp = float(np.exp(log_params[0]))
        self.ell = np.exp(log_params[1:])
        self.C = self.kernel(self.x, self.x) + self.jitter * self.eye
        self.L = np.linalg.cholesky(self.C)
        self.alpha = cho_solve((self.L, True), self.y)
        self.inverse = cho_solve((self.L, True), self.eye)

    def neg_log_marginal_likelihood(self, log_params: np.ndarray) -> tuple[float, np.ndarray]:
        self.factor(log_params)
        nll = (
            0.5 * float(self.y @ self.alpha)
            + float(np.log(np.diag(self.L)).sum())
            + 0.5 * len(self.x) * np.log(2.0 * np.pi)
        )
        term = 0.5 * (self.inverse - np.outer(self.alpha, self.alpha))
        scaled = 5.0 * self.d2 / (self.ell ** 2)
        r = np.sqrt(scaled.sum(axis=2))
        coeff = (self.amp ** 2) * np.exp(-r) * (1.0 + r) / 3.0
        grad = [float(np.sum(term * 2.0 * (self.C - self.jitter * self.eye)))]
        grad.extend(float(np.sum(term * coeff * scaled[:, :, i])) for i in range(2))
        return nll, np.array(grad, dtype=float)

    def fit(self, warm_start: np.ndarray | None = None) -> "Matern52GP":
        starts = [np.log([1.0, 0.6, 0.6]), np.log([5.0, 2.0, 2.0])]
        if warm_start is not None:
            starts.append(np.asarray(warm_start, dtype=float))
        bounds = np.log([[0.05, 40.0], [0.035, 9.0], [0.035, 9.0]])
        runs = [
            minimize(
                self.neg_log_marginal_likelihood,
                p0,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-9, "gtol": 1e-6, "maxls": 40, "maxiter": 150},
            )
            for p0 in starts
        ]
        self.failed_starts = sum(not r.success for r in runs)
        best = min((r for r in runs if r.success), key=lambda opt: opt.fun, default=None)
        if best is None:
            fallback = min(runs, key=lambda r: r.fun).x
            best = minimize(
                lambda p: self.neg_log_marginal_likelihood(p)[0],
                fallback,
                method="Powell",
                bounds=bounds,
            )
        if not best.success:
            raise RuntimeError(f"GP hyperparameter optimization failed: {best.message}")
        self.nll = float(best.fun)
        self.params = best.x.copy()
        self.success = bool(best.success)
        self.factor(self.params)
        return self

    def predict(self, x_new: np.ndarray, return_var: bool = False):
        xn = np.asarray(x_new, dtype=float)
        k_star = self.kernel(xn, self.x)
        mean = self.trend_basis(xn) @ self.trend + self.scale * (k_star @ self.alpha)
        if return_var:
            v = solve_triangular(self.L, k_star.T, lower=True, check_finite=False)
            var = np.maximum(self.amp ** 2 - (v * v).sum(axis=0), 0.0) * (self.scale ** 2)
            return mean, var
        return mean

    def loo_residuals(self) -> np.ndarray:
        """Closed-form O(n) leave-one-out errors (Rasmussen & Williams, Eq. 5.12)."""
        return self.scale * self.alpha / self.inverse.diagonal()


def gauss_legendre_2d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product Gauss-Legendre rule on [0, 1]^2."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u = 0.5 * (1.0 + nodes)
    grid = np.stack(np.meshgrid(u, u, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid, 0.5 * weights


def sobol_shapley_2d(values: np.ndarray, weights_1d: np.ndarray, names: tuple[str, str] = ("ecs", "psi2")
                     ) -> dict[str, float]:
    """Exact first-order Sobol, total Sobol, interaction, and Shapley indices on [0,1]^2.

    values are on the tensor grid of gauss_legendre_2d (first parameter varies slowest)."""
    Z = np.asarray(values, dtype=float).reshape(len(weights_1d), len(weights_1d))
    w = weights_1d
    mean = float(w @ Z @ w)
    var = float(w @ ((Z - mean) ** 2) @ w)
    if var <= 0.0:
        raise ValueError("Zero variance in sensitivity decomposition.")
    m_a = Z @ w
    m_b = w @ Z
    s_a = float(w @ ((m_a - mean) ** 2)) / var
    s_b = float(w @ ((m_b - mean) ** 2)) / var
    s_int = 1.0 - s_a - s_b
    a, b = names
    return {
        "mean": mean,
        "variance": var,
        f"S_{a}": s_a,
        f"S_{b}": s_b,
        "S_interaction": s_int,
        f"ST_{a}": s_a + s_int,
        f"ST_{b}": s_b + s_int,
        f"Sh_{a}": s_a + 0.5 * s_int,
        f"Sh_{b}": s_b + 0.5 * s_int,
    }
