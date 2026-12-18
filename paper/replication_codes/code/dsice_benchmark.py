"""Deterministic DSICE (Cai and Lontzek 2019, no tipping, no shocks): benchmark solution by direct
optimization over the paths of consumption and abatement.

Without shocks the risk-aversion coefficient gamma drops out of Epstein-Zin preferences, and the
planner maximizes sum_t beta^t L_t (C_t/L_t)^(1-1/psi) / (1-1/psi). The decision variables are the
consumption share of output net of abatement cost and the emission-control rate mu_t in [0, 1] for
t = 0..H-1; the gradient comes from a hand-coded adjoint sweep (checked against finite differences),
and the 2005 SCC is -1000 (dW/dM_AT,0) / (dW/dK_0) in USD/tC (their eq. 16), read off the adjoint at
the optimum (envelope theorem). The default horizon H = 1200 approximates the infinite horizon; with
H = 600 and the terminal value of their appendix A.5 (no growth, no emissions, C/Y = 0.78 after
2600) the 2005 SCC is the same to the first decimal.

Outputs results/dsice_det_{tag}.csv: paths of SCC_t, mu_t, C_t, I_t, K_t, M_t, T_t and the normalized
end-of-period shadow values used to initialize and check the deep equilibrium net.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
from scipy.optimize import minimize

from dsice_ez import (A0, A1, A2, ALPHA, BETA, DELTA, ETA, HA, HO, K0, L_INF, L0, M0_GTC, MSTAR, OUT, P12,
                      P21, P23, P32, PI2, SIG0, T0, TH2, XI1, XI2, save_csv)

LN2 = math.log(2.0)


def trends(n: int, a1: float = A1):
    t = np.arange(n + 1, dtype=float)
    a = A0 * np.exp(a1 * (1 - np.exp(-A2 * t)) / A2)
    lab = L0 * np.exp(-0.035 * t) + L_INF * (1 - np.exp(-0.035 * t))
    sig = SIG0 * np.exp(-0.0073 * (1 - np.exp(-0.003 * t)) / 0.003)
    th1 = 1.17 * sig * (1 + np.exp(-0.005 * t)) / (2 * TH2)
    land = 1.1 * np.exp(-0.01 * t)
    fex = np.where(t <= 100, -0.06 + 0.0036 * t, 0.3)
    return [list(map(float, v)) for v in (a, lab, sig, th1, land, fex)]


class Problem:
    def __init__(self, psi: float, horizon: int = 1200, h_term: int = 100, a1: float = A1) -> None:
        self.psi, self.h, self.h_term = psi, horizon, h_term
        self.d = trends(horizon, a1)

    def run(self, cs, mu, k0=K0, m0=M0_GTC, grad=True, record=False):
        """Welfare, and (grad=True) its gradient with respect to (cs, mu) and the initial state."""
        a, lab, sig, th1, land, fex = self.d
        psi, H = self.psi, self.h
        e1 = 1 - 1 / psi
        k, ma, mu_, ml = k0, *m0
        ta, to = T0
        tape = []
        w, disc = 0.0, 1.0
        for t in range(H + self.h_term):
            term = t >= H
            tt = H if term else t
            f = a[tt] * k ** ALPHA * lab[tt] ** (1 - ALPHA)
            om = 1 / (1 + PI2 * ta * ta)
            y = om * f
            if term:   # terminal regime of their appendix A.5
                m_t, net = 1.0, y * (1 - th1[tt])
                c = 0.78 * y
                e, fx = 0.0, 0.3
            else:
                m_t = mu[t]
                net = y * (1 - th1[tt] * m_t ** TH2)
                c = cs[t] * net
                e, fx = sig[tt] * (1 - m_t) * f + land[tt], fex[tt]
            inv = net - c
            ul = c / lab[tt]
            w += disc * ((math.log(ul) * lab[tt]) if abs(e1) < 1e-12 else ul ** e1 / e1 * lab[tt])
            forcing = ETA * math.log(ma / MSTAR) / LN2 + fx
            tape.append((k, ma, mu_, ml, ta, to, f, om, y, net, c, inv, m_t, disc, ul))
            k = (1 - DELTA) * k + inv
            ta, to = (1 - HA - XI2) * ta + HA * to + XI1 * forcing, HO * ta + (1 - HO) * to
            ma, mu_, ml = ((1 - P12) * ma + P21 * mu_ + e, P12 * ma + (1 - P21 - P23) * mu_ + P32 * ml,
                           P23 * mu_ + (1 - P32) * ml)
            disc *= BETA
        if not grad:
            return w
        gk = gma = gmu = gml = gta = gto = 0.0
        gcs, gmuc = np.zeros(H), np.zeros(H)
        rec = []
        for t in range(H + self.h_term - 1, -1, -1):
            k, ma, mu_, ml, ta, to, f, om, y, net, c, inv, m_t, disc, ul = tape[t]
            term = t >= H
            tt = H if term else t
            if record and not term:   # dW/d(state at t+1): end-of-period shadow values of date t
                rec.append((t, gk, gma, gmu, gml, gta, gto))
            gc = disc * ul ** (-1 / psi)
            if term:
                gy = gk * (1 - th1[tt]) + (gc - gk) * 0.78
                gf_e = 0.0
            else:
                gnet = gc * cs[t] + gk * (1 - cs[t])
                gcs[t] = (gc - gk) * net
                gy = gnet * (1 - th1[tt] * m_t ** TH2)
                gmuc[t] = -gnet * y * th1[tt] * TH2 * m_t ** (TH2 - 1) - gma * sig[tt] * f
                gf_e = gma * sig[tt] * (1 - m_t)
            gf = gy * om + gf_e
            gta_om = gy * f * (-(om ** 2) * 2 * PI2 * ta)
            gforce = gta * XI1
            nk = gf * ALPHA * f / k + gk * (1 - DELTA)
            nma = (1 - P12) * gma + P12 * gmu + gforce * ETA / (ma * LN2)
            nmu = P21 * gma + (1 - P21 - P23) * gmu + P23 * gml
            nml = P32 * gmu + (1 - P32) * gml
            nta = (1 - HA - XI2) * gta + HO * gto + gta_om
            nto = HA * gta + (1 - HO) * gto
            gk, gma, gmu, gml, gta, gto = nk, nma, nmu, nml, nta, nto
            if record and not term:   # dW/d(state at t): start-of-period values, for the SCC
                rec[-1] = rec[-1] + (gk, gma)
        out = (w, gcs, gmuc, gk, gma)
        return (out, (tape, rec[::-1])) if record else out

    def solve(self, verbose: bool = False):
        H = self.h
        x0 = np.r_[np.full(H, 0.75), np.clip(0.15 + 0.85 * np.arange(H) / 130.0, 0, 1)]
        s = abs(self.run(x0[:H], x0[H:], grad=False))

        def fg(x):
            w, gcs, gmu, _, _ = self.run(x[:H], x[H:])
            return -w / s, -np.r_[gcs, gmu] / s

        bounds = [(0.3, 0.99)] * H + [(0.0, 1.0)] * H
        t0, x = time.time(), x0
        for _ in range(8):   # restart after line-search stalls until the point no longer moves
            res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(maxiter=50000, maxfun=100000, ftol=1e-15, gtol=1e-12, maxcor=100))
            moved = np.abs(res.x - x).max()
            x = res.x
            if res.success and moved < 1e-9:
                break
        lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
        free = (x > lo + 1e-9) & (x < hi - 1e-9)
        self.gnorm = float(np.abs(res.jac[free]).max())
        if verbose:
            print(f"  psi {self.psi}: {time.time() - t0:.0f}s, max free |grad| {self.gnorm:.1e}")
        self.x = x
        return x

    def paths(self) -> list[dict]:
        H, psi = self.h, self.psi
        a, lab, sig, th1, land, fex = self.d
        (w, _, _, gk0, gma0), (tape, rec) = self.run(self.x[:H], self.x[H:], record=True)
        rows = []
        for (t, qk, qma, qmu, qml, qta, qto, pk, pma), tp in zip(rec, tape):
            k, ma, mu_, ml, ta, to, f, om, y, net, c, inv, m_t, disc, ul = tp
            uc = disc * ul ** (-1 / psi)                 # dW/dC_t
            zl = a[t] ** (1 / (1 - ALPHA)) * lab[t]      # Z_t L_t with zeta = 1
            rows.append(dict(
                year=2005 + t, t=t, scc=-1000 * pma / pk, mu=m_t, C=c, I=inv, K=k, Y=y,
                MAT=ma, MUO=mu_, MLO=ml, TAT=ta, TOC=to, k_hat=k / zl, c_share=c / ((1 - DELTA) * k + net),
                # end-of-period shadow values in units of date-t consumption, per Z L (per 1000 GtC for M)
                qK=qk / uc, qMA=1000 * qma / uc / zl, qMU=1000 * qmu / uc / zl, qML=1000 * qml / uc / zl,
                qTAT=qta / uc / zl, qTOC=qto / uc / zl))
        return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psi", type=float, nargs="+", default=[1.5])
    ap.add_argument("--horizon", type=int, default=1200)
    ap.add_argument("--h-term", type=int, default=100)
    a = ap.parse_args()
    for psi in a.psi:
        pr = Problem(psi, a.horizon, a.h_term)
        pr.solve(verbose=True)
        rows = pr.paths()
        tag = f"psi{psi:g}" + ("" if a.horizon == 1200 else f"_H{a.horizon}")
        save_csv(f"dsice_det_{tag}.csv", rows)
        r0 = rows[0]
        print(f"  SCC2005 {r0['scc']:.1f} USD/tC, C0 {r0['C']:.2f}, I0 {r0['I']:.2f}, mu0 {r0['mu']:.3f}; "
              f"SCC2020 {rows[15]['scc']:.1f}, SCC2050 {rows[45]['scc']:.1f}, SCC2100 {rows[95]['scc']:.1f}")


if __name__ == "__main__":
    main()
