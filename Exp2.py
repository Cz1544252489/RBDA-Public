import json
import os
import time

import torch
import geoopt
from geoopt import linalg
import InnerSolver
import methods
import store

METHODS = ("cg", "ns", "unroll", "rbda", "rbda_nobb", "adarhd", "rf2sa")
LAM0 = 10.0


# ------------------------------------------------------------
# Ignored-block non-LLS problem:
#
#   min_{W in St(d, r)} phi(W) = min_{(M, P) in inner_cap(W)} F(W, M, P)
#   F(W, M, P) = <M, G(W)> + tr(P) + <P^{-1}, Sigma(W)>
#   inner_cap(W) = arg min_{M, P in S_+^d} <M, X^T X> + <M^{-1}, B(W)>
#
#   B(W) = W Y^T Y W^T + nu I
#   Sigma(W) = W Y^T Y W^T + omega I
#   G(W) = sym(X^T Y W^T)
#
# The lower objective does not contain P, so inner_cap(W) = {M*(W)} x S_+^d is a
# positive-dimensional submanifold instead of a single point, and the upper
# level selects P*(W) = Sigma(W)^{1/2} inside it:
#   - outer variable: W on the Stiefel manifold, minimizing phi
#   - inner variables: two SPD blocks, M pinned by the lower level, P free
#   - descending on the lower objective alone leaves P at its initial value
# ------------------------------------------------------------

class Problem:
    def __init__(self, X: torch.Tensor, Y: torch.Tensor, nu: float = 1e-2, omega: float = 0.5):
        self.X = X
        self.Y = Y
        self.nu = nu
        self.omega = omega
        self.d = X.shape[1]
        self.r = Y.shape[1]
        self.eye = torch.eye(self.d, dtype=X.dtype, device=X.device)
        self.A = linalg.sym(X.T @ X)
        self.XtY = X.T @ Y
        self.YtY = Y.T @ Y

    def lower_matrix(self, W: torch.Tensor) -> torch.Tensor:
        return linalg.sym(W @ self.YtY @ W.T + self.nu * self.eye)

    def upper_matrix(self, W: torch.Tensor) -> torch.Tensor:
        return linalg.sym(W @ self.YtY @ W.T + self.omega * self.eye)

    def coupling(self, W: torch.Tensor) -> torch.Tensor:
        return linalg.sym(self.XtY @ W.T)

    def lower_rgrad(self, M: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return linalg.sym(M @ self.A @ M - B)

    def inner_solution(self, W: torch.Tensor) -> torch.Tensor:
        inv_sqrt_A, sqrt_A = linalg.sym_inv_sqrtm2(self.A)
        middle = linalg.sym(sqrt_A @ self.lower_matrix(W) @ sqrt_A)
        return linalg.sym(inv_sqrt_A @ linalg.sym_sqrtm(middle) @ inv_sqrt_A)

    def upper_solution(self, W: torch.Tensor) -> torch.Tensor:
        return linalg.sym_sqrtm(self.upper_matrix(W))

    def outer_objective(self, W: torch.Tensor, M: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        Ps = linalg.sym(P)
        return ((M * self.coupling(W)).sum() + torch.trace(Ps)
                + (torch.linalg.inv(Ps) * self.upper_matrix(W)).sum())

    def opt_value(self, W: torch.Tensor) -> float:
        with torch.no_grad():
            value = (self.inner_solution(W) * self.coupling(W)).sum()
            return float(value + 2.0 * torch.trace(self.upper_solution(W)))


def lower_solve(prob, W: torch.Tensor, M0: torch.Tensor, eta_y: float = 0.2, steps: int = 150,
                stop_rtol: float = 1e-3, create_graph: bool = False):
    spd = geoopt.SymmetricPositiveDefinite()
    B = prob.lower_matrix(W) if create_graph else prob.lower_matrix(W).detach()
    Mk = M0.detach().clone()
    tol, used = 0.0, 0
    for k in range(steps):
        rg = prob.lower_rgrad(Mk.detach(), B.detach())
        norm = float(spd.inner(Mk.detach(), rg, rg).sqrt())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        Mk = linalg.sym(spd.expmap(Mk, -eta_y * InnerSolver.weights(k)[1] * prob.lower_rgrad(Mk, B)))
        used += 1
        if not torch.isfinite(Mk).all():
            break
    return Mk, used


def aggregated_inner(prob, W: torch.Tensor, M0: torch.Tensor, P0: torch.Tensor, eta_y: float = 0.2,
                     steps: int = 150, mu: float = 0.7, bb_frac: float = 0.5, bb_lo: float = 1e-4,
                     bb_hi: float = 10.0, bb_rule: str = "bb2", stop_rtol: float = 1e-3):
    spd = geoopt.SymmetricPositiveDefinite()
    B, Sg, G = prob.lower_matrix(W), prob.upper_matrix(W), prob.coupling(W)
    Mk = M0.detach().clone()
    Pk = P0.detach().clone()
    k1 = int(bb_frac * steps)
    M_prev, rg_prev = None, None
    tol, used = 0.0, 0
    for k in range(steps):
        a, b = InnerSolver.weights(k)
        gf = prob.lower_rgrad(Mk, B)
        gF = linalg.sym(Mk @ G @ Mk)
        blended = (1.0 - mu) * gf + mu * (a / b) * gF
        if 1 <= k <= k1 and M_prev is not None and rg_prev is not None:
            s_l = InnerSolver.spd_bb_step(M_prev, Mk, rg_prev, blended, bb_lo, bb_hi, bb_rule)
        else:
            s_l = eta_y * b
        step_m = -s_l * blended
        step_p = -mu * eta_y * a * linalg.sym(Pk @ Pk - Sg)
        M_prev, rg_prev, P_prev = Mk, blended, Pk
        Mk = linalg.sym(spd.expmap(Mk, step_m))
        Pk = linalg.sym(spd.expmap(Pk, step_p))
        used += 1
        if not (torch.isfinite(Mk).all() and torch.isfinite(Pk).all()):
            break
        with torch.no_grad():
            moved = float((spd.inner(M_prev, step_m, step_m)
                           + spd.inner(P_prev, step_p, step_p)).sqrt())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * moved
        if 0.0 < tol >= moved:
            break
    return Mk, Pk, used


def adarhd_lower(prob, W: torch.Tensor, M0: torch.Tensor, b0: float = 2.0, steps: int = 150,
                 stop_rtol: float = 1e-3):
    spd = geoopt.SymmetricPositiveDefinite()
    B = prob.lower_matrix(W).detach()
    Mk = M0.detach().clone()
    b2 = b0 ** 2
    tol, used = 0.0, 0
    for i in range(steps):
        rg = prob.lower_rgrad(Mk, B)
        norm = float(spd.inner(Mk, rg, rg).sqrt())
        if i == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        b2 += norm ** 2
        Mk = linalg.sym(spd.expmap(Mk, -(1.0 / b2 ** 0.5) * rg))
        used += 1
        if not torch.isfinite(Mk).all():
            break
    return Mk, used


def rf2sa_lower(prob, W: torch.Tensor, yM0: torch.Tensor, yP0: torch.Tensor, zM0: torch.Tensor,
                eta_y: float = 0.2, steps: int = 150, lam: float = 1.0):
    spd = geoopt.SymmetricPositiveDefinite()
    B = prob.lower_matrix(W).detach()
    Sg = prob.upper_matrix(W).detach()
    G = prob.coupling(W).detach()
    yM, yP, zM = yM0.detach().clone(), yP0.detach().clone(), zM0.detach().clone()
    alpha = eta_y / lam
    for _ in range(steps):
        zM = linalg.sym(spd.expmap(zM, -eta_y * prob.lower_rgrad(zM, B)))
        dir_m = lam * prob.lower_rgrad(yM, B) + linalg.sym(yM @ G @ yM)
        dir_p = linalg.sym(yP @ yP - Sg)
        yM = linalg.sym(spd.expmap(yM, -alpha * dir_m))
        yP = linalg.sym(spd.expmap(yP, -alpha * dir_p))
        if not (torch.isfinite(yM).all() and torch.isfinite(yP).all() and torch.isfinite(zM).all()):
            break
    return yM, yP, zM


def hypergrad_implicit(prob, W: torch.Tensor, M: torch.Tensor, P: torch.Tensor,
                       solver: str = "cg", steps: int = 30) -> torch.Tensor:
    Md = M.detach()
    inv_M = torch.linalg.inv(Md)
    middle = inv_M @ prob.lower_matrix(W).detach() @ inv_M

    def apply(V):
        return linalg.sym(inv_M @ V @ middle + middle @ V @ inv_M)

    rhs = prob.coupling(W).detach()
    if solver == "cg":
        V_adj = InnerSolver.cg(apply, rhs, steps)
    else:
        alpha = (1.0 / InnerSolver.lambda_max(apply, rhs)).item()
        V_adj = InnerSolver.neumann(apply, rhs, steps, alpha)
    phi = (prob.outer_objective(W, Md, P.detach())
           - ((prob.A - inv_M @ prob.lower_matrix(W) @ inv_M) * V_adj).sum())
    g, = torch.autograd.grad(phi, W)
    return g


def run_outer(prob, W0, M0, P0, method, outer_steps=120, eta_x=0.2, eta_y=0.2, inner_cap=150,
              mu=0.7, bb_frac=0.5, cg_steps=30, ns_steps=30, stop_rtol=1e-3, a0=2.0, b0=2.0,
              lam0=1.0, lam_p=1.0 / 3.0, xi=1.0):
    spd = geoopt.SymmetricPositiveDefinite()
    stiefel = geoopt.EuclideanStiefel()
    Wk = W0.detach().clone()
    Mk = M0.detach().clone()
    Pk = P0.detach().clone()
    zM = M0.detach().clone()
    a2 = a0 ** 2
    lam = lam0
    phi, dist_p, dist_m, times = [], [], [], []
    clock, diverged = 0.0, False
    for k in range(outer_steps + 1):
        phi.append(prob.opt_value(Wk))
        times.append(clock)
        if k == outer_steps:
            break
        t0 = time.perf_counter()
        Wg = Wk.detach().requires_grad_(True)
        g = torch.zeros_like(Wk)
        try:
            if method in ("cg", "ns"):
                Mk, _ = lower_solve(prob, Wg, Mk, eta_y=eta_y, steps=inner_cap, stop_rtol=stop_rtol)
                g = hypergrad_implicit(prob, Wg, Mk, Pk, solver=method,
                                       steps=cg_steps if method == "cg" else ns_steps)
            elif method == "unroll":
                Mk, _ = lower_solve(prob, Wg, Mk, eta_y=eta_y, steps=inner_cap, stop_rtol=stop_rtol,
                                    create_graph=True)
                g, = torch.autograd.grad(prob.outer_objective(Wg, Mk, Pk), Wg)
                Mk = Mk.detach()
            elif method == "adarhd":
                Mk, _ = adarhd_lower(prob, Wg, Mk, b0=b0, steps=inner_cap, stop_rtol=stop_rtol)
                g = hypergrad_implicit(prob, Wg, Mk, Pk, solver="cg", steps=cg_steps)
            elif method == "rf2sa":
                lam = lam0 * (1.0 + k) ** lam_p
                Mk, Pk, zM = rf2sa_lower(prob, Wg, Mk, Pk, zM, eta_y=eta_y, steps=inner_cap,
                                         lam=lam)
                g, = torch.autograd.grad(prob.outer_objective(Wg, Mk, Pk), Wg)
                with torch.no_grad():
                    inv_y, inv_z = torch.linalg.inv(Mk), torch.linalg.inv(zM)
                    g = g + 2.0 * lam * ((inv_y - inv_z) @ Wk @ prob.YtY)
            else:
                Mk, Pk, _ = aggregated_inner(prob, Wg, Mk, Pk, eta_y=eta_y, steps=inner_cap, mu=mu,
                                             bb_frac=bb_frac if method == "rbda" else 0.0,
                                             stop_rtol=stop_rtol)
                g, = torch.autograd.grad(prob.outer_objective(Wg, Mk, Pk), Wg)
                Mk, Pk = Mk.detach(), Pk.detach()
            finite = bool(torch.isfinite(g).all() and torch.isfinite(Mk).all()
                          and torch.isfinite(Pk).all())
        except RuntimeError:
            finite = False
        if not finite:
            clock += time.perf_counter() - t0
            diverged = True
            break
        with torch.no_grad():
            dist_p.append(float(spd.dist(Pk, prob.upper_solution(Wk))))
            dist_m.append(float(spd.dist(Mk, prob.inner_solution(Wk))))
            rg = stiefel.egrad2rgrad(Wk, g)
            if method == "adarhd":
                a2 += float((rg * rg).sum())
                Wk = stiefel.retr(Wk, -(1.0 / a2 ** 0.5) * rg)
            elif method == "rf2sa":
                Wk = stiefel.retr(Wk, -(xi * eta_y / lam) * rg)
            else:
                Wk = stiefel.retr(Wk, -eta_x * rg)
        clock += time.perf_counter() - t0
    return {"phi": phi, "dist_p": dist_p, "dist_m": dist_m, "times": times,
            "diverged": diverged}


def make_problem(seed, n=80, d=10, r=5):
    torch.manual_seed(seed)
    spd = geoopt.SymmetricPositiveDefinite()
    stiefel = geoopt.EuclideanStiefel()
    X = torch.randn(n, d, dtype=torch.float64) / n ** 0.5
    Y = torch.randn(n, r, dtype=torch.float64) / n ** 0.5
    prob = Problem(X, Y)
    W0 = stiefel.random(d, r, dtype=X.dtype)
    M0 = torch.eye(d, dtype=X.dtype)
    P0 = linalg.sym(spd.expmap(M0, 0.8 * linalg.sym(torch.randn(d, d, dtype=X.dtype))))
    return prob, W0, M0, P0


def plot_runs(runs, method_names, path):
    fig, axes = methods.new_figure(width=3.2, ncols=3)
    panels = (("dist_p", "$d(P_k, P^*(W_k))$", True),
              ("dist_m", "$d(M_k, M^*(W_k))$", True),
              ("phi", "optimistic value $\\varphi(W_k)$", False))
    for ax, (key, ylabel, log) in zip(axes, panels):
        for method in method_names:
            run = runs[method]
            clock = run["times"][1:] if key != "phi" else run["times"]
            ax.plot(clock, run[key], color=methods.COLORS[method], lw=1.6,
                    label=methods.SHORT[method])
        if log:
            ax.set_yscale("log")
        methods.style_axes(ax)
        ax.set_xlabel("solver time (s)")
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(top=2e3)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    methods.save_figure(fig, path)


def plot_boxes(runs, method_names, n_seeds, path):
    gap, dist = {}, {}
    for method in method_names:
        finals, selection = [], []
        for seed in range(n_seeds):
            record = runs["%d/%s" % (seed, method)]
            best = min(min(runs["%d/%s" % (seed, m)]["phi"]) for m in method_names)
            finals.append(record["phi"][-1] - best)
            selection.append(record["dist_p"][-1])
        gap[method] = finals
        dist[method] = selection
    methods.plot_box_panels([(gap, "final gap in $\\varphi$"),
                             (dist, "$d(P_K, P^*(W_K))$")], path)


def run_one(case, method, outer_steps=120, inner_cap=150, **kwargs):
    prob, W0, M0, P0 = case
    run = run_outer(prob, W0, M0, P0, method, outer_steps=outer_steps, inner_cap=inner_cap,
                    lam0=LAM0, **kwargs)
    for key, size in (("phi", outer_steps + 1), ("times", outer_steps + 1),
                      ("dist_p", outer_steps), ("dist_m", outer_steps)):
        series = run[key]
        filler = series[-1] if series else float("nan")
        run[key] = series + [filler] * (size - len(series))
    return run


def report_selection(runs, method_names, n_seeds):
    print("%-10s %12s %12s %8s" % ("method", "d(P) mean", "d(P) std", "diverged"))
    for method in method_names:
        finals = [runs["%d/%s" % (seed, method)]["dist_p"][-1] for seed in range(n_seeds)]
        bad = sum(runs["%d/%s" % (seed, method)]["diverged"] for seed in range(n_seeds))
        values = torch.tensor(finals, dtype=torch.float64)
        print("%-10s %12.3e %12.3e %8d" % (method, values.mean(), values.std(), bad))
