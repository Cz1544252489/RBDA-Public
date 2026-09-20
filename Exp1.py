import json
import os
import time
from typing import Optional

import numpy as np
import torch
import geoopt
from geoopt import linalg
import InnerSolver
import methods
import store

METHODS = ("cg", "ns", "unroll", "rbda", "rbda_nobb", "adarhd", "rf2sa")
GAP_TOLS = (1e-2, 1e-3)


# ------------------------------------------------------------
# Internal structure of the problem shown in the figure:
#
#   max_{W in St(d, r)} tr(M^* X^T Y W^T)
#   s.t. M^* = arg min_{M in S_+^d}
#               <M, X^T X> + <M^{-1}, W Y^T Y W^T + nu I>
#
# This is a bilevel / nested optimization problem:
#   - outer variable: W on the Stiefel manifold
#   - inner variable: SPD matrix M
#   - objective: maximize alignment between X and Y under the optimal M
# ------------------------------------------------------------

class Problem:
    def __init__(self, X: torch.Tensor, Y: torch.Tensor, nu: float = 0.01):
        self.X = X
        self.Y = Y
        self.nu = nu
        self.d = X.shape[1]
        self.r = Y.shape[1]

    def inner_objective(self, M: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        err = (M - M.T).abs().sum()
        if err > 1e-8 * M.abs().sum():
            raise ValueError("M is not symmetric positive definite")
        eye = torch.eye(self.d, dtype=self.X.dtype, device=self.X.device)
        XTX = self.X.T @ self.X
        YWT = self.Y @ W.T
        return torch.trace(M @ XTX) + torch.trace(M.inverse() @ (YWT.T @ YWT + self.nu * eye))

    def inner_solution(self, W: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(self.d, dtype=self.X.dtype, device=self.X.device)
        C = linalg.sym(self.X.T @ self.X)
        YWT = self.Y @ W.T
        B = linalg.sym(YWT.T @ YWT + self.nu * eye)
        inv_sqrt_C, sqrt_C = linalg.sym_inv_sqrtm2(C)
        return inv_sqrt_C @ linalg.sym_sqrtm(linalg.sym(sqrt_C @ B @ sqrt_C)) @ inv_sqrt_C

    def outer_objective(self, M: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return torch.trace(M @ self.X.T @ self.Y @ W.T)


def reference(prob, W0, eta_w=0.05, max_steps=5000, gtol=1e-10):
    stiefel = geoopt.CanonicalStiefel()
    Wk = W0.detach().clone()
    gnorm, used = float("inf"), 0
    for used in range(max_steps):
        Wg = Wk.detach().requires_grad_(True)
        g, = torch.autograd.grad(prob.outer_objective(InnerSolver.exact(prob, Wg), Wg), Wg)
        with torch.no_grad():
            rg = stiefel.egrad2rgrad(Wk, g)
            gnorm = float(stiefel.inner(Wk, rg, rg).sqrt())
            if gnorm < gtol:
                break
            Wk = stiefel.retr(Wk, eta_w * rg)
    with torch.no_grad():
        value = prob.outer_objective(prob.inner_solution(Wk), Wk).item()
    return {"value": value, "steps": used, "gnorm": gnorm}


def run_outer(prob, W0, M0, method, outer="fixed", outer_steps=400, eta_w=0.05, eta_y=0.5,
              inner_cap=80, mu=0.7, bb_frac=0.5, bb_secant="blend", lam0=1.0, lam_p=1.0 / 3.0,
              cg_steps=20, ns_steps=200, a0=2.0, b0=2.0, xi=0.1, stop_rtol=1e-3,
              inner_init="warm"):
    stiefel = geoopt.CanonicalStiefel()
    spd = geoopt.SymmetricPositiveDefinite()
    Wk = W0.detach().clone()
    Mk = M0.detach().clone()
    y, z = M0.detach().clone(), M0.detach().clone()
    a2 = a0 ** 2
    lam = lam0
    hist, times, inner_dist, inner_used, lin_res, grad_err = [], [], [], [], [], []
    clock, diverged = 0.0, False
    for k in range(outer_steps + 1):
        with torch.no_grad():
            hist.append(prob.outer_objective(prob.inner_solution(Wk), Wk).item())
            times.append(clock)
        if k == outer_steps:
            break
        t0 = time.perf_counter()
        Wg = Wk.detach().requires_grad_(True)
        g = torch.zeros_like(Wk)
        used, res = inner_cap, float("nan")
        if inner_init == "cold":
            Mk = M0.detach().clone()
            y, z = M0.detach().clone(), M0.detach().clone()
        try:
            if method == "exact":
                g, = torch.autograd.grad(prob.outer_objective(InnerSolver.exact(prob, Wg), Wg), Wg)
                used = 0
            elif method in ("cg", "ns"):
                Mk, used = InnerSolver.riemannian_gd(prob, Wg, Mk, lr=eta_y, steps=inner_cap,
                                                     stop_rtol=stop_rtol, create_graph=False)
                g, res = InnerSolver.hypergrad_implicit(
                    prob, Wg, Mk, solver=method,
                    steps=cg_steps if method == "cg" else ns_steps)
            elif method == "unroll":
                Mk, used = InnerSolver.riemannian_gd(prob, Wg, Mk, lr=eta_y, steps=inner_cap,
                                                     stop_rtol=stop_rtol, create_graph=True)
                g, = torch.autograd.grad(prob.outer_objective(Mk, Wg), Wg)
                Mk = Mk.detach()
            elif method in ("rbda", "rbda_nobb"):
                Mk, used = InnerSolver.aggregated_gd(prob, Wg, Mk, lr=eta_y, steps=inner_cap, mu=mu,
                                                     bb_frac=bb_frac if method == "rbda" else 0.0,
                                                     bb_secant=bb_secant, stop_rtol=stop_rtol,
                                                     create_graph=True)
                g, = torch.autograd.grad(prob.outer_objective(Mk, Wg), Wg)
                Mk = Mk.detach()
            elif method == "adarhd":
                Mk, used = InnerSolver.adarhd_inner(prob, Wg, Mk, b0=b0, steps=inner_cap,
                                                    stop_rtol=stop_rtol)
                Mk = Mk.detach()
                g, res = InnerSolver.hypergrad_implicit(prob, Wg, Mk, solver="cg",
                                                       steps=cg_steps)
            else:
                lam = lam0 * (1.0 + k) ** lam_p
                y, z = InnerSolver.rf2sa_inner(prob, Wg, y, z, lr=eta_y, steps=inner_cap, lam=lam)
                y, z = y.detach(), z.detach()
                g = InnerSolver.hypergrad_rf2sa(prob, Wg, y, z, lam)
            state = y if method == "rf2sa" else Mk
            finite = bool(torch.isfinite(g).all() and torch.isfinite(state).all())
        except (RuntimeError, ValueError):
            finite = False
        if not finite:
            clock += time.perf_counter() - t0
            diverged = True
            break
        clock += time.perf_counter() - t0
        inner_used.append(used)
        lin_res.append(res)
        We = Wk.detach().requires_grad_(True)
        ge, = torch.autograd.grad(prob.outer_objective(InnerSolver.exact(prob, We), We), We)
        with torch.no_grad():
            diff = stiefel.egrad2rgrad(Wk, g) - stiefel.egrad2rgrad(Wk, ge)
            grad_err.append(float(stiefel.inner(Wk, diff, diff).sqrt()))
        with torch.no_grad():
            if method != "exact":
                Mi = y if method == "rf2sa" else Mk
                inner_dist.append(spd.dist(Mi, prob.inner_solution(Wk)).item())
        t0 = time.perf_counter()
        with torch.no_grad():
            rg = stiefel.egrad2rgrad(Wk, g)
            if method == "adarhd" or outer == "adagrad":
                a2 += float((rg * rg).sum())
                Wk = stiefel.retr(Wk, (1.0 / a2 ** 0.5) * rg)
            elif method == "rf2sa":
                Wk = stiefel.retr(Wk, (xi * eta_y / lam) * rg)
            else:
                Wk = stiefel.retr(Wk, eta_w * rg)
        clock += time.perf_counter() - t0
    return hist, times, inner_dist, inner_used, lin_res, grad_err, diverged


def make_case(seed, n=200, d=50, r=20, eta_w=0.05):
    torch.manual_seed(seed)
    stiefel = geoopt.CanonicalStiefel()
    X = torch.randn(n, d, dtype=torch.float64) / n ** 0.5
    Y = torch.randn(n, r, dtype=torch.float64) / n ** 0.5
    prob = Problem(X, Y)
    W0 = stiefel.random(prob.d, prob.r, dtype=X.dtype)
    M0 = torch.eye(prob.d, dtype=X.dtype)
    ref = reference(prob, W0, eta_w=eta_w)
    print("seed %2d reference %12.6f after %d steps, gradient norm %.2e"
          % (seed, ref["value"], ref["steps"], ref["gnorm"]), flush=True)
    return prob, W0, M0, ref


GEOMETRY_ARMS = (("ebda", "euclid", "add"), ("rbdaretr", "affine", "add"),
                 ("rbda", "affine", "expmap"))
GEOMETRY_LRS = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 5e-3, 2e-3, 1e-3)
GEOMETRY_KAPPAS = (1.0, 10.0, 100.0, 1000.0)


def make_geometry_case(seed, kappa=1.0, n=200, d=50, r=20):
    torch.manual_seed(seed)
    stiefel = geoopt.CanonicalStiefel()
    scale = torch.ones(d, dtype=torch.float64)
    if kappa > 1.0:
        scale = torch.logspace(0.0, 0.5 * float(np.log10(kappa)), d, dtype=torch.float64)
    X = torch.randn(n, d, dtype=torch.float64) / n ** 0.5 * scale
    Y = torch.randn(n, r, dtype=torch.float64) / n ** 0.5
    prob = Problem(X, Y)
    W0 = stiefel.random(prob.d, prob.r, dtype=X.dtype)
    M0 = torch.eye(prob.d, dtype=X.dtype)
    return prob, W0, M0


def hessian_spectrum(prob, W, M):
    d = prob.d
    Md = M.detach().requires_grad_(True)
    grad, = torch.autograd.grad(prob.inner_objective(Md, W), Md, create_graph=True)
    rows, cols = torch.triu_indices(d, d)
    size = int(rows.numel())
    scale = torch.where(rows == cols, torch.ones(size, dtype=M.dtype),
                        torch.full((size,), 0.5 ** 0.5, dtype=M.dtype))
    index = torch.arange(size)
    basis = torch.zeros(size, d, d, dtype=M.dtype)
    basis[index, rows, cols] = scale
    basis[index, cols, rows] = scale
    H = torch.zeros(size, size, dtype=M.dtype)
    for col in range(size):
        out, = torch.autograd.grad(grad, Md, grad_outputs=basis[col], retain_graph=True)
        H[:, col] = (basis * linalg.sym(out)).sum(dim=(1, 2))
    return torch.linalg.eigvalsh(linalg.sym(H))


def geometry_conds(prob, Mstar, ev):
    euclid = float(ev.max() / ev.min())
    A = linalg.sym(prob.X.T @ prob.X)
    sqrt_m = linalg.sym_sqrtm(linalg.sym(Mstar))
    lam = torch.linalg.eigvalsh(linalg.sym(sqrt_m @ A @ sqrt_m))
    return euclid, float(lam.max() / lam.min())


def run_geometry(seed, kappas=GEOMETRY_KAPPAS, target=1e-2, steps=2000):
    spd = geoopt.SymmetricPositiveDefinite()
    runs = {}
    for kappa in kappas:
        prob, W0, M0 = make_geometry_case(seed, kappa=kappa)
        Mstar = prob.inner_solution(W0)
        ev = hessian_spectrum(prob, W0, Mstar)
        cond_e, cond_a = geometry_conds(prob, Mstar, ev)
        cap = 1.0 / float(ev.max())
        print("kappa %-7s cond(euclid) %.4g  cond(affine) %.4g  euclid cap %.3e"
              % (kappa, cond_e, cond_a, cap), flush=True)
        for name, metric, update in GEOMETRY_ARMS:
            best = None
            for lr in GEOMETRY_LRS:
                out = InnerSolver.geometry_descent(
                    prob, W0, M0, Mstar, target, lr=lr, steps=steps, metric=metric,
                    update=update, bb_hi=cap if metric == "euclid" else 10.0, manifold=spd)
                if out["reached"] and (best is None or out["steps"] < best["steps"]):
                    best = out
            if best is None:
                best = {"steps": steps, "time": float("nan"), "dist": float("nan"),
                        "lr": float("nan"), "reached": False}
            best.update({"cond_euclid": cond_e, "cond_affine": cond_a, "kappa": kappa})
            runs["%s/%s" % (kappa, name)] = best
            print("  %-10s steps %5d  time %9s  best lr %s"
                  % (name, best["steps"], "%.3f" % best["time"] if best["reached"] else "-",
                     best["lr"]), flush=True)
    return runs


def plot_geometry(runs, path, kappas=GEOMETRY_KAPPAS):
    fig, axes = methods.new_figure(width=4.6, height=3.4, ncols=3)
    names = [name for name, _, _ in GEOMETRY_ARMS]
    for name in names:
        secs = [runs["%s/%s" % (k, name)]["time"] for k in kappas]
        steps = [runs["%s/%s" % (k, name)]["steps"] for k in kappas]
        each = [t / n if n else float("nan") for t, n in zip(secs, steps)]
        axes[0].plot(kappas, secs, marker="o", ms=3.5, lw=1.5,
                     color=methods.COLORS[name], label=methods.SHORT[name])
        axes[1].plot(kappas, each, marker="o", ms=3.5, lw=1.5,
                     color=methods.COLORS[name], label=methods.SHORT[name])
    first = names[0]
    axes[2].plot(kappas, [runs["%s/%s" % (k, first)]["cond_euclid"] for k in kappas],
                 marker="o", ms=3.5, lw=1.5, color=methods.COLORS["ebda"], label="Euclidean")
    axes[2].plot(kappas, [runs["%s/%s" % (k, first)]["cond_affine"] for k in kappas],
                 marker="o", ms=3.5, lw=1.5, color=methods.COLORS["rbda"], label="affine-invariant")
    for ax, ylabel in zip(axes, ("seconds to $d(M, M^\\star)\\leq 10^{-2}$",
                                 "seconds per inner step",
                                 "condition number of the lower Hessian")):
        methods.style_axes(ax)
        ax.set_xlabel("$\\kappa$")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=7.5)
    methods.save_figure(fig, path)


def run_one(case, method, outer="fixed", outer_steps=400, inner_cap=80, **kwargs):
    prob, W0, M0, ref = case
    hist, times, inner_dist, inner_used, lin_res, grad_err, diverged = run_outer(
        prob, W0, M0, method, outer=outer, outer_steps=outer_steps, inner_cap=inner_cap,
        **kwargs)
    run = {"hist": hist, "times": times, "inner_dist": inner_dist, "inner_used": inner_used,
           "lin_res": lin_res, "grad_err": grad_err, "diverged": diverged,
           "ref": ref["value"], "ref_steps": ref["steps"], "ref_gnorm": ref["gnorm"]}
    for key, size in (("hist", outer_steps + 1), ("times", outer_steps + 1),
                      ("inner_dist", outer_steps), ("inner_used", outer_steps),
                      ("lin_res", outer_steps), ("grad_err", outer_steps)):
        series = run[key]
        filler = series[-1] if series else float("nan")
        run[key] = series + [filler] * (size - len(series))
    return run


def rel_gap_curves(runs, methods_list, n_seeds):
    curves = {}
    for method in methods_list:
        gaps, times = [], []
        for seed in range(n_seeds):
            record = runs["%d/%s" % (seed, method)]
            ref = record["ref"]
            gaps.append([(ref - h) / abs(ref) for h in record["hist"]])
            times.append(record["times"])
        curves[method] = (torch.tensor(gaps, dtype=torch.float64),
                          torch.tensor(times, dtype=torch.float64))
    return curves


def time_to_gap(curves, methods_list, tols=GAP_TOLS):
    table = {}
    for method in methods_list:
        gaps, times = curves[method]
        for tol in tols:
            hit = gaps <= tol
            reached = hit.any(dim=1)
            first = hit.to(torch.int64).argmax(dim=1)
            hit_times = times[torch.arange(len(first)), first]
            table[(method, tol)] = (hit_times[reached], first[reached].to(torch.float64), reached)
    return table


def report_gaps(table, methods_list, n_seeds, tols=GAP_TOLS):
    head = "%-10s" % "method"
    for tol in tols:
        head += " %22s %10s %8s" % ("time to %.0e (s)" % tol, "steps", "reached")
    print(head)
    for method in methods_list:
        row = "%-10s" % method
        for tol in tols:
            hit_times, steps, reached = table[(method, tol)]
            if int(reached.sum()) == 0:
                row += " %22s %10s %5d/%-3d" % ("-", "-", 0, n_seeds)
            else:
                std = hit_times.std().item() if len(hit_times) > 1 else 0.0
                row += " %10.2f +- %8.2f %10.1f %5d/%-3d" % (
                    hit_times.mean(), std, steps.mean(), int(reached.sum()), n_seeds)
        print(row)


def report_inner(runs, methods_list, n_seeds):
    print("%-10s %14s" % ("method", "inner steps"))
    for method in methods_list:
        used = [u for seed in range(n_seeds) for u in runs["%d/%s" % (seed, method)]["inner_used"]]
        values = torch.tensor(used, dtype=torch.float64)
        print("%-10s %14.1f" % (method, values.mean()))


def plot_trace(runs, methods_list, path, seed=0):
    fig, axes = methods.new_figure(width=4.4, height=3.4, ncols=2)
    axes[0].axhline(runs["%d/%s" % (seed, methods_list[0])]["ref"], ls=":", lw=1.0,
                    color="#555555", label="$U^\\star$")
    for method in methods_list:
        run = runs["%d/%s" % (seed, method)]
        axes[0].plot(run["times"], run["hist"], color=methods.COLORS[method], lw=1.5,
                     label=methods.SHORT[method])
        axes[1].plot(run["times"][:-1], run["grad_err"], color=methods.COLORS[method], lw=1.5,
                     label=methods.SHORT[method])
    for ax, ylabel in zip(axes, ("upper objective $U_k$", "hypergradient error")):
        methods.style_axes(ax)
        ax.set_xlabel("solver time (s)")
        ax.set_ylabel(ylabel)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    methods.save_figure(fig, path)


def plot_protocol(runs, protocols, methods_list, path):
    fig, axes = methods.new_figure(width=4.4, height=3.4, ncols=3)
    dashes = {"cold": "-", "warm": "--", "warm-nostop": ":"}
    first = protocols[0]
    axes[0].axhline(runs["%s/%s" % (first, methods_list[0])]["ref"], ls=":", lw=1.0,
                    color="#555555")
    for protocol in protocols:
        for method in methods_list:
            run = runs["%s/%s" % (protocol, method)]
            style = dashes.get(protocol, "-")
            tag = methods.SHORT[method] if protocol == first else None
            axes[0].plot(run["times"], run["hist"], style, lw=1.2,
                         color=methods.COLORS[method], label=tag)
            axes[1].plot(run["times"][:-1], run["grad_err"], style, lw=1.2,
                         color=methods.COLORS[method])
            axes[2].plot(run["times"][:-1], run["inner_used"], style, lw=1.2,
                         color=methods.COLORS[method])
    for ax, ylabel in zip(axes, ("upper objective $U_k$", "hypergradient error",
                                 "inner iterations per outer step")):
        methods.style_axes(ax)
        ax.set_xlabel("solver time (s)")
        ax.set_ylabel(ylabel)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    methods.save_figure(fig, path)


def plot_time_boxes(table, methods_list, path, tols=GAP_TOLS):
    panels = []
    for tol in tols:
        samples = {method: table[(method, tol)][0].tolist() for method in methods_list
                   if int(table[(method, tol)][2].sum()) > 0}
        panels.append((samples, "solver time to relative gap %.0e (s)" % tol, 1.0))
    methods.plot_box_panels(panels, path)
