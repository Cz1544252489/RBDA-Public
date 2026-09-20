import time
from typing import Optional

import torch
import geoopt
from geoopt import linalg


ALPHA0 = 0.5
ALPHA_EXP = 0.75
POWER_SEED = 0


def weights(k: int, alpha0: float = ALPHA0, alpha_exp: float = ALPHA_EXP):
    return alpha0 * (k + 1.0) ** (-alpha_exp), 1.0


def exact(prob, W: torch.Tensor) -> torch.Tensor:
    return prob.inner_solution(W)


def riemannian_gd(prob, W: torch.Tensor, M0: torch.Tensor, lr: float = 1e-4,
                  steps: int = 200, stop_rtol: float = 0.0, create_graph: bool = True,
                  manifold: Optional[geoopt.SymmetricPositiveDefinite] = None):
    spd = manifold if manifold is not None else geoopt.SymmetricPositiveDefinite()
    Mk = M0.detach().requires_grad_(True)
    tol, used = 0.0, 0
    for i in range(steps):
        grad, = torch.autograd.grad(prob.inner_objective(Mk, W), Mk, create_graph=create_graph)
        rgrad = spd.egrad2rgrad(Mk, grad)
        gnorm = spd.inner(Mk, rgrad, rgrad).sqrt().item()
        if i == 0 and stop_rtol > 0.0:
            tol = stop_rtol * gnorm
        if gnorm <= tol:
            break
        step = -lr * rgrad
        if create_graph:
            Mk = spd.retr(Mk, step)
        else:
            with torch.no_grad():
                Mk = spd.retr(Mk, step)
            Mk.requires_grad_(True)
        used += 1
    return Mk, used


def geometry_descent(prob, W: torch.Tensor, M0: torch.Tensor, Mstar: torch.Tensor,
                     target: float, lr: float = 1.0, steps: int = 2000,
                     metric: str = "affine", update: str = "expmap",
                     bb_lo: float = 1e-4, bb_hi: float = 10.0, floor: float = 1e-6,
                     manifold: Optional[geoopt.SymmetricPositiveDefinite] = None):
    spd = manifold if manifold is not None else geoopt.SymmetricPositiveDefinite()
    Mk = M0.detach().requires_grad_(True)
    M_prev, g_prev = None, None
    clock, used, broken = 0.0, 0, False
    for i in range(steps):
        t0 = time.perf_counter()
        try:
            grad, = torch.autograd.grad(prob.inner_objective(Mk, W), Mk)
            direction = grad if metric == "euclid" else spd.egrad2rgrad(Mk, grad)
            if i >= 1 and M_prev is not None and g_prev is not None:
                if metric == "euclid":
                    s_l = euclid_bb_step(M_prev, Mk, g_prev, direction, bb_lo, bb_hi)
                else:
                    s_l = spd_bb_step(M_prev, Mk, g_prev, direction, bb_lo, bb_hi)
            else:
                s_l = lr
            M_prev, g_prev = Mk, direction
            with torch.no_grad():
                step = -s_l * direction
                if update == "add":
                    Mn = linalg.sym(Mk + step)
                    if metric == "euclid":
                        vals, vecs = torch.linalg.eigh(Mn)
                        vals = vals.clamp_min(floor * vals.max().clamp_min(1e-30))
                        Mn = linalg.sym(vecs @ torch.diag(vals) @ vecs.transpose(-1, -2))
                else:
                    Mn = spd.expmap(Mk, step)
            Mk = Mn.requires_grad_(True)
        except (RuntimeError, ValueError):
            clock += time.perf_counter() - t0
            broken = True
            break
        clock += time.perf_counter() - t0
        used = i + 1
        if not torch.isfinite(Mk).all():
            broken = True
            break
        with torch.no_grad():
            try:
                if float(spd.dist(Mk, Mstar)) <= target:
                    break
            except (RuntimeError, ValueError):
                broken = True
                break
    with torch.no_grad():
        if broken:
            final = float("inf")
        else:
            try:
                final = float(spd.dist(Mk, Mstar))
            except (RuntimeError, ValueError):
                final = float("inf")
    return {"steps": used, "time": clock, "dist": final, "lr": lr,
            "reached": bool(final <= target)}


def spd_bb_step(M_prev: torch.Tensor, Mk: torch.Tensor, rg_prev: torch.Tensor, rg: torch.Tensor,
                lo: float = 1e-4, hi: float = 10.0, rule: str = "bb2") -> float:
    with torch.no_grad():
        Mp = linalg.sym(M_prev.detach())
        Mc = linalg.sym(Mk.detach())
        inv_sqrt_p, _ = linalg.sym_inv_sqrtm2(Mp)
        lam, evec = torch.linalg.eigh(linalg.sym(inv_sqrt_p @ Mc @ inv_sqrt_p))
        gc = evec.transpose(-1, -2) @ (inv_sqrt_p @ rg.detach() @ inv_sqrt_p) @ evec
        gp = evec.transpose(-1, -2) @ (inv_sqrt_p @ rg_prev.detach() @ inv_sqrt_p) @ evec
        sq, lg = lam.sqrt(), lam.log()
        dg = gc - sq.unsqueeze(-1) * gp * sq.unsqueeze(-2)
        yg = (lg * dg.diagonal() / lam).sum().abs()
        if rule == "bb2":
            gg = (dg * dg / (lam.unsqueeze(-1) * lam.unsqueeze(-2))).sum()
            s = yg / (gg + 1e-30)
        else:
            s = (lg * lg).sum() / (yg + 1e-30)
        return float(s.clamp(lo, hi))


def euclid_bb_step(x_prev: torch.Tensor, x: torch.Tensor, g_prev: torch.Tensor, g: torch.Tensor,
                   lo: float = 1e-4, hi: float = 10.0, rule: str = "bb2") -> float:
    with torch.no_grad():
        ds = (x - x_prev).detach()
        dg = (g - g_prev).detach()
        yg = (ds * dg).sum().abs()
        if rule == "bb2":
            s = yg / ((dg * dg).sum() + 1e-30)
        else:
            s = (ds * ds).sum() / (yg + 1e-30)
        return float(s.clamp(lo, hi))


def aggregated_gd(prob, W: torch.Tensor, M0: torch.Tensor, lr: float = 1e-4,
                  steps: int = 200, mu: float = 0.5, alpha: float = ALPHA0, beta: float = 1.0,
                  alpha_exp: float = ALPHA_EXP, bb_frac: float = 0.0, bb_lo: float = 1e-4, bb_hi: float = 10.0,
                  bb_rule: str = "bb2", bb_secant: str = "blend", stop_rtol: float = 0.0,
                  create_graph: bool = True,
                  manifold: Optional[geoopt.SymmetricPositiveDefinite] = None):
    spd = manifold if manifold is not None else geoopt.SymmetricPositiveDefinite()
    Mk = M0.detach().requires_grad_(True)
    k1 = int(bb_frac * steps)
    blend = bb_secant == "blend"
    M_prev, rg_prev = None, None
    tol, used = 0.0, 0
    for k in range(steps):
        gF, = torch.autograd.grad(-prob.outer_objective(Mk, W), Mk, create_graph=create_graph)
        gG, = torch.autograd.grad(prob.inner_objective(Mk, W), Mk, create_graph=create_graph)
        rgF = spd.egrad2rgrad(Mk, gF)
        rgG = spd.egrad2rgrad(Mk, gG)
        a, b = weights(k, alpha, alpha_exp)
        rgrad = mu * a * rgF + (1.0 - mu) * beta * b * rgG
        secant = rgrad if blend else rgG
        if 1 <= k <= k1 and M_prev is not None and rg_prev is not None:
            s_l = spd_bb_step(M_prev, Mk, rg_prev, secant, bb_lo, bb_hi, bb_rule)
        else:
            s_l = lr * beta * b
        M_prev, rg_prev = Mk, secant
        if blend:
            step = -s_l * rgrad
        else:
            step = -(mu * lr * a) * rgF - (1.0 - mu) * s_l * rgG
        snorm = spd.inner(Mk, step, step).sqrt().item()
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * snorm
        if snorm <= tol:
            break
        if create_graph:
            Mk = spd.retr(Mk, step)
        else:
            with torch.no_grad():
                Mk = spd.retr(Mk, step)
            Mk.requires_grad_(True)
        used += 1
    return Mk, used


def adarhd_inner(prob, W: torch.Tensor, M0: torch.Tensor, b0: float = 2.0, steps: int = 200,
                 stop_rtol: float = 0.0, create_graph: bool = False,
                 manifold: Optional[geoopt.SymmetricPositiveDefinite] = None):
    spd = manifold if manifold is not None else geoopt.SymmetricPositiveDefinite()
    Mk = M0.detach().requires_grad_(True)
    b2 = b0 ** 2
    tol, used = 0.0, 0
    for i in range(steps):
        grad, = torch.autograd.grad(prob.inner_objective(Mk, W), Mk, create_graph=create_graph)
        rgrad = spd.egrad2rgrad(Mk, grad)
        gnorm = spd.inner(Mk, rgrad, rgrad).sqrt().item()
        if i == 0 and stop_rtol > 0.0:
            tol = stop_rtol * gnorm
        if gnorm <= tol:
            break
        b2 += gnorm ** 2
        step = -(1.0 / b2 ** 0.5) * rgrad
        if create_graph:
            Mk = spd.expmap(Mk, step)
        else:
            with torch.no_grad():
                Mk = spd.expmap(Mk, step)
            Mk.requires_grad_(True)
        used += 1
    return Mk, used


def rf2sa_inner(prob, W: torch.Tensor, y0: torch.Tensor, z0: Optional[torch.Tensor] = None,
                lr: float = 1e-4, steps: int = 200, lam: float = 1.0, create_graph: bool = False,
                manifold: Optional[geoopt.SymmetricPositiveDefinite] = None):
    spd = manifold if manifold is not None else geoopt.SymmetricPositiveDefinite()
    y = y0.detach().requires_grad_(True)
    z = (y0 if z0 is None else z0).detach().requires_grad_(True)
    for _ in range(steps):
        gz, = torch.autograd.grad(prob.inner_objective(z, W), z, create_graph=create_graph)
        gy_g, = torch.autograd.grad(prob.inner_objective(y, W), y, create_graph=create_graph)
        gy_f, = torch.autograd.grad(-prob.outer_objective(y, W), y, create_graph=create_graph)
        direction = lam * spd.egrad2rgrad(y, gy_g) + spd.egrad2rgrad(y, gy_f)
        if create_graph:
            z = spd.expmap(z, -lr * spd.egrad2rgrad(z, gz))
            y = spd.expmap(y, -(lr / lam) * direction)
        else:
            with torch.no_grad():
                z = spd.expmap(z, -lr * spd.egrad2rgrad(z, gz))
                y = spd.expmap(y, -(lr / lam) * direction)
            z.requires_grad_(True)
            y.requires_grad_(True)
    return y, z


def hypergrad_rf2sa(prob, W: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                    lam: float = 1.0) -> torch.Tensor:
    with torch.no_grad():
        G = prob.Y.T @ prob.Y
        cross = (y.inverse() - z.inverse()) @ W @ G
        return y @ prob.X.T @ prob.Y - 2.0 * lam * cross


def cg(hvp, b: torch.Tensor, steps: int = 20, tol: float = 1e-20) -> torch.Tensor:
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum()
    for _ in range(steps):
        Hp = hvp(p)
        alpha = rs / (p * Hp).sum()
        x = x + alpha * p
        r = r - alpha * Hp
        rs_next = (r * r).sum()
        if rs_next < tol:
            break
        p = r + (rs_next / rs) * p
        rs = rs_next
    return x


def neumann(hvp, b: torch.Tensor, steps: int = 20, alpha: float = 1e-3) -> torch.Tensor:
    p = b.clone()
    v = b.clone()
    for _ in range(steps):
        p = p - alpha * hvp(p)
        v = v + p
    return alpha * v


def lambda_max(hvp, like: torch.Tensor, iters: int = 20) -> torch.Tensor:
    gen = torch.Generator(device=like.device).manual_seed(POWER_SEED)
    v = torch.randn(like.shape, generator=gen, dtype=like.dtype, device=like.device)
    v = v / (v.norm() + 1e-30)
    for _ in range(iters):
        v = hvp(v)
        v = v / (v.norm() + 1e-30)
    return (v * hvp(v)).sum().clamp_min(1e-12)


def hypergrad_implicit(prob, W: torch.Tensor, M: torch.Tensor, solver: str = "cg",
                       steps: int = 20, alpha: Optional[float] = None):
    Md = M.detach().requires_grad_(True)
    dF_dM, dF_dW = torch.autograd.grad(prob.outer_objective(Md, W), (Md, W))
    grad_M, = torch.autograd.grad(prob.inner_objective(Md, W), Md, create_graph=True)

    def hvp(v):
        w, = torch.autograd.grad(grad_M, Md, grad_outputs=linalg.sym(v), retain_graph=True)
        return linalg.sym(w)

    b = linalg.sym(dF_dM)
    if solver == "cg":
        V_adj = cg(hvp, b, steps)
    else:
        if alpha is None:
            alpha = (1.0 / lambda_max(hvp, b)).item()
        V_adj = neumann(hvp, b, steps, alpha)
    residual = float((hvp(V_adj) - b).norm() / (b.norm() + 1e-30))
    cross, = torch.autograd.grad(grad_M, W, grad_outputs=V_adj, retain_graph=True)
    return dF_dW - cross, residual
