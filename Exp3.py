import os
import time

import torch
import geoopt
import torchvision

import InnerSolver
import methods

METHODS = ("cg", "cg_tik", "ns", "unroll", "rbda", "rbda_nobb", "adarhd", "rf2sa")
LAM0 = 1.0
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATASETS = {"mnist": torchvision.datasets.MNIST,
            "fashion": torchvision.datasets.FashionMNIST,
            "kmnist": torchvision.datasets.KMNIST}


# ------------------------------------------------------------
# Few-shot meta-learning with a shared representation:
#
#   min_{W in St(784, r)} F(W, theta*(W))
#   F(W, theta) = mean_e CE(X_q^e W theta_e, y_q^e) + (mu2 / 2) ||theta||^2
#   theta*(W) in arg min_theta g(W, theta)
#   g(W, theta) = mean_e CE(X_s^e W theta_e, y_s^e) + (lam / 2) ||theta||^2
#
# One linear head theta_e per episode, stacked as a single tensor of shape
# (E, r + 1, n_way): the first r rows are the weights, the last row is the bias.
# At lam = 0 each episode has k_shot * n_way support samples against
# r * n_way + n_way head parameters, so the lower solution set is
# positive-dimensional and the problem is non-LLS on real data:
#   - outer variable: W on the Stiefel manifold, minimizing the query loss
#   - inner variable: the stacked heads, underdetermined by the support sets
#   - the query loss selects among the many heads that fit the support sets
# ------------------------------------------------------------

class Problem:
    def __init__(self, Xs, ys, Xq, yq, Xs_te, ys_te, Xq_te, yq_te, r=32, n_way=5,
                 lam=0.0, upper_l2=1e-4):
        self.Xs, self.ys, self.Xq, self.yq = Xs, ys, Xq, yq
        self.Xs_te, self.ys_te, self.Xq_te, self.yq_te = Xs_te, ys_te, Xq_te, yq_te
        self.r = r
        self.n_way = n_way
        self.lam = lam
        self.upper_l2 = upper_l2
        self.d = Xs.shape[2]
        self.episodes = Xs.shape[0]

    def logits(self, Z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return torch.einsum("esr,ern->esn", Z, theta[:, :self.r, :]) + theta[:, self.r, :][:, None, :]

    def cross_entropy(self, Z: torch.Tensor, theta: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(
            self.logits(Z, theta).reshape(-1, self.n_way), y.reshape(-1))

    def lower(self, W: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        loss = self.cross_entropy(self.Xs @ W, theta, self.ys)
        return loss + 0.5 * self.lam * theta.square().sum() if self.lam > 0.0 else loss

    def upper(self, W: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return (self.cross_entropy(self.Xq @ W, theta, self.yq)
                + 0.5 * self.upper_l2 * theta.square().sum())

    def accuracy(self, W: torch.Tensor, theta: torch.Tensor) -> float:
        with torch.no_grad():
            pred = self.logits(self.Xq @ W, theta).argmax(dim=-1)
            return float((pred == self.yq).to(torch.get_default_dtype()).mean())

    def lipschitz(self, W: torch.Tensor, theta: torch.Tensor, iters=20) -> float:
        theta_d = theta.detach().requires_grad_(True)
        grad, = torch.autograd.grad(self.lower(W.detach(), theta_d), theta_d, create_graph=True)

        def hvp(v):
            out, = torch.autograd.grad(grad, theta_d, grad_outputs=v, retain_graph=True)
            return out

        return float(InnerSolver.lambda_max(hvp, theta_d, iters))

    def theta0(self, seed=0) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        theta = 0.01 * torch.randn(self.episodes, self.r + 1, self.n_way, generator=gen)
        theta[:, self.r, :] = 0.0
        return theta.to(self.Xs.device)

    def test_accuracy(self, W: torch.Tensor, eta_y=0.5, steps=100, seed=0) -> float:
        episodes = self.Xs_te.shape[0]
        gen = torch.Generator().manual_seed(seed)
        theta = 0.01 * torch.randn(episodes, self.r + 1, self.n_way, generator=gen)
        theta[:, self.r, :] = 0.0
        theta = theta.to(W.device).requires_grad_(True)
        Zs, Zq = self.Xs_te @ W.detach(), self.Xq_te @ W.detach()
        for _ in range(steps):
            logits = self.logits(Zs, theta).reshape(-1, self.n_way)
            loss = torch.nn.functional.cross_entropy(logits, self.ys_te.reshape(-1))
            grad, = torch.autograd.grad(loss, theta)
            with torch.no_grad():
                theta = theta - eta_y * grad
            theta.requires_grad_(True)
        with torch.no_grad():
            pred = self.logits(Zq, theta).argmax(dim=-1)
            return float((pred == self.yq_te).to(torch.get_default_dtype()).mean())


def episodes_from(split, n_ep, n_way, k_shot, q_query, gen):
    X = split.data.to(torch.get_default_dtype()).div(255).reshape(len(split.data), -1)
    y = split.targets
    by_class = [torch.nonzero(y == c).squeeze(1) for c in range(10)]
    Xs, ys, Xq, yq = [], [], [], []
    for _ in range(n_ep):
        classes = torch.randperm(10, generator=gen)[:n_way].tolist()
        sx, sy, qx, qy = [], [], [], []
        for j, c in enumerate(classes):
            idx = by_class[c][torch.randperm(len(by_class[c]), generator=gen)[:k_shot + q_query]]
            sx.append(X[idx[:k_shot]])
            sy.append(torch.full((k_shot,), j, dtype=torch.long))
            qx.append(X[idx[k_shot:]])
            qy.append(torch.full((q_query,), j, dtype=torch.long))
        Xs.append(torch.cat(sx))
        ys.append(torch.cat(sy))
        Xq.append(torch.cat(qx))
        yq.append(torch.cat(qy))
    return torch.stack(Xs), torch.stack(ys), torch.stack(Xq), torch.stack(yq)


def make_case(seed, n_train_ep=20, n_test_ep=50, r=32, n_way=5, k_shot=1, q_query=15,
              lam=0.0, dataset="mnist", device=None):
    factory = DATASETS[dataset]
    train_split = factory(DATA_ROOT, train=True, download=True)
    test_split = factory(DATA_ROOT, train=False, download=True)
    gen = torch.Generator().manual_seed(seed)
    train = episodes_from(train_split, n_train_ep, n_way, k_shot, q_query, gen)
    test = episodes_from(test_split, n_test_ep, n_way, k_shot, q_query, gen)
    prob = Problem(*train, *test, r=r, n_way=n_way, lam=lam)
    W0, _ = torch.linalg.qr(torch.randn(prob.d, r, generator=gen,
                                        dtype=torch.get_default_dtype()))
    theta0 = prob.theta0(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, value in vars(prob).items():
        if torch.is_tensor(value):
            setattr(prob, name, value.to(device))
    return prob, W0.to(device), theta0.to(device)


def lower_solve(prob, W, theta0, eta_y=0.5, steps=100, stop_rtol=1e-3, create_graph=False):
    theta = theta0.detach().requires_grad_(True)
    tol, used = 0.0, 0
    for k in range(steps):
        grad, = torch.autograd.grad(prob.lower(W, theta), theta, create_graph=create_graph)
        norm = float(grad.detach().norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        step = -eta_y * InnerSolver.weights(k)[1] * grad
        if create_graph:
            theta = theta + step
        else:
            with torch.no_grad():
                theta = theta + step
            theta.requires_grad_(True)
        used += 1
        if not torch.isfinite(theta).all():
            break
    return theta, used


def aggregated_inner(prob, W, theta0, eta_y=0.5, steps=100, mu=0.7, bb_frac=0.5,
                     bb_lo=1e-4, bb_hi=10.0, bb_rule="bb2", stop_rtol=1e-3):
    theta = theta0.detach().requires_grad_(True)
    k1 = int(bb_frac * steps)
    theta_prev, grad_prev = None, None
    tol, used = 0.0, 0
    for k in range(steps):
        a, b = InnerSolver.weights(k)
        gf, = torch.autograd.grad(prob.lower(W, theta), theta, create_graph=True)
        gF, = torch.autograd.grad(prob.upper(W, theta), theta, create_graph=True)
        blended = (1.0 - mu) * b * gf + mu * a * gF
        if 1 <= k <= k1 and theta_prev is not None and grad_prev is not None:
            s_l = InnerSolver.euclid_bb_step(theta_prev, theta, grad_prev, blended,
                                             bb_lo, bb_hi, bb_rule)
        else:
            s_l = eta_y * b
        theta_prev, grad_prev = theta, blended
        norm = float(blended.detach().norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        theta = theta - s_l * blended
        used += 1
        if not torch.isfinite(theta).all():
            break
    return theta, used


def adarhd_lower(prob, W, theta0, b0=2.0, steps=100, stop_rtol=1e-3):
    theta = theta0.detach().requires_grad_(True)
    b2 = b0 ** 2
    tol, used = 0.0, 0
    for k in range(steps):
        grad, = torch.autograd.grad(prob.lower(W, theta), theta)
        norm = float(grad.norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        b2 += norm ** 2
        with torch.no_grad():
            theta = theta - (1.0 / b2 ** 0.5) * grad
        theta.requires_grad_(True)
        used += 1
        if not torch.isfinite(theta).all():
            break
    return theta, used


def rf2sa_lower(prob, W, y0, z0, eta_y=0.5, steps=100, lam=1.0):
    y = y0.detach().requires_grad_(True)
    z = z0.detach().requires_grad_(True)
    alpha = eta_y / lam
    for _ in range(steps):
        gz, = torch.autograd.grad(prob.lower(W, z), z)
        gy_g, = torch.autograd.grad(prob.lower(W, y), y)
        gy_f, = torch.autograd.grad(prob.upper(W, y), y)
        with torch.no_grad():
            z = z - eta_y * gz
            y = y - alpha * (lam * gy_g + gy_f)
        z.requires_grad_(True)
        y.requires_grad_(True)
        if not (torch.isfinite(y).all() and torch.isfinite(z).all()):
            break
    return y, z


def hypergrad_implicit(prob, W, theta, solver="cg", steps=20, tikhonov=0.0):
    theta_d = theta.detach().requires_grad_(True)
    upper = prob.upper(W, theta_d)
    dF_dtheta, dF_dW = torch.autograd.grad(upper, (theta_d, W))
    grad_lower, = torch.autograd.grad(prob.lower(W, theta_d), theta_d, create_graph=True)

    def curvature(v):
        out, = torch.autograd.grad(grad_lower, theta_d, grad_outputs=v, retain_graph=True)
        return out

    if tikhonov > 0.0:
        shift = tikhonov * float(InnerSolver.lambda_max(curvature, dF_dtheta))

        def hvp(v):
            return curvature(v) + shift * v
    else:
        hvp = curvature

    if solver == "cg":
        v_adj = InnerSolver.cg(hvp, dF_dtheta, steps)
    else:
        alpha = (1.0 / InnerSolver.lambda_max(hvp, dF_dtheta)).item()
        v_adj = InnerSolver.neumann(hvp, dF_dtheta, steps, alpha)
    cross, = torch.autograd.grad(grad_lower, W, grad_outputs=v_adj, retain_graph=True)
    return dF_dW - cross


def run_outer(prob, W0, theta0, method, outer_steps=100, eta_x=1.0, eta_y=0.5, inner_cap=100,
              mu=0.7, bb_frac=0.5, cg_steps=20, ns_steps=20, tikhonov=1e-2,
              adarhd_tik=0.0, stop_rtol=0.0,
              implicit_mult=4, a0=2.0, b0=2.0,
              lam0=LAM0, lam_p=1.0 / 3.0, xi=2.0, bb_cap_over_l=1.0, test_steps=100, test_every=5):
    stiefel = geoopt.EuclideanStiefel()
    Wk = W0.detach().clone()
    theta = theta0.detach().clone()
    z_head = theta0.detach().clone()
    a2 = a0 ** 2
    lam = lam0
    bb_hi = bb_cap_over_l / prob.lipschitz(Wk, theta)
    upper, accuracy, times, inner_used = [], [], [], []
    test_curve, test_at = [], []
    clock, diverged = 0.0, False
    for k in range(outer_steps + 1):
        with torch.no_grad():
            upper.append(float(prob.upper(Wk, theta)))
            accuracy.append(prob.accuracy(Wk, theta))
            times.append(clock)
        if k % test_every == 0 or k == outer_steps:
            test_curve.append(prob.test_accuracy(Wk, eta_y=eta_y, steps=test_steps))
            test_at.append(k)
        if k == outer_steps:
            break
        t0 = time.perf_counter()
        Wg = Wk.detach().requires_grad_(True)
        g = torch.zeros_like(Wk)
        used = inner_cap
        try:
            if method in ("cg", "cg_tik", "ns"):
                theta, used = lower_solve(prob, Wg, theta, eta_y=eta_y,
                                       steps=implicit_mult * inner_cap, stop_rtol=stop_rtol)
                theta = theta.detach()
                g = hypergrad_implicit(prob, Wg, theta,
                                       solver="ns" if method == "ns" else "cg",
                                       steps=ns_steps if method == "ns" else cg_steps,
                                       tikhonov=tikhonov if method == "cg_tik" else 0.0)
            elif method == "unroll":
                theta, used = lower_solve(prob, Wg, theta, eta_y=eta_y, steps=inner_cap,
                                       stop_rtol=stop_rtol, create_graph=True)
                g, = torch.autograd.grad(prob.upper(Wg, theta), Wg)
                theta = theta.detach()
            elif method == "adarhd":
                theta, used = adarhd_lower(prob, Wg, theta, b0=b0, steps=implicit_mult * inner_cap,
                                        stop_rtol=stop_rtol)
                theta = theta.detach()
                g = hypergrad_implicit(prob, Wg, theta, solver="cg", steps=cg_steps,
                                       tikhonov=adarhd_tik)
            elif method == "rf2sa":
                lam = lam0 * (1.0 + k) ** lam_p
                theta, z_head = rf2sa_lower(prob, Wg, theta, z_head, eta_y=eta_y, steps=inner_cap,
                                            lam=lam)
                theta, z_head = theta.detach(), z_head.detach()
                gF, = torch.autograd.grad(prob.upper(Wg, theta), Wg)
                gy, = torch.autograd.grad(prob.lower(Wg, theta), Wg)
                gz, = torch.autograd.grad(prob.lower(Wg, z_head), Wg)
                g = gF + lam * (gy - gz)
            else:
                theta, used = aggregated_inner(prob, Wg, theta, eta_y=eta_y, steps=inner_cap, mu=mu,
                                            bb_frac=bb_frac if method == "rbda" else 0.0,
                                            bb_hi=bb_hi, stop_rtol=stop_rtol)
                g, = torch.autograd.grad(prob.upper(Wg, theta), Wg)
                theta = theta.detach()
            finite = bool(torch.isfinite(g).all() and torch.isfinite(theta).all())
        except RuntimeError:
            finite = False
        if not finite:
            clock += time.perf_counter() - t0
            diverged = True
            break
        inner_used.append(used)
        with torch.no_grad():
            rg = stiefel.egrad2rgrad(Wk, g)
            if method == "adarhd":
                a2 += float((rg * rg).sum())
                Wk = stiefel.retr(Wk, -(1.0 / a2 ** 0.5) * rg)
            elif method == "rf2sa":
                Wk = stiefel.retr(Wk, -(xi * eta_y / lam) * rg)
            else:
                Wk = stiefel.retr(Wk, -eta_x * rg)
        clock += time.perf_counter() - t0
    test_acc = test_curve[-1] if test_curve and not diverged else float("nan")
    return {"upper": upper, "train_acc": accuracy, "times": times,
            "test_curve": test_curve, "test_at": test_at, "inner_used": inner_used,
            "test_acc": test_acc, "diverged": diverged}


def run_one(case, method, outer_steps=100, inner_cap=100, test_every=5, **kwargs):
    prob, W0, theta0 = case
    run = run_outer(prob, W0, theta0, method, outer_steps=outer_steps, inner_cap=inner_cap,
                    test_every=test_every, **kwargs)
    for key, size in (("upper", outer_steps + 1), ("train_acc", outer_steps + 1),
                      ("times", outer_steps + 1), ("inner_used", outer_steps)):
        series = run[key]
        filler = series[-1] if series else float("nan")
        run[key] = series + [filler] * (size - len(series))
    marks = sorted(set(list(range(0, outer_steps + 1, test_every)) + [outer_steps]))
    run["test_curve"] = run["test_curve"] + [float("nan")] * (len(marks) - len(run["test_curve"]))
    run["test_at"] = marks
    return run


def report_inner(runs, method_names, n_seeds):
    print("%-10s %14s" % ("method", "inner steps"))
    for method in method_names:
        used = [u for seed in range(n_seeds) for u in runs["%d/%s" % (seed, method)]["inner_used"]]
        values = torch.tensor(used, dtype=torch.float64)
        print("%-10s %14.1f" % (method, values.mean()))


def report_accuracy(runs, method_names, n_seeds):
    print("%-10s %12s %12s %8s" % ("method", "test mean", "test std", "diverged"))
    for method in method_names:
        finals = [runs["%d/%s" % (seed, method)]["test_acc"] for seed in range(n_seeds)]
        bad = sum(runs["%d/%s" % (seed, method)]["diverged"] for seed in range(n_seeds))
        values = torch.tensor(finals, dtype=torch.float64)
        print("%-10s %12.4f %12.4f %8d" % (method, values.mean(), values.std(), bad))


def plot_trace(runs, method_names, path, seed=0):
    fig, axes = methods.new_figure(width=4.4, height=3.4, ncols=3)
    for method in method_names:
        run = runs["%d/%s" % (seed, method)]
        axes[0].plot(run["times"], run["upper"], color=methods.COLORS[method], lw=1.5,
                     label=methods.SHORT[method])
        marks = [run["times"][k] for k in run["test_at"]]
        axes[1].plot(marks, run["test_curve"], color=methods.COLORS[method], lw=1.5,
                     marker="o", ms=2.5, label=methods.SHORT[method])
        axes[2].plot(run["times"], run["train_acc"], color=methods.COLORS[method], lw=1.5,
                     label=methods.SHORT[method])
    for ax, ylabel in zip(axes, ("query loss on the training episodes",
                                 "meta-test accuracy",
                                 "query accuracy on the training episodes")):
        methods.style_axes(ax)
        ax.set_xlabel("solver time (s)")
        ax.set_ylabel(ylabel)
    axes[0].set_yscale("log")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    methods.save_figure(fig, path)


def plot_boxes(runs, method_names, n_seeds, path):
    gap, accuracy = {}, {}
    for method in method_names:
        finals, tests = [], []
        for seed in range(n_seeds):
            record = runs["%d/%s" % (seed, method)]
            best = min(min(runs["%d/%s" % (seed, m)]["upper"]) for m in method_names)
            finals.append(record["upper"][-1] - best)
            tests.append(record["test_acc"])
        gap[method] = finals
        accuracy[method] = tests
    methods.plot_box_panels([(gap, "final gap in the query loss", 1e-3),
                             (accuracy, "meta-test accuracy", None)], path)


def plot_accuracy(runs, method_names, n_seeds, path, key="test_curve"):
    fig, ax = methods.new_figure(width=6.0, height=3.6)
    for method in method_names:
        curves = torch.tensor([runs["%d/%s" % (seed, method)][key] for seed in range(n_seeds)],
                              dtype=torch.float64)
        lo, mid, hi = curves.quantile(methods.QUARTILES, dim=0)
        steps = torch.tensor(runs["0/%s" % method]["test_at"] if key == "test_curve"
                             else list(range(curves.shape[1])), dtype=torch.float64)
        peak = mid.max()
        label = "%s  (peak %.3f at %d)" % (methods.SHORT[method], peak,
                                           int(steps[int(mid.argmax())]))
        ax.plot(steps, mid, color=methods.COLORS[method], lw=1.6, label=label)
        ax.fill_between(steps, lo, hi, color=methods.COLORS[method], alpha=0.15, linewidth=0)
    methods.style_axes(ax)
    ax.set_xlabel("outer iteration")
    ax.set_ylabel("meta-test accuracy")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    methods.save_figure(fig, path)
