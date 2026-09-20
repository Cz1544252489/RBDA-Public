import os
import time

import torch
import torchvision

import InnerSolver
import methods

METHODS = ("cg", "ns", "unroll", "rbda", "rbda_nobb", "adarhd", "rf2sa", "bda")
BDA_ALPHA0 = 1.0
BDA_ALPHA_EXP = 1.0
BDA_MU = 0.5
LAM0 = 1.0
BOX = 8.0
HEAD_SEED = 0
DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATASETS = {"mnist": torchvision.datasets.MNIST,
            "fashion": torchvision.datasets.FashionMNIST,
            "kmnist": torchvision.datasets.KMNIST}


# ------------------------------------------------------------
# Data hyper-cleaning on an MNIST-family dataset:
#
#   min_{x in [-8, 8]^n} F(y*(x))
#   F(y)        = CE(X_val y, y_val) + (mu2 / 2) ||y||^2
#   y*(x) in arg min_y f(x, y)
#   f(x, y)     = sum_i sigmoid(x_i) CE(y; u_i, v_i) / sum_i sigmoid(x_i)
#
# The lower variable y = (W, b) is a linear softmax head, stacked as a single
# tensor of shape (d + 1, n_class) whose last row is the bias, so the flat
# manifold is R^7850 and the identity retraction applies. The upper variable is
# one weight per training sample. Half of the training labels are replaced by a
# wrong class, and the upper level has to find them.
#
# The lower level carries no regularizer, so it is convex but nowhere strongly
# convex: its Hessian is exactly singular along the softmax gauge
# (W, b) -> (W + v 1^T, b + beta 1) and near-singular along the directions that
# the weighted samples determine only weakly. The LLS premise behind the
# implicit estimators therefore fails on real data rather than by construction.
#
# F does not depend on x, so the direct partial derivative dF/dx vanishes and
# the whole hypergradient comes from the indirect term. The implicit branches
# below use that fact instead of asking autograd for a gradient that is None.
# ------------------------------------------------------------


class Problem:
    def __init__(self, Xtr, ytr, Xval, yval, Xte, yte, noisy, n_class=10, upper_l2=1e-4):
        self.Xtr, self.ytr = Xtr, ytr
        self.Xval, self.yval = Xval, yval
        self.Xte, self.yte = Xte, yte
        self.noisy = noisy
        self.n_class = n_class
        self.upper_l2 = upper_l2
        self.d = Xtr.shape[1]
        self.n = Xtr.shape[0]

    def logits(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return X @ y[:self.d] + y[self.d]

    def lower(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        weight = torch.sigmoid(x)
        per = torch.nn.functional.cross_entropy(
            self.logits(self.Xtr, y), self.ytr, reduction="none")
        return (weight * per).sum() / (weight.sum() + 1e-8)

    def upper(self, y: torch.Tensor) -> torch.Tensor:
        return (torch.nn.functional.cross_entropy(self.logits(self.Xval, y), self.yval)
                + 0.5 * self.upper_l2 * y.square().sum())

    def val_loss(self, y: torch.Tensor) -> float:
        with torch.no_grad():
            return float(torch.nn.functional.cross_entropy(
                self.logits(self.Xval, y), self.yval))

    def accuracy(self, y: torch.Tensor, split="test") -> float:
        X, target = (self.Xte, self.yte) if split == "test" else (self.Xval, self.yval)
        with torch.no_grad():
            pred = self.logits(X, y).argmax(dim=-1)
            return float((pred == target).to(torch.get_default_dtype()).mean())

    def weight_gap(self, x: torch.Tensor) -> float:
        with torch.no_grad():
            weight = torch.sigmoid(x)
            return float(weight[~self.noisy].mean() - weight[self.noisy].mean())

    def lipschitz(self, x: torch.Tensor, y: torch.Tensor, iters=20) -> float:
        y_d = y.detach().requires_grad_(True)
        grad, = torch.autograd.grad(self.lower(x.detach(), y_d), y_d, create_graph=True)

        def hvp(v):
            out, = torch.autograd.grad(grad, y_d, grad_outputs=v, retain_graph=True)
            return out

        return float(InnerSolver.lambda_max(hvp, y_d, iters))

    def head0(self) -> torch.Tensor:
        gen = torch.Generator().manual_seed(HEAD_SEED)
        head = 0.01 * torch.randn(self.d + 1, self.n_class, generator=gen)
        head[self.d] = 0.0
        return head.to(dtype=self.Xtr.dtype, device=self.Xtr.device)

    def x0(self) -> torch.Tensor:
        return torch.zeros(self.n, dtype=self.Xtr.dtype, device=self.Xtr.device)


def make_case(seed, dataset="mnist", n_train=5000, n_val=5000, n_test=60000, noise=0.5,
              device=None):
    factory = DATASETS[dataset]
    train_split = factory(DATA_ROOT, train=True, download=True)
    test_split = factory(DATA_ROOT, train=False, download=True)
    raw = torch.cat([train_split.data, test_split.data])
    X = raw.to(torch.get_default_dtype()).div(255).reshape(len(raw), -1)
    y = torch.cat([train_split.targets, test_split.targets])
    n_class = int(y.max()) + 1
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(X), generator=gen)
    tr, val = order[:n_train], order[n_train:n_train + n_val]
    te = order[n_train + n_val:][:n_test]
    ytr = y[tr].clone()
    n_bad = int(noise * n_train)
    pos = torch.randperm(n_train, generator=gen)[:n_bad]
    shift = torch.randint(1, n_class, (n_bad,), generator=gen)
    ytr[pos] = (ytr[pos] + shift) % n_class
    noisy = torch.zeros(n_train, dtype=torch.bool)
    noisy[pos] = True
    prob = Problem(X[tr], ytr, X[val], y[val], X[te], y[te], noisy, n_class=n_class)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, value in vars(prob).items():
        if torch.is_tensor(value):
            setattr(prob, name, value.to(device))
    return prob, prob.x0(), prob.head0()


def lower_solve(prob, x, y0, eta_y=0.1, steps=800, stop_rtol=1e-3, create_graph=False):
    y = y0.detach().requires_grad_(True)
    tol, used = 0.0, 0
    for k in range(steps):
        grad, = torch.autograd.grad(prob.lower(x, y), y, create_graph=create_graph)
        norm = float(grad.detach().norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        step = -eta_y * InnerSolver.weights(k)[1] * grad
        if create_graph:
            y = y + step
        else:
            with torch.no_grad():
                y = y + step
            y.requires_grad_(True)
        used += 1
        if not torch.isfinite(y).all():
            break
    return y, used


def aggregated_inner(prob, x, y0, eta_y=0.1, steps=200, mu=0.7, bb_frac=0.5,
                     alpha0=InnerSolver.ALPHA0, alpha_exp=InnerSolver.ALPHA_EXP,
                     bb_lo=1e-4, bb_hi=10.0, bb_rule="bb2", stop_rtol=1e-3):
    y = y0.detach().requires_grad_(True)
    k1 = int(bb_frac * steps)
    y_prev, grad_prev = None, None
    tol, used = 0.0, 0
    for k in range(steps):
        a, b = InnerSolver.weights(k, alpha0, alpha_exp)
        gf, = torch.autograd.grad(prob.lower(x, y), y, create_graph=True)
        gF, = torch.autograd.grad(prob.upper(y), y, create_graph=True)
        blended = (1.0 - mu) * b * gf + mu * a * gF
        if 1 <= k <= k1 and y_prev is not None and grad_prev is not None:
            s_l = InnerSolver.euclid_bb_step(y_prev, y, grad_prev, blended,
                                             bb_lo, bb_hi, bb_rule)
        else:
            s_l = eta_y * b
        y_prev, grad_prev = y, blended
        norm = s_l * float(blended.detach().norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        y = y - s_l * blended
        used += 1
        if not torch.isfinite(y).all():
            break
    return y, used


def adarhd_lower(prob, x, y0, b0=0.1, steps=800, stop_rtol=1e-3):
    y = y0.detach().requires_grad_(True)
    b2 = b0 ** 2
    tol, used = 0.0, 0
    for k in range(steps):
        grad, = torch.autograd.grad(prob.lower(x, y), y)
        norm = float(grad.norm())
        if k == 0 and stop_rtol > 0.0:
            tol = stop_rtol * norm
        if norm <= tol:
            break
        b2 += norm ** 2
        with torch.no_grad():
            y = y - (1.0 / b2 ** 0.5) * grad
        y.requires_grad_(True)
        used += 1
        if not torch.isfinite(y).all():
            break
    return y, used


def rf2sa_lower(prob, x, y0, z0, eta_y=0.1, steps=200, lam=1.0):
    y = y0.detach().requires_grad_(True)
    z = z0.detach().requires_grad_(True)
    alpha = eta_y / lam
    for _ in range(steps):
        gz, = torch.autograd.grad(prob.lower(x, z), z)
        gy_g, = torch.autograd.grad(prob.lower(x, y), y)
        gy_f, = torch.autograd.grad(prob.upper(y), y)
        with torch.no_grad():
            z = z - eta_y * gz
            y = y - alpha * (lam * gy_g + gy_f)
        z.requires_grad_(True)
        y.requires_grad_(True)
        if not (torch.isfinite(y).all() and torch.isfinite(z).all()):
            break
    return y, z


def hypergrad_implicit(prob, x, y, solver="cg", steps=20):
    y_d = y.detach().requires_grad_(True)
    dF_dy, = torch.autograd.grad(prob.upper(y_d), y_d)
    grad_lower, = torch.autograd.grad(prob.lower(x, y_d), y_d, create_graph=True)

    def curvature(v):
        out, = torch.autograd.grad(grad_lower, y_d, grad_outputs=v, retain_graph=True)
        return out

    if solver == "cg":
        v_adj = InnerSolver.cg(curvature, dF_dy, steps)
    else:
        alpha = (1.0 / InnerSolver.lambda_max(curvature, dF_dy)).item()
        v_adj = InnerSolver.neumann(curvature, dF_dy, steps, alpha)
    cross, = torch.autograd.grad(grad_lower, x, grad_outputs=v_adj, retain_graph=True)
    return -cross


def run_outer(prob, x0, y0, method, outer_steps=100, eta_x=300.0, eta_y=0.1, inner_cap=200,
              mu=0.7, bb_frac=0.5, alpha_exp=InnerSolver.ALPHA_EXP,
              cg_steps=20, ns_steps=20, stop_rtol=0.0, implicit_mult=4,
              a0=0.1, b0=0.1, lam0=LAM0, lam_p=1.0 / 3.0, xi=3000.0, bb_cap_over_l=1.0,
              record_every=1):
    xk = x0.detach().clone()
    y = y0.detach().clone()
    z_head = y0.detach().clone()
    a2 = a0 ** 2
    lam = lam0
    bb_hi = bb_cap_over_l / prob.lipschitz(xk, y)
    val_loss, test_acc, val_acc, gaps, times, inner_used = [], [], [], [], [], []
    clock, diverged = 0.0, False
    for k in range(outer_steps + 1):
        if k % record_every == 0 or k == outer_steps:
            val_loss.append(prob.val_loss(y))
            test_acc.append(prob.accuracy(y, "test"))
            val_acc.append(prob.accuracy(y, "val"))
            gaps.append(prob.weight_gap(xk))
            times.append(clock)
        if k == outer_steps:
            break
        t0 = time.perf_counter()
        xg = xk.detach().requires_grad_(True)
        g = torch.zeros_like(xk)
        used = 0
        try:
            if method in ("cg", "ns"):
                y, used = lower_solve(prob, xg, y, eta_y=eta_y, steps=implicit_mult * inner_cap,
                                      stop_rtol=stop_rtol)
                y = y.detach()
                g = hypergrad_implicit(prob, xg, y, solver=method,
                                       steps=ns_steps if method == "ns" else cg_steps)
            elif method == "unroll":
                y, used = lower_solve(prob, xg, y, eta_y=eta_y, steps=inner_cap,
                                      stop_rtol=stop_rtol, create_graph=True)
                g, = torch.autograd.grad(prob.upper(y), xg)
                y = y.detach()
            elif method == "adarhd":
                y, used = adarhd_lower(prob, xg, y, b0=b0, steps=implicit_mult * inner_cap,
                                       stop_rtol=stop_rtol)
                y = y.detach()
                g = hypergrad_implicit(prob, xg, y, solver="cg", steps=cg_steps)
            elif method == "rf2sa":
                lam = lam0 * (1.0 + k) ** lam_p
                y, z_head = rf2sa_lower(prob, xg, y, z_head, eta_y=eta_y, steps=inner_cap, lam=lam)
                used = inner_cap
                gy, = torch.autograd.grad(prob.lower(xg, y), xg)
                gz, = torch.autograd.grad(prob.lower(xg, z_head), xg)
                y, z_head = y.detach(), z_head.detach()
                g = lam * (gy - gz)
            elif method == "bda":
                y, used = aggregated_inner(prob, xg, y, eta_y=eta_y, steps=inner_cap, mu=BDA_MU,
                                           bb_frac=0.0, alpha0=BDA_ALPHA0,
                                           alpha_exp=BDA_ALPHA_EXP, stop_rtol=stop_rtol)
                g, = torch.autograd.grad(prob.upper(y), xg)
                y = y.detach()
            else:
                y, used = aggregated_inner(prob, xg, y, eta_y=eta_y, steps=inner_cap, mu=mu,
                                           bb_frac=bb_frac if method == "rbda" else 0.0,
                                           alpha_exp=alpha_exp, bb_hi=bb_hi,
                                           stop_rtol=stop_rtol)
                g, = torch.autograd.grad(prob.upper(y), xg)
                y = y.detach()
            finite = bool(torch.isfinite(g).all() and torch.isfinite(y).all())
        except RuntimeError:
            finite = False
        if not finite:
            clock += time.perf_counter() - t0
            diverged = True
            break
        inner_used.append(used)
        with torch.no_grad():
            if method == "adarhd":
                a2 += float((g * g).sum())
                xk = xk - (1.0 / a2 ** 0.5) * g
            elif method == "rf2sa":
                xk = xk - (xi * eta_y / lam) * g
            else:
                xk = xk - eta_x * g
            xk = xk.clamp(-BOX, BOX)
        clock += time.perf_counter() - t0
    return {"val_loss": val_loss, "test_acc": test_acc, "val_acc": val_acc,
            "weight_gap": gaps, "times": times, "inner_used": inner_used,
            "final_test": test_acc[-1] if test_acc else float("nan"),
            "final_val": val_acc[-1] if val_acc else float("nan"),
            "diverged": diverged}


def run_one(case, method, outer_steps=100, inner_cap=200, record_every=1, **kwargs):
    prob, x0, y0 = case
    run = run_outer(prob, x0, y0, method, outer_steps=outer_steps, inner_cap=inner_cap,
                    record_every=record_every, **kwargs)
    marks = sorted(set(list(range(0, outer_steps + 1, record_every)) + [outer_steps]))
    for key in ("val_loss", "test_acc", "val_acc", "weight_gap", "times"):
        series = run[key]
        filler = series[-1] if series else float("nan")
        run[key] = series + [filler] * (len(marks) - len(series))
    run["at"] = marks
    return run


def report_accuracy(runs, method_names, n_seeds):
    print("%-10s %16s %16s %10s %8s"
          % ("method", "test acc", "val acc", "time", "diverged"))
    for method in method_names:
        tests = torch.tensor([runs["%d/%s" % (s, method)]["final_test"] for s in range(n_seeds)],
                             dtype=torch.float64)
        vals = torch.tensor([runs["%d/%s" % (s, method)]["final_val"] for s in range(n_seeds)],
                            dtype=torch.float64)
        clock = torch.tensor([runs["%d/%s" % (s, method)]["times"][-1] for s in range(n_seeds)],
                             dtype=torch.float64)
        bad = sum(runs["%d/%s" % (s, method)]["diverged"] for s in range(n_seeds))
        print("%-10s %8.4f +- %.4f %8.4f +- %.4f %8.1f s %8d"
              % (method, tests.mean(), tests.std(), vals.mean(), vals.std(), clock.mean(), bad))


def report_inner(runs, method_names, n_seeds):
    print("%-10s %14s %14s" % ("method", "inner steps", "weight gap"))
    for method in method_names:
        used = [u for s in range(n_seeds) for u in runs["%d/%s" % (s, method)]["inner_used"]]
        gaps = [runs["%d/%s" % (s, method)]["weight_gap"][-1] for s in range(n_seeds)]
        steps = torch.tensor(used, dtype=torch.float64)
        gap = torch.tensor(gaps, dtype=torch.float64)
        print("%-10s %14.1f %14.4f" % (method, steps.mean(), gap.mean()))


def plot_boxes(runs, method_names, n_seeds, path):
    test, val = {}, {}
    for method in method_names:
        test[method] = [runs["%d/%s" % (s, method)]["final_test"] for s in range(n_seeds)]
        val[method] = [runs["%d/%s" % (s, method)]["final_val"] for s in range(n_seeds)]
    methods.plot_box_panels([(test, "test accuracy", None),
                             (val, "validation accuracy", None)], path)


def plot_runs(runs, method_names, path, seed=0, third="val_acc"):
    fig, axes = methods.new_figure(width=4.4, height=3.4, ncols=3)
    labels = {"val_acc": "validation accuracy", "weight_gap": "cleaning signal"}
    panels = (("val_loss", "validation loss"), ("test_acc", "test accuracy"),
              (third, labels[third]))
    for ax, (key, ylabel) in zip(axes, panels):
        for method in method_names:
            record = runs["%d/%s" % (seed, method)]
            ax.plot(record["times"], record[key], color=methods.COLORS[method], lw=1.5,
                    label=methods.SHORT[method])
        methods.style_axes(ax)
        ax.set_xlabel("solver time (s)")
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
    methods.save_figure(fig, path)
