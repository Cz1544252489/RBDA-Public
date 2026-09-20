import random

import torch
import store
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_SEED = 2026

LABELS = {"cg": "implicit + CG", "cg_tik": "implicit + CG (Tikhonov)",
          "ns": "implicit + NS", "unroll": "iterative diff. (AD)",
          "rbda": "RBDA (aggregation + BB)", "rbda_nobb": "RBDA w/o BB",
          "adarhd": "AdaRHD inner", "rf2sa": "RF$^2$SA", "bda": "BDA",
          "ebda": "E-BDA (Euclidean)", "rbdaretr": "RBDA-retr"}
SHORT = {"cg": "CG", "cg_tik": "CG-Tik", "ns": "NS", "unroll": "AD", "rbda": "RBDA",
         "rbda_nobb": "RBDA w/o BB", "adarhd": "AdaRHD", "rf2sa": "RF$^2$SA", "bda": "BDA",
         "ebda": "E-BDA", "rbdaretr": "RBDA-retr"}
COLORS = {"cg": "#2a78d6", "ns": "#eb6834", "unroll": "#1baf7a", "rbda": "#eda100",
          "rbda_nobb": "#e87ba4", "adarhd": "#3d3d3d", "rf2sa": "#4a3aa7", "cg_tik": "#e34948",
          "bda": "#8a5a2b", "ebda": "#a0522d", "rbdaretr": "#00868b"}
QUARTILES = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)


def style_axes(ax):
    ax.grid(True, lw=0.4, color="#e6e6e2")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def new_figure(width=5.2, height=3.4, ncols=1):
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    return plt.subplots(1, ncols, figsize=(width * ncols, height))


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    store.publish(path)


def seed_list(root, n):
    rng = random.Random(root)
    seeds, seen = [], set()
    while len(seeds) < n:
        drawn = rng.randint(1, 2 ** 31 - 1)
        if drawn not in seen:
            seen.add(drawn)
            seeds.append(drawn)
    return seeds


def run_seeds(make_case, run_one, methods, n_seeds=10, key="hist", root_seed=ROOT_SEED,
              first=0, last=None):
    runs = {}
    seeds = seed_list(root_seed, n_seeds)
    stop = n_seeds if last is None else last
    for index in range(first, stop):
        seed = seeds[index]
        case = make_case(seed)
        for method in methods:
            record = run_one(case, method)
            runs["%d/%s" % (index, method)] = record
            print("seed %2d (%10d) %-10s %12.4f  %6.1f s"
                  % (index, seed, method, record[key][-1], record["times"][-1]), flush=True)
    return runs


def run_ablation(make_case, run_one, knob, grid, methods, seed, where="run", key="hist",
                 expand=None):
    runs = {}
    case = make_case(seed) if where == "run" else None
    for value in grid:
        settings = dict(expand[value]) if expand is not None else {knob: value}
        if where == "case":
            case = make_case(seed, **settings)
        for method in methods:
            record = run_one(case, method, **(settings if where == "run" else {}))
            runs["%s/%s" % (value, method)] = record
            print("%s=%-8s %-10s %12.4f  %6.1f s"
                  % (knob, value, method, record[key][-1], record["times"][-1]), flush=True)
    return runs


def plot_ablation(grid, panels, path, xlabel, logx=False):
    fig, axes = new_figure(width=4.6, height=3.4, ncols=len(panels))
    axes = axes if len(panels) > 1 else [axes]
    for ax, (ylabel, series, logy) in zip(axes, panels):
        for method, values in series.items():
            ax.plot(grid, values, marker="o", ms=3.5, lw=1.5,
                    color=COLORS[method], label=SHORT[method])
        style_axes(ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logx:
            ax.set_xscale("symlog", linthresh=min(v for v in grid if v > 0))
        if logy:
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7.5)
    save_figure(fig, path)


def seed_curves(runs, methods, n_seeds, key="hist", better="max"):
    curves = {}
    for method in methods:
        gaps, times = [], []
        for seed in range(n_seeds):
            values = [runs["%d/%s" % (seed, m)][key] for m in methods]
            if better == "max":
                ref = max(max(v) for v in values)
                gaps.append([ref - h for h in runs["%d/%s" % (seed, method)][key]])
            else:
                ref = min(min(v) for v in values)
                gaps.append([h - ref for h in runs["%d/%s" % (seed, method)][key]])
            times.append(runs["%d/%s" % (seed, method)]["times"])
        curves[method] = (torch.tensor(gaps, dtype=torch.float64),
                          torch.tensor(times, dtype=torch.float64))
    return curves


def report_seeds(curves, methods):
    print("%-10s %12s %12s %10s" % ("method", "gap mean", "gap std", "time"))
    for method in methods:
        gaps, times = curves[method]
        final = gaps[:, -1]
        print("%-10s %12.4f %12.4f %9.1f s"
              % (method, final.mean(), final.std(), times[:, -1].mean()))


def box_on_axis(ax, samples, ylabel, linthresh=1e-2):
    samples = {m: v for m, v in samples.items() if v}
    if not samples:
        style_axes(ax)
        ax.set_ylabel(ylabel)
        return
    order = sorted(samples, key=lambda m: sorted(samples[m])[len(samples[m]) // 2])
    data = [samples[method] for method in order]
    box = ax.boxplot(data, patch_artist=True, widths=0.6,
                     tick_labels=[SHORT[method] for method in order])
    ax.tick_params(axis="x", labelsize=8)
    for patch, method in zip(box["boxes"], order):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.35)
        patch.set_edgecolor(COLORS[method])
        patch.set_linewidth(1.2)
    for key in ("whiskers", "caps"):
        for line in box[key]:
            line.set_color("#8a8a80")
            line.set_linewidth(0.8)
    for line in box["medians"]:
        line.set_color("#3d3d38")
        line.set_linewidth(1.4)
    for flier in box["fliers"]:
        flier.set(marker="o", markersize=3, markerfacecolor="none", markeredgecolor="#8a8a80")
    if linthresh is not None:
        ax.set_yscale("symlog", linthresh=linthresh)
    style_axes(ax)
    ax.set_ylabel(ylabel)


def plot_seed_box(curves, methods, path, ylabel="final gap to the seed's best", linthresh=1e-2):
    fig, ax = new_figure(width=6.4, height=3.4)
    samples = {method: curves[method][0][:, -1].tolist() for method in methods}
    box_on_axis(ax, samples, ylabel, linthresh)
    save_figure(fig, path)


def plot_box_panels(panels, path, linthresh=1e-2):
    fig, axes = new_figure(width=5.6, height=3.4, ncols=len(panels))
    for ax, panel in zip(axes, panels):
        samples, ylabel = panel[0], panel[1]
        scale = panel[2] if len(panel) > 2 else linthresh
        box_on_axis(ax, samples, ylabel, scale)
    save_figure(fig, path)


def plot_seed_band(curves, methods, path, ylabel="gap to best $F$ of the seed", log=False):
    fig, ax = new_figure()
    for method in methods:
        gaps, times = curves[method]
        lo, mid, hi = gaps.quantile(QUARTILES, dim=0)
        clock = times.median(dim=0).values
        ax.plot(clock, mid, color=COLORS[method], lw=1.6, label=LABELS[method])
        ax.fill_between(clock, lo, hi, color=COLORS[method], alpha=0.15, linewidth=0)
        if len(methods) <= 4:
            ax.annotate(SHORT[method], (clock[-1], mid[-1]), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8, color="#3d3d38")
    style_axes(ax)
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0.0)
    ax.set_xlabel("solver time (s)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save_figure(fig, path)
