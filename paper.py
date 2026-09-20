import argparse
import glob
import json
import math
import os
import statistics
from typing import Any, Optional

import torch

import Exp1
import Exp2
import Exp3
import Exp4
import collect
import main
import methods

Runs = dict[str, dict[str, Any]]
Meta = dict[str, Any]

MAIN_METHODS = {
    "exp1": ("cg", "ns", "unroll", "rbda", "adarhd", "rf2sa"),
    "exp2": ("cg", "ns", "unroll", "rbda", "adarhd", "rf2sa"),
    "exp3": ("cg", "cg_tik", "ns", "unroll", "rbda", "adarhd", "rf2sa"),
    "exp4": ("cg", "ns", "unroll", "rf2sa", "adarhd", "bda", "rbda"),
}
DATASETS = ("mnist", "fashion", "kmnist")
TOLS = (1e-2, 1e-3)
SELECTION_SEED = methods.seed_list(methods.ROOT_SEED, 1)[0]


def newest(pattern: str, logs: str) -> str:
    found = sorted(glob.glob(os.path.join(logs, "**", pattern), recursive=True),
                   key=os.path.basename)
    if not found:
        raise SystemExit("no file matching %s under %s" % (pattern, logs))
    return found[-1]


def load(path: str) -> tuple[Runs, Meta]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data, data.pop("meta")


def formal(experiment: str, logs: str, dataset: Optional[str] = None) -> tuple[Runs, Meta, str]:
    if dataset is None and experiment in ("exp3", "exp4"):
        dataset = "mnist"
    stem = collect.stem_of(experiment, dataset)
    path = newest("%s_seeds_2*.json" % stem, logs)
    runs, meta = load(path)
    return runs, meta, path


def ablation(group: str, logs: str) -> tuple[Runs, Meta, str]:
    path = newest("abl_%s_*.json" % group, logs)
    runs, meta = load(path)
    return runs, meta, path


def ms(values: list[float], digits: int = 4) -> str:
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return "%.*f +- %.*f" % (digits, statistics.mean(values), digits, spread)


def sci(values: list[float]) -> str:
    mean = statistics.mean(values)
    exponent = math.floor(math.log10(mean))
    scale = 10.0 ** exponent
    return "(%.1f +- %.1f)e%d" % (mean / scale, statistics.stdev(values) / scale, exponent)


def hit(record: dict[str, Any], tol: float) -> Optional[int]:
    ref = record["ref"]
    gaps = [(ref - value) / abs(ref) for value in record["hist"]]
    return next((i for i, gap in enumerate(gaps) if gap <= tol), None)


def per_seed(runs: Runs, n_seeds: int, method: str, key: str, last: bool = True) -> list[float]:
    values = [runs["%d/%s" % (seed, method)][key] for seed in range(n_seeds)]
    return [value[-1] if last and isinstance(value, list) else value for value in values]


def wins(runs: Runs, n_seeds: int, a: str, b: str, key: str, larger: bool) -> int:
    x, y = per_seed(runs, n_seeds, a, key), per_seed(runs, n_seeds, b, key)
    return sum((u > v) if larger else (u < v) for u, v in zip(x, y))


def source(label: str, path: str, meta: Meta) -> None:
    commits = [b.get("commit", "?") for b in meta.get("batches", [])] or [meta.get("commit", "?")]
    print("\n## %s  <- %s  (%d seeds, commit %s)" % (label, os.path.basename(path), meta["seeds"],
                                                    " / ".join(sorted(set(commits)))))


def table_lls(logs: str) -> None:
    runs, meta, path = formal("exp1", logs)
    n = meta["seeds"]
    source("tab:lls", path, meta)
    print("%-10s %22s %22s %13s %8s" % ("method", "time to 1e-2 (s)", "time to 1e-3 (s)",
                                         "steps 1e-2/1e-3", "inner"))
    for method in MAIN_METHODS["exp1"] + ("rbda_nobb",):
        cells = []
        for tol in TOLS:
            hits = [hit(runs["%d/%s" % (s, method)], tol) for s in range(n)]
            reached = [h for h in hits if h is not None]
            times = [runs["%d/%s" % (s, method)]["times"][h] for s, h in enumerate(hits) if h is not None]
            cells.append((ms(times, 2) if times else "---", statistics.mean(reached) if reached else None))
        steps = " / ".join("%.0f" % c[1] if c[1] is not None else "---" for c in cells)
        inner = statistics.mean(u for s in range(n) for u in runs["%d/%s" % (s, method)]["inner_used"])
        print("%-10s %22s %22s %13s %8.1f" % (method, cells[0][0], cells[1][0], steps, inner))
    print("grad_err at the last outer step (mean over seeds):")
    for method in ("unroll", "rbda", "rbda_nobb", "cg", "ns"):
        print("  %-10s %.2e" % (method, statistics.mean(per_seed(runs, n, method, "grad_err"))))
    ref_steps = [runs["%d/cg" % s]["ref_steps"] for s in range(n)]
    print("reference steps on seed 0: %d, seeds at the cap: %d" % (ref_steps[0], sum(r >= 5000 for r in ref_steps)))


def table_nonlls(logs: str) -> None:
    runs, meta, path = formal("exp2", logs)
    n = meta["seeds"]
    source("tab:nonlls", path, meta)
    print("%-10s %20s %20s %20s %8s" % ("method", "phi", "d(P,P*)", "d(M,M*)", "time"))
    for method in MAIN_METHODS["exp2"] + ("rbda_nobb",):
        print("%-10s %20s %20s %20s %8.1f" % (
            method, ms(per_seed(runs, n, method, "phi"), 3), sci(per_seed(runs, n, method, "dist_p")),
            sci(per_seed(runs, n, method, "dist_m")), statistics.mean(per_seed(runs, n, method, "times"))))
    for b in MAIN_METHODS["exp2"]:
        if b != "rbda":
            print("  phi rbda < %-10s on %d/%d seeds" % (b, wins(runs, n, "rbda", b, "phi", False), n))
    first = statistics.mean(runs["%d/rbda" % s]["dist_p"][0] for s in range(n))
    print("  rbda d(P,P*) after the first inner loop: %.3f" % first)


def median_peak(runs: Runs, n: int, method: str) -> tuple[float, int]:
    curves = [runs["%d/%s" % (s, method)]["test_curve"] for s in range(n)]
    at = runs["0/%s" % method]["test_at"]
    median = [statistics.median(c[i] for c in curves) for i in range(len(at))]
    best = max(range(len(median)), key=lambda i: median[i])
    return median[best], at[best]


def gap_to_best(runs: Runs, n: int, method: str, methods_list: tuple[str, ...], key: str) -> list[float]:
    out = []
    for s in range(n):
        best = min(min(runs["%d/%s" % (s, m)][key]) for m in methods_list)
        out.append(runs["%d/%s" % (s, method)][key][-1] - best)
    return out


def table_fs(logs: str) -> None:
    loaded = {d: formal("exp3", logs, d) for d in DATASETS}
    for d in DATASETS:
        source("tab:fs %s" % d, loaded[d][2], loaded[d][1])
    all_methods = tuple(loaded["mnist"][1]["methods"])
    print("%-10s %18s %18s %18s %16s %8s" % ("method", "mnist", "fashion", "kmnist", "gap (mnist)", "time"))
    for method in MAIN_METHODS["exp3"] + ("rbda_nobb",):
        accs = [ms(per_seed(loaded[d][0], loaded[d][1]["seeds"], method, "test_acc")) for d in DATASETS]
        runs, meta, _ = loaded["mnist"]
        gap = ms(gap_to_best(runs, meta["seeds"], method, all_methods, "upper"), 2)
        clock = statistics.mean(per_seed(runs, meta["seeds"], method, "times"))
        print("%-10s %18s %18s %18s %16s %8.1f" % (method, accs[0], accs[1], accs[2], gap, clock))
    for d in DATASETS:
        runs, meta, _ = loaded[d]
        n = meta["seeds"]
        zero = sum(abs(g) < 1e-12 for g in gap_to_best(runs, n, "rbda", all_methods, "upper"))
        print("%s: rbda has the smallest query loss on %d/%d draws" % (d, zero, n))
        for b in all_methods:
            if b != "rbda":
                print("  test rbda > %-10s %2d/%d   rbda_nobb > %-10s %2d/%d" % (
                    b, wins(runs, n, "rbda", b, "test_acc", True), n,
                    b, wins(runs, n, "rbda_nobb", b, "test_acc", True), n))
        print("  median-curve peak (value at outer step): " + ", ".join(
            "%s %.4f (%d)" % ((m,) + median_peak(runs, n, m)) for m in all_methods))
    runs, meta, _ = loaded["mnist"]
    n = meta["seeds"]
    print("cg on mnist: query loss %.3f -> %.3f, training-episode accuracy %.3f" % (
        statistics.mean(runs["%d/cg" % s]["upper"][0] for s in range(n)),
        statistics.mean(runs["%d/cg" % s]["upper"][-1] for s in range(n)),
        statistics.mean(per_seed(runs, n, "cg", "train_acc"))))


def table_hc(logs: str) -> None:
    loaded = {d: formal("exp4", logs, d) for d in DATASETS}
    for d in DATASETS:
        source("tab:hc %s" % d, loaded[d][2], loaded[d][1])
    runs, meta, _ = loaded["mnist"]
    n = meta["seeds"]
    print("tab:hc-main (mnist)")
    print("%-10s %18s %24s %18s %10s %6s" % ("method", "test", "peak (median step)", "val", "val loss", "time"))
    for method in MAIN_METHODS["exp4"] + ("rbda_nobb",):
        curves = [runs["%d/%s" % (s, method)]["test_acc"] for s in range(n)]
        peaks = [max(curve) for curve in curves]
        steps = [curve.index(max(curve)) for curve in curves]
        print("%-10s %18s %18s (%3d) %18s %10.4f %6.0f" % (
            method, ms(per_seed(runs, n, method, "final_test")), ms(peaks), statistics.median(steps),
            ms(per_seed(runs, n, method, "final_val")), statistics.mean(per_seed(runs, n, method, "val_loss")),
            statistics.mean(per_seed(runs, n, method, "times"))))
    print("tab:hc (test accuracy)")
    for method in MAIN_METHODS["exp4"] + ("rbda_nobb",):
        cells = [ms(per_seed(loaded[d][0], loaded[d][1]["seeds"], method, "final_test")) for d in DATASETS]
        print("%-10s %18s %18s %18s" % ((method,) + tuple(cells)))
    for d in DATASETS:
        runs, meta, _ = loaded[d]
        n = meta["seeds"]
        print("%s: rbda > baseline on seeds: " % d + ", ".join(
            "%s %d/%d" % (b, wins(runs, n, "rbda", b, "final_test", True), n)
            for b in meta["methods"] if b != "rbda"))


def table_protocol(logs: str) -> None:
    runs, meta, path = ablation("protocol-lls", logs)
    source("tab:protocol", path, meta)
    print("%-10s " % "method" + " ".join("%22s" % p for p in meta["grid"]))
    for method in meta["methods"]:
        cells = []
        for protocol in meta["grid"]:
            record = runs["%s/%s" % (protocol, method)]
            index = hit(record, 1e-3)
            clock = "%.1f" % record["times"][index] if index is not None else "---"
            cells.append("%s (%.0f)" % (clock, statistics.mean(record["inner_used"])))
        print("%-10s " % method + " ".join("%22s" % c for c in cells))


def table_shift(logs: str) -> None:
    runs, meta, path = ablation("shift-fs", logs)
    source("tab:fs-shift", path, meta)
    for method in meta["methods"]:
        print("%-10s acc  " % method + " ".join("%.3f" % runs["%s/%s" % (c, method)]["test_acc"] for c in meta["grid"]))
        print("%-10s loss " % "" + " ".join("%.3f" % runs["%s/%s" % (c, method)]["upper"][-1] for c in meta["grid"]))


def table_grids(logs: str) -> None:
    for group, key in (("eta-lls", None), ("eta-nonlls", "dist_p"), ("eta-fs", "test_acc"), ("eta-hc", "final_test")):
        runs, meta, path = ablation(group, logs)
        source("tab:eta %s" % group, path, meta)
        for method in meta["methods"]:
            cells = []
            for value in meta["grid"]:
                record = runs["%s/%s" % (value, method)]
                if record["diverged"]:
                    cells.append("diverged")
                elif key is None:
                    index = hit(record, 1e-3)
                    cells.append("%.1f s" % record["times"][index] if index is not None else "---")
                else:
                    number = record[key][-1] if isinstance(record[key], list) else record[key]
                    cells.append("%.4g" % number)
            print("%-10s " % method + " ".join("%10s" % c for c in cells))


def table_sweeps(logs: str) -> None:
    for group, keys in (("bb-lls", ("time", "inner", "dist")), ("mu-lls", ("time", "inner", "dist")),
                        ("mu-nonlls", ("dist_p", "dist_m", "phi")), ("mu-fs", ("test_acc", "train_acc", "upper")),
                        ("mu-hc", ("final_test", "peak", "val_loss")), ("decay-hc", ("final_test", "val_loss"))):
        runs, meta, path = ablation(group, logs)
        source(group, path, meta)
        for value in meta["grid"]:
            record = runs["%s/rbda" % value]
            cells = []
            for key in keys:
                if key == "time":
                    index = hit(record, 1e-3)
                    cells.append("%.2f s" % record["times"][index] if index is not None else "---")
                elif key == "inner":
                    cells.append("%.1f" % statistics.mean(record["inner_used"]))
                elif key == "dist":
                    cells.append("%.2e" % record["inner_dist"][-1])
                elif key == "peak":
                    cells.append("%.4f" % max(record["test_acc"]))
                else:
                    number = record[key][-1] if isinstance(record[key], list) else record[key]
                    cells.append("%.4g" % number)
            print("  %-6s " % value + " ".join("%12s" % c for c in cells))
    for group in ("support-fs", "ridge-fs"):
        runs, meta, path = ablation(group, logs)
        source(group, path, meta)
        for method in meta["methods"]:
            print("%-10s acc  " % method + " ".join("%.4f" % runs["%s/%s" % (v, method)]["test_acc"] for v in meta["grid"]))
            print("%-10s loss " % "" + " ".join("%.3f" % runs["%s/%s" % (v, method)]["upper"][-1] for v in meta["grid"]))


def table_geometry(logs: str) -> None:
    runs, meta, path = ablation("geometry-lls", logs)
    source("fig:geometry", path, meta)
    for kappa in meta["grid"]:
        prob, _, _ = Exp1.make_geometry_case(SELECTION_SEED, kappa=kappa)
        spectrum = torch.linalg.eigvalsh(prob.X.T @ prob.X)
        print("kappa %-6s cond(A) %7.1f  cond euclid %9.1f  cond affine %6.1f  " % (
            kappa, float(spectrum.max() / spectrum.min()),
            runs["%s/ebda" % kappa]["cond_euclid"], runs["%s/ebda" % kappa]["cond_affine"])
              + " ".join("%s %d%s" % (a, runs["%s/%s" % (kappa, a)]["steps"],
                                       "" if runs["%s/%s" % (kappa, a)]["reached"] else "(not reached)")
                         for a in meta["methods"]))


def tables(logs: str) -> None:
    table_lls(logs)
    table_nonlls(logs)
    table_fs(logs)
    table_hc(logs)
    table_protocol(logs)
    table_shift(logs)
    table_grids(logs)
    table_sweeps(logs)
    table_geometry(logs)


def figures(logs: str, out: str) -> None:
    for sub in ("synthetic", "nonlls", "fewshot", "hypercleaning"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    runs, _, path = formal("exp1", logs)
    Exp1.plot_trace(runs, MAIN_METHODS["exp1"], os.path.join(out, "synthetic", "synthetic_fig1.pdf"), seed=0)
    print("fig:lls        <- %s" % os.path.basename(path))
    runs, _, path = formal("exp2", logs)
    Exp2.plot_runs({m: runs["0/%s" % m] for m in MAIN_METHODS["exp2"]}, MAIN_METHODS["exp2"],
                   os.path.join(out, "nonlls", "nonlls_fig.pdf"))
    print("fig:nonlls     <- %s" % os.path.basename(path))
    runs, _, path = formal("exp3", logs, "mnist")
    Exp3.plot_trace(runs, MAIN_METHODS["exp3"], os.path.join(out, "fewshot", "fewshot_fig.pdf"), seed=0)
    print("fig:fs         <- %s" % os.path.basename(path))
    runs, _, path = formal("exp4", logs, "mnist")
    Exp4.plot_runs(runs, MAIN_METHODS["exp4"], os.path.join(out, "hypercleaning", "hc_fig.pdf"), seed=0)
    print("fig:hc-main    <- %s" % os.path.basename(path))
    mu_figure(logs, os.path.join(out, "mu_sensitivity.pdf"))
    runs, _, path = ablation("geometry-lls", logs)
    Exp1.plot_geometry(runs, os.path.join(out, "synthetic", "geometry.pdf"))
    print("fig:geometry   <- %s" % os.path.basename(path))
    runs, _, path = ablation("protocol-lls", logs)
    Exp1.plot_protocol(runs, ("cold", "warm", "warm-nostop"), Exp1.METHODS,
                       os.path.join(out, "synthetic", "protocol.pdf"))
    print("fig:protocol   <- %s" % os.path.basename(path))
    runs, _, path = ablation("support-fs", logs)
    spec = main.ABLATIONS["support-fs"]
    methods.plot_ablation(spec.grid, main.exp3_panels(runs, spec), os.path.join(out, "fewshot", "kshot.pdf"),
                          "support samples per class $k$")
    print("fig:kshot      <- %s" % os.path.basename(path))
    runs, _, path = ablation("ridge-fs", logs)
    spec = main.ABLATIONS["ridge-fs"]
    methods.plot_ablation(spec.grid, main.exp3_panels(runs, spec), os.path.join(out, "fewshot", "fs_reg.pdf"),
                          "lower-level ridge $\\lambda_\\ell$", logx=True)
    print("fig:fs-reg     <- %s" % os.path.basename(path))


def mu_figure(logs: str, path: str, fixed: float = 0.7) -> None:
    fig, axes = methods.new_figure(width=3.3, height=3.0, ncols=len(collect.MU_PANELS))
    for ax, (group, experiment, dataset, ylabel, log) in zip(axes, collect.MU_PANELS):
        runs, meta, src = ablation(group, logs)
        read = collect.READOUT[experiment]
        grid = list(meta["grid"])
        ax.plot(grid, [read(runs["%s/rbda" % v]) for v in grid], marker="o", ms=3.5, lw=1.6,
                color=methods.COLORS["rbda"], label=methods.SHORT["rbda"])
        base, _, base_path = formal(experiment, logs, dataset)
        ax.axhline(read(base["0/unroll"]), ls=":", lw=1.0, color="#555555", label=methods.SHORT["unroll"])
        ax.axvline(fixed, ls="--", lw=0.8, color="#999999")
        methods.style_axes(ax)
        ax.set_xlabel("$\\mu$")
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=7.5)
        print("fig:mu panel   <- %s, AD reference from %s" % (os.path.basename(src), os.path.basename(base_path)))
    methods.save_figure(fig, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("figs", "tables"))
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--out", default="figs/paper")
    return parser.parse_args()


def run() -> None:
    args = parse_args()
    if args.action == "figs":
        figures(args.logs, args.out)
    else:
        tables(args.logs)


if __name__ == "__main__":
    run()
