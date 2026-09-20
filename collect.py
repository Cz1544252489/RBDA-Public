import argparse
import glob
import json
import os
from typing import Any

import main
import store

SKIP = ("stamp", "seed_first", "seed_last", "commit", "seeds", "seed_values")
REPORTERS = {
    "exp1": lambda runs, meta: main.report_exp1(runs, meta["seeds"], meta["stamp"], True),
    "exp2": lambda runs, meta: main.report_exp2(runs, meta["seeds"], meta["stamp"], True),
    "exp3": lambda runs, meta: main.report_exp3(runs, meta["seeds"], meta["stamp"],
                                                meta["dataset"], True),
    "exp4": lambda runs, meta: main.report_exp4(runs, meta["seeds"], meta["stamp"],
                                                meta["dataset"], True),
}


def stem_of(experiment, dataset):
    return experiment if dataset is None else "%s_%s" % (experiment, dataset)


def load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data, data.pop("meta")


def merge(experiment, dataset):
    stem = stem_of(experiment, dataset)
    files = sorted(glob.glob("logs/%s_seeds_*-*_*.json" % stem))
    if not files:
        raise SystemExit("no batches matching logs/%s_seeds_<i>-<j>_*.json" % stem)
    runs: dict[str, dict[str, Any]] = {}
    shared: dict[str, Any] = {}
    spans: list[tuple[int, int]] = []
    stamps: list[str] = []
    commits: list[str] = []
    seed_values: list[int] = []
    for path in files:
        data, meta = load(path)
        common = {key: value for key, value in meta.items() if key not in SKIP}
        if not shared:
            shared = common
        elif common != shared:
            raise SystemExit("meta differs from the first batch: %s" % path)
        values = list(meta["seed_values"])
        shorter, longer = sorted((seed_values, values), key=len)
        if longer[:len(shorter)] != shorter:
            raise SystemExit("seed values are not a prefix of one another: %s" % path)
        seed_values = longer
        span = (meta["seed_first"], meta["seed_last"])
        if span in spans:
            raise SystemExit("seed range %d:%d appears twice, latest in %s" % (span + (path,)))
        spans.append(span)
        stamps.append(meta["stamp"])
        commits.append(meta.get("commit", "unknown"))
        for key, record in data.items():
            if key in runs:
                raise SystemExit("duplicate record %s in %s" % (key, path))
            runs[key] = record
        print("%-52s seeds %2d:%-2d  %3d records"
              % (os.path.basename(path), span[0], span[1], len(data)))
    n_seeds = len(seed_values)
    shared["seeds"], shared["seed_values"] = n_seeds, seed_values
    indices = sorted({int(key.split("/")[0]) for key in runs})
    if indices != list(range(n_seeds)):
        raise SystemExit("seed indices %s do not cover 0..%d" % (indices, n_seeds - 1))
    n_methods = len(shared["methods"])
    if len(runs) != n_seeds * n_methods:
        raise SystemExit("%d records, expected %d seeds times %d methods"
                         % (len(runs), n_seeds, n_methods))
    stamp = max(stamps)
    shared["stamp"] = stamp
    shared["batches"] = [{"seed_first": a, "seed_last": b, "stamp": s, "commit": c}
                         for (a, b), s, c in zip(spans, stamps, commits)]
    path = "logs/%s_seeds_%s.json" % (stem, stamp)
    return runs, shared, path


def time_to_tol(record, tol=1e-3):
    ref = record["ref"]
    gaps = [(ref - value) / abs(ref) for value in record["hist"]]
    hit = next((i for i, gap in enumerate(gaps) if gap <= tol), None)
    return record["times"][hit] if hit is not None else float("nan")


READOUT = {"exp1": time_to_tol,
           "exp2": lambda record: record["dist_p"][-1],
           "exp3": lambda record: record["upper"][-1],
           "exp4": lambda record: record["val_loss"][-1]}

MU_PANELS = (("mu-lls", "exp1", None, "solver time to $10^{-3}$ (s)", False),
             ("mu-nonlls", "exp2", None, "$d(P, P^{\\star})$", True),
             ("mu-fs", "exp3", None, "terminal query loss", False),
             ("mu-hc", "exp4", "mnist", "validation loss", False))


def newest(pattern):
    found = sorted(glob.glob(pattern))
    return found[-1] if found else None


def mu_figure(path="figs/mu_sensitivity.pdf", fixed=0.7):
    import methods
    fig, axes = methods.new_figure(width=3.3, height=3.0, ncols=len(MU_PANELS))
    for ax, (group, experiment, dataset, ylabel, log) in zip(axes, MU_PANELS):
        source = newest("logs/abl_%s_*.json" % group)
        if source is None:
            ax.set_title("%s: not run yet" % group, fontsize=8)
            continue
        runs, meta = load(source)
        read = READOUT[experiment]
        grid = list(meta["grid"])
        ax.plot(grid, [read(runs["%s/rbda" % v]) for v in grid], marker="o", ms=3.5,
                lw=1.6, color=methods.COLORS["rbda"], label=methods.SHORT["rbda"])
        stem = stem_of(experiment, dataset)
        formal = newest("logs/%s_seeds_2*.json" % stem)
        if formal is not None:
            base, _ = load(formal)
            key = "0/unroll"
            if key in base:
                ax.axhline(read(base[key]), ls=":", lw=1.0, color="#555555",
                           label=methods.SHORT["unroll"])
        ax.axvline(fixed, ls="--", lw=0.8, color="#999999")
        methods.style_axes(ax)
        ax.set_xlabel("$\\mu$")
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=7.5)
    methods.save_figure(fig, path)
    print("[fig] %s" % path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("merge", "report", "mufig"))
    parser.add_argument("experiment", nargs="?", choices=("exp1", "exp2", "exp3", "exp4"))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--path", default=None)
    parser.add_argument("--publish", action="store_true")
    return parser.parse_args()


def run():
    args = parse_args()
    if args.action == "mufig":
        mu_figure()
        return
    if args.experiment is None:
        raise SystemExit("merge and report need an experiment name")
    if args.action == "merge":
        runs, meta, path = merge(args.experiment, args.dataset)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(dict(runs, meta=meta), handle)
        print("[json] %s  %d seeds, %d methods"
              % (path, meta["seeds"], len(meta["methods"])))
        if args.publish:
            store.publish(path)
        return
    if args.path is None:
        stem = stem_of(args.experiment, args.dataset)
        files = sorted(glob.glob("logs/%s_seeds_2*.json" % stem))
        if not files:
            raise SystemExit("no merged file for %s, run merge first" % stem)
        args.path = files[-1]
    runs, meta = load(args.path)
    print("%s  %d seeds  %s" % (args.path, meta["seeds"], " ".join(meta["methods"])))
    REPORTERS[args.experiment](runs, meta)


if __name__ == "__main__":
    run()
