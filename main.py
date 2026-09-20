import argparse
import json
import os
from typing import NamedTuple, Optional

import torch

import Exp1
import Exp2
import Exp3
import Exp4
import methods
import store


def seed_tag(args):
    if args.seed_first == 0 and args.seed_last == args.seeds:
        return ""
    return "_%d-%d" % (args.seed_first, args.seed_last)


def whole_range(args):
    return args.seed_first == 0 and args.seed_last == args.seeds


def head_commit():
    try:
        with open(".git/HEAD", encoding="utf-8") as handle:
            head = handle.read().strip()
        if head.startswith("ref: "):
            with open(os.path.join(".git", head[5:]), encoding="utf-8") as handle:
                return handle.read().strip()[:7]
        return head[:7]
    except OSError:
        return "unknown"


def save_runs(runs, meta, path):
    os.makedirs("logs", exist_ok=True)
    os.makedirs("figs", exist_ok=True)
    meta["commit"] = head_commit()
    runs["meta"] = meta
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(runs, handle)
    print("[json] %s" % path, flush=True)
    store.publish(path)


def report_exp1(runs, n_seeds, tag, figs=False):
    curves = Exp1.rel_gap_curves(runs, Exp1.METHODS, n_seeds)
    table = Exp1.time_to_gap(curves, Exp1.METHODS)
    Exp1.report_gaps(table, Exp1.METHODS, n_seeds)
    Exp1.report_inner(runs, Exp1.METHODS, n_seeds)
    if figs:
        Exp1.plot_time_boxes(table, Exp1.METHODS, "figs/exp1_box_%s.pdf" % tag)
        methods.plot_seed_band(curves, Exp1.METHODS, "figs/exp1_time_%s.pdf" % tag,
                               ylabel="relative gap to $U^\\star$", log=True)


def report_exp2(runs, n_seeds, tag, figs=False):
    curves = methods.seed_curves(runs, Exp2.METHODS, n_seeds, key="phi", better="min")
    methods.report_seeds(curves, Exp2.METHODS)
    Exp2.report_selection(runs, Exp2.METHODS, n_seeds)
    if figs:
        Exp2.plot_boxes(runs, Exp2.METHODS, n_seeds, "figs/exp2_box_%s.pdf" % tag)
        Exp2.plot_runs({m: runs["0/%s" % m] for m in Exp2.METHODS}, Exp2.METHODS,
                       "figs/exp2_traces_%s.pdf" % tag)


def report_exp3(runs, n_seeds, tag, dataset, figs=False):
    curves = methods.seed_curves(runs, Exp3.METHODS, n_seeds, key="upper", better="min")
    methods.report_seeds(curves, Exp3.METHODS)
    Exp3.report_accuracy(runs, Exp3.METHODS, n_seeds)
    Exp3.report_inner(runs, Exp3.METHODS, n_seeds)
    if figs:
        Exp3.plot_boxes(runs, Exp3.METHODS, n_seeds,
                        "figs/exp3_%s_box_%s.pdf" % (dataset, tag))
        Exp3.plot_accuracy(runs, Exp3.METHODS, n_seeds,
                           "figs/exp3_%s_testacc_%s.pdf" % (dataset, tag))


def report_exp4(runs, n_seeds, tag, dataset, figs=False):
    Exp4.report_accuracy(runs, Exp4.METHODS, n_seeds)
    Exp4.report_inner(runs, Exp4.METHODS, n_seeds)
    if figs:
        Exp4.plot_boxes(runs, Exp4.METHODS, n_seeds,
                        "figs/exp4_%s_box_%s.pdf" % (dataset, tag))
        Exp4.plot_runs(runs, Exp4.METHODS, "figs/exp4_%s_runs_%s.pdf" % (dataset, tag))


def run_exp1(args, tag):
    def one(case, method):
        return Exp1.run_one(case, method, outer=args.outer, outer_steps=args.outer_steps,
                            inner_cap=args.inner_cap)

    runs = methods.run_seeds(Exp1.make_case, one, Exp1.METHODS, n_seeds=args.seeds,
                             root_seed=args.root_seed, first=args.seed_first,
                             last=args.seed_last)
    meta = {"experiment": "exp1", "seeds": args.seeds, "root_seed": args.root_seed,
            "seed_first": args.seed_first, "seed_last": args.seed_last,
            "seed_values": args.seed_values, "outer_steps": args.outer_steps,
            "inner_cap": args.inner_cap, "outer": args.outer, "gap_tols": list(Exp1.GAP_TOLS),
            "methods": list(Exp1.METHODS), "stamp": tag}
    save_runs(runs, meta, "logs/exp1_seeds%s_%s.json" % (seed_tag(args), tag))
    if whole_range(args):
        report_exp1(runs, args.seeds, tag, args.figs)


def run_exp2(args, tag):
    def one(case, method):
        return Exp2.run_one(case, method, outer_steps=args.outer_steps, inner_cap=args.inner_cap)

    runs = methods.run_seeds(Exp2.make_problem, one, Exp2.METHODS, n_seeds=args.seeds,
                             key="phi", root_seed=args.root_seed, first=args.seed_first,
                             last=args.seed_last)
    meta = {"experiment": "exp2", "seeds": args.seeds, "root_seed": args.root_seed,
            "seed_first": args.seed_first, "seed_last": args.seed_last,
            "seed_values": args.seed_values, "outer_steps": args.outer_steps,
            "inner_cap": args.inner_cap, "lam0": Exp2.LAM0, "methods": list(Exp2.METHODS),
            "stamp": tag}
    save_runs(runs, meta, "logs/exp2_seeds%s_%s.json" % (seed_tag(args), tag))
    if whole_range(args):
        report_exp2(runs, args.seeds, tag, args.figs)


def run_exp3(args, tag):
    def case(seed):
        return Exp3.make_case(seed, n_train_ep=args.episodes, r=args.rank,
                              dataset=args.dataset, device=args.device)

    def one(prepared, method):
        return Exp3.run_one(prepared, method, outer_steps=args.outer_steps,
                            inner_cap=args.inner_cap)

    runs = methods.run_seeds(case, one, Exp3.METHODS, n_seeds=args.seeds, key="upper",
                             root_seed=args.root_seed, first=args.seed_first,
                             last=args.seed_last)
    meta = {"experiment": "exp3", "seeds": args.seeds, "root_seed": args.root_seed,
            "seed_first": args.seed_first, "seed_last": args.seed_last,
            "seed_values": args.seed_values, "outer_steps": args.outer_steps,
            "inner_cap": args.inner_cap, "episodes": args.episodes, "rank": args.rank,
            "dataset": args.dataset, "device": args.device, "lam0": Exp3.LAM0,
            "methods": list(Exp3.METHODS), "stamp": tag}
    save_runs(runs, meta, "logs/exp3_%s_seeds%s_%s.json" % (args.dataset, seed_tag(args), tag))
    if whole_range(args):
        report_exp3(runs, args.seeds, tag, args.dataset, args.figs)


def run_exp4(args, tag):
    def case(seed):
        return Exp4.make_case(seed, dataset=args.dataset, device=args.device)

    def one(prepared, method):
        return Exp4.run_one(prepared, method, outer_steps=args.outer_steps,
                            inner_cap=args.inner_cap)

    runs = methods.run_seeds(case, one, Exp4.METHODS, n_seeds=args.seeds, key="test_acc",
                             root_seed=args.root_seed, first=args.seed_first,
                             last=args.seed_last)
    meta = {"experiment": "exp4", "seeds": args.seeds, "root_seed": args.root_seed,
            "seed_first": args.seed_first, "seed_last": args.seed_last,
            "seed_values": args.seed_values, "outer_steps": args.outer_steps,
            "inner_cap": args.inner_cap, "dataset": args.dataset, "device": args.device,
            "noise": 0.5, "eta_x": 300.0, "eta_y": 0.1, "box": Exp4.BOX,
            "methods": list(Exp4.METHODS), "stamp": tag}
    save_runs(runs, meta, "logs/exp4_%s_seeds%s_%s.json" % (args.dataset, seed_tag(args), tag))
    if whole_range(args):
        report_exp4(runs, args.seeds, tag, args.dataset, args.figs)


Settings = dict[str, float | str]

SHIFT_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
SHIFTS = {value: {"tikhonov": value, "adarhd_tik": value} for value in SHIFT_GRID}

PROTOCOLS = {"cold": {"inner_init": "cold", "stop_rtol": 1e-3},
             "warm": {"inner_init": "warm", "stop_rtol": 1e-3},
             "warm-nostop": {"inner_init": "warm", "stop_rtol": 0.0}}


class Ablation(NamedTuple):
    experiment: str
    knob: str
    grid: tuple[float | str, ...]
    methods: tuple[str, ...]
    where: str = "run"
    expand: Optional[dict[str, Settings]] = None


ABLATIONS = {
    "bb-lls": Ablation("exp1", "bb_frac", (0.0, 0.25, 0.5, 0.75, 1.0), ("rbda",)),
    "mu-lls": Ablation("exp1", "mu", (0.0, 0.1, 0.2, 0.3, 0.5, 0.7), ("rbda",)),
    "eta-lls": Ablation("exp1", "eta_y", (0.1, 0.3, 0.5, 0.7, 1.0),
                        ("rbda", "rbda_nobb", "unroll")),
    "mu-nonlls": Ablation("exp2", "mu", (0.05, 0.1, 0.2, 0.3, 0.5, 0.7), ("rbda",)),
    "mu-fs": Ablation("exp3", "mu",
                      (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9), ("rbda",)),
    "mu-hc": Ablation("exp4", "mu", (0.1, 0.3, 0.5, 0.7, 0.9), ("rbda",)),
    "decay-hc": Ablation("exp4", "alpha_exp", (0.5, 0.75, 1.0), ("rbda",)),
    "eta-hc": Ablation("exp4", "eta_y", (0.05, 0.1, 0.2), ("rbda", "rbda_nobb", "unroll")),
    "shift-fs": Ablation("exp3", "tikhonov", SHIFT_GRID, ("cg_tik", "adarhd"),
                         "run", SHIFTS),
    "support-fs": Ablation("exp3", "k_shot", (1, 2, 5, 10),
                           ("cg_tik", "ns", "unroll", "rbda", "rbda_nobb", "rf2sa"), "case"),
    "ridge-fs": Ablation("exp3", "lam", (0.0, 1e-4, 1e-3, 1e-2, 1e-1),
                         Exp3.METHODS, "case"),
    "eta-nonlls": Ablation("exp2", "eta_y", (0.05, 0.1, 0.2, 0.3, 0.5),
                           ("rbda", "rbda_nobb", "unroll")),
    "eta-fs": Ablation("exp3", "eta_y", (0.2, 0.5, 1.0),
                       ("rbda", "rbda_nobb", "unroll")),
    "protocol-lls": Ablation("exp1", "protocol", ("cold", "warm", "warm-nostop"),
                             Exp1.METHODS, "run", PROTOCOLS),
    "geometry-lls": Ablation("exp1", "kappa", Exp1.GEOMETRY_KAPPAS,
                             tuple(name for name, _, _ in Exp1.GEOMETRY_ARMS)),
}


def exp1_panels(runs, spec, tol=1e-3):
    times, inner, dist = {}, {}, {}
    for method in spec.methods:
        times[method], inner[method], dist[method] = [], [], []
        for value in spec.grid:
            record = runs["%s/%s" % (value, method)]
            ref = record["ref"]
            gaps = [(ref - h) / abs(ref) for h in record["hist"]]
            hit = next((i for i, g in enumerate(gaps) if g <= tol), None)
            times[method].append(record["times"][hit] if hit is not None else float("nan"))
            inner[method].append(sum(record["inner_used"]) / len(record["inner_used"]))
            dist[method].append(record["inner_dist"][-1])
    return [("solver time to $10^{-3}$ (s)", times, False),
            ("inner steps per outer step", inner, False),
            ("$d(M, M^\\star)$ at the final $W$", dist, True)]


def exp2_panels(runs, spec):
    gap, dist, value = {}, {}, {}
    for method in spec.methods:
        gap[method] = [runs["%s/%s" % (v, method)]["dist_p"][-1] for v in spec.grid]
        dist[method] = [runs["%s/%s" % (v, method)]["dist_m"][-1] for v in spec.grid]
        value[method] = [runs["%s/%s" % (v, method)]["phi"][-1] for v in spec.grid]
    return [("$d(P, P^\\star)$", gap, True), ("$d(M, M^\\star)$", dist, True),
            ("optimistic value $\\varphi(W)$", value, False)]


def exp3_panels(runs, spec):
    test, train, loss = {}, {}, {}
    for method in spec.methods:
        test[method] = [runs["%s/%s" % (v, method)]["test_acc"] for v in spec.grid]
        train[method] = [runs["%s/%s" % (v, method)]["train_acc"][-1] for v in spec.grid]
        loss[method] = [runs["%s/%s" % (v, method)]["upper"][-1] for v in spec.grid]
    return [("meta-test accuracy", test, False),
            ("query accuracy on the training episodes", train, False),
            ("terminal query loss", loss, True)]


def exp4_panels(runs, spec):
    test, val = {}, {}
    for method in spec.methods:
        test[method] = [runs["%s/%s" % (v, method)]["final_test"] for v in spec.grid]
        val[method] = [runs["%s/%s" % (v, method)]["val_loss"][-1] for v in spec.grid]
    return [("test accuracy", test, False), ("validation loss", val, False)]


MAKERS = {"exp1": Exp1.make_case, "exp2": Exp2.make_problem, "exp3": Exp3.make_case,
          "exp4": Exp4.make_case}
RUNNERS = {"exp1": Exp1.run_one, "exp2": Exp2.run_one, "exp3": Exp3.run_one,
           "exp4": Exp4.run_one}
LAST_KEYS = {"exp1": "hist", "exp2": "phi", "exp3": "upper", "exp4": "test_acc"}
PANELS = {"exp1": exp1_panels, "exp2": exp2_panels, "exp3": exp3_panels,
          "exp4": exp4_panels}
SIZES = {"exp1": (400, 80), "exp2": (120, 150), "exp3": (100, 100), "exp4": (100, 200)}


def run_geometry_group(args, tag):
    seed = args.seed_values[0]
    runs = Exp1.run_geometry(seed)
    meta = {"ablation": args.which, "experiment": "exp1", "knob": "kappa",
            "grid": list(Exp1.GEOMETRY_KAPPAS), "target": 1e-2, "max_steps": 2000,
            "base_stepsizes": list(Exp1.GEOMETRY_LRS),
            "methods": [name for name, _, _ in Exp1.GEOMETRY_ARMS],
            "seeds": 1, "root_seed": args.root_seed, "seed_values": [seed], "stamp": tag}
    save_runs(runs, meta, "logs/abl_%s_%s.json" % (args.which, tag))
    if args.figs:
        Exp1.plot_geometry(runs, "figs/abl_%s_%s.pdf" % (args.which, tag))


def run_ablation_group(args, tag):
    if args.which == "geometry-lls":
        run_geometry_group(args, tag)
        return
    spec = ABLATIONS[args.which]
    seed = args.seed_values[0]
    steps, cap = SIZES[spec.experiment]
    if spec.experiment == "exp3":
        extra = {"n_train_ep": args.episodes, "r": args.rank,
                 "dataset": args.dataset, "device": args.device}
    elif spec.experiment == "exp4":
        extra = {"dataset": args.dataset, "device": args.device}
    else:
        extra = {}

    def maker(s, **kw):
        return MAKERS[spec.experiment](s, **extra, **kw)

    def one(case, method, **kw):
        return RUNNERS[spec.experiment](case, method, outer_steps=steps, inner_cap=cap, **kw)

    runs = methods.run_ablation(maker, one, spec.knob, spec.grid, spec.methods, seed,
                                where=spec.where, key=LAST_KEYS[spec.experiment],
                                expand=spec.expand)
    meta = {"ablation": args.which, "experiment": spec.experiment, "knob": spec.knob,
            "grid": spec.grid, "methods": list(spec.methods), "where": spec.where,
            "seeds": 1, "root_seed": args.root_seed, "seed_values": [seed],
            "outer_steps": steps, "inner_cap": cap, "stamp": tag}
    save_runs(runs, meta, "logs/abl_%s_%s.json" % (args.which, tag))
    if args.figs:
        methods.plot_ablation(spec.grid, PANELS[spec.experiment](runs, spec),
                              "figs/abl_%s_%s.pdf" % (args.which, tag), spec.knob,
                              logx=spec.knob == "tikhonov")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("exp1", "exp2", "exp3", "exp4", "ablation"))
    parser.add_argument("which", nargs="?", choices=tuple(ABLATIONS), default=None)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--root-seed", type=int, default=methods.ROOT_SEED)
    parser.add_argument("--seed-range", default=None)
    parser.add_argument("--figs", action="store_true")
    parser.add_argument("--outer-steps", type=int, default=None)
    parser.add_argument("--inner-cap", type=int, default=None)
    parser.add_argument("--outer", choices=("fixed", "adagrad"), default="fixed")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dataset", choices=tuple(Exp4.DATASETS), default="mnist")
    args = parser.parse_args()
    if args.experiment == "ablation" and args.which is None:
        parser.error("ablation needs a group name: %s" % ", ".join(sorted(ABLATIONS)))
    defaults = {"exp1": (400, 80), "exp2": (120, 150), "exp3": (100, 100),
                "exp4": (100, 200), "ablation": (0, 0)}
    if args.outer_steps is None:
        args.outer_steps = defaults[args.experiment][0]
    if args.inner_cap is None:
        args.inner_cap = defaults[args.experiment][1]
    args.seed_values = methods.seed_list(args.root_seed, args.seeds)
    if args.seed_range is None:
        args.seed_first, args.seed_last = 0, args.seeds
    else:
        parts = args.seed_range.split(":")
        if len(parts) != 2:
            parser.error("--seed-range takes i:j")
        args.seed_first, args.seed_last = int(parts[0]), int(parts[1])
        if not 0 <= args.seed_first < args.seed_last <= args.seeds:
            parser.error("--seed-range must satisfy 0 <= i < j <= --seeds")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    tag = store.stamp()
    print("%s%s seeds=%d[%d:%d] root_seed=%d outer_steps=%d inner_cap=%d outer=%s stamp=%s"
          % (args.experiment, "" if args.which is None else " " + args.which,
             args.seeds, args.seed_first, args.seed_last, args.root_seed, args.outer_steps,
             args.inner_cap, args.outer, tag), flush=True)
    if args.experiment == "exp1":
        run_exp1(args, tag)
    elif args.experiment == "exp2":
        run_exp2(args, tag)
    elif args.experiment == "exp3":
        run_exp3(args, tag)
    elif args.experiment == "exp4":
        run_exp4(args, tag)
    else:
        run_ablation_group(args, tag)


if __name__ == "__main__":
    main()
