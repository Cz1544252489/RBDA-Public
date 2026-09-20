# RBDA: experiments for *Riemannian Bilevel Optimization with Gradient Aggregation*

This repository contains the code behind every table and figure of the paper, together with
the commands that produced each result file. The result files (JSON) are included as `json.zip`;
see [Result files](#result-files). With the code and the result files, every table and figure of
the paper can be regenerated on a laptop in a few minutes. Rerunning the experiments themselves
takes about a day of CPU time in total; the commands are listed below.

The section, table and figure numbers below are those of the journal version, whose Section 5 has
four experiments and whose Appendix B has two parts. That version quotes several of the ablations
in the text instead of tabulating them, and it merges the two hyper-cleaning tables of the preprint
into one; the code and the result files are the same for both versions.

## Contents

| File | Purpose |
|---|---|
| `main.py` | Command-line entry point: runs one experiment on a range of seeds, or one ablation group, and writes a JSON result file |
| `Exp1.py` | Lower-level singleton problem on SPD matrices (paper Section 5.1): problem, outer loop, reference solution, plots |
| `Exp2.py` | Ignored-block counterexample (Section 5.2) |
| `Exp3.py` | Few-shot meta-learning on MNIST-family datasets (Section 5.3) |
| `Exp4.py` | Data hyper-cleaning on MNIST-family datasets (Section 5.4) |
| `InnerSolver.py` | Algorithms shared by the four problems: aggregated inner loop with the BB stepsize, plain Riemannian gradient descent, AdaRHD and RF²SA inner loops, conjugate gradients, truncated Neumann series, power iteration, multiplier schedule |
| `methods.py` | Method registry (keys, labels, colors), multi-seed and ablation drivers, plotting helpers |
| `collect.py` | Post-processing: `merge` joins the per-batch JSON files of one experiment, `report` prints the result table of a merged file |
| `paper.py` | Regenerates the figures and prints every table and every statistic quoted in the paper from the result files |
| `store.py` | Timestamp helper; the upload hook used during development is a no-op here |
| `requirements.txt` | Python dependencies |

## Requirements

Python 3.10 or later with `torch`, `geoopt`, `numpy`, `torchvision`, `matplotlib` (see
`requirements.txt`; the exact versions used for the runs were not recorded, so that file gives the
bounds the code relies on).
Everything runs on CPU. The two synthetic problems use double precision, the two real-data problems
single precision. The MNIST, Fashion-MNIST and KMNIST datasets are downloaded by `torchvision` into
`data/` on first use.

```
pip install -r requirements.txt
```

## Methods

The method keys used in the code, the result files and the tables of `paper.py` map to the names in
the paper as follows.

| Key | Paper | Inner solve | Hypergradient |
|---|---|---|---|
| `cg` | CG | fixed-stepsize Riemannian gradient descent | implicit, conjugate gradients |
| `cg_tik` | CG (Tikhonov) | same | implicit, conjugate gradients on the Tikhonov-regularized system (Section 5.3 only) |
| `ns` | NS | same | implicit, truncated Neumann series |
| `unroll` | AD | same, kept in the computation graph | differentiation through the unrolled trajectory |
| `rbda` | RBDA | aggregated inner loop, BB stepsize on its first half | differentiation through the unrolled trajectory |
| `rbda_nobb` | RBDA w/o BB | aggregated inner loop, fixed stepsize | same |
| `adarhd` | AdaRHD | AdaGrad-Norm inner steps | implicit, conjugate gradients |
| `rf2sa` | RF²SA | two sequences with the multiplier $\lambda_k=\lambda_0(1+k)^{1/3}$ | fully first-order |
| `bda` | BDA | aggregated inner loop at the parameters of Liu et al. (2022) | differentiation through the unrolled trajectory (Section 5.4 only) |

## Running the experiments

`main.py` takes the experiment name, the number of seeds and, optionally, a seed range so that a
long run can be split into batches. Seeds are derived from one root seed (default 2026) and the
first *k* seeds of `--seeds n` coincide with the seeds of `--seeds k`, so batches of one experiment
can be merged. Exp1 and Exp2 run single-threaded; Exp3 and Exp4 were run with `--threads 12`.

```
python main.py exp1 --seeds 20 --seed-range 0:10
python main.py exp1 --seeds 20 --seed-range 10:20
python collect.py merge exp1

python main.py exp2 --seeds 20

python main.py exp3 --seeds 20 --seed-range 0:10  --dataset mnist --threads 12
python main.py exp3 --seeds 20 --seed-range 10:20 --dataset mnist --threads 12
python collect.py merge exp3 --dataset mnist          # likewise for fashion and kmnist

python main.py exp4 --seeds 20 --seed-range 0:5   --dataset mnist --threads 12
python main.py exp4 --seeds 20 --seed-range 5:10  --dataset mnist --threads 12
python main.py exp4 --seeds 20 --seed-range 10:15 --dataset mnist --threads 12
python main.py exp4 --seeds 20 --seed-range 15:20 --dataset mnist --threads 12
python collect.py merge exp4 --dataset mnist          # likewise for fashion and kmnist
```

Default sizes are $K=400$, $S=80$ for `exp1`; $K=120$, $S=150$ for `exp2`; $K=100$, $S=100$ for
`exp3`; $K=100$, $S=200$ for `exp4`, where `--outer-steps` is $K$ and `--inner-cap` is $S$.
Every other constant of the paper (aggregation parameter, multipliers, BB fraction and caps,
stopping rule, stepsizes) is the default value of the corresponding function in `Exp1.py` to
`Exp4.py` and `InnerSolver.py`.

The ablation groups of the appendix run on the first derived seed only:

```
python main.py ablation <group> [--threads 12]
```

with `<group>` one of `bb-lls`, `mu-lls`, `eta-lls`, `protocol-lls`, `geometry-lls`, `mu-nonlls`,
`eta-nonlls`, `mu-fs`, `eta-fs`, `shift-fs`, `support-fs`, `ridge-fs`, `mu-hc`, `decay-hc`, `eta-hc`
(suffix `lls` = Exp1, `nonlls` = Exp2, `fs` = Exp3, `hc` = Exp4). The groups are defined in
`ABLATIONS` in `main.py`.

Result files go to `logs/` as `<experiment>[_<dataset>]_seeds[_<i>-<j>]_<timestamp>.json` and
`abl_<group>_<timestamp>.json`. Each file carries a `meta` entry with the seed values, the sizes,
the method list and the timestamp.

Approximate cost of one seed of all methods, on the hardware used for the paper (Google Colab CPU
runtimes: a two-core runtime for Exp1 and Exp2, a twelve-core runtime for Exp3 and Exp4):

| Experiment | One seed | Formal run |
|---|---|---|
| Exp1 | 8 min | 20 seeds, 2.8 h |
| Exp2 | 3 min | 20 seeds, 0.9 h |
| Exp3 | 8 min per dataset | 20 seeds × 3 datasets, 8 h |
| Exp4 | 26 min per dataset | 20 seeds × 3 datasets, 26 h |

## Result files

The twenty-three result files behind the paper are included in this repository as `json.zip`.
Unpack it into one directory; `paper.py` finds the files by name, recursively, so any
sub-directory layout works. If several files share a name stem, the one with the latest timestamp
is used. `paper.py` reads all twenty-three files; the five marked "read by `paper.py` only" are
not reported in the paper.

| Result file | Produced by | Used in |
|---|---|---|
| `exp1_seeds_20260910-095833+0800.json` | `main.py exp1 --seeds 20` in two batches, merged | Section 5.1 (`tab:lls`, `fig:lls`), Appendix B.2 (`tab:bb`) |
| `exp2_seeds_20260910-091208+0800.json` | `main.py exp2 --seeds 20` | Section 5.2 (`tab:nonlls`, `fig:nonlls`), `tab:bb` |
| `exp3_mnist_seeds_20260910-170707+0800.json` | `main.py exp3 --seeds 20 --dataset mnist` in two batches, merged | Section 5.3 (`tab:fs`, `fig:fs`), `tab:bb` |
| `exp3_fashion_seeds_20260910-182930+0800.json` | same with `--dataset fashion` | `tab:fs`, the query losses quoted in Section 5.3, `tab:bb` |
| `exp3_kmnist_seeds_20260910-200307+0800.json` | same with `--dataset kmnist` | `tab:fs`, the query losses quoted in Section 5.3, `tab:bb` |
| `exp4_mnist_seeds_20260911-151640+0800.json` | `main.py exp4 --seeds 20 --dataset mnist` in four batches, merged | Section 5.4 (`tab:hc`, `fig:hc-main`), `tab:bb` |
| `exp4_fashion_seeds_20260911-173143+0800.json` | same with `--dataset fashion` | `tab:hc`, `tab:bb` |
| `exp4_kmnist_seeds_20260911-150447+0800.json` | same with `--dataset kmnist` | `tab:hc`, `tab:bb` |
| `abl_mu-lls_20260909-215525+0800.json` | `main.py ablation mu-lls` | Appendix B.1, quoted in the text |
| `abl_mu-nonlls_20260910-122308+0800.json` | `main.py ablation mu-nonlls` | Appendix B.1, quoted in the text |
| `abl_mu-fs_20260910-133314+0800.json` | `main.py ablation mu-fs` | Appendix B.1, quoted in the text |
| `abl_mu-hc_20260909-193231+0800.json` | `main.py ablation mu-hc` | Appendix B.1, quoted in the text |
| `abl_decay-hc_20260909-223206+0800.json` | `main.py ablation decay-hc` | Appendix B.1, quoted in the text |
| `abl_eta-lls_20260909-215521+0800.json` | `main.py ablation eta-lls` | read by `paper.py` only |
| `abl_eta-nonlls_20260910-205355+0800.json` | `main.py ablation eta-nonlls` | read by `paper.py` only |
| `abl_eta-fs_20260910-213537+0800.json` | `main.py ablation eta-fs` | read by `paper.py` only |
| `abl_eta-hc_20260909-215524+0800.json` | `main.py ablation eta-hc` | read by `paper.py` only |
| `abl_geometry-lls_20260909-211824+0800.json` | `main.py ablation geometry-lls` | Section 5.1 (`tab:geometry`) |
| `abl_protocol-lls_20260909-204007+0800.json` | `main.py ablation protocol-lls` | read by `paper.py` only |
| `abl_bb-lls_20260909-192447+0800.json` | `main.py ablation bb-lls` | Appendix B.2 (`tab:bb`) |
| `abl_support-fs_20260909-192448+0800.json` | `main.py ablation support-fs` | the support sizes quoted in Section 5.3 |
| `abl_shift-fs_20260910-212746+0800.json` | `main.py ablation shift-fs` | read by `paper.py` only |
| `abl_ridge-fs_20260910-212718+0800.json` | `main.py ablation ridge-fs` | the ridge variant quoted in Section 5.3 |

The merged files carry, under `meta.batches`, the seed range and the commit of each batch.

## Regenerating the figures and tables

```
python paper.py figs   --logs <directory with the result files> --out <output directory>
python paper.py tables --logs <directory with the result files>
```

`figs` writes nine PDF figures under the output directory (`synthetic/synthetic_fig1.pdf`,
`nonlls/nonlls_fig.pdf`, `fewshot/fewshot_fig.pdf`, `hypercleaning/hc_fig.pdf`, `mu_sensitivity.pdf`,
`synthetic/geometry.pdf`, `synthetic/protocol.pdf`, `fewshot/kshot.pdf`, `fewshot/fs_reg.pdf`). The
first four are the four figures of the journal version, under the file names used there; the other
five cover ablations that version reports in the text.

`tables` prints, in order, the entries of Tables `tab:lls`, `tab:nonlls`, `tab:fs`, the two
hyper-cleaning blocks that the journal version merges into `tab:hc`, the protocol and shift grids,
the four outer-stepsize grids, the `rbda_nobb` rows of `tab:bb` (the last row of each table), and the
statistics quoted in the text: the number of seeds on which one method beats another, the peaks of
the median meta-test curves, the numbers behind the CG failure in Section 5.3, and the condition
numbers of the geometry ablation. Each block starts with a line naming the result file it was read
from; `tab:protocol`, `tab:fs-shift` and `tab:eta` in those lines are names used by `paper.py` only
and are not labels of the paper. The blocks the journal version does not tabulate are the source of
the figures listed above and of the numbers quoted in Appendix B.1 and in Section 5.3.

The figure panels are defined in the `plot_*` functions of `Exp1.py` to `Exp4.py` and in
`methods.plot_ablation`; `paper.py` only selects the methods and the seed and assembles the panels.
The representative seed of the single-seed figures is the first derived seed, 255808013.

## Notes

- A seed fixes both the problem instance and the initial point, so the standard deviations in the
  tables reflect the variation of both.
- Early stopping is used on the two synthetic problems only (threshold $10^{-3}$ of the reference
  quantity at each inner start); on the two real-data problems every method runs the inner cap in full.
- The truncation length of the implicit estimators is 20 Hessian–vector products for CG on all four
  problems and for NS on Exp2 to Exp4, and 200 for NS on Exp1, where 20 does not reach the tight
  tolerance (`ns_steps` in `Exp1.run_outer`).
- RF²SA runs with $\lambda_0=10$ on Exp2 and $\lambda_0=1$ elsewhere (`LAM0` in `Exp2.py`, `Exp3.py`,
  `Exp4.py`); AdaRHD runs with its accumulators initialized at 0.1 on Exp4 and at 2 elsewhere.
- Timings in the paper are solver times measured on the hardware above and are comparable within one
  experiment only.

## License

The code is released under the MIT License (see `LICENSE`). The datasets are downloaded from their
own sources by `torchvision` and keep their own terms.
