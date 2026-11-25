# Reproduction code for "Partial Correlation Spike-and-Slab Graphical LASSO"

This repository contains the code that produces the simulation results, the
figures, the table and the numbers quoted in the text of

> B. Arenaza, I. Samengo and S. Risau-Gusman. *Partial Correlation
> Spike-and-Slab Graphical LASSO.* Submitted to the Journal of the American
> Statistical Association.

The PCSS estimator itself is implemented in the Julia package
[PCSS.jl](TODO-URL) (version TODO, archived at TODO-DOI), which this
repository uses as a dependency.

## Contents

```
Project.toml, Manifest.toml   Julia environment (Julia 1.13.2), used by every Julia script
LICENSE                       MIT license
make_figures.jl               produces every figure, the table and the in-text numbers
fig_*.jl                      one script per figure (see the map below)
figs/                         output of the figure scripts; also holds
                              gamma_forest_n64_p256_q0.05.csv, the values of Figure 3
benchmarks/
  structures.jl               random graph models and ground truths
  gen_data.jl                 ground truths (truths/) and samples (data/)
  run_methods.jl              PCSS, GLASSO and nodewise regression (Julia) -> estimations/
  run_methods.sbatch          Slurm job for run_methods.jl
  run_r_methods.R             SCAD, MCP, PCGLASSO and SPACE (R) -> estimations/
  run_r_methods.sbatch        Slurm job for run_r_methods.R
  rbench.yml, renv.lock       R environment and R packages, with versions pinned
  pr_table.jl                 precision and recall of every estimator -> pr_table.csv
  pr_table.csv                output of pr_table.jl for the paper's estimations
  paper_numbers.jl            the numbers quoted in the simulations section, from pr_table.csv
```

The folders `benchmarks/truths/`, `benchmarks/data/` and
`benchmarks/estimations/` are created by the scripts. They are not part of the
repository; see [Data](#data).

## Map from the paper to the code

Figure and table numbers refer to the submitted version.

| Paper | Output | Script | Needs |
|---|---|---|---|
| Figure 1 (penalty) | `figs/penalty.pdf` | `fig_penalty.jl` | nothing |
| Figure 2 (a configuration) | drawn in TikZ in the LaTeX source | none | |
| Figure 3 (γ_q against m̄) | `figs/gamma_forest_n64_p256_q0.05.pdf` | `fig_gamma_forest.jl` | `figs/gamma_forest_n64_p256_q0.05.csv` (shipped), or about TODO minutes to recompute with `--recompute` |
| Figure 4, left (weak-coupling condition) | `figs/coupling_limit_p256.pdf` | `fig_convergence_condition.jl` | nothing |
| Figure 4, right (the four graphs) | drawn in TikZ in the LaTeX source | none | |
| Table 1 (thresholds) | printed | `fig_convergence_condition.jl` | nothing |
| Figure 5 (degrees and clustering of the ground truths) | `figs/truths_d17p5.pdf` | `fig_truths.jl` | `truths/` |
| Figure 6 (overview, Erdős–Rényi, ⟨d⟩ = 17.5) | `figs/overview_er_d17p5_r0p1053.pdf` | `fig_overview.jl` | `truths/`, `estimations/` |
| Figures 7 and 8 (precision and recall of PCSS, NR (MB) and MCP) | `figs/pr_main_d2.pdf`, `figs/pr_main_d17p5.pdf` | `fig_pr_main.jl` | `truths/`, `estimations/` |
| Figures 9–13 (overview, other models and ⟨d⟩) | `figs/overview_{er,torus,pa}_d2_*.pdf`, `figs/overview_{torus,pa}_d17p5_*.pdf` | `fig_overview.jl` | `truths/`, `estimations/` |
| Numbers in the text of the simulations section | printed | `benchmarks/pr_table.jl`, then `benchmarks/paper_numbers.jl` | `pr_table.csv` (shipped), or `truths/` and `estimations/` to recompute it |

`julia make_figures.jl` runs all of these in this order and skips, with a
message, the steps whose input is missing. Single steps can be run by name,
for instance `julia make_figures.jl overview pr`; the names are listed at the
top of `make_figures.jl`.

## Requirements

**Julia.** Julia 1.13.2 (for example with `juliaup add 1.13.2`). From the
root of the repository,

```
julia --project=. -e 'import Pkg; Pkg.instantiate()'
```

installs the exact versions recorded in `Manifest.toml`, including PCSS.jl.
Every Julia script activates this environment itself, so they can be run with
a plain `julia script.jl` from any folder.

**R** (only to refit SCAD, MCP, PCGLASSO and SPACE). The R environment is
recorded in `benchmarks/rbench.yml` (R 4.5.3 and the system libraries, from
conda-forge) and the R packages in `benchmarks/renv.lock` (GGMncv 2.1.2 from
CRAN; space 0.1-1.1 and pcglassoFast 0.4.0 from GitHub, at the recorded
commits). On Linux x86-64:

```
micromamba env create -n rbench -f benchmarks/rbench.yml
micromamba run -n rbench Rscript -e 'install.packages("renv", repos = "https://cloud.r-project.org"); renv::restore(lockfile = "benchmarks/renv.lock")'
```

## Reproducing the results

### From the stored estimations (minutes)

With `benchmarks/truths/` and `benchmarks/estimations/` in place (see
[Data](#data)):

```
julia make_figures.jl
```

This produces every figure, prints Table 1, recomputes `benchmarks/pr_table.csv`
and prints the numbers quoted in the simulations section.

Without them, `julia make_figures.jl` still produces Figures 1, 3 and 4,
Table 1 and the in-text numbers (from the shipped `pr_table.csv`).

### From scratch

1. **Ground truths and samples** (about 7 minutes):

   ```
   julia benchmarks/gen_data.jl
   ```

   This writes 10 ground-truth configurations (2 mean degrees × 5 magnitudes,
   16 ground truths each) per model to `benchmarks/truths/`, and 16 samples at
   each of the 8 sample sizes n = 32, …, 4096 per configuration to
   `benchmarks/data/` (about 7 GB). Every ground truth and sample is drawn
   with its own seed, derived from the configuration and the replicate.

2. **Estimators.** The fits are run as Slurm jobs, one model per job. From
   `benchmarks/` (the folder `benchmarks/logs/` must exist):

   ```
   for s in er torus pa; do
     sbatch --time=3-00:00:00 run_methods.sbatch "run_methods(methods=[:pcss_ebic], structures=[\"$s\"])"
     sbatch --time=12:00:00   run_methods.sbatch "run_methods(methods=[:pcss, :glasso_ebic, :nr_or, :nr_or_ebic], structures=[\"$s\"])"
     sbatch --time=12:00:00   run_r_methods.sbatch 256 $s
   done
   ```

   The `#SBATCH` lines of the two job scripts set 16 CPUs per job; add
   `--partition=...` for a partition that allows these time limits. Each
   method writes its own file in `benchmarks/estimations/`, so the nine jobs
   can run at the same time. A job that is stopped can be resubmitted: the
   groups already stored are skipped. Without Slurm, the same calls run
   directly, for instance
   `julia --threads=16 benchmarks/run_methods.jl` (every Julia method and model)
   and `Rscript benchmarks/run_r_methods.R` (every R method and model).

3. **Precision, recall, figures and numbers:** as in
   [From the stored estimations](#from-the-stored-estimations-minutes).

### Computing time and hardware

The fits were run on a Slurm cluster, with 16 CPUs per job (the 16 replicates
of each condition are fit in parallel), on AMD EPYC 73F3 nodes (all Julia jobs
and one R job) and AMD EPYC 7443 nodes (two R jobs), with Julia 1.13.2.
Wall-clock time on one node for the three models, from the logs of the runs:

| Estimator | Time |
|---|---|
| PCSS (EBIC) | 142 h (36 h, 47 h and 59 h for the three jobs) |
| SPACE | 9 h |
| PCSS (γ_q) | 7 h |
| GLASSO | 5 h |
| SCAD, MCP | 20 min each |
| PCGLASSO | 8 min |
| NR (MB), NR (EBIC) | 4 min together |
| **All estimators** | **about 164 h (about 2600 core-hours); 2.5 days with the nine jobs in parallel** |

Most of the time of PCSS (EBIC) goes to the smallest samples: a group of 16
replicates takes about an hour at n = 32 and 64, and about 10 minutes for
n ≥ 256. `gen_data.jl` took about 7 minutes on an AMD EPYC 9384X.

The figure scripts and `pr_table.jl` take TODO minutes in total on a laptop.

## Data

All data are simulated.

- `benchmarks/truths/` (ground truths, about 120 MB): archived at TODO-DOI.
  `gen_data.jl` regenerates them.
- `benchmarks/data/` (samples, about 7 GB): not archived; `gen_data.jl`
  regenerates them from the ground truths.
- `benchmarks/estimations/` (fits of every estimator, about TODO GB):
  archived at TODO-DOI, so that the figures and the numbers can be checked
  without refitting.
- `benchmarks/pr_table.csv`: in this repository.

## Notes

- The ground truths and samples depend on Julia's random number generators
  and on `hash`, which are not guaranteed to give the same values in other
  Julia versions. With Julia 1.13.2 and the recorded Manifest they are
  reproduced exactly; with other versions, the archived ground truths (and
  `gen_data.jl` run on them) give the samples used in the paper.
- Floating-point results of the fits can differ in the last digits between
  CPUs and BLAS builds. The fits in the paper ran on the AMD EPYC nodes listed
  above.
- γ_q is computed by Monte Carlo with 5·10⁴ replicates and a fixed seed
  (`run_methods.jl`), so it is the same in every run.
