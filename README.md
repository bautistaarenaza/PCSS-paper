# Reproduction code for "A Partial Correlation Spike-and-Slab Estimator for Sparse Gaussian Graphical Models"

This repository contains the code that produces the simulation results, the
figures, the table and the numbers quoted in the text of

> B. Arenaza, I. Samengo and S. Risau-Gusman. *A Partial Correlation
> Spike-and-Slab Estimator for Sparse Gaussian Graphical Models.* arXiv
> preprint [arXiv:2611.41577](https://arxiv.org/abs/2611.41577), 2026.

The PCSS estimator itself is implemented in the Julia package
[PartialCorrelationSpikeSlab.jl](https://github.com/bautistaarenaza/PartialCorrelationSpikeSlab.jl)
(version 0.1.0, archived at
[doi:10.5281/zenodo.24663488](https://doi.org/10.5281/zenodo.24663488)), which this repository uses as a
dependency.

## Contents

```
Project.toml, Manifest.toml   Julia environment (Julia 1.13.2), used by every Julia script
LICENSE                       MIT license
make_figures.jl               produces every figure, the table and the in-text numbers
fig_*.jl                      one script per figure (see the map below)
tab_thresholds.jl             the table of thresholds (Table 1)
figs/                         output of the figure scripts; also holds
                              gamma_forest_n64_p256_q0.05.csv and gamma_m_p256_q0.05.csv,
                              the values of Figures 5 and 6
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
  paper_numbers.jl            the numbers quoted in the text, from pr_table.csv
```

The folders `benchmarks/truths/`, `benchmarks/data/`,
`benchmarks/estimations/` and `benchmarks/logs/` are created by the scripts or
by the user. They are not part of the repository; see [Data](#data).

## Map from the paper to the code

Figure and table numbers refer to version 3 of the arXiv preprint.

| Paper | Output | Script | Needs |
|---|---|---|---|
| Figure 1 (the four graphs of Table 1) | drawn in TikZ in the LaTeX source | none | |
| Table 1 (thresholds of the weak-coupling and irrepresentability conditions) | printed | `tab_thresholds.jl` | nothing |
| Figure 2 (overview, Erdős–Rényi, ⟨d⟩ = 17.5) | `figs/overview_er_d17p5_r0p1053.pdf` | `fig_overview.jl` | `truths/`, `estimations/` |
| Figure 3 (precision and recall of PCSS, NR (MB) and MCP, ⟨d⟩ = 2) | `figs/pr_main_d2.pdf` | `fig_pr_main.jl` | `truths/`, `estimations/` |
| Figure 4 (a configuration, appendix) | drawn in TikZ in the LaTeX source | none | |
| Figure 5 (γ_q against m̄ for several d̄, appendix) | `figs/gamma_forest_n64_p256_q0.05.pdf` | `fig_gamma_forest.jl` | `figs/gamma_forest_n64_p256_q0.05.csv` (shipped), or about 4 minutes to recompute with `--recompute` |
| Figure 6 (γ_q against m̄ for several n, appendix) | `figs/gamma_m_p256_q0.05.pdf` | `fig_gamma_m.jl` | `figs/gamma_m_p256_q0.05.csv` (shipped), or recompute with `--recompute` |
| Figure 7 (degrees and clustering of the ground truths, appendix) | `figs/truths_d17p5.pdf` | `fig_truths.jl` | `truths/` |
| Figures 8–12 (overview, other models and ⟨d⟩, appendix) | `figs/overview_{er,torus,pa}_d2_*.pdf`, `figs/overview_{torus,pa}_d17p5_*.pdf` | `fig_overview.jl` | `truths/`, `estimations/` |
| Figure 13 (as Figure 3, ⟨d⟩ = 17.5, appendix) | `figs/pr_main_d17p5.pdf` | `fig_pr_main.jl` | `truths/`, `estimations/` |
| Numbers in the text of the simulations section, of the appendix on the other figures, and of the comparison of d̄ = 1 and d̄ = 2 in the appendix on γ_q | printed | `benchmarks/pr_table.jl`, then `benchmarks/paper_numbers.jl` | `pr_table.csv` (shipped), or `truths/` and `estimations/` to recompute it |

`julia make_figures.jl` runs all of these, and skips, with a message, the
steps whose input is missing. Single steps can be run by name, for instance
`julia make_figures.jl overview pr`; the names are listed at the top of
`make_figures.jl`.

## Requirements

**Julia.** Julia 1.13.2 (for example with `juliaup add 1.13.2`). From the
root of the repository,

```
julia --project=. -e 'import Pkg; Pkg.instantiate()'
```

installs the exact versions recorded in `Manifest.toml`, including
PartialCorrelationSpikeSlab.jl. Every Julia script activates this environment
itself, so they can be run with a plain `julia script.jl` from any folder.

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
and prints the numbers quoted in the text. It takes about 4 minutes.

Without them, `julia make_figures.jl` still produces Table 1, Figures 5 and 6 and the
in-text numbers (from the shipped `pr_table.csv`).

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
     sbatch --time=12:00:00   run_methods.sbatch "run_methods(methods=[:pcss, :pcss_d2, :glasso_ebic, :nr_or, :nr_or_ebic], structures=[\"$s\"])"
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
Approximate wall-clock time on one node for the three models, from the logs of
the runs:

| Estimator | Time |
|---|---|
| PCSS (EBIC) | 142 h (36 h, 47 h and 59 h for the three jobs) |
| SPACE | 9 h |
| PCSS (γ_q), with d̄ = 1 and with d̄ = 2 | about 7 h each |
| GLASSO | 5 h |
| SCAD, MCP | 20 min each |
| PCGLASSO | 8 min |
| NR (MB), NR (EBIC) | 4 min together |
| **All estimators** | **about 171 h (about 2700 core-hours); 2.5 days with the nine jobs in parallel** |

Most of the time of PCSS (EBIC) goes to the smallest samples: a group of 16
replicates takes about an hour at n = 32 and 64, and about 10 minutes for
n ≥ 256. `gen_data.jl` took about 7 minutes on an AMD EPYC 9384X.

## Data

All data are simulated.

- `benchmarks/truths/` (ground truths, about 120 MB) and
  `benchmarks/estimations/` (fits of every estimator, about 350 MB): archived
  together at [doi:10.5281/zenodo.24574158](https://doi.org/10.5281/zenodo.24574158)
  (unzip the archive inside `benchmarks/`), so that the figures and the numbers
  can be checked without refitting. `gen_data.jl` also regenerates the ground truths.
- `benchmarks/data/` (samples, about 7 GB): not archived; `gen_data.jl`
  regenerates them from the ground truths.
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
