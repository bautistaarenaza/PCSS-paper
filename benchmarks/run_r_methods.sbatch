#!/bin/bash
# =====================================================================
# Slurm job for run_r_methods.R.
#
# Submit from the folder that contains run_r_methods.R, data/ and truths/.
# Arguments after the script name go straight to the R script:
#   sbatch run_r_methods.sbatch              # p = 256, every structure
#   sbatch run_r_methods.sbatch 256 torus    # only p = 256, torus
#   sbatch run_r_methods.sbatch all          # every p
# Options given to sbatch override the #SBATCH lines below, e.g. a test run:
#   sbatch --partition=<partition> --time=00:30:00 run_r_methods.sbatch 256 torus
#
# Different p write different estimation files, so one job per p can run at
# the same time.  Never run two jobs on the same p (and structure) at once.
#
# Settings (mean degrees, which n each estimator is fit at) are constants in
# run_r_methods.R.  Groups already stored are reused, so a rerun fits only the
# missing ones (set OVERWRITE in run_r_methods.R to refit).
#
# R comes from the micromamba environment rbench, created from rbench.yml
# (see the header of run_r_methods.R).
#
# The logs/ folder must exist before submitting (Slurm does not create it).
# =====================================================================
#SBATCH --job-name=run_r_methods
#SBATCH --partition=normal         # a partition of our cluster: use one of yours (`sinfo` lists them)
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16          # one worker per replicate (M = 16); read by MC_CORES
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out     # %x = job name, %j = job id; stdout and stderr together

set -euo pipefail

# R from the micromamba environment installed in your home (skipped if absent).
# If R instead comes from environment modules, load it here (e.g. module load R).
R_ENV="${R_ENV:-$HOME/micromamba/envs/rbench}"
[ -d "$R_ENV" ] && export PATH="$R_ENV/bin:$PATH"

cd "$SLURM_SUBMIT_DIR" # data/, truths/, estimations/ are relative to here

# BLAS/OpenMP single-threaded: the parallelism is one forked worker per CPU.
# Pinning here makes the script's own self re-exec unnecessary, so skip it.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RUN_RMETHODS_PINNED=1

echo "job $SLURM_JOB_ID on $(hostname) · ${SLURM_CPUS_PER_TASK:-1} CPUs · args: $* · $(date)"
echo "CPU: $(lscpu | sed -n 's/^Model name: *//p')"
echo "R: $(command -v Rscript)"
Rscript run_r_methods.R "$@"
echo "finished · $(date)"
