#!/bin/bash
# =====================================================================
# Slurm job for run_methods.jl.
#
# Submit from the folder that contains run_methods.jl, data/ and truths/:
#   sbatch run_methods.sbatch                       # full run: run_methods()
#   sbatch run_methods.sbatch 'run_methods(methods=[:pcss])'   # any Julia call
# Options given to sbatch override the #SBATCH lines below, e.g. a test run:
#   sbatch --partition=<partition> --time=00:30:00 run_methods.sbatch \
#     'run_methods(methods=[:pcss], est_dir="estimations_test/")'
#
# Settings (methods, structures, p) are constants in run_methods.jl.  Groups
# already stored are reused when their settings match, so a rerun fits only the
# missing or changed ones (pass overwrite=true to refit).
#
# The Julia environment is the one in the root folder (Project.toml,
# Manifest.toml), which run_methods.jl activates.  Set it up once with
#   julia --project=.. -e 'import Pkg; Pkg.instantiate()'
# from this folder.
#
# The logs/ folder must exist before submitting (Slurm does not create it).
# =====================================================================
#SBATCH --job-name=run_methods
#SBATCH --partition=normal         # a partition of our cluster: use one of yours (`sinfo` lists them)
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16          # one thread per replicate (M = 16); more would sit idle
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out     # %x = job name, %j = job id; stdout and stderr together

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"                 # data/, truths/, estimations/ are relative to here

# Use exactly the CPUs Slurm gave us: BLAS single-threaded, one Julia thread per CPU.
export OPENBLAS_NUM_THREADS=1
NTHREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "job $SLURM_JOB_ID on $(hostname) · $NTHREADS threads · $(date)"
echo "CPU: $(lscpu | sed -n 's/^Model name: *//p')"
echo "julia: $(julia --version)"

if [ $# -eq 0 ]; then
  julia --threads="$NTHREADS" run_methods.jl
else
  julia --threads="$NTHREADS" -e "include(\"run_methods.jl\"); $1"
fi

echo "finished · $(date)"
