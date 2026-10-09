# =====================================================================
# run_methods.jl — run several estimators over the generated datasets.
#
# A single generic harness fits a set of methods over the dataset groups in
# data/p_<p>_<structure>.h5, scoring each against the paired ground truth and
# writing per-method estimates to estimations/<PREFIX>_p<p>_<structure>.h5.
# Estimate m corresponds to dataset replicate m, which (via gen_data.jl)
# corresponds to truth replicate m — estimates, data, and truth are paired by m.
#
# Which data banks are run is set by RUN_STRUCTURES and RUN_DIMS below (the
# defaults of the `structures` and `dims` keywords).  They currently select the
# preferential-attachment ground truths at p = 256 only (the torus and ER banks
# were run earlier); pass `nothing` to run every bank.
#
# Methods are entries in the METHODS registry; adding one is writing a `fit`
# adapter (X, n, p, utri) -> NamedTuple of estimates and a `fields` schema, not
# forking the harness.  The methods shipped here:
#   :glasso_ebic  GLASSO, L1 penalty α chosen per replicate by eBIC   -> "GLASSO_eBIC"
#   :glasso_aic   GLASSO, L1 penalty α chosen per replicate by AIC    -> "GLASSO_AIC"
#                 (not in DEFAULT_METHODS; request it explicitly)
#   :nr_and       nodewise regression (Meinshausen–Bühlmann), AND rule -> "NR_AND_a<100α>"
#   :nr_or        nodewise regression (Meinshausen–Bühlmann), OR rule  -> "NR_OR_a<100α>"
#   :mbayr        mBayR, penalty from the forest quantile calibration -> "mBayR_n<npath>_q<100q>"
#   :mbayr_ebic   mBayR, penalty chosen per replicate by eBIC         -> "mBayR_eBIC_n<npath>"
#
# GLASSO runs on the correlation matrix S = cor(X) (the standardization mBayR
# uses internally), so the penalty is uniform across edges; the precision is
# reduced to partial correlations before storage and scales are un-standardized
# (λ̂_i = √Θ̂_ii/σ̂_i), matching mBayR's R / lambda outputs so all method files
# share the lambda (p×M) + R (L×M) schema.  α plays the role mBayR's γ does.
# Nodewise regression uses the MB2006 finite-sample penalty at level α; it stores
# a symmetrized-coefficient R (zero off the kept edge set) so it slots into the
# same precision/recall scoring, plus the per-node penalty it used.
#
# The two mBayR variants share the same output schema and differ only in how the
# penalty γ is chosen (extreme-value quantile vs. eBIC over a γ-grid anchored at
# that quantile).  The quantile γ_q_forest(n, p, q) depends on the data only
# through (n, p), so it is computed once per (n, p, q) with a fixed seed and
# shared by every replicate and both variants.
#
# Cached estimates.  An existing "<dataset_group>_fit" group is reused only if
# its stored settings (the method's `attrs`) equal the current ones; otherwise
# it is refit.  This matters because the file PREFIX encodes only some knobs
# (e.g. GLASSO_γ_EBIC or the mBayR calibration are not in it).
#
# Output (estimations/<PREFIX>_p<p>_<structure>.h5), one group per dataset group:
#   group "<dataset_group>_fit", arrays per method's `fields` schema:
#     GLASSO_*: lambda(p×M) R(L×M) alpha(M) score(M) edges(M)
#     mBayR*  : lambda(p×M) R(L×M) eta(M)   gamma(M)
#     NR_*    : penalty(p×M) R(L×M) edges(M)
#   + dataset descriptors (structure,p,degree,signal,n,m_edges,M,truth_group)
#     and per-method settings.
#
# Console output: per dataset group, one header line plus one line per method
# giving the mean precision/recall of R̂ over the group's replicates.
#
# Usage:
#   julia -t auto run_methods.jl                              # all methods, default banks
#   include("run_methods.jl"); run_methods()
#   include("run_methods.jl"); run_methods(methods=[:glasso_ebic, :glasso_aic])
#   include("run_methods.jl"); run_methods(methods=[:mbayr, :mbayr_ebic])  # both mBayR variants
#   include("run_methods.jl"); run_methods(dims=[64], structures=[:torus, :er], overwrite=true)
#   include("run_methods.jl"); run_methods(structures=[:torus, :er, :pa])  # all three at p = 256
#   include("run_methods.jl"); run_methods(dims=nothing, structures=nothing)  # every bank
# =====================================================================

using HDF5, Printf, LinearAlgebra, Dates
using LinearAlgebra.LAPACK: syevr!
using Statistics: cor, std, mean
using Random: Xoshiro
using StatsFuns: norminvcdf
using FastLapackInterface: HermitianEigenWs

const DATA_DIR = "data/"
const TRUTHS_DIR = "truths/"
const EST_DIR = "estimations/"

# Data banks to run (defaults of run_methods' `structures` and `dims`).
# `nothing` means no restriction.
const RUN_STRUCTURES = ["pa"]
const RUN_DIMS = [256]

const MBAYR_PATH = joinpath(@__DIR__, "..", "src", "mBayR.jl")

# Load mBayR at top level.  Under Julia ≥ 1.12 a binding must exist before any
# function that references it is compiled, so deferring the include to runtime
# triggers a world-age warning — including here avoids it.  (Cost: a GLASSO-only
# run now also loads the mBayR module and its FastLapackInterface dependency.)
@isdefined(mBayR) || include(MBAYR_PATH)
using .mBayR

# GLASSO penalty path (per realization, scaled to the data's correlations)
const GLASSO_γ_EBIC = 0.5
const N_ALPHA = 30                 # number of α values on the path
const ALPHA_LO_FRAC = 1e-3       # smallest α as a fraction of max |off-diag S|
const GLASSO_ABSTOL = 1e-4
const GLASSO_RELTOL = 1e-4
const GLASSO_MAXITER = 200

# Nodewise-regression (Meinshausen–Bühlmann) knobs.  The MB2006 finite-sample
# penalty controls the expected number of falsely connected nodes at level α.
const NR_ALPHA = 0.05        # MB familywise level (method-level knob)
const NR_SIGMA_MODE = :residual       # noise scale σ̂_i: :residual (one refit) | :unit
const NR_CD_MAXITER = 1000     # coordinate-descent iterations per node lasso
const NR_CD_TOL = 1e-7       # coordinate-descent convergence tolerance

# strict upper-triangle index list (must match all_pairs in structures.jl)
utri_pairs(p::Int) = [(i, j) for j in 2:p for i in 1:j-1]

# data bank files are per (p, structure):  "p_<p>_<structure>.h5"
file_dim(fname::AbstractString) = parse(Int, match(r"^p_(\d+)", fname).captures[1])
file_structure(fname::AbstractString) = match(r"^p_\d+_(.+)\.h5$", fname).captures[1]

# bank files in `data_dir` restricted to the requested dims and structures
function select_banks(data_dir, dims, structures)
  files = sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(data_dir)))
  dims === nothing || (files = filter(f -> file_dim(f) in Set(dims), files))
  structures === nothing || (files = filter(f -> file_structure(f) in Set(String.(structures)), files))
  return files
end

# current wall-clock time in Argentina (ART = UTC−3, no DST)
art_now() = Dates.format(now(UTC) - Hour(3), "yyyy-mm-dd HH:MM:SS")

# =====================================================================
# GLASSO solver + IC penalty selection
# =====================================================================

# Buffers reused across the α path of one replicate.
struct GlassoBuffers{E}
  M::Matrix{Float64}      # ρ(Z − U) − S  (overwritten by the eigensolve)
  Θ::Matrix{Float64}      # smooth iterate
  eigws::E                # preallocated symmetric-eigen (syevr!) workspace
end

function GlassoBuffers(p::Int)
  M = zeros(p, p)
  GlassoBuffers(M, zeros(p, p), HermitianEigenWs(M; vecs=true))
end

# minimize  −logdet Θ + ⟨S,Θ⟩ + α‖Θ‖₁(off-diag) by ADMM.  S is a correlation matrix.
# (Z, U) is the split variable and scaled dual; they are read as the warm start
# and overwritten with the solution.  Z is the sparse precision estimate (exact
# zeros from the soft-threshold).
function glasso_admm!(Z::Matrix{Float64}, U::Matrix{Float64}, S::AbstractMatrix{Float64},
  α::Float64, buf::GlassoBuffers;
  ρ::Float64=1.0, max_iter::Int=200, abstol::Float64=1e-6, reltol::Float64=1e-4)
  p = size(S, 1)
  M, Θ = buf.M, buf.Θ
  thr = α / ρ
  for _ in 1:max_iter
    @inbounds @. M = ρ * (Z - U) - S
    ev, Q = syevr!(buf.eigws, 'V', 'A', 'U', M, 0.0, 0.0, 0, 0, -1.0)   # M = Q diag(ev) Q'
    @inbounds for i in 1:p
      si = sqrt((ev[i] + sqrt(ev[i]^2 + 4ρ)) / (2ρ))
      @simd for r in 1:p
        Q[r, i] *= si
      end
    end
    BLAS.syrk!('U', 'N', 1.0, Q, 0.0, Θ)
    LinearAlgebra.copytri!(Θ, 'U')

    # Z-update (soft-threshold off the diagonal), dual update and the norms of
    # the stopping rule, in one pass.  U_new = U + Θ − Z_new = (Θ + U) − Z_new.
    r² = 0.0                                   # ‖Θ − Z‖²          (primal residual)
    s² = 0.0                                   # ‖Z − Z_prev‖²     (dual residual / ρ)
    nΘ² = 0.0
    nZ² = 0.0
    nU² = 0.0
    @inbounds for j in 1:p, i in 1:p
      θ = Θ[i, j]
      v = θ + U[i, j]
      z = i == j ? v : sign(v) * max(abs(v) - thr, 0.0)
      u = v - z
      r² += (θ - z)^2
      s² += (z - Z[i, j])^2
      nΘ² += θ^2
      nZ² += z^2
      nU² += u^2
      Z[i, j] = z
      U[i, j] = u
    end

    # ---- Boyd et al. (2011) §3.3.1 stopping criterion --------------------
    r_norm = sqrt(r²)                          # ‖primal residual‖_F
    s_norm = ρ * sqrt(s²)                      # ‖dual residual‖_F,  s = ρ(Zᵏ − Zᵏ⁻¹)
    ε_pri = p * abstol + reltol * sqrt(max(nΘ², nZ²))
    ε_dual = p * abstol + reltol * ρ * sqrt(nU²)   # y = ρU
    (r_norm ≤ ε_pri && s_norm ≤ ε_dual) && break
  end
  return Z
end

# precision → partial correlations:  R_ij = −Θ_ij / √(Θ_ii Θ_jj),  R_ii = 0.
function precision_to_partialcorr(Θ::AbstractMatrix{<:Real})
  p = size(Θ, 1)
  d = sqrt.(diag(Θ))
  R = Matrix{Float64}(undef, p, p)
  @inbounds for j in 1:p
    for i in 1:p
      R[i, j] = i == j ? 0.0 : -Θ[i, j] / (d[i] * d[j])
    end
  end
  return R
end

# log-spaced α path from ALPHA_LO_FRAC·αmax up to αmax = max_{i<j}|S_ij|
# (αmax is the empty-graph threshold).
function alpha_path(S::AbstractMatrix{Float64})
  p = size(S, 1)
  αmax = 0.0
  @inbounds for j in 2:p, i in 1:j-1
    a = abs(S[i, j])
    a > αmax && (αmax = a)
  end
  αmax ≤ 0 && return Float64[]
  return exp.(LinRange(log(ALPHA_LO_FRAC * αmax), log(αmax), N_ALPHA))
end

# −2·loglikelihood (up to the model-independent constant): n·(tr SΘ − logdet Θ).
# logdet is taken PD-safely from the spectrum (the split variable can drift off
# the PD cone after soft-thresholding).
function neg2_loglik(S::AbstractMatrix{Float64}, Θ::AbstractMatrix{Float64}, n::Int)
  trSΘ = dot(S, Θ)                             # S, Θ symmetric ⇒ ⟨S,Θ⟩ = tr SΘ
  ev = eigvals(Symmetric(Θ))
  logdetΘ = sum(x -> log(max(x, 1e-12)), ev)
  return n * (trSΘ - logdetΘ)
end

@inline function nnz_offdiag_upper(Θ::AbstractMatrix)
  c = 0
  @inbounds for j in 2:size(Θ, 1), i in 1:j-1
    Θ[i, j] != 0 && (c += 1)
  end
  return c
end

# fit GLASSO along the path; pick the precision minimizing the criterion.
# The path is traversed from the largest α (empty graph) down, each fit
# warm-started from the previous one.
function glasso_select(S::AbstractMatrix{Float64}, n::Int; criterion::Symbol)
  p = size(S, 1)
  best_score = Inf
  best_Θ = Matrix{Float64}(I, p, p)        # fallback: empty graph
  best_α = NaN
  best_edges = 0
  Z = Matrix{Float64}(I, p, p)
  U = zeros(p, p)
  buf = GlassoBuffers(p)
  for α in reverse(alpha_path(S))
    glasso_admm!(Z, U, S, α, buf; max_iter=GLASSO_MAXITER,
      abstol=GLASSO_ABSTOL, reltol=GLASSO_RELTOL)
    edges = nnz_offdiag_upper(Z)
    pen = criterion === :ebic ? edges * log(n) + 4 * GLASSO_γ_EBIC * edges * log(p) : 2.0 * edges
    score = neg2_loglik(S, Z, n) + pen
    if score ≤ best_score                  # ≤ : on ties keep the smallest α
      best_score, best_α, best_edges = score, α, edges
      copyto!(best_Θ, Z)
    end
  end
  return (Θ=best_Θ, α=best_α, edges=best_edges, score=best_score)
end

# =====================================================================
# Method registry
#
# A Method bundles: the output filename PREFIX, the storage `fields` schema
# (name => kind, kind ∈ :scalar | :vec_p | :vec_L) used to allocate, fill, and
# write generically, per-method `attrs` (the settings, written to each group and
# checked before reusing a cached group), and a `fit` adapter
# (X, n, p, utri) -> NamedTuple whose fields match the schema.
# =====================================================================
struct Method
  prefix::String
  fields::Vector{Tuple{Symbol,Symbol}}
  attrs::Dict{String,Any}
  fit::Function
end

# ---- GLASSO adapter (shared by eBIC / AIC via `criterion`) ----
function fit_glasso(X, n, p, utri; criterion::Symbol)
  S = cor(X)
  sel = glasso_select(S, n; criterion=criterion)
  Rmat = precision_to_partialcorr(sel.Θ)
  R = [Rmat[i, j] for (i, j) in utri]                          # L-vector (utri)
  sd = std.(eachcol(X), corrected=false)
  lambda = [sqrt(max(sel.Θ[i, i], 0.0)) / sd[i] for i in 1:p]  # data-scale scales
  return (lambda=lambda, R=R, alpha=sel.α, score=sel.score, edges=Float64(sel.edges))
end

const GLASSO_FIELDS = [(:lambda, :vec_p), (:R, :vec_L),
  (:alpha, :scalar), (:score, :scalar), (:edges, :scalar)]
function glasso_attrs(crit::Symbol)
  a = Dict{String,Any}("method" => "GLASSO", "criterion" => String(crit),
    "n_alpha" => N_ALPHA, "alpha_lo_frac" => ALPHA_LO_FRAC,
    "glasso_abstol" => GLASSO_ABSTOL, "glasso_reltol" => GLASSO_RELTOL, "glasso_max_iter" => GLASSO_MAXITER)
  crit === :ebic && (a["gamma_ebic"] = GLASSO_γ_EBIC)
  return a
end

# mBayR knobs (method-level).  n_path is the number of γ-continuation stages:
# for the quantile variant it ramps up to the single target γ; for the eBIC
# variant it is the ramp used to fit each candidate γ on the grid.  q is the
# upper quantile of the extreme-value calibration the quantile variant uses to
# pick γ.  n_path and q are encoded in the method PREFIX
# (mBayR_n<npath>_q<100q>, mBayR_eBIC_n<npath>); the other knobs are recorded in
# the group attributes.
const MBAYR_NPATH = 4            # quantile variant: stages to the target γ
const MBAYR_Q = 0.95             # quantile variant: extreme-value quantile for γ
const MBAYR_EBIC_NPATH = 4       # eBIC variant: stages per candidate γ
const MBAYR_γ_EBIC = 0.5         # eBIC variant: Extended-BIC parameter
const MBAYR_EBIC_ANCHOR_Q = 0.95 # eBIC variant: quantile the γ-grid is centred on
const MBAYR_EBIC_K = 25          # eBIC variant: number of grid points
const MBAYR_EBIC_SPAN = 8.0      # eBIC variant: grid spans anchor/span … anchor·span

# Forest calibration γ_q_forest(n, p, q; m, d̄): edge budget, degree bound,
# Monte Carlo replicates and seed.
const MBAYR_M = 5
const MBAYR_DBAR = 2
const MBAYR_GAMMA_NREPS = 50_000
const MBAYR_GAMMA_SEED = 0x6A11

# γ_q_forest depends on the data only through (n, p), so it is computed once per
# (n, p, q) and shared by all replicates, threads and both mBayR variants.  The
# fixed seed makes it reproducible across runs.
const _GAMMA_Q = Dict{Tuple{Int,Int,Float64},Float64}()
const _GAMMA_Q_LOCK = ReentrantLock()

function gamma_q(n::Int, p::Int, q::Float64)
  lock(_GAMMA_Q_LOCK) do
    get!(_GAMMA_Q, (n, p, q)) do
      mBayR.γ_q_forest(n, p, q; m=MBAYR_M, d̄=MBAYR_DBAR, nreps=MBAYR_GAMMA_NREPS,
        rng=Xoshiro(MBAYR_GAMMA_SEED))
    end
  end
end

const MBAYR_CALIB_ATTRS = Dict{String,Any}("calibration" => "forest", "m" => MBAYR_M,
  "dbar" => MBAYR_DBAR, "gamma_nreps" => MBAYR_GAMMA_NREPS, "gamma_seed" => Int(MBAYR_GAMMA_SEED))

# ---- mBayR adapters (module loaded at top of file) ----
# Quantile variant: γ = γ_q_forest(n, p, q), fit directly at that γ.
function fit_mbayr(X, n, p, utri; n_path::Int=MBAYR_NPATH, q::Float64=MBAYR_Q)
  fit = mBayR_fit(; X=X, γ=gamma_q(n, p, q), n_path=n_path)
  R = [fit.R[i, j] for (i, j) in utri]
  return (lambda=fit.lambda, R=R, eta=fit.eta, gamma=fit.gamma)
end

# eBIC variant: γ chosen by minimizing eBIC over a log-spaced grid centred on
# γ_q_forest(n, p, MBAYR_EBIC_ANCHOR_Q).  Returns the same fields as the
# quantile variant; `gamma` is the eBIC-selected penalty.
function fit_mbayr_ebic(X, n, p, utri; n_path::Int=MBAYR_EBIC_NPATH)
  grid = gamma_q(n, p, MBAYR_EBIC_ANCHOR_Q) .*
         exp.(LinRange(-log(MBAYR_EBIC_SPAN), log(MBAYR_EBIC_SPAN), MBAYR_EBIC_K))
  fit = mBayR_fit(; X=X, criterion=:ebic, γ_ebic=MBAYR_γ_EBIC, γ_grid=grid, n_path=n_path)
  R = [fit.R[i, j] for (i, j) in utri]
  return (lambda=fit.lambda, R=R, eta=fit.eta, gamma=fit.gamma)
end

const MBAYR_FIELDS = [(:lambda, :vec_p), (:R, :vec_L),
  (:eta, :scalar), (:gamma, :scalar)]

# =====================================================================
# Nodewise regression (Meinshausen–Bühlmann, 2006)
#
# For each node i, regress the standardized column X_i on all others with a
# lasso; an edge (i,j) is a candidate iff i selects j (and/or j selects i).
# The AND rule keeps (i,j) iff both directions select; OR keeps it iff either.
#
# Penalty (MB2006 finite-sample level, controlling the expected number of
# falsely connected nodes at level α):
#     λ_i = (σ̂_i / √n) · Φ⁻¹(1 − α / (2 p²))
# under the (1/2n)‖·‖² + λ‖β‖₁ objective with unit-variance predictors.  Columns
# are standardized to unit variance, so the design term (1/n)‖X_j‖² = 1.  The
# noise scale σ̂_i is either taken as 1 (:unit) or estimated from the residual
# RMS of an initial σ̂=1 fit and the lasso re-run once with the updated λ_i
# (:residual, the default).
# =====================================================================

@inline soft(z, λ) = sign(z) * max(abs(z) - λ, 0.0)

# standardize columns to mean 0 and (1/n)‖col‖² = 1 (population std)
function standardize_cols(X)
  n, p = size(X)
  Xs = Matrix{Float64}(undef, n, p)
  @inbounds for j in 1:p
    col = view(X, :, j)
    μ = mean(col)
    σ = std(col; corrected=false)
    σ = σ == 0 ? 1.0 : σ
    @. Xs[:, j] = (col - μ) / σ
  end
  return Xs
end

# lasso of standardized column a on all other columns (coordinate descent).
# Objective (1/2n)‖X_a − Σ_{k≠a} β_k X_k‖² + λ‖β‖₁, with (1/n)‖X_k‖² = 1.
# Warm-starts from (β, r) where r = X_a − Σ_{k≠a} β_k X_k, so a re-run reuses
# the previous solution.  Mutates β and r in place.
function nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter, tol)
  @inbounds for _ in 1:max_iter
    maxΔ = 0.0
    for j in 1:p
      j == a && continue
      xj = view(Xs, :, j)
      ρ = dot(xj, r) / n + β[j]           # (1/n) xj·r + β_j·(1/n)‖xj‖²
      newβ = soft(ρ, λ)
      Δ = newβ - β[j]
      if Δ != 0.0
        @. r -= Δ * xj
        β[j] = newβ
        maxΔ = max(maxΔ, abs(Δ))
      end
    end
    maxΔ < tol && break
  end
  return β, r
end

# ---- nodewise-regression adapter (shared by AND / OR via `rule`) ----
function fit_nodewise(X, n, p, utri; rule::Symbol, α::Float64=NR_ALPHA,
  sigma_mode::Symbol=NR_SIGMA_MODE, max_iter::Int=NR_CD_MAXITER, tol::Float64=NR_CD_TOL)
  Xs = standardize_cols(X)
  z = norminvcdf(1 - α / (2 * p^2))       # Φ⁻¹(1 − α/(2p²))
  B = zeros(p, p)                         # B[a, k] = node-a lasso coef on node k
  penalty = zeros(p)                      # λ_i actually used per node
  β = zeros(p)
  r = zeros(n)
  for a in 1:p
    fill!(β, 0.0)
    @views r .= Xs[:, a]                  # residual for β = 0
    λ = z / sqrt(n)                       # σ̂ = 1 initial penalty
    nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter=max_iter, tol=tol)
    if sigma_mode === :residual
      s = count(!iszero, β)               # selected predictors (β[a] stays 0)
      σ̂ = sqrt(sum(abs2, r) / max(n - s, 1))
      λ = σ̂ * z / sqrt(n)                 # re-run once with the updated scale
      nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter=max_iter, tol=tol)
    end
    penalty[a] = λ
    @inbounds for k in 1:p
      B[a, k] = β[k]
    end
  end
  # apply the edge rule and store symmetrized coefficients on kept edges
  R = zeros(p, p)
  edges = 0
  @inbounds for j in 2:p, i in 1:j-1
    bij = B[i, j]
    bji = B[j, i]
    keep = rule === :and ? (bij != 0.0 && bji != 0.0) : (bij != 0.0 || bji != 0.0)
    if keep
      R[i, j] = R[j, i] = (bij + bji) / 2
      edges += 1
    end
  end
  Rutri = [R[i, j] for (i, j) in utri]
  return (penalty=penalty, R=Rutri, edges=Float64(edges))
end

const NR_FIELDS = [(:penalty, :vec_p), (:R, :vec_L), (:edges, :scalar)]
nr_attrs(rule) = Dict{String,Any}("method" => "nodewise", "rule" => String(rule),
  "alpha" => NR_ALPHA, "sigma_mode" => String(NR_SIGMA_MODE), "penalty" => "FSR")

# α as a two-digit percentage for the file PREFIX: 0.05 -> "05", 0.10 -> "10"
nr_alpha_tag() = @sprintf("%02d", round(Int, 100 * NR_ALPHA))

const METHODS = Dict{Symbol,Method}(
  :glasso_ebic => Method("GLASSO_eBIC", GLASSO_FIELDS, glasso_attrs(:ebic),
    (X, n, p, utri) -> fit_glasso(X, n, p, utri; criterion=:ebic)),
  :glasso_aic => Method("GLASSO_AIC", GLASSO_FIELDS, glasso_attrs(:aic),
    (X, n, p, utri) -> fit_glasso(X, n, p, utri; criterion=:aic)),
  :nr_and => Method("NR_AND_a$(nr_alpha_tag())", NR_FIELDS, nr_attrs(:and),
    (X, n, p, utri) -> fit_nodewise(X, n, p, utri; rule=:and)),
  :nr_or => Method("NR_OR_a$(nr_alpha_tag())", NR_FIELDS, nr_attrs(:or),
    (X, n, p, utri) -> fit_nodewise(X, n, p, utri; rule=:or)),
  :mbayr => Method("mBayR_n$(MBAYR_NPATH)_q$(round(Int, 100 * MBAYR_Q))", MBAYR_FIELDS,
    merge(Dict{String,Any}("method" => "mBayR", "criterion" => "gamma_q",
        "n_path" => MBAYR_NPATH, "q" => MBAYR_Q), MBAYR_CALIB_ATTRS),
    fit_mbayr),
  :mbayr_ebic => Method("mBayR_eBIC_n$(MBAYR_EBIC_NPATH)", MBAYR_FIELDS,
    merge(Dict{String,Any}("method" => "mBayR", "criterion" => "ebic",
        "n_path" => MBAYR_EBIC_NPATH, "gamma_ebic" => MBAYR_γ_EBIC,
        "anchor_q" => MBAYR_EBIC_ANCHOR_Q, "K" => MBAYR_EBIC_K, "span" => MBAYR_EBIC_SPAN),
      MBAYR_CALIB_ATTRS),
    fit_mbayr_ebic),
)

const DEFAULT_METHODS = [:glasso_ebic, :nr_and, :nr_or, :mbayr, :mbayr_ebic]

# =====================================================================
# Generic per-method storage (allocate / fill / NaN-fill from the schema)
# =====================================================================
function alloc_store(fields, p, L, M)
  store = Dict{Symbol,Array{Float64}}()
  for (name, kind) in fields
    store[name] = kind === :scalar ? zeros(Float64, M) :
                  kind === :vec_p ? zeros(Float64, p, M) :
                  zeros(Float64, L, M)
  end
  return store
end

function fill_col!(store, fields, m, est)
  for (name, kind) in fields
    v = getproperty(est, name)
    if kind === :scalar
      store[name][m] = Float64(v)
    else
      @views store[name][:, m] .= v
    end
  end
end

function nan_col!(store, fields, m)
  for (name, kind) in fields
    if kind === :scalar
      store[name][m] = NaN
    else
      @views store[name][:, m] .= NaN
    end
  end
end

# true iff a stored group was fit with the current settings `attrs`
function settings_match(stored, attrs::Dict{String,Any})
  for (k, v) in attrs
    haskey(stored, k) || return false
    read(stored[k]) == v || return false
  end
  return true
end

# mean precision / recall of the estimated support over a config's replicates.
# Failed replicates (NaN columns) are skipped.  Precision is undefined for an
# empty prediction (tp+fp = 0), so such replicates are dropped from the precision
# mean specifically; precision is NaN only if NO replicate predicted any edge.
function pr_mean(Rstore::AbstractMatrix{Float64}, utriRs::AbstractMatrix{Float64}, M::Int)
  psum = 0.0
  pcnt = 0          # precision: replicates with a non-empty prediction
  rsum = 0.0
  rcnt = 0          # recall: all scored (non-failed) replicates
  @inbounds for m in 1:M
    any(isnan, view(Rstore, :, m)) && continue
    tp = 0
    fp = 0
    fn = 0
    for k in axes(Rstore, 1)
      e = Rstore[k, m] != 0
      t = utriRs[k, m] != 0
      tp += e && t
      fp += e && !t
      fn += !e && t
    end
    if (tp + fp) > 0                          # skip empty predictions for precision
      psum += tp / (tp + fp)
      pcnt += 1
    end
    rsum += (tp + fn) > 0 ? tp / (tp + fn) : 0.0
    rcnt += 1
  end
  prec = pcnt == 0 ? NaN : psum / pcnt
  rec = rcnt == 0 ? NaN : rsum / rcnt
  return (prec, rec)
end

# =====================================================================
# Console output (one header line + one line per method, per dataset group)
# =====================================================================
function print_header(p, structure, degree, signal, n, M)
  @printf("── p=%d %s │ degree=%.2f signal=%.3f n=%d │ M=%d ──\n",
    p, structure, degree, signal, n, M)
end

function print_method_line(prefix, prec, rec; nfail=0, cached=false, stale=false)
  tag = cached ? "  (cached)" :
        nfail > 0 ? @sprintf("  [nfail=%d]", nfail) :
        stale ? "  (settings changed, refit)" : ""
  pstr = isnan(prec) ? "  -  " : @sprintf("%.3f", prec)
  rstr = isnan(rec) ? "  -  " : @sprintf("%.3f", rec)
  @printf("   %-14s  precision %s   recall %s%s\n", prefix, pstr, rstr, tag)
end

# =====================================================================
# Harness.  Fits the chosen methods over the selected dataset groups; the M
# replicate fits within a group run over Threads.nthreads() threads (BLAS pinned
# to one thread, as each fit is small single-threaded linear algebra).  HDF5 I/O
# stays on the main thread.  Launch with `julia -t auto run_methods.jl`.
#
#   dims, structures : restrict to these p and ground-truth structures
#                      (`nothing` ⇒ no restriction)
#   overwrite        : refit every group, cached or not
#   check_settings   : refit cached groups whose stored settings differ from
#                      the method's current `attrs`
# =====================================================================
function run_methods(; methods=DEFAULT_METHODS, dims=RUN_DIMS, structures=RUN_STRUCTURES,
  data_dir=DATA_DIR, truths_dir=TRUTHS_DIR, est_dir=EST_DIR,
  overwrite::Bool=false, check_settings::Bool=true,
  blas_threads::Int=1, verbose::Bool=false)
  mkpath(est_dir)
  blas0 = BLAS.get_num_threads()
  BLAS.set_num_threads(blas_threads)
  Threads.nthreads() == 1 && @warn "running fits serially — start Julia with `-t auto` to parallelize"
  t0 = time()
  total_fail = 0
  try
    files = select_banks(data_dir, dims, structures)
    @printf("running [%s] on [%s] · %d thread(s) · BLAS %d · %s\n",
      join(string.(methods), ", "), join(files, ", "),
      Threads.nthreads(), blas_threads, art_now())
    isempty(files) && @warn "no data bank in $data_dir matches dims = $dims, structures = $structures"

    for f in files
      p_f = file_dim(f)
      s_f = file_structure(f)

      din = h5open(joinpath(data_dir, f), "r")
      tin = h5open(joinpath(truths_dir, f), "r")
      eouts = Dict{Symbol,HDF5.File}()
      try
        for meth in methods
          pref = METHODS[meth].prefix
          eouts[meth] = h5open(joinpath(est_dir, "$(pref)_p$(p_f)_$(s_f).h5"), "cw")
        end

        for g in keys(din)
          a = attributes(din[g])
          p = read(a["p"])
          n = read(a["n"])
          M = read(a["M"])
          degree = read(a["degree"])
          signal = read(a["signal"])
          tgroup = read(a["truth_group"])
          L = p * (p - 1) ÷ 2
          utri = utri_pairs(p)

          print_header(p, s_f, degree, signal, n, M)
          Xs = read(din[g]["Xs"])                  # n × p × M (read once, all methods)
          utriRs = read(tin[tgroup]["utriRs"])     # L × M ground-truth partial corrs

          for meth in methods
            reg = METHODS[meth]
            eout = eouts[meth]
            eg = g * "_fit"

            # cached with the current settings: read back stored R, report, skip refit
            stale = false
            if haskey(eout, eg)
              if !overwrite && (!check_settings || settings_match(attributes(eout[eg]), reg.attrs))
                prec, rec = pr_mean(read(eout[eg]["R"]), utriRs, M)
                print_method_line(reg.prefix, prec, rec; cached=true)
                continue
              end
              stale = !overwrite
              delete_object(eout, eg)
            end

            store = alloc_store(reg.fields, p, L, M)
            failed = zeros(Bool, M)             # Vector{Bool}: safe to write from threads
            errs = Vector{Any}(undef, M)
            Threads.@threads for m in 1:M
              try
                est = reg.fit(view(Xs, :, :, m), n, p, utri)
                fill_col!(store, reg.fields, m, est)
              catch err
                failed[m] = true
                errs[m] = err
                nan_col!(store, reg.fields, m)
              end
            end
            nfail = count(failed)
            total_fail += nfail
            if verbose && nfail > 0
              for m in findall(failed)
                @warn "fit failed" method = reg.prefix group = g replicate = m error = sprint(showerror, errs[m])
              end
            end

            prec, rec = pr_mean(store[:R], utriRs, M)
            print_method_line(reg.prefix, prec, rec; nfail=nfail, stale=stale)

            grp = create_group(eout, eg)
            for (name, _) in reg.fields
              grp[String(name)] = store[name]
            end
            b = attributes(grp)
            for key in ("structure", "p", "degree", "signal", "n", "m_edges", "M", "truth_group")
              haskey(a, key) && (b[key] = read(a[key]))
            end
            b["data_group"] = g
            for (k, v) in reg.attrs
              b[k] = v
            end
            flush(eout)                         # on disk now: a killed job keeps finished groups
          end
          flush(stdout)
        end
      finally
        for fid in values(eouts)
          close(fid)
        end
        close(tin)
        close(din)
      end
    end
    @printf("done · %.1f min · %d failure(s) · %s\n",
      (time() - t0) / 60, total_fail, art_now())
  finally
    BLAS.set_num_threads(blas0)
  end
  return nothing
end

# =====================================================================
# Read-back helpers (keyed by method PREFIX, since files are per-method)
# =====================================================================
"List every stored estimation for a method PREFIX across its est files."
function read_estimation_manifest(prefix::AbstractString; est_dir=EST_DIR)
  rows = NamedTuple[]
  for f in sort(filter(s -> startswith(s, prefix * "_p") && endswith(s, ".h5"), readdir(est_dir)))
    h5open(joinpath(est_dir, f), "r") do fid
      for g in keys(fid)
        a = attributes(fid[g])
        push!(rows, (; file=f, group=g,
          structure=read(a["structure"]), p=read(a["p"]),
          degree=read(a["degree"]), signal=read(a["signal"]),
          n=read(a["n"]), M=read(a["M"])))
      end
    end
  end
  return rows
end

"Load all stored arrays for one dataset group of a method PREFIX, as a Dict."
function load_estimation(prefix::AbstractString, p::Integer, structure,
  data_group::AbstractString; est_dir=EST_DIR)
  g = endswith(data_group, "_fit") ? data_group : data_group * "_fit"
  file = joinpath(est_dir, "$(prefix)_p$(p)_$(structure).h5")
  h5open(file, "r") do fid
    haskey(fid, g) || error("estimation $g not found in $file")
    grp = fid[g]
    return Dict(k => read(grp[k]) for k in keys(grp))
  end
end

# ---- run -------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
  run_methods()
end
