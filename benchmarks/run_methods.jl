# =====================================================================
# run_methods.jl — fit several estimators to the generated datasets.
#
# Reads data/p_<p>_<structure>.h5 and the paired ground truths in truths/, and
# writes one file estimations/<PREFIX>_p<p>_<structure>.h5 per method.
# Estimate m, dataset m and ground truth m are paired.
#
# Methods (METHODS registry, PREFIX in brackets):
#   :glasso_ebic  GLASSO, α by EBIC                          [GLASSO_eBIC]
#   :glasso_aic   GLASSO, α by AIC                           [GLASSO_AIC]
#   :nr_and       nodewise regression, AND rule, MB penalty  [NR_AND_a<100α>_<σ>]
#   :nr_or        nodewise regression, OR rule, MB penalty   [NR_OR_a<100α>_<σ>]
#   :nr_and_ebic  nodewise regression, AND rule, EBIC        [NR_AND_eBIC]
#   :nr_or_ebic   nodewise regression, OR rule, EBIC         [NR_OR_eBIC]
#   :pcss         PCSS, γ = γ_q(m̄, d̄)                       [PCSS_q<100q>_n<n_path>]
#   :pcss_ebic    PCSS, γ by EBIC                            [PCSS_eBIC_n<n_path>]
# A new method is a `fit` adapter (X, n, p, utri) -> NamedTuple plus a `fields`
# schema.
#
# Every method stores R̂ as partial correlations (L-vector, upper-triangle
# order), so all methods share the same precision/recall scoring.
#
# A stored group is reused only if its settings (the method's `attrs`) equal the
# current ones.  Otherwise it is refit.
#
# Usage:
#   julia -t auto run_methods.jl
#   include("run_methods.jl"); run_methods(methods=[:pcss, :pcss_ebic])
#   include("run_methods.jl"); run_methods(dims=[64], structures=[:torus], overwrite=true)
#   include("run_methods.jl"); run_methods(dims=nothing, structures=nothing)  # every bank
# =====================================================================

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using HDF5, Printf, LinearAlgebra, Dates
using LinearAlgebra.LAPACK: syevr!
using Statistics: cor, std, mean
using Random: Xoshiro
using StatsFuns: norminvcdf
using FastLapackInterface: HermitianEigenWs

const DATA_DIR = joinpath(@__DIR__, "data")
const TRUTHS_DIR = joinpath(@__DIR__, "truths")
const EST_DIR = joinpath(@__DIR__, "estimations")

# default banks (`nothing` = no restriction)
const RUN_STRUCTURES = ["torus", "er", "pa"]
const RUN_DIMS = [256]

using PCSS

# GLASSO
const GLASSO_γ_EBIC = 0.5
const N_ALPHA = 30               # length of the α path
const ALPHA_LO_FRAC = 1e-3       # smallest α as a fraction of max_{i<j} |S_ij|
const GLASSO_ABSTOL = 1e-4
const GLASSO_RELTOL = 1e-4
const GLASSO_MAXITER = 200

# nodewise regression (Meinshausen–Bühlmann)
const NR_ALPHA = 0.05            # level of the MB penalty
const NR_SIGMA_MODE = :unit      # noise scale: :unit | :residual
const NR_CD_MAXITER = 1000
const NR_CD_TOL = 1e-7

# strict upper-triangle pairs (same order as all_pairs in structures.jl)
utri_pairs(p::Int) = [(i, j) for j in 2:p for i in 1:j-1]

file_dim(fname::AbstractString) = parse(Int, match(r"^p_(\d+)", fname).captures[1])
file_structure(fname::AbstractString) = match(r"^p_\d+_(.+)\.h5$", fname).captures[1]

function select_banks(data_dir, dims, structures)
  files = sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(data_dir)))
  dims === nothing || (files = filter(f -> file_dim(f) in Set(dims), files))
  structures === nothing || (files = filter(f -> file_structure(f) in Set(String.(structures)), files))
  return files
end

# wall-clock time in Argentina (UTC−3)
art_now() = Dates.format(now(UTC) - Hour(3), "yyyy-mm-dd HH:MM:SS")

# =====================================================================
# GLASSO
# =====================================================================

struct GlassoBuffers{E}
  M::Matrix{Float64}      # ρ(Z − U) − S, overwritten by the eigendecomposition
  Θ::Matrix{Float64}
  eigws::E                # syevr! workspace
end

function GlassoBuffers(p::Int)
  M = zeros(p, p)
  GlassoBuffers(M, zeros(p, p), HermitianEigenWs(M; vecs=true))
end

# ADMM for  −logdet Θ + ⟨S, Θ⟩ + α Σ_{i≠j} |Θ_ij|.
# (Z, U) is the warm start and is overwritten with the solution.  Z is sparse.
function glasso_admm!(Z::Matrix{Float64}, U::Matrix{Float64}, S::AbstractMatrix{Float64},
  α::Float64, buf::GlassoBuffers;
  ρ::Float64=1.0, max_iter::Int=200, abstol::Float64=1e-6, reltol::Float64=1e-4)
  p = size(S, 1)
  M, Θ = buf.M, buf.Θ
  thr = α / ρ
  for _ in 1:max_iter
    # Θ-update
    @inbounds @. M = ρ * (Z - U) - S
    ev, Q = syevr!(buf.eigws, 'V', 'A', 'U', M, 0.0, 0.0, 0, 0, -1.0)
    @inbounds for i in 1:p
      si = sqrt((ev[i] + sqrt(ev[i]^2 + 4ρ)) / (2ρ))
      @simd for r in 1:p
        Q[r, i] *= si
      end
    end
    BLAS.syrk!('U', 'N', 1.0, Q, 0.0, Θ)
    LinearAlgebra.copytri!(Θ, 'U')

    # Z- and U-updates, and the norms of the stopping rule
    r² = 0.0
    s² = 0.0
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

    # stopping rule of Boyd et al. (2011), Section 3.3.1
    ε_pri = p * abstol + reltol * sqrt(max(nΘ², nZ²))
    ε_dual = p * abstol + reltol * ρ * sqrt(nU²)
    (sqrt(r²) ≤ ε_pri && ρ * sqrt(s²) ≤ ε_dual) && break
  end
  return Z
end

# R_ij = −Θ_ij / √(Θ_ii Θ_jj),  R_ii = 0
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

# log-spaced α path ending at αmax = max_{i<j} |S_ij| (empty graph)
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

# n (tr SΘ − logdet Θ), with eigenvalues floored at 1e-12
function neg2_loglik(S::AbstractMatrix{Float64}, Θ::AbstractMatrix{Float64}, n::Int)
  ev = eigvals(Symmetric(Θ))
  return n * (dot(S, Θ) - sum(x -> log(max(x, 1e-12)), ev))
end

@inline function nnz_offdiag_upper(Θ::AbstractMatrix)
  c = 0
  @inbounds for j in 2:size(Θ, 1), i in 1:j-1
    Θ[i, j] != 0 && (c += 1)
  end
  return c
end

# GLASSO along the α path (largest α first, warm-started), selected by EBIC or AIC
function glasso_select(S::AbstractMatrix{Float64}, n::Int; criterion::Symbol)
  p = size(S, 1)
  best_score = Inf
  best_Θ = Matrix{Float64}(I, p, p)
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
    if score ≤ best_score                  # ties: keep the smaller α
      best_score, best_α, best_edges = score, α, edges
      copyto!(best_Θ, Z)
    end
  end
  return (Θ=best_Θ, α=best_α, edges=best_edges, score=best_score)
end

# =====================================================================
# Method registry
#
# fields: (name, kind) with kind ∈ :scalar | :vec_p | :vec_L
# attrs:  settings, written to each group and checked before reuse
# fit:    (X, n, p, utri) -> NamedTuple with the fields
# =====================================================================
struct Method
  prefix::String
  fields::Vector{Tuple{Symbol,Symbol}}
  attrs::Dict{String,Any}
  fit::Function
end

# GLASSO on the sample correlation matrix.  λ is returned to the data scale.
function fit_glasso(X, n, p, utri; criterion::Symbol)
  S = cor(X)
  sel = glasso_select(S, n; criterion=criterion)
  Rmat = precision_to_partialcorr(sel.Θ)
  R = [Rmat[i, j] for (i, j) in utri]
  sd = std.(eachcol(X), corrected=false)
  lambda = [sqrt(max(sel.Θ[i, i], 0.0)) / sd[i] for i in 1:p]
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

# PCSS
const PCSS_NPATH = 4             # stages of the continuation path
const PCSS_Q = 0.05              # level q of γ_q(m̄, d̄)
const PCSS_MBAR = 5
const PCSS_DBAR = 1
const PCSS_GAMMA_NREPS = 50_000  # Monte Carlo replicates for γ_q(m̄, d̄)
const PCSS_GAMMA_SEED = 0x6A11
const PCSS_EBIC_NPATH = 4
const PCSS_γ_EBIC = 0.5
const PCSS_EBIC_ANCHOR_Q = 0.05  # the EBIC grid is centred on γ_q(m̄, d̄) at this level
const PCSS_EBIC_K = 25           # grid size
const PCSS_EBIC_SPAN = 8.0       # grid from anchor/span to anchor·span

# γ_q(m̄, d̄) depends on the data only through (n, p).  It is computed once per
# (n, p, q) with a fixed seed and shared by all replicates and both variants.
const _GAMMA_Q = Dict{Tuple{Int,Int,Float64},Float64}()
const _GAMMA_Q_LOCK = ReentrantLock()

function cached_gamma_q(n::Int, p::Int, q::Float64)
  lock(_GAMMA_Q_LOCK) do
    get!(_GAMMA_Q, (n, p, q)) do
      PCSS.γ_q(n, p; q=q, m̄=PCSS_MBAR, d̄=PCSS_DBAR, nreps=PCSS_GAMMA_NREPS,
        rng=Xoshiro(PCSS_GAMMA_SEED))
    end
  end
end

const PCSS_CALIB_ATTRS = Dict{String,Any}("mbar" => PCSS_MBAR, "dbar" => PCSS_DBAR,
  "gamma_nreps" => PCSS_GAMMA_NREPS, "gamma_seed" => Int(PCSS_GAMMA_SEED))

function fit_pcss(X, n, p, utri; n_path::Int=PCSS_NPATH, q::Float64=PCSS_Q)
  fit = pcss_fit(; X=X, γ=cached_gamma_q(n, p, q), n_path=n_path)
  R = [fit.R[i, j] for (i, j) in utri]
  return (lambda=fit.lambda, R=R, eta=fit.eta, gamma=fit.gamma)
end

function fit_pcss_ebic(X, n, p, utri; n_path::Int=PCSS_EBIC_NPATH)
  grid = cached_gamma_q(n, p, PCSS_EBIC_ANCHOR_Q) .*
         exp.(LinRange(-log(PCSS_EBIC_SPAN), log(PCSS_EBIC_SPAN), PCSS_EBIC_K))
  fit = pcss_fit(; X=X, criterion=:ebic, γ_ebic=PCSS_γ_EBIC, γ_grid=grid, n_path=n_path)
  R = [fit.R[i, j] for (i, j) in utri]
  return (lambda=fit.lambda, R=R, eta=fit.eta, gamma=fit.gamma)
end

const PCSS_FIELDS = [(:lambda, :vec_p), (:R, :vec_L),
  (:eta, :scalar), (:gamma, :scalar)]

# =====================================================================
# Nodewise regression (Meinshausen & Bühlmann, 2006)
#
# Lasso of each standardized column on the others, with penalty
#     λ_i = (σ̂_i / √n) Φ⁻¹(1 − α / (2p²))
# for the objective (1/2n)‖·‖² + λ‖β‖₁.  σ̂_i = 1 (:unit), or the residual RMS
# of the σ̂_i = 1 fit followed by one refit (:residual).  Edges are combined by
# the AND or OR rule, and R stores the symmetrized coefficients.
# =====================================================================

@inline soft(z, λ) = sign(z) * max(abs(z) - λ, 0.0)

# columns with mean 0 and (1/n)‖col‖² = 1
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

# Lasso of column a on the others by coordinate descent, warm-started from
# (β, r) with r = X_a − Σ_{k≠a} β_k X_k.  Mutates β and r.
function nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter, tol)
  @inbounds for _ in 1:max_iter
    maxΔ = 0.0
    for j in 1:p
      j == a && continue
      xj = view(Xs, :, j)
      ρ = dot(xj, r) / n + β[j]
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

function fit_nodewise(X, n, p, utri; rule::Symbol, α::Float64=NR_ALPHA,
  sigma_mode::Symbol=NR_SIGMA_MODE, max_iter::Int=NR_CD_MAXITER, tol::Float64=NR_CD_TOL)
  Xs = standardize_cols(X)
  z = norminvcdf(1 - α / (2 * p^2))
  B = zeros(p, p)                         # B[a, k]: coefficient of node k for node a
  penalty = zeros(p)
  β = zeros(p)
  r = zeros(n)
  for a in 1:p
    fill!(β, 0.0)
    @views r .= Xs[:, a]
    λ = z / sqrt(n)
    nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter=max_iter, tol=tol)
    if sigma_mode === :residual
      s = count(!iszero, β)
      σ̂ = sqrt(sum(abs2, r) / max(n - s, 1))
      λ = σ̂ * z / sqrt(n)
      nodewise_lasso!(β, r, Xs, a, λ, n, p; max_iter=max_iter, tol=tol)
    end
    penalty[a] = λ
    @inbounds for k in 1:p
      B[a, k] = β[k]
    end
  end
  Rutri, edges = nodewise_edges(B, rule, utri)
  return (penalty=penalty, R=Rutri, edges=Float64(edges))
end

# AND / OR rule on B.  Returns the symmetrized coefficients on the kept edges
# (L-vector) and the number of kept edges.
function nodewise_edges(B::AbstractMatrix{Float64}, rule::Symbol, utri)
  p = size(B, 1)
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
  return [R[i, j] for (i, j) in utri], edges
end

const NR_FIELDS = [(:penalty, :vec_p), (:R, :vec_L), (:edges, :scalar)]
nr_attrs(rule) = Dict{String,Any}("method" => "nodewise", "rule" => String(rule),
  "alpha" => NR_ALPHA, "sigma_mode" => String(NR_SIGMA_MODE), "penalty" => "FSR")

nr_alpha_tag() = @sprintf("%02d", round(Int, 100 * NR_ALPHA))   # 0.05 -> "05"

function nr_sigma_tag()
  NR_SIGMA_MODE === :unit && return "unit"
  NR_SIGMA_MODE === :residual && return "res"
  error("NR_SIGMA_MODE must be :unit or :residual, got $(repr(NR_SIGMA_MODE))")
end

# =====================================================================
# Nodewise regression with each node's penalty chosen by EBIC
#
# Each node is fit along a log-spaced λ path from λmax (empty fit) down, with
# warm starts.  Each support S is scored by the EBIC of Chen & Chen (2008),
#     n log(RSS_S / n) + |S| log n + 2γ log C(p − 1, |S|),
# with RSS_S from the least-squares refit on S.  The path stops once
# |S| > ⌊3√n⌋, as in Fan & Tang (2013).  Without this limit, for n ≲ p the RSS
# tends to 0 along the path and EBIC selects supports of size ≈ n.
#
# The fits use G = Xs'Xs/n:  coordinate descent updates q = Gβ, and
#     RSS_S / n = 1 − G[S,a]' G[S,S]⁻¹ G[S,a].
# =====================================================================
const NR_EBIC_GAMMA = 0.5
const NR_EBIC_NLAMBDA = 40
const NR_EBIC_RATIO = 1e-4           # λmin / λmax when n ≥ p
const NR_EBIC_RATIO_SMALL_N = 1e-2   # λmin / λmax when n < p
const NR_EBIC_SIZE_MULT = 3.0        # |S| ≤ ⌊NR_EBIC_SIZE_MULT √n⌋

# log C(N, k)
function logbinom(N::Int, k::Int)
  s = 0.0
  @inbounds for j in 1:k
    s += log((N - k + j) / j)
  end
  return s
end

# Same lasso as nodewise_lasso!, on G, warm-started from (β, q = Gβ)
function nodewise_lasso_gram!(β, q, G, a, λ, p; max_iter, tol)
  @inbounds for _ in 1:max_iter
    maxΔ = 0.0
    for j in 1:p
      j == a && continue
      ρ = G[j, a] - q[j] + β[j]
      newβ = soft(ρ, λ)
      Δ = newβ - β[j]
      if Δ != 0.0
        β[j] = newβ
        @simd for k in 1:p
          q[k] += Δ * G[k, j]
        end
        maxΔ = max(maxΔ, abs(Δ))
      end
    end
    maxΔ < tol && break
  end
  return β, q
end

# RSS of the least-squares refit of node a on S (NaN if G[S,S] is singular)
function refit_rss(G, a, S::Vector{Int}, n::Int)
  isempty(S) && return Float64(n)
  gS = G[S, a]
  F = cholesky(Symmetric(G[S, S]); check=false)
  issuccess(F) || return NaN
  return n * max(1.0 - dot(gS, F \ gS), eps())
end

function fit_nodewise_ebic(X, n, p, utri; rule::Symbol, γ::Float64=NR_EBIC_GAMMA,
  nλ::Int=NR_EBIC_NLAMBDA, size_mult::Float64=NR_EBIC_SIZE_MULT,
  max_iter::Int=NR_CD_MAXITER, tol::Float64=NR_CD_TOL)
  Xs = standardize_cols(X)
  G = (Xs' * Xs) ./ n
  ratio = n < p ? NR_EBIC_RATIO_SMALL_N : NR_EBIC_RATIO
  smax = floor(Int, size_mult * sqrt(n))
  B = zeros(p, p)
  penalty = zeros(p)
  β = zeros(p)
  q = zeros(p)
  βbest = zeros(p)
  for a in 1:p
    fill!(β, 0.0)
    fill!(q, 0.0)
    λmax = 0.0
    @inbounds for j in 1:p
      j != a && (λmax = max(λmax, abs(G[j, a])))
    end
    best = Inf
    λbest = λmax
    fill!(βbest, 0.0)
    for k in 1:nλ
      λ = λmax * ratio^((k - 1) / (nλ - 1))
      nodewise_lasso_gram!(β, q, G, a, λ, p; max_iter=max_iter, tol=tol)
      S = findall(!iszero, β)
      s = length(S)
      s > smax && break
      rss = refit_rss(G, a, S, n)
      isfinite(rss) || continue
      crit = n * log(rss / n) + s * log(n) + 2γ * logbinom(p - 1, s)
      if crit < best                      # ties: keep the larger λ
        best = crit
        λbest = λ
        copyto!(βbest, β)
      end
    end
    penalty[a] = λbest
    @inbounds for k in 1:p
      B[a, k] = βbest[k]
    end
  end
  Rutri, edges = nodewise_edges(B, rule, utri)
  return (penalty=penalty, R=Rutri, edges=Float64(edges))
end

nr_ebic_attrs(rule) = Dict{String,Any}("method" => "nodewise", "rule" => String(rule),
  "penalty" => "eBIC", "gamma_ebic" => NR_EBIC_GAMMA, "n_lambda" => NR_EBIC_NLAMBDA,
  "lambda_ratio" => NR_EBIC_RATIO, "lambda_ratio_small_n" => NR_EBIC_RATIO_SMALL_N,
  "max_size_mult" => NR_EBIC_SIZE_MULT, "rss" => "refit")

const METHODS = Dict{Symbol,Method}(
  :glasso_ebic => Method("GLASSO_eBIC", GLASSO_FIELDS, glasso_attrs(:ebic),
    (X, n, p, utri) -> fit_glasso(X, n, p, utri; criterion=:ebic)),
  :glasso_aic => Method("GLASSO_AIC", GLASSO_FIELDS, glasso_attrs(:aic),
    (X, n, p, utri) -> fit_glasso(X, n, p, utri; criterion=:aic)),
  :nr_and => Method("NR_AND_a$(nr_alpha_tag())_$(nr_sigma_tag())", NR_FIELDS, nr_attrs(:and),
    (X, n, p, utri) -> fit_nodewise(X, n, p, utri; rule=:and)),
  :nr_or => Method("NR_OR_a$(nr_alpha_tag())_$(nr_sigma_tag())", NR_FIELDS, nr_attrs(:or),
    (X, n, p, utri) -> fit_nodewise(X, n, p, utri; rule=:or)),
  :nr_and_ebic => Method("NR_AND_eBIC", NR_FIELDS, nr_ebic_attrs(:and),
    (X, n, p, utri) -> fit_nodewise_ebic(X, n, p, utri; rule=:and)),
  :nr_or_ebic => Method("NR_OR_eBIC", NR_FIELDS, nr_ebic_attrs(:or),
    (X, n, p, utri) -> fit_nodewise_ebic(X, n, p, utri; rule=:or)),
  :pcss => Method(@sprintf("PCSS_q%02d_n%d", round(Int, 100 * PCSS_Q), PCSS_NPATH), PCSS_FIELDS,
    merge(Dict{String,Any}("method" => "PCSS", "criterion" => "gamma_q",
        "n_path" => PCSS_NPATH, "q" => PCSS_Q), PCSS_CALIB_ATTRS),
    fit_pcss),
  :pcss_ebic => Method("PCSS_eBIC_n$(PCSS_EBIC_NPATH)", PCSS_FIELDS,
    merge(Dict{String,Any}("method" => "PCSS", "criterion" => "ebic",
        "n_path" => PCSS_EBIC_NPATH, "gamma_ebic" => PCSS_γ_EBIC,
        "anchor_q" => PCSS_EBIC_ANCHOR_Q, "K" => PCSS_EBIC_K, "span" => PCSS_EBIC_SPAN),
      PCSS_CALIB_ATTRS),
    fit_pcss_ebic),
)

const DEFAULT_METHODS = [:glasso_ebic, :nr_or, :nr_or_ebic, :pcss, :pcss_ebic]

# =====================================================================
# Storage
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

function settings_match(stored, attrs::Dict{String,Any})
  for (k, v) in attrs
    haskey(stored, k) || return false
    read(stored[k]) == v || return false
  end
  return true
end

# Mean precision and recall over the replicates.  Failed replicates are skipped,
# and replicates with no estimated edge are left out of the precision mean.
function pr_mean(Rstore::AbstractMatrix{Float64}, utriRs::AbstractMatrix{Float64}, M::Int)
  psum = 0.0
  pcnt = 0
  rsum = 0.0
  rcnt = 0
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
    if (tp + fp) > 0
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
# Console output
# =====================================================================
function print_header(p, structure, degree, signal, n, M)
  @printf("── p=%d %s │ degree=%.2f signal=%.3f n=%d │ M=%d ──\n",
    p, structure, degree, signal, n, M)
end

# seconds = wall-clock time of the M fits of the group (in parallel threads)
function print_method_line(prefix, prec, rec; nfail=0, cached=false, stale=false, seconds=NaN)
  tag = cached ? "  (cached)" :
        nfail > 0 ? @sprintf("  (%.1fs, nfail=%d)", seconds, nfail) : @sprintf("  (%.1fs)", seconds)
  stale && (tag *= "  (settings changed, refit)")
  pstr = isnan(prec) ? "  -  " : @sprintf("%.3f", prec)
  rstr = isnan(rec) ? "  -  " : @sprintf("%.3f", rec)
  @printf("   %-16s  precision %s   recall %s%s\n", prefix, pstr, rstr, tag)
end

# =====================================================================
# Harness.  The M replicates of a group are fit in parallel threads, with BLAS
# on one thread.  HDF5 I/O stays on the main thread.
#
#   dims, structures : banks to run (`nothing` = all)
#   overwrite        : refit every group
#   check_settings   : refit stored groups whose settings differ from `attrs`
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
          Xs = read(din[g]["Xs"])                  # n × p × M
          utriRs = read(tin[tgroup]["utriRs"])     # L × M

          for meth in methods
            reg = METHODS[meth]
            eout = eouts[meth]
            eg = g * "_fit"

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
            failed = zeros(Bool, M)
            errs = Vector{Any}(undef, M)
            t_fit = time()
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
            seconds = time() - t_fit
            nfail = count(failed)
            total_fail += nfail
            if verbose && nfail > 0
              for m in findall(failed)
                @warn "fit failed" method = reg.prefix group = g replicate = m error = sprint(showerror, errs[m])
              end
            end

            prec, rec = pr_mean(store[:R], utriRs, M)
            print_method_line(reg.prefix, prec, rec; nfail=nfail, stale=stale, seconds=seconds)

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
            flush(eout)                         # keep finished groups if the job is killed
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
# Read-back helpers
# =====================================================================
"List every stored estimation for a method PREFIX."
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

"Load the stored arrays of one dataset group for a method PREFIX, as a Dict."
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

if abspath(PROGRAM_FILE) == @__FILE__
  run_methods()
end
