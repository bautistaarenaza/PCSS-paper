module mBayR

# =====================================================================
# Spike-and-slab penalized partial-correlation estimation, fit by the
# EM / ADMM path (mixture-Laplace prior on the partial correlations).
#
# Notation (consistent throughout; starred = population truth):
#   λ  : diagonal scales  Λ = diag(√Ω_ii)                  (length-p vector)
#   R  : partial-correlation matrix, zero diagonal
#   Θ  : scaled precision  Θ = I − R  (unit diagonal)      — the object the
#        ADMM split variable converges to
#   Φ  : smooth precision companion in the ADMM            (dense, PD)
#   A  : ADMM dual variable;  β : ADMM penalty
#   η  : spike-and-slab mixing weight
#   ρ  : sample correlation matrix  (= S_n, the sufficient statistic)
#   Σ̂  : M-step data  Σ̂ = Λ ρ Λ
#   γ  : slab inverse-scale (penalty strength);  γ̃ = γ/(1−e^{−γ})
#
# Dependencies: LinearAlgebra, Statistics, Random, StatsFuns, FastLapackInterface.
# =====================================================================

using LinearAlgebra
using LinearAlgebra.LAPACK: syevr!
using Statistics: cor, std, quantile!
using Random: AbstractRNG, default_rng, randexp
using StatsFuns: tdistinvcdf
using FastLapackInterface: HermitianEigenWs

export mBayR_fit

# ---------------------------------------------------------------------
# Spike-and-slab responsibility  σ_η(r) = P(edge | r)
#     σ_η(r) = 1 / (1 + (1−η)/η · γ̃ · e^{−γ|r|}),   γ̃ = γ/(1−e^{−γ})
# Writes B_ij = σ_η(R_ij) in place; diagonal forced to 1.  (η > 0.)
# ---------------------------------------------------------------------
function responsibilities!(B::Matrix{Float64}, R::AbstractMatrix{Float64},
  η::Float64, γ::Float64)
  γ̃ = γ / (1 - exp(-γ))
  odds = (1 - η) / η * γ̃          # prior odds × slab normaliser
  @inbounds @. B = 1 / (1 + odds * exp(-γ * abs(R)))
  @inbounds for i in axes(B, 1)
    B[i, i] = 1.0
  end
  return B
end

# ---------------------------------------------------------------------
# The two data-dependent terms of the Gaussian pseudo-likelihood,
#     logdet(I − R)   and   λ'(ρ∘(I−R))λ.
# The log-determinant comes from a Cholesky factorization of Θ = I − R and
# is −Inf when Θ is not positive definite.
# ---------------------------------------------------------------------
function logdet_and_quad(λ::Vector{Float64}, R::AbstractMatrix{Float64},
  ρ::AbstractMatrix{Float64})
  p = length(λ)
  Θ = I - R                                              # scaled precision
  quad = 0.0                                             # λ'(ρ∘Θ)λ
  @inbounds for j in 1:p
    s = 0.0
    for i in 1:p
      s += ρ[i, j] * Θ[i, j] * λ[i]
    end
    quad += s * λ[j]
  end
  C = cholesky!(Symmetric(Θ); check=false)               # overwrites Θ
  ld = issuccess(C) ? logdet(C) : -Inf
  return ld, quad
end

# ---------------------------------------------------------------------
# Log-posterior (objective): Gaussian pseudo-likelihood + mixture prior.
# Called for the diagonal-vs-fit safeguard and, when monitor_obj is set,
# once per EM iteration.
# ---------------------------------------------------------------------
function log_posterior(λ::Vector{Float64}, R::AbstractMatrix{Float64},
  η::Float64, n::Int, ρ::AbstractMatrix{Float64}, γ::Float64)
  p = size(ρ, 1)
  ld, quad = logdet_and_quad(λ, R, ρ)
  smooth = (1 - 1 / n) * sum(log, λ) + 0.5 * (ld - quad)
  γ̃ = γ / (1 - exp(-γ))
  prior = 0.0                                            # Σ_{i<j} log mixture density
  @inbounds for j in 2:p, i in 1:j-1
    prior += log(η + (1 - η) * γ̃ * exp(-γ * abs(R[i, j])))
  end
  return smooth + prior / n
end

# ---------------------------------------------------------------------
# Persistent ADMM workspace.  Carrying Θ (split precision), A (dual) and
# β across M-steps and γ-stages warm-starts every solve; the buffers and
# the LAPACK eigen workspace are reused each sweep to avoid allocation.
# ---------------------------------------------------------------------
mutable struct ADMMWorkspace{E}
  Θ::Matrix{Float64}      # split variable: sparse scaled precision (= I − R)
  A::Matrix{Float64}      # dual variable
  β::Float64              # ADMM penalty (adapted by residual balancing)
  G::Matrix{Float64}      # ½n·Σ̂ + A − βΘ   (overwritten by the eigensolve)
  Φ::Matrix{Float64}      # smooth precision iterate (dense, PD)
  Vw::Matrix{Float64}     # V·Diagonal(√φ) buffer
  eigws::E                # preallocated symmetric-eigen (syevr!) workspace
end

function ADMMWorkspace(Θ0::AbstractMatrix{Float64})
  p = size(Θ0, 1)
  Θ = Matrix{Float64}(Θ0)
  G = similar(Θ)
  eigws = HermitianEigenWs(G; vecs=true)
  ADMMWorkspace(Θ, zeros(p, p), 1.0, G, similar(Θ), similar(Θ), eigws)
end

# ---------------------------------------------------------------------
# M-step for R: weighted graphical lasso
#     min_Φ  ½n(tr Σ̂Φ − logdet Φ) + Σ_ij Γ_ij|Φ_ij|
# solved by ADMM with split Φ = Θ, dual A, penalty β (warm-started via
# `ws`).  On return, R holds the partial-correlation matrix obtained by
# renormalizing the converged precision Θ.  Returns the sweep count.
# Only the upper triangle of Σ̂ is read.
# ---------------------------------------------------------------------
function update_R!(R::Matrix{Float64}, n::Int,
  Σ̂::Matrix{Float64}, Γ::Matrix{Float64},
  ws::ADMMWorkspace, tol::Float64; admm_max_iter::Int=2^8)
  p = size(R, 1)
  Θ, A, Φ = ws.Θ, ws.A, ws.Φ
  G, Vw = ws.G, ws.Vw
  β = ws.β
  halfn = 0.5 * n
  mink = 1.0                                   # min eigenvalue of last Φ (for PD shift)

  converged = false
  s = 0
  while !converged && s < admm_max_iter
    s += 1

    # ---- Φ-update (smooth precision) ------------------------------
    # stationarity  ½n Φ⁻¹ − βΦ = G := ½n Σ̂ + A − βΘ
    # ⇒ eigenvalues of Φ are φ_i = (−g_i + √(g_i² + 2nβ)) / (2β).
    @inbounds @. G = halfn * Σ̂ + A - β * Θ
    g, V = syevr!(ws.eigws, 'V', 'A', 'U', G, 0.0, 0.0, 0, 0, -1.0)   # G = V diag(g) V'
    @inbounds @. g = (sqrt(g^2 + 2 * n * β) - g) / (2β)              # g ← eigenvalues of Φ
    mink = max(minimum(g), 2.0^-30)           # free: reused below for PD shift
    @inbounds @. g = sqrt(g)
    mul!(Vw, V, Diagonal(g))
    BLAS.syrk!('U', 'N', 1.0, Vw, 0.0, Φ)     # Φ = (V diag(√φ))(V diag(√φ))'  (PD), upper
    @inbounds for j in 1:p, i in j+1:p
      Φ[i, j] = Φ[j, i]                       # fill the lower triangle
    end

    # ---- Θ-update (soft-threshold), dual update and residuals, fused ----
    ϵ1² = 0.0                                 # ‖Φ − Θ‖²       (primal residual)
    ϵ2² = 0.0                                 # ‖Θ − Θ_old‖²   (dual residual / β)
    nΦ² = 0.0
    nΘ² = 0.0
    nA² = 0.0
    @inbounds for j in 1:p, i in 1:p
      φ = Φ[i, j]
      x = β * φ + A[i, j]
      θ = i == j ? 1.0 :                      # unit diagonal ⇔ R has zero diagonal
          sign(x) * max(abs(x) - Γ[i, j], 0.0) / β
      a = A[i, j] + β * (φ - θ)
      ϵ1² += (φ - θ)^2
      ϵ2² += (θ - Θ[i, j])^2
      nΦ² += φ^2
      nΘ² += θ^2
      nA² += a^2
      Θ[i, j] = θ
      A[i, j] = a
    end

    # ---- convergence + penalty (β) balancing ----------------------
    ϵ1 = sqrt(ϵ1²)
    ϵ2 = β * sqrt(ϵ2²)
    converged = (ϵ1 ≤ tol * sqrt(max(nΦ², nΘ²))) && (ϵ2 ≤ tol * sqrt(nA²))
    if ϵ1 > 10ϵ2
      β *= 2
    elseif ϵ2 > 10ϵ1
      β /= 2
    end
  end
  ws.β = β                                      # persist adapted penalty

  # ---- map the converged precision Θ to partial correlations R ------
  # Work on a scratch copy so the warm-start Θ stays at unit diagonal.
  P = ws.Φ                                      # Φ is free after the loop; reuse it
  copyto!(P, Θ)
  min_Θ = eigmin(Symmetric(P))
  @inbounds for i in 1:p
    P[i, i] += (mink - min_Θ)                 # shift spectrum to the PD level of Φ
  end
  # R_ij = −Θ_ij / √(Θ_ii Θ_jj),  R_ii = 0   (precision → partial corr)
  d = [sqrt(P[i, i]) for i in 1:p]
  @inbounds for j in 1:p
    for i in 1:p
      R[i, j] = i == j ? 0.0 : -P[i, j] / (d[i] * d[j])
    end
  end
  return s
end

# ---------------------------------------------------------------------
# M-step for λ: Gauss–Seidel sweep of the per-coordinate diagonal solve
#     λ_j = ½(√(b_j² − 4c_j) − b_j),   b_j = −Σ_k λ_k (ρ∘R)_{jk},
#     c_j = 1/n − 1   (positive root, so λ_j > 0 always).
# ρR must be symmetric: b_j is accumulated down column j.
# ---------------------------------------------------------------------
function update_λ!(λ::Vector{Float64}, n::Int, ρR::AbstractMatrix{Float64};
  tol::Float64=2.0^-10, max_iter::Int=2^10)
  cj = 1 / n - 1.0
  old = similar(λ)
  for _ in 1:max_iter
    @inbounds @. old = log(λ)
    @inbounds for j in eachindex(λ)
      bj = 0.0
      for k in eachindex(λ)
        bj -= λ[k] * ρR[k, j]
      end
      λ[j] = 0.5 * (sqrt(bj^2 - 4cj) - bj)
    end
    # relative change on the log scale
    num = 0.0
    den = 0.0
    @inbounds for j in eachindex(λ)
      lj = log(λ[j])
      num += (lj - old[j])^2
      den += lj^2
    end
    sqrt(num) < tol * sqrt(max(den, eps())) && break
  end
  return λ
end

# ---- small reductions over the strict upper triangle -----------------
@inline function sum_upper(B::AbstractMatrix{Float64})
  s = 0.0
  @inbounds for j in 2:size(B, 1), i in 1:j-1
    s += B[i, j]
  end
  return s
end

@inline function support_change(R::AbstractMatrix{Float64}, old::AbstractMatrix{Float64})
  c = 0
  @inbounds for j in 2:size(R, 1), i in 1:j-1
    ((R[i, j] != 0) ⊻ (old[i, j] != 0)) && (c += 1)
  end
  return c
end

@inline function rel_log_change(λ::Vector{Float64}, old::Vector{Float64})
  num = 0.0
  den = 0.0
  @inbounds for j in eachindex(λ)
    lj = log(λ[j])
    num += (lj - log(old[j]))^2
    den += lj^2
  end
  return sqrt(num) / sqrt(max(den, eps()))
end

# ---------------------------------------------------------------------
# EM outer loop at a fixed γ.  The ADMM state `ws` is supplied by the
# caller so it can be warm-started across γ-stages; a fresh one is built
# if omitted.  ρ must be a symmetric Matrix.  Returns (λ, R, η).
# ---------------------------------------------------------------------
function train(λ0::Vector{Float64}, R0::Matrix{Float64}, η0::Float64,
  n::Int, ρ::AbstractMatrix{Float64}, γ::Float64;
  ws::ADMMWorkspace=ADMMWorkspace(I - R0),
  solution_tol::Float64=2.0^-12,
  R_update_tol::Float64=2.0^-7,
  max_iter::Int=ceil(Int, 2^4 * sqrt(size(ρ, 1))),
  monitor_obj::Bool=true)
  p = size(ρ, 1)
  L = 0.5 * p * (p - 1)

  λ = copy(λ0)
  R = copy(R0)
  η = η0
  B = Matrix{Float64}(undef, p, p)     # responsibilities  σ_η
  Γ = Matrix{Float64}(undef, p, p)     # penalty weights    γ(1−σ)/2
  Σ̂ = Matrix{Float64}(undef, p, p)     # Λ ρ Λ
  ρR = Matrix{Float64}(undef, p, p)     # ρ ∘ R

  old_λ = similar(λ)
  old_R = similar(R)
  obj = monitor_obj ? log_posterior(λ, R, η, n, ρ, γ) : 0.0

  t = 0
  converged = false
  while !converged && t < max_iter
    t += 1

    # E-step: responsibilities and penalty weights from current R
    responsibilities!(B, R, η, γ)
    @inbounds @. Γ = (1 - B) * (γ / 2)

    # M-step (R): weighted glasso on Σ̂ = Λ ρ Λ
    copyto!(old_R, R)
    @inbounds Σ̂ .= λ .* ρ .* transpose(λ)     # (avoid @. : λ' would broadcast elementwise)
    update_R!(R, n, Σ̂, Γ, ws, R_update_tol)

    # M-step (λ): per-coordinate diagonal solve on ρ ∘ R
    copyto!(old_λ, λ)
    @inbounds @. ρR = ρ * R
    update_λ!(λ, n, ρR)

    # M-step (η): mean responsibility over off-diagonal pairs
    old_η = η
    η = sum_upper(B) / L

    # convergence: (λ, support, η) stable, and the objective too when monitor_obj
    converged = rel_log_change(λ, old_λ) < solution_tol &&
                support_change(R, old_R) < solution_tol * L &&
                abs(η - old_η) < solution_tol
    if monitor_obj
      new_obj = log_posterior(λ, R, η, n, ρ, γ)
      converged &= abs(new_obj - obj) < solution_tol * max(1, abs(obj))
      obj = new_obj
    end
  end
  return λ, R, η
end

# ---------------------------------------------------------------------
# Data-driven penalty γ̄_q(m, d̄): the q-quantile of the limit law, under a
# diagonal (independence) truth, of the lower bound
#     γ̄(m, d̄) = max{γ₁(m, d̄), γ₂(m)}
# of the forest theorem (the extension of the matching theorem to forests with
# at most m edges and maximum degree at most d̄).
#
# By the lemma on the joint limit law of the ordered sample correlations,
# {ℓ F̄_n(|ρ_n|_(k))}_{k≤m} ⇒ (Γ_k)_{k≤m} with Γ_k = E_1+…+E_k, E_i iid
# standard exponential and ℓ = binomial(p,2).  Substituting
# |ρ_n|_(k) = F̄_n^{-1}(Γ_k/ℓ) =: ϱ_k and w_(k) = 1/(1 − ϱ_k²) in γ̄(m, d̄) gives
#     γ₁(m, d̄) = (n−1) max_{c, labelling} ϱ_{k₀} √(ω_i(c) ω_j(c)),
#     ω_i(c)   = (1 + Σ_{k∈Kᵇᵢ} (w_(k) − 1)) · ν[(1+τᵢ)/2 (log w_(k₀) + Σ_{k∈Kˢᵢ} log w_(k))],
#     γ₂(m)    = 1 + (1/ℓ) Σ_{k=1}^m w_(k)^{(n−1)/2},
# with ν(x) = x/(1 − e^{−x}), and the maximum running over the configurations
# c of the forest theorem and their labellings.  Only ranks k ≤ N_c ≤ m enter,
# so m draws Γ_1, …, Γ_m per replicate suffice.  γ̄_q(m, d̄) depends on the
# data only through n and p.
#
# F̄_n is inverted through the Student form of theorem 5.1.3 of Muirhead:
#     F̄_n^{-1}(v) = z_v / √(n − 2 + z_v²),   z_v = (1 − v/2)-quantile of t_{n−2},
# so 1 − ϱ_k² = (n−2)/(n−2 + z²) is evaluated directly (no cancellation when
# ϱ_k ≈ 1, which is where γ₂ is largest).  Convention of the paper: ϱ_k := 0
# when Γ_k > ℓ, where F̄_n^{-1} is undefined; then w_(k) = 1.
#
# Two reductions keep the maximum exact and cheap.
#  * Only maximal configurations are needed.  Adding an edge to a configuration
#    and giving it the new rank N_c + 1 keeps every other rank, and can only
#    increase ω_i ω_j (w − 1 ≥ 0, log w ≥ 0, ν increasing).  Switching τ from
#    0 to 1 changes no rank and also increases ω.  So the maximum over all
#    configurations equals the maximum over those that admit no such move.
#  * Exchanging i and j leaves ϱ_{k₀} √(ω_i ω_j) unchanged, so one labelling of
#    each mirrored pair is kept.
# A labelling is stored as (k₀, τᵢ, Kᵇᵢ, Kˢᵢ, τⱼ, Kᵇⱼ, Kˢⱼ), rank sets as
# bitmasks (bit k−1 ↔ rank k).  Per replicate, Σ(w − 1) and Σ log w are
# tabulated over all 2^m bitmasks, ν is evaluated once per distinct (τ, k₀, Kˢ),
# and each labelling costs four lookups and five multiplications.  The table
# depends only on (m, d̄) and is memoized.  Its size grows quickly with m
# (at d̄ = m: 791 labellings for m = 5, 3983 for m = 6, 19297 for m = 7).
#
# With d̄ = 1 the table has the single labelling k₀ = 1, Kᵇ = Kˢ = ∅, τ = 0,
# and γ₁(m, 1) is the threshold γ₁ of the matching theorem.
# ---------------------------------------------------------------------
struct _ForestTable
  k₀::Vector{Int}     # per labelling: rank of the small edge (i, j)
  Kbi::Vector{Int}    # per labelling: bitmask of Kᵇᵢ
  Kbj::Vector{Int}    # per labelling: bitmask of Kᵇⱼ
  ιi::Vector{Int}     # per labelling: index of the ν key of endpoint i
  ιj::Vector{Int}     # per labelling: index of the ν key of endpoint j
  τν::Vector{Int}     # per ν key: τ
  k₀ν::Vector{Int}    # per ν key: k₀
  Ksν::Vector{Int}    # per ν key: bitmask of Kˢ
end

const _FOREST_TABLES = Dict{Tuple{Int,Int},_ForestTable}()   # memoized per (m, d̄)
const _FOREST_TABLES_LOCK = ReentrantLock()

_νf(x::Float64) = x > 0 ? x / -expm1(-x) : 1.0    # ν(x) = x/(1 − e^{−x}), ν(0) = 1

# Subsets of `mask` with exactly k elements.
function _submasks(mask::Int, k::Int)
  out = Int[]
  s = mask
  while true
    count_ones(s) == k && push!(out, s)
    s == 0 && break
    s = (s - 1) & mask
  end
  return out
end

function _forest_table(m::Int, d̄::Int)
  # c = (dᵇᵢ, dˢᵢ, τᵢ, dᵇⱼ, dˢⱼ, τⱼ), subject to the constraints defining a configuration
  admissible(c) = c[2] ≥ 1 && c[5] ≥ 1 && c[3] ≤ min(c[1], 1) && c[6] ≤ min(c[4], 1) &&
                  c[1] + c[2] ≤ d̄ && c[4] + c[5] ≤ d̄ &&
                  c[1] + c[2] + c[4] + c[5] - 1 + c[3] + c[6] ≤ m

  k₀ = Int[]; Kbi = Int[]; Kbj = Int[]; ιi = Int[]; ιj = Int[]
  τν = Int[]; k₀ν = Int[]; Ksν = Int[]
  keyidx = Dict{NTuple{3,Int},Int}()
  function key!(τ, k, Ks)
    get!(keyidx, (τ, k, Ks)) do
      push!(τν, τ); push!(k₀ν, k); push!(Ksν, Ks)
      length(τν)
    end
  end

  for dbi in 0:d̄, dsi in 1:d̄, τi in 0:1, dbj in 0:d̄, dsj in 1:d̄, τj in 0:1
    c = (dbi, dsi, τi, dbj, dsj, τj)
    admissible(c) || continue
    any(t -> admissible(ntuple(s -> c[s] + (s == t), 6)), 1:6) && continue   # not maximal
    Nc = dbi + dsi + dbj + dsj - 1
    full = (1 << Nc) - 1
    for k in 1:Nc
      rest = full ⊻ (1 << (k - 1))
      for Bi in _submasks(rest, dbi), Si in _submasks(rest ⊻ Bi, dsi - 1),
          Bj in _submasks(rest ⊻ Bi ⊻ Si, dbj)
        Sj = rest ⊻ Bi ⊻ Si ⊻ Bj
        isless((τj, Bj, Sj), (τi, Bi, Si)) && continue   # keep one of each i↔j mirror pair
        push!(k₀, k); push!(Kbi, Bi); push!(Kbj, Bj)
        push!(ιi, key!(τi, k, Si)); push!(ιj, key!(τj, k, Sj))
      end
    end
  end
  return _ForestTable(k₀, Kbi, Kbj, ιi, ιj, τν, k₀ν, Ksν)
end

function _forest_table_cached(m::Int, d̄::Int)
  lock(_FOREST_TABLES_LOCK) do
    get!(() -> _forest_table(m, d̄), _FOREST_TABLES, (m, d̄))
  end
end

function γ_q_forest(n::Int, p::Int, q::Float64; m::Int=5, d̄::Int=2, nreps::Int=20_000,
  rng::AbstractRNG=default_rng())

  n ≥ 3 || throw(ArgumentError("γ_q_forest needs n ≥ 3 (F̄_n has n−2 df); got n = $n"))
  p ≥ 2 || throw(ArgumentError("γ_q_forest needs p ≥ 2; got p = $p"))
  0 < q < 1 || throw(ArgumentError("γ_q_forest needs q ∈ (0,1); got q = $q"))
  1 ≤ m ≤ p - 1 || throw(ArgumentError("γ_q_forest needs 1 ≤ m ≤ p − 1; got m = $m"))
  1 ≤ d̄ ≤ m || throw(ArgumentError("γ_q_forest needs 1 ≤ d̄ ≤ m; got d̄ = $d̄"))

  tab = _forest_table_cached(m, d̄)
  nkeys = length(tab.τν)
  nlab = length(tab.k₀)

  ν = n - 2                       # degrees of freedom of the Student form
  ℓ = p * (p - 1) / 2
  half = (n - 1) / 2
  u = Vector{Float64}(undef, m)   # u_k = 1 − ϱ_k² = 1/w_(k)
  r² = Vector{Float64}(undef, m)  # ϱ_k²
  bw = Vector{Float64}(undef, m)  # w_(k) − 1
  lw = Vector{Float64}(undef, m)  # log w_(k)
  B = zeros(1 << m)               # B[K+1] = Σ_{k∈K} (w_(k) − 1)
  S = zeros(1 << m)               # S[K+1] = Σ_{k∈K} log w_(k)
  νv = Vector{Float64}(undef, nkeys)
  g = Vector{Float64}(undef, nreps)

  @inbounds for b in 1:nreps
    Γ = 0.0
    for k in 1:m
      Γ += randexp(rng)                       # Γ_k = E_1 + … + E_k
      v = Γ / ℓ
      if v < 1
        z = tdistinvcdf(ν, 1 - v / 2)
        den = ν + z * z
        u[k] = ν / den
        r²[k] = z * z / den
      else
        u[k] = 1.0                            # ϱ_k := 0
        r²[k] = 0.0
      end
      bw[k] = r²[k] / u[k]
      lw[k] = -log(u[k])
    end

    # subset sums over all bitmasks, each from the mask without its lowest bit
    for K in 1:(1 << m) - 1
      k = trailing_zeros(K) + 1
      K′ = K & (K - 1)
      B[K + 1] = B[K′ + 1] + bw[k]
      S[K + 1] = S[K′ + 1] + lw[k]
    end

    for t in 1:nkeys
      νv[t] = _νf((1 + tab.τν[t]) / 2 * (lw[tab.k₀ν[t]] + S[tab.Ksν[t] + 1]))
    end

    best = 0.0                                # max of ϱ_{k₀}² ω_i ω_j
    for l in 1:nlab
      cand = r²[tab.k₀[l]] * (1 + B[tab.Kbi[l] + 1]) * νv[tab.ιi[l]] *
             (1 + B[tab.Kbj[l] + 1]) * νv[tab.ιj[l]]
      best = max(best, cand)
    end
    γ₁ = (n - 1) * sqrt(best)

    s = 0.0
    for k in 1:m
      s += u[k]^(-half)
    end
    γ₂ = 1 + s / ℓ

    g[b] = max(γ₁, γ₂)
  end

  return quantile!(g, q)                      # quantile! sorts g in place
end

# ---------------------------------------------------------------------
# Usage message printed when mBayR_fit is called without a usable input.
# ---------------------------------------------------------------------
function _mBayR_fit_usage()
  println("""
    mBayR_fit expects either a data matrix or a (sample size, covariance) pair,
    passed as keyword arguments:
        mBayR_fit(X = data)                     # X is the n × p data matrix
        mBayR_fit(n = size(X, 1), S = cov(X))   # S is the p × p sample covariance
    Optional keywords: γ, q, criterion, γ_ebic, n_path, γ0, Ω0, diag_cmp,
    γ_grid, K, span.
    If both X and (n, S) are given, X takes precedence.""")
  return nothing
end

# ---------------------------------------------------------------------
# Entry point.  Fits the estimator along a γ-continuation path (anneal from γ0
# up to the target γ), reusing ONE warm-started ADMM workspace across all stages,
# then unstandardizes the scales.  All arguments are keyword arguments.
#
# Sufficient statistics come from either the data matrix or a covariance:
#   X       : n × p data matrix, OR
#   n, S    : sample size n and p × p sample covariance S — ρ is standardized from
#             S and σᵢ = √Sᵢᵢ sets the data scale.  n must accompany S.
# If both are supplied X wins; if neither is usable a usage message is printed and
# `nothing` is returned.
#
# Choice of the slab penalty γ (unless γ is pinned explicitly) is governed by
# `criterion`:
#   :fsr   (default) γ = γ_q_forest(n, p, q), the finite-sample extreme-value
#          calibration.
#   :bic   γ chosen over a grid by minimizing the Gaussian BIC.
#   :ebic  γ chosen over a grid by minimizing the Extended BIC (Foygel & Drton
#          2010) — BIC plus a log-p complexity charge per edge, `γ_ebic` ∈ [0,1].
#          This is the high-dimensional-consistent selector: at p ≫ n plain BIC
#          under-penalizes the ~p²/2 candidate edges and, together with the slab's
#          de-biasing, lets a dense fit inflate the singular-ρ likelihood; EBIC
#          demands stronger per-edge evidence and stays conservative when n < p.
# An explicit `γ` overrides `criterion` (fits directly at that γ).  For :bic/:ebic
# the grid keywords `γ_grid`, `K`, `span` control the candidate set (see _ic_select).
#
#   γ       : penalty strength; if `nothing`, chosen per `criterion`
#   q       : upper quantile for the :fsr calibration / grid anchor (default 0.99)
#   γ_ebic  : Extended-BIC parameter (only used when criterion = :ebic; default 0.5)
#   n_path  : number of continuation stages (n_path = 1 ⇒ fit directly at γ)
#   γ0      : starting penalty of the path; if `nothing`, defaults to √n.  If the
#             start exceeds γ the ramp is skipped and γ is fit directly.
#   Ω0      : initial precision (correlation scale).  If given, it is decomposed
#             into λ0 = √diag(Ω0) and R0ᵢⱼ = −Ω0ᵢⱼ/√(Ω0ᵢᵢΩ0ⱼⱼ).
#             Otherwise the diagonal solution (λ = √(1−1/n), R = 0) seeds the path.
#   diag_cmp: if true, reject the fit in favour of the diagonal model whenever it
#             fails to beat it in log-posterior.
# Returns (lambda, R, eta, gamma) for every criterion, or nothing on a usage error.
# ---------------------------------------------------------------------
function mBayR_fit(; X=nothing, n=nothing, S=nothing, γ=nothing, q::Float64=0.99,
  criterion::Symbol=:fsr, γ_ebic::Float64=0.5,
  n_path::Int=4, γ0=nothing, Ω0=nothing, diag_cmp::Bool=true,
  γ_grid=nothing, K::Int=25, span::Float64=8.0)

  # sufficient statistics (n, p, ρ, σ) from X, or from (n, S); X takes precedence.
  # ρ is the unit-diagonal correlation matrix, stored as a plain symmetric Matrix
  # (upper triangle mirrored); σᵢ = √Sᵢᵢ returns λ to the data scale.
  if X isa AbstractMatrix
    n, p = size(X)
    ρ = Matrix(Symmetric(cor(X)))
    σ = std.(eachcol(X), corrected=false)
  elseif n isa Integer && n ≥ 1 && S isa AbstractMatrix && size(S, 1) == size(S, 2)
    n = Int(n)
    p = size(S, 1)
    σ = sqrt.(diag(S))                             # σᵢ = √Sᵢᵢ (scale taken from S)
    C = Matrix{Float64}(S) ./ (σ * σ')             # correlation from covariance
    @inbounds for i in 1:p
      C[i, i] = 1.0                                # exact unit diagonal
    end
    ρ = Matrix(Symmetric(C))
  else
    return _mBayR_fit_usage()
  end

  criterion in (:fsr, :bic, :ebic) ||
    error("mBayR_fit: criterion must be :fsr, :bic, or :ebic (got :$criterion)")

  # IC-selected γ: when a criterion other than :fsr is requested and γ is not
  # pinned explicitly, choose γ over a grid by minimizing the information
  # criterion.  (Each grid candidate is an independent cold fit — see _ic_select.)
  if γ === nothing && criterion !== :fsr
    sel = _ic_select(n, p, ρ, σ; criterion=criterion, γ_ebic=γ_ebic, q=q,
      n_path=n_path, γ_grid=γ_grid, K=K, span=span, γ0=γ0, diag_cmp=diag_cmp)
    return (lambda=sel.lambda, R=sel.R, eta=sel.eta, gamma=sel.gamma)
  end

  γend::Float64 = isnothing(γ) ? γ_q_forest(n, p, q) : Float64(γ)   # :fsr, or explicit γ
  γini::Float64 = isnothing(γ0) ? sqrt(n) : Float64(γ0)

  # initial state.  A warm start may be given as a precision Ω0 (standardized
  # scale), decomposed into scales + partial correlations.  Otherwise start from
  # the diagonal solution. η always starts close to zero
  if Ω0 !== nothing
    Ω = Matrix{Float64}(Ω0)
    d = sqrt.(diag(Ω))                            # λᵢ = √Ωᵢᵢ
    λ = copy(d)
    R = -Ω ./ (d * d')                            # Rᵢⱼ = −Ωᵢⱼ/√(Ωᵢᵢ Ωⱼⱼ)
    R[diagind(R)] .= 0.0                          # unit-diagonal Θ ⇒ zero-diagonal R
  else
    λ = sqrt(1 - 1 / n) .* ones(p)
    R = zeros(p, p)
  end
  η = 2.0^-20

  # one ADMM workspace, warm-started across every continuation stage
  ws = ADMMWorkspace(I - R)

  diag_obj = diag_cmp ? log_posterior(sqrt(1 - 1 / n) .* ones(p), zeros(p, p), 0.0, n, ρ, γend) : 0.0

  # γ-continuation: small γ is nearly convex (heavy slab); annealing up keeps the
  # iterate in the basin and tracks it to the target γ.  A single stage (or a start
  # already above γend) fits directly at γend; η is refreshed from the current
  # support only on stages after the first, preserving the seed η.
  γpath = (n_path == 1 || γini > γend) ? [γend] : exp.(LinRange(log(γini), log(γend), n_path))
  for (i, γi) in enumerate(γpath)
    i > 1 && (η = clamp(count(!iszero, R) / (p * (p - 1)), 2.0^-20, 1 - 2.0^-20))
    λ, R, η = train(λ, R, η, n, ρ, γi; ws=ws)
  end

  # safeguard (opt-in): fall back to the diagonal model if the fit does not beat
  # it (or yields a non-PD Θ, i.e. a non-finite objective)
  if diag_cmp
    obj_fit = log_posterior(λ, R, η, n, ρ, γend)
    if !isfinite(obj_fit) || obj_fit < diag_obj
      λ = sqrt(1 - 1 / n) .* ones(p)
      R = zeros(p, p)
      η = 0.0
    end
  end

  # back to data scale (λ was on the standardized/correlation scale)
  λ ./= σ
  return (lambda=λ, R=R, eta=η, gamma=γend)
end

# ---------------------------------------------------------------------
# Information criterion of a fitted correlation-scale precision Ω = Λ(I−R)Λ.
# Up to an additive constant common to every γ (same X, n, p),
#     ℓ = (n/2)[2 Σ log λ + logdet(I−R) − λ'(ρ∘(I−R))λ],
#     k = p + #{(i,j): i<j, R_ij ≠ 0}   (p diagonal scales + selected edges |E|).
#   :bic   BIC  = −2ℓ + k·log n
#   :ebic  EBIC = −2ℓ + k·log n + 4·γ_ebic·|E|·log p     (Foygel & Drton 2010)
# The extended term adds a log-p complexity charge per edge, so at p ≫ n it
# demands far stronger per-edge evidence than plain BIC — which under-penalizes
# the ~p²/2 candidate edges and, with the slab's de-biasing, lets a dense fit
# inflate the singular-ρ likelihood and be selected.  γ_ebic ∈ [0,1] (0 ⇒ BIC;
# 0.5 is the standard robust default).
# A non-PD Θ = I−R (non-finite logdet) returns +Inf, so that γ is never selected.
# η enters only the prior, not ℓ, and is a function of R̂; it is excluded from k
# (it would add the same constant to every candidate and cannot change the argmin).
# λ is on the correlation scale (before the final rescale by the column std).
# ---------------------------------------------------------------------
function ic_score(λ::Vector{Float64}, R::AbstractMatrix{Float64},
  n::Int, ρ::AbstractMatrix{Float64}; criterion::Symbol=:bic, γ_ebic::Float64=0.5)
  p = length(λ)
  ld, quad = logdet_and_quad(λ, R, ρ)
  isfinite(ld) || return Inf
  ℓ = n * (sum(log, λ) + 0.5 * (ld - quad))
  edges = 0
  @inbounds for j in 2:p, i in 1:j-1
    R[i, j] != 0 && (edges += 1)
  end
  ic = -2ℓ + edges * log(n)
  criterion === :ebic && (ic += 4 * γ_ebic * edges * log(p))
  return ic
end

# ---------------------------------------------------------------------
# IC γ-selection over a grid (mBayR_fit's :bic/:ebic path).  Each candidate γ
# is fit independently from a cold diagonal start with its own continuation
# ramp — the support is never carried between candidates, since the support IS
# the IC penalty term (warm-starting would let an edge entering at a small γ
# inflate the dimension of every larger-γ fit).
# The default grid is log-spaced, brackets γ_q_forest(n, p, q) by `span` in each
# direction, and has `K` points.
# Returns (lambda, R, eta, gamma, ic, grid, ics); λ on the DATA scale.
# ---------------------------------------------------------------------
function _ic_select(n::Int, p::Int, ρ::AbstractMatrix{Float64}, σ::Vector{Float64};
  criterion::Symbol, γ_ebic::Float64, q::Float64,
  n_path::Int, γ_grid, K::Int, span::Float64, γ0, diag_cmp::Bool)

  grid = if γ_grid !== nothing
    sort!(collect(Float64, γ_grid))
  else
    γ_q_forest(n, p, q) .* exp.(LinRange(-log(span), log(span), K))
  end

  bestλ = sqrt(1 - 1 / n) .* ones(p)             # correlation-scale diagonal fallback
  bestR = zeros(p, p)
  bestη = 0.0
  bestγ = Inf
  bestic = ic_score(bestλ, bestR, n, ρ; criterion=criterion, γ_ebic=γ_ebic)
  ics = Vector{Float64}(undef, length(grid))

  for (t, γ) in enumerate(grid)
    # fit at explicit γ (S = ρ has unit diagonal ⇒ σ ≡ 1 inside, λ returned on the
    # correlation scale).  Explicit γ ⇒ single fit, so no recursion into selection.
    fit = mBayR_fit(; n=n, S=ρ, γ=γ, n_path=n_path, γ0=γ0, diag_cmp=diag_cmp)
    b = ic_score(fit.lambda, fit.R, n, ρ; criterion=criterion, γ_ebic=γ_ebic)
    ics[t] = b
    if b < bestic
      bestic = b
      bestλ = fit.lambda
      bestR = fit.R
      bestη = fit.eta
      bestγ = fit.gamma
    end
  end

  bestλ = bestλ ./ σ                             # correlation scale → data scale
  return (lambda=bestλ, R=bestR, eta=bestη, gamma=bestγ, ic=bestic, grid=grid, ics=ics)
end

end # module
