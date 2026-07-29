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
# Dependencies: LinearAlgebra, Statistics, FastLapackInterface.
# =====================================================================

using LinearAlgebra
using LinearAlgebra.LAPACK: syevr!
using Statistics: cor, std
using FastLapackInterface: HermitianEigenWs

export mBayR_fit, mBayR_bic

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
# Log-posterior (objective): Gaussian pseudo-likelihood + mixture prior.
# Called only for the diagonal-vs-fit safeguard and optional monitoring.
# ---------------------------------------------------------------------
function log_posterior(λ::Vector{Float64}, R::AbstractMatrix{Float64},
  η::Float64, n::Int, ρ::AbstractMatrix{Float64}, γ::Float64)
  p = size(ρ, 1)
  Θ = I - R                                              # scaled precision
  smooth = (1 - 1 / n) * sum(log, λ) +
           0.5 * (logdet(Θ) - dot(λ, (ρ .* Θ) * λ))      # ½(logdet Θ − λ'(ρ∘Θ)λ)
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
  Θold::Matrix{Float64}
  aux::Matrix{Float64}
  Vw::Matrix{Float64}     # V·Diagonal(eigvals) buffer
  eigws::E                # preallocated symmetric-eigen (syevr!) workspace
end

function ADMMWorkspace(Θ0::AbstractMatrix{Float64})
  p = size(Θ0, 1)
  Θ = Matrix{Float64}(Θ0)
  G = similar(Θ)
  eigws = HermitianEigenWs(G; vecs=true)
  ADMMWorkspace(Θ, zeros(p, p), 1.0, G,
    similar(Θ), similar(Θ), similar(Θ), similar(Θ), eigws)
end

# ---------------------------------------------------------------------
# M-step for R: weighted graphical lasso
#     min_Φ  ½n(tr Σ̂Φ − logdet Φ) + Σ_ij Γ_ij|Φ_ij|
# solved by ADMM with split Φ = Θ, dual A, penalty β (warm-started via
# `ws`).  On return, R holds the partial-correlation matrix obtained by
# renormalizing the converged precision Θ.  Returns the sweep count.
# ---------------------------------------------------------------------
function update_R!(R::Matrix{Float64}, n::Int,
  Σ̂::Symmetric{Float64,Matrix{Float64}}, Γ::Matrix{Float64},
  ws::ADMMWorkspace, tol::Float64; admm_max_iter::Int=2^8)
  p = size(R, 1)
  Θ, A, Φ = ws.Θ, ws.A, ws.Φ
  G, Θold, aux, Vw = ws.G, ws.Θold, ws.aux, ws.Vw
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
    mul!(Vw, V, Diagonal(g))
    mul!(Φ, Vw, transpose(V))                 # Φ = V diag(φ) V'  (PD)

    # ---- Θ-update (split precision = I − R): soft-threshold -------
    copyto!(Θold, Θ)
    @inbounds @. aux = β * Φ + A
    @inbounds @. Θ = sign(aux) * max(abs(aux) - Γ, 0.0) / β
    @inbounds for i in 1:p
      Θ[i, i] = 1.0                         # unit diagonal ⇔ R has zero diagonal
    end

    # ---- dual update ----------------------------------------------
    @inbounds @. A += β * (Φ - Θ)

    # ---- residuals + penalty (β) balancing ------------------------
    ϵ1 = norm(Φ - Θ)                          # primal residual
    ϵ2 = β * norm(Θ - Θold)                   # dual residual
    converged = (ϵ1 ≤ tol * max(norm(Φ), norm(Θ))) && (ϵ2 ≤ tol * norm(A))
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
  @inbounds for j in 1:p
    sj = sqrt(P[j, j])
    for i in 1:p
      R[i, j] = i == j ? 0.0 : -P[i, j] / (sqrt(P[i, i]) * sj)
    end
  end
  return s
end

# ---------------------------------------------------------------------
# M-step for λ: Gauss–Seidel sweep of the per-coordinate diagonal solve
#     λ_j = ½(√(b_j² − 4c_j) − b_j),   b_j = −Σ_k λ_k (ρ∘R)_{jk},
#     c_j = 1/n − 1   (positive root, so λ_j > 0 always).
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
        bj -= λ[k] * ρR[j, k]
      end
      λ[j] = 0.5 * (sqrt(bj^2 - 4cj) - bj)
    end
    # relative change on the log scale (matches the original criterion)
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
# if omitted.  Returns (λ, R, η).
# ---------------------------------------------------------------------
function train(λ0::Vector{Float64}, R0::Matrix{Float64}, η0::Float64,
  n::Int, ρ::AbstractMatrix{Float64}, γ::Float64;
  ws::ADMMWorkspace=ADMMWorkspace(I - R0),
  solution_tol::Float64=2.0^-12,
  # R_update_tol::Float64=2.0^-4 * sqrt(log(size(ρ, 1))),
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
    update_R!(R, n, Symmetric(Σ̂), Γ, ws, R_update_tol)

    # M-step (λ): per-coordinate diagonal solve on ρ ∘ R
    copyto!(old_λ, λ)
    @inbounds @. ρR = ρ * R
    update_λ!(λ, n, ρR)

    # M-step (η): mean responsibility over off-diagonal pairs
    old_η = η
    η = sum_upper(B) / L

    # convergence: (λ, support, η) stable — no per-iteration logdet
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
# Data-driven penalty γ.  Calibrates the slab to the asymptotic
# q-quantile of the largest |sample Pearson correlation| under a
# diagonal (independence) null.  By the Jiang / Cai–Jiang extreme-value
# law, with L_n = max_{i<j}|ρ̂_ij|,
#     n·L_n² − 4log p + loglog p  ⇒  Gumbel,  CDF exp(−(8π)^{−1/2}e^{−y/2}),
# whose q-quantile inverts to
#     ρ_max(q) = √( [−log(8π) − 2log(−log q) + 4log p − loglog p] / n ).
# Then γ ≈ (n−1)·ρ_max(q) thresholds spurious correlations.
# (Asymptotic in (n, p); the radicand is clamped at 0 and the
# correlation at 1 for robustness at small p / small q.)
# ---------------------------------------------------------------------
function γ_q(n::Int, p::Int, q::Float64)
  L = p * (p - 1) / 2
  radicand = -log(8 * π) - 2 * log(-log(q)) + 4 * log(p) - log(log(p))
  ρmax_q = sqrt(max(0.0, radicand) / n)
  if ρmax_q < 1
    g_local = (n - 1) * ρmax_q
    g_single = (1 - ρmax_q^2)^(1 - n / 2) / (ℯ * L)
    return max(g_local, g_single)
  else
    return Inf
  end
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
    Optional keywords: γ, q, criterion, γ_ebic, n_path, γ0, Ω0, diag_cmp.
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
#   :fsr   (default) γ = γ_q(n, p, q), the finite-sample extreme-value calibration.
#   :bic   γ chosen over a grid by minimizing the Gaussian BIC.
#   :ebic  γ chosen over a grid by minimizing the Extended BIC (Foygel & Drton
#          2010) — BIC plus a log-p complexity charge per edge, `γ_ebic` ∈ [0,1].
#          This is the high-dimensional-consistent selector: at p ≫ n plain BIC
#          under-penalizes the ~p²/2 candidate edges and, together with the slab's
#          de-biasing, lets a dense fit inflate the singular-ρ likelihood; EBIC
#          demands stronger per-edge evidence and stays conservative when n < p.
# An explicit `γ` overrides `criterion` (fits directly at that γ).  For :bic/:ebic
# the grid keywords `γ_grid`, `K`, `span` control the candidate set (see mBayR_bic).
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
  # ρ is the unit-diagonal correlation matrix; σᵢ = √Sᵢᵢ returns λ to the data scale.
  if X isa AbstractMatrix
    n, p = size(X)
    ρ = Symmetric(cor(X))
    σ = std.(eachcol(X), corrected=false)
  elseif n isa Integer && n ≥ 1 && S isa AbstractMatrix && size(S, 1) == size(S, 2)
    n = Int(n)
    p = size(S, 1)
    σ = sqrt.(diag(S))                             # σᵢ = √Sᵢᵢ (scale taken from S)
    C = Matrix{Float64}(S) ./ (σ * σ')             # correlation from covariance
    @inbounds for i in 1:p
      C[i, i] = 1.0                                # exact unit diagonal
    end
    ρ = Symmetric(C)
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

  γend::Float64 = isnothing(γ) ? γ_q(n, p, q) : Float64(γ)   # :fsr, or explicit γ
  if !isfinite(γend)
    λ = (sqrt(1 - 1 / n) .* ones(p)) ./ σ
    return (lambda=λ, R=zeros(p, p), eta=0.0, gamma=γend)
  end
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
  Θ = I - R
  ld = logdet(Θ)
  isfinite(ld) || return Inf
  ℓ = n * (sum(log, λ) + 0.5 * (ld - dot(λ, (ρ .* Θ) * λ)))
  edges = 0
  @inbounds for j in 2:p, i in 1:j-1
    R[i, j] != 0 && (edges += 1)
  end
  ic = -2ℓ + edges * log(n)
  criterion === :ebic && (ic += 4 * γ_ebic * edges * log(p))
  return ic
end

# ---------------------------------------------------------------------
# IC γ-selection over a grid (shared by mBayR_fit's :bic/:ebic path and by
# mBayR_bic).  Each candidate γ is fit independently from a cold diagonal start
# with its own continuation ramp — the support is never carried between
# candidates, since the support IS the IC penalty term (warm-starting would let
# an edge entering at a small γ inflate the dimension of every larger-γ fit).
# The default grid is log-spaced, brackets γ_q(n, p, q) by `span` in each
# direction (falling back to √(n log p) when γ_q is not finite), and `K` points.
# Returns (lambda, R, eta, gamma, ic, grid, ics); λ on the DATA scale.
# ---------------------------------------------------------------------
function _ic_select(n::Int, p::Int, ρ::AbstractMatrix{Float64}, σ::Vector{Float64};
  criterion::Symbol, γ_ebic::Float64, q::Float64,
  n_path::Int, γ_grid, K::Int, span::Float64, γ0, diag_cmp::Bool)

  grid = if γ_grid !== nothing
    sort!(collect(Float64, γ_grid))
  else
    a = γ_q(n, p, q)
    a = isfinite(a) ? a : sqrt(n * log(p))
    a .* exp.(LinRange(-log(span), log(span), K))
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
