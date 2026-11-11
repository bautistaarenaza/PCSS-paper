# =====================================================================
# fig_convergence_condition.jl — left-hand side of the limiting weak-coupling
# condition
#     2 C_Γ C_J Σ̃*_{max,S} Σ̃*_{∞,S} < 1
# against r/r_PD, for four ground truths with p = 256 and R* = r B, where B is
# a 0/1 adjacency pattern and r_PD = 1/φ_max(B) is the largest r for which
# Θ* = I − r B is positive definite.  Writes figs/coupling_limit_p256.pdf
# (the coupling figure) and prints the table of thresholds: for each ground
# truth, the value of r/r_PD up to which the condition above holds, and the
# same value for the irrepresentability condition of Ravikumar et al. (2011),
#     ‖Γ*_{S^c S} (Γ*_{SS})⁻¹‖_∞ < 1,   Γ* = Σ* ⊗ Σ*,
# where S contains the edges, in both orders, and the diagonal pairs (i, i),
# and S^c the remaining pairs.  It is evaluated at Λ* = I, so Σ* = (Θ*)⁻¹.
# A threshold of 1 means that the condition holds for every r < r_PD.
#
# Ground truths: a chain on 256 vertices, an open 16 × 16 lattice, 16 disjoint
# stars with 15 leaves, and 16 disjoint copies of K_{2,14}.  Disjoint copies
# leave the curves and the thresholds unchanged, since every constant is a
# maximum over blocks.  All four graphs are bipartite, so the signs of the
# partial correlations do not matter.
#
# Runtime: a few minutes, mostly the irrepresentability thresholds of the
# chain and the lattice.
#
# The colours match those of the graphs drawn next to the figure in the paper.
#
# Usage:
#   julia fig_convergence_condition.jl
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using LinearAlgebra, Printf, CairoMakie, LaTeXStrings

# ---- configuration ---------------------------------------------------
const OUT_FILE = joinpath(@__DIR__, "figs", "coupling_limit_p256.pdf")
const P = 256
const FRACS = range(0.02, 0.95; length=94)   # values of r/r_PD

# styling (as in fig_pr_main.jl)
const FIG_SIZE = (265, 212)        # in pt
const FONTSIZE = 9
const COLORS = ["#009AFA", "#E36F47", "#3EA44E", "#C371D2"]   # gtChain, gtLattice, gtStar, gtBip
const FRAME_W = 0.6
const TICK_W = 0.6
const TICK_LEN = 2.5
const GRID_COLOR = (:black, 0.1)
const GRID_W = 0.4

# ---- adjacency patterns ----------------------------------------------
function path_graph(p::Int)
  B = zeros(p, p)
  for i in 1:p-1
    B[i, i+1] = B[i+1, i] = 1.0
  end
  return B
end

# open L × L lattice, p = L²
function lattice_graph(L::Int)
  B = zeros(L^2, L^2)
  idx(a, b) = (a - 1) * L + b
  for a in 1:L, b in 1:L
    a < L && (B[idx(a, b), idx(a + 1, b)] = B[idx(a + 1, b), idx(a, b)] = 1.0)
    b < L && (B[idx(a, b), idx(a, b + 1)] = B[idx(a, b + 1), idx(a, b)] = 1.0)
  end
  return B
end

# star with hub 1 and d leaves
function star_graph(d::Int)
  B = zeros(d + 1, d + 1)
  B[1, 2:end] .= 1.0
  B[2:end, 1] .= 1.0
  return B
end

# complete bipartite graph K_{k,m}
function bipartite_graph(k::Int, m::Int)
  B = zeros(k + m, k + m)
  B[1:k, k+1:end] .= 1.0
  B[k+1:end, 1:k] .= 1.0
  return B
end

# c disjoint copies of Bblock
copies(Bblock::Matrix{Float64}, c::Int) = kron(Matrix{Float64}(I, c, c), Bblock)

# ---- the limiting weak-coupling condition ----------------------------
r_pd(B::Matrix{Float64}) = 1 / eigmax(Symmetric(B))

# 2 C_Γ C_J Σ̃*_{max,S} Σ̃*_{∞,S} for R* = r B (Λ* = I, so Σ̃* = (Θ*)⁻¹)
function coupling_lhs(B::Matrix{Float64}, r::Real)
  p = size(B, 1)
  Θ = Matrix{Float64}(I, p, p) .- r .* B
  Σ = inv(Θ)
  Σ = (Σ .+ Σ') ./ 2                                # remove round-off asymmetry

  S = findall(!iszero, B)                           # ordered pairs (i, j) in S
  iS = [c[1] for c in S]
  jS = [c[2] for c in S]
  Γ = Σ[iS, iS] .* Σ[jS, jS]                        # Γ*_SS
  CΓ = opnorm(inv(Γ), Inf)

  A = Σ .* Θ                                        # A* = Σ̃* ∘ Θ*
  CJ = opnorm(inv(Matrix{Float64}(I, p, p) .+ A), Inf)

  onS = B .!= 0
  Σmax_S = maximum(abs, Σ[onS])
  Σinf_S = maximum(sum(abs.(Σ) .* onS; dims=2))
  return 2 * CΓ * CJ * Σmax_S * Σinf_S
end

# ---- the irrepresentability condition of Ravikumar et al. (2011) -----
# ‖Γ*_{S^c S} (Γ*_{SS})⁻¹‖_∞ for R* = r B and Λ* = I, with Γ* = Σ* ⊗ Σ* and S the
# edges, in both orders, plus the diagonal pairs.  The rows of Γ*_{S^c S} are
# built for one first index i at a time, so the p² × p² matrix Γ* is never formed.
function irrepresentability_lhs(B::Matrix{Float64}, r::Real)
  p = size(B, 1)
  Σ = inv(Matrix{Float64}(I, p, p) .- r .* B)
  Σ = (Σ .+ Σ') ./ 2                                # remove round-off asymmetry

  onS = (B .!= 0) .| Matrix{Bool}(I, p, p)
  S = findall(onS)
  iS = [c[1] for c in S]
  jS = [c[2] for c in S]
  W = inv(Σ[iS, iS] .* Σ[jS, jS])                   # (Γ*_SS)⁻¹

  value = 0.0
  for i in 1:p
    M = (Σ[:, jS] .* Σ[i, iS]') * W                 # rows (i, j), j = 1, …, p
    for j in 1:p
      onS[i, j] || (value = max(value, sum(abs, @view M[j, :])))
    end
  end
  return value
end

# ---- thresholds --------------------------------------------------------
# r/r_PD at which lhs(B, r) reaches one, by bisection (lhs increases with r);
# 1 if it stays below one for every r < r_PD
function threshold_fraction(lhs, B::Matrix{Float64}; tol::Float64=1e-5)
  a = r_pd(B)
  lo, hi = 0.0, 1.0 - 1e-6
  lhs(B, hi * a) < 1 && return 1.0
  while hi - lo > tol
    mid = (lo + hi) / 2
    lhs(B, mid * a) < 1 ? (lo = mid) : (hi = mid)
  end
  return lo
end

# ---- figure and table ------------------------------------------------
function fig_convergence_condition(; outfile=OUT_FILE)
  # (name in the table, legend label, adjacency pattern)
  families = [
    ("Chain", "Chain", path_graph(P)),
    ("2D lattice", "2D lattice", lattice_graph(16)),
    ("Star, d = 15", L"Star, $d = 15$", copies(star_graph(15), 16)),
    ("K_{2,14}", L"$K_{2,14}$", copies(bipartite_graph(2, 14), 16)),
  ]
  @assert all(size(B, 1) == P for (_, _, B) in families)

  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  ax = Axis(fig[1, 1]; xlabel=L"r / r_{\mathrm{PD}}",
    ylabel=L"2\,C_\Gamma\,C_J\,\tilde{\Sigma}^*_{\max,\mathcal{S}}\,\tilde{\Sigma}^*_{\infty,\mathcal{S}}",
    yscale=log10, xticks=0:0.2:1,
    yticks=([1e-4, 1e-2, 1e0, 1e2], [L"10^{-4}", L"10^{-2}", L"10^{0}", L"10^{2}"]),
    spinewidth=FRAME_W, xtickwidth=TICK_W, ytickwidth=TICK_W,
    xticksize=TICK_LEN, yticksize=TICK_LEN, xgridcolor=GRID_COLOR, xgridwidth=GRID_W,
    ygridvisible=false)

  for (k, (_, label, B)) in enumerate(families)
    a = r_pd(B)
    lhs = [coupling_lhs(B, f * a) for f in FRACS]
    lines!(ax, FRACS, lhs; color=COLORS[k], linewidth=1.2, label=label)
  end
  hlines!(ax, [1.0]; color=:gray50, linestyle=:dash, linewidth=0.8)
  xlims!(ax, 0, 1)
  axislegend(ax; position=:lt, framevisible=false, padding=(2, 2, 2, 2), rowgap=2,
    patchsize=(16, 8))

  mkpath(dirname(outfile))
  save(outfile, fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", outfile)

  println("\nValue of r/r_PD up to which each condition holds (table of thresholds)")
  @printf("%-14s %9s %16s %20s\n", "Ground truth", "r_PD", "weak coupling", "irrepresentability")
  for (name, _, B) in families
    f_c = threshold_fraction(coupling_lhs, B)
    f_irr = threshold_fraction(irrepresentability_lhs, B)
    @printf("%-14s %9.4f %10.2f (%.4f) %13.2f (%.4f)\n", name, r_pd(B), f_c, f_c, f_irr, f_irr)
  end
  return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
  fig_convergence_condition()
end
