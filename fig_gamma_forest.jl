# =====================================================================
# fig_gamma_forest.jl — calibrated hyperparameter γ_q(m̄, d̄) against m̄.
#
# One curve per d̄ in D̄S (each for m̄ ≥ d̄), the curve d̄ = m̄, and a dashed
# line at 2√(n log p).  Writes figs/gamma_forest_n<n>_p<p>_q<q>.pdf and a CSV
# with the same name (one row per m̄, one column per curve).  If the CSV holds
# every requested value it is read instead of recomputed.
#
# All values share the same draws Γ_1, Γ_2, … in each replicate (common
# random numbers), so differences between points are not Monte Carlo noise.
#
# Cost: at d̄ = m̄ there are 791 configurations for m̄ = 5, 3983 for m̄ = 6,
# 19297 for m̄ = 7 and 90815 for m̄ = 8, and several times more for each further
# m̄, so the points m̄ = 9 and 10 dominate and recomputing is much slower than
# reading the CSV shipped in figs/.
#
# Usage:
#   julia fig_gamma_forest.jl                    # n = 64, p = 256, q = 0.05, m̄ ≤ 10
#   julia fig_gamma_forest.jl 32 256 0.01 10     # n p q m̄max
#   julia fig_gamma_forest.jl --recompute        # ignore an existing CSV
#   include("fig_gamma_forest.jl"); fig_gamma_forest(64, 256; q=0.05)
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using Printf, CairoMakie, LaTeXStrings
import Random
using Random: AbstractRNG, Xoshiro, randexp
using PartialCorrelationSpikeSlab

# ---- configuration ---------------------------------------------------
const OUT_DIR = joinpath(@__DIR__, "figs")
const D̄S = [1, 2, 3, 4]
const NREPS = 50_000
const SEED = 1
const YLIMS = (35.5, 89)           # chosen for n = 64, p = 256 (nothing = automatic)

# styling (as in fig_pr_main.jl)
const FIG_SIZE = (330, 215)        # in pt
const FONTSIZE = 9
const COLORS = Makie.wong_colors()[[1, 2, 3, 4]]
const MARKERS = [:circle, :rect, :utriangle, :dtriangle]  # one per d̄ in D̄S (d̄ = m̄ uses :diamond)
const FRAME_W = 0.6
const TICK_W = 0.6
const TICK_LEN = 2.5
const GRID_COLOR = (:black, 0.06)  # as in fig_pr_main.jl
const GRID_W = 0.4

# ---- common random numbers -------------------------------------------
# Serves the exponential draws of PartialCorrelationSpikeSlab.γ_q from a fixed matrix E (m̄max × nreps):
# replicate b uses E[1:m̄, b].  Relies on γ_q drawing exactly m̄ values per
# replicate through randexp, which `common_γ_q` checks.
mutable struct CommonDraws <: AbstractRNG
  E::Matrix{Float64}
  m̄::Int
  k::Int
  b::Int
end

function Random.randexp(r::CommonDraws)
  r.k += 1
  if r.k > r.m̄
    r.k = 1
    r.b += 1
  end
  return r.E[r.k, r.b]
end

function common_γ_q(E, n, p; q, m̄, d̄)
  rng = CommonDraws(E, m̄, 0, 1)
  γ = PartialCorrelationSpikeSlab.γ_q(n, p; q=q, m̄=m̄, d̄=d̄, nreps=size(E, 2), rng=rng)
  (rng.b, rng.k) == (size(E, 2), m̄) || error("γ_q did not use the draws as expected")
  return γ
end

# ---- curves ----------------------------------------------------------
# requested curves as (label, CSV column, m̄ values, d̄), one per d̄ and then
# d̄ = m̄ (stored as d̄ = 0)
function curve_specs(p, m̄s, d̄s)
  specs = Tuple{LaTeXString,String,Vector{Int},Int}[]
  for d̄ in d̄s
    mv = [m̄ for m̄ in m̄s if d̄ ≤ m̄ ≤ p - 1]
    isempty(mv) || push!(specs, (latexstring("\\bar{d} = $d̄"), "dbar=$d̄", mv, d̄))
  end
  push!(specs, (L"\bar{d} = \bar{m}", "dbar=mbar", [m̄ for m̄ in m̄s if m̄ ≤ p - 1], 0))
  return specs
end

# curves as (label, CSV column, m̄ values, γ values)
function gamma_curves(n, p; q, m̄s, d̄s, nreps, seed)
  E = randexp(Xoshiro(seed), maximum(m̄s), nreps)
  curves = Tuple{LaTeXString,String,Vector{Int},Vector{Float64}}[]
  for (label, col, mv, d̄) in curve_specs(p, m̄s, d̄s)
    t = @elapsed γv = [common_γ_q(E, n, p; q=q, m̄=m̄, d̄=(d̄ == 0 ? m̄ : d̄)) for m̄ in mv]
    @printf("%-10s %7.2f s\n", col, t)
    push!(curves, (label, col, mv, γv))
  end
  return curves
end

function write_gamma_csv(file, curves, m̄s)
  open(file, "w") do io
    println(io, join(["mbar"; [c[2] for c in curves]], ","))
    for m̄ in m̄s
      row = [string(m̄)]
      for (_, _, mv, γv) in curves
        i = findfirst(==(m̄), mv)
        push!(row, i === nothing ? "" : @sprintf("%.10g", γv[i]))
      end
      println(io, join(row, ","))
    end
  end
end

# the requested curves from a CSV, or nothing if a value is missing
function read_gamma_csv(file, p, m̄s, d̄s)
  lines = filter(!isempty, strip.(readlines(file)))
  isempty(lines) && return nothing
  header = split(lines[1], ",")
  rows = Dict(parse(Int, first(split(l, ","))) => split(l, ",") for l in lines[2:end])
  curves = Tuple{LaTeXString,String,Vector{Int},Vector{Float64}}[]
  for (label, col, mv, _) in curve_specs(p, m̄s, d̄s)
    j = findfirst(==(col), header)
    j === nothing && return nothing
    γv = Float64[]
    for m̄ in mv
      haskey(rows, m̄) && length(rows[m̄]) ≥ j && !isempty(rows[m̄][j]) || return nothing
      push!(γv, parse(Float64, rows[m̄][j]))
    end
    push!(curves, (label, col, mv, γv))
  end
  return curves
end

# ---- main ------------------------------------------------------------
function fig_gamma_forest(n::Int, p::Int; q::Float64=0.05, m̄s=1:10, d̄s=D̄S,
  nreps::Int=NREPS, seed::Int=SEED, ylims=YLIMS, recompute::Bool=false)
  q > 0.5 && @warn "q is the level of the calibration: q = $q gives the $(1 - q)-quantile"
  stem = joinpath(OUT_DIR, @sprintf("gamma_forest_n%d_p%d_q%g", n, p, q))
  csv = stem * ".csv"
  mkpath(OUT_DIR)

  curves = !recompute && isfile(csv) ? read_gamma_csv(csv, p, m̄s, d̄s) : nothing
  if curves === nothing
    curves = gamma_curves(n, p; q=q, m̄s=m̄s, d̄s=d̄s, nreps=nreps, seed=seed)
    write_gamma_csv(csv, curves, m̄s)
    println("wrote ", csv)
  else
    println("read ", csv)
  end

  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  ax = Axis(fig[2, 1]; xlabel=L"\bar{m}", ylabel=L"\gamma_q(\bar{m}, \bar{d})",
    xticks=collect(m̄s), spinewidth=FRAME_W, xtickwidth=TICK_W, ytickwidth=TICK_W,
    xticksize=TICK_LEN, yticksize=TICK_LEN, xgridcolor=GRID_COLOR, ygridcolor=GRID_COLOR,
    xgridwidth=GRID_W, ygridwidth=GRID_W)
  for (k, (label, _, mv, γv)) in enumerate(curves)
    if k == length(curves)                     # d̄ = m̄
      scatterlines!(ax, mv, γv; color=:black, linewidth=1, marker=:diamond,
        markersize=7.5, label=label)
    else
      scatterlines!(ax, mv, γv; color=COLORS[k], linewidth=1.2, linestyle=:dot,
        marker=MARKERS[mod1(k, length(MARKERS))], markersize=6.5, label=label)
    end
  end
  hlines!(ax, [2 * sqrt(n * log(p))]; color=:gray50, linestyle=:dash, linewidth=0.8,
    label=L"2\sqrt{n \, \log p}")
  ylims === nothing || ylims!(ax, ylims...)
  Legend(fig[1, 1], ax; orientation=:horizontal, nbanks=2, framevisible=false,
    tellwidth=false, tellheight=true, padding=(0, 0, 0, 0), colgap=10, rowgap=0)
  rowgap!(fig.layout, 1, 4)

  save(stem * ".pdf", fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", stem, ".pdf")
  return fig, curves
end

if abspath(PROGRAM_FILE) == @__FILE__
  recompute = "--recompute" in ARGS
  args = filter(!=("--recompute"), ARGS)
  n = length(args) ≥ 1 ? parse(Int, args[1]) : 64
  p = length(args) ≥ 2 ? parse(Int, args[2]) : 256
  q = length(args) ≥ 3 ? parse(Float64, args[3]) : 0.05
  m̄max = length(args) ≥ 4 ? parse(Int, args[4]) : 10
  fig_gamma_forest(n, p; q=q, m̄s=1:m̄max, recompute=recompute)
end
