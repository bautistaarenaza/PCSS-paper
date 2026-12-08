# =====================================================================
# fig_gamma_m.jl — calibrated hyperparameter γ_q(m̄) against the edge bound m̄.
#
# One curve per sample size n in NS, for fixed p, with d̄ = 1 (matchings), so
# that γ_q(m̄) = γ_q(m̄, 1) is the hyperparameter of the main text.  Writes
# figs/gamma_m_p<p>_q<q>.pdf and a CSV with the same name (one row per m̄, one
# column per n).  If the CSV holds every requested value it is read instead of
# recomputed.
#
# All values share the same draws Γ_1, Γ_2, … in each replicate (common
# random numbers), so differences between points are not Monte Carlo noise.
# The script also prints, for each n, the largest relative change of γ_q(m̄)
# over m̄ ≥ M̄_REF with respect to γ_q(M̄_REF).
#
# Usage:
#   julia fig_gamma_m.jl                    # p = 256, q = 0.05, m̄ ≤ 10
#   julia fig_gamma_m.jl 256 0.01 20        # p q m̄max
#   julia fig_gamma_m.jl --recompute        # ignore an existing CSV
#   include("fig_gamma_m.jl"); fig_gamma_m(256; q=0.05)
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using Printf, CairoMakie, LaTeXStrings
import Random
using Random: AbstractRNG, Xoshiro, randexp
using PartialCorrelationSpikeSlab

# ---- configuration ---------------------------------------------------
const OUT_DIR = joinpath(@__DIR__, "figs")
const NS = [2^k for k in 3:6]       # sample sizes, one curve each
const M̄_REF = 5                     # value of m̄ used in the simulations
const NREPS = 50_000
const SEED = 1

# styling (as in fig_gamma_forest.jl)
const FIG_SIZE = (330, 215)        # in pt
const FONTSIZE = 9
const FRAME_W = 0.6
const TICK_W = 0.6
const TICK_LEN = 2.5
const GRID_COLOR = (:black, 0.06)
const GRID_W = 0.4
const MARKERS = [:circle, :rect, :utriangle, :diamond, :dtriangle, :cross, :xcross, :star5]  # one per curve, cycled

# ---- common random numbers -------------------------------------------
# As in fig_gamma_forest.jl: serves the exponential draws of
# PartialCorrelationSpikeSlab.γ_q from a fixed matrix E (m̄max × nreps), so
# that replicate b uses E[1:m̄, b].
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

function common_γ_q(E, n, p; q, m̄)
  rng = CommonDraws(E, m̄, 0, 1)
  γ = PartialCorrelationSpikeSlab.γ_q(n, p; q=q, m̄=m̄, d̄=1, nreps=size(E, 2), rng=rng)
  (rng.b, rng.k) == (size(E, 2), m̄) || error("γ_q did not use the draws as expected")
  return γ
end

# ---- curves ----------------------------------------------------------
# γ values, one column per n and one row per m̄
function gamma_table(p; q, m̄s, ns, nreps, seed)
  E = randexp(Xoshiro(seed), maximum(m̄s), nreps)
  Γ = zeros(length(m̄s), length(ns))
  for (j, n) in enumerate(ns)
    t = @elapsed for (i, m̄) in enumerate(m̄s)
      Γ[i, j] = common_γ_q(E, n, p; q=q, m̄=m̄)
    end
    @printf("n = %-5d %7.2f s\n", n, t)
  end
  return Γ
end

function write_gamma_csv(file, Γ, m̄s, ns)
  open(file, "w") do io
    println(io, join(["mbar"; ["n=$n" for n in ns]], ","))
    for (i, m̄) in enumerate(m̄s)
      println(io, join([string(m̄); [@sprintf("%.10g", γ) for γ in Γ[i, :]]], ","))
    end
  end
end

# the requested values from a CSV, or nothing if a value is missing
function read_gamma_csv(file, m̄s, ns)
  lines = filter(!isempty, strip.(readlines(file)))
  isempty(lines) && return nothing
  header = split(lines[1], ",")
  rows = Dict(parse(Int, first(split(l, ","))) => split(l, ",") for l in lines[2:end])
  Γ = zeros(length(m̄s), length(ns))
  for (j, n) in enumerate(ns)
    c = findfirst(==("n=$n"), header)
    c === nothing && return nothing
    for (i, m̄) in enumerate(m̄s)
      haskey(rows, m̄) && length(rows[m̄]) ≥ c && !isempty(rows[m̄][c]) || return nothing
      Γ[i, j] = parse(Float64, rows[m̄][c])
    end
  end
  return Γ
end

# largest relative change of γ_q(m̄) over m̄ ≥ m̄ref, with respect to γ_q(m̄ref)
function report_changes(Γ, m̄s, ns, m̄ref)
  i0 = findfirst(==(m̄ref), m̄s)
  i0 === nothing && return
  println("largest relative change of γ_q(m̄) for m̄ ≥ $m̄ref, with respect to γ_q($m̄ref):")
  for (j, n) in enumerate(ns)
    rel = maximum(abs.(Γ[i0:end, j] ./ Γ[i0, j] .- 1))
    @printf("  n = %-5d γ_q(%d) = %8.3f   change = %.2e\n", n, m̄ref, Γ[i0, j], rel)
  end
end

# ---- main ------------------------------------------------------------
function fig_gamma_m(p::Int; q::Float64=0.05, m̄s=1:10, ns=NS,
  nreps::Int=NREPS, seed::Int=SEED, recompute::Bool=false)
  stem = joinpath(OUT_DIR, @sprintf("gamma_m_p%d_q%g", p, q))
  csv = stem * ".csv"
  mkpath(OUT_DIR)

  Γ = !recompute && isfile(csv) ? read_gamma_csv(csv, m̄s, ns) : nothing
  if Γ === nothing
    Γ = gamma_table(p; q=q, m̄s=m̄s, ns=ns, nreps=nreps, seed=seed)
    write_gamma_csv(csv, Γ, m̄s, ns)
    println("wrote ", csv)
  else
    println("read ", csv)
  end
  report_changes(Γ, m̄s, ns, M̄_REF)

  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  ax = Axis(fig[1, 1]; xlabel=L"\bar{m}", ylabel=L"\gamma_q(\bar{m})",
    xticks=collect(m̄s), spinewidth=FRAME_W, xtickwidth=TICK_W, ytickwidth=TICK_W,
    xticksize=TICK_LEN, yticksize=TICK_LEN, xgridcolor=GRID_COLOR, ygridcolor=GRID_COLOR,
    xgridwidth=GRID_W, ygridwidth=GRID_W)
  colors = cgrad(:viridis, length(ns); categorical=true)
  for (j, n) in enumerate(ns)
    scatterlines!(ax, collect(m̄s), Γ[:, j]; color=colors[j],
      linewidth=1, marker=MARKERS[mod1(j, length(MARKERS))], markersize=6, label=latexstring("n = $n"))
  end
  vlines!(ax, [M̄_REF]; color=:gray50, linestyle=:dash, linewidth=0.8)
  Legend(fig[1, 2], ax; framevisible=false, padding=(0, 0, 0, 0), rowgap=0)

  save(stem * ".pdf", fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", stem, ".pdf")
  return fig, Γ
end

if abspath(PROGRAM_FILE) == @__FILE__
  recompute = "--recompute" in ARGS
  args = filter(!=("--recompute"), ARGS)
  p = length(args) ≥ 1 ? parse(Int, args[1]) : 256
  q = length(args) ≥ 2 ? parse(Float64, args[2]) : 0.05
  m̄max = length(args) ≥ 3 ? parse(Int, args[3]) : 10
  fig_gamma_m(p; q=q, m̄s=1:m̄max, recompute=recompute)
end
