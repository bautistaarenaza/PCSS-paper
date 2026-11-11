# =====================================================================
# fig_truths.jl — degree d_i and local clustering coefficient C_i of the
# vertices of the ground truths, one panel each.
#
# Each panel overlays the three models as Gaussian kernel density estimates,
# pooled over the ground truths at the mean degree nearest DEGREE and, unless
# SIGNAL is set, over every magnitude r*.  Only the supports are read, from
# truths/p_<p>_<structure>.h5.  The y-axis is unlabelled.
#
# Bandwidths follow Silverman's rule, floored at DEG_BW_MIN and CLUST_BW_MIN,
# since d_i is an integer and C_i has atoms at values such as 1/2 and 2/3.
# With DEG_LOGSCALE the degree panel has a log axis and shows the density of
# log d_i.  Vertices with d_i < 2 have no C_i, and their number is printed.
#
# Usage:
#   julia fig_truths.jl
#   include("fig_truths.jl"); fig_truths(degree=2.0)
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using HDF5, Printf, Statistics, CairoMakie, LaTeXStrings

# ---- configuration ---------------------------------------------------
const TRUTHS_DIR = joinpath(@__DIR__, "benchmarks", "truths")
const OUT_DIR = joinpath(@__DIR__, "figs")
const OUT_STEM = "truths"          # figs/truths_d<degree>.pdf

const P = 256
const STRUCTURES = ["er", "torus", "pa"]
const STRUCTURE_TITLES = Dict("er" => "Erdős–Rényi", "torus" => "Torus",
  "pa" => "Preferential attachment")
const DEGREE = 17.5                # mean degree ⟨d⟩ (nearest stored value is used)
const SIGNAL = nothing             # nothing = pool every r*; or e.g. 0.085

const DEG_BW_MIN = 1.0             # smallest bandwidth of the degree densities
const CLUST_BW_MIN = 0.01          # smallest bandwidth of the clustering densities
const N_GRID = 600                 # evaluation points of each density
const XLABEL_DEG = L"Degree $d_i$"
const XLABEL_CLUST = L"Clustering coefficient $C_i$"
const DEG_LOGSCALE = false         # log degree axis (density of log d_i)
const DEG_XLIMS = (4, 120)         # degree range shown when DEG_LOGSCALE
const DEG_TICKS = [5, 10, 20, 50, 100]
const Y_PAD = 0.015                # margin below zero, as a fraction of the top

# styling (as in fig_pr_main.jl)
const FIG_SIZE = (400, 120)        # in pt (about 5.6 in wide)
const FONTSIZE = 9
const COLORS = Makie.wong_colors()[[1, 2, 3]]   # blue, orange, green
const FILL_ALPHA = 0.25            # opacity of the area under each density
const LINE_W = 0.9                 # width of the density lines (pt)
const FRAME_W = 0.6                # axis frame line width (pt)
const TICK_W = 0.6                 # tick line width (pt)
const TICK_LEN = 2.5               # tick length (pt)

# Julia writes attributes as scalars, R's hdf5r as length-1 vectors
scalar(x) = x
scalar(x::AbstractArray) = length(x) == 1 ? first(x) :
                           error("expected a scalar attribute, got $(length(x)) values")
att_f64(a, k) = Float64(scalar(read(a[k])))

nearest(vals, target) = vals[argmin(abs.(vals .- target))]

# --- vertex measures ---------------------------------------------------
# d_i and C_i of the graph whose upper triangle is `col` (order of utriRs)
function degree_clustering(col::AbstractVector{<:Real}, p::Int)
  A = zeros(p, p)
  k = 0
  @inbounds for j in 2:p, i in 1:j-1
    k += 1
    if col[k] != 0
      A[i, j] = 1.0
      A[j, i] = 1.0
    end
  end
  deg = vec(sum(A; dims=2))
  # Σ_j (A²)_ij A_ij counts every triangle at i twice
  tri = vec(sum((A * A) .* A; dims=2)) ./ 2
  C = [deg[i] ≥ 2 ? tri[i] / (deg[i] * (deg[i] - 1) / 2) : NaN for i in 1:p]
  return round.(Int, deg), C
end

# --- loading -----------------------------------------------------------
# pooled d_i and C_i of model `s` at the mean degree nearest `degree` (and at
# the r* nearest `signal`, if given)
function load_measures(s, p; degree, signal, truths_dir=TRUTHS_DIR)
  tfile = joinpath(truths_dir, "p_$(p)_$(s).h5")
  isfile(tfile) || error("truths bank not found: $tfile")
  deg = Int[]
  C = Float64[]
  ngraphs = 0
  deg_used = NaN
  sig_used = NaN
  h5open(tfile, "r") do fid
    groups = [(g=g, degree=att_f64(HDF5.attributes(fid[g]), "degree"),
      signal=att_f64(HDF5.attributes(fid[g]), "signal")) for g in keys(fid)]
    isempty(groups) && error("no groups in $tfile")
    deg_used = nearest(unique(getfield.(groups, :degree)), degree)
    groups = filter(gr -> gr.degree == deg_used, groups)
    if signal !== nothing
      sig_used = nearest(unique(getfield.(groups, :signal)), signal)
      groups = filter(gr -> gr.signal == sig_used, groups)
    end
    for gr in groups
      U = read(fid[gr.g]["utriRs"])
      for m in axes(U, 2)
        d, c = degree_clustering(view(U, :, m), p)
        append!(deg, d)
        append!(C, c)
        ngraphs += 1
      end
    end
  end
  return (deg=deg, C=C, ngraphs=ngraphs, degree=deg_used, signal=sig_used)
end

# --- kernel density estimates ------------------------------------------
# Silverman's rule of thumb, floored at `hmin`
function bandwidth(x, hmin)
  n = length(x)
  q1, q3 = quantile(x, [0.25, 0.75])
  spread = min(std(x), (q3 - q1) / 1.34)
  spread > 0 || return hmin
  return max(0.9 * spread * n^(-1 / 5), hmin)
end

# Gaussian kernel density of the finite entries of `v` on `grid`, computed over
# the distinct values (rounded to 1e-6) with their multiplicities
function kde(v, grid; hmin)
  x = filter(isfinite, Float64.(v))
  h = bandwidth(x, hmin)
  w = Dict{Float64,Int}()
  for t in x
    k = round(t; digits=6)
    w[k] = get(w, k, 0) + 1
  end
  dens = zeros(length(grid))
  c = 1 / (length(x) * h * sqrt(2π))
  for (t, cnt) in w, (g, xg) in enumerate(grid)
    z = (xg - t) / h
    abs(z) < 8 && (dens[g] += cnt * exp(-z^2 / 2))
  end
  return dens .* c, h
end

function draw_density!(ax, grid, dens, color)
  band!(ax, grid, zeros(length(grid)), dens; color=(color, FILL_ALPHA))
  lines!(ax, grid, dens; color=color, linewidth=LINE_W)
  return nothing
end

# --- main --------------------------------------------------------------
# "17.5" -> "17p5", "2.0" -> "2"
fname_num(x) = replace(string(isinteger(x) ? Int(x) : x), "." => "p")

function fig_truths(; degree=DEGREE, signal=SIGNAL, outfile=nothing, truths_dir=TRUTHS_DIR)
  # ---- data ----
  data = Dict{String,Any}()
  for s in STRUCTURES
    d = load_measures(s, P; degree=degree, signal=signal, truths_dir=truths_dir)
    data[s] = d
    nundef = count(!isfinite, d.C)
    @printf("%-6s ⟨d⟩ %.2f  graphs %3d  mean degree %6.2f  min degree %3d  max degree %4d  mean C %.3f  (C undefined: %d vertices)\n",
      s, d.degree, d.ngraphs, mean(d.deg), minimum(d.deg), maximum(d.deg),
      mean(filter(isfinite, d.C)), nundef)
  end
  deg_used = data[first(STRUCTURES)].degree
  outfile === nothing &&
    (outfile = joinpath(OUT_DIR, "$(OUT_STEM)_d$(fname_num(round(deg_used; digits=2))).pdf"))
  dmax = maximum(maximum(data[s].deg) for s in STRUCTURES)
  deg_grid = DEG_LOGSCALE ?
             exp.(range(log(DEG_XLIMS[1]), log(DEG_XLIMS[2]); length=N_GRID)) :
             collect(range(0, dmax; length=N_GRID))
  clust_grid = collect(range(0, 1; length=N_GRID))

  # ---- figure ----
  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  style = (spinewidth=FRAME_W, xgridvisible=false, ygridvisible=false,
    xtickwidth=TICK_W, xticksize=TICK_LEN)
  ax1 = DEG_LOGSCALE ?
        Axis(fig[2, 1]; style..., xlabel=XLABEL_DEG, xscale=log10,
    xticks=(DEG_TICKS, string.(DEG_TICKS))) :
        Axis(fig[2, 1]; style..., xlabel=XLABEL_DEG, xticks=0:15:60)
  ax2 = Axis(fig[2, 2]; style..., xlabel=XLABEL_CLUST, xticks=0:0.25:1)

  ytop = [0.0, 0.0]                      # highest curve of each panel
  for (k, s) in enumerate(STRUCTURES)
    dd, hd = kde(data[s].deg, deg_grid; hmin=DEG_BW_MIN)
    DEG_LOGSCALE && (dd = dd .* deg_grid)  # density of log d_i
    dc, hc = kde(data[s].C, clust_grid; hmin=CLUST_BW_MIN)
    @printf("%-6s bandwidths: degree %.2f  clustering %.4f\n", s, hd, hc)
    draw_density!(ax1, deg_grid, dd, COLORS[k])
    draw_density!(ax2, clust_grid, dc, COLORS[k])
    ytop .= max.(ytop, [maximum(dd), maximum(dc)])
  end
  for (ax, yt) in zip((ax1, ax2), ytop)
    hideydecorations!(ax)
    ylims!(ax, -Y_PAD * yt, 1.05 * yt)
  end
  DEG_LOGSCALE ? xlims!(ax1, DEG_XLIMS...) : xlims!(ax1, 0, 65)
  xlims!(ax2, 0, 1)

  elems = [PolyElement(color=(COLORS[k], FILL_ALPHA), strokecolor=COLORS[k],
    strokewidth=LINE_W) for k in eachindex(STRUCTURES)]
  Legend(fig[1, 1:2], elems, [STRUCTURE_TITLES[s] for s in STRUCTURES];
    orientation=:horizontal, framevisible=false, tellwidth=false, tellheight=true,
    padding=(0, 0, 0, 0), patchsize=(10, 7))
  rowgap!(fig.layout, 1, 4)
  colgap!(fig.layout, 1, 14)

  mkpath(dirname(outfile))
  save(outfile, fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", outfile)
  return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
  fig_truths()
end
