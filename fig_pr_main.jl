# =====================================================================
# fig_pr_main.jl — precision and recall of PCSS and NR, one figure per mean
# degree (ANCHORS).
#
# Columns are the three models.  Each cell has a recall panel above a precision
# panel.  The top row varies n/p at a fixed r*, and the bottom row varies r* at
# a fixed n, so in each column the two rows share one condition (the anchor).
#
# r* = (k/5) r_max differs between models, so the anchor fixes the rank k
# (`signal_rank`).  The magnitudes of a column are those stored for the first
# estimator of METHODS, and other magnitudes are ignored.
#
# PCSS edges are the pairs with |r_ij| > r_c(η̂), with
#     r_c(η) = (1/γ)[log γ̃ + log((1 − η)/η)],   γ̃ = γ/(1 − e^{−γ}),
# at the stored η̂ and γ of each estimate.  Other edges are the nonzero r_ij.
# With BAND = :quartiles (default), points are medians over the ground truths
# and bands go from the 0.25- to the 0.75-quantile.  With BAND = :se, points are
# means and bands ± one standard error of the mean.  Precision leaves out the
# estimates with no edge, and both leave out failed fits.  A precision point
# computed from fewer than PREC_MIN_GT ground truths (those whose estimate has
# at least one edge) is drawn hollow.  The printed lines give, after each
# precision, the number of ground truths it was computed from.
#
# Usage:
#   julia fig_pr_main.jl                    # every anchor in CONFIGS
#   julia fig_pr_main.jl d17p5              # one anchor
#   include("fig_pr_main.jl"); fig_pr_main(config=:d2)
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using HDF5, Printf, Statistics, CairoMakie, LaTeXStrings

# ---- configuration ---------------------------------------------------
const TRUTHS_DIR = joinpath(@__DIR__, "benchmarks", "truths")
const EST_DIR = joinpath(@__DIR__, "benchmarks", "estimations")
const OUT_DIR = joinpath(@__DIR__, "figs")
const OUT_STEM = "pr_main"         # figs/pr_main_d<degree>.pdf

const P = 256
const STRUCTURES = ["er", "torus", "pa"]
const STRUCTURE_TITLES = Dict("er" => "Erdős–Rényi", "torus" => "Torus",
  "pa" => "Preferential attachment")

# estimation file PREFIX => legend label.  The first sets the magnitudes r*.
const METHODS = [
  "PCSS_q05_n4" => L"PCSS ($\gamma_q$)",
  "PCSS_eBIC_n4" => "PCSS (EBIC)",
  "NR_OR_a05_unit" => "NR (MB)",
  "MCP_EBIC_lla" => "MCP",
]
# same colours and markers as in fig_overview.jl
const COLORS = Makie.wong_colors()[[1, 5, 2, 3]]
const MARKERS = [:circle, :diamond, :rect, :utriangle]
# drawing order: the two PCSS variants last, so their curves lie on top
# (the legend keeps the order of METHODS)
const DRAW_ORDER = [3:length(METHODS); 1:2]

# signal_rank = k of r* = (k/5) r_max, n_anchor = n of the r* row, and
# n_min, n_max bound the n row
const ANCHORS = Dict(
  :d2 => (degree=2.0, signal_rank=3, n_anchor=1024, n_min=32, n_max=4096),
  :d17p5 => (degree=17.5, signal_rank=4, n_anchor=2048, n_min=32, n_max=4096),
)
const CONFIGS = [:d2, :d17p5]      # figures drawn when no anchor is named
const SHOW_ANCHOR = true           # dotted vertical line at the anchor value
const PCSS_RC_RULE = true          # PCSS edges: |r_ij| > r_c(η̂) (false: r_ij ≠ 0)
const BAND = :quartiles            # :quartiles (median, 0.25–0.75) | :se (mean ± SE)
const PREC_MIN_GT = 8              # fewer ground truths behind a precision point: hollow (0: never)
const HOLLOW_STROKE = 0.7          # outline width of hollow markers (pt)

const XLABEL_N = L"n/p"
const XLABEL_R = L"r^*"
# :stretched plots precision on the scale −log10(1 − precision), with values
# above PREC_TOP drawn at PREC_TOP.  :linear is the ordinary axis.
const PREC_MODE = :stretched       # :stretched | :linear
const PREC_FLOOR = 0.1
const PREC_TOP = 0.999             # :stretched only
const PREC_TICKS_STRETCHED = [0.4, 0.9, 0.99, 0.999]
const PREC_TICKS_LINEAR = [0.5, 0.75, 1.0]
const PANEL_RATIO = (3, 2)         # heights of the recall and precision panels

# styling
const FIG_SIZE = (504, 400)        # in pt (7 in wide)
const FONTSIZE = 10
const LINE_ALPHA = 0.3             # opacity of the lines joining the points
const MARKERSIZE = 6               # marker size (precision panels use MARKERSIZE - 1)
const BAND_ALPHA = 0.10            # opacity of the bands
const FRAME_W = 0.6                # axis frame line width (pt)
const TICK_W = 0.6                 # tick line width (pt)
const TICK_LEN = 2.5               # tick length (pt)
const GRID_COLOR = (:black, 0.06)  # grid: color and opacity
const GRID_W = 0.4                 # grid line width (pt)

# Julia writes attributes as scalars, R's hdf5r as length-1 vectors
scalar(x) = x
scalar(x::AbstractArray) = length(x) == 1 ? first(x) :
                           error("expected a scalar attribute, got $(length(x)) values")
att_f64(a, k) = Float64(scalar(read(a[k])))
att_int(a, k) = Int(scalar(read(a[k])))
att_str(a, k) = String(scalar(read(a[k])))

# --- PCSS edge rule -----------------------------------------------------
# r_c(η), or Inf (no edge) when η = 0 or γ = Inf (diagonal estimate selected by EBIC)
function r_crit(η::Real, γ::Real)
  (isfinite(γ) && γ > 0 && η > 0) || return Inf
  η ≥ 1 && return -Inf
  γ̃ = γ / -expm1(-γ)
  return (log(γ̃) + log((1 - η) / η)) / γ
end

# zero the entries with |r_ij| ≤ r_c(η̂) in each column, except failed (NaN) ones
function apply_rc_rule(R::AbstractMatrix{<:Real}, η::AbstractVector, γ::AbstractVector)
  Rt = Float64.(R)
  @inbounds for m in axes(Rt, 2)
    any(isnan, view(Rt, :, m)) && continue
    rc = r_crit(η[m], γ[m])
    isnan(rc) && continue
    for k in axes(Rt, 1)
      abs(Rt[k, m]) ≤ rc && (Rt[k, m] = 0.0)
    end
  end
  return Rt
end

# --- precision and recall of each estimate -------------------------------
function pr_replicates(Rstore::AbstractMatrix{<:Real}, utriRs::AbstractMatrix{<:Real}, M::Int)
  Mt = min(M, size(Rstore, 2), size(utriRs, 2))
  precs = Float64[]
  recs = Float64[]
  @inbounds for m in 1:Mt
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
    (tp + fp) > 0 && push!(precs, tp / (tp + fp))
    push!(recs, (tp + fn) > 0 ? tp / (tp + fn) : 0.0)
  end
  return precs, recs
end

# (centre, lower, upper) of the band: median and quartiles, or mean ± SE
function summarize(v)
  isempty(v) && return (NaN, NaN, NaN)
  if BAND === :quartiles
    q1, q2, q3 = quantile(v, [0.25, 0.5, 0.75])
    return (q2, q1, q3)
  elseif BAND === :se
    m = mean(v)
    se = length(v) > 1 ? std(v) / sqrt(length(v)) : 0.0
    return (m, m - se, m + se)
  else
    error("BAND must be :quartiles or :se, got $(repr(BAND))")
  end
end

nearest(vals, target) = vals[argmin(abs.(vals .- target))]

# --- loading -----------------------------------------------------------
# rows (signal, n, prec, prec_lo, prec_hi, rec, rec_lo, rec_hi) of one estimator
# and model at the mean degree nearest `degree`, or nothing without an
# estimation file
function load_method(prefix, p, s; degree, est_dir=EST_DIR, truths_dir=TRUTHS_DIR)
  efile = joinpath(est_dir, "$(prefix)_p$(p)_$(s).h5")
  tfile = joinpath(truths_dir, "p_$(p)_$(s).h5")
  if !isfile(efile)
    @warn "estimation file not found, method left out of this column" file = efile
    return nothing
  end
  isfile(tfile) || error("truths bank not found: $tfile")

  rows = NamedTuple[]
  deg_used = NaN
  h5open(efile, "r") do fid
    groups = [(g=g, degree=att_f64(HDF5.attributes(fid[g]), "degree")) for g in keys(fid)]
    isempty(groups) && error("no fitted groups in $efile")
    deg_used = nearest(unique(getfield.(groups, :degree)), degree)

    h5open(tfile, "r") do tin
      truthcache = Dict{String,Matrix{Float64}}()
      for gr in groups
        gr.degree == deg_used || continue
        a = HDF5.attributes(fid[gr.g])
        tg = att_str(a, "truth_group")
        if !haskey(tin, tg)
          @warn "truth group missing, condition skipped" file = tfile truth_group = tg
          continue
        end
        utriRs = get!(() -> Float64.(read(tin[tg]["utriRs"])), truthcache, tg)
        R = read(fid[gr.g]["R"])
        if PCSS_RC_RULE && haskey(fid[gr.g], "eta") && haskey(fid[gr.g], "gamma")
          R = apply_rc_rule(R, vec(read(fid[gr.g]["eta"])), vec(read(fid[gr.g]["gamma"])))
        end
        precs, recs = pr_replicates(R, utriRs, att_int(a, "M"))
        pc, pl, ph = summarize(precs)
        rc, rl, rh = summarize(recs)
        push!(rows, (signal=att_f64(a, "signal"), n=att_int(a, "n"),
          prec=pc, prec_lo=pl, prec_hi=ph, prec_n=length(precs), rec=rc, rec_lo=rl, rec_hi=rh))
      end
    end
  end
  abs(deg_used - degree) > 1e-6 &&
    @warn @sprintf("%s, %s: ⟨d⟩ = %.2f requested, nearest stored is %.2f", prefix, s, degree, deg_used)
  return rows
end

on_ladder(x, ladder) = any(l -> isapprox(x, l; rtol=1e-9), ladder)

# the n row and the r* row of one estimator and model
function slices(rows, ladder, sig, n_anchor, n_min, n_max)
  rows = filter(r -> on_ladder(r.signal, ladder), rows)
  slice_n = sort(filter(r -> isapprox(r.signal, sig; rtol=1e-9) && n_min ≤ r.n ≤ n_max, rows), by=r -> r.n)
  slice_r = sort(filter(r -> r.n == n_anchor, rows), by=r -> r.signal)
  isempty(slice_r) && @warn "n = $n_anchor not stored for this method and model"
  return (n=slice_n, r=slice_r)
end

# --- plotting helpers --------------------------------------------------
const STRETCH = Makie.ReversibleScale(p -> -log10(max(1 - p, 1e-12)), y -> 1 - exp10(-y);
  limits=(PREC_FLOOR, PREC_TOP), name=:stretch)

plot_prec(v) = (PREC_MODE === :stretched && isfinite(v)) ? min(v, PREC_TOP) : v

function prec_axis_attrs()
  if PREC_MODE === :stretched
    # lo = 1 - (1 - PREC_FLOOR) * 1.15
    lo = PREC_FLOOR
    hi = 1 - (1 - PREC_TOP) / 1.6
    return (yscale=STRETCH, yticks=(PREC_TICKS_STRETCHED, string.(PREC_TICKS_STRETCHED)),
      ylims=(lo, hi))
  elseif PREC_MODE === :linear
    return (yticks=(PREC_TICKS_LINEAR, string.(PREC_TICKS_LINEAR)),
      ylims=(PREC_FLOOR - 0.02, 1.01))
  else
    error("PREC_MODE must be :stretched or :linear, got $(repr(PREC_MODE))")
  end
end

pow2_ticks(xs) = (xs, [latexstring("2^{$(round(Int, log2(x)))}") for x in xs])

# index ranges of the runs of consecutive true entries of `ok`
function true_runs(ok::AbstractVector{Bool})
  runs = UnitRange{Int}[]
  i = 1
  while i ≤ length(ok)
    if ok[i]
      j = i
      while j < length(ok) && ok[j+1]
        j += 1
      end
      push!(runs, i:j)
      i = j + 1
    else
      i += 1
    end
  end
  return runs
end

# band from lo to hi, interrupted wherever lo or hi is missing.  A run of a
# single point, which a band cannot show, is drawn as a vertical bar.
function gapped_band!(ax, x, lo, hi, color)
  ok = isfinite.(lo) .& isfinite.(hi)
  for run in true_runs(ok)
    if length(run) ≥ 2
      band!(ax, x[run], lo[run], hi[run]; color=(color, BAND_ALPHA))
    else
      i = first(run)
      lo[i] < hi[i] && linesegments!(ax, [x[i], x[i]], [lo[i], hi[i]];
        color=(color, 2 * BAND_ALPHA), linewidth=3)
    end
  end
  return nothing
end

# scatter with filled markers, and hollow ones where `hollow` is true
function scatter_hollow!(ax, x, y, hollow, color, marker, markersize)
  full = .!hollow
  any(full) && scatter!(ax, x[full], y[full]; color=color, marker=marker, markersize=markersize)
  any(hollow) && scatter!(ax, x[hollow], y[hollow]; color=:white, strokecolor=color,
    strokewidth=HOLLOW_STROKE, marker=marker, markersize=markersize)
  return nothing
end

# precision points computed from fewer than PREC_MIN_GT ground truths
few(rows) = Bool[r.prec_n < PREC_MIN_GT for r in rows]

function draw_method!(axr, axp, x, d, color, marker, label)
  rec = [r.rec for r in d]
  prec = [r.prec for r in d]
  gapped_band!(axr, x, [r.rec_lo for r in d], [r.rec_hi for r in d], color)
  lines!(axr, x, rec; color=(color, LINE_ALPHA), linewidth=1.2)
  scatter!(axr, x, rec; color=color, marker=marker, markersize=MARKERSIZE)
  gapped_band!(axp, x, plot_prec.([r.prec_lo for r in d]), plot_prec.([r.prec_hi for r in d]), color)
  lines!(axp, x, plot_prec.(prec); color=(color, LINE_ALPHA), linewidth=1.0)
  scatter_hollow!(axp, x, plot_prec.(prec), few(d), color, marker, MARKERSIZE - 1)
  low = filter(v -> isfinite(v) && v < PREC_FLOOR, prec)
  isempty(low) || @info "precision below the panel floor, off the panel" label minimum(low)
  return nothing
end

# --- main --------------------------------------------------------------
# 17.5 -> "17p5", 2.0 -> "2"
fname_num(x) = replace(string(isinteger(x) ? Int(x) : x), "." => "p")
default_outfile(a) = joinpath(OUT_DIR, "$(OUT_STEM)_d$(fname_num(a.degree)).pdf")

function fig_pr_main(; config=nothing, outfile=nothing, est_dir=EST_DIR, truths_dir=TRUTHS_DIR)
  if config === nothing
    for c in CONFIGS
      fig_pr_main(; config=c, est_dir=est_dir, truths_dir=truths_dir)
    end
    return nothing
  end
  config = Symbol(config)
  haskey(ANCHORS, config) ||
    error("unknown anchor $(repr(config)); available: $(join(sort(collect(keys(ANCHORS))), ", "))")
  anc = ANCHORS[config]
  outfile === nothing && (outfile = default_outfile(anc))

  # ---- data ----
  data = Dict{String,Any}()                  # structure => prefix => rows (or nothing)
  sigs = Dict{String,Float64}()              # structure => r* of the anchor
  ladders = Dict{String,Vector{Float64}}()   # structure => stored r*
  for s in STRUCTURES
    data[s] = Dict{String,Any}()
    loaded = [pref => load_method(pref, P, s; degree=anc.degree, est_dir=est_dir,
      truths_dir=truths_dir) for (pref, _) in METHODS]
    refrows = last(first(loaded))
    refrows === nothing && error("reference method $(first(METHODS)[1]) has no estimations for $s")
    ladder = sort(unique(getfield.(refrows, :signal)))
    1 ≤ anc.signal_rank ≤ length(ladder) ||
      error("signal_rank $(anc.signal_rank) out of range for $s (ladder of $(length(ladder)))")
    sig = ladder[anc.signal_rank]
    ladders[s] = ladder
    sigs[s] = sig
    for (pref, rows) in loaded
      if rows === nothing
        data[s][pref] = nothing
        continue
      end
      sl = slices(rows, ladder, sig, anc.n_anchor, anc.n_min, anc.n_max)
      data[s][pref] = sl
      @printf("%-6s %-16s ⟨d⟩ %.2f  r* %.4f  n-row:", s, pref, anc.degree, sig)
      for r in sl.n
        @printf("  %d (P %s, R %.2f)", r.n,
          isnan(r.prec) ? " -  " : @sprintf("%.2f/%d", r.prec, r.prec_n), r.rec)
      end
      println()
    end
  end
  ns = Int[]
  for s in STRUCTURES, (_, sl) in data[s]
    sl === nothing || append!(ns, (r.n for r in sl.n))
  end
  ns = sort(unique(ns))
  xs_n = ns ./ P

  # ---- figure ----
  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  rowspecs = [(:n, XLABEL_N), (:r, XLABEL_R)]
  style = (spinewidth=FRAME_W,
    xtickwidth=TICK_W, ytickwidth=TICK_W, xticksize=TICK_LEN, yticksize=TICK_LEN,
    xgridvisible=true, ygridvisible=true, xgridcolor=GRID_COLOR,
    ygridcolor=GRID_COLOR, xgridwidth=GRID_W, ygridwidth=GRID_W)

  for (ri, (var, xlab)) in enumerate(rowspecs), (ci, s) in enumerate(STRUCTURES)
    g = fig[ri+1, ci] = GridLayout()          # fig row 1 holds the legend
    common = var == :n ?
             (xscale=log2, xticks=pow2_ticks(xs_n),
      limits=((minimum(xs_n) / 1.3, maximum(xs_n) * 1.3), nothing)) :
             (limits=((0.0, maximum(ladders[s]) * 1.08), nothing),)
    axr = Axis(g[1, 1]; style..., common...,
      title=ri == 1 ? STRUCTURE_TITLES[s] : "",
      titlefont=:regular, titlesize=FONTSIZE + 1, yticks=0:0.25:1)
    pa = prec_axis_attrs()
    axp = Axis(g[2, 1]; style..., common..., xlabel=xlab, yscale=get(pa, :yscale, identity),
      yticks=pa.yticks)
    ylims!(axr, -0.03, 1.03)
    ylims!(axp, pa.ylims...)
    rowsize!(g, 1, Auto(PANEL_RATIO[1]))
    rowsize!(g, 2, Auto(PANEL_RATIO[2]))
    rowgap!(g, 4)
    linkxaxes!(axr, axp)
    hidexdecorations!(axr; ticks=false, minorticks=false, grid=false)
    if ci == 1
      axr.ylabel = "Recall"
      axp.ylabel = "Precision"
    else
      hideydecorations!(axr; ticks=false, minorticks=false, grid=false)
      hideydecorations!(axp; ticks=false, minorticks=false, grid=false)
    end

    if SHOW_ANCHOR
      xa = var == :n ? anc.n_anchor / P : sigs[s]
      for ax in (axr, axp)
        vlines!(ax, [xa]; color=:gray60, linestyle=:dot, linewidth=0.6)
      end
    end
    for k in DRAW_ORDER
      pref, lab = METHODS[k]
      sl = data[s][pref]
      sl === nothing && continue
      d = getfield(sl, var)
      isempty(d) && continue
      x = var == :n ? Float64[r.n / P for r in d] : [r.signal for r in d]
      draw_method!(axr, axp, x, d, COLORS[k], MARKERS[k], lab)
    end
  end

  elems = [[LineElement(color=(COLORS[k], LINE_ALPHA), linewidth=1.2),
    MarkerElement(color=COLORS[k], marker=MARKERS[k], markersize=MARKERSIZE)]
           for k in eachindex(METHODS)]
  Legend(fig[1, 1:length(STRUCTURES)], elems, last.(METHODS); orientation=:horizontal,
    framevisible=false, tellwidth=false, tellheight=true, padding=(0, 0, 0, 0))
  colgap!(fig.layout, 10)
  rowgap!(fig.layout, 1, 2)
  rowgap!(fig.layout, 2, 12)

  mkpath(dirname(outfile))
  save(outfile, fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", outfile)
  return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
  isempty(ARGS) ? fig_pr_main() : fig_pr_main(config=ARGS[1])
end
