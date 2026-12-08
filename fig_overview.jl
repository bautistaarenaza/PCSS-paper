# =====================================================================
# fig_overview.jl — precision (left) and recall (right) of every estimator
# against n/p, for one model, mean degree ⟨d⟩ and magnitude r*.
#
# PCSS edges are the pairs with |r_ij| > r_c(η̂), with
#     r_c(η) = (1/γ)[log γ̃ + log((1 − η)/η)],   γ̃ = γ/(1 − e^{−γ}),
# at the stored η̂ and γ of each estimate.  Other edges are the nonzero r_ij.
# With BAND = :quartiles (default), points are medians over the ground truths,
# and SHOW_BANDS adds bands from the 0.25- to the 0.75-quantile.  With
# BAND = :se, points are means, and SHOW_BANDS adds ± one standard error of the
# mean.  Precision leaves out the estimates with no edge, and both leave out
# failed fits.  A precision point computed from fewer than PREC_MIN_GT ground
# truths (those whose estimate has at least one edge) is drawn hollow.  The
# printed lines give, after each precision, the number of ground truths it
# was computed from.
#
# Usage:
#   julia fig_overview.jl                    # the main-text figure (Erdős–Rényi, ⟨d⟩ = 17.5, r* = 0.1053)
#   include("fig_overview.jl"); fig_overview(structure="torus", degree=2.0, signal=0.2253)
# The six overview figures of the paper are produced by `julia make_figures.jl overview`.
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using HDF5, Printf, Statistics, CairoMakie, LaTeXStrings

# ---- configuration ---------------------------------------------------
const TRUTHS_DIR = joinpath(@__DIR__, "benchmarks", "truths")
const EST_DIR = joinpath(@__DIR__, "benchmarks", "estimations")
const OUT_DIR = joinpath(@__DIR__, "figs")
const OUT_STEM = "overview"        # figs/overview_<structure>_d<degree>_r<r*>.pdf

const P = 256
const STRUCTURE = "er"
const DEGREE = 17.5                # mean degree ⟨d⟩ (nearest stored value is used)
const SIGNAL = 0.1053              # magnitude r* (nearest stored value is used)
const N_RANGE = 2 .^ (5, 12)        # smallest and largest n shown

# estimation file PREFIX => legend label
const METHODS = [
  "PCSS_q05_n4" => L"PCSS ($\gamma_q$)",
  "PCSS_eBIC_n4" => "PCSS (EBIC)",
  "NR_OR_a05_unit" => "NR (MB)",
  "NR_OR_eBIC" => "NR (EBIC)",
  "GLASSO_eBIC" => "GLASSO",
  "PCGLASSO_EBIC" => "PCGLASSO",
  "MCP_EBIC_lla" => "MCP",
  "SCAD_EBIC_lla" => "SCAD",
  "SPACE_EBIC" => "SPACE",
]
const COLORS = [Makie.wong_colors()[[1, 5, 2, 6]]..., :olive, Makie.wong_colors()[[7, 3, 4]]..., :gray35]
const MARKERS = [:circle, :diamond, :rect, :star4, :hexagon, :ltriangle, :utriangle, :dtriangle, :xcross]
const LEGEND_BANKS = 3             # rows of the legend (9 entries -> 3 columns)

const PREC_LIMS = (0.70, 1.01)     # y-range of the precision panel
const BAND = :quartiles            # :quartiles (median, 0.25–0.75) | :se (mean ± SE)
const SHOW_BANDS = false           # draw the bands of BAND
const PCSS_RC_RULE = true          # PCSS edges: |r_ij| > r_c(η̂) (false: r_ij ≠ 0)
const PREC_MIN_GT = 8              # fewer ground truths behind a precision point: hollow (0: never)
const HOLLOW_STROKE = 0.7          # outline width of hollow markers (pt)

# styling (as in fig_pr_main.jl)
const FIG_SIZE = (504, 220)        # in pt (7 in wide)
const FONTSIZE = 10
const LINE_ALPHA = 0.3             # opacity of the lines joining the points
const MARKERSIZE = 6               # marker size
const BAND_ALPHA = 0.12            # opacity of the bands
const FRAME_W = 0.6                # axis frame line width (pt)
const TICK_W = 0.6                 # tick line width (pt)
const TICK_LEN = 2.5               # tick length (pt)
const GRID_COLOR = (:black, 0.06)  # grid color and opacity
const GRID_W = 0.4                 # grid line width (pt)

# Julia writes attributes as scalars, R's hdf5r as length-1 vectors
scalar(x) = x
scalar(x::AbstractArray) = length(x) == 1 ? first(x) :
                           error("expected a scalar attribute, got $(length(x)) values")
att_f64(a, k) = Float64(scalar(read(a[k])))
att_int(a, k) = Int(scalar(read(a[k])))
att_str(a, k) = String(scalar(read(a[k])))

nearest(vals, target) = vals[argmin(abs.(vals .- target))]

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
    (tp + fn) > 0 && push!(recs, tp / (tp + fn))
  end
  return precs, recs
end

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

# --- loading -----------------------------------------------------------
# rows (n, prec, prec_lo, prec_hi, rec, rec_lo, rec_hi) of one estimator at the
# stored mean degree and r* nearest the targets, sorted by n
function load_curve(prefix, p, s; degree, signal, n_range, est_dir=EST_DIR, truths_dir=TRUTHS_DIR)
  efile = joinpath(est_dir, "$(prefix)_p$(p)_$(s).h5")
  tfile = joinpath(truths_dir, "p_$(p)_$(s).h5")
  isfile(efile) || error("estimation file not found: $efile")
  isfile(tfile) || error("truths bank not found: $tfile")
  rows = NamedTuple[]
  used = (degree=NaN, signal=NaN)
  h5open(efile, "r") do fid
    groups = [(g=g, a=HDF5.attributes(fid[g])) for g in keys(fid)]
    isempty(groups) && error("no fitted groups in $efile")
    degs = unique(att_f64(gr.a, "degree") for gr in groups)
    deg = nearest(degs, degree)
    groups = filter(gr -> att_f64(gr.a, "degree") == deg, groups)
    sigs = unique(att_f64(gr.a, "signal") for gr in groups)
    sig = nearest(sigs, signal)
    abs(sig - signal) / signal > 0.02 &&
      @warn @sprintf("%s: r* = %.4f requested, nearest stored is %.4f", prefix, signal, sig)
    used = (degree=deg, signal=sig)
    h5open(tfile, "r") do tin
      for gr in groups
        att_f64(gr.a, "signal") == sig || continue
        n = att_int(gr.a, "n")
        n_range[1] ≤ n ≤ n_range[2] || continue
        tg = att_str(gr.a, "truth_group")
        haskey(tin, tg) || (@warn "truth group missing, point skipped" prefix tg; continue)
        utriRs = Float64.(read(tin[tg]["utriRs"]))
        R = read(fid[gr.g]["R"])
        if PCSS_RC_RULE && haskey(fid[gr.g], "eta") && haskey(fid[gr.g], "gamma")
          R = apply_rc_rule(R, vec(read(fid[gr.g]["eta"])), vec(read(fid[gr.g]["gamma"])))
        end
        precs, recs = pr_replicates(R, utriRs, att_int(gr.a, "M"))
        pc, pl, ph = summarize(precs)
        rc, rl, rh = summarize(recs)
        push!(rows, (n=n, prec=pc, prec_lo=pl, prec_hi=ph, prec_n=length(precs),
          rec=rc, rec_lo=rl, rec_hi=rh))
      end
    end
  end
  return sort(rows, by=r -> r.n), used
end

# --- plotting helpers --------------------------------------------------
# ticks at the stored n/p, labelled 2^k
ratio_label(x) = latexstring("2^{$(round(Int, log2(x)))}")
ratio_ticks(xs) = (xs, ratio_label.(xs))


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

# NaN values leave gaps; the points where `hollow` is true are drawn hollow
function draw_curve!(ax, x, y, lo, hi, color, marker; hollow=falses(length(x)))
  if SHOW_BANDS
    ok = isfinite.(y)
    any(ok) && band!(ax, x[ok], lo[ok], hi[ok]; color=(color, BAND_ALPHA))
  end
  lines!(ax, x, y; color=(color, LINE_ALPHA), linewidth=1.2)
  scatter_hollow!(ax, x, y, hollow, color, marker, MARKERSIZE)
  return nothing
end

# --- main --------------------------------------------------------------
# 17.5 -> "17p5", 0.1053 -> "0p1053"
fname_num(x) = replace(string(isinteger(x) ? Int(x) : x), "." => "p")

function fig_overview(; structure=STRUCTURE, degree=DEGREE, signal=SIGNAL, n_range=N_RANGE,
  methods=METHODS, outfile=nothing, est_dir=EST_DIR, truths_dir=TRUTHS_DIR)
  # ---- data ----
  curves = Dict{String,Any}()
  used = nothing
  for (pref, _) in methods
    rows, u = load_curve(pref, P, structure; degree=degree, signal=signal, n_range=n_range,
      est_dir=est_dir, truths_dir=truths_dir)
    curves[pref] = rows
    used === nothing && (used = u)
    (u.degree == used.degree && u.signal == used.signal) ||
      @warn "methods disagree on the stored condition" pref u used
    @printf("%-16s ⟨d⟩ %.2f  r* %.4f  n:", pref, u.degree, u.signal)
    for r in rows
      @printf("  %d (P %s, R %.2f)", r.n,
        isnan(r.prec) ? " -  " : @sprintf("%.2f/%d", r.prec, r.prec_n), r.rec)
    end
    println()
  end
  outfile === nothing && (outfile = joinpath(OUT_DIR,
    "$(OUT_STEM)_$(structure)_d$(fname_num(round(used.degree; digits=2)))_r$(fname_num(round(used.signal; digits=4))).pdf"))
  xs = sort(unique(r.n / P for rows in values(curves) for r in rows))

  # ---- figure ----
  set_theme!(theme_latexfonts(); fontsize=FONTSIZE)
  fig = Figure(size=FIG_SIZE, figure_padding=(4, 10, 4, 4))
  style = (spinewidth=FRAME_W, xtickwidth=TICK_W, ytickwidth=TICK_W,
    xticksize=TICK_LEN, yticksize=TICK_LEN,
    xgridvisible=true, ygridvisible=true, xgridcolor=GRID_COLOR, ygridcolor=GRID_COLOR,
    xgridwidth=GRID_W, ygridwidth=GRID_W,
    xscale=log2, xticks=ratio_ticks(xs), xlabel=L"n/p")
  axp = Axis(fig[2, 1]; style..., ylabel="Precision")
  axr = Axis(fig[2, 2]; style..., ylabel="Recall", yticks=0:0.25:1)

  for (k, (pref, _)) in enumerate(methods)
    rows = curves[pref]
    isempty(rows) && continue
    x = Float64[r.n / P for r in rows]
    draw_curve!(axp, x, [r.prec for r in rows], [r.prec_lo for r in rows],
      [r.prec_hi for r in rows], COLORS[k], MARKERS[k]; hollow=few(rows))
    draw_curve!(axr, x, [r.rec for r in rows], [r.rec_lo for r in rows],
      [r.rec_hi for r in rows], COLORS[k], MARKERS[k])
    low = filter(v -> isfinite(v) && v < PREC_LIMS[1], [r.prec for r in rows])
    isempty(low) || @warn "precision below the panel range, clipped" pref minimum(low)
  end
  xl = (minimum(xs) / 1.25, maximum(xs) * 1.25)
  for ax in (axp, axr)
    xlims!(ax, xl...)
  end
  ylims!(axp, PREC_LIMS...)
  ylims!(axr, -0.03, 1.03)

  elems = [[LineElement(color=(COLORS[k], LINE_ALPHA), linewidth=1.2),
    MarkerElement(color=COLORS[k], marker=MARKERS[k], markersize=MARKERSIZE)]
           for k in eachindex(methods)]
  Legend(fig[1, 1:2], elems, last.(methods); orientation=:horizontal, nbanks=LEGEND_BANKS,
    framevisible=false, tellwidth=false, tellheight=true, padding=(0, 0, 0, 0),
    colgap=10, rowgap=0)
  colgap!(fig.layout, 1, 14)
  rowgap!(fig.layout, 1, 4)

  mkpath(dirname(outfile))
  save(outfile, fig; pt_per_unit=1)
  set_theme!()
  println("wrote ", outfile)
  return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
  fig_overview()
end
