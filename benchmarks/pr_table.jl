# =====================================================================
# pr_table.jl — precision and recall of every estimator in METHODS, for the
# ground truths with p = P, each mean degree in DEGREES, each model in
# STRUCTURES and each sample size in NS.
#
# The magnitudes r* of a model and mean degree are those stored for the first
# estimator of METHODS, as in fig_pr_main.jl, and are indexed by their rank k
# in r* = (k/5) r_max.  Groups of other estimators with other magnitudes (for
# instance from an older bank of ground truths) are ignored.
#
# PCSS edges are the pairs with |r_ij| > r_c(η̂), with
#     r_c(η) = (1/γ)[log γ̃ + log((1 − η)/η)],   γ̃ = γ/(1 − e^{−γ}),
# at the stored η̂ and γ of each estimate.  The edges of the other estimators
# are the nonzero r_ij.  Precision and recall are averaged over the ground
# truths.  Precision leaves out the estimates with no edge, and both leave out
# failed fits.
#
# Prints one block per (model, mean degree, n), with one row per estimator and
# one column per magnitude, and writes the same numbers, with standard errors,
# the quartiles used by the figures (median, 0.25- and 0.75-quantile) and
# replicate counts, to OUT_CSV.
#
# Usage:
#   julia pr_table.jl
# =====================================================================

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using HDF5, Printf, Statistics

# ---- configuration ---------------------------------------------------
const TRUTHS_DIR = joinpath(@__DIR__, "truths")
const EST_DIR = joinpath(@__DIR__, "estimations")
const OUT_CSV = joinpath(@__DIR__, "pr_table.csv")

const P = 256
const DEGREES = [2.0, 17.5]
const STRUCTURES = ["er", "torus", "pa"]
const NS = 2 .^ (5:12)
const STRUCTURE_TITLES = Dict("er" => "Erdős–Rényi", "torus" => "Torus",
  "pa" => "Preferential attachment")

# estimation file PREFIX => label.  The first sets the magnitudes r*.
# PCSS (d̄ = 2) is used only for the comparison of d̄ = 1 and d̄ = 2 in the γ_q
# appendix, and is not shown in the figures.
const METHODS = [
  "PCSS_q05_n4" => "PCSS (γ_q)",
  "PCSS_eBIC_n4" => "PCSS (EBIC)",
  "NR_OR_a05_unit" => "NR (MB)",
  "NR_OR_eBIC" => "NR (EBIC)",
  "GLASSO_eBIC" => "GLASSO",
  "PCGLASSO_EBIC" => "PCGLASSO",
  "MCP_EBIC_lla" => "MCP",
  "SCAD_EBIC_lla" => "SCAD",
  "SPACE_EBIC" => "SPACE",
  "PCSS_q05_n4_d2" => "PCSS (d̄ = 2)",
]
const PCSS_RC_RULE = true          # PCSS edges: |r_ij| > r_c(η̂) (false: r_ij ≠ 0)
const DEGREE_ATOL = 1e-6           # stored ⟨d⟩ matched to DEGREES within this
const SIGNAL_RTOL = 1e-9           # stored r* matched to the reference ladder within this

# Julia writes attributes as scalars, R's hdf5r as length-1 vectors
scalar(x) = x
scalar(x::AbstractArray) = length(x) == 1 ? first(x) :
                           error("expected a scalar attribute, got $(length(x)) values")
att_f64(a, k) = Float64(scalar(read(a[k])))
att_int(a, k) = Int(scalar(read(a[k])))
att_str(a, k) = String(scalar(read(a[k])))

# ---- PCSS edge rule ----------------------------------------------------
# r_c(η), or Inf (no edge) when η = 0 or γ = Inf (diagonal estimate selected by EBIC)
function r_crit(η::Real, γ::Real)
  (isfinite(γ) && γ > 0 && η > 0) || return Inf
  η ≥ 1 && return -Inf
  γ̃ = γ / -expm1(-γ)
  return (log(γ̃) + log((1 - η) / η)) / γ
end

# ---- scoring -----------------------------------------------------------
# Precision and recall of each replicate.  rc[m] is the r_c of replicate m
# (-Inf for estimators without the PCSS edge rule).
function score_group(R::AbstractMatrix, utriRs::AbstractMatrix, rc::AbstractVector, M::Int)
  Mt = min(M, size(R, 2), size(utriRs, 2))
  precs = Float64[]
  recs = Float64[]
  nfail = 0
  nempty = 0
  @inbounds for m in 1:Mt
    if any(isnan, view(R, :, m))
      nfail += 1
      continue
    end
    c = isnan(rc[m]) ? -Inf : rc[m]
    tp = 0
    fp = 0
    fn = 0
    for k in axes(R, 1)
      r = R[k, m]
      e = r != 0 && abs(r) > c
      t = utriRs[k, m] != 0
      tp += e && t
      fp += e && !t
      fn += !e && t
    end
    (tp + fp) > 0 ? push!(precs, tp / (tp + fp)) : (nempty += 1)
    push!(recs, (tp + fn) > 0 ? tp / (tp + fn) : 0.0)
  end
  return (precs=precs, recs=recs, nfail=nfail, nempty=nempty)
end

mean_se(v) = isempty(v) ? (NaN, NaN) :
             (mean(v), length(v) > 1 ? std(v) / sqrt(length(v)) : 0.0)

# (0.25-quantile, median, 0.75-quantile), as in the figures
quartiles(v) = isempty(v) ? (NaN, NaN, NaN) : Tuple(quantile(v, [0.25, 0.5, 0.75]))

# ---- loading -----------------------------------------------------------
efile_path(prefix, s) = joinpath(EST_DIR, "$(prefix)_p$(P)_$(s).h5")
tfile_path(s) = joinpath(TRUTHS_DIR, "p_$(P)_$(s).h5")

# sorted magnitudes stored for `prefix` at mean degree `deg`
function signal_ladder(prefix, s, deg)
  f = efile_path(prefix, s)
  isfile(f) || error("reference estimation file not found: $f")
  sigs = Float64[]
  h5open(f, "r") do fid
    for g in keys(fid)
      a = HDF5.attributes(fid[g])
      isapprox(att_f64(a, "degree"), deg; atol=DEGREE_ATOL) || continue
      sig = att_f64(a, "signal")
      any(x -> isapprox(x, sig; rtol=SIGNAL_RTOL), sigs) || push!(sigs, sig)
    end
  end
  isempty(sigs) && error("$f has no group with ⟨d⟩ = $deg")
  length(sigs) == 5 ||
    @warn "$(length(sigs)) magnitudes stored for the reference estimator, expected 5" prefix s deg
  return sort(sigs)
end

# (n, k) => scores of one estimator, model and mean degree, or nothing without
# an estimation file
function load_method(prefix, s, deg, ladder, tin, truthcache)
  f = efile_path(prefix, s)
  isfile(f) || return nothing
  out = Dict{Tuple{Int,Int},Any}()
  h5open(f, "r") do fid
    for g in keys(fid)
      a = HDF5.attributes(fid[g])
      isapprox(att_f64(a, "degree"), deg; atol=DEGREE_ATOL) || continue
      n = att_int(a, "n")
      n in NS || continue
      sig = att_f64(a, "signal")
      k = findfirst(x -> isapprox(x, sig; rtol=SIGNAL_RTOL), ladder)
      k === nothing && continue
      if haskey(out, (n, k))
        @warn "two groups for the same condition, the second is ignored" prefix s deg n signal = sig group = g
        continue
      end
      tg = att_str(a, "truth_group")
      if !haskey(tin, tg)
        @warn "truth group missing, condition skipped" prefix s truth_group = tg
        continue
      end
      utriRs = get!(() -> Float64.(read(tin[tg]["utriRs"])), truthcache, tg)
      grp = fid[g]
      R = read(grp["R"])
      M = att_int(a, "M")
      rc = fill(-Inf, size(R, 2))
      if PCSS_RC_RULE && haskey(grp, "eta") && haskey(grp, "gamma")
        η = vec(read(grp["eta"]))
        γ = vec(read(grp["gamma"]))
        rc = [r_crit(η[m], γ[m]) for m in eachindex(η)]
      end
      sc = score_group(R, utriRs, rc, M)
      pm, ps = mean_se(sc.precs)
      rm, rs = mean_se(sc.recs)
      pq = quartiles(sc.precs)
      rq = quartiles(sc.recs)
      out[(n, k)] = (signal=sig, prec=pm, prec_se=ps, rec=rm, rec_se=rs,
        prec_q=pq, rec_q=rq,
        nfit=length(sc.recs), nempty=sc.nempty, nfail=sc.nfail)
    end
  end
  return out
end

# ---- printing ----------------------------------------------------------
fmt3(x) = isnan(x) ? "  –  " : @sprintf("%.3f", x)
const CELL_W = 13

function cell(r)
  r === nothing && return "n/a"
  mark = r.nempty > 0 ? "*" : (r.nfail > 0 ? "!" : "")
  return fmt3(r.prec) * "/" * fmt3(r.rec) * mark
end

function print_block(s, deg, n, ladder, results)
  k2 = round(Int, log2(n / P))
  @printf("\n=== %s · ⟨d⟩ = %g · n = %d = 2^%d p ===\n", STRUCTURE_TITLES[s], deg, n, k2)
  @printf("%-14s", "")
  for k in eachindex(ladder)
    print(lpad("k = $k", CELL_W))
  end
  println()
  @printf("%-14s", "r*")
  for sig in ladder
    print(lpad(@sprintf("%.4f", sig), CELL_W))
  end
  println()
  for (prefix, label) in METHODS
    res = results[prefix]
    @printf("%-14s", label)
    for k in eachindex(ladder)
      r = res === nothing ? nothing : get(res, (n, k), nothing)
      print(lpad(cell(r), CELL_W))
    end
    println()
  end
end

# ---- main --------------------------------------------------------------
function pr_table(; out_csv=OUT_CSV)
  println("cells: precision/recall, averaged over the ground truths")
  println("  *  some estimates have no edge, and precision averages over the others")
  println("  !  some fits failed, and both average over the others")
  println("  –  no estimate has an edge")
  println("  n/a  condition not stored for this estimator")
  csv = IOBuffer()
  println(csv, "structure,degree,n,rank,signal,method,label,precision,precision_se," *
               "recall,recall_se,n_fits,n_empty,n_failed," *
               "precision_q25,precision_median,precision_q75," *
               "recall_q25,recall_median,recall_q75")
  missing_files = String[]
  for s in STRUCTURES
    tf = tfile_path(s)
    isfile(tf) || error("truths bank not found: $tf")
    h5open(tf, "r") do tin
      truthcache = Dict{String,Matrix{Float64}}()
      for deg in DEGREES
        ladder = signal_ladder(first(METHODS[1]), s, deg)
        results = Dict{String,Any}()
        for (prefix, _) in METHODS
          results[prefix] = load_method(prefix, s, deg, ladder, tin, truthcache)
          results[prefix] === nothing && push!(missing_files, efile_path(prefix, s))
        end
        for n in NS
          print_block(s, deg, n, ladder, results)
          for (prefix, label) in METHODS, k in eachindex(ladder)
            res = results[prefix]
            r = res === nothing ? nothing : get(res, (n, k), nothing)
            r === nothing && continue
            @printf(csv, "%s,%g,%d,%d,%.6f,%s,\"%s\",%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
              s, deg, n, k, r.signal, prefix, label, r.prec, r.prec_se,
              r.rec, r.rec_se, r.nfit, r.nempty, r.nfail,
              r.prec_q[1], r.prec_q[2], r.prec_q[3], r.rec_q[1], r.rec_q[2], r.rec_q[3])
          end
        end
      end
    end
  end
  unique!(missing_files)
  if !isempty(missing_files)
    println("\nestimation files not found:")
    foreach(f -> println("  ", f), missing_files)
  end
  write(out_csv, take!(csv))
  println("\nwrote ", out_csv)
  return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
  pr_table()
end
