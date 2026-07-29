# =====================================================================
# pr_table.jl — precision / recall summary table for one (p, structure).
#
# Reads the stored estimations (estimations/<PREFIX>_p<p>_<structure>.h5) and
# the paired ground truth (truths/p_<p>_<structure>.h5) and prints a table with
# one row per ground-truth condition (degree, signal, n) and, for every method
# found, the mean precision and recall of R̂ over that condition's replicates.
#
# No refitting and no mBayR load — this is a lightweight read-only reader.  The
# precision/recall convention matches run_methods.jl: a replicate with an empty
# prediction (no edge selected) is dropped from the precision mean; precision is
# undefined — printed as "-" — only if no replicate of the condition predicted
# any edge (recall stays defined, = 0 when the truth has edges).  Failed
# replicates (NaN columns) are skipped for both.
#
# Two distinct kinds of blank cell:
#   "-"  the method WAS run on this condition, but precision is undefined (no
#        replicate predicted an edge).  A real, scored result.
#   "x"  the method has NO estimation stored for this condition — it was never
#        run, was skipped (e.g. run_ggmncv.R skips n < p), or its file is absent.
#        Nothing was scored.  A method run on only part of the grid shows "x" in
#        the conditions it is missing.
#
# Usage:
#   julia pr_table.jl 64 torus
#   include("pr_table.jl"); pr_table(64, "torus")
#   include("pr_table.jl"); pr_table(64, :torus; methods=["mBayR","GLASSO_BIC"])
# =====================================================================

using HDF5, Printf

const TRUTHS_DIR = "truths/"
const EST_DIR = "estimations/"

# column order: these first (in this order) if present, then any others sorted.
const PREFERRED = ["mBayR", "GLASSO_BIC", "GLASSO_AIC"]
const METHODS = ["GLASSO_BIC", "MCP_BIC_ledoitwolf", "SCAD_BIC_ledoitwolf", "SPACE_BIC", "mBayR_BIC_n4"]

const METRIC_W = 8                 # width of each precision / recall cell
const GUT = "  "                   # gutter between column blocks

# --- attribute scalars -------------------------------------------------
# HDF5 attributes written by Julia are true scalars, but R's hdf5r writes them
# as length-1 VECTORS.  So an attribute read here can come back as either
# `x` or `[x]` depending on which script wrote the file (SCAD/MCP come from
# run_ggmncv.R).  `scalar` unwraps the length-1-array case so both work.
scalar(x) = x
scalar(x::AbstractArray) = length(x) == 1 ? first(x) :
                           error("expected a scalar attribute, got $(length(x)) values")

att_f64(a, k) = Float64(scalar(read(a[k])))
att_int(a, k) = Int(scalar(read(a[k])))
att_str(a, k) = String(scalar(read(a[k])))

# mean precision / recall over a condition's replicates (see header for the
# empty-prediction / failure conventions — identical to run_methods.jl).
function pr_mean(Rstore::AbstractMatrix{<:Real}, utriRs::AbstractMatrix{<:Real}, M::Int)
  Mt = min(M, size(Rstore, 2), size(utriRs, 2))
  psum = 0.0
  pcnt = 0
  rsum = 0.0
  rcnt = 0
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

# center s in a field of width w
function center(s, w)
  s = string(s)
  length(s) ≥ w && return s[1:w]
  pad = w - length(s)
  l = pad ÷ 2
  return " "^l * s * " "^(pad - l)
end

# a cell is either a scored (prec, rec) pair or `nothing` = no estimation stored
metric_cell(x::Float64) = isnan(x) ? lpad("-", METRIC_W) : lpad(@sprintf("%.3f", x), METRIC_W)
missing_cell() = lpad("x", METRIC_W)

render_cells(::Nothing) = missing_cell() * missing_cell()          # method absent here
render_cells(c::Tuple{Float64,Float64}) = metric_cell(c[1]) * metric_cell(c[2])

# discover method prefixes with an est file for this (p, structure), ordered.
function discover_methods(p, structure; est_dir=EST_DIR)
  suffix = "_p$(p)_$(structure).h5"
  prefs = String[]
  for f in readdir(est_dir)
    endswith(f, suffix) && push!(prefs, f[1:end-length(suffix)])
  end
  rank(pr) = (i = findfirst(==(pr), PREFERRED); i === nothing ? length(PREFERRED) + 1 : i)
  return sort(prefs, by=pr -> (rank(pr), pr))
end

function pr_table(p::Integer, structure; truths_dir=TRUTHS_DIR, est_dir=EST_DIR, methods=nothing)
  prefs = methods === nothing ? discover_methods(p, structure; est_dir=est_dir) :
          collect(String.(methods))
  if isempty(prefs)
    println("no estimation files matching *_p$(p)_$(structure).h5 in $est_dir")
    return
  end
  tfile = joinpath(truths_dir, "p_$(p)_$(structure).h5")
  isfile(tfile) || error("truths bank not found: $tfile")

  handles = Dict{String,HDF5.File}()
  for pr in prefs
    fpath = joinpath(est_dir, "$(pr)_p$(p)_$(structure).h5")
    # a method with no file at all is simply absent everywhere -> all "x"
    isfile(fpath) ? (handles[pr] = h5open(fpath, "r")) :
    @warn "no est file for method — every cell will be \"x\"" method = pr file = fpath
  end

  try
    # gather conditions (data_group => descriptors) from the UNION of methods, so
    # a condition appears as a row even if only some methods were run on it.
    conds = Dict{String,NamedTuple}()
    for (_, fid) in handles
      for g in keys(fid)
        a = attributes(fid[g])
        dg = haskey(a, "data_group") ? att_str(a, "data_group") : replace(g, r"_fit$" => "")
        haskey(conds, dg) && continue
        conds[dg] = (degree=att_f64(a, "degree"), signal=att_f64(a, "signal"),
          n=att_int(a, "n"), truth_group=att_str(a, "truth_group"), M=att_int(a, "M"))
      end
    end
    if isempty(conds)
      println("estimation files contain no fitted groups")
      return
    end

    order = sort(collect(keys(conds)),
      by=dg -> (conds[dg].degree, conds[dg].signal, conds[dg].n))

    h5open(tfile, "r") do tin
      truthcache = Dict{String,Matrix{Float64}}()
      getruth(tg) =
        get!(truthcache, tg) do
          haskey(tin, tg) ? Float64.(read(tin[tg]["utriRs"])) : zeros(0, 0)
        end

      # ---- header ----
      idxhdr = @sprintf("%7s %8s %9s", "degree", "signal", "n")
      line1 = " "^length(idxhdr) * GUT * join((center(pr, 2METRIC_W) for pr in prefs), GUT)
      line2 = idxhdr * GUT *
              join((lpad("prec", METRIC_W) * lpad("rec", METRIC_W) for _ in prefs), GUT)
      println()
      @printf("precision / recall — p=%d %s   (%d method%s, %d condition%s)\n",
        p, structure, length(prefs), length(prefs) == 1 ? "" : "s",
        length(order), length(order) == 1 ? "" : "s")
      println(line1)
      println(line2)
      println("─"^length(line2))

      # ---- rows ----
      nmissing = 0
      for dg in order
        c = conds[dg]
        utriRs = getruth(c.truth_group)
        cells = Union{Nothing,Tuple{Float64,Float64}}[]
        for pr in prefs
          fid = get(handles, pr, nothing)
          eg = dg * "_fit"
          # `nothing` == this method stored no estimation for this condition
          # (never run / skipped / file absent), or the truth is unavailable.
          if fid !== nothing && haskey(fid, eg) && !isempty(utriRs)
            push!(cells, pr_mean(read(fid[eg]["R"]), utriRs, c.M))
          else
            push!(cells, nothing)
            nmissing += 1
          end
        end
        idx = @sprintf("%7.2f %8.3f %9d", c.degree, c.signal, c.n)
        println(idx * GUT * join((render_cells(c) for c in cells), GUT))
      end
      println("─"^length(line2))
      println("(-  scored, but precision undefined: no replicate predicted an edge)")
      println("(x  no estimation stored for this condition: not run, skipped, or file absent)")
      nmissing > 0 && @printf("%d of %d method×condition cells have no estimation.\n",
        nmissing, length(order) * length(prefs))
    end
  finally
    for fid in values(handles)
      close(fid)
    end
  end
  return nothing
end

# ---- CLI: julia pr_table.jl <p> <structure> ----
if abspath(PROGRAM_FILE) == @__FILE__
  if length(ARGS) < 2
    println("usage: julia pr_table.jl <p> <structure>   e.g.  julia pr_table.jl 64 torus")
  else
    pr_table(parse(Int, ARGS[1]), ARGS[2]; methods=METHODS)
  end
end
