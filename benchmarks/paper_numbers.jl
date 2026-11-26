# =====================================================================
# paper_numbers.jl — the numbers quoted in the simulations section, computed
# from pr_table.csv (written by pr_table.jl).
#
# Every summary is a median over the ground truths of one condition, as in
# pr_table.csv, except in the comparison of d̄ = 1 and d̄ = 2 (last section),
# which, as the γ_q appendix, uses the means and the number of estimates without
# edges.  A condition is a (model, mean degree ⟨d⟩, magnitude r*, sample size n),
# so there are 3 · 2 · 5 · 8 = 240.  PCGLASSO is fit only for n ≥ p, and is left
# out of the comparisons where it has no fit.  A median precision is missing
# (NaN) when the estimator returned no edge for any ground truth.
#
# Definitions:
#   * The two choices of hyperparameter of PCSS agree in a condition when their
#     median recalls differ by at most AGREE_REC and their median precisions by
#     at most AGREE_PREC.  Two missing precisions count as equal, and one
#     missing precision as different.  In the other conditions, PCSS (γ_q) is
#     checked to be the more conservative of the two: a median recall at most
#     that of PCSS (EBIC), and, where both estimate edges, a median precision at
#     least as high.  The exceptions are listed.
#   * PCSS (γ_q) recovers part of the support when its median recall exceeds
#     ACTIVE.  The remaining conditions are those in which it recovers almost
#     nothing.
#   * An estimator has a higher precision and a higher recall than PCSS (γ_q)
#     when both of its medians are strictly higher.  A missing precision is
#     never higher.
#   * An estimator estimates edges in a condition when its median precision is
#     not missing.
#   * The precision and recall figures (fig_pr_main.jl), one per mean degree,
#     show the sample sizes at one magnitude and the magnitudes at one sample
#     size (ANCHORS).  A precision point is filled when at least PREC_MIN_GT
#     ground truths have edges, as in the figures, and the lowest precisions
#     are given over all points and over the filled ones.  The comparison with
#     MCP is restricted to the points at which PCSS recovers part of the support.
#   * The appendix paragraph on the other figures quotes the conditions listed in
#     the section "Appendix: figures of the other models" (see there).
#   * PCSS (γ_q) with d̄ = 1 and with d̄ = 2 agree in a condition when they have
#     the same number of estimates without edges, and their mean precisions and
#     mean recalls differ by at most DBAR_AGREE.  Two missing precisions count
#     as equal.  Where they do not agree, d̄ = 1 gives fewer estimated edges when
#     it has more estimates without edges or a lower mean recall.
#
# Prints each quantity, then the medians of the conditions of the overview
# figures (fig_overview.jl), which the text quotes, the conditions quoted in the
# appendix paragraph on the other figures, and finally the comparison of d̄ = 1
# and d̄ = 2.
#
# Usage:
#   julia paper_numbers.jl
# =====================================================================

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Printf

# ---- configuration ---------------------------------------------------
const IN_CSV = joinpath(@__DIR__, "pr_table.csv")
const P = 256

const GQ = "PCSS_q05_n4"            # PCSS (γ_q)
const GE = "PCSS_eBIC_n4"           # PCSS (EBIC)
const GQ_D2 = "PCSS_q05_n4_d2"      # PCSS (γ_q) with d̄ = 2
const NR_MB = "NR_OR_a05_unit"
const NR_EBIC = "NR_OR_eBIC"
const MCP = "MCP_EBIC_lla"
const SCAD = "SCAD_EBIC_lla"
const EMPTY_METHODS = ["GLASSO_eBIC", "PCGLASSO_EBIC", "SPACE_EBIC"]

const AGREE_REC = 0.02
const AGREE_PREC = 0.01
const ACTIVE = 0.01
const NR_EBIC_PREC = 0.5
const NONCONVEX_PREC = 0.9
const DBAR_AGREE = 0.01            # agreement of d̄ = 1 and d̄ = 2
const PREC_MIN_GT = 8              # filled precision point: at least this many ground truths with edges
const APPX_PREC = 0.95             # precision threshold of the appendix paragraph
const APPX_EBIC_METHODS = ["GLASSO_eBIC", "PCGLASSO_EBIC", "SCAD_EBIC_lla", "SPACE_EBIC", "MCP_EBIC_lla"]

# rank k of r* = (k/5) r_max and n of the two slices of each precision and
# recall figure, as in fig_pr_main.jl
const ANCHORS = Dict(2.0 => (rank=3, n=1024), 17.5 => (rank=4, n=2048))

# (model, ⟨d⟩, rank k of r*) of the overview figures, as in fig_overview.jl
const OVERVIEWS = [("er", 17.5, 5),
  ("er", 2.0, 4), ("torus", 2.0, 4), ("pa", 2.0, 4), ("torus", 17.5, 5), ("pa", 17.5, 5)]

const TOL = 1e-12                  # slack for the comparisons with thresholds

# ---- loading -----------------------------------------------------------
# (structure, degree, n, rank) => method => (prec, rec, signal, prec_mean,
# rec_mean, nempty, nfit), with prec and rec the medians; method order and
# labels as in the CSV
function load_table(file)
  lines = readlines(file)
  header = split(lines[1], ",")
  col(name) = findfirst(==(name), header)
  ci = (s=col("structure"), d=col("degree"), n=col("n"), k=col("rank"), sig=col("signal"),
    m=col("method"), lab=col("label"), p=col("precision_median"), r=col("recall_median"),
    pm=col("precision"), rm=col("recall"), e=col("n_empty"), nf=col("n_fits"))
  any(isnothing, values(ci)) && error("unexpected columns in $file")
  table = Dict{Tuple{String,Float64,Int,Int},Dict{String,NamedTuple}}()
  methods = String[]
  labels = Dict{String,String}()
  for line in lines[2:end]
    isempty(strip(line)) && continue
    f = split(line, ",")
    m = String(f[ci.m])
    if !(m in methods)
      push!(methods, m)
      labels[m] = strip(f[ci.lab], '"')
    end
    key = (String(f[ci.s]), parse(Float64, f[ci.d]), parse(Int, f[ci.n]), parse(Int, f[ci.k]))
    get!(table, key, Dict{String,NamedTuple}())[m] =
      (prec=parse(Float64, f[ci.p]), rec=parse(Float64, f[ci.r]), signal=parse(Float64, f[ci.sig]),
        prec_mean=parse(Float64, f[ci.pm]), rec_mean=parse(Float64, f[ci.rm]),
        nempty=parse(Int, f[ci.e]), nfit=parse(Int, f[ci.nf]))
  end
  return table, methods, labels
end

# ---- helpers -----------------------------------------------------------
fmt(x) = isnan(x) ? "–" : @sprintf("%.4f", x)
cond_str(c) = @sprintf("%s ⟨d⟩=%g n=%d (2^%d p) r*-rank %d", c[1], c[2], c[3],
  round(Int, log2(c[3] / P)), c[4])
gt(a, b) = !isnan(a) && !isnan(b) && a > b
extrema_or_nan(v) = isempty(v) ? (NaN, NaN) : extrema(v)
ngt(x) = x.nfit - x.nempty         # ground truths with edges behind a median precision
pr_str(x) = fmt(x.prec) * "/" * fmt(x.rec)

function section(title)
  println()
  println("── ", title, " ", "─"^max(3, 70 - length(title)))
end

# ---- the quantities ----------------------------------------------------
function paper_numbers(; file=IN_CSV)
  isfile(file) || error("$file not found — run pr_table.jl first")
  table, methods, labels = load_table(file)
  conds = sort([c for (c, row) in table if haskey(row, GQ)])
  @printf("%d conditions (%s)\n", length(conds), file)

  # ---- PCSS (γ_q) against PCSS (EBIC) ----
  section("PCSS (γ_q) against PCSS (EBIC)")
  agree = 0
  dis = Tuple{String,Float64,Int,Int}[]       # conditions where the two do not agree
  for c in conds
    q, e = table[c][GQ], table[c][GE]
    prec_ok = (isnan(q.prec) && isnan(e.prec)) ||
              (!isnan(q.prec) && !isnan(e.prec) && abs(e.prec - q.prec) ≤ AGREE_PREC + TOL)
    rec_ok = abs(e.rec - q.rec) ≤ AGREE_REC + TOL
    prec_ok && rec_ok ? (agree += 1) : push!(dis, c)
  end
  @printf("median recalls within %.2f and median precisions within %.2f: %d of %d conditions\n",
    AGREE_REC, AGREE_PREC, agree, length(conds))
  higher_rec = [c for c in dis if table[c][GQ].rec > table[c][GE].rec + TOL]
  none = [c for c in dis if isnan(table[c][GQ].prec) && !isnan(table[c][GE].prec)]
  both = [c for c in dis if !isnan(table[c][GQ].prec) && !isnan(table[c][GE].prec)]
  lower_prec = [c for c in both if table[c][GQ].prec < table[c][GE].prec - TOL]
  @printf("in the other %d conditions:\n", length(dis))
  @printf("  median recall of PCSS (γ_q) at most that of PCSS (EBIC) in %d\n",
    length(dis) - length(higher_rec))
  @printf("  PCSS (γ_q) with no edge and PCSS (EBIC) with edges in %d\n", length(none))
  @printf("  both with edges in %d, and PCSS (γ_q) with the lower median precision in %d\n",
    length(both), length(lower_prec))
  for (title, cs) in (("PCSS (γ_q) with the higher median recall", higher_rec),
    ("PCSS (γ_q) with the lower median precision", lower_prec))
    isempty(cs) && continue
    println("  ", title, " (precision/recall, PCSS (γ_q) then PCSS (EBIC)):")
    for c in cs
      @printf("    %-44s %s   %s\n", cond_str(c), pr_str(table[c][GQ]), pr_str(table[c][GE]))
    end
  end

  # ---- where PCSS (γ_q) recovers part of the support ----
  active = [c for c in conds if table[c][GQ].rec > ACTIVE + TOL]
  idle = [c for c in conds if !(table[c][GQ].rec > ACTIVE + TOL)]
  section("Conditions where the median recall of PCSS (γ_q) exceeds $(ACTIVE)")
  @printf("%d conditions (and %d with recall at most %.2f)\n", length(active), length(idle), ACTIVE)
  pq = [table[c][GQ].prec for c in active]
  i = argmin(pq)
  @printf("smallest median precision of PCSS (γ_q): %s, at %s\n", fmt(pq[i]), cond_str(active[i]))
  println("conditions in which an estimator has both a higher median precision and a higher")
  println("median recall than PCSS (γ_q):")
  for m in methods
    m in (GQ, GE, GQ_D2) && continue
    dom = [c for c in active if haskey(table[c], m) &&
           gt(table[c][m].prec, table[c][GQ].prec) && gt(table[c][m].rec, table[c][GQ].rec)]
    @printf("  %-14s %d\n", labels[m], length(dom))
    for c in dom
      @printf("    %s\n", cond_str(c))
    end
  end

  # ---- where PCSS (γ_q) recovers almost nothing ----
  section("Conditions where the median recall of PCSS (γ_q) is at most $(ACTIVE)")
  @printf("%d conditions\n", length(idle))
  pe = [table[c][NR_EBIC].prec for c in idle]
  @printf("NR (EBIC): median precision below %.1f in %d of them\n", NR_EBIC_PREC,
    count(x -> !isnan(x) && x < NR_EBIC_PREC, pe))
  for m in [EMPTY_METHODS; NR_MB; SCAD; MCP]
    cs = [c for c in idle if haskey(table[c], m)]
    r = [table[c][m].rec for c in cs]
    p = [table[c][m].prec for c in cs]
    withedges = count(!isnan, p)
    @printf("  %-14s largest median recall %s   conditions with edges %3d of %3d,   precision below %.1f in %d\n",
      labels[m], fmt(maximum(r)), withedges, length(cs), NONCONVEX_PREC,
      count(x -> !isnan(x) && x < NONCONVEX_PREC, p))
  end

  # ---- the precision and recall figures, one per mean degree ----
  for d in sort(collect(keys(ANCHORS)))
    a = ANCHORS[d]
    section("Precision and recall figure for ⟨d⟩ = $(d) (fig_pr_main.jl)")
    shown = [c for c in conds if c[2] == d && (c[4] == a.rank || c[3] == a.n)]
    @printf("%d points (r*-rank %d over n, and n = %d over r*)\n", length(shown), a.rank, a.n)
    for m in (GQ, GE, NR_MB)
      v = sort([(table[c][m].prec, c) for c in shown if !isnan(table[c][m].prec)])
      vf = [(x, c) for (x, c) in v if ngt(table[c][m]) ≥ PREC_MIN_GT]
      println("  ", labels[m], ":")
      for (title, w) in (("lowest median precisions, all points:   ", v),
        ("lowest median precisions, filled points:", vf))
        print("    ", title)
        for (x, c) in w[1:min(3, length(w))]
          @printf("  %s [%d of %d] (%s)", fmt(x), ngt(table[c][m]), table[c][m].nfit, cond_str(c))
        end
        println()
      end
    end
    for q in (GQ, GE)
      pts = [c for c in shown if table[c][q].rec > ACTIVE + TOL && gt(table[c][MCP].rec, table[c][q].rec)]
      mlo, mhi = extrema_or_nan([table[c][MCP].prec for c in pts])
      qmin = isempty(pts) ? NaN : minimum(table[c][q].prec for c in pts)
      @printf("  MCP recall above that of %s (whose recall exceeds %.2f): %d points,\n",
        labels[q], ACTIVE, length(pts))
      @printf("    MCP precision from %s to %s, %s precision at least %s\n",
        fmt(mlo), fmt(mhi), labels[q], fmt(qmin))
    end
  end

  # ---- the overview figures ----
  section("Overview figures (fig_overview.jl): median precision / median recall")
  for (s, d, k) in OVERVIEWS
    cs = sort([c for c in conds if c[1] == s && c[2] == d && c[4] == k], by=c -> c[3])
    isempty(cs) && continue
    @printf("\n%s, ⟨d⟩ = %g, r*-rank %d (r* = %.4f)\n", s, d, k, table[cs[1]][GQ].signal)
    @printf("  %-14s", "n/p")
    for c in cs
      print(lpad("2^$(round(Int, log2(c[3] / P)))", 15))
    end
    println()
    for m in methods
      m == GQ_D2 && continue
      @printf("  %-14s", labels[m])
      for c in cs
        x = get(table[c], m, nothing)
        print(lpad(x === nothing ? "n/a" : fmt(x.prec) * "/" * fmt(x.rec)[1:min(end, 5)], 15))
      end
      println()
    end
  end

  # ---- the appendix paragraph on the figures of the other models ----
  section("Appendix: figures of the other models (median precision/median recall)")
  println("⟨d⟩ = 2, r* = r_max, n = p: recall and precision of the estimators tuned by EBIC")
  for s in ("er", "torus")
    c = (s, 2.0, P, 5)
    haskey(table, c) || continue
    xs = [table[c][m] for m in APPX_EBIC_METHODS if haskey(table[c], m)]
    ps = filter(!isnan, [x.prec for x in xs])
    @printf("  %-6s lowest median recall %s, highest median precision %s\n", s,
      fmt(minimum(x.rec for x in xs)), fmt(isempty(ps) ? NaN : maximum(ps)))
    for m in APPX_EBIC_METHODS
      haskey(table[c], m) && @printf("    %-14s %s\n", labels[m], pr_str(table[c][m]))
    end
  end
  println("⟨d⟩ = 2, n = 2^-2 p: SCAD and MCP where PCSS (γ_q) estimates no edge")
  for m in (SCAD, MCP)
    cs = [c for c in conds if c[2] == 2.0 && c[3] == P ÷ 4 && isnan(table[c][GQ].prec) &&
                              !isnan(table[c][m].prec)]
    @printf("  %-6s with edges in %d conditions, with a median precision above %.2f in %d\n",
      labels[m], length(cs), APPX_PREC, count(c -> table[c][m].prec > APPX_PREC + TOL, cs))
  end
  println("⟨d⟩ = 2, r*-rank 4: SCAD over n")
  for s in ("er", "torus")
    cs = sort([c for c in conds if c[1] == s && c[2] == 2.0 && c[4] == 4], by=c -> c[3])
    print("  ", rpad(s, 6))
    for c in cs
      print("  2^", round(Int, log2(c[3] / P)), " ", pr_str(table[c][SCAD]))
    end
    println()
  end
  c = ("torus", 17.5, 4P, 5)
  if haskey(table, c)
    println("torus, ⟨d⟩ = 17.5, r* = r_max, n = 2^2 p")
    for m in methods
      m == GQ_D2 && continue
      haskey(table[c], m) && @printf("  %-14s %s\n", labels[m], pr_str(table[c][m]))
    end
  end

  # ---- d̄ = 1 against d̄ = 2 (γ_q appendix) ----
  section("PCSS (γ_q): d̄ = 1 against d̄ = 2 (γ_q appendix)")
  cd = [c for c in conds if haskey(table[c], GQ_D2)]
  if isempty(cd)
    println("no $(GQ_D2) rows in $file: run run_methods.jl with :pcss_d2, then pr_table.jl")
  else
    same = 0
    differ = Tuple{Any,NamedTuple,NamedTuple}[]
    for c in cd
      a, b = table[c][GQ], table[c][GQ_D2]
      prec_ok = (isnan(a.prec_mean) && isnan(b.prec_mean)) ||
                (!isnan(a.prec_mean) && !isnan(b.prec_mean) &&
                 abs(a.prec_mean - b.prec_mean) ≤ DBAR_AGREE + TOL)
      rec_ok = abs(a.rec_mean - b.rec_mean) ≤ DBAR_AGREE + TOL
      if a.nempty == b.nempty && prec_ok && rec_ok
        same += 1
      else
        push!(differ, (c, a, b))
      end
    end
    fewer = count(t -> t[2].nempty > t[3].nempty || t[2].rec_mean < t[3].rec_mean, differ)
    @printf("same number of estimates without edges, and mean precisions and recalls within %.2f: %d of %d conditions\n",
      DBAR_AGREE, same, length(cd))
    @printf("of the remaining %d, d̄ = 1 has more estimates without edges or a lower mean recall in %d\n",
      length(differ), fewer)
    println("  remaining conditions (each pair: d̄ = 1 / d̄ = 2):")
    for (c, a, b) in differ
      @printf("    %-44s without edges %2d/%-2d  precision %s/%s  recall %s/%s\n", cond_str(c),
        a.nempty, b.nempty, fmt(a.prec_mean), fmt(b.prec_mean), fmt(a.rec_mean), fmt(b.rec_mean))
    end
  end
  return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
  paper_numbers()
end
