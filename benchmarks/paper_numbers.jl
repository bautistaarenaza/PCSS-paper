# =====================================================================
# paper_numbers.jl — the numbers quoted in the simulations section, computed
# from pr_table.csv (written by pr_table.jl).
#
# Every summary is a median over the ground truths of one condition, as in
# pr_table.csv.  A condition is a (model, mean degree ⟨d⟩, magnitude r*, sample
# size n), so there are 3 · 2 · 5 · 8 = 240.  PCGLASSO is fit only for n ≥ p,
# and is left out of the comparisons where it has no fit.  A median precision
# is missing (NaN) when the estimator returned no edge for any ground truth.
#
# Definitions:
#   * The two choices of hyperparameter of PCSS agree in a condition when their
#     median recalls differ by at most AGREE_REC and their median precisions by
#     at most AGREE_PREC.  Two missing precisions count as equal, and one
#     missing precision as different.
#   * PCSS (γ_q) recovers part of the support when its median recall exceeds
#     ACTIVE.  The remaining conditions are those in which it recovers almost
#     nothing.
#   * An estimator has a higher precision and a higher recall than PCSS (γ_q)
#     when both of its medians are strictly higher.  A missing precision is
#     never higher.
#   * An estimator estimates edges in a condition when its median precision is
#     not missing.
#   * The precision and recall figures (fig_pr_main.jl) show, for each mean
#     degree, the sample sizes at one magnitude and the magnitudes at one sample
#     size (ANCHORS).  The comparison with MCP there is restricted to the points
#     at which PCSS recovers part of the support.
#
# Prints each quantity, then the medians of the conditions of the overview
# figures (fig_overview.jl), which the text quotes.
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
const NR_MB = "NR_OR_a05_unit"
const NR_EBIC = "NR_OR_eBIC"
const MCP = "MCP_EBIC_lla"
const SCAD = "SCAD_EBIC_lla"
const EMPTY_METHODS = ["GLASSO_eBIC", "PCGLASSO_EBIC", "SPACE_EBIC"]

const AGREE_REC = 0.02
const AGREE_PREC = 0.01
const MORE_REC = 0.05              # "recovers more" by PCSS (EBIC)
const ACTIVE = 0.01
const NR_EBIC_PREC = 0.5
const NONCONVEX_PREC = 0.9

# rank k of r* = (k/5) r_max and n of the two slices of each precision and
# recall figure, as in fig_pr_main.jl
const ANCHORS = Dict(2.0 => (rank=3, n=1024), 17.5 => (rank=4, n=2048))

# (model, ⟨d⟩, rank k of r*) of the overview figures, as in fig_overview.jl
const OVERVIEWS = [("er", 17.5, 5),
  ("er", 2.0, 4), ("torus", 2.0, 4), ("pa", 2.0, 4), ("torus", 17.5, 5), ("pa", 17.5, 5)]

const TOL = 1e-12                  # slack for the comparisons with thresholds

# ---- loading -----------------------------------------------------------
# (structure, degree, n, rank) => method => (prec, rec, signal); method order
# and labels as in the CSV
function load_table(file)
  lines = readlines(file)
  header = split(lines[1], ",")
  col(name) = findfirst(==(name), header)
  ci = (s=col("structure"), d=col("degree"), n=col("n"), k=col("rank"), sig=col("signal"),
    m=col("method"), lab=col("label"), p=col("precision_median"), r=col("recall_median"))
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
      (prec=parse(Float64, f[ci.p]), rec=parse(Float64, f[ci.r]), signal=parse(Float64, f[ci.sig]))
  end
  return table, methods, labels
end

# ---- helpers -----------------------------------------------------------
fmt(x) = isnan(x) ? "–" : @sprintf("%.4f", x)
cond_str(c) = @sprintf("%s ⟨d⟩=%g n=%d (2^%d p) r*-rank %d", c[1], c[2], c[3],
  round(Int, log2(c[3] / P)), c[4])
gt(a, b) = !isnan(a) && !isnan(b) && a > b
extrema_or_nan(v) = isempty(v) ? (NaN, NaN) : extrema(v)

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
  more = Tuple{Any,Float64,Float64}[]
  for c in conds
    q, e = table[c][GQ], table[c][GE]
    prec_ok = (isnan(q.prec) && isnan(e.prec)) ||
              (!isnan(q.prec) && !isnan(e.prec) && abs(e.prec - q.prec) ≤ AGREE_PREC + TOL)
    rec_ok = abs(e.rec - q.rec) ≤ AGREE_REC + TOL
    agree += prec_ok && rec_ok
    e.rec - q.rec ≥ MORE_REC - TOL && push!(more, (c, e.rec - q.rec, q.prec - e.prec))
  end
  @printf("median recalls within %.2f and median precisions within %.2f: %d of %d conditions\n",
    AGREE_REC, AGREE_PREC, agree, length(conds))
  degs = sort(unique(c[2] for (c, _, _) in more))
  lo, hi = extrema_or_nan([dr for (_, dr, _) in more])
  drop = filter(!isnan, [dp for (_, _, dp) in more])
  @printf("PCSS (EBIC) recall higher by at least %.2f: %d conditions, at ⟨d⟩ ∈ %s\n",
    MORE_REC, length(more), string(degs))
  @printf("  by %s to %s, with a median precision lower by at most %s\n",
    fmt(lo), fmt(hi), fmt(isempty(drop) ? NaN : max(0.0, maximum(drop))))
  for (c, dr, dp) in more
    @printf("    %-44s recall +%s  precision %s\n", cond_str(c), fmt(dr), fmt(-dp))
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
    m in (GQ, GE) && continue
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

  # ---- the precision and recall figures ----
  section("Precision and recall figures (fig_pr_main.jl)")
  shown = [c for c in conds if haskey(ANCHORS, c[2]) &&
           (c[4] == ANCHORS[c[2]].rank || c[3] == ANCHORS[c[2]].n)]
  @printf("%d points (sample-size and magnitude slices of both figures)\n", length(shown))
  for m in (GQ, GE, NR_MB)
    v = sort([(table[c][m].prec, c) for c in shown if !isnan(table[c][m].prec)])
    print("  lowest median precisions of ", labels[m], ":")
    for (x, c) in v[1:min(3, length(v))]
      print("  ", fmt(x), " (", cond_str(c), ")")
    end
    println()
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
      @printf("  %-14s", labels[m])
      for c in cs
        x = get(table[c], m, nothing)
        print(lpad(x === nothing ? "n/a" : fmt(x.prec) * "/" * fmt(x.rec)[1:min(end, 5)], 15))
      end
      println()
    end
  end
  return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
  paper_numbers()
end
