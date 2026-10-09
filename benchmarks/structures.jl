using LinearAlgebra, Random, HDF5, Printf

# =====================================================================
# Structured ground truths for comparing GRAPH STRUCTURE at matched
# density and signal.  Three stochastic generators —
#   :torus   geometric graph on the unit torus (the m shortest pairs),
#   :er      Erdős–Rényi (m uniformly random pairs),
#   :pa      preferential attachment (Barabási–Albert growth, exactly m edges) —
# are built to share, for a given p:
#   * the SAME edge count m = round(h·L), L = p(p−1)/2  ⇒ identical density,
#   * the SAME partial-correlation magnitude `signal` on every edge,
# so the only differences are which edges exist and the random signs.
#
# Positive-definiteness.  Θ = I − R is PD iff λ_max(R) < 1.  That threshold
# depends on structure, so exact magnitude/density matching is only possible
# where ALL structures sharing a signal ladder are PD without modification.
# `sensible_grid` returns exactly that feasible region (found by spectral
# probing). Inside it, generation keeps the magnitude exact by resampling the
# graph, so density and signal are matched exactly.  If a draw cannot be made
# PD within `max_tries`, `draw_truth` raises an error rather than altering the
# signal.  :torus and :er share one ladder.  The hubs of :pa lower its largest
# feasible signal, so :pa gets a ladder of its own (sensible_grid(p;
# structures=(:pa,))), which leaves the torus/ER ladder unchanged.
#
# This file produces the ground-truth PARTIAL CORRELATIONS (Θ = I − R is
# recovered as I minus them); sampling data X is left to `sample_X` /
# the dataset bank, so the truths stay compact on disk.
#
# Dependencies: LinearAlgebra, Random, HDF5, Printf.
# =====================================================================

# ---- pair enumeration + support generators (each returns EXACTLY m edges) --
all_pairs(p::Int) = [(i, j) for j in 2:p for i in 1:j-1]

"Erdős–Rényi support: m uniformly random distinct edges."
function er_support(p::Int, m::Int, rng::AbstractRNG)
  P = all_pairs(p)
  m = clamp(m, 0, length(P))
  return P[randperm(rng, length(P))[1:m]]
end

"Torus geometric support: the m shortest pairs under periodic Euclidean distance."
function torus_support(p::Int, m::Int, rng::AbstractRNG)
  P = all_pairs(p)
  m = clamp(m, 0, length(P))
  m == 0 && return eltype(P)[]
  pts = rand(rng, p, 2)
  dist = Vector{Float64}(undef, length(P))
  @inbounds for (k, (i, j)) in enumerate(P)
    dx = abs(pts[i, 1] - pts[j, 1])
    dx = min(dx, 1 - dx)
    dy = abs(pts[i, 2] - pts[j, 2])
    dy = min(dy, 1 - dy)
    dist[k] = dx * dx + dy * dy            # squared periodic Euclidean
  end
  return P[partialsortperm(dist, 1:m)]       # the m nearest pairs
end

# ---- preferential attachment ----------------------------------------------
# Start from a complete graph on s vertices, then add the remaining p − s
# vertices one at a time.  New vertex t is joined to k_t distinct earlier
# vertices, drawn one after another without replacement, each with probability
# proportional to its degree before t arrived.  Every edge created at step t
# contains t, so no edge is created twice and
#     m = s(s−1)/2 + Σ_t k_t   exactly.
# The k_t are ⌊q/(p−s)⌋ or ⌈q/(p−s)⌉ (q = m − s(s−1)/2), with the larger
# value given to a random subset of the new vertices so the total is m.
# Vertex labels are randomly permuted at the end, so the hubs are not the
# lowest indices (torus and ER labels carry no order either).

"""
    pa_seed_size(p, m)

Size `s` of the complete starting graph of `pa_support`: the smallest `s ≥ 2`
whose new vertices are joined to at most `s − 1` earlier vertices each, i.e.
`⌈q/(p − s)⌉ ≤ s − 1` with `q = m − s(s−1)/2`.  This makes the starting graph a
complete graph on (number of edges per new vertex) + 1 vertices: a triangle
when every new vertex brings one edge.  Errors if some new vertex would get no
edge (mean degree too small for this construction).
"""
function pa_seed_size(p::Int, m::Int)
  L = p * (p - 1) ÷ 2
  1 ≤ m ≤ L || error("pa_seed_size: need 1 ≤ m ≤ $L, got m = $m")
  m == L && return p                       # complete graph, no new vertices
  for s in 2:p-1
    q = m - s * (s - 1) ÷ 2                # edges brought by the p − s new vertices
    q < p - s && break                     # q − (p − s) only decreases with s
    cld(q, p - s) ≤ s - 1 && return s
  end
  error("pa_support: p = $p, m = $m leaves some new vertex without an edge " *
        "(preferential attachment needs mean degree ≳ 2)")
end

# index in 1:n drawn with probability ∝ w[1:n] (w ≥ 0, not all zero)
function weighted_draw(w::AbstractVector{Float64}, n::Int, rng::AbstractRNG)
  u = rand(rng) * sum(view(w, 1:n))
  acc = 0.0
  @inbounds for j in 1:n
    acc += w[j]
    u < acc && return j                    # zero-weight entries never selected
  end
  @inbounds for j in n:-1:1                # round-off: last positive weight
    w[j] > 0 && return j
  end
  error("weighted_draw: all weights are zero")
end

"Preferential-attachment support: exactly m distinct edges (see block comment)."
function pa_support(p::Int, m::Int, rng::AbstractRNG)
  m = clamp(m, 0, p * (p - 1) ÷ 2)
  m == 0 && return Tuple{Int,Int}[]
  s = pa_seed_size(p, m)
  edges = Tuple{Int,Int}[]
  sizehint!(edges, m)
  deg = zeros(Int, p)
  for j in 2:s, i in 1:j-1                 # complete starting graph
    push!(edges, (i, j))
    deg[i] += 1
    deg[j] += 1
  end
  n_new = p - s
  if n_new > 0
    q = m - length(edges)
    k = fill(q ÷ n_new, n_new)             # edges brought by each new vertex
    k[randperm(rng, n_new)[1:(q-sum(k))]] .+= 1
    w = zeros(Float64, p)
    chosen = Int[]
    for (idx, t) in enumerate(s+1:p)
      @inbounds for j in 1:t-1
        w[j] = deg[j]                      # degrees before t arrives
      end
      empty!(chosen)
      for _ in 1:k[idx]
        j = weighted_draw(w, t - 1, rng)
        push!(chosen, j)
        w[j] = 0.0                         # without replacement
      end
      for j in chosen
        push!(edges, (j, t))
        deg[j] += 1
      end
      deg[t] += k[idx]
    end
  end
  perm = randperm(rng, p)                  # random relabeling of the vertices
  edges = [(min(perm[i], perm[j]), max(perm[i], perm[j])) for (i, j) in edges]
  (length(edges) == m && allunique(edges)) ||
    error("pa_support: produced $(length(edges)) edges " *
          "($(length(unique(edges))) distinct), expected $m")
  return edges
end

const SUPPORT = Dict(:er => er_support, :torus => torus_support, :pa => pa_support)

# ---- assemble R and a PD ground truth -------------------------------------
"Symmetric R (zero diagonal) with ±signal on `edges`."
function assemble_R(p::Int, edges, signal::Float64, rng::AbstractRNG)
  R = zeros(p, p)
  @inbounds for (i, j) in edges
    w = rand(rng) < 0.5 ? -signal : signal
    R[i, j] = w
    R[j, i] = w
  end
  return R
end

λmax_R(R, m) = m == 0 ? 0.0 : eigmax(Symmetric(R))

"""
    draw_truth(p, structure, m, signal, margin, rng; max_tries)

Draw a PD ground truth `R` (Θ = I − R) for `structure` with exactly `m`
edges of magnitude `signal`.  Resamples the graph up to `max_tries` times
until λ_max(R) < 1 − margin, so the magnitude stays exactly `signal`.
Throws an error if no feasible draw is found within `max_tries` (rather than
silently shrinking the signal).
"""
function draw_truth(p::Int, structure::Symbol, m::Int, signal::Float64,
  margin::Float64, rng::AbstractRNG; max_tries::Int=2^7)
  gen = SUPPORT[structure]
  for _ in 1:max_tries
    R = assemble_R(p, gen(p, m, rng), signal, rng)
    λmax_R(R, m) < 1 - margin && return R        # exact-magnitude PD
  end
  error("draw_truth: no PD-with-margin draw for structure=$structure, m=$m, " *
        "signal=$signal after $max_tries tries — signal too high for this " *
        "degree/structure. Lower the signal (e.g. via sensible_grid), raise " *
        "max_tries, or raise margin.")
end

# ---------------------------------------------------------------------
# Sensible grid with a PER-DEGREE signal ladder.  For each expected degree
# (m = round(deg·p/2); realized degree 2m/p) the largest feasible signal is
# found, then `n_signal` signal values are laid from `signal_lo_frac·s_max`
# up to `s_max`.  So every degree gets a populated ladder that spans its own
# feasible range, instead of a fixed signal list that gets pruned away at
# higher degree.
#
# How s_max is found (exactly, no search).  For a fixed graph + signs,
# R = signal·B with B the ±1 pattern, so λmax(R) = signal·λmax(B); the largest
# signal that keeps that draw PD-with-margin is (1 − margin)/λmax(B).  We probe
# `n_probe` unit-magnitude patterns per structure, convert each to its
# max-feasible signal, and take the `min_pass`-th largest (matching the relaxed
# keep-rule: a signal is "feasible" if ≥ min_pass of the probes admit it).
# `min_pass = 1` is most permissive (luckiest draw), `min_pass = n_probe` most
# conservative (all draws). s_max(deg) is the min of this over `structures`,
# since all of them are generated at each point.  Call it with
# structures=(:pa,) to give preferential attachment its own ladder.
#
# Returns points as NamedTuples (degree, signal, m_edges, h, signal_max).
# Reproducible: probing uses a fixed-seed RNG by default.
# ---------------------------------------------------------------------
function sensible_grid(p::Int;
  degrees=range(2.0, min(p - 1.0, max(8.0, p / 4)); length=5),
  n_signal::Int=5,
  signal_lo_frac::Float64=0.2,
  structures=(:torus, :er),
  margin::Float64=0.1,
  n_probe::Int=2^3,
  min_pass::Int=2,
  rng::AbstractRNG=MersenneTwister(0))
  L = p * (p - 1) ÷ 2
  mp = clamp(min_pass, 1, n_probe)
  grid = NamedTuple[]
  for deg in degrees
    m = clamp(round(Int, deg * p / 2), 0, L)
    m == 0 && continue
    # largest feasible signal for each structure, then the binding (min) one
    s_max = Inf
    for s in structures
      smaxs = Vector{Float64}(undef, n_probe)
      for t in 1:n_probe
        B = assemble_R(p, SUPPORT[s](p, m, rng), 1.0, rng)   # ±1 pattern
        λ = λmax_R(B, m)
        smaxs[t] = λ > 0 ? (1 - margin) / λ : Inf
      end
      sort!(smaxs; rev=true)            # descending; mp-th largest is the bar
      s_max = min(s_max, smaxs[mp])
    end
    (isfinite(s_max) && s_max > 0) || continue
    ladder = n_signal == 1 ? [s_max] :
             range(signal_lo_frac * s_max, s_max; length=n_signal)
    for signal in ladder
      push!(grid, (; degree=2m / p, signal=float(signal),
        m_edges=m, h=m / L, signal_max=s_max))
    end
  end
  return grid
end

# ---------------------------------------------------------------------
# Storage bank.  TWO HDF5 files per p — one per structure
# (`<truths_dir>/p_<p>_<structure>.h5`); one group per (m_edges, signal)
# configuration, keyed by integers (path-safe).  The structure is NOT in the
# group key (it is fixed by the file). The integer m_edges is the exact
# realization of the degree (degree = 2·m/p), so the key is degree-equivalent
# while staying collision-free. Each group stores `utriRs` (L × M, strict upper
# triangle of the true R, order (i,j) j=2:p, i=1:j−1), plus attributes structure,
# p, degree, signal, m_edges, M, base_seed (and h = m_edges/L for reference).
# degree and signal are constant per configuration (there is no scaling fallback
# — draw_truth errors instead), so they are recorded once in the attributes.
# ---------------------------------------------------------------------
cfg_key(m_edges::Integer, signal::Real) =
  @sprintf("m%07d_s%05d", m_edges, round(Int, signal * 1e4))

# Per-(p, structure) bank file:  <truths_dir>/p_<p>_<structure>.h5
bank_file(p::Integer, structure) = @sprintf("p_%d_%s.h5", p, String(structure))
bank_path(truths_dir::AbstractString, p::Integer, structure) =
  joinpath(truths_dir, bank_file(p, structure))
# dimension p parsed back from a bank filename:  "p_64_torus.h5" -> 64
file_dim(fname::AbstractString) = parse(Int, match(r"^p_(\d+)", fname).captures[1])

function generate_structure_bank(p::Int;
  grid=sensible_grid(p),
  structures=(:torus, :er),
  M::Int=2^4, margin::Float64=0.1,
  truths_dir::AbstractString="truths/",
  base_seed::Integer=0x5712,
  overwrite::Bool=false)
  mkpath(truths_dir)
  L = p * (p - 1) ÷ 2
  utri = all_pairs(p)
  for s in structures                      # one file per structure: p_<p>_<structure>.h5
    h5open(bank_path(truths_dir, p, s), "cw") do fid
      for pt in grid
        g = cfg_key(pt.m_edges, pt.signal)
        if haskey(fid, g)
          if overwrite
            delete_object(fid, g)
          else
            @info "skip (exists)" p s degree = pt.degree signal = pt.signal
            continue
          end
        end
        @info "generating" p structure = s degree = pt.degree signal = pt.signal m = pt.m_edges M
        utriRs = zeros(Float64, L, M)
        for rep in 1:M
          seed = hash((base_seed, p, s, pt.m_edges, round(Int, pt.signal * 1e4), rep))
          rng = MersenneTwister(seed)
          R = draw_truth(p, s, pt.m_edges, pt.signal, margin, rng)
          @inbounds for (k, (i, j)) in enumerate(utri)
            utriRs[k, rep] = R[i, j]
          end
          nz = count(!iszero, view(utriRs, :, rep))
          nz == pt.m_edges || error("structure $s, replicate $rep: $nz edges " *
                                    "stored, expected $(pt.m_edges)")
        end
        grp = create_group(fid, g)
        grp["utriRs"] = utriRs
        a = attributes(grp)
        a["structure"] = String(s)
        a["p"] = p
        a["degree"] = pt.degree
        a["signal"] = pt.signal
        a["h"] = pt.h
        a["m_edges"] = pt.m_edges
        a["M"] = M
        a["base_seed"] = Int(base_seed)
      end
    end
  end
  return nothing
end

# ---------------------------------------------------------------------
# Read-back helpers.
# ---------------------------------------------------------------------
"List every stored configuration across all p_<p>_<structure>.h5 files in `truths_dir`."
function read_manifest(truths_dir::AbstractString)
  rows = NamedTuple[]
  for f in sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(truths_dir)))
    h5open(joinpath(truths_dir, f), "r") do fid
      for g in keys(fid)
        a = attributes(fid[g])
        push!(rows, (; file=f, group=g,
          structure=read(a["structure"]), p=read(a["p"]),
          degree=read(a["degree"]), signal=read(a["signal"]),
          m_edges=read(a["m_edges"]), h=read(a["h"]),
          M=read(a["M"])))
      end
    end
  end
  return rows
end

"Load one configuration by (degree, signal): returns the `utriRs` matrix (L × M).
`degree` is mapped to the exact edge count m = round(degree·p/2) used as the key,
so passing either the requested ladder degree or the realized 2m/p resolves the
same group."
function load_truth(truths_dir::AbstractString, p::Integer, structure::Symbol,
  degree::Real, signal::Real)
  L = p * (p - 1) ÷ 2
  m = clamp(round(Int, degree * p / 2), 0, L)
  file = bank_path(truths_dir, p, structure)
  g = cfg_key(m, signal)
  h5open(file, "r") do fid
    haskey(fid, g) || error("configuration $g not found in $file")
    return read(fid[g]["utriRs"])
  end
end

"Vertex degrees of the graph whose strict upper triangle is `col` (same order as utriRs)."
function degrees_from_utri(col::AbstractVector{<:Real}, p::Int)
  deg = zeros(Int, p)
  k = 0
  @inbounds for j in 2:p, i in 1:j-1
    k += 1
    if col[k] != 0
      deg[i] += 1
      deg[j] += 1
    end
  end
  return deg
end

"""
    check_bank(truths_dir, p, structure)

Verify every stored replicate of one truths bank: exactly `m_edges` nonzero
partial correlations, each of magnitude `signal`, and Θ = I − R positive
definite.  Prints one line per configuration (mean degree, median over the
replicates of the smallest and largest degree, smallest eigenvalue of Θ) and
errors if any replicate fails.
"""
function check_bank(truths_dir::AbstractString, p::Integer, structure)
  file = bank_path(truths_dir, p, structure)
  isfile(file) || error("truths bank not found: $file")
  nbad = 0
  @printf("%s\n  %-17s %7s %7s %8s %8s %10s\n", file, "group", "mean d",
    "|r|", "min deg", "max deg", "min eig Θ")
  h5open(file, "r") do fid
    for g in sort(keys(fid))
      a = attributes(fid[g])
      m = Int(read(a["m_edges"]))
      sig = Float64(read(a["signal"]))
      U = read(fid[g]["utriRs"])
      dmin = Int[]
      dmax = Int[]
      emin = Inf
      for rep in axes(U, 2)
        col = view(U, :, rep)
        nz = count(!iszero, col)
        mag_ok = all(x -> x == 0 || isapprox(abs(x), sig; rtol=1e-12), col)
        λ = eigmin(theta_from_utri(col, p))
        emin = min(emin, λ)
        deg = degrees_from_utri(col, p)
        push!(dmin, minimum(deg))
        push!(dmax, maximum(deg))
        if nz != m || !mag_ok || λ ≤ 0
          nbad += 1
          @warn "bad replicate" file group = g rep edges = nz expected = m magnitudes_ok = mag_ok min_eig = λ
        end
      end
      @printf("  %-17s %7.2f %7.4f %8d %8d %10.3f\n", g, 2m / p, sig,
        round(Int, median_int(dmin)), round(Int, median_int(dmax)), emin)
    end
  end
  nbad == 0 || error("check_bank: $nbad bad replicate(s) in $file")
  println("  all replicates OK")
  return nothing
end

# median without loading Statistics
median_int(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)

# ---------------------------------------------------------------------
# Convenience: reconstruct Θ from a stored upper-triangle column, and
# sample data X (rows ~ N(0, Θ⁻¹)) for one replicate.
# ---------------------------------------------------------------------
function theta_from_utri(col::AbstractVector{<:Real}, p::Int)
  Θ = Matrix{Float64}(I, p, p)
  k = 0
  @inbounds for j in 2:p, i in 1:j-1
    k += 1
    Θ[i, j] = -col[k]
    Θ[j, i] = -col[k]    # Θ = I − R
  end
  return Symmetric(Θ)
end

function sample_X(col::AbstractVector{<:Real}, p::Int, n::Int, rng::AbstractRNG)
  Σ = Symmetric(inv(Matrix(theta_from_utri(col, p))))   # Σ = Θ⁻¹
  return randn(rng, n, p) * cholesky(Σ).U               # rows ~ N(0, Σ)
end
