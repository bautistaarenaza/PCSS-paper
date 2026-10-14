using LinearAlgebra, Random, HDF5, Printf

# =====================================================================
# Ground truths Ω* = I − R* with support drawn from one of three models,
#   :torus   the m closest pairs of p uniform points on the unit torus,
#   :er      Erdős–Rényi, m pairs drawn uniformly without replacement,
#   :pa      preferential attachment with exactly m edges,
# and nonzero partial correlations ±r* with independent uniform signs.
# The magnitude r* is stored as `signal`.
#
# Draws with φ_max(R*) ≥ 1 − margin are rejected, so r* is never altered.
# sensible_grid picks the magnitudes for which such rejection succeeds.
#
# Only R* is stored.  Samples are drawn in gen_data.jl.
# =====================================================================

# ---- supports (each returns exactly m pairs) --------------------------
all_pairs(p::Int) = [(i, j) for j in 2:p for i in 1:j-1]

"Erdős–Rényi support: m pairs drawn uniformly without replacement."
function er_support(p::Int, m::Int, rng::AbstractRNG)
  P = all_pairs(p)
  m = clamp(m, 0, length(P))
  return P[randperm(rng, length(P))[1:m]]
end

"Torus support: the m closest pairs of p uniform points on the unit torus."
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
    dist[k] = dx * dx + dy * dy            # squared torus distance
  end
  return P[partialsortperm(dist, 1:m)]
end

# ---- preferential attachment ------------------------------------------
# Start from a complete graph on s vertices and add the other p − s vertices
# one at a time.  Vertex t is joined to k_t earlier vertices, drawn without
# replacement with probability proportional to their degree before t.  Every
# edge created at step t contains t, so m = s(s−1)/2 + Σ_t k_t exactly.  The
# k_t equal ⌊q/(p−s)⌋ or ⌈q/(p−s)⌉, with q = m − s(s−1)/2.  The vertices are
# relabeled by a random permutation at the end.

"""
    pa_seed_size(p, m)

Smallest `s ≥ 2` with `⌈q/(p − s)⌉ ≤ s − 1`, where `q = m − s(s−1)/2`, so that
the starting graph has one more vertex than the largest k_t.  Errors if some
new vertex would get no edge.
"""
function pa_seed_size(p::Int, m::Int)
  L = p * (p - 1) ÷ 2
  1 ≤ m ≤ L || error("pa_seed_size: need 1 ≤ m ≤ $L, got m = $m")
  m == L && return p
  for s in 2:p-1
    q = m - s * (s - 1) ÷ 2
    q < p - s && break                     # q − (p − s) decreases with s
    cld(q, p - s) ≤ s - 1 && return s
  end
  error("pa_support: p = $p, m = $m leaves some new vertex without an edge " *
        "(preferential attachment needs mean degree ≳ 2)")
end

# index in 1:n drawn with probability ∝ w[1:n]
function weighted_draw(w::AbstractVector{Float64}, n::Int, rng::AbstractRNG)
  u = rand(rng) * sum(view(w, 1:n))
  acc = 0.0
  @inbounds for j in 1:n
    acc += w[j]
    u < acc && return j
  end
  @inbounds for j in n:-1:1                # round-off: last positive weight
    w[j] > 0 && return j
  end
  error("weighted_draw: all weights are zero")
end

"Preferential attachment support with exactly m edges."
function pa_support(p::Int, m::Int, rng::AbstractRNG)
  m = clamp(m, 0, p * (p - 1) ÷ 2)
  m == 0 && return Tuple{Int,Int}[]
  s = pa_seed_size(p, m)
  edges = Tuple{Int,Int}[]
  sizehint!(edges, m)
  deg = zeros(Int, p)
  for j in 2:s, i in 1:j-1                 # starting complete graph
    push!(edges, (i, j))
    deg[i] += 1
    deg[j] += 1
  end
  n_new = p - s
  if n_new > 0
    q = m - length(edges)
    k = fill(q ÷ n_new, n_new)
    k[randperm(rng, n_new)[1:(q-sum(k))]] .+= 1
    w = zeros(Float64, p)
    chosen = Int[]
    for (idx, t) in enumerate(s+1:p)
      @inbounds for j in 1:t-1
        w[j] = deg[j]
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
  perm = randperm(rng, p)
  edges = [(min(perm[i], perm[j]), max(perm[i], perm[j])) for (i, j) in edges]
  (length(edges) == m && allunique(edges)) ||
    error("pa_support: produced $(length(edges)) edges " *
          "($(length(unique(edges))) distinct), expected $m")
  return edges
end

const SUPPORT = Dict(:er => er_support, :torus => torus_support, :pa => pa_support)

# ---- ground truths ----------------------------------------------------
"Symmetric R with zero diagonal and entries ±signal on `edges`."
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

Draw R* with `m` edges of magnitude `signal`, redrawing the support and the
signs until φ_max(R*) < 1 − margin.  Errors after `max_tries` draws.
"""
function draw_truth(p::Int, structure::Symbol, m::Int, signal::Float64,
  margin::Float64, rng::AbstractRNG; max_tries::Int=2^7)
  gen = SUPPORT[structure]
  for _ in 1:max_tries
    R = assemble_R(p, gen(p, m, rng), signal, rng)
    λmax_R(R, m) < 1 - margin && return R
  end
  error("draw_truth: no draw with φ_max(R) < $(1 - margin) for structure=$structure, " *
        "m=$m, signal=$signal after $max_tries tries")
end

# ---------------------------------------------------------------------
# Grid of (mean degree, magnitude).  For each mean degree, m = round(deg·p/2)
# and the magnitudes are n_signal values from signal_lo_frac·r_max to r_max.
#
# For a draw with sign pattern B (entries 0, ±1), φ_max(r* B) = r* φ_max(B), so
# the largest admissible magnitude of that draw is (1 − margin)/φ_max(B).  For
# each structure, r_max is the min_pass-th largest of these over n_probe draws.
# The structures passed together share the smallest of their r_max.
#
# Returns NamedTuples (degree, signal, m_edges, h, signal_max), with
# degree = 2m/p and h = m/L.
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
    r_max = Inf
    for s in structures
      rmaxs = Vector{Float64}(undef, n_probe)
      for t in 1:n_probe
        B = assemble_R(p, SUPPORT[s](p, m, rng), 1.0, rng)
        λ = λmax_R(B, m)
        rmaxs[t] = λ > 0 ? (1 - margin) / λ : Inf
      end
      sort!(rmaxs; rev=true)
      r_max = min(r_max, rmaxs[mp])
    end
    (isfinite(r_max) && r_max > 0) || continue
    ladder = n_signal == 1 ? [r_max] :
             range(signal_lo_frac * r_max, r_max; length=n_signal)
    for signal in ladder
      push!(grid, (; degree=2m / p, signal=float(signal),
        m_edges=m, h=m / L, signal_max=r_max))
    end
  end
  return grid
end

# ---------------------------------------------------------------------
# Storage: one file <truths_dir>/p_<p>_<structure>.h5 per (p, structure), and
# one group per (m_edges, signal), keyed by cfg_key.  Each group stores utriRs
# (L × M, upper triangle of R* in the order of all_pairs) and the attributes
# structure, p, degree, signal, m_edges, h, M and base_seed.
# ---------------------------------------------------------------------
cfg_key(m_edges::Integer, signal::Real) =
  @sprintf("m%07d_s%05d", m_edges, round(Int, signal * 1e4))

bank_file(p::Integer, structure) = @sprintf("p_%d_%s.h5", p, String(structure))
bank_path(truths_dir::AbstractString, p::Integer, structure) =
  joinpath(truths_dir, bank_file(p, structure))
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
  for s in structures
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
# Read-back helpers
# ---------------------------------------------------------------------
"List every stored configuration in `truths_dir`."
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

"""
    load_truth(truths_dir, p, structure, degree, signal)

`utriRs` (L × M) of one configuration.  `degree` may be the grid value or the
stored 2m/p, since both give m = round(degree·p/2).
"""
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

"Vertex degrees of the graph whose upper triangle is `col`."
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
    check_bank(truths_dir, p, structure; margin = 0.1)

Check that every stored ground truth has `m_edges` edges, all of magnitude
`signal`, and φ_min(Ω*) > margin.  Prints, per configuration, the mean degree,
the medians over the ground truths of the smallest and largest degree, and the
smallest φ_min(Ω*).  Errors if any ground truth fails.
"""
function check_bank(truths_dir::AbstractString, p::Integer, structure; margin::Float64=0.1)
  file = bank_path(truths_dir, p, structure)
  isfile(file) || error("truths bank not found: $file")
  nbad = 0
  @printf("%s\n  %-17s %7s %7s %8s %8s %10s\n", file, "group", "mean d",
    "|r|", "min deg", "max deg", "min eig Ω")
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
        λ = eigmin(omega_from_utri(col, p))
        emin = min(emin, λ)
        deg = degrees_from_utri(col, p)
        push!(dmin, minimum(deg))
        push!(dmax, maximum(deg))
        if nz != m || !mag_ok || λ ≤ margin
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

median_int(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)

# ---------------------------------------------------------------------
# Ω* = I − R* from a stored column, and a sample of size n from N_p(0, (Ω*)⁻¹)
# ---------------------------------------------------------------------
function omega_from_utri(col::AbstractVector{<:Real}, p::Int)
  Ω = Matrix{Float64}(I, p, p)
  k = 0
  @inbounds for j in 2:p, i in 1:j-1
    k += 1
    Ω[i, j] = -col[k]
    Ω[j, i] = -col[k]
  end
  return Symmetric(Ω)
end

function sample_X(col::AbstractVector{<:Real}, p::Int, n::Int, rng::AbstractRNG)
  Σ = Symmetric(inv(Matrix(omega_from_utri(col, p))))
  return randn(rng, n, p) * cholesky(Σ).U
end
