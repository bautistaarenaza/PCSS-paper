# =====================================================================
# gen_data.jl — ground truths and samples for the simulation experiments.
#
#   1. build_truths()    ground truths  -> truths/p_<p>_<structure>.h5
#   2. check_truths()    checks every stored ground truth
#   3. build_datasets()  samples from N_p(0, (Ω*)⁻¹) -> data/p_<p>_<structure>.h5
#
# Torus and Erdős–Rényi share the magnitudes r*, and preferential attachment
# has its own (STRUCTURE_GROUPS).
#
# A dataset group is named after its ground-truth group plus n, e.g.
#   truths  "m0000128_s01000"
#   data    "m0000128_s01000_n00000256"
# and dataset replicate m is drawn from ground truth m.
#
# Ground truths use TRUTH_SEED and samples use DATA_SEED, each hashed with the
# configuration and the replicate.
#
# Only the conditions of the paper are generated: ⟨d⟩ ∈ DEGREES and n = 2^k p
# for k = −3, …, 4.
#
# Usage:
#   julia gen_data.jl
#   include("gen_data.jl"); build_truths(); check_truths(); build_datasets()
# =====================================================================

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
include("structures.jl")

const DIMS = [256]
const DEGREES = [2.0, 17.5]        # mean degrees ⟨d⟩
const STRUCTURE_GROUPS = [(:torus, :er), (:pa,)]
const N_TRUTHS = 2^4               # ground truths per (structure, degree, magnitude)
const TRUTHS_DIR = joinpath(@__DIR__, "truths")
const DATA_DIR = joinpath(@__DIR__, "data")
const TRUTH_SEED = 0x5712
const DATA_SEED = 0xD47A

# n = 2^k p for k = −3, …, 4
sample_sizes(p::Integer) = 2 .^ ((round(Int, log2(p))-3):(round(Int, log2(p))+4))

# ---- ground truths ----------------------------------------------------
function build_truths(; dims=DIMS, degrees=DEGREES, groups=STRUCTURE_GROUPS, M::Int=N_TRUTHS,
  truths_dir=TRUTHS_DIR, base_seed::Integer=TRUTH_SEED, overwrite::Bool=false)
  for p in dims, group in groups
    generate_structure_bank(p; grid=sensible_grid(p; degrees=degrees, structures=group),
      structures=group, M=M, truths_dir=truths_dir, base_seed=base_seed,
      overwrite=overwrite)
  end
  return nothing
end

"Run check_bank on every truths file.  Errors if any ground truth fails."
function check_truths(; dims=DIMS, groups=STRUCTURE_GROUPS, truths_dir=TRUTHS_DIR)
  for p in dims, group in groups, s in group
    check_bank(truths_dir, p, s)
  end
  return nothing
end

# ---- samples ----------------------------------------------------------
function build_datasets(; dims=DIMS, truths_dir=TRUTHS_DIR, data_dir=DATA_DIR,
  N=sample_sizes, data_seed::Integer=DATA_SEED,
  compress::Int=4, overwrite::Bool=false)
  mkpath(data_dir)
  tfiles = sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(truths_dir)))
  dims === nothing || (tfiles = filter(f -> file_dim(f) in Set(dims), tfiles))
  isempty(tfiles) && error("no truths files in $truths_dir — run build_truths() first")
  for f in tfiles
    tfile = joinpath(truths_dir, f)
    dfile = joinpath(data_dir, f)
    h5open(tfile, "r") do tin
      h5open(dfile, "cw") do dout
        for g in keys(tin)
          a = attributes(tin[g])
          structure = read(a["structure"])
          signal = read(a["signal"])
          m_edges = read(a["m_edges"])
          degree = read(a["degree"])
          hval = read(a["h"])
          Mt = read(a["M"])
          p = read(a["p"])
          ns = N isa Function ? N(p) : N
          utriRs = read(tin[g]["utriRs"])

          # upper Cholesky factor of Σ* = (Ω*)⁻¹, shared by all n
          U = Vector{Matrix{Float64}}(undef, Mt)
          for rep in 1:Mt
            Ω = omega_from_utri(view(utriRs, :, rep), p)
            U[rep] = Matrix(cholesky(Symmetric(inv(Matrix(Ω)))).U)
          end

          for n in ns
            dg = g * @sprintf("_n%08d", n)
            if haskey(dout, dg)
              overwrite ? delete_object(dout, dg) :
              (@info "skip (exists)" p structure signal n; continue)
            end
            @info "sampling" p structure degree signal n M = Mt
            Xs = zeros(Float64, n, p, Mt)
            for rep in 1:Mt
              seed = hash((data_seed, p, structure, m_edges,
                round(Int, signal * 1e4), n, rep))
              Xs[:, :, rep] = randn(MersenneTwister(seed), n, p) * U[rep]
            end
            grp = create_group(dout, dg)
            if compress > 0
              grp["Xs", chunk=(n, p, 1), shuffle=true,
                deflate=compress] = Xs
            else
              grp["Xs"] = Xs
            end
            b = attributes(grp)
            b["structure"] = structure
            b["p"] = p
            b["n"] = n
            b["degree"] = degree
            b["signal"] = signal
            b["h"] = hval
            b["m_edges"] = m_edges
            b["M"] = Mt
            b["data_seed"] = Int(data_seed)
            b["truth_group"] = g
            b["compress"] = compress
          end
        end
      end
    end
  end
  return nothing
end

# ---- read-back helpers ------------------------------------------------
"List every stored dataset in `data_dir`."
function read_data_manifest(data_dir=DATA_DIR)
  rows = NamedTuple[]
  for f in sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(data_dir)))
    h5open(joinpath(data_dir, f), "r") do fid
      for g in keys(fid)
        a = attributes(fid[g])
        push!(rows, (; file=f, group=g,
          structure=read(a["structure"]), p=read(a["p"]),
          degree=read(a["degree"]), signal=read(a["signal"]),
          n=read(a["n"]), m_edges=read(a["m_edges"]),
          M=read(a["M"])))
      end
    end
  end
  return rows
end

"Samples Xs (n × p × M) of one (structure, degree, signal, n)."
function load_data(data_dir, p::Integer, structure::Symbol, degree::Real,
  signal::Real, n::Integer)
  L = p * (p - 1) ÷ 2
  m = clamp(round(Int, degree * p / 2), 0, L)
  g = cfg_key(m, signal) * @sprintf("_n%08d", n)
  h5open(bank_path(data_dir, p, structure), "r") do fid
    haskey(fid, g) || error("dataset $g not found")
    return read(fid[g]["Xs"])
  end
end

# ---- run --------------------------------------------------------------
function main(; compress::Int=4, overwrite::Bool=false)
  build_truths(; overwrite=overwrite)
  check_truths()
  build_datasets(; compress=compress, overwrite=overwrite)
end

if abspath(PROGRAM_FILE) == @__FILE__
  main()
end
