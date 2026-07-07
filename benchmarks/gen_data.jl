# =====================================================================
# gen_data.jl — end-to-end data generation for the structure comparison.
#
#   1. build_truths()    : structured ground-truth precisions (torus vs ER,
#                          matched on degree & signal) -> truths/p_<p>_<structure>.h5
#   2. build_datasets()  : Gaussian samples X (rows ~ N(0, Θ⁻¹)) drawn from
#                          every stored truth replicate -> data/p_<p>_<structure>.h5
#
# Storage mirrors gen_structures.jl: TWO HDF5 files per dimension p (one per
# structure), one content-addressed group per configuration.  A dataset group
# reuses the truth's key with an appended sample size, e.g.
#   truth group  "m0000128_s01000"
#   data  group  "m0000128_s01000_n00000256"
# so a dataset is trivially traceable to the truth it came from.  Dataset
# replicate m is sampled from truth replicate m (column m of utriRs), so X
# and its ground-truth partial correlations are paired by index.
#
# Reproducible: truths use gen_structures' base_seed; sampling uses a
# separate DATA_SEED stream keyed by (p, structure, m_edges, signal, n, rep).
#
# Usage:
#   julia gen_data.jl                      # runs the whole pipeline
#   include("gen_data.jl"); build_truths(); build_datasets()   # interactive
# =====================================================================

include("structures.jl")            # brings in LinearAlgebra, Random, HDF5, Printf
# and sensible_grid / generate_structure_bank /
# cfg_key / theta_from_utri / sample_X, etc.

# ---- configuration ---------------------------------------------------
const DIMS = [64]             # dimensions p to generate
const M = 2^4                 # replicates per (structure, degree, signal)
const TRUTHS_DIR = "truths/"
const DATA_DIR = "data/"
const TRUTH_SEED = 0x5712              # = generate_structure_bank default base_seed
const DATA_SEED = 0xD47A              # independent stream for sampling X

# sample-size ladder: powers of two from p/16 to 16p
sample_sizes(p::Integer) = 2 .^ ((round(Int, log2(p))-4):(round(Int, log2(p))+4))

# ---- 1. ground truths ------------------------------------------------
function build_truths(; dims=DIMS, M::Int=M, truths_dir=TRUTHS_DIR,
  base_seed::Integer=TRUTH_SEED, overwrite::Bool=false)
  for p in dims
    generate_structure_bank(p; grid=sensible_grid(p), M=M,
      truths_dir=truths_dir, base_seed=base_seed,
      overwrite=overwrite)
  end
  return nothing
end

# ---- 2. datasets -----------------------------------------------------
function build_datasets(; dims=DIMS, truths_dir=TRUTHS_DIR, data_dir=DATA_DIR,
  N=sample_sizes, data_seed::Integer=DATA_SEED,
  compress::Int=4, overwrite::Bool=false)
  mkpath(data_dir)
  tfiles = sort(filter(s -> startswith(s, "p_") && endswith(s, ".h5"), readdir(truths_dir)))
  dims === nothing || (tfiles = filter(f -> file_dim(f) in Set(dims), tfiles))
  isempty(tfiles) && error("no truths files in $truths_dir — run build_truths() first")
  for f in tfiles                          # one truths file per (p, structure)
    tfile = joinpath(truths_dir, f)
    dfile = joinpath(data_dir, f)        # mirror the basename into data/
    h5open(tfile, "r") do tin
      h5open(dfile, "cw") do dout
        for g in keys(tin)                       # g = truth cfg_key
          a = attributes(tin[g])
          structure = read(a["structure"])
          signal = read(a["signal"])
          m_edges = read(a["m_edges"])
          degree = read(a["degree"])
          hval = read(a["h"])
          Mt = read(a["M"])
          p = read(a["p"])
          ns = N isa Function ? N(p) : N
          utriRs = read(tin[g]["utriRs"])       # L × Mt

          # Cholesky factor of Σ = Θ⁻¹ once per truth replicate (reused over n)
          U = Vector{Matrix{Float64}}(undef, Mt)
          for rep in 1:Mt
            Θ = theta_from_utri(view(utriRs, :, rep), p)
            U[rep] = Matrix(cholesky(Symmetric(inv(Matrix(Θ)))).U)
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
              # chunk per replicate slice; shuffle improves deflate on floats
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

# ---- read-back helpers ----------------------------------------------
"List every stored dataset across all p_<p>_<structure>.h5 files in `data_dir`."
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

"Load the data array Xs (n × p × M) for one (structure, degree, signal, n)."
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

# ---- run -------------------------------------------------------------
function main(; compress::Int=4, overwrite::Bool=false)
  build_truths(; overwrite=overwrite)
  build_datasets(; compress=compress, overwrite=overwrite)
end

if abspath(PROGRAM_FILE) == @__FILE__
  main()
end

