# =====================================================================
# make_figures.jl — every figure and table of the paper that is produced by
# code, and the numbers quoted in the simulations section, in the order in
# which they first appear in the paper (`overview` and `pr` also make the
# figures of the appendix).
#
#   step        output                                           script
#   thresholds  table of thresholds (printed)                    tab_thresholds.jl
#   overview    figs/overview_<model>_d<⟨d⟩>_r<r*>.pdf (6)       fig_overview.jl
#   pr          figs/pr_main_d2.pdf, figs/pr_main_d17p5.pdf      fig_pr_main.jl
#   gamma       figs/gamma_forest_n64_p256_q0.05.pdf             fig_gamma_forest.jl
#   gamma_m     figs/gamma_m_p256_q0.05.pdf                      fig_gamma_m.jl
#   truths      figs/truths_d17p5.pdf                            fig_truths.jl
#   table       benchmarks/pr_table.csv                          benchmarks/pr_table.jl
#   numbers     numbers of the simulations section (printed)     benchmarks/paper_numbers.jl
#
# `truths` needs benchmarks/truths/, and `overview`, `pr` and `table` also
# need benchmarks/estimations/.  A step whose input is missing is skipped with
# a message.  `numbers` reads benchmarks/pr_table.csv, which ships with the
# code, so it runs even without the estimations.
#
# Each script is loaded into its own module, since the scripts define
# constants with the same names and different values.
#
# Usage:
#   julia make_figures.jl                    # every step
#   julia make_figures.jl overview pr        # only these steps
# =====================================================================

import Pkg
Pkg.activate(@__DIR__)

using Printf

const ROOT = @__DIR__
const TRUTHS_DIR = joinpath(ROOT, "benchmarks", "truths")
const EST_DIR = joinpath(ROOT, "benchmarks", "estimations")

# (model, ⟨d⟩, r*) of the overview figures, as in their captions; the nearest
# stored r* is used
const OVERVIEWS = [
  ("er", 17.5, 0.1053),       # main text
  ("er", 2.0, 0.2253),        # supplement
  ("torus", 2.0, 0.2253),
  ("pa", 2.0, 0.1409),
  ("torus", 17.5, 0.1053),
  ("pa", 17.5, 0.0822),
]

# the script `file` (relative to ROOT), loaded into a fresh module
function load(file)
  m = Module(Symbol("Script_", splitext(basename(file))[1]))   # not the name of its function
  Base.include(m, joinpath(ROOT, file))
  return m
end

# call `f` of module `m`, defined after this function was compiled
call(m, f, args...; kw...) =
  Base.invokelatest(Base.invokelatest(getglobal, m, f), args...; kw...)

has_h5(dir) = isdir(dir) && any(endswith(".h5"), readdir(dir))

const STEPS = [
  (:thresholds, nothing, () -> call(load("tab_thresholds.jl"), :tab_thresholds)),
  (:overview, [TRUTHS_DIR, EST_DIR], () -> begin
    m = load("fig_overview.jl")
    for (s, d, r) in OVERVIEWS
      call(m, :fig_overview; structure=s, degree=d, signal=r)
    end
  end),
  (:pr, [TRUTHS_DIR, EST_DIR], () -> call(load("fig_pr_main.jl"), :fig_pr_main)),
  (:gamma, nothing, () -> call(load("fig_gamma_forest.jl"), :fig_gamma_forest, 64, 256; q=0.05)),
  (:gamma_m, nothing, () -> call(load("fig_gamma_m.jl"), :fig_gamma_m, 256; q=0.05)),
  (:truths, [TRUTHS_DIR], () -> call(load("fig_truths.jl"), :fig_truths; degree=17.5)),
  (:table, [TRUTHS_DIR, EST_DIR], () -> call(load("benchmarks/pr_table.jl"), :pr_table)),
  (:numbers, nothing, () -> call(load("benchmarks/paper_numbers.jl"), :paper_numbers)),
]

function make_figures(names=first.(STEPS))
  unknown = setdiff(Symbol.(names), first.(STEPS))
  isempty(unknown) || error("unknown step(s) $(join(unknown, ", ")); steps: $(join(first.(STEPS), ", "))")
  for (name, needs, run) in STEPS
    name in Symbol.(names) || continue
    println("\n", "="^72, "\n", name, "\n", "="^72)
    missing_dirs = needs === nothing ? String[] : filter(!has_h5, needs)
    if !isempty(missing_dirs)
      println("skipped: no .h5 files in ", join(missing_dirs, ", "))
      continue
    end
    t = @elapsed run()
    @printf("%s done in %.1f s\n", name, t)
  end
  return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
  isempty(ARGS) ? make_figures() : make_figures(ARGS)
end
