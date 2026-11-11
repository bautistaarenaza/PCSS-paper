# Figure of the PCSS penalty pen(r, η) and of its derivative, against the
# ℓ1 penalty (η = 0), for two values of γ.  Writes figs/penalty.pdf.
#
#   top row:    pen(r, η) − pen(0, η)
#   bottom row: |∂_r pen(r, η)| / γ   (the probability of the spike)
#   dotted:     r_c(η), where |∂_r pen| = γ/2

import Pkg
Pkg.activate(@__DIR__)

using CairoMakie

set_theme!(theme_latexfonts(); fontsize = 10)

γ̃(γ) = γ / -expm1(-γ)                                   # normalizing constant of the spike
pen(r, η, γ) = -log(η + (1 - η) * γ̃(γ) * exp(-γ * abs(r)))
function dpen(r, η, γ)                                    # |∂_r pen(r, η)|
  a = (1 - η) * γ̃(γ) * exp(-γ * abs(r))
  return γ * a / (η + a)
end
r_c(η, γ) = (log(γ̃(γ)) + log((1 - η) / η)) / γ

γs = [20.0, 100.0]
ηs = [0.01, 0.1, 0.5]
colors = ["#0072B2", "#E69F00", "#009E73"]
rmax = 0.6
r = range(0, rmax; length = 1201)

axkw = (xticksize = 3, yticksize = 3, xtickwidth = 0.5, ytickwidth = 0.5,
  spinewidth = 0.5, xgridvisible = false, ygridvisible = false, xticks = 0:0.2:0.6)

fig = Figure(size = (470, 320))

for (j, γ) in enumerate(γs)
  ax1 = Axis(fig[1, j]; title = L"\gamma = %$(Int(γ))",
    ylabel = j == 1 ? L"\mathrm{pen}(r,\eta) - \mathrm{pen}(0,\eta)" : "",
    xticklabelsvisible = false, axkw...)
  ax2 = Axis(fig[2, j]; xlabel = L"|r|",
    ylabel = j == 1 ? L"|\partial_r \mathrm{pen}(r,\eta)|/\gamma" : "", axkw...)
  linkxaxes!(ax1, ax2)

  # η = 0: the ℓ1 penalty γ|r| (up to a constant), with constant derivative γ
  lines!(ax1, r, γ .* r; color = :black, linestyle = :dash, linewidth = 1, label = L"\eta = 0")
  hlines!(ax2, [1.0]; color = :black, linestyle = :dash, linewidth = 1)

  for (η, c) in zip(ηs, colors)
    lines!(ax1, r, pen.(r, η, γ) .- pen(0, η, γ); color = c, linewidth = 1.2, label = L"\eta = %$η")
    lines!(ax2, r, dpen.(r, η, γ) ./ γ; color = c, linewidth = 1.2)
    vlines!(ax1, [r_c(η, γ)]; color = c, linestyle = :dot, linewidth = 0.8)
    vlines!(ax2, [r_c(η, γ)]; color = c, linestyle = :dot, linewidth = 0.8)
  end

  ηmin = minimum(ηs)
  ylims!(ax1, 0, 1.15 * (pen(rmax, ηmin, γ) - pen(0, ηmin, γ)))
  ylims!(ax2, 0, 1.05)
  xlims!(ax2, 0, rmax)
  j == length(γs) && axislegend(ax1; position = :rb, framevisible = false, labelsize = 9)
end

rowgap!(fig.layout, 6)
colgap!(fig.layout, 12)

outfile = joinpath(@__DIR__, "figs", "penalty.pdf")
mkpath(dirname(outfile))
save(outfile, fig; pt_per_unit = 1)
