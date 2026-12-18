# Output of run_timing_comparison: a plot, and the data files for pgfplots.

using Plots

# Colour and marker per method, as in the paper
const STYLES = (; global_lanczos=("#000000", :circle), hutchinson=("#D55E00", :rect), xtrace=("#0072B2", :utriangle),
                xnystrace=("#009E73", :diamond), probing=("#CC79A7", :pentagon))

# Mean relative error vs mean CPU time, saved to `filename` if given. Hybrids: solid lines, open markers;
# other estimators: dashed lines, filled markers
function plot_timing(stats, estimators; filename=nothing)
    plt = plot(; xscale=:log10, yscale=:log10, xlabel="CPU time (s)", ylabel="Relative error",
               legend=:bottomleft, size=(680, 480), framestyle=:box, legendfontsize=8)
    labels = String[]
    for (name, s) in pairs(stats)
        est = estimators[name]
        hybrid = haskey(est, :m) && est.method != :global_lanczos
        color, marker = STYLES[est.method]
        label = replace(string(name), r"_m\d+$" => "")      # <name>_m3 and <name>_m7 share one legend entry
        plot!(plt, s.time, s.relerr_mean; color, marker, markersize=4.5, linewidth=1.5, linestyle=hybrid ? :solid : :dash,
              markercolor=hybrid ? :white : color, markerstrokecolor=color, label=label in labels ? "" : label)
        push!(labels, label)
    end
    display(plt)
    filename !== nothing && savefig(plt, filename)
end

"""
    export_timing(results, dir)

Write to `dir`, as whitespace-separated columns with a header row:

- `<name>.dat`, per estimator: mean time, median relative error (`relerr`) with its quartiles, and mean relative error for every budget.
- `<name>_runs.dat`, per estimator: every run.
- `info.txt`: the reference trace, the number of repetitions and the estimators.
"""
function export_timing(results, dir)
    mkpath(dir)
    writedat(file, header, rows) = open(joinpath(dir, file), "w") do io
        println(io, header)
        foreach(row -> println(io, join(row, ' ')), rows)
    end
    for (name, s) in pairs(results.stats)
        writedat("$name.dat", "samples time relerr relerr_q25 relerr_q75 relerr_mean",
                 zip(s.samples, s.time, s.relerr, s.relerr_q25, s.relerr_q75, s.relerr_mean))
        writedat("$(name)_runs.dat", "rep samples time relerr estimate",
                 ((r, s.samples[k], s.time_all[r, k], s.err_all[r, k], s.est_all[r, k])
                  for k in eachindex(s.samples) for r in axes(s.err_all, 1)))
    end
    open(joinpath(dir, "info.txt"), "w") do io
        println(io, "trace_ref = ", results.trace_ref, "\nerr_ref   = ", results.err_ref, "\nnreps     = ", results.nreps)
        println(io, "defaults  = ", DEFAULTS, "  (parameters not set below)")
        foreach(((name, est),) -> println(io, name, " = ", est), pairs(results.estimators))
    end
end
