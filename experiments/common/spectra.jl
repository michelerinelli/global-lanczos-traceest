# Spectra of f(A) and of the error matrix M = n p_m(A)^2 g_m(A), from a dense eigendecomposition of A.

using Plots

"""
    run_spectra(A, fn, m, name; description="", ev=eigvals(Symmetric(Matrix(A))))

Write the eigenvalues of f(A) (f.dat) and of M after `m` global Lanczos steps (pm2gm.dat), sorted by
decreasing absolute value, with a plot and info.txt, to results/<name>/. `ev`: the eigenvalues of A.
"""
function run_spectra(A, fn, m, name; description="", ev=eigvals(Symmetric(Matrix(A))))
    n = length(ev)
    GL = fullsize_global_lanczos(sparse(Symmetric(A)), fn.f, m; fn.radau_node, fn.gm_quad)
    f = fn.f.(ev)
    M = n .* _pm_product(Diagonal(ev), GL.pm, ones(n)) .^ 2 .* GL.gm.(ev)
    check = "trace(M) = $(sum(M)), trace(f(A)) - psi_m = $(sum(f) - GL.estimate)"      # should be equal
    println(check)

    dir = mkpath(normpath(joinpath(@__DIR__, "..", "results", name)))
    plt = plot(; yscale=:log10, xlabel="k", ylabel="|λ_k| / |λ_1|", legend=:bottomleft, framestyle=:box)
    for (label, λ) in ("f" => f, "pm2gm" => M)
        y = sort(filter(!iszero, λ); by=abs, rev=true)
        plot!(plt, abs.(y) ./ abs(y[1]); label)
        open(joinpath(dir, "$label.dat"), "w") do io
            println(io, "k abs abs_normalized value")
            foreach(((k, v),) -> println(io, join((k, abs(v), abs(v) / abs(y[1]), v), ' ')), enumerate(y))
        end
    end
    display(plt)
    savefig(plt, joinpath(dir, "spectra.pdf"))
    write(joinpath(dir, "info.txt"), "$description\nn = $n\nm = $m\neig(A) in [$(minimum(ev)), $(maximum(ev))]\n$check\n")
    println("Wrote spectra to ", dir)
end
