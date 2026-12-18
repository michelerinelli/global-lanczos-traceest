# Reference traces for matrices too large for a dense eigendecomposition. Each returns
# (; trace_ref, err_ref), with err_ref an absolute error (estimate). 

"""
    cached_reference(compute, file)

The reference `compute()`, saved in `file` and read from it on later runs (delete `file` to recompute).
"""
function cached_reference(compute, file)
    if isfile(file)
        kv = Dict(strip(k) => parse(Float64, v) for (k, v) in split.(filter(!isempty, readlines(file)), '='))
        @printf("Reference read from %s\n", file)
        return (; trace_ref=kv["trace_ref"], err_ref=kv["err_ref"])
    end
    ref, t = timed(compute)
    @printf("Reference computed in %.1f s: trace %.16e, relative error %.3e\n",
            t, ref.trace_ref, ref.err_ref / abs(ref.trace_ref))
    mkpath(dirname(file))
    open(file, "w") do io
        @printf(io, "trace_ref = %.17e\nerr_ref = %.17e\n", ref.trace_ref, ref.err_ref)
    end
    return ref
end

"""
    trace_inv_cholesky(A)

trace(A^{-1}), exact, from a sparse Cholesky factorization of the PSD `A`.
"""
function trace_inv_cholesky(A)
    F = cholesky(sparse(Symmetric(A)))
    n = size(A, 1)
    t = 0.0
    for J in Iterators.partition(1:n, 256)          # 256 right-hand sides per solve
        E = zeros(n, length(J))
        foreach(k -> E[J[k], k] = 1.0, eachindex(J))
        X = F \ E
        t += sum(k -> X[J[k], k], eachindex(J))
    end
    return (; trace_ref=t, err_ref=0.0)
end

"""
    gl_reference(A, fn, m_ref)

`m_ref` steps of full-size global Lanczos, with the Gauss / Gauss-Radau gap as error. Only for f for
which it converges before the fill-in of p_m(A) gets too large (e.g. exp).
"""
function gl_reference(A, fn, m_ref)
    gl = fullsize_global_lanczos(sparse(Symmetric(A)), fn.f, m_ref; fn.radau_node, fn.gm_quad)
    return (; trace_ref=gl.estimate, err_ref=gl.gr_gap[end] * abs(gl.estimate))
end

"""
    glxnystrace_reference(A, fn, m_ref, s, MF; nbatch=1, c=1e-2)

GLXNysTrace: `m_ref` global Lanczos steps, plus the mean of `nbatch` corrections with `s` matvecs each.
Needs f^(2m) of constant sign (e.g. log, -x log x, sqrt x). `MF = LanczosMatfun` stores n x s x (inner
steps) numbers, for any `nbatch`.
"""
function glxnystrace_reference(A, fn, m_ref, s, MF; nbatch=1, c=1e-2)
    A = sparse(Symmetric(A))
    Random.seed!(1)
    gl = fullsize_global_lanczos(A, fn.f, m_ref; fn.radau_node, fn.gm_quad)
    GC.gc()                             # free the sparse p_j(A) of the full-size GL
    refs = [glxnystrace(A, gl, s, MF; c) for _ in 1:nbatch]
    est = mean(r.estimate for r in refs)
    err = sqrt(sum(r.err^2 for r in refs)) / nbatch
    @printf("  reference: GL(%d) %.15e, correction %.6e +- %.2e\n", m_ref, gl.estimate, est - gl.estimate, err)
    return (; trace_ref=est, err_ref=err)
end
