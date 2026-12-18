# Timing of the estimators of trace(f(A)): relative error vs CPU time.
#   Pure estimators:   global Lanczos (full-size), Hutchinson, stochastic probing, XTrace, XNysTrace
#   Hybrid estimators: GLHutch, GLXTrace, GLXNysTrace 

using Logging

# ── Timing ──────────────────────────────────────────────────────────────────

# (g(), seconds), after a garbage collection
function timed(g)
    GC.gc()
    t = time_ns()
    y = g()
    return y, (time_ns() - t) / 1e9
end

# Mean time, and mean and median relative error (with quartiles), per column of nreps x ns matrices
function summarize(samples, time_all, est_all, trace_ref)
    err_all = abs.((est_all .- trace_ref) ./ trace_ref)
    q(p) = [quantile(x, p) for x in eachcol(err_all)]
    return (; samples, time=mean.(eachcol(time_all)), relerr_mean=mean.(eachcol(err_all)),
            relerr=median.(eachcol(err_all)), relerr_q25=q(0.25), relerr_q75=q(0.75), time_all, err_all, est_all)
end

# Run the estimator nreps times for every s in samples; t0 is added to the times
function benchmark(estimator, samples, nreps, trace_ref; t0=0.0)
    estimator(minimum(filter(>(0), samples)))       # JIT warm-up
    time_all = zeros(nreps, length(samples))
    est_all = zeros(nreps, length(samples))
    for r in 1:nreps, (k, s) in enumerate(samples)
        est_all[r, k], time_all[r, k] = timed(() -> estimator(s))
    end
    return summarize(samples, t0 .+ time_all, est_all, trace_ref)
end

# One global Lanczos run of m steps
function benchmark_global_lanczos(A, fn, m)
    with_logger(NullLogger()) do        # JIT warm-up
        fullsize_global_lanczos(A, fn.f, 1; fn.radau_node, fn.gm_quad)
    end
    GC.gc()
    res = fullsize_global_lanczos(A, fn.f, m; fn.radau_node, fn.gm_quad)
    return (; res.psi, time=res.times)
end


# ── Estimators ──────────────────────────────────────────────────────────────
# Parameters an estimator does not set itself. Hutchinson: inner tolerance C/sqrt(s), see (4.6);
# probing: inner tolerance reltol, neighbors (see stoch_probing); XTrace, XNysTrace: c, tau0, see (4.7)
const DEFAULTS = (; C=1e-2, reltol=1e-7, neighbors=:power, c=1e-2, tau0=1e-2)

hutch_opts(est, fn, s) = (; fn.radau_node, reltol=est.C / sqrt(s))

# Estimate of trace(f(A)) from budget s
function pure_estimate(est, A, fn, s, QF, MF)
    est.method == :hutchinson && return hutchinson(A, fn.f, s, QF, hutch_opts(est, fn, s))
    est.method == :probing    && return stoch_probing(A, fn.f, s, QF, (; fn.radau_node, est.reltol); est.neighbors)
    est.method == :xtrace     && return xtrace(A, fn.f, s, MF; est.c, est.tau0).estimate
    # optional est.f, est.offset: trace(fn.f(A)) = offset + trace(est.f(A)), e.g. a semidefinite est.f
    est.method == :xnystrace  && return get(est, :offset, 0.0) +
                                        xnystrace(A, get(est, :f, fn.f), s, MF; est.c, est.tau0).estimate
    error("unknown method $(est.method)")
end

# Hybrid estimate: the global Lanczos estimate in `GL_state` plus a correction from budget s
function corrected_estimate(est, A, fn, GL_state, s, QF, MF)
    s == 0 && return GL_state.estimate
    est.method == :hutchinson && return glhutch(A, GL_state, s, QF, hutch_opts(est, fn, s))
    est.method == :xtrace     && return glxtrace(A, GL_state, s, MF; est.c, est.tau0).estimate
    est.method == :xnystrace  && return glxnystrace(A, GL_state, s, MF; est.c, est.tau0).estimate
    error("unknown method $(est.method)")
end


# ── Experiment ──────────────────────────────────────────────────────────────

"""
Time every estimator in `estimators` against `trace_ref` (with absolute error estimate `err_ref`),
`nreps` runs per budget. The times of a hybrid include its global Lanczos steps.

- `estimators`: NamedTuple of `name = (; method, parameters...)`, unset parameters from `DEFAULTS`:
  - `method=:global_lanczos, m`: m steps of global Lanczos;
  - `method=:hutchinson`, `:xtrace` or `:xnystrace`, `samples`: the budgets s; with `m`, a hybrid:
    the correction after m steps of global Lanczos;
  - `method=:probing, samples`: the distances d of the coloring.
- `QF(A, f, X, opts)` ~ trace(X' f(A) X), for Hutchinson and probing: global Lanczos, at most `maxit` steps.
- `MF(A, f, X)`: solver for f(A) X, for (GL)XTrace and (GL)XNysTrace: Lanczos, at most `maxit_mf` steps.
"""
function run_timing_comparison(A, fn, estimators; trace_ref, err_ref=0.0, nreps=5, seed=1, plot_file=nothing,
                               maxit=200, maxit_mf=maxit,
                               QF=(A, f, X, opts) -> global_lanczos(A, f, X, maxit; opts...),
                               MF=(A, f, X) -> LanczosMatfun(A, f, X, maxit_mf))
    A = sparse(Symmetric(A))
    @printf("Reference: trace %.12e, relative error %.3e\n", trace_ref, err_ref / abs(trace_ref))

    m_max = maximum(est -> get(est, :m, 0), estimators)     # 0: only pure estimators, no global Lanczos
    gl = m_max > 0 ? benchmark_global_lanczos(A, fn, m_max) : nothing
    GL_states = Dict{Int, Any}()                    # global Lanczos state per m, shared by hybrids

    function run_estimator(name, params)
        @printf("\n%s %s\n", name, params)
        est = merge(DEFAULTS, params)
        Random.seed!(seed)
        if est.method == :global_lanczos
            res = summarize(1:est.m, gl.time[1:est.m]', gl.psi[1:est.m]', trace_ref)
        elseif haskey(est, :m)      # hybrid
            GL_state = get!(() -> fullsize_global_lanczos(A, fn.f, est.m; fn.radau_node, fn.gm_quad), GL_states, est.m)
            res = benchmark(s -> corrected_estimate(est, A, fn, GL_state, s, QF, MF), est.samples, nreps, trace_ref;
                            t0=gl.time[est.m])
        else
            res = benchmark(s -> pure_estimate(est, A, fn, s, QF, MF), est.samples, nreps, trace_ref)
        end
        for k in eachindex(res.samples)
            @printf("%5d: time %.3e s, mean rel err %.3e\n", res.samples[k], res.time[k], res.relerr_mean[k])
        end
        return res
    end

    names = keys(estimators)
    stats = NamedTuple{names}(Tuple(run_estimator(name, estimators[name]) for name in names))

    results = (; trace_ref, err_ref, estimators, nreps, stats)
    plot_timing(stats, estimators; filename=plot_file)
    return results
end
