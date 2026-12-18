# Tr(exp(0.3 A)) for the bcsstk29 graph: Figure 5.1(a) and (c) of the paper.

include("../../src/TraceEstimators.jl")
include("../common/problems.jl")
include("../common/benchmark.jl")
include("../common/timing_output.jl")
include("../common/spectra.jl")

# ── what to run ─────────────────────────────────────────────────────────────
do_timing  = true       # Figure 5.1(c), slow
do_spectra = true       # Figure 5.1(a)

# ── problem ─────────────────────────────────────────────────────────────────
A = adjacency(load_matrix("suitesparse/HB/bcsstk29"))
ev = eigvals(Symmetric(Matrix(A)))   # dense
lmin, lmax = ev[1], ev[end]
beta = 0.3
fn = estrada_fn(lmin, lmax; beta)
trace_ref = sum(fn.f, ev)

# ── inner solvers ───────────────────────────────────────────────────────────
maxit = 200             # maximum number of inner Lanczos steps
QF = (A, f, X, opts) -> global_lanczos(A, f, X, maxit; opts...)   # trace(X' f(A) X)
MF = (A, f, X) -> LanczosMatfun(A, f, X, maxit)   # f(A) X

# ── estimators ──────────────────────────────────────────────────────────────
# samples: budget s, or distance d for probing (Table 5.1)
pow2(a, b) = [2^k for k in a:b]
C = 1e-2                # the factor c in (4.6)
c, tau0 = 1e-2, 1e-2    # c and tau_0 in Algorithm 4.1

estimators = (;
    GL             = (; method=:global_lanczos, m=7),
    Hutchinson     = (; method=:hutchinson, samples=pow2(3, 11),         C),
    Probing        = (; method=:probing,    samples=collect(1:8),        reltol=1e-10, neighbors=:power),
    XTrace         = (; method=:xtrace,     samples=pow2(3, 9),          c, tau0),
    XNysTrace      = (; method=:xnystrace,  samples=pow2(3, 9),          c, tau0),
    GLHutch_m5    = (; method=:hutchinson, samples=[0; pow2(3, 8)],     m=5, C),
    GLXTrace_m5    = (; method=:xtrace,     samples=[0; pow2(3, 6)],     m=5, c, tau0),
    GLXNysTrace_m5 = (; method=:xnystrace,  samples=[0; pow2(3, 7)],     m=5, c, tau0),
    GLHutch_m7     = (; method=:hutchinson, samples=[0; pow2(3, 10)],    m=7, C),
    GLXTrace_m7    = (; method=:xtrace,     samples=[0; pow2(3, 8)],     m=7, c, tau0),
    GLXNysTrace_m7 = (; method=:xnystrace,  samples=[0; pow2(3, 8)],     m=7, c, tau0),
)

# ── run ─────────────────────────────────────────────────────────────────────
if do_timing
    timing_dir = mkpath(joinpath(@__DIR__, "..", "results", "bcsstk29_exp_beta_0.3_paper_20"))
    results = run_timing_comparison(A, fn, estimators; QF, MF, nreps=20, trace_ref,
                                    plot_file=joinpath(timing_dir, "timing.pdf"))
    export_timing(results, timing_dir)
end

if do_spectra
    run_spectra(A, fn, 7, "bcsstk29_spectra/exp"; ev,
                description="HB/bcsstk29 adjacency (no self-loops), f = exp($(beta) x)")
end

println("Press Enter to close...")
readline()
