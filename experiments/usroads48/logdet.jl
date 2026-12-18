# log det(L_nu) for the usroads-48 graph: Figure 5.2(d) of the paper. A below is L_nu.

include("../../src/TraceEstimators.jl")
include("../common/problems.jl")
include("../common/benchmark.jl")
include("../common/timing_output.jl")

# ── problem ─────────────────────────────────────────────────────────────────
shift = 0.1
A = shifted_laplacian(load_matrix("suitesparse/Gleich/usroads-48"), shift)
fn = logdet_fn(shift)
timing_dir = mkpath(joinpath(@__DIR__, "..", "results", "usroads48_logdet_paper"))

# ── inner solvers ───────────────────────────────────────────────────────────
maxit = 200             # maximum number of inner Lanczos steps
maxit_mf = 100          # the same for (GL)XTrace and (GL)XNysTrace, limited by memory
QF = (A, f, X, opts) -> global_lanczos(A, f, X, maxit; opts...)   # trace(X' f(A) X)
MF = (A, f, X) -> LanczosMatfun(A, f, X, maxit_mf)   # f(A) X

# ── reference ───────────────────────────────────────────────────────────────
trace_ref = logdet(cholesky(sparse(Symmetric(A))))

# ── estimators ──────────────────────────────────────────────────────────────
# samples: budget s, or distance d for probing (Table 5.1)
pow2(a, b) = [2^k for k in a:b]
C = 1e-2                # the factor c in (4.6)
c, tau0 = 1e-2, 1e-2    # c and tau_0 in Algorithm 4.1

estimators = (;
    GL              = (; method=:global_lanczos, m=13),
    Hutchinson      = (; method=:hutchinson, samples=pow2(3, 9),          C),
    Probing         = (; method=:probing,    samples=collect(1:13),       reltol=1e-7, neighbors=:power),
    XTrace          = (; method=:xtrace,     samples=pow2(3, 7),          c, tau0),
    # applied to log(A / shift), see Section 5
    XNysTrace       = (; method=:xnystrace,  samples=pow2(3, 6),          c, tau0,
                         f=x -> log(x / shift), offset=size(A, 1) * log(shift)),
    GLHutch_m4      = (; method=:hutchinson, samples=[0; pow2(3, 7)],     m=4, C),
    GLXTrace_m4     = (; method=:xtrace,     samples=[0; pow2(3, 6)],     m=4, c, tau0),
    GLXNysTrace_m4  = (; method=:xnystrace,  samples=[0; pow2(3, 6)],     m=4, c, tau0),
    GLHutch_m13     = (; method=:hutchinson, samples=[0; pow2(3, 9)],     m=13, C),
    GLXTrace_m13    = (; method=:xtrace,     samples=[0; pow2(3, 7)],     m=13, c, tau0),
    GLXNysTrace_m13 = (; method=:xnystrace,  samples=[0; pow2(3, 7)],     m=13, c, tau0),
)

# ── run ─────────────────────────────────────────────────────────────────────
results = run_timing_comparison(A, fn, estimators; QF, MF, nreps=20, trace_ref,
                                plot_file=joinpath(timing_dir, "timing.pdf"))
export_timing(results, timing_dir)

println("Press Enter to close...")
readline()
