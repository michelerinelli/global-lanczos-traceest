# Tr(L^{1/2}) for the usroads-48 graph: Figure 5.2(a) of the paper.

include("../../src/TraceEstimators.jl")
include("../common/problems.jl")
include("../common/benchmark.jl")
include("../common/timing_output.jl")
include("../common/reference.jl")

# ── problem ─────────────────────────────────────────────────────────────────
L = shifted_laplacian(load_matrix("suitesparse/Gleich/usroads-48"), 0.0)
fn = sqrt_fn(0.0)
timing_dir = mkpath(joinpath(@__DIR__, "..", "results", "usroads48_sqrt"))

# ── inner solvers ───────────────────────────────────────────────────────────
maxit = 200             # maximum number of inner Lanczos steps
maxit_mf = 100          # the same for (GL)XTrace and (GL)XNysTrace, limited by memory
QF = (A, f, X, opts) -> global_lanczos(A, f, X, maxit; opts...)   # trace(X' f(A) X)
MF = (A, f, X) -> LanczosMatfun(A, f, X, maxit_mf)   # f(A) X

# ── reference ───────────────────────────────────────────────────────────────
m_ref, s_ref, nbatch_ref, maxit_ref = 15, 16, 200, 200
MFref = (A, f, X) -> LanczosMatfun(A, f, X, maxit_ref)   # about 3 GB of memory
# takes 20-30 min; saved in timing_dir and reused
ref = cached_reference(() -> glxnystrace_reference(L, fn, m_ref, s_ref, MFref; nbatch=nbatch_ref, c=1e-3),
                       joinpath(timing_dir, "reference.txt"))

# ── estimators ──────────────────────────────────────────────────────────────
# samples: budget s, or distance d for probing (Table 5.1)
pow2(a, b) = [2^k for k in a:b]
C = 1e-2                # the factor c in (4.6)
c, tau0 = 1e-2, 1e-2    # c and tau_0 in Algorithm 4.1
nreps = 20

estimators = (;
    GL              = (; method=:global_lanczos, m=13),
    Hutchinson      = (; method=:hutchinson, samples=pow2(3, 9),          C),
    Probing         = (; method=:probing,    samples=collect(1:13),       reltol=1e-7, neighbors=:power),
    XTrace          = (; method=:xtrace,     samples=pow2(3, 7),          c, tau0),
    XNysTrace       = (; method=:xnystrace,  samples=pow2(3, 6),          c, tau0),
    GLHutch_m4      = (; method=:hutchinson, samples=[0; pow2(3, 5)],     m=4, C),
    GLXTrace_m4     = (; method=:xtrace,     samples=[0; pow2(3, 5)],     m=4, c, tau0),
    GLXNysTrace_m4  = (; method=:xnystrace,  samples=[0; pow2(3, 5)],     m=4, c, tau0),
    GLHutch_m13     = (; method=:hutchinson, samples=[0; pow2(3, 8)],     m=13, C),
    GLXTrace_m13    = (; method=:xtrace,     samples=[0; pow2(3, 7)],     m=13, c, tau0),
    GLXNysTrace_m13 = (; method=:xnystrace,  samples=[0; pow2(3, 6)],     m=13, c, tau0),
)

# ── run ─────────────────────────────────────────────────────────────────────
results = run_timing_comparison(L, fn, estimators; QF, MF, nreps, ref.trace_ref, ref.err_ref,
                                plot_file=joinpath(timing_dir, "timing.pdf"))
export_timing(results, timing_dir)

println("Press Enter to close...")
readline()
