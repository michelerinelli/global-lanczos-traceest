# Tr(exp(A)) for the usroads-48 graph: Figure 5.2(c) of the paper.

include("../../src/TraceEstimators.jl")
include("../common/problems.jl")
include("../common/benchmark.jl")
include("../common/timing_output.jl")
include("../common/reference.jl")

# ── problem ─────────────────────────────────────────────────────────────────
A = Float64.(adjacency(load_matrix("suitesparse/Gleich/usroads-48")))
lmin = real(eigs(A; nev=1, which=:SR, tol=1e-12)[1][1])
lmax = real(eigs(A; nev=1, which=:LR, tol=1e-12)[1][1])
beta = 1.0
fn = estrada_fn(lmin, lmax; beta)
timing_dir = mkpath(joinpath(@__DIR__, "..", "results", "usroads48_exp_beta_1"))

# ── inner solvers ───────────────────────────────────────────────────────────
maxit = 200             # maximum number of inner Lanczos steps
maxit_mf = 100          # the same for (GL)XTrace and (GL)XNysTrace, limited by memory
QF = (A, f, X, opts) -> global_lanczos(A, f, X, maxit; opts...)   # trace(X' f(A) X)
MF = (A, f, X) -> LanczosMatfun(A, f, X, maxit_mf)   # f(A) X

# ── reference ───────────────────────────────────────────────────────────────
m_ref = 12
ref = cached_reference(() -> gl_reference(A, fn, m_ref), joinpath(timing_dir, "reference_m$(m_ref).txt"))   # saved in timing_dir and reused

# ── estimators ──────────────────────────────────────────────────────────────
# samples: budget s, or distance d for probing (Table 5.1)
pow2(a, b) = [2^k for k in a:b]
C = 1e-2                # the factor c in (4.6)
c, tau0 = 1e-2, 1e-2    # c and tau_0 in Algorithm 4.1

estimators = (;
    GL             = (; method=:global_lanczos, m=11),
    Hutchinson     = (; method=:hutchinson, samples=pow2(3, 9),          C),
    Probing        = (; method=:probing,    samples=collect(1:13),       reltol=1e-10, neighbors=:power),
    XTrace         = (; method=:xtrace,     samples=pow2(3, 7),          c, tau0),
    XNysTrace      = (; method=:xnystrace,  samples=pow2(3, 7),          c, tau0),
    GLHutch_m3     = (; method=:hutchinson, samples=[0; pow2(3, 5)],     m=3, C),
    GLXTrace_m3    = (; method=:xtrace,     samples=[0; pow2(3, 4)],     m=3, c, tau0),
    GLXNysTrace_m3 = (; method=:xnystrace,  samples=[0; pow2(3, 4)],     m=3, c, tau0),
    GLHutch_m7     = (; method=:hutchinson, samples=[0; pow2(3, 9)],     m=7, C),
    GLXTrace_m7    = (; method=:xtrace,     samples=[0; pow2(3, 7)],     m=7, c, tau0),
    GLXNysTrace_m7 = (; method=:xnystrace,  samples=[0; pow2(3, 7)],     m=7, c, tau0),
)

# ── run ─────────────────────────────────────────────────────────────────────
results = run_timing_comparison(A, fn, estimators; QF, MF, nreps=20, ref.trace_ref, ref.err_ref,
                                plot_file=joinpath(timing_dir, "timing.pdf"))
export_timing(results, timing_dir)

println("Press Enter to close...")
readline()
