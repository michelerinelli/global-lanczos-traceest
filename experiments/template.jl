# Template: compare estimators of trace(f(A)), relative error vs CPU time, for a matrix small enough
# for a dense eigendecomposition (here n = 2 642). For larger matrices, include
# common/reference.jl and compute the reference trace in 3 with one of its functions.
# Copy this file, edit 1-4, and run it from the main folder of the repository with
#     julia --project=. experiments/template.jl

include("../src/TraceEstimators.jl")
include("common/problems.jl")
include("common/benchmark.jl")
include("common/timing_output.jl")

name = "minnesota_template"                                 # results go to results/<name>

# ── 1. matrix ───────────────────────────────────────────────────────────────
# Any sparse symmetric matrix; load_matrix reads matrices/<path>.mtx. Here the shifted graph Laplacian
# (adjacency(G): the adjacency matrix)
shift = 0.1
A = shifted_laplacian(load_matrix("suitesparse/Gleich/minnesota"), shift)

# ── 2. function ─────────────────────────────────────────────────────────────
# logdet_fn(lmin), inverse_fn(lmin), invpow_fn(lmin; alpha): x^-alpha, sqrt_fn(lmin), entropy_fn(lmin):
# -x log x, estrada_fn(lmin, lmax; beta): exp(beta x), with lmin, lmax bounds on the spectrum of A
# (see common/problems.jl).
# Or your own f. For the hybrids, it needs an integral representation (Section 4.3.2)
#     f(x) = int_0^Inf rho(t) / (x + t) dt,  rho a function, up to a polynomial of degree < 2m,
# e.g.
#     fn = (f = x -> log(1 + x), radau_node = shift, gm_quad = (;))      # radau_node: lmin
fn = logdet_fn(shift)

# ── 3. reference trace ──────────────────────────────────────────────────────
trace_ref = sum(fn.f, eigvals(Symmetric(Matrix(A))))        # exact, for any f

# ── 4. estimators ───────────────────────────────────────────────────────────
# Delete the ones you do not need. Without m: the plain estimator on f(A). With m: a hybrid, i.e. m
# steps of global Lanczos, then the estimator on the error matrix. samples: the budgets s (probe
# vectors or matvecs; 0: no correction yet; for probing, the distance of the coloring). Take a smaller
# m if A^m fills in quickly. Other parameters: see DEFAULTS in common/benchmark.jl.
m = 10
estimators = (;
    GL          = (; method=:global_lanczos, m),
    Hutchinson  = (; method=:hutchinson, samples=[8, 16, 32, 64, 128, 256, 512]),
    Probing     = (; method=:probing,    samples=[1, 2, 3, 4, 5, 6]),
    XTrace      = (; method=:xtrace,     samples=[8, 16, 32, 64, 128]),
    # XNysTrace = (; method=:xnystrace,  samples=[8, 16, 32, 64, 128]),       # only if f(A) is semidefinite
    GLHutch     = (; method=:hutchinson, samples=[0, 8, 16, 32, 64, 128], m),
    GLXTrace    = (; method=:xtrace,     samples=[0, 8, 16, 32, 64, 128], m),
    GLXNysTrace = (; method=:xnystrace,  samples=[0, 8, 16, 32, 64, 128], m),  # only if f^(2m) has constant sign
)

# ── run ─────────────────────────────────────────────────────────────────────
# Writes timing.pdf, the data (.dat) and info.txt to results/<name>
dir = mkpath(joinpath(@__DIR__, "results", name))
results = run_timing_comparison(A, fn, estimators; trace_ref, nreps=20, plot_file=joinpath(dir, "timing.pdf"))
export_timing(results, dir)

println("Press Enter to close...")
readline()
