# Test problems of the experiments: the matrices and the functions f.

using Arpack
using LinearAlgebra
using MatrixMarket
using Printf
using SparseArrays


# ── Matrices ────────────────────────────────────────────────────────────────
const MATRICES_DIR = normpath(joinpath(@__DIR__, "..", "..", "matrices"))

"""
load_matrix(name) -> SparseMatrixCSC

The matrix in `matrices/<name>.mtx`, e.g. `load_matrix("suitesparse/HB/bcsstk29")`.
"""
load_matrix(name::String) = mmread(joinpath(MATRICES_DIR, name * ".mtx"))

"""
shifted_laplacian(G, shift) -> SparseMatrixCSC
"""
function shifted_laplacian(G::AbstractMatrix, shift::Real)
    d = vec(sum(G; dims=2))
    return spdiagm(0 => d .+ shift) - G
end

"""
adjacency(G) -> SparseMatrixCSC

The adjacency matrix of the graph with the sparsity pattern of G: G without its diagonal (no self-loops).
"""
adjacency(G::AbstractMatrix) = dropzeros(G - spdiagm(0 => diag(G)))


# ── Functions ───────────────────────────────────────────────────────────────
# A function is a NamedTuple (; f, radau_node, gm_quad), with lmin, lmax bounds on the spectrum of A:
# - f: the scalar function;
# - radau_node: the Gauss-Radau node, lmin or lmax;
# - gm_quad: options for evaluating g_m, the bounds (lo=lmin, hi=lmax)

logdet_fn(lmin) = (f=log, radau_node=lmin, gm_quad=(lo=lmin,))                      # needs lmin > 0

entropy_fn(lmin) = (f=Entropy(), radau_node=lmin, gm_quad=(lo=lmin,))

invpow_fn(lmin; alpha=0.5) = (f=Power(-alpha), radau_node=lmin, gm_quad=(lo=lmin,)) # needs lmin > 0

sqrt_fn(lmin=0.0) = (f=Power(0.5), radau_node=lmin, gm_quad=(lo=lmin,))             # lmin = 0 allowed (alpha > 0)

inverse_fn(lmin) = (f=inv, radau_node=lmin, gm_quad=(;))                            # needs lmin > 0

estrada_fn(lmin, lmax; beta=1.0) = (f=Exp(beta), radau_node=lmax,                   # beta = 1: Estrada index
                                    gm_quad=(lo=lmin, hi=lmax)) 
