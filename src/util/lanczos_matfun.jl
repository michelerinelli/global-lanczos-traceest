"""
    LanczosMatfun(A, f, X, maxit; check=5) -> S

Lanczos solver `S` for f(A) X, one Lanczos process per column of `X`; run it with `solve!(S, tol)`.

- `A`: symmetric (Hermitian) matrix.
- `f`: scalar function.
- `X`: starting block.
- `maxit`: maximum number of steps.
- `check`: number of steps between two stopping tests.
"""
mutable struct LanczosMatfun{TA, F, Tv, Tr}
    const A::TA
    const f::F
    const beta1::Vector{Tr}          # beta1[i] = ||X[:, i]||
    const K::Vector{Matrix{Tv}}      # K[j][:, i] = j-th Lanczos vector of column i
    const alpha::Matrix{Tr}          # alpha[j, i], beta[j, i]: j-th diagonal and
    const beta::Matrix{Tr}           #   off-diagonal entry of the tridiagonal of column i
    const V::Vector{Matrix{Tv}}      # [V_{j-1}, V_j, workspace]
    const maxit::Int
    const check::Int                 # steps between two stopping tests
    nsteps::Int                      # steps taken
    eta::Tr                          # max_i ||y_j - y_{j-check}|| / ||y_j|| at the last test
end

function LanczosMatfun(A::AbstractMatrix, f, X::AbstractMatrix, maxit::Integer; check::Integer=5)
    n, s = size(X)
    Tv = promote_type(eltype(A), eltype(X), Float64)
    Tr = real(Tv)
    beta1 = Tr[norm(view(X, :, i)) for i in 1:s]
    V = [zeros(Tv, n, s), X ./ beta1', zeros(Tv, n, s)]
    return LanczosMatfun(A, f, beta1, Matrix{Tv}[], zeros(Tr, maxit, s), zeros(Tr, maxit, s),
                         V, maxit, check, 0, Tr(Inf))
end

"""
    solve!(S, tol) -> Y

Approximation `Y` of f(A) X; a later call with a smaller `tol` continues from the steps already taken.

- `S`: solver, see `LanczosMatfun`.
- `tol`: relative tolerance of the stopping test (4.7); 0 runs all `maxit` steps.
"""
function solve!(S::LanczosMatfun, tol::Real)
    Cprev = tol > 0 && S.nsteps > 0 ? _coefs(S) : nothing
    while S.nsteps < S.maxit && S.eta > tol
        _step!(S)
        tol > 0 && S.nsteps % S.check == 0 || continue
        C = _coefs(S)
        if Cprev !== nothing
            D = copy(C)
            D[axes(Cprev, 1), :] .-= Cprev
            S.eta = maximum(norm.(eachcol(D)) ./ norm.(eachcol(C)))
        end
        Cprev = C
    end

    # f(A) X[:, i] ~ ||X[:, i]|| * sum_j K[j][:, i] * C[j, i]
    C = _coefs(S)
    fAX = zero(S.V[2])
    for (j, Kj) in enumerate(S.K)
        fAX .+= Kj .* (S.beta1 .* C[j, :])'
    end
    return fAX
end

# Three-term recurrence: w = A v_j - beta_{j-1} v_{j-1} - alpha_j v_j
function _step!(S::LanczosMatfun)
    j = S.nsteps += 1
    Vprev, Vj, W = S.V
    push!(S.K, copy(Vj))
    mul!(W, S.A, Vj)
    @views for i in axes(W, 2)
        j > 1 && (W[:, i] .-= S.beta[j - 1, i] .* Vprev[:, i])
        S.alpha[j, i] = real(dot(Vj[:, i], W[:, i]))
        W[:, i] .-= S.alpha[j, i] .* Vj[:, i]
        S.beta[j, i] = norm(W[:, i])
        W[:, i] .*= inv(S.beta[j, i])
    end
    S.V[1], S.V[2], S.V[3] = Vj, W, Vprev
    return S
end

# C[:, i] = f(T) e1, with T the tridiagonal of column i after the steps taken.
function _coefs(S::LanczosMatfun)
    j, s = S.nsteps, size(S.alpha, 2)
    C = zeros(eltype(S.alpha), j, s)
    for i in 1:s
        T = SymTridiagonal(S.alpha[1:j, i], S.beta[1:(j - 1), i])
        F = try
            eigen(T)
        catch e
            e isa LinearAlgebra.LAPACKException || rethrow()
            eigen(Symmetric(Matrix(T)))
        end
        C[:, i] = F.vectors * (S.f.(F.values) .* F.vectors[1, :])
    end
    return C
end
