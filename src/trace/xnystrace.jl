"""
    xnystrace(A, f, s, MF; B=identity, Om, c=nothing, tau0=1e-2) -> (; estimate, err)

XNysTrace `estimate` of trace(B' f(A) B), with error estimate `err` (Epperly, Tropp & Webber, SIMAX 2024).

- `A`: symmetric matrix.
- `f`: scalar function, with `f(A)` semidefinite.
- `s`: number of matvecs with `f(A)`.
- `MF`: solver, `solve!(MF(A, f, X), tol)` ~ f(A) X to relative accuracy `tol` (0: maximum effort).
- `B`: function `X -> B X`, `B` symmetric.
- `Om`: test matrix; if given, `s` is ignored.
- `c`: solve to relative accuracy `c * err / |estimate|` (Section 4.3); without one, maximum effort.
- `tau0`: accuracy of the pilot solve (only with `c`).
"""
function xnystrace(A, f, s::Integer, MF; B=identity, Om=sqrt(size(A, 1)) * _cnormc(randn(size(A, 1), s)),
                   c=nothing, tau0=1e-2)
    size(Om, 2) >= 2 || throw(ArgumentError("xnystrace needs s >= 2 matvecs, got s = $s"))
    S = MF(A, f, B(Om))
    BfB(tol) = B(solve!(S, tol))                    # B' f(A) B Om with inner tolerance tol
    c === nothing && return _xnystrace(BfB(0), Om)  # BfB(0) runs until maxiter is reached

    t, err = _xnystrace(BfB(tau0), Om)
    tau = c * err / abs(t)
    tau >= tau0 && return (; estimate=t, err)
    return _xnystrace(BfB(tau), Om)
end

# XNysTrace from the sketch Y = M Om of a semidefinite) matrix M
function _xnystrace(Y, Om; improved=true)
    n, s = size(Y)
    sgn = sign(real(tr(Om' * Y)))       # sgn*A is positive semidefinite
    Y = sgn * Y

    # Nystrom
    nu = eps(real(eltype(Y))) * norm(Y) / sqrt(n)
    Y = Y + nu * Om                     # shift for numerical stability
    F = qr(Y)
    Q = Matrix(F.Q)[:, 1:s]
    R = F.R
    H = Om' * Y
    C = cholesky(Hermitian((H + H') / 2)).U
    B = R / C                           # Nystrom approx is Q*B*B'*Q'

    # Normalization
    if improved
        FF = qr(Om)
        WW = Matrix(FF.Q)[:, 1:s]' * Om
        SS = _cnormc(inv(FF.R)')
        scale = (n - s + 1) ./ (n .- vec(sum(abs2, WW; dims=1)) .+
                                abs2.(_diag_prod(SS, WW) .* vec(sqrt.(sum(abs2, SS; dims=1)))))
    else
        scale = ones(s)
    end

    # Trace estimate
    W = Q' * Om
    S = (B / C') .* (real.(diag(inv(H))) .^ (-0.5))'
    dSW = _diag_prod(S, W)
    ests = norm(B)^2 .- vec(sum(abs2, S; dims=1)) .+ abs2.(dSW) .* scale .- nu * n
    return (; estimate=sgn * mean(ests), err=std(ests) / sqrt(s))
end
