"""
    xtrace(A, f, s, MF; B=identity, Om, c=nothing, tau0=1e-2) -> (; estimate, err)

XTrace `estimate` of trace(B' f(A) B), with error estimate `err` (Epperly, Tropp & Webber, SIMAX 2024).

- `A`: symmetric matrix.
- `f`: scalar function.
- `s`: number of matvecs with `f(A)`, half of them for the sketch.
- `MF`: solver, `solve!(MF(A, f, X), tol)` ~ f(A) X to relative accuracy `tol` (0: maximum effort).
- `B`: function `X -> B X`, `B` symmetric.
- `Om`: test matrix with `s/2` columns; if given, `s` is ignored.
- `c`: solve to relative accuracy `c * err / |estimate|` (Section 4.3); without one, maximum effort.
- `tau0`: accuracy of the pilot solve (only with `c`).
"""
function xtrace(A, f, s::Integer, MF; B=identity, Om=sqrt(size(A, 1)) *_cnormc(randn(size(A,1),div(s,2))),
                c=nothing, tau0=1e-2)
    size(Om, 2) >= 2 || throw(ArgumentError("xtrace needs s >= 4 matvecs, got s = $s"))
    BfB(X, tol) = B(solve!(MF(A, f, B(X)), tol))            # B' f(A) B X with inner tolerance tol
    c === nothing && return _xtrace(X -> BfB(X, 0), Om)

    t, err = _xtrace(X -> BfB(X, tau0), Om)
    tau = c * err / abs(t)
    tau >= tau0 && return (; estimate=t, err)
    return _xtrace(X -> BfB(X, tau), Om)
end

# XTrace
function _xtrace(Mfun, Om)
    n, k = size(Om)                         # k = s/2 test vectors
    Y = Mfun(Om)
    F = qr(Y)
    Q = Matrix(F.Q)[:, 1:k]
    R = F.R
    Z = Mfun(Q)

    # S[:, i] spans the null space of R[:, -i]', so Q_(i) Q_(i)' = Q (I - s_i s_i') Q'
    W = Q' * Om
    S = _cnormc(inv(R)')
    dSW = _diag_prod(S, W)
    # n - rank(Q_(i)) over the squared norm of the projected test vector (I - Q_(i) Q_(i)') om_i
    scale = (n - k + 1) ./ (n .- vec(sum(abs2, W; dims=1)) .+ abs2.(dSW))

    H = Q' * Z
    HW = H * W
    T = Z' * Om
    dSHS = _diag_prod(S, H * S)
    dTW = _diag_prod(T, W)
    dWHW = _diag_prod(W, HW)
    dSRmHW = _diag_prod(S, R - HW)
    dTmHRS = _diag_prod(T - H' * W, S)

    ests = tr(H) .- dSHS .+ (.-dTW .+ dWHW .+ conj.(dSW) .* dSRmHW .+
                              abs2.(dSW) .* dSHS .+ dTmHRS .* dSW) .* scale
    return (; estimate=mean(ests), err=std(ests) / sqrt(k))
end

_cnormc(M) = M ./ sqrt.(sum(abs2, M; dims=1))
_diag_prod(X, Y) = vec(sum(conj.(X) .* Y; dims=1))   # diag(X' * Y)
