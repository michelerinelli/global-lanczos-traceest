using QuadGK

"""
    quad_gm(f, theta, bb; lo=minimum(theta), hi=maximum(theta), rtol=sqrt(eps())) -> gm

Function `gm`: z -> g_m(z) of Theorem 2.6, evaluated as in Section 4.3.2 with a rule chosen from `f`.

- `f`: `log`, `inv`, `exp`, `Entropy()`, `Power(alpha)` (-1 <= alpha < 1, alpha != 0), `Exp(beta)`, or any other `f`
  with a representation f(x) = int_0^Inf rho(t) / (x + t) dt, rho a function, up to a polynomial of degree < 2m
  (Section 4.3.2), by adaptive quadrature (slower). Such an `f` must accept complex arguments.
- `theta`: Ritz values, the eigenvalues of T_m.
- `bb`: recurrence coefficients beta_2, ..., beta_{m+1}.
- `lo`, `hi`: bounds on the spectrum of `A`.
- `rtol`: relative tolerance of the quadrature.
"""
function quad_gm(f, theta, bb; lo = minimum(theta), hi = maximum(theta),
                 rtol::Real = sqrt(eps(Float64)))
    if f === inv || (f isa Power && f.alpha == -1)
        c = prod(k -> (bb[k] / theta[k])^2, eachindex(theta))
        return z -> c / z
    elseif f === exp || f isa Exp
        return exp_rule(theta, bb, f === exp ? 1.0 : float(f.beta); lo, hi, rtol)
    elseif (cg = _stieltjes_density(f)) !== nothing
        return stieltjes_rule(theta, bb, cg...; lo, hi, rtol)
    else
        return stieltjes_quadgk(f, theta, bb; rtol)
    end
end


"""
    ContourRule(s, c, centre, R)

Function z -> Re sum_k c[k] / (s[k] - z), for z inside the circle |s - centre| = R.
"""
struct ContourRule
    s::Vector{ComplexF64}
    c::Vector{ComplexF64}
    centre::Float64
    R::Float64
end

function (r::ContourRule)(z::Real)
    abs(z - r.centre) < r.R || error("quad_gm: z = $z outside the contour, widen [lo, hi]")
    g = 0.0
    @inbounds @simd for k in eachindex(r.s)
        g += real(r.c[k] / (r.s[k] - z))
    end
    return g
end

"""
    exp_rule(theta, bb, beta; lo, hi, rtol, n0=16, maxlevels=10) -> ContourRule

Trapezoidal rule on a circle for g_m with f(x) = exp(beta x) (Section 4.3.2).

- `theta`, `bb`, `lo`, `hi`, `rtol`: see `quad_gm`.
- `beta`: scalar in the exponent.
- `n0`: initial number of intervals on [0, pi].
- `maxlevels`: maximum number of halvings of the step size.
"""
function exp_rule(theta, bb, beta; lo, hi, rtol, n0 = 16, maxlevels = 10)
    m = length(theta)
    c, R = (lo + hi) / 2, (hi - lo) / 2 + 2m / abs(beta)
    s(t) = c + R * cis(t)
    G(t) = exp(beta * s(t)) * prod(k -> (bb[k] / (s(t) - theta[k]))^2, 1:m) * R * cis(t)

    h = pi / n0
    t = collect(range(0, pi; length = n0 + 1))
    S, W = s.(t), G.(t)
    W[1] /= 2; W[end] /= 2                                      # trapezoidal end weights
    ztest = [range(lo, hi; length = 50); theta]
    for _ in 1:maxlevels
        tmid = t[1:end-1] .+ h / 2
        Smid, Wmid = s.(tmid), G.(tmid)
        err = 0.0
        for z in ztest
            Th = h / pi * real(sum(W ./ (S .- z)))
            Th2 = Th / 2 + h / (2pi) * real(sum(Wmid ./ (Smid .- z)))
            err = max(err, abs(Th - Th2) / abs(Th2))
        end
        err <= rtol && return ContourRule(S, h / pi .* W, c, R)
        t, S, W = _interleave(t, tmid), _interleave(S, Smid), _interleave(W, Wmid)
        h /= 2
    end
    @warn "quad_gm: trapezoidal rule not converged to rtol = $rtol after $maxlevels halvings (h = $h, n = $(length(t) - 1))"
    return ContourRule(S, h / pi .* W, c, R)
end


"""
    StieltjesRule(t, c)

Function z -> sum_k c[k] / (z + t[k]), the truncated trapezoidal rule (4.11).
"""
struct StieltjesRule
    t::Vector{Float64}
    c::Vector{Float64}
end

function (r::StieltjesRule)(z::Real)
    z = max(z, 0.0)                     # guards against z < 0 from roundoff
    s = 0.0
    @inbounds @simd for k in eachindex(r.t)
        s += r.c[k] / (z + r.t[k])
    end
    return s
end

"""
    stieltjes_rule(theta, bb, c, gamma; lo, hi, rtol) -> StieltjesRule

Truncated trapezoidal rule (4.11) for g_m with density rho(t) = c t^gamma.

- `theta`, `bb`, `lo`, `hi`, `rtol`: see `quad_gm`; `lo = 0` needs gamma > 0.
- `c`, `gamma`: constant and exponent of rho, -1 < gamma < 2m.
"""
function stieltjes_rule(theta, bb, c, gamma; lo, hi, rtol)
    m = length(theta)
    minimum(theta) > 0 || error("quad_gm: \"stieltjes\" needs positive Ritz values")
    lo >= 0 || error("quad_gm: \"stieltjes\" needs lo >= 0")
    am, ap = (lo > 0 ? 1 + gamma : gamma), 2m - gamma          # decay rates of F_z at -Inf, +Inf
    am > 0 && ap > 0 || error("quad_gm: \"stieltjes\" needs $(lo > 0 ? -1 : 0) < gamma < 2m = $(2m)")
    tm = lo > 0 ? min(minimum(theta), lo) : minimum(theta)
    tp = max(maximum(theta), hi)

    # h from (4.13), Nm and Np from (4.14), each at most rtol/3
    h = maximum(d -> 2pi * d / log1p(6 * sec(d / 2)^(2m + 1) / rtol), range(0.02, 0.98; length = 49) .* pi)
    C = log(3 * 2.0^(2m + 1) / rtol)
    Nm, Np = ceil(Int, C / (am * h)), ceil(Int, C / (ap * h))
    K = ceil(Int, log(tp / tm) / h)

    t = exp.(log(tm) .+ h .* (-Nm:K+Np))
    w = [h * c * tk^(1 + gamma) * prod(j -> (bb[j] / (tk + theta[j]))^2, 1:m) for tk in t]
    return StieltjesRule(t, w)
end

"""
    stieltjes_quadgk(f, theta, bb; rtol) -> gm

Adaptive Gauss-Kronrod quadrature of (4.9) for every z, with density rho(t) = -Im f(-t) / pi.

- `f`, `theta`, `bb`, `rtol`: see `quad_gm`.
"""
function stieltjes_quadgk(f, theta, bb; rtol)
    minimum(theta) > 0 || error("quad_gm: a Stieltjes-type f needs positive Ritz values")
    rho(t) = -imag(f(complex(-t))) / pi
    phi2(t) = prod(k -> (bb[k] / (t + theta[k]))^2, eachindex(theta))     # phi(-t)^2
    points = (0.0, sort(theta)..., Inf)
    return function (z)
        g = first(quadgk(t -> rho(t) * phi2(t) / (max(z, 0.0) + t), points...; rtol))
        iszero(g) && error("quad_gm: g_m = 0, f is not of Stieltjes type (no branch cut on (-Inf, 0])")
        return g
    end
end


function _interleave(a, b)              # [a_1, b_1, a_2, ..., b_{n-1}, a_n]
    v = similar(a, length(a) + length(b))
    v[1:2:end] .= a
    v[2:2:end] .= b
    return v
end
