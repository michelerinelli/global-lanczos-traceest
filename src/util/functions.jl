# Named callables, so that quad_gm can choose the rule from the type of f

"""    Entropy()  ->  f(x) = -x log(x), with f(x) = 0 for x <= 0."""
struct Entropy <: Function end
(::Entropy)(x) = x <= 0 ? 0.0 : -x * log(x)

"""    Power(alpha)  ->  f(x) = x^alpha, with f(x) = 0 for x <= 0 if alpha > 0 (roundoff Ritz values)."""
struct Power{T<:Real} <: Function
    alpha::T
end
(p::Power)(x) = p.alpha > 0 ? max(x, zero(x))^p.alpha : x^p.alpha

"""    Exp(beta)  ->  f(x) = exp(beta x)."""
struct Exp{T<:Real} <: Function
    beta::T
end
(e::Exp)(x) = exp(e.beta * x)

# (c, gamma) with rho(t) = c t^gamma for the Stieltjes-type functions, nothing otherwise
_stieltjes_density(::typeof(log)) = (-1.0, 0.0)
_stieltjes_density(::Entropy) = (-1.0, 1.0)
_stieltjes_density(p::Power) = (-1 < p.alpha < 1 && !iszero(p.alpha)) ? (-sinpi(p.alpha) / pi, float(p.alpha)) : nothing
_stieltjes_density(f) = nothing
