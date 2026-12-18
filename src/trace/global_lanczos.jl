"""
    global_lanczos(A, f, X, maxit; radau_node=nothing, reltol=1e-14, breaktol=1e-14, verbose=false)
        -> psi

Global Lanczos (Algorithm 2.1) approximation `psi` of trace(X' f(A) X).

- `A`: symmetric (Hermitian) matrix.
- `f`: scalar function.
- `X`: starting block.
- `maxit`: maximum number of steps.
- `radau_node`: node of the Gauss-Radau rule; without one, there is no check against `reltol`.
- `reltol`: stop once the relative gap between the Gauss and Gauss-Radau rules is below this.
- `breaktol`: stop at a breakdown, beta_{j+1} < `breaktol`, where `psi` is exact.
- `verbose`: print the relative gap at each step (only with `radau_node`).
"""
function global_lanczos(A::AbstractMatrix, f, X::AbstractMatrix, maxit::Integer;
                        radau_node=nothing, reltol::Real=1e-14, breaktol::Real=1e-14, verbose::Bool=false)
    alpha = zeros(Float64, maxit)
    beta = zeros(Float64, maxit + 1)
    beta[1] = norm(X)
    T = zeros(Float64, maxit, maxit)

    V1 = zeros(eltype(X), size(X))
    V2 = X / beta[1]
    psi = 0.0

    for j in 1:maxit
        V3 = A * V2 - beta[j] * V1
        alpha[j] = real(dot(V2, V3))
        V3 = V3 - alpha[j] * V2
        beta[j + 1] = norm(V3)

        T[j, j] = alpha[j]
        if j > 1
            T[j - 1, j] = beta[j]
            T[j, j - 1] = beta[j]
        end

        Tj = T[1:j, 1:j]
        psi = _gauss_rule(Tj, f, beta[1]^2)
        beta[j + 1] < breaktol && return psi

        if radau_node !== nothing
            psi_radau = _gauss_radau_rule(Tj, beta[j + 1], radau_node, f, beta[1]^2)
            gr_gap = abs(psi - psi_radau) / abs(psi)
            verbose && @printf("GL iter %3d: rel err (Gauss vs Gauss-Radau) = %.6e, reltol = %.6e\n",
                               j, gr_gap, reltol)
            gr_gap < reltol && return psi
        end

        V1 = V2
        V2 = V3 / beta[j + 1]
    end
    return psi
end
