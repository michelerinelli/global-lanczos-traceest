"""
    fullsize_global_lanczos(A, f, m; radau_node=nothing, gm_quad=(;))
        -> (; estimate, psi, gr_gap, times, gm, pm)

`m` steps of full-size global Lanczos (Algorithm 2.1 with B = I_n) for trace(f(A))

- `psi[j]`: the approximation psi_j^GL after j steps; `estimate = psi[end]`.
- `gr_gap[j]`: the relative gap |psi_{j+1}^R - psi_j^GL| / |psi_j^GL| between the Gauss and
  Gauss-Radau rules with node `radau_node` (Inf without one): an error estimate for
  psi[j].
- `times[j]`: the seconds until `psi[j]` and `gr_gap[j]` are known.
- `gm`: the function g_m of Theorem 2.6, given by `quad_gm(f, ...)`
- `pm = (; alpha, beta)`: recurrence coefficients alpha_1, ..., alpha_m and beta_2, ..., beta_{m+1}
  of p_m, for `_pm_product`.
"""
function fullsize_global_lanczos(A::AbstractMatrix, f, m::Integer; radau_node=nothing, gm_quad=(;))
    m >= 1 || error("fullsize_global_lanczos: m must be at least 1")
    n = size(A, 1)

    V0 = spzeros(eltype(A), n, n)
    V1 = sparse(I, n, n) / sqrt(n)
    alpha = zeros(Float64, m)
    beta = zeros(Float64, m + 1)
    beta[1] = sqrt(n)
    T = zeros(Float64, m, m)

    psi = zeros(Float64, m)
    gr_gap = fill(Inf, m)
    times = zeros(Float64, m)

    t0 = time_ns()
    for j in 1:m
        V2 = V1 * A - beta[j] * V0

        alpha[j] = real(sum(conj.(V1) .* V2))
        V2 = V2 - alpha[j] * V1
        beta[j + 1] = norm(V2)
        V0 = V1
        V1 = V2 / beta[j + 1]

        T[j, j] = alpha[j]
        if j > 1
            T[j, j - 1] = beta[j]
            T[j - 1, j] = beta[j]
        end

        Tj = T[1:j, 1:j]
        psi[j] = _gauss_rule(Tj, f, n)
        if radau_node !== nothing
            psi_radau = _gauss_radau_rule(Tj, beta[j + 1], radau_node, f, n)
            gr_gap[j] = abs(psi[j] - psi_radau) / abs(psi[j])
        end

        times[j] = (time_ns() - t0) / 1e9
    end

    theta = eigvals(Symmetric(T))         # Ritz values
    pm = (; alpha, beta=beta[2:m + 1])
    gm = quad_gm(f, theta, pm.beta; gm_quad...)
    return (; estimate=psi[m], psi, gr_gap, times, gm, pm)
end

"""
    _pm_product(A, pm, X) -> Y

Product `Y` = p_m(A) X = V_{m+1} X, by the recurrence of Algorithm 2.1 started from V_1 X = X / sqrt(n).

- `A`: symmetric (Hermitian) matrix.
- `pm`: recurrence coefficients `(; alpha, beta)`, see `fullsize_global_lanczos`.
- `X`: block vector.
"""
function _pm_product(A, pm, X)
    alpha, beta = pm.alpha, pm.beta             # beta[j] = beta_{j+1}

    Y0 = X ./ sqrt(size(A, 1))
    Y1 = (A * Y0 .- alpha[1] .* Y0) ./ beta[1]
    Y2 = similar(Y1)
    for j in 2:length(alpha)
        mul!(Y2, A, Y1)
        @. Y2 = (Y2 - alpha[j] * Y1 - beta[j-1] * Y0) / beta[j]
        Y0, Y1, Y2 = Y1, Y2, Y0
    end
    return Y1
end
