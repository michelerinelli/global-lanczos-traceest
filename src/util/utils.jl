function _gauss_rule(T::AbstractMatrix, f, scale::Real)
    F = eigen(Symmetric(Matrix(T)))
    values = f.(F.values)
    return scale * real(sum(values .* abs2.(F.vectors[1, :])))
end

function _gauss_radau_rule(Tj::AbstractMatrix, beta_next::Real, radau_node, f, scale::Real)
    j = size(Tj, 1)
    rhs = zeros(eltype(Tj), j)
    rhs[end] = beta_next^2
    d = (Matrix(Tj) - radau_node * I) \ rhs
    omega = radau_node + d[end]
    Tgr = zeros(promote_type(eltype(Tj), typeof(omega)), j + 1, j + 1)
    Tgr[1:j, 1:j] .= Tj
    Tgr[j, j + 1] = beta_next
    Tgr[j + 1, j] = beta_next
    Tgr[j + 1, j + 1] = omega
    return _gauss_rule(Tgr, f, scale)
end

