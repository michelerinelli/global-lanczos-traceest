# Global Lanczos with stochastic error correction (Algorithm 4.1): GLHutch, GLXTrace and
# GLXNysTrace. After m steps of full-size global Lanczos:
# 
#                   trace(f(A)) - psi_m^GL = trace(M)
#
# with the error matrix M = n p_m(A)^2 g_m(A) = B' g_m(A) B, B = sqrt(n) p_m(A) (Theorem 2.6). 
# `GL_state`: the result of fullsize_global_lanczos

# X -> B X with B = sqrt(n) p_m(A)
_pm_operator(A, GL_state) = X -> sqrt(size(A, 1)) .* _pm_product(A, GL_state.pm, X)

glhutch(A, GL_state, s, QF, opts=NamedTuple()) =
    GL_state.estimate + hutchinson(A, GL_state.gm, s, QF, opts; B=_pm_operator(A, GL_state))

"""
    glxtrace(A, GL_state, s, MF; c=nothing, tau0=1e-2) -> (; estimate, err)

GLXTrace `estimate` of trace(f(A)), with error estimate `err`: global Lanczos corrected by XTrace.

- `GL_state`: result of `fullsize_global_lanczos(A, f, m)`.
- `s`, `MF`, `c`, `tau0`: see `xtrace`.
"""
function glxtrace(A, GL_state, s, MF; c=nothing, tau0=1e-2)
    corr = xtrace(A, GL_state.gm, s, MF; B=_pm_operator(A, GL_state), c, tau0)
    return (; estimate=GL_state.estimate + corr.estimate, corr.err)
end

"""
    glxnystrace(A, GL_state, s, MF; c=nothing, tau0=1e-2) -> (; estimate, err)

GLXNysTrace `estimate` of trace(f(A)), with error estimate `err`: global Lanczos corrected by XNysTrace.
Needs f^(2m) of constant sign on the spectrum, so that M is semidefinite (Proposition 4.1).

- `GL_state`: result of `fullsize_global_lanczos(A, f, m)`.
- `s`, `MF`, `c`, `tau0`: see `xnystrace`.
"""
function glxnystrace(A, GL_state, s, MF; c=nothing, tau0=1e-2)
    corr = xnystrace(A, GL_state.gm, s, MF; B=_pm_operator(A, GL_state), c, tau0)
    return (; estimate=GL_state.estimate + corr.estimate, corr.err)
end
