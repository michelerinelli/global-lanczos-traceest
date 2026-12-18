"""
    hutchinson(A, f, s, QF, opts; B=identity, X) -> tr

Hutchinson estimate `tr` of trace(B' f(A) B).

- `A`: symmetric (Hermitian) matrix.
- `f`: scalar function.
- `s`: number of probe vectors.
- `QF`: quadratic form, `QF(A, f, X, opts)` ~ trace(X' f(A) X).
- `opts`: options passed to `QF`.
- `B`: function `X -> B X`.
- `X`: probe matrix, Rademacher by default; if given, `s` is ignored.
"""
function hutchinson(A, f, s::Integer, QF, opts=NamedTuple();
                    B=identity, X=rand((-1.0, 1.0), size(A, 1), s))
    return QF(A, f, B(X), opts) / size(X, 2)
end
