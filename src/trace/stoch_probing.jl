"""
    stoch_probing(A, f, d, QF, opts; order=:default, neighbors=:visit) -> tr

Stochastic probing estimate `tr` of trace(f(A)), with one Rademacher probe vector per color.

- `A`: symmetric (Hermitian) matrix.
- `f`: scalar function.
- `d`: distance of the greedy coloring of the graph of `A`.
- `QF`: quadratic form, `QF(A, f, X, opts)` ~ trace(X' f(A) X).
- `opts`: options passed to `QF`.
- `order`: node order of the coloring, `:default`, `:degree` (descending) or `:random`.
- `neighbors`: how nodes within distance `d` are found, `:visit` (breadth-first search) or `:power` (matrix power).
"""
function stoch_probing(A, f, d::Integer, QF, opts=NamedTuple(); order::Symbol=:default,
                       neighbors::Symbol=:visit)
    part = d_color_greedy(A, d; order, neighbors)
    X = zeros(size(A, 1), length(part))
    for (c, idx) in pairs(part)
        X[idx, c] .= rand((-1.0, 1.0), length(idx))
    end
    return QF(A, f, X, opts)
end

function d_color_greedy(A::AbstractMatrix, d::Integer; order::Symbol=:default, neighbors::Symbol=:visit)
    B = sparse(A .!= 0)
    n = size(B, 1)
    ord = order == :degree ? sortperm(vec(sum(B; dims=1)); rev=true) :
          order == :random ? randperm(n) : collect(1:n)

    if neighbors == :power
        Bd = (B + I)^d
        nbrs_of = node -> view(rowvals(Bd), nzrange(Bd, node))
    elseif neighbors == :visit
        visited = falses(n)
        nbrs_of = node -> _neighbors_within_distance!(visited, B, node, d)
    else
        error("unknown neighbors method $neighbors")
    end

    cols = zeros(Int, n)
    for node in ord
        nbrs = nbrs_of(node)
        used = falses(length(nbrs) + 1)
        for u in nbrs
            c = cols[u]
            0 < c <= length(used) && (used[c] = true)
        end
        cols[node] = findfirst(!, used)
    end

    part = [Int[] for _ in 1:maximum(cols)]
    foreach(i -> push!(part[cols[i]], i), 1:n)
    return part
end

# The nodes at distance 1, ..., d from `node`, by breadth-first search; `visited` is all false
# on entry and on exit.
function _neighbors_within_distance!(visited, B::SparseMatrixCSC, node::Integer, d::Integer)
    visited[node] = true
    nbrs = Int[]
    first = 1
    frontier = [node]
    for _ in 1:d
        for v in frontier, u in rowvals(B)[nzrange(B, v)]
            visited[u] && continue
            visited[u] = true
            push!(nbrs, u)
        end
        frontier = view(nbrs, first:length(nbrs))
        first = length(nbrs) + 1
        isempty(frontier) && break
    end
    visited[node] = false
    visited[nbrs] .= false
    return nbrs
end
