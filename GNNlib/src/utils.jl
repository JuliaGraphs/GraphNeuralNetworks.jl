ofeltype(x, y) = convert(float(eltype(x)), y)

"""
    reduce_nodes(aggr, g, x)

For a batched graph `g`, return the graph-wise aggregation of the node
features `x`. The aggregation operator `aggr` can be `+`, `mean`, `max`, or `min`.
The returned array will have last dimension `g.num_graphs`.

See also: [`reduce_edges`](@ref).
"""
function reduce_nodes(aggr, g::GNNGraph, x)
    @assert size(x)[end] == g.num_nodes
    indexes = graph_indicator(g)
    return NNlib.scatter(aggr, x, indexes)
end

"""
    reduce_nodes(aggr, indicator::AbstractVector, x)

Return the graph-wise aggregation of the node features `x` given the
graph indicator `indicator`. The aggregation operator `aggr` can be `+`, `mean`, `max`, or `min`.

See also [`graph_indicator`](@ref).
"""
function reduce_nodes(aggr, indicator::AbstractVector, x)
    return NNlib.scatter(aggr, x, indicator)
end

"""
    reduce_nodes(aggr, node_type, g, x)

Return the graph-wise aggregation of the node features `x` on type `node_type`
given a heterogeneous graph `g`. The aggregation operator `aggr` can be `+`,
`mean`, `max`, or `min`.
"""
function reduce_nodes(aggr, node_type, g::GNNHeteroGraph, x)
    return NNlib.scatter(aggr, x[node_type], graph_indicator(g, node_type))
end

"""
    reduce_edges(aggr, g, e)

For a batched graph `g`, return the graph-wise aggregation of the edge
features `e`. The aggregation operator `aggr` can be `+`, `mean`, `max`, or `min`.
The returned array will have last dimension `g.num_graphs`.
"""
function reduce_edges(aggr, g::GNNGraph, e)
    @assert size(e)[end] == g.num_edges
    s, t = edge_index(g)
    indexes = graph_indicator(g)[s]
    return NNlib.scatter(aggr, e, indexes)
end

"""
    softmax_nodes(g, x)

Graph-wise softmax of the node features `x`.
"""
function softmax_nodes(g::GNNGraph, x)
    @assert size(x)[end] == g.num_nodes
    gi = graph_indicator(g)
    max_ = gather(scatter(max, x, gi), gi)
    num = exp.(x .- max_)
    den = reduce_nodes(+, g, num)
    den = gather(den, gi)
    return num ./ den
end

"""
    softmax_edges(g, e)

Graph-wise softmax of the edge features `e`.
"""
function softmax_edges(g::GNNGraph, e)
    @assert size(e)[end] == g.num_edges
    gi = graph_indicator(g, edges = true)
    max_ = gather(scatter(max, e, gi), gi)
    num = exp.(e .- max_)
    den = reduce_edges(+, g, num)
    den = gather(den, gi)
    return num ./ (den .+ eps(eltype(e)))
end

@doc raw"""
    softmax_edge_neighbors(g, e)

Softmax over each node's neighborhood of the edge features `e`.

```math
\mathbf{e}'_{j\to i} = \frac{e^{\mathbf{e}_{j\to i}}}
                    {\sum_{j'\in N(i)} e^{\mathbf{e}_{j'\to i}}}.
```
"""
function softmax_edge_neighbors(g::AbstractGNNGraph, e)
    if g isa GNNHeteroGraph
        for (key, value) in g.num_edges
            @assert size(e)[end] == value
        end
    else
        @assert size(e)[end] == g.num_edges
    end
    s, t = edge_index(g)
    if isempty(t)
        return zeros_like(e, eltype(e), (size(e)[1:end-1]..., 0))
    end
    max_ = gather(scatter(max, e, t), t)
    num = exp.(e .- max_)
    den = gather(scatter(+, num, t), t)
    return num ./ den
end

"""
    broadcast_nodes(g, x)

Graph-wise broadcast array `x` of size `(*, g.num_graphs)` 
to size `(*, g.num_nodes)`.
"""
function broadcast_nodes(g::GNNGraph, x)
    @assert size(x)[end] == g.num_graphs
    gi = graph_indicator(g)
    return gather(x, gi)
end

"""
    broadcast_edges(g, x)

Graph-wise broadcast array `x` of size `(*, g.num_graphs)` 
to size `(*, g.num_edges)`.
"""
function broadcast_edges(g::GNNGraph, x)
    @assert size(x)[end] == g.num_graphs
    gi = graph_indicator(g, edges = true)
    return gather(x, gi)
end


"""
    topk_nodes(g, x, k; rev = true, sortby = nothing)

For each graph in `g`, select the `k` nodes with the largest features `x`
(the smallest if `rev = false`).

If `sortby` is an integer, nodes are sorted by that feature. If it is `nothing`,
each feature is sorted independently.

Return the selected features, of size `(D, k, g.num_graphs)`, and the indices of
the nodes within each graph, of size `(k, g.num_graphs)` or, if `sortby = nothing`,
`(D, k, g.num_graphs)`. Graphs with fewer than `k` nodes are padded with zeros, in both the features and the indices.

All graphs are padded to the size of the largest one, so batches mixing very large
and very small graphs use more memory.
# Examples

```julia
g = rand_graph(4, 6)
x = Float32[5 2 0 4
            1 3 9 4]

y, idx = topk_nodes(g, x, 2; sortby = 2)

y[:, :, 1]  # [0 4; 9 4]
idx[:, 1]   # [3, 4]
```
"""
function topk_nodes(g::GNNGraph, x::AbstractMatrix, k::Int; rev::Bool = true, sortby::Union{Nothing, Int} = nothing)
    @assert size(x, 2) == g.num_nodes
    D = size(x, 1)
    idx, local_idx = ignore_derivatives() do
        v = graph_indicator(g)
        num_nodes = similar(x, Int32, g.num_graphs)
        num_nodes .= scatter(+, ones_like(v, Int32), v; dstsize = (g.num_graphs,))
        offsets = cumsum(num_nodes) .- num_nodes
        len = max(k, maximum(num_nodes))

        isnode = (1:len) .<= num_nodes'
        slots = ifelse.(isnode, (1:len) .+ offsets', g.num_nodes + 1)
        positions = ifelse.(isnode, 1:len, 0)

        keys = permutedims(sortby === nothing ? x : x[sortby:sortby, :])
        padvalue = rev ? typemin(eltype(keys)) : typemax(eltype(keys))
        empty = fill!(similar(keys, 1, size(keys, 2)), padvalue)
        padded = vcat(keys, empty)[slots, :]
        perm = sortperm(padded; dims = 1, rev)[1:k, :, :]
        perm = mod1.(perm, length(slots))
        slots[perm], positions[perm]
    end

    xpad = hcat(x, zeros_like(x, (D, 1)))
    if sortby === nothing
        idx = permutedims(idx, (3, 1, 2))
        y = gather(vec(xpad), (idx .- 1) .* D .+ (1:D))
        return y, permutedims(local_idx, (3, 1, 2))
    end
    return gather(xpad, idx[:, :, 1]), local_idx[:, :, 1]
end

expand_srcdst(g::AbstractGNNGraph, x) = throw(ArgumentError("Invalid input type, expected matrix or tuple of matrices."))
expand_srcdst(g::AbstractGNNGraph, x::AbstractMatrix) = (x, x)
expand_srcdst(g::AbstractGNNGraph, x::Tuple{<:AbstractMatrix, <:AbstractMatrix}) = x

# Like `map(f, expand_srcdst(g, x))`, but applies `f` only once to shared features.
# Dispatches instead of branching on `xj === xi`: Zygote < 0.7.17 mixes up
# the cotangents of such a branch (FluxML/Zygote.jl#1747).
map_srcdst(f, g::AbstractGNNGraph, x) = map(f, expand_srcdst(g, x))
map_srcdst(f, g::AbstractGNNGraph, x::AbstractMatrix) = (y = f(x); (y, y))

# Replacement for Base.Fix1 to allow for multiple arguments
struct Fix1{F,X}
    f::F
    x::X
end

(f::Fix1)(y...) = f.f(f.x, y...)
