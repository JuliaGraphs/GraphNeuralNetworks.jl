####################### GraphNorm ######################################

function graph_norm(l, g::GNNGraph, x::AbstractMatrix)
    check_num_nodes(g, x)
    size(x, 1) == length(l.weight) ||
        throw(DimensionMismatch("expected node features of size $(length(l.weight)), got $(size(x, 1))"))
    # Half-precision features are normalized in Float32 and returned in their own element type,
    # as in NNlib's normalization: sums over many nodes overflow or lose precision in Float16.
    if is_half_precision(x)
        return eltype(x).(graph_norm(l, g, Float32.(x)))
    end
    ϵ = ofeltype(x, l.ϵ)
    gi = graph_indicator(g)
    # explicit size, so that graphs without nodes at the end of a batch keep their column
    dstsize = (size(x, 1), g.num_graphs)
    n = num_nodes_per_graph(g)                          # 1 × num_graphs
    # mean over the nodes of each graph, broadcast back to the nodes
    μ = broadcast_nodes(g, NNlib.scatter(+, x, gi; dstsize) ./ n)
    # shift by a learnable multiple of the mean, then take the mean square of the shifted features
    xc = x .- l.mean_scale .* μ
    σ² = broadcast_nodes(g, NNlib.scatter(+, abs2.(xc), gi; dstsize) ./ n)
    return l.weight .* xc ./ sqrt.(σ² .+ ϵ) .+ l.bias
end

is_half_precision(x) = eltype(x) <: AbstractFloat && sizeof(eltype(x)) < 4

# Number of nodes of each graph, as a `1 × num_graphs` array of `Int32` (as in NNlib, for GPU
# backends without 64-bit atomics), exact while each graph has fewer than `typemax(Int32)` nodes.
# Graphs without nodes count as 1, so that their unused statistics are 0 rather than NaN.
function num_nodes_per_graph(g::GNNGraph)
    gi = graph_indicator(g)
    n = NNlib.scatter(+, ones_like(gi, Int32), gi; dstsize = (g.num_graphs,))
    return reshape(max.(n, Int32(1)), 1, :)
end

@non_differentiable num_nodes_per_graph(::Any...)
