####################### PairNorm ######################################

function pair_norm(l, g::GNNGraph, x::AbstractMatrix)
    check_num_nodes(g, x)
    s = ofeltype(x, l.scale)
    ϵ = ofeltype(x, l.ϵ)
    xc = x .- graphwise_mean(g, x)
    sqnorm = sum(abs2, xc, dims = 1)            # squared norm of each node, 1 × num_nodes
    if !l.scale_individually
        sqnorm = graphwise_mean(g, sqnorm)      # averaged over the nodes of each graph
    end
    return s .* xc ./ sqrt.(sqnorm .+ ϵ)
end

# Mean of the node features `x` over each graph, repeated for each node of the graph.
# The explicit `dstsize` is needed when the last graphs of a batch have no nodes.
function graphwise_mean(g::GNNGraph, x::AbstractMatrix)
    gi = graph_indicator(g)
    μ = scatter(mean, x, gi; dstsize = (size(x, 1), g.num_graphs))
    return gather(μ, gi)
end
