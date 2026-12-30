

function global_pool(l, g::GNNGraph, x::AbstractArray)
    return reduce_nodes(l.aggr, g, x)
end

function global_attention_pool(l, g::GNNGraph, x::AbstractArray)
    α = softmax_nodes(g, l.fgate(x))
    feats = α .* l.ffeat(x)
    u = reduce_nodes(+, g, feats)
    return u
end

function topk_pool(t, X::AbstractArray)
    X_, Ã = topk_pool(t.A, t.k, t.p, X)
    t.Ã .= Ã
    return X_
end

function topk_pool(A::AbstractMatrix, k::Int, p::AbstractVector, X::AbstractArray)
    y = p' * X / norm(p)
    idx = topk_index(y, k)
    Ã = view(A, idx, idx)
    X_ = view(X, :, idx) .* σ.(view(y, idx)')
    return X_, Ã
end

function topk_index(y::AbstractVector, k::Int)
    n = max(0, min(k, length(y)))
    # Break ties deterministically to return at most k indices while preserving node order.
    return sort!(partialsortperm(y, 1:n; rev = true))
end

topk_index(y::Adjoint, k::Int) = topk_index(y', k)

@non_differentiable topk_index(::Any, ::Any)

function set2set_pool(l, g::GNNGraph, x::AbstractMatrix)
    n_in = size(x, 1)    
    qstar = zeros_like(x, (2*n_in, g.num_graphs))
    h = zeros_like(l.lstm.Wh, size(l.lstm.Wh, 2))
    c = zeros_like(l.lstm.Wh, size(l.lstm.Wh, 2))
    state = (h, c)
    for t in 1:l.num_iters
        q, state = l.lstm(qstar, state)                     # [n_in, n_graphs]
        qn = broadcast_nodes(g, q)                    # [n_in, n_nodes]
        α = softmax_nodes(g, sum(qn .* x, dims = 1))  # [1, n_nodes]
        r = reduce_nodes(+, g, x .* α)               # [n_in, n_graphs]
        qstar = vcat(q, r)                           # [2*n_in, n_graphs]
    end
    return qstar
end
