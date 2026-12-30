@doc raw"""
    GlobalPool(aggr)

Global pooling layer for graph neural networks.
Takes a graph and feature nodes as inputs
and performs the operation

```math
\mathbf{u}_V = \square_{i \in V} \mathbf{x}_i
```

where ``V`` is the set of nodes of the input graph and 
the type of aggregation represented by ``\square`` is selected by the `aggr` argument. 
Commonly used aggregations are `mean`, `max`, and `+`.

See also [`GNNlib.reduce_nodes`](@ref).

# Examples

```julia
using Lux, GNNLux, Graphs, MLUtils

using Graphs
pool = GlobalPool(mean)

g = GNNGraph(erdos_renyi(10, 4))
X = rand(32, 10)
pool(g, X, ps, st) # => 32x1 matrix


g = MLUtils.batch([GNNGraph(erdos_renyi(10, 4)) for _ in 1:5])
X = rand(32, 50)
pool(g, X, ps, st) # => 32x5 matrix
```
"""
struct GlobalPool{F} <: GNNLayer
    aggr::F
end

(l::GlobalPool)(g::GNNGraph, x::AbstractArray, ps, st) = GNNlib.global_pool(l, g, x), st

(l::GlobalPool)(g::GNNGraph) = GNNGraph(g, gdata = l(g, node_features(g), ps, st))

@doc raw"""
    GlobalAttentionPool(fgate, ffeat=identity)

Global soft attention layer from the [Gated Graph Sequence Neural
Networks](https://arxiv.org/abs/1511.05493) paper

```math
\mathbf{u}_V = \sum_{i\in V} \alpha_i\, f_{feat}(\mathbf{x}_i)
```

where the coefficients ``\alpha_i`` are given by a [`GNNLib.softmax_nodes`](https://juliagraphs.org/GraphNeuralNetworks.jl/docs/GNNlib.jl/stable/api/utils/#GNNlib.softmax_nodes)
operation:

```math
\alpha_i = \frac{e^{f_{gate}(\mathbf{x}_i)}}
                {\sum_{i'\in V} e^{f_{gate}(\mathbf{x}_{i'})}}.
```

# Arguments

- `fgate`: The function ``f_{gate}: \mathbb{R}^{D_{in}} \to \mathbb{R}``. 
           It is typically expressed by a neural network.

- `ffeat`: The function ``f_{feat}: \mathbb{R}^{D_{in}} \to \mathbb{R}^{D_{out}}``. 
           It is typically expressed by a neural network.

# Examples

```julia
using Graphs, LuxCore, Lux, GNNLux, Random

rng = Random.default_rng()
chin = 6
chout = 5    

fgate = Dense(chin, 1)
ffeat = Dense(chin, chout)
pool = GlobalAttentionPool(fgate, ffeat)

g = batch([GNNGraph(Graphs.random_regular_graph(10, 4), 
                         ndata=rand(Float32, chin, 10)) 
                for i=1:3])

ps = (fgate = LuxCore.initialparameters(rng, fgate), ffeat = LuxCore.initialparameters(rng, ffeat))
st = (fgate = LuxCore.initialstates(rng, fgate), ffeat = LuxCore.initialstates(rng, ffeat))

u, st = pool(g, g.ndata.x, ps, st)

@assert size(u) == (chout, g.num_graphs)
```
"""
@concrete struct GlobalAttentionPool <: GNNContainerLayer{(:fgate, :ffeat)}
    fgate
    ffeat
end

GlobalAttentionPool(fgate) = GlobalAttentionPool(fgate, identity)

function (l::GlobalAttentionPool)(g, x, ps, st)
    fgate = StatefulLuxLayer{true}(l.fgate, ps.fgate, _getstate(st, :fgate))
    ffeat = StatefulLuxLayer{true}(l.ffeat, ps.ffeat, _getstate(st, :ffeat))
    m = (; fgate, ffeat)

    y = GNNlib.global_attention_pool(m, g, x)
    stnew = (; fgate = _getstate(fgate), ffeat = _getstate(ffeat))
    return y, stnew
end

(l::GlobalAttentionPool)(g::GNNGraph) = GNNGraph(g, gdata = l(g, node_features(g), ps, st))

@doc raw"""
    TopKPool(adj, k, in_channel; init = glorot_uniform)

Top-k pooling layer.

# Arguments

- `adj`: Adjacency matrix of a graph.
- `k`: Top-k nodes are selected to pool together.
- `in_channel`: The dimension of input channel.
- `init`: Initializer for the projection vector `p`, called as `init(rng, in_channel)`. Default `glorot_uniform`.

# Forward

    (::TopKPool)(x::AbstractArray, ps, st)

Takes a node feature matrix `x` of size `[in_channel, num_nodes]`, parameters `ps` containing
the trainable projection vector `ps.p` of length `in_channel`, and state `st`.
Returns `(X_, st′)` where `X_` has size `[in_channel, k]` (assuming `k <= num_nodes`) and
`st′` is `(; Ã = ...)` containing the `(k, k)` pooled adjacency matrix.

When projection scores tie at the `k`-th largest threshold, ties are broken
deterministically so that exactly `k` nodes are selected and `st′.Ã` retains shape `(k, k)`.

# Examples

```julia
using Lux, GNNLux, Random

rng = Random.default_rng()
adj = Float32[0 1 0 1; 1 0 1 0; 0 1 0 1; 1 0 1 0]
layer = TopKPool(adj, 2, 3)

ps, st = Lux.setup(rng, layer)
x = randn(rng, Float32, 3, 4)
y, st = layer(x, ps, st)   # size(y) == (3, 2), size(st.Ã) == (2, 2)
```
"""
@concrete struct TopKPool <: AbstractLuxLayer
    A
    k::Int
    in_channel::Int
    init
end

function TopKPool(adj::AbstractMatrix, k::Int, in_channel::Int; init = glorot_uniform)
    return TopKPool(adj, k, in_channel, init)
end

function LuxCore.initialparameters(rng::AbstractRNG, l::TopKPool)
    return (; p = l.init(rng, l.in_channel))
end

function LuxCore.initialstates(::AbstractRNG, l::TopKPool)
    return (; Ã = zeros_like(l.A, (l.k, l.k)))
end

LuxCore.parameterlength(l::TopKPool) = l.in_channel

function (t::TopKPool)(x::AbstractArray, ps, st)
    X_, Ã = GNNlib.topk_pool(t.A, t.k, ps.p, x)
    return X_, (; Ã = copy(Ã))
end
