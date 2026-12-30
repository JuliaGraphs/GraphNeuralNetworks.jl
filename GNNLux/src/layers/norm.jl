@doc raw"""
    GraphNorm(ch::Int; epsilon = 1f-5, [init_weight, init_bias, init_mean_scale])

Graph normalization layer from the paper
[GraphNorm: A Principled Approach to Accelerating Graph Neural Network Training](https://arxiv.org/abs/2009.03294).

For each graph and each feature channel, the layer subtracts a learnable multiple of the
mean of the node features, divides by the root mean square of the shifted features,
and applies a learnable affine transformation:
```math
\mathbf{x}'_i = \boldsymbol{\gamma} \odot
                \frac{\mathbf{x}_i - \boldsymbol{\alpha} \odot \boldsymbol{\mu}}
                     {\sqrt{\boldsymbol{\sigma}^2 + \epsilon}}
                + \boldsymbol{\beta}
```
where the mean and the mean square of the shifted features are computed over the ``n``
nodes of the graph that contains node ``i``:
```math
\boldsymbol{\mu} = \frac{1}{n} \sum_{j=1}^n \mathbf{x}_j, \qquad
\boldsymbol{\sigma}^2 = \frac{1}{n} \sum_{j=1}^n
    (\mathbf{x}_j - \boldsymbol{\alpha} \odot \boldsymbol{\mu})^2 .
```
In a batch of graphs, each graph is normalized separately.
For `α = 1` the layer reduces to instance normalization of each graph.

The layer keeps no running statistics, so its state is empty and it behaves in the same way
in training and test mode.
Half-precision features are normalized in `Float32`, and the output has their element type.

# Arguments

- `ch`: Number of features of the nodes.
- `epsilon`: Value added to the mean square of the shifted features, for numerical stability.
  Default `1f-5`.
- `init_weight`: Initializer of `weight` (``\boldsymbol{\gamma}``). Default `ones32`.
- `init_bias`: Initializer of `bias` (``\boldsymbol{\beta}``). Default `zeros32`.
- `init_mean_scale`: Initializer of `mean_scale` (``\boldsymbol{\alpha}``). Default `ones32`.

# Forward

    (l::GraphNorm)(g, x, ps, st)

Takes as input a graph `g`, a node feature matrix `x` of size `(ch, num_nodes)`, and the
parameters and state of the layer. Returns a matrix of the same size as `x` and the state.

# Examples

```julia
using GNNLux, Lux, Random

rng = Random.default_rng()

g = batch([rand_graph(rng, 10, 30), rand_graph(rng, 5, 12)])
x = randn(rng, Float32, 16, g.num_nodes)

l = GraphNorm(16)
ps, st = LuxCore.setup(rng, l)
y, st = l(g, x, ps, st)       # size: (16, num_nodes)
```
"""
@concrete struct GraphNorm <: GNNLayer
    channels::Int
    epsilon
    init_weight
    init_bias
    init_mean_scale
end

function GraphNorm(ch::Int; epsilon::Real = 1.0f-5,
                   init_weight = ones32, init_bias = zeros32, init_mean_scale = ones32)
    ch > 0 || throw(ArgumentError("ch must be positive, got $ch"))
    epsilon >= 0 || throw(ArgumentError("epsilon must be non-negative, got $epsilon"))
    return GraphNorm(ch, epsilon, init_weight, init_bias, init_mean_scale)
end

function LuxCore.initialparameters(rng::AbstractRNG, l::GraphNorm)
    weight = l.init_weight(rng, l.channels)
    bias = l.init_bias(rng, l.channels)
    mean_scale = l.init_mean_scale(rng, l.channels)
    return (; weight, bias, mean_scale)
end

LuxCore.parameterlength(l::GraphNorm) = 3 * l.channels
LuxCore.outputsize(l::GraphNorm) = (l.channels,)

function (l::GraphNorm)(g, x, ps, st)
    m = (; ps.weight, ps.bias, ps.mean_scale, ϵ = l.epsilon)
    return GNNlib.graph_norm(m, g, x), st
end

function Base.show(io::IO, l::GraphNorm)
    print(io, "GraphNorm(", l.channels, ")")
end
