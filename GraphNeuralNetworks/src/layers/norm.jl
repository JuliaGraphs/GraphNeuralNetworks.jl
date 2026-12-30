@doc raw"""
    GraphNorm(ch::Int; eps = 1f-5)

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

The layer keeps no running statistics, so it behaves in the same way in training and test mode.
Half-precision features are normalized in `Float32`, and the output has their element type.

# Arguments

- `ch`: Number of features of the nodes.
- `eps`: Value added to the mean square of the shifted features, for numerical stability.
  Default `1f-5`.

The learnable parameters are three vectors of size `ch`: `weight` (``\boldsymbol{\gamma}``,
initialized to ones), `bias` (``\boldsymbol{\beta}``, initialized to zeros), and
`mean_scale` (``\boldsymbol{\alpha}``, initialized to ones).

# Forward

    (l::GraphNorm)(g::GNNGraph, x)
    (l::GraphNorm)(g::GNNGraph)

Takes as input a graph `g` and a node feature matrix `x` of size `(ch, num_nodes)`,
and returns a matrix of the same size. The second form uses the node features
stored in `g` and returns a new graph.

# Examples

```julia
using GraphNeuralNetworks, Flux

g = Flux.batch([rand_graph(10, 30), rand_graph(5, 12)])
x = rand(Float32, 16, g.num_nodes)

l = GraphNorm(16)
y = l(g, x)       # size: (16, num_nodes)

# as a layer of a GNNChain
model = GNNChain(GCNConv(16 => 32), GraphNorm(32), GCNConv(32 => 8))
y = model(g, x)   # size: (8, num_nodes)
```
"""
struct GraphNorm{V <: AbstractVector, T <: Real} <: GNNLayer
    weight::V
    bias::V
    mean_scale::V
    ϵ::T
end

Flux.@layer GraphNorm trainable=(weight, bias, mean_scale)

function GraphNorm(ch::Int; eps::Real = 1.0f-5)
    ch > 0 || throw(ArgumentError("ch must be positive, got $ch"))
    eps >= 0 || throw(ArgumentError("eps must be non-negative, got $eps"))
    return GraphNorm(ones(Float32, ch), zeros(Float32, ch), ones(Float32, ch), eps)
end

(l::GraphNorm)(g::GNNGraph, x::AbstractMatrix) = GNNlib.graph_norm(l, g, x)

function Base.show(io::IO, l::GraphNorm)
    print(io, "GraphNorm(", length(l.weight), ")")
end
