@doc raw"""
    PairNorm(scale = 1f0; scale_individually = false, eps = 1f-5)

Pair normalization layer from the paper
[PairNorm: Tackling Oversmoothing in GNNs](https://arxiv.org/abs/1909.12223).

The layer first centers the node features, then rescales them, so that the total squared
distance between all pairs of nodes stays constant across layers.
This prevents the features of different nodes from becoming too similar in deep networks:
```math
\begin{aligned}
\mathbf{x}^c_i &= \mathbf{x}_i - \frac{1}{n} \sum_{j=1}^n \mathbf{x}_j \\
\mathbf{x}'_i &= s \cdot \frac{\mathbf{x}^c_i}
                 {\sqrt{\frac{1}{n} \sum_{j=1}^n \|\mathbf{x}^c_j\|_2^2 + \epsilon}}
\end{aligned}
```
where ``n`` is the number of nodes of the graph that contains node ``i``.
In a batch of graphs, each graph is normalized separately.

If `scale_individually = true`, each node is instead rescaled by its own norm
(the PairNorm-SI variant of the paper):
```math
\mathbf{x}'_i = s \cdot \frac{\mathbf{x}^c_i}{\sqrt{\|\mathbf{x}^c_i\|_2^2 + \epsilon}}
```

The layer has no trainable parameters.

# Arguments

- `scale`: The scaling factor ``s``. Default `1f0`.
- `scale_individually`: If `true`, rescale each node by its own norm. Default `false`.
- `eps`: Value ``\epsilon`` added under the square root, for numerical stability. Default `1f-5`.

# Forward

    (l::PairNorm)(g::GNNGraph, x)
    (l::PairNorm)(g::GNNGraph)

Takes as input a graph `g` and a node feature matrix `x` of size `(num_features, num_nodes)`,
and returns a matrix of the same size. The second form uses the node features
stored in `g` and returns a new graph.

# Examples

```jldoctest
julia> using GraphNeuralNetworks

julia> g = GNNGraph([1, 2, 3], [2, 3, 1]);

julia> x = Float32[1 2 6];

julia> l = PairNorm(eps = 0)
PairNorm(1.0)

julia> l(g, x)
1×3 Matrix{Float32}:
 -0.92582  -0.46291  1.38873

julia> model = GNNChain(GCNConv(1 => 16), PairNorm(), GCNConv(16 => 2));

julia> size(model(g, x))
(2, 3)
```
"""
struct PairNorm{S <: Real, T <: Real} <: GNNLayer
    scale::S
    scale_individually::Bool
    ϵ::T
end

Flux.@layer PairNorm trainable=()

function PairNorm(scale::Real = 1.0f0; scale_individually::Bool = false, eps::Real = 1.0f-5)
    eps >= 0 || throw(ArgumentError("eps must be non-negative, got $eps"))
    return PairNorm(scale, scale_individually, eps)
end

(l::PairNorm)(g::GNNGraph, x::AbstractMatrix) = GNNlib.pair_norm(l, g, x)

function Base.show(io::IO, l::PairNorm)
    print(io, "PairNorm(", l.scale)
    l.scale_individually && print(io, "; scale_individually = true")
    print(io, ")")
end
