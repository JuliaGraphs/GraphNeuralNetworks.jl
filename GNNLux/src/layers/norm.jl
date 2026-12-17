@doc raw"""
    PairNorm(scale = 1f0; scale_individually = false, epsilon = 1f-5)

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

The layer has no parameters and an empty state.

# Arguments

- `scale`: The scaling factor ``s``. Default `1f0`.
- `scale_individually`: If `true`, rescale each node by its own norm. Default `false`.
- `epsilon`: Value ``\epsilon`` added under the square root, for numerical stability. Default `1f-5`.

# Forward

    (l::PairNorm)(g, x, ps, st)

Takes as input a graph `g`, a node feature matrix `x` of size `(num_features, num_nodes)`,
and the (empty) parameters and state of the layer.
Returns a matrix of the same size as `x` and the state.

# Examples

```jldoctest
julia> using GNNLux, Lux, Random

julia> rng = Random.default_rng();

julia> g = GNNGraph([1, 2, 3], [2, 3, 1]);

julia> x = Float32[1 2 6];

julia> l = PairNorm(epsilon = 0)
PairNorm(1.0)

julia> ps, st = LuxCore.setup(rng, l);

julia> y, st = l(g, x, ps, st);

julia> y
1×3 Matrix{Float32}:
 -0.92582  -0.46291  1.38873
```
"""
@concrete struct PairNorm <: GNNLayer
    scale
    scale_individually::Bool
    epsilon
end

function PairNorm(scale::Real = 1.0f0; scale_individually::Bool = false, epsilon::Real = 1.0f-5)
    epsilon >= 0 || throw(ArgumentError("epsilon must be non-negative, got $epsilon"))
    return PairNorm(scale, scale_individually, epsilon)
end

function (l::PairNorm)(g, x, ps, st)
    m = (; l.scale, l.scale_individually, ϵ = l.epsilon)
    return GNNlib.pair_norm(m, g, x), st
end

function Base.show(io::IO, l::PairNorm)
    print(io, "PairNorm(", l.scale)
    l.scale_individually && print(io, "; scale_individually = true")
    print(io, ")")
end
