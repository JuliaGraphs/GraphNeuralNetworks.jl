module GNNGraphsMooncakeExt

using GNNGraphs
import Mooncake

# Without these rules Mooncake traces into graph-structure code and fails on CUDA:
# host→device index copies in `_add_self_loops_index`, `findall` on `CuArray` in
# `_findnz_idx`, bounds checks in `_edge_values` (Mooncake's CUDA `getindex` rule
# covers only float/complex arrays). No gradient is lost: all three yield integers,
# whose Mooncake tangent is `NoTangent` anyway. Float edge values stay on the AD path.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(GNNGraphs._add_self_loops_index), Any, Any, Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(GNNGraphs._findnz_idx), Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(GNNGraphs._edge_values), AbstractMatrix{<:Integer}, Any, Any}

# `scaled_laplacian` is `@non_differentiable` for ChainRules (see query.jl);
# Mooncake ignores those markers and hits a try/catch inside KrylovKit.eigsolve.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(GNNGraphs.scaled_laplacian), Vararg{Any}}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(Core.kwcall), NamedTuple, typeof(GNNGraphs.scaled_laplacian), Vararg{Any}}

# `A + I` launches a kernel on GPU, which Mooncake cannot trace.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(GNNGraphs._add_identity), AbstractMatrix{<:Integer}}
Mooncake.@is_primitive Mooncake.DefaultCtx Mooncake.ReverseMode Tuple{
    typeof(GNNGraphs._add_identity), DenseMatrix{<:Base.IEEEFloat}}

function Mooncake.rrule!!(::Mooncake.CoDual{typeof(GNNGraphs._add_identity)},
                          A::Mooncake.CoDual{<:DenseMatrix{<:Base.IEEEFloat}})
    y = Mooncake.zero_fcodual(GNNGraphs._add_identity(Mooncake.primal(A)))
    function add_identity_pb!!(::Mooncake.NoRData)
        Mooncake.tangent(A) .+= Mooncake.tangent(y)
        return Mooncake.NoRData(), Mooncake.NoRData()
    end
    return y, add_identity_pb!!
end

end # module
