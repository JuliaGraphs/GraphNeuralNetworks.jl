module GNNlibMetalExt

using Metal
using Random, Statistics, LinearAlgebra
using GNNlib: GNNlib, propagate, copy_xj, e_mul_xj, w_mul_xj
using GNNGraphs: GNNGraph, COO_T, SPARSE_T, adjacency_matrix, get_edge_weight
using ChainRulesCore: @non_differentiable

const METAL_COO_T = Tuple{T, T, V} where {T <: MtlVector{<:Integer}, V <: Union{Nothing, MtlVector}}

###### PROPAGATE SPECIALIZATIONS ####################

## COPY_XJ 

## Metal does not support sparse arrays yet.
## Have to use dense adjacency matrix multiplication for now.
function GNNlib.propagate(::typeof(copy_xj), g::GNNGraph{<:METAL_COO_T}, ::typeof(+),
        xi, xj::AbstractMatrix, e)
    A = adjacency_matrix(g, eltype(xj), weighted=false, fmt=:dense)
    return xj * A
end

## E_MUL_XJ

## avoid the fast path since it needs a sparse adjacency matrix
function GNNlib.propagate(::typeof(e_mul_xj), g::GNNGraph{<:Union{METAL_COO_T, MtlMatrix}},
        ::typeof(+), xi, xj::AbstractMatrix, e::AbstractVector)
    propagate((xi, xj, e) -> e_mul_xj(xi, xj, e), g, +, xi, xj, e)
end

## W_MUL_XJ

## avoid the fast path since it needs a sparse adjacency matrix
function GNNlib.propagate(::typeof(w_mul_xj), g::GNNGraph{<:METAL_COO_T}, ::typeof(+),
        xi, xj::AbstractMatrix, e::Nothing)
    # The weights come from the graph here, so they have to be passed on explicitly:
    # `w_mul_xj` with `e = nothing` would return unweighted messages.
    propagate((xi, xj, e) -> w_mul_xj(xi, xj, e), g, +, xi, xj, get_edge_weight(g))
end

end #module
