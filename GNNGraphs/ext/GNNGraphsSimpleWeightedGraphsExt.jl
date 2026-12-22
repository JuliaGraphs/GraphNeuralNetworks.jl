module GNNGraphsSimpleWeightedGraphsExt

using Graphs
using GNNGraphs
using SimpleWeightedGraphs

function GNNGraphs.GNNGraph(g::T; kws...) where 
                 {T <: Union{SimpleWeightedGraph, SimpleWeightedDiGraph}}
   # SimpleWeightedGraphs stores the weights as `weights[dst, src]`
   return GNNGraph(permutedims(g.weights); kws...)
end

end #module