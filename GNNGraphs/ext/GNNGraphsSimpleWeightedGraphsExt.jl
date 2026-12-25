module GNNGraphsSimpleWeightedGraphsExt

using Graphs
using GNNGraphs
using SimpleWeightedGraphs

GNNGraphs.GNNGraph(g::SimpleWeightedGraph; kws...) = GNNGraph(g.weights; kws...)

# SimpleWeightedGraphs stores the weights as `weights[dst, src]`
GNNGraphs.GNNGraph(g::SimpleWeightedDiGraph; kws...) = GNNGraph(permutedims(g.weights); kws...)

end #module
