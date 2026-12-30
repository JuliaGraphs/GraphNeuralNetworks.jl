using Documenter
using GraphNeuralNetworks
using Flux, GNNGraphs, GNNlib, Graphs
using DocumenterInterLinks

ENV["DATADEPS_ALWAYS_ACCEPT"] = true # for MLDatasets

## SYNTHETIC FALLBACKS FOR THE TUTORIAL DATASETS, USED WHEN A DOWNLOAD FAILS
include("synthetic_datasets.jl")

DocMeta.setdocmeta!(GNNGraphs, :DocTestSetup, :(using GNNGraphs, MLUtils); recursive = true)
DocMeta.setdocmeta!(GNNlib, :DocTestSetup, :(using GNNlib); recursive = true)
DocMeta.setdocmeta!(GraphNeuralNetworks, :DocTestSetup, :(using GraphNeuralNetworks); recursive = true)

mathengine = MathJax3(Dict(:loader => Dict("load" => ["[tex]/require", "[tex]/mathtools"]),
    :tex => Dict("inlineMath" => [["\$", "\$"], ["\\(", "\\)"]],
        "packages" => [
            "base",
            "ams",
            "autoload",
            "mathtools",
            "require"
        ])))


interlinks = InterLinks(
    "NNlib" => "https://fluxml.ai/NNlib.jl/stable/",
)

# Copy the docs from GNNGraphs and GNNlib. Will be removed at the end of the script
cp(joinpath(@__DIR__, "../../GNNGraphs/docs/src"),
   joinpath(@__DIR__, "src/GNNGraphs"), force=true)
cp(joinpath(@__DIR__, "../../GNNlib/docs/src"),
   joinpath(@__DIR__, "src/GNNlib"), force=true)


tutorials = "Tutorials" => [
    "Beginner tutorials" => [
        "Hands on" => "tutorials/beginner_tutorials/gnn_intro.md",
        "Node Classification" => "tutorials/beginner_tutorials/node_classification.md",
        "Graph Classification" => "tutorials/beginner_tutorials/graph_classification.md",
        ],
    "Intermediate tutorials" => [
        "Traffic Prediction" => "tutorials/intermediate_tutorials/traffic_prediction.md",
        "Molecular Property Prediction" => "tutorials/intermediate_tutorials/molecular_property_prediction.md",
        ],
    ]
makedocs(;
    modules = [GraphNeuralNetworks, GNNGraphs, GNNlib],
    plugins = [interlinks],
    format = Documenter.HTML(; mathengine, 
                            prettyurls = get(ENV, "CI", nothing) == "true", 
                            size_threshold=nothing, 
                            size_threshold_warn=2000000,
                            example_size_threshold=2000000),
    sitename = "GraphNeuralNetworks.jl",
    pages = [

        "Home" => "index.md",
        
        "Guides" => [
            "Graphs" => "GNNGraphs/guides/gnngraph.md",
            "Message Passing" => "GNNlib/guides/messagepassing.md",
            "Models" => "guides/models.md",
            "Datasets" => "GNNGraphs/guides/datasets.md",
            "Heterogeneous Graphs" => "GNNGraphs/guides/heterograph.md",
            "Temporal Graphs" => "GNNGraphs/guides/temporalgraph.md",
        ],
        tutorials,
        "API Reference" => [
            "Graphs (GNNGraphs.jl)" => [
                "GNNGraph" => "GNNGraphs/api/gnngraph.md",
                "GNNHeteroGraph" => "GNNGraphs/api/heterograph.md",
                "TemporalSnapshotsGNNGraph" => "GNNGraphs/api/temporalgraph.md",
                "Datasets" => "GNNGraphs/api/datasets.md",
            ]

            "Message Passing (GNNlib.jl)" => [
                "Message Passing" => "GNNlib/api/messagepassing.md",
                "Other Operators" => "GNNlib/api/utils.md",
            ]

            "Layers" => [
                "Basic layers" => "api/basic.md",
                "Convolutional layers" => "api/conv.md",
                "Pooling layers" => "api/pool.md",
                "Temporal Convolutional layers" => "api/temporalconv.md",
                "Hetero Convolutional layers" => "api/heteroconv.md",
            ]
        ],
        
        "Developer guide" => "dev.md",
    ],
)

for (name, reason) in SyntheticDatasets.REPLACED
    @warn "Could not load the $name dataset, so its tutorial was built with synthetic data" reason
end
rm(joinpath(@__DIR__, "src/GNNGraphs"), force=true, recursive=true)
rm(joinpath(@__DIR__, "src/GNNlib"), force=true, recursive=true)

deploydocs(
    repo = "github.com/JuliaGraphs/GraphNeuralNetworks.jl", 
    branch = "docs-graphneuralnetworks",
    devbranch = "master", 
    tag_prefix="GraphNeuralNetworks-",
)

