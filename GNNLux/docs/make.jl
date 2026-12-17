using Documenter
using GNNLux
using Lux, GNNGraphs, GNNlib, Graphs
using DocumenterInterLinks

ENV["DATADEPS_ALWAYS_ACCEPT"] = true # for MLDatasets

DocMeta.setdocmeta!(GNNGraphs, :DocTestSetup, :(using GNNGraphs, MLUtils); recursive = true)
DocMeta.setdocmeta!(GNNlib, :DocTestSetup, :(using GNNlib); recursive = true)
DocMeta.setdocmeta!(GNNLux, :DocTestSetup, :(using GNNLux); recursive = true)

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

# Copy the tutorial images from the GNN docs, whose tutorials share them. Also removed at the end
const TUTORIAL_SECTIONS = ["beginner_tutorials", "intermediate_tutorials"]
for section in TUTORIAL_SECTIONS
    cp(joinpath(@__DIR__, "../../GraphNeuralNetworks/docs/src/tutorials", section, "assets"),
       joinpath(@__DIR__, "src/tutorials", section, "assets"), force=true)
end

makedocs(;
    modules = [GNNLux, GNNGraphs, GNNlib],
    plugins = [interlinks],
    format = Documenter.HTML(; mathengine, 
                    prettyurls = get(ENV, "CI", nothing) == "true", 
                    size_threshold=nothing, 
                    size_threshold_warn=2000000),
    sitename = "GNNLux.jl",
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

        "Tutorials" => [
            "Beginner tutorials" => [
                "Hands on" => "tutorials/beginner_tutorials/gnn_intro.md",
                "Node Classification" => "tutorials/beginner_tutorials/node_classification.md",
                "Graph Classification" => "tutorials/beginner_tutorials/graph_classification.md",
                ],
            "Intermediate tutorials" => [
                "Traffic Prediction" => "tutorials/intermediate_tutorials/traffic_prediction.md",
                ],
            ],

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
                "Normalization layers" => "api/norm.md",
                "Temporal Convolutional layers" => "api/temporalconv.md",
                # "Hetero Convolutional layers" => "api/heteroconv.md",
            ]
        ],
        
        # "Developer guide" => "dev.md",
    ],
)

rm(joinpath(@__DIR__, "src/GNNGraphs"), force=true, recursive=true)
rm(joinpath(@__DIR__, "src/GNNlib"), force=true, recursive=true)
for section in TUTORIAL_SECTIONS
    rm(joinpath(@__DIR__, "src/tutorials", section, "assets"), force=true, recursive=true)
end

deploydocs(
    repo = "github.com/JuliaGraphs/GraphNeuralNetworks.jl", 
    branch = "docs-gnnlux",
    devbranch = "master", 
    tag_prefix="GNNLux-",
)
