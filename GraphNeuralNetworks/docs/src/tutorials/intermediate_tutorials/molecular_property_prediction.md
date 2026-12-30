# Molecular Property Prediction with Equivariant GNNs

In the [graph classification tutorial](../beginner_tutorials/graph_classification.md) we described a molecule by its atoms and its bonds. But a molecule is also an object in space, and many of its properties depend on where the atoms are.

In this tutorial we predict a property of small molecules from the types of their atoms and their positions in 3D. We will:

- load molecules from the QM9 dataset;
- build a model with [`EGNNConv`](@ref), the layer from [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844);
- check that its predictions do not change when a molecule is rotated or moved;
- compare it with a GNN that sees the bonds but not the positions.

## Import

```@example qm9
using Flux, GraphNeuralNetworks
using Flux: DataLoader
using Graphs: complete_graph
using MLDatasets: TUDataset
using LinearAlgebra, MLUtils, Plots, Random, Statistics

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"  # don't ask for dataset download confirmation
Random.seed!(42); # for reproducibility
```

## Dataset: QM9

[QM9](https://www.nature.com/articles/sdata201422) contains about 130,000 small organic molecules made of hydrogen, carbon, nitrogen, oxygen and fluorine. For each molecule it has the position of the atoms and 19 properties computed with quantum chemistry.

```@example qm9
dataset, synthetic_data_note = Main.SyntheticDatasets.load("QM9", Main.SyntheticDatasets.qm9) do # hide
dataset = TUDataset("QM9")
end # hide
length(dataset)
```
```@example qm9
synthetic_data_note # hide
```

Each molecule is a graph with an edge in both directions for every bond:

```@example qm9
mol = dataset.graphs[1000]
```

The first 5 of the 16 node features are the one-hot encoding of the atom type (H, C, N, O, F), and the last 3 are the coordinates of the atom in Å. These are the only features we use.

```@example qm9
atom_types(mol) = mol.node_data.features[1:5, :]
positions(mol) = mol.node_data.features[14:16, :]

function plot_molecule(mol)
    x = positions(mol)
    element = Flux.onecold(atom_types(mol))
    p = plot(; axis = false, grid = false, ticks = false)
    for (i, j) in zip(mol.edge_index...)
        i < j && plot!(p, x[1, [i, j]], x[2, [i, j]], x[3, [i, j]]; color = :gray, lw = 3, label = "")
    end
    styles = [("H", :lightgray, 5), ("C", :black, 9), ("N", :blue, 9), ("O", :red, 9), ("F", :green, 9)]
    for (k, (label, color, markersize)) in enumerate(styles)
        idx = findall(==(k), element)
        isempty(idx) || scatter3d!(p, x[1, idx], x[2, idx], x[3, idx]; label, color, markersize)
    end
    return p
end

plot_molecule(mol)
```

We will predict the **electronic spatial extent** ``\langle R^2 \rangle``, the 6th property. It measures how far the electrons spread from the center of the molecule, in units of ``a_0^2``, where ``a_0 \approx 0.53`` Å is the Bohr radius. A long chain of atoms has a larger ``\langle R^2 \rangle`` than a compact ring with the same atoms, so the shape of the molecule matters.

To keep this tutorial fast, we use 2000 random molecules for training and 500 for testing.

```@example qm9
idx = randperm(length(dataset))[1:2500]
train_idx, test_idx = idx[1:2000], idx[2001:2500]

y = dataset.graph_data.features[6, :]
y_mean, y_std = mean(y[train_idx]), std(y[train_idx])
```

## From molecules to graphs

Two atoms influence each other even if there is no bond between them. So, as in the EGNN paper, we connect every atom with all the others. The bonds are not used: the model receives only the atom types `z` and the positions `x`.

```@example qm9
function geometric_graph(mol)
    z, x = atom_types(mol), positions(mol)
    return GNNGraph(complete_graph(mol.num_nodes); ndata = (; z, x))
end

geometric_graph(mol)
```

## Equivariance

The coordinates of the atoms depend on the frame of reference we choose, but the properties of a molecule do not. If we rotate, reflect or translate a molecule, ``\langle R^2 \rangle`` stays the same, and we want a model that knows this from the start, without having to learn it from many rotated copies of the data.

With `residual = true`, `EGNNConv` updates the features ``\mathbf{h}_i`` and the coordinates ``\mathbf{x}_i`` of the nodes as

```math
\begin{aligned}
\mathbf{m}_{j\to i} &= \phi_e(\mathbf{h}_i, \mathbf{h}_j, \lVert\mathbf{x}_i-\mathbf{x}_j\rVert^2),\\
\mathbf{x}_i' &= \mathbf{x}_i + \frac{1}{|\mathcal{N}(i)|}\sum_{j\in\mathcal{N}(i)}\frac{\mathbf{x}_i-\mathbf{x}_j}{\lVert\mathbf{x}_i-\mathbf{x}_j\rVert}\,\phi_x(\mathbf{m}_{j\to i}),\\
\mathbf{h}_i' &= \mathbf{h}_i + \phi_h\Big(\mathbf{h}_i, \sum_{j\in\mathcal{N}(i)} \mathbf{m}_{j\to i}\Big),
\end{aligned}
```

where ``\phi_e``, ``\phi_x`` and ``\phi_h`` are small neural networks. The positions enter the messages only through the distances between atoms, which do not change when the molecule is rotated, reflected or translated. Therefore:

- the features ``\mathbf{h}_i'`` are **invariant**: they do not change;
- the coordinates ``\mathbf{x}_i'`` are **equivariant**: they are rotated, reflected and translated together with the input.

We can check this numerically. The `Q` factor of a QR decomposition of a random matrix is a random rotation, and flipping the sign of one axis turns it into a reflection. We apply this reflection `Q`, with ``\det Q = -1``, and a translation `t`:

```@example qm9
g = geometric_graph(mol)
Q = Matrix(qr(randn(Float32, 3, 3)).Q) * Diagonal(Float32[1, 1, -1])
t = randn(Float32, 3)

layer = EGNNConv(5 => 5, 16; residual = true)
h1, x1 = layer(g, g.z, g.x)
h2, x2 = layer(g, g.z, Q * g.x .+ t)

(det_Q = det(Q),
 invariant_features = isapprox(h1, h2; rtol = 1e-3),
 equivariant_coordinates = isapprox(Q * x1 .+ t, x2; rtol = 1e-3))
```

Since `Q` combines a random rotation with a reflection, the check covers both at once.

## Model

The model embeds the atom types, applies some `EGNNConv` layers, averages the features of the atoms of each molecule with [`GlobalPool`](@ref), and predicts one number for each molecule. Since it uses only the final features and not the final coordinates, its output is invariant.

```@example qm9
struct EGNN{E, C, P, H}
    embedding::E
    convs::C
    pool::P
    head::H
end

Flux.@layer EGNN

function EGNN(nin::Int, nhidden::Int, nlayers::Int)
    return EGNN(Dense(nin => nhidden),
                [EGNNConv(nhidden => nhidden, nhidden; residual = true) for _ in 1:nlayers],
                GlobalPool(mean),
                Chain(Dense(nhidden => nhidden, swish), Dense(nhidden => 1)))
end

function (model::EGNN)(g::GNNGraph, z, x)
    h = model.embedding(z)
    for conv in model.convs
        h, x = conv(g, h, x)
    end
    return vec(model.head(model.pool(g, h)))
end

egnn = EGNN(5, 32, 2)
```

The model is invariant before any training:

```@example qm9
egnn(g, g.z, g.x) ≈ egnn(g, g.z, Q * g.x .+ t)
```

## Training

We minimize the mean absolute error on the normalized targets, and report the error on the test set in the original units. The learning rate decreases during training, following a cosine.

```@example qm9
predict(model::EGNN, g) = model(g, g.z, g.x)

function test_error(model, to_graph)
    g = MLUtils.batch(to_graph.(dataset.graphs[test_idx]))
    return mean(abs, predict(model, g) .* y_std .+ y_mean .- y[test_idx])
end

function train!(model, to_graph; epochs = 12, η = 5f-3, batchsize = 32)
    train_graphs = to_graph.(dataset.graphs[train_idx])
    targets = (y[train_idx] .- y_mean) ./ y_std
    loader = DataLoader((train_graphs, targets); batchsize, shuffle = true, collate = true)
    opt = Flux.setup(Adam(η), model)
    for epoch in 1:epochs
        Flux.adjust!(opt, η * (1 + cospi((epoch - 1) / epochs)) / 2)
        for (g, y) in loader
            grad = Flux.gradient(m -> Flux.mae(predict(m, g), y), model)[1]
            Flux.update!(opt, model, grad)
        end
        epoch % (epochs ÷ 4) == 0 && @info "epoch $epoch" test_error = test_error(model, to_graph)
    end
end

train!(egnn, geometric_graph)
```

## Do the positions help?

To answer this, we train a GNN that knows the atom types and the bonds, but not the positions. Its graphs have far fewer edges, so it is much faster to train, and we can afford more epochs. We also sum the features of the atoms instead of averaging them, because this model gives better predictions that way.

```@example qm9
function bond_graph(mol)
    return GNNGraph(mol.edge_index; mol.num_nodes, ndata = (; z = atom_types(mol)))
end

predict(model::GNNChain, g) = vec(model(g, g.z))

bond_model = GNNChain(Dense(5 => 32),
                      GraphConv(32 => 32, swish),
                      GraphConv(32 => 32, swish),
                      GlobalPool(+),
                      Dense(32 => 32, swish),
                      Dense(32 => 1))

train!(bond_model, bond_graph; epochs = 100)
```

Let's compare the two models with a constant prediction, the median of the training targets:

```@example qm9
(constant = mean(abs, y[test_idx] .- median(y[train_idx])),
 bonds = test_error(bond_model, bond_graph),
 positions = test_error(egnn, geometric_graph))
```

```@example qm9
function plot_predictions(model, to_graph, title)
    g = MLUtils.batch(to_graph.(dataset.graphs[test_idx]))
    ŷ = predict(model, g) .* y_std .+ y_mean
    p = scatter(y[test_idx], ŷ; title, label = "", ms = 3, alpha = 0.5,
                xlabel = "true ⟨R²⟩", ylabel = "predicted ⟨R²⟩")
    return plot!(p, identity, extrema(y[test_idx])...; color = :black, label = "")
end

plot(plot_predictions(bond_model, bond_graph, "Atom types and bonds"),
     plot_predictions(egnn, geometric_graph, "Atom types and positions");
     size = (800, 400), margin = 4Plots.mm)
```

The bonds tell the model how the atoms are connected, but not how they are arranged in space. The equivariant model sees the distances between the atoms, and its error is much smaller, even with fewer epochs.

## Conclusion

In this tutorial, we learned how to use the positions of the atoms to predict a property of a molecule. With `EGNNConv`, the predictions do not depend on how the molecule is oriented in space.

There is a lot of room for improvement. Here we trained a small model on 2000 molecules for a few epochs, while the EGNN paper uses 100,000 molecules, 7 layers and 1000 epochs. You can try to:

- train on more molecules, with more layers and more epochs;
- predict another property, such as the dipole moment (the 1st) or the gap between the HOMO and LUMO energies (the 5th);
- give the bonds to `EGNNConv` as edge features.
