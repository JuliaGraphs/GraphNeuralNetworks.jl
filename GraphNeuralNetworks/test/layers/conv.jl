@testsnippet TolSnippet begin
    RTOL_LOW = 1e-2
    RTOL_HIGH = 1e-5
    ATOL_LOW = 1e-3
end

@testitem "GCNConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    @testset "basic" begin
        l = GCNConv(D_IN => D_OUT)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH)
        end

        l = GCNConv(D_IN => D_OUT, tanh, bias = false)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH)
        end

        l = GCNConv(D_IN => D_OUT, add_self_loops = false)
        for g in TEST_GRAPHS
            has_isolated_nodes(g) && continue
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH)
        end
    end

    @testset "edge weights & custom normalization $GRAPH_T" for GRAPH_T in GRAPH_TYPES
        s = [2, 3, 1, 3, 1, 2]
        t = [1, 1, 2, 2, 3, 3]
        w = Float32[1, 2, 3, 4, 5, 6]
        g = GNNGraph((s, t, w), ndata = ones(Float32, 1, 3), graph_type = GRAPH_T)
        x = g.ndata.x
        custom_norm_fn(d) = 1 ./ sqrt.(d)  
        l = GCNConv(1 => 1, add_self_loops = false, use_edge_weight = true)
        l.weight .= 1
        d = degree(g, dir = :in, edge_weight = true)
        y = l(g, x)
        @test y[1, 1] ≈ w[1] / √(d[1] * d[2]) + w[2] / √(d[1] * d[3])
        @test y[1, 2] ≈ w[3] / √(d[2] * d[1]) + w[4] / √(d[2] * d[3])
        @test y ≈ l(g, x, w; norm_fn = custom_norm_fn) # checking without custom

        # test gradient with respect to edge weights
        w = rand(Float32, 6)
        x = rand(Float32, 1, 3)
        g = GNNGraph((s, t, w), ndata = x, graph_type = GRAPH_T, edata = w)
        l = GCNConv(1 => 1, add_self_loops = false, use_edge_weight = true)
        @test gradient(w -> sum(l(g, x, w)), w)[1] isa AbstractVector{Float32}   # redundant test but more explicit
        @test size(l(g, x, w)) == (1, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end

    @testset "conv_weight" begin
        l = GraphNeuralNetworks.GCNConv(D_IN => D_OUT)
        w = zeros(Float32, D_OUT, D_IN)
        
        for g in TEST_GRAPHS
            x = ones(Float32, D_IN, g.num_nodes)
            @test l(g, x, conv_weight = w) == zeros(Float32, D_OUT, g.num_nodes)
            x = rand(Float32, D_IN, g.num_nodes)
            @test l(g, x, conv_weight = w) == w * x
        end
    end
end

@testitem "gradient wrt graph edge weights with self loops" setup=[TestModule] begin
    using .TestModule
    s = [2, 3, 1, 3, 1, 2]
    t = [1, 1, 2, 2, 3, 3]
    g = GNNGraph((s, t))
    x = rand(2, 3)
    w = 0.5 .+ rand(6)
    models = [GNNChain(GCNConv(2 => 3, tanh; use_edge_weight = true),
                       GCNConv(3 => 2; use_edge_weight = true)),
              SGConv(2 => 2, 2; use_edge_weight = true),
              TAGConv(2 => 2, 2; use_edge_weight = true)]
    for m in Flux.f64.(models)
        loss(w) = sum(abs2, m(set_edge_weight(g, w), x))
        _, gfd = finitediff_withgradient(loss, w)
        @test gradient(loss, w)[1]≈gfd[1] rtol=1e-6
        if TEST_MOONCAKE
            @test Flux.withgradient(loss, Flux.AutoMooncake(), w).grad[1]≈gfd[1] rtol=1e-6
        end
    end
end


@testitem "GCNConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = GCNConv(D_IN => D_OUT)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "ChebConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    k = 2
    l = ChebConv(D_IN => D_OUT, k)
    @test size(l.weight) == (D_OUT, D_IN, k)
    @test size(l.bias) == (D_OUT,)
    @test l.k == k
    for g in TEST_GRAPHS
        g = add_self_loops(g)
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_LOW,
                       ad_backends = [Flux.AutoZygote(), Flux.AutoEnzyme()])
    end

    @testset "bias=false" begin
        @test length(Flux.trainables(ChebConv(2 => 3, 3))) == 2
        @test length(Flux.trainables(ChebConv(2 => 3, 3, bias = false))) == 1
    end
end


@testitem "ChebConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    k = 2
    l = ChebConv(D_IN => D_OUT, k)
    for g in TEST_GRAPHS
        has_isolated_nodes(g) && continue
        gpu_backend() == "AMDGPU" && continue # TODO skipping since julia crashes
        broken = gpu_backend() == "AMDGPU"
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes) broken=broken
        
        if gpu_backend() == "AMDGPU"
            broken = true
        elseif gpu_backend() == "CUDA" && get_graph_type(g) in [:coo, :sparse]
            broken = true
        else
            broken = false
        end
        @test test_gradients(
            l, g, g.x, rtol = RTOL_LOW, test_gpu = true
        ) broken=broken
    end   
end

@testitem "GraphConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = GraphConv(D_IN => D_OUT)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, enzyme_dense = false)
    end

    l = GraphConv(D_IN => D_OUT, tanh, bias = false, aggr = mean)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end

    @testset "bias=false" begin
        @test length(Flux.trainables(GraphConv(2 => 3))) == 3
        @test length(Flux.trainables(GraphConv(2 => 3, bias = false))) == 2
    end
end


@testitem "GraphConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = GraphConv(D_IN => D_OUT)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end


@testitem "GATConv show" setup=[TestModule] begin
    using .TestModule

    @test sprint(show, GATConv(6 => 8)) ==
          "GATConv(6 => 8, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; heads = 2)) ==
          "GATConv(6 => 8, heads=2, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; concat = false)) ==
          "GATConv(6 => 8, concat=false, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; heads = 2, concat = false)) ==
          "GATConv(6 => 8, heads=2, concat=false, negative_slope=0.2)"
end

@testitem "GATConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    for heads in (1, 2), concat in (true, false)
        l = GATConv(D_IN => D_OUT; heads, concat, dropout=0)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (concat ? heads * D_OUT : D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_LOW)
        end
    end

    @testset "edge features" begin
        ein = 3
        l = GATConv((D_IN, ein) => D_OUT, add_self_loops = false, dropout=0)
        g = GNNGraph(TEST_GRAPHS[1], edata = rand(Float32, ein, TEST_GRAPHS[1].num_edges))
        @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW)
    end

    @testset "no edges" begin
        g = GNNGraph(Int[], Int[]; num_nodes = 3, ndata = rand(Float32, D_IN, 3))
        l = GATConv(D_IN => D_OUT; heads = 2, add_self_loops = false)
        @test l(g, g.x) == zeros(Float32, 2 * D_OUT, 3)
        test_gradients(l, g, g.x, rtol = RTOL_LOW)
    end

    @testset "num params" begin
        l = GATConv(2 => 3, add_self_loops = false)
        @test length(Flux.trainables(l)) == 3
        l = GATConv((2, 4) => 3, add_self_loops = false)
        @test length(Flux.trainables(l)) == 4
        l = GATConv((2, 4) => 3, add_self_loops = false, bias = false)
        @test length(Flux.trainables(l)) == 3
    end
end

@testitem "GATConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    for heads in (1, 2), concat in (true, false)
        l = GATConv(D_IN => D_OUT; heads, concat, dropout=0)
        for g in TEST_GRAPHS
            g.graph isa AbstractSparseMatrix && continue
            @test size(l(g, g.x)) == (concat ? heads * D_OUT : D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_LOW, test_gpu = true)
        end
    end
end

@testitem "GATv2Conv show" setup=[TestModule] begin
    using .TestModule

    @test sprint(show, GATv2Conv(6 => 8)) ==
          "GATv2Conv(6 => 8, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; heads = 2)) ==
          "GATv2Conv(6 => 8, heads=2, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; concat = false)) ==
          "GATv2Conv(6 => 8, concat=false, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; heads = 2, concat = false)) ==
          "GATv2Conv(6 => 8, heads=2, concat=false, negative_slope=0.2)"
end

@testitem "GATv2Conv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    for heads in (1, 2), concat in (true, false)
        l = GATv2Conv(D_IN => D_OUT, tanh; heads, concat, dropout=0)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (concat ? heads * D_OUT : D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_LOW, atol=ATOL_LOW)
        end
    end

    @testset "edge features" begin
        ein = 3
        l = GATv2Conv((D_IN, ein) => D_OUT, add_self_loops = false, dropout=0)
        g = GNNGraph(TEST_GRAPHS[1], edata = rand(Float32, ein, TEST_GRAPHS[1].num_edges))
        @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW, atol=ATOL_LOW)
    end

    @testset "no edges" begin
        g = GNNGraph(Int[], Int[]; num_nodes = 3, ndata = rand(Float32, D_IN, 3))
        l = GATv2Conv(D_IN => D_OUT; heads = 2, add_self_loops = false)
        @test l(g, g.x) == zeros(Float32, 2 * D_OUT, 3)
        test_gradients(l, g, g.x, rtol = RTOL_LOW, atol = ATOL_LOW)
    end

    @testset "num params" begin
        l = GATv2Conv(2 => 3, add_self_loops = false)
        @test length(Flux.trainables(l)) == 5
        l = GATv2Conv((2, 4) => 3, add_self_loops = false)
        @test length(Flux.trainables(l)) == 6
        l = GATv2Conv((2, 4) => 3, add_self_loops = false, bias = false)
        @test length(Flux.trainables(l)) == 4
    end
end

@testitem "GATv2Conv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    for heads in (1, 2), concat in (true, false)
        l = GATv2Conv(D_IN => D_OUT, tanh; heads, concat, dropout=0)
        for g in TEST_GRAPHS
            g.graph isa AbstractSparseMatrix && continue
            @test size(l(g, g.x)) == (concat ? heads * D_OUT : D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_LOW, atol=ATOL_LOW, test_gpu = true)
        end
    end
end

@testitem "GatedGraphConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    num_layers = 3
    l = GatedGraphConv(D_OUT, num_layers)
    @test size(l.weight) == (D_OUT, D_OUT, num_layers)

    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, enzyme_dense = false)
    end

    @testset "reference" begin
        for g in TEST_GRAPHS
            s, t = edge_index(g)
            h = vcat(g.x, zeros(Float32, D_OUT - D_IN, g.num_nodes))
            for k in 1:num_layers
                m = zeros(Float32, D_OUT, g.num_nodes)
                for (j, i) in zip(s, t)
                    m[:, i] .+= l.weight[:, :, k] * h[:, j]
                end
                _, h = l.gru(m, h)
            end
            @test l(g, g.x) ≈ h
        end
    end
end


@testitem "GatedGraphConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    num_layers = 3
    l = GatedGraphConv(D_OUT, num_layers)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "EdgeConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = EdgeConv(Dense(2 * D_IN, D_OUT), aggr = +)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end
end

@testitem "EdgeConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = EdgeConv(Dense(2 * D_IN, D_OUT), aggr = +)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "GINConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    nn = Dense(D_IN, D_OUT)

    l = GINConv(nn; ϵ = 0.01, aggr = mean)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end
    @test keys(Flux.trainable(l)) == (:nn,)

    l = GINConv(nn; ϵ = 0.5, train_eps = true, aggr = mean)
    @test keys(Flux.trainable(l)) == (:nn, :ϵ)
    @test l.ϵ == Float32[0.5]
    g = first(TEST_GRAPHS)
    test_gradients(l, g, g.x, rtol = RTOL_HIGH)

    @test GINConv(nn, 0.5).ϵ == 0.5

    x = g.x
    y = 1.5f0 .* x .+ x * adjacency_matrix(g, Float32)
    @test GINConv(identity, 0.5)(g, x) ≈ y
    @test GINConv(identity; ϵ = 0.5, train_eps = true)(g, x) ≈ y
end

@testitem "GINConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    nn = Dense(D_IN, D_OUT)
    l = GINConv(nn; train_eps = true, aggr = mean)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "NNConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    edim = 10
    nn = Dense(edim, D_OUT * D_IN)

    l = NNConv(D_IN => D_OUT, nn, tanh, bias = true, aggr = +)
    for g in TEST_GRAPHS
        g = GNNGraph(g, edata = rand(Float32, edim, g.num_edges))
        @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH)
    end
end

@testitem "NNConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    edim = 10
    nn = Dense(edim, D_OUT * D_IN)
    l = NNConv(D_IN => D_OUT, nn, tanh, bias = true, aggr = +)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        g = GNNGraph(g, edata = rand(Float32, edim, g.num_edges))
        @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "SAGEConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = SAGEConv(D_IN => D_OUT)
    @test l.aggr == mean

    l = SAGEConv(D_IN => D_OUT, tanh, bias = false, aggr = +)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, enzyme_dense = false)
    end
end

@testitem "SAGEConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = SAGEConv(D_IN => D_OUT)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "ResGatedGraphConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = ResGatedGraphConv(D_IN => D_OUT, tanh, bias = true)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end
end

@testitem "ResGatedGraphConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = ResGatedGraphConv(D_IN => D_OUT, tanh, bias = true)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "CGConv" setup=[TolSnippet, TestModule] begin
    using .TestModule

    edim = 10
    l = CGConv((D_IN, edim) => D_OUT, tanh, residual = false, bias = true)
    for g in TEST_GRAPHS
        g = GNNGraph(g, edata = rand(Float32, edim, g.num_edges))
        @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH)
    end

    # no edge features
    l1 = CGConv(D_IN => D_OUT, tanh, residual = false, bias = true)
    g1 = TEST_GRAPHS[1]
    @test l1(g1, g1.ndata.x) == l1(g1).ndata.x
    @test l1(g1, g1.ndata.x, nothing) == l1(g1).ndata.x
end

# @testitem "CGConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
#     using .TestModule
#     edim = 10
#     l = CGConv((D_IN, edim) => D_OUT, tanh, residual = false, bias = true)
#     for g in TEST_GRAPHS
#         g.graph isa AbstractSparseMatrix && continue
#         g = GNNGraph(g, edata = rand(Float32, edim, g.num_edges))
#         @test size(l(g, g.x, g.e)) == (D_OUT, g.num_nodes)
#         test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH, test_gpu = true)
#     end   
# end

@testitem "AGNNConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = AGNNConv(trainable=false, add_self_loops=false)
    @test l.β == [1.0f0]
    @test l.add_self_loops == false
    @test l.trainable == false
    Flux.trainable(l) == (;)

    l = AGNNConv(init_beta=2.0f0)
    @test l.β == [2.0f0]
    @test l.add_self_loops == true
    @test l.trainable == true 
    Flux.trainable(l) == (; β = [1f0])
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_IN, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH)
    end

    function agnn_ref(g, xj, xi, β)
        s, t = edge_index(g)
        cosine(a, b) = sum(a .* b) / sqrt(sum(abs2, a) * sum(abs2, b))
        y = zeros(Float32, size(xj, 1), size(xi, 2))
        for i in axes(xi, 2)
            js = s[t .== i]
            w = [exp(β * cosine(xi[:, i], xj[:, j])) for j in js]
            for (wk, j) in zip(w, js)
                y[:, i] .+= wk / sum(w) .* xj[:, j]
            end
        end
        return y
    end

    for g in TEST_GRAPHS
        @test l(g, g.x) ≈ agnn_ref(add_self_loops(g), g.x, g.x, 2.0f0)
    end

    g = TEST_GRAPHS[2]
    xj, xi = randn(Float32, D_IN, g.num_nodes), randn(Float32, D_IN, g.num_nodes)
    @test l(g, (xj, xi)) ≈ agnn_ref(add_self_loops(g), xj, xi, 2.0f0)
    l = AGNNConv(init_beta = 2.0f0, add_self_loops = false)
    @test l(g, (xj, xi)) ≈ agnn_ref(g, xj, xi, 2.0f0)
end

@testitem "AGNNConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = AGNNConv(trainable=false, add_self_loops=false)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_IN, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "MEGNetConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    l = MEGNetConv(D_IN => D_OUT, aggr = +)
    for g in TEST_GRAPHS
        g = GNNGraph(g, edata = rand(Float32, D_IN, g.num_edges))
        y = l(g, g.x, g.e)
        @test size(y[1]) == (D_OUT, g.num_nodes)
        @test size(y[2]) == (D_OUT, g.num_edges)
        function loss(l, g, x, e)
            ŷ = l(g, x, e)
            return mean(ŷ[1]) + sum(ŷ[2])
        end
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW; loss)
    end
end

@testitem "MEGNetConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = MEGNetConv(D_IN => D_OUT, aggr = +)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        g = GNNGraph(g, edata = rand(Float32, D_IN, g.num_edges))
        y = l(g, g.x, g.e)
        @test size(y[1]) == (D_OUT, g.num_nodes)
        @test size(y[2]) == (D_OUT, g.num_edges)
        function loss(l, g, x, e)
            y = l(g, x, e)
            return mean(y[1]) + sum(y[2])
        end
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW; loss, test_gpu = true)
    end   
end

@testitem "GMMConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    ein_channel = 10
    K = 5
    l = GMMConv((D_IN, ein_channel) => D_OUT, K = K)
    for g in TEST_GRAPHS
        g = GNNGraph(g, edata = rand(Float32, ein_channel, g.num_edges))
        y = l(g, g.x, g.e)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH)
    end
end

@testitem "GMMConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    ein_channel = 10
    K = 5
    l = GMMConv((D_IN, ein_channel) => D_OUT, K = K)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        g = GNNGraph(g, edata = rand(Float32, ein_channel, g.num_edges))
        y = l(g, g.x, g.e)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_HIGH, test_gpu = true)
    end
end

@testitem "SGConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    K = [1, 2, 3] # for different number of hops
    # Enzyme is skipped: it fails with an IllegalTypeAnalysisException on every
    # storage type, because `degree(g, T; edge_weight = l.use_edge_weight)` returns
    # a value whose type is only known at runtime (`Union{Nothing, AbstractVector}`)
    # and the k-hop loop propagates that union through each `propagate` call.
    for k in K
        l = SGConv(D_IN => D_OUT, k, add_self_loops = true)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH,
                           ad_backends = [Flux.AutoZygote(), Flux.AutoMooncake()])
        end

        l = SGConv(D_IN => D_OUT, k, add_self_loops = true)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH,
                           ad_backends = [Flux.AutoZygote(), Flux.AutoMooncake()])
        end
    end
end

@testitem "SGConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    k = 2
    l = SGConv(D_IN => D_OUT, k, add_self_loops = true)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end
end

@testitem "SGConv and TAGConv reuse their pullbacks" setup=[TolSnippet, TestModule] begin
    using .TestModule
    using Zygote: Zygote
    # A type created at runtime inside the layer makes Zygote generate
    # a new pullback at each call, so training gets slower and slower (#600).
    num_pullbacks() = sum(m -> count(!isnothing, Base.specializations(m)), methods(Zygote._pullback))
    g = TEST_GRAPHS[1]
    for l in [SGConv(D_IN => D_OUT), TAGConv(D_IN => D_OUT)]
        grad() = Zygote.gradient(l -> sum(l(g, g.x)), l)
        grad()
        n = num_pullbacks()
        grad()
        @test num_pullbacks() == n
    end
end

@testitem "TAGConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    K = [1, 2, 3]
    # Enzyme runs only on :sparse graphs: the other storage types hit the same
    # union-typed `degree(g, T; edge_weight = l.use_edge_weight)` problem as SGConv,
    # while Enzyme's type analysis happens to recover on :sparse.
    for k in K
        l = TAGConv(D_IN => D_OUT, k, add_self_loops = true)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH,
                           ad_backends = get_graph_type(g) == :sparse ?
                                         [Flux.AutoZygote(), Flux.AutoMooncake(), Flux.AutoEnzyme()] :
                                         [Flux.AutoZygote(), Flux.AutoMooncake()])
        end

        l = TAGConv(D_IN => D_OUT, k, add_self_loops = true)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH,
                           ad_backends = get_graph_type(g) == :sparse ?
                                         [Flux.AutoZygote(), Flux.AutoMooncake(), Flux.AutoEnzyme()] :
                                         [Flux.AutoZygote(), Flux.AutoMooncake()])
        end
    end
end

@testitem "TAGConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    k = 2
    l = TAGConv(D_IN => D_OUT, k, add_self_loops = true)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end
end

@testitem "EGNNConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    #TODO test gradient
    #TODO test gpu
    @testset "EGNNConv $GRAPH_T" for GRAPH_T in GRAPH_TYPES
        hin = 5
        hout = 5
        hidden = 5
        l = EGNNConv(hin => hout, hidden)
        g = rand_graph(10, 20, graph_type = GRAPH_T)
        x = rand(Float32, D_IN, g.num_nodes)
        h = randn(Float32, hin, g.num_nodes)
        hnew, xnew = l(g, h, x)
        @test size(hnew) == (hout, g.num_nodes)
        @test size(xnew) == (D_IN, g.num_nodes)
    end
end

@testitem "TransformerConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    ein = 2
    heads = 3
    # used like in Kool et al., 2019
    l = TransformerConv(D_IN * heads => D_IN; heads, add_self_loops = true,
                        root_weight = false, ff_channels = 10, skip_connection = true,
                        batch_norm = false)
    # batch_norm=false here for tests to pass; true in paper
    for g in TEST_GRAPHS
        g = GNNGraph(g, ndata = rand(Float32, D_IN * heads, g.num_nodes))
        @test size(l(g, g.x)) == (D_IN * heads, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_LOW)
    end
    # used like in Shi et al., 2021 
    l = TransformerConv((D_IN, ein) => D_IN; heads, gating = true,
                        bias_qkv = true)
    for g in TEST_GRAPHS
        g = GNNGraph(g, edata = rand(Float32, ein, g.num_edges))
        @test size(l(g, g.x, g.e)) == (D_IN * heads, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW)
    end
    # test averaging heads
    l = TransformerConv(D_IN => D_IN; heads, concat = false,
                        bias_root = false,
                        root_weight = false)
    for g in TEST_GRAPHS
        @test size(l(g, g.x)) == (D_IN, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_LOW)
    end
end

@testitem "TransformerConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    ein = 2
    heads = 3

    # used like in Shi et al., 2021 
    l = TransformerConv((D_IN, ein) => D_IN; heads, gating = true,
                        bias_qkv = true)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        g = GNNGraph(g, edata = rand(Float32, ein, g.num_edges))
        @test size(l(g, g.x, g.e)) == (D_IN * heads, g.num_nodes)
        test_gradients(l, g, g.x, g.e, rtol = RTOL_LOW, test_gpu = true)
    end
end


@testitem "DConv" setup=[TolSnippet, TestModule] begin
    using .TestModule
    K = [1, 2, 3] # for different number of hops
    for k in K
        l = DConv(D_IN => D_OUT, k)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
            test_gradients(l, g, g.x, rtol = RTOL_HIGH, ad_backends = [Flux.AutoZygote()])
        end
    end
end

@testitem "DConv numerical" setup=[TolSnippet, TestModule] begin
    using .TestModule

    # Independent dense reference for the DConv (DCRNN) diffusion convolution,
    # Li et al. (2018), https://arxiv.org/abs/1707.01926 (Eq. 2):
    #   H = Σ_{k=0}^{K-1} ( Θ_{k,1} (D_O⁻¹ W)ᵏ x + Θ_{k,2} (D_I⁻¹ Wᵀ)ᵏ x )
    # a bidirectional random-walk power series (no Chebyshev recurrence). Guards
    # isolated nodes (degree 0) to a 0 contribution, matching the layer. This checks
    # the forward *formula*, which `size` + `test_gradients` above cannot (see #592).
    # `v .* A` scales the rows of `A` by `v` (i.e. `Diagonal(v) * A`, without LinearAlgebra).
    function dconv_reference(l, g, x)
        A = Matrix(adjacency_matrix(g, eltype(x); weighted = true))
        sinv(d) = iszero(d) ? zero(d) : inv(d)
        Pf = sinv.(vec(sum(A, dims = 2))) .* A      # D_O⁻¹ W  (forward)
        Pb = sinv.(vec(sum(A, dims = 1))) .* A'     # D_I⁻¹ Wᵀ (backward)
        Xn = collect(x')
        h = zero(l.weights[1, 1, :, :] * x)
        Sf, Sb = Xn, Xn
        for d in 0:(l.k - 1)
            if d > 0
                Sf = Pf * Sf
                Sb = Pb * Sb
            end
            h = h .+ l.weights[1, d + 1, :, :] * Sf' .+ l.weights[2, d + 1, :, :] * Sb'
        end
        return h .+ l.bias
    end

    # A directed, weighted graph exercises the forward/backward asymmetry and the
    # degree normalization; the fixture graphs (undirected/unweighted) additionally
    # cover isolated nodes and the :coo/:dense/:sparse storage paths.
    g_dir = GNNGraph([1, 1, 2, 3, 4, 4], [2, 3, 3, 4, 1, 2],
                     Float32[0.5, 1.0, 2.0, 0.3, 0.7, 1.5]; num_nodes = 4)
    x_dir = rand(Float32, D_IN, 4)

    for k in 1:3, (g, x) in [(g_dir, x_dir); [(g, g.x) for g in TEST_GRAPHS]]
        l = DConv(D_IN => D_OUT, k)
        @test l(g, x) ≈ dconv_reference(l, g, x) rtol=1e-4
    end
end

@testitem "DConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = DConv(D_IN => D_OUT, 2)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        @test size(l(g, g.x)) == (D_OUT, g.num_nodes)
        test_gradients(l, g, g.x, rtol = RTOL_HIGH, test_gpu = true)
    end   
end

@testitem "SpatialConv" setup=[TolSnippet, TestModule] begin
    using .TestModule

    # plain Julia reference, independent of the message passing in GNNlib
    function spatialconv_reference(l, g, x, pos)
        (nin, _), out = l.ch
        U, b = l.dense_pos.weight, l.dense_pos.bias
        h = zeros(eltype(x), nin, l.K, g.num_nodes)
        edges = collect(zip(edge_index(g)...))
        l.add_self_loops && append!(edges, [(i, i) for i in 1:(g.num_nodes)])
        for (j, i) in edges, k in 1:(l.K), c in 1:nin
            r = (k - 1) * nin + c
            h[c, k, i] += max(0, sum(U[r, :] .* (pos[:, j] .- pos[:, i])) + b[r]) * x[c, j]
        end
        return l.dense_out.σ.(l.dense_out.weight * reshape(h, nin * l.K, :) .+
                              l.dense_out.bias)
    end

    pdim, K = 2, 3

    @testset "matches reference, add_self_loops = $add_self_loops" for add_self_loops in (true, false)
        l = SpatialConv((D_IN, pdim) => D_OUT, tanh; K, add_self_loops)
        for g in TEST_GRAPHS
            pos = randn(Float32, pdim, g.num_nodes)
            y = l(g, g.x, pos)
            @test size(y) == (D_OUT, g.num_nodes)
            @test y ≈ spatialconv_reference(l, g, g.x, pos)
        end
    end

    @testset "equals a convolution on a regular grid" begin
        # On a 1d grid, with neighbors at relative positions -1, 0, 1, the three filters
        # relu(p), relu(-p) and relu(1) pick out the right neighbor, the left one, and the sum of all.
        w = Float32[2, -3, 5]      # weights of the left neighbor, the node, the right neighbor
        l = SpatialConv((1, 1) => 1; K = 3, bias = false)
        l.dense_pos.weight .= Float32[1; -1; 0;;]
        l.dense_pos.bias .= Float32[0, 0, 1]
        l.dense_out.weight .= Float32[w[3]-w[2] w[1]-w[2] w[2]]
        n = 6
        g = GNNGraph([1:(n - 1); 2:n], [2:n; 1:(n - 1)])
        x = randn(Float32, 1, n)
        # Flux flips the kernel
        conv = Flux.Conv(reshape(reverse(w), 3, 1, 1), false; pad = 1)
        @test vec(l(g, x, Float32.((1:n)'))) ≈ vec(conv(reshape(x, n, 1, 1)))
    end

    @testset "invariant to translations" begin
        l = SpatialConv((D_IN, pdim) => D_OUT; K)
        g = TEST_GRAPHS[1]
        pos = randn(Float32, pdim, g.num_nodes)
        @test l(g, g.x, pos .+ Float32[2, -1]) ≈ l(g, g.x, pos)
    end

    @testset "batched graphs, graphs without edges or nodes" begin
        l = SpatialConv((D_IN, pdim) => D_OUT; K)
        g1 = rand_graph(5, 10, ndata = (
            x = rand(Float32, D_IN, 5), pos = rand(Float32, pdim, 5)))
        g2 = GNNGraph(Int[], Int[]; num_nodes = 2,
            ndata = (x = rand(Float32, D_IN, 2), pos = rand(Float32, pdim, 2)))
        g = Flux.batch([g1, g2])
        @test l(g, g.x, g.pos) ≈ hcat(l(g1, g1.x, g1.pos), l(g2, g2.x, g2.pos))
        l = SpatialConv((D_IN, pdim) => D_OUT; K, add_self_loops = false)
        @test l(g2, g2.x, g2.pos) == repeat(l.dense_out.bias, 1, 2)
        g0 = GNNGraph(Int[], Int[]; num_nodes = 0)
        @test size(l(g0, zeros(Float32, D_IN, 0), zeros(Float32, pdim, 0))) == (D_OUT, 0)
    end

    @testset "edge features" begin
        g = rand_graph(5, 10, edata = rand(Float32, 2, 10))
        x, pos = rand(Float32, D_IN, 5), rand(Float32, pdim, 5)
        @test_throws ArgumentError SpatialConv((D_IN, pdim) => D_OUT; K)(g, x, pos)
        l = SpatialConv((D_IN, pdim) => D_OUT; K, add_self_loops = false)
        @test size(l(g, x, pos)) == (D_OUT, 5)
    end

    @testset "gradients" begin
        l = SpatialConv((D_IN, pdim) => D_OUT, tanh; K)
        for g in TEST_GRAPHS
            pos = randn(Float32, pdim, g.num_nodes)
            test_gradients(l, g, g.x, pos, rtol = 1e-3, atol = 1e-4)
        end
    end

    @testset "constructor and show" begin
        l = SpatialConv((D_IN, pdim) => D_OUT, relu; K, init = Flux.ones32)
        @test all(==(1), l.dense_pos.weight)
        @test all(==(1), l.dense_pos.bias)
        @test all(==(1), l.dense_out.weight)
        @test length(Flux.trainables(l)) == 4
        @test length(Flux.trainables(SpatialConv((D_IN, pdim) => D_OUT; bias = false))) == 3
        @test sprint(show, l) == "SpatialConv((3, 2) => 5, relu, K=3)"
        # a self loop is not ignored by the freshly initialized filters
        @test !iszero(SpatialConv((D_IN, pdim) => D_OUT; K).dense_pos.bias)
    end
end

@testitem "SpatialConv GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    l = SpatialConv((D_IN, 2) => D_OUT, tanh; K = 3)
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        pos = randn(Float32, 2, g.num_nodes)
        test_gradients(l, g, g.x, pos, rtol = 1e-3, atol = 1e-4, test_gpu = true)
    end
end
