@testitem "GAT weight initialization" begin
    using Lux, Random

    for layer in (GATConv, GATv2Conv)
        l = layer(3 => 4; heads = 2)
        ps, _ = Lux.setup(Xoshiro(0), l)
        @test ps.a == first(Lux.setup(Xoshiro(0), l)).a
        @test ps.a != first(Lux.setup(Xoshiro(1), l)).a
    end

    init_weight(rng::AbstractRNG, dims...) = ones(Float32, dims...)
    l = GATConv((3, 2) => 4; heads = 2, add_self_loops = false, init_weight)
    ps, _ = Lux.setup(Xoshiro(0), l)
    @test all(isone, ps.a)
    @test all(isone, ps.dense_x.weight)
    @test all(isone, ps.dense_e.weight)
end

@testitem "GATConv show" setup=[TestModuleLux] begin
    using .TestModuleLux

    @test sprint(show, GATConv(6 => 8)) ==
          "GATConv(6 => 8, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; heads = 2)) ==
          "GATConv(6 => 8, heads=2, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; concat = false)) ==
          "GATConv(6 => 8, concat=false, negative_slope=0.2)"
    @test sprint(show, GATConv(6 => 8; heads = 2, concat = false)) ==
          "GATConv(6 => 8, heads=2, concat=false, negative_slope=0.2)"
end

@testitem "GATv2Conv show" setup=[TestModuleLux] begin
    using .TestModuleLux

    @test sprint(show, GATv2Conv(6 => 8)) ==
          "GATv2Conv(6 => 8, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; heads = 2)) ==
          "GATv2Conv(6 => 8, heads=2, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; concat = false)) ==
          "GATv2Conv(6 => 8, concat=false, negative_slope=0.2)"
    @test sprint(show, GATv2Conv(6 => 8; heads = 2, concat = false)) ==
          "GATv2Conv(6 => 8, heads=2, concat=false, negative_slope=0.2)"
end

@testitem "GATConv / GATv2Conv dropout testmode and RNG" setup=[TestModuleLux] begin
    using .TestModuleLux
    using Zygote
    rng = StableRNG(0)
    g = rand_graph(rng, 10, 30)
    x = randn(rng, Float32, 4, 10)

    for Layer in (GATConv, GATv2Conv)
        l = Layer(4 => 4; heads = 2, dropout = 0.5)
        ps, st = Lux.setup(Xoshiro(0), l)
        @test LuxCore.statelength(l) == LuxCore.statelength(st)

        # Test mode -> deterministic, rng unchanged, type inferred
        st_test = Lux.testmode(st)
        y1, st1 = VERSION >= v"1.12" ? (@inferred l(g, x, ps, st_test)) : l(g, x, ps, st_test)
        y2, st2 = l(g, x, ps, st_test)
        @test y1 == y2
        @test st1 == st_test

        # Train mode -> reproducible from identical st, advances rng, type inferred
        y3, st3 = VERSION >= v"1.12" ? (@inferred l(g, x, ps, st)) : l(g, x, ps, st)
        y4, _ = l(g, x, ps, st)
        @test y3 == y4
        @test st3 !== st

        # Subsequent step with advanced state produces a different mask
        y5, _ = l(g, x, ps, st3)
        @test y5 != y3

        # Empty NamedTuple() state still works via fallback
        y_empty_st, st_empty = l(g, x, ps, NamedTuple())
        @test size(y_empty_st) == (8, 10)
        @test st_empty == NamedTuple()

        # AD in train mode is reproducible for identical (ps, st) and in test mode
        gs1 = Zygote.gradient((x, ps) -> mean(first(l(g, x, ps, st))), x, ps)
        gs2 = Zygote.gradient((x, ps) -> mean(first(l(g, x, ps, st))), x, ps)
        @test gs1[1] == gs2[1]
        gs_test = Zygote.gradient((x, ps) -> mean(first(l(g, x, ps, st_test))), x, ps)
        @test gs_test[1] !== nothing && gs_test[2] !== nothing

        # GNNChain testmode / trainmode propagation and distinct initial RNGs
        chain = GNNChain(Layer(4 => 4; heads = 2, dropout = 0.5),
                         Layer(8 => 4; heads = 1, dropout = 0.5))
        ps_c, st_c = Lux.setup(Xoshiro(0), chain)
        @test st_c.layers.layer_1.rng != st_c.layers.layer_2.rng
        st_c_test = Lux.testmode(st_c)
        yc_t1, _ = chain(g, x, ps_c, st_c_test)
        yc_t2, _ = chain(g, x, ps_c, st_c_test)
        @test yc_t1 == yc_t2
        yc1, st_c1 = chain(g, x, ps_c, st_c)
        yc2, _ = chain(g, x, ps_c, st_c1)
        @test yc1 != yc2

        # Edge features with dropout > 0
        ein = 3
        e = randn(rng, Float32, ein, g.num_edges)
        le = Layer((4, ein) => 4; heads = 2, add_self_loops = false, dropout = 0.5)
        ps_e, st_e = Lux.setup(Xoshiro(0), le)
        ye1, st_e1 = le(g, x, e, ps_e, st_e)
        ye2, _ = le(g, x, e, ps_e, st_e1)
        @test ye1 != ye2
        st_e_test = Lux.testmode(st_e)
        @test le(g, x, e, ps_e, st_e_test)[1] == le(g, x, e, ps_e, st_e_test)[1]

        # Empty edges with dropout > 0
        g_empty = GNNGraph(Int[], Int[]; num_nodes = 4)
        x_empty = randn(rng, Float32, 4, 4)
        l_empty = Layer(4 => 4; heads = 2, add_self_loops = false, dropout = 0.5)
        ps_em, st_em = Lux.setup(Xoshiro(0), l_empty)
        @test l_empty(g_empty, x_empty, ps_em, st_em)[1] == l_empty(g_empty, x_empty, ps_em, st_em)[1]

        # Bipartite tuple input with dropout > 0
        hg = rand_bipartite_heterograph(rng, (4, 5), 16)
        sg = edge_type_subgraph(hg, (:A, :to, :B))
        x_bip = (randn(rng, Float32, 4, 4), randn(rng, Float32, 4, 5))
        lb = Layer(4 => 4; heads = 2, add_self_loops = false, dropout = 0.5)
        ps_b, st_b = Lux.setup(Xoshiro(0), lb)
        yb1, st_b1 = lb(sg, x_bip, ps_b, st_b)
        yb2, _ = lb(sg, x_bip, ps_b, st_b1)
        @test yb1 != yb2
        st_b_test = Lux.testmode(st_b)
        @test lb(sg, x_bip, ps_b, st_b_test)[1] == lb(sg, x_bip, ps_b, st_b_test)[1]

        # Zero dropout remains deterministic in training mode and passes test_lux_layer
        l0 = Layer(4 => 4; heads = 2, dropout = 0.0)
        ps0, st0 = Lux.setup(Xoshiro(0), l0)
        @test l0(g, x, ps0, st0)[1] == l0(g, x, ps0, st0)[1]
        test_lux_layer(rng, l0, g, x, outputsize = (8,))
    end
end

@testitem "layers/conv" setup=[TestModuleLux] begin
    using .TestModuleLux
    
    rng = StableRNG(1234)
    g = rand_graph(rng, 10, 40)
    in_dims = 3
    out_dims = 5
    x = randn(rng, Float32, in_dims, 10)

    @testset "GCNConv" begin
        l = GCNConv(in_dims => out_dims, tanh)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end

    @testset "ChebConv" begin
        l = ChebConv(in_dims => out_dims, 2)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end

    @testset "GraphConv" begin
        l = GraphConv(in_dims => out_dims, tanh)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end

    @testset "AGNNConv" begin
        l = AGNNConv(init_beta=1.0f0)
        test_lux_layer(rng, l, g, x, sizey=(in_dims, 10))

        # bipartite input vs homogeneous layer on the graph with nodes A ∪ B
        s, t = [1, 1, 2, 2], [1, 2, 2, 3]
        hg = GNNHeteroGraph((:A, :to, :B) => (s, t), num_nodes = Dict(:A => 2, :B => 3))
        xA, xB = randn(rng, Float32, in_dims, 2), randn(rng, Float32, in_dims, 3)
        ps, st = LuxCore.setup(rng, l)
        y, _ = l(hg, (xA, xB), ps, st)
        ŷ, _ = AGNNConv(init_beta=1.0f0, add_self_loops=false)(GNNGraph(s, t .+ 2, num_nodes = 5), [xA xB], ps, st)
        @test y ≈ ŷ[:, 3:5]
    end

    @testset "EdgeConv" begin
        nn = Chain(Dense(2*in_dims => 2, tanh), Dense(2 => out_dims))
        l = EdgeConv(nn, aggr = +)
        test_lux_layer(rng, l, g, x, sizey=(out_dims,10), container=true)
    end
    
    @testset  "CGConv" begin
        l = CGConv(in_dims => in_dims, residual = true)
        test_lux_layer(rng, l, g, x, outputsize=(in_dims,), container=true)
    end

    @testset "DConv" begin
        l = DConv(in_dims => out_dims, 2)
        test_lux_layer(rng, l, g, x, outputsize=(5,))
    end

    @testset "EGNNConv" begin
        hin = 6
        hout = 7
        hidden = 8
        l = EGNNConv(hin => hout, hidden)
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        h = randn(rng, Float32, hin, g.num_nodes)
        (hnew, xnew), stnew = l(g, h, x, ps, st)
        @test size(hnew) == (hout, g.num_nodes)
        @test size(xnew) == (in_dims, g.num_nodes)
    end

    @testset "GATConv" begin
        x = randn(rng, Float32, 6, 10)

        l = GATConv(6 => 8, heads=2)
        test_lux_layer(rng, l, g, x, outputsize=(16,))

        l = GATConv(6 => 8, heads=2, concat=false)
        test_lux_layer(rng, l, g, x, outputsize=(8,))

        #TODO test edge
    end

    @testset "GATv2Conv" begin
        x = randn(rng, Float32, 6, 10)

        l = GATv2Conv(6 => 8, heads=2)
        test_lux_layer(rng, l, g, x, outputsize=(16,))

        l = GATv2Conv(6 => 8, heads=2, concat=false)
        test_lux_layer(rng, l, g, x, outputsize=(8,))

        #TODO test edge
    end

    @testset "SGConv" begin
        l = SGConv(in_dims => out_dims, 2)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end

    @testset "GatedGraphConv" begin
        l = GatedGraphConv(in_dims, 3)
        test_lux_layer(rng, l, g, x, outputsize=(in_dims,))

        ps, st = LuxCore.setup(rng, l)
        @test l(g, (x, x), ps, st)[1] == l(g, x, ps, st)[1]
        sg = edge_type_subgraph(rand_bipartite_heterograph(rng, (4, 6), 10), (:A, :to, :B))
        y, _ = l(sg, (randn(rng, Float32, 2, 4), randn(rng, Float32, in_dims, 6)), ps, st)
        @test size(y) == (in_dims, 6)
    end

    @testset "GINConv" begin
        nn = Chain(Dense(in_dims => out_dims, tanh), Dense(out_dims => out_dims))
        l = GINConv(nn; ϵ = 0.5)
        test_lux_layer(rng, l, g, x, sizey=(out_dims,g.num_nodes), container=true)
        ps = LuxCore.initialparameters(rng, l)
        @test !hasproperty(ps, :ϵ)

        l = GINConv(nn; ϵ = 0.5, train_eps = true)
        test_lux_layer(rng, l, g, x, sizey=(out_dims,g.num_nodes), container=true)
        ps = LuxCore.initialparameters(rng, l)
        @test ps.ϵ == Float32[0.5]

        @test GINConv(nn, 0.5).ϵ == 0.5

        y = 1.5f0 .* x .+ x * adjacency_matrix(g, Float32)
        for l in (GINConv(NoOpLayer(), 0.5), GINConv(NoOpLayer(); ϵ = 0.5, train_eps = true))
            ps, st = LuxCore.setup(rng, l)
            @test first(l(g, x, ps, st)) ≈ y
        end
    end

    @testset "MEGNetConv" begin
        l = MEGNetConv(in_dims => out_dims)
    
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
    
        e = randn(rng, Float32, in_dims, g.num_edges) 
        (x_new, e_new), st_new = l(g, x, e, ps, st)   
    
        @test size(x_new) == (out_dims, g.num_nodes)
        @test size(e_new) == (out_dims, g.num_edges)

        ϕe = Chain(Dense(3in_dims => out_dims), BatchNorm(out_dims))
        ϕv = Chain(Dense(in_dims + out_dims => out_dims), Dense(out_dims => out_dims))
        l = MEGNetConv(in_dims, out_dims, ϕe, ϕv)
        ps, st = LuxCore.setup(rng, l)
        _, st_new = l(g, x, e, ps, st)

        @test typeof(st_new) == typeof(st)
        @test st_new.ϕe.layer_2.running_mean != st.ϕe.layer_2.running_mean
        _, st_newer = l(g, x, e, ps, st_new)
        @test typeof(st_newer) == typeof(st)
    end

    @testset "NNConv" begin
        n_in = 3
        n_in_edge = 10
        n_out = 5

        s = [1,1,2,3]
        t = [2,3,1,1]
        g2 = GNNGraph(s, t)

        nn = Dense(n_in_edge => n_out * n_in)
        l = NNConv(n_in => n_out, nn, tanh, aggr = +)
        x = randn(Float32, n_in, g2.num_nodes)
        e = randn(Float32, n_in_edge, g2.num_edges)
        test_lux_layer(rng, l, g2, x; outputsize=(n_out,), e, container=true)

        # The returned state has the same structure as the input state,
        # so it can be fed back into the layer (as in a training loop).
        nn = Chain(Dense(n_in_edge => n_out * n_in), BatchNorm(n_out * n_in))
        l = NNConv(n_in => n_out, nn, tanh, aggr = +)
        ps, st = LuxCore.setup(rng, l)
        y, st′ = l(g2, x, e, ps, st)
        @test typeof(st′) == typeof(st)
        @test st′.nn.layer_2.running_mean != st.nn.layer_2.running_mean
        y′, st″ = l(g2, x, e, ps, st′)
        @test typeof(st″) == typeof(st)

        # bipartite (xj, xi) input matches the homogeneous layer on the graph with nodes [A; B]
        l = NNConv(n_in => n_out, Dense(n_in_edge => n_out * n_in), tanh)
        ps, st = LuxCore.setup(rng, l)
        s, t = [1, 1, 2], [1, 2, 3]
        gb = GNNHeteroGraph((:A, :to, :B) => (s, t); num_nodes = Dict(:A => 2, :B => 3))
        xA, xB = randn(rng, Float32, n_in, 2), randn(rng, Float32, n_in, 3)
        eb = randn(rng, Float32, n_in_edge, 3)
        yb, _ = l(gb, (xA, xB), eb, ps, st)
        yu, _ = l(GNNGraph(s, 2 .+ t, num_nodes = 5), hcat(xA, xB), eb, ps, st)
        @test yb ≈ yu[:, 3:end]
    end

    @testset "GMMConv" begin
        ein_dims = 4
        e = randn(rng, Float32, ein_dims, g.num_edges)
        l = GMMConv((in_dims, ein_dims) => out_dims, tanh; K = 2, residual = false)
        test_lux_layer(rng, l, g, x; outputsize=(out_dims,), e)

        # bipartite subgraph with edge features read from the graph,
        # against the same graph with the union of the nodes
        ps, st = LuxCore.setup(rng, l)
        hg = rand_bipartite_heterograph(rng, (4, 6), 12;
                edata = Dict((:A, :to, :B) => randn(rng, Float32, ein_dims, 12)))
        sg = edge_type_subgraph(hg, (:A, :to, :B))
        xA, xB = randn(rng, Float32, in_dims, 4), randn(rng, Float32, in_dims, 6)
        y, _ = l(sg, (xA, xB), ps, st)
        s, t = edge_index(sg)
        gu = GNNGraph(s, t .+ 4; num_nodes = 10, edata = edge_features(sg))
        @test y ≈ l(gu, hcat(xA, xB), ps, st)[1][:, 5:10]
    end

    @testset "ResGatedGraphConv" begin
        l = ResGatedGraphConv(in_dims => out_dims, tanh)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end

    @testset "SAGEConv" begin
        l = SAGEConv(in_dims => out_dims, tanh)
        test_lux_layer(rng, l, g, x, outputsize=(out_dims,))
    end
end
