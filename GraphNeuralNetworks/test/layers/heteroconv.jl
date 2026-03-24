@testitem "HeteroGraphConv" setup=[TestModule] begin
    using .TestModule
    d, n = 3, 5
    g = rand_bipartite_heterograph((n, 2*n), 15)
    hg = rand_bipartite_heterograph((2,3), 6)

    model = HeteroGraphConv([(:A,:to,:B) => GraphConv(d => d), 
                            (:B,:to,:A) => GraphConv(d => d)])

    for x in [
                (A = rand(Float32, d, n), B = rand(Float32, d, 2n)),
                Dict(:A => rand(Float32, d, n), :B => rand(Float32, d, 2n)) 
             ]
        # x = (A = rand(Float32, d, n), B = rand(Float32, d, 2n))
        x = Dict(:A => rand(Float32, d, n), :B => rand(Float32, d, 2n)) 
      
        y = model(g, x)

        grad, dx = gradient((model, x) -> sum(model(g, x)[1]) + sum(model(g, x)[2].^2), model, x)
        yhat, (ngrad, ndx) = finitediff_withgradient((model, x) -> sum(model(g, x)[1]) + sum(model(g, x)[2].^2), model, x)

        @test grad.layers[1].weight1 ≈ ngrad.layers[1].weight1  rtol=1e-3
        @test grad.layers[1].weight2 ≈ ngrad.layers[1].weight2  rtol=1e-3
        @test grad.layers[1].bias ≈ ngrad.layers[1].bias        rtol=1e-3
        @test grad.layers[2].weight1 ≈ ngrad.layers[2].weight1  rtol=1e-3
        @test grad.layers[2].weight2 ≈ ngrad.layers[2].weight2  rtol=1e-3
        @test grad.layers[2].bias ≈ ngrad.layers[2].bias        rtol=1e-3

        @test dx[:A] ≈ ndx[:A]        rtol=1e-3
        @test dx[:B] ≈ ndx[:B]        rtol=1e-3
    end

    @testset "Constructor from pairs" begin
        layer = HeteroGraphConv((:A, :to, :B) => GraphConv(64 => 32, tanh),
                                (:B, :to, :A) => GraphConv(64 => 32, tanh));
        @test length(layer.etypes) == 2
    end

    @testset "Destination node aggregation" begin
        # deterministic setup to validate the aggregation
        d, n = 3, 5
        g = GNNHeteroGraph(((:A, :to, :B) => ([1, 1, 2, 3], [1, 2, 2, 3]),
                (:B, :to, :A) => ([1, 1, 2, 3], [1, 2, 2, 3]),
                (:C, :to, :A) => ([1, 1, 2, 3], [1, 2, 2, 3])); num_nodes = Dict(:A => n, :B => n, :C => n))
        model = HeteroGraphConv([
                (:A, :to, :B) => GraphConv(d => d, init = ones, bias = false),
                (:B, :to, :A) => GraphConv(d => d, init = ones, bias = false),
                (:C, :to, :A) => GraphConv(d => d, init = ones, bias = false)]; aggr = +)
        x = (A = rand(Float32, d, n), B = rand(Float32, d, n), C = rand(Float32, d, n))
        y = model(g, x)
        weights = ones(Float32, d, d)

        ### Test default summation aggregation
        # B2 has 2 edges from A and itself (sense check)
        expected = sum(weights * x.A[:, [1, 2]]; dims = 2) .+ weights * x.B[:, [2]]
        output = y.B[:, [2]]
        @test expected ≈ output

        # B5 has only itself
        @test weights * x.B[:, [5]] ≈ y.B[:, [5]]

        # A1 has 1 edge from B, 1 from C and twice itself
        expected = sum(weights * x.B[:, [1]] + weights * x.C[:, [1]]; dims = 2) .+
                   2 * weights * x.A[:, [1]]
        output = y.A[:, [1]]
        @test expected ≈ output

        # A2 has 2 edges from B, 2 from C and twice itself
        expected = sum(weights * x.B[:, [1, 2]] + weights * x.C[:, [1, 2]]; dims = 2) .+
                   2 * weights * x.A[:, [2]]
        output = y.A[:, [2]]
        @test expected ≈ output

        # A5 has only itself but twice
        @test 2 * weights * x.A[:, [5]] ≈ y.A[:, [5]]

        #### Test different aggregation function
        model2 = HeteroGraphConv([
                (:A, :to, :B) => GraphConv(d => d, init = ones, bias = false),
                (:B, :to, :A) => GraphConv(d => d, init = ones, bias = false),
                (:C, :to, :A) => GraphConv(d => d, init = ones, bias = false)]; aggr = -)
        y2 = model2(g, x)
        # B no change
        @test y.B ≈ y2.B

        # A1 has 1 edge from B, 1 from C, itself cancels out
        expected = sum(weights * x.B[:, [1]] - weights * x.C[:, [1]]; dims = 2)
        output = y2.A[:, [1]]
        @test expected ≈ output

        # A2 has 2 edges from B, 2 from C, itself cancels out
        expected = sum(weights * x.B[:, [1, 2]] - weights * x.C[:, [1, 2]]; dims = 2)
        output = y2.A[:, [2]]
        @test expected ≈ output
    end

    @testset "CGConv" begin
        x = (A = rand(Float32, 4,2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv( (:A, :to, :B) => CGConv(4 => 2, tanh),
                                    (:B, :to, :A) => CGConv(4 => 2, tanh));
        y = layers(hg, x); 
        @test size(y.A) == (2,2) && size(y.B) == (2,3)
    end

    @testset "EdgeConv" begin
        x = (A = rand(Float32, 4,2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv( (:A, :to, :B) => EdgeConv(Dense(2 * 4, 2), aggr = +),
                                    (:B, :to, :A) => EdgeConv(Dense(2 * 4, 2), aggr = +));
        y = layers(hg, x); 
        @test size(y.A) == (2,2) && size(y.B) == (2,3)
    end
  
    @testset "SAGEConv" begin
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => SAGEConv(4 => 2, tanh, bias = false, aggr = +),
                                 (:B, :to, :A) => SAGEConv(4 => 2, tanh, bias = false, aggr = +));
        y = layers(hg, x); 
        @test size(y.A) == (2, 2) && size(y.B) == (2, 3)
    end

    @testset "GATConv" begin
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => GATConv(4 => 2),
                                 (:B, :to, :A) => GATConv(4 => 2));
        y = layers(hg, x); 
        @test size(y.A) == (2, 2) && size(y.B) == (2, 3)
    end

    @testset "GINConv" begin
        x = (A = rand(4, 2), B = rand(4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => GINConv(Dense(4, 2), 0.4),
                                    (:B, :to, :A) => GINConv(Dense(4, 2), 0.4));
        y = layers(hg, x); 
        @test size(y.A) == (2, 2) && size(y.B) == (2, 3)
    end

    @testset "ResGatedGraphConv" begin   
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => ResGatedGraphConv(4 => 2),
                                 (:B, :to, :A) => ResGatedGraphConv(4 => 2));
        y = layers(hg, x); 
        @test size(y.A) == (2, 2) && size(y.B) == (2, 3)
    end

    @testset "GATv2Conv" begin
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => GATv2Conv(4 => 2),
                                 (:B, :to, :A) => GATv2Conv(4 => 2));
        y = layers(hg, x); 
        @test size(y.A) == (2, 2) && size(y.B) == (2, 3)
    end
    
    @testset "GCNConv" begin
        g = rand_bipartite_heterograph((2,3), 6)
        x = (A = rand(Float32, 4,2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv( (:A, :to, :B) => GCNConv(4 => 2, tanh),
                                    (:B, :to, :A) => GCNConv(4 => 2, tanh));
        y = layers(g, x);
        @test size(y.A) == (2,2) && size(y.B) == (2,3)
    end

    @testset "AGNNConv" begin
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        layers = HeteroGraphConv((:A, :to, :B) => AGNNConv(init_beta = 2.0f0),
                                 (:B, :to, :A) => AGNNConv(init_beta = 2.0f0))
        y = layers(hg, x)
        # reference: homogeneous layer on the graph with nodes A ∪ B;
        # no self loops are added to relations between different node types
        sAB, tAB = edge_index(hg, (:A, :to, :B))
        sBA, tBA = edge_index(hg, (:B, :to, :A))
        g = GNNGraph([sAB; sBA .+ 2], [tAB .+ 2; tBA], num_nodes = 5)
        ŷ = AGNNConv(init_beta = 2.0f0, add_self_loops = false)(g, [x.A x.B])
        @test y.A ≈ ŷ[:, 1:2]
        @test y.B ≈ ŷ[:, 3:5]

        s, t = [1, 2, 3, 3], [2, 3, 1, 2]
        hg_AA = GNNHeteroGraph((:A, :to, :A) => (s, t))
        x = rand(Float32, 4, 3)
        y = HeteroGraphConv((:A, :to, :A) => AGNNConv())(hg_AA, (; A = x))
        @test y.A ≈ AGNNConv()(GNNGraph(s, t), x)
    end

    @testset "GatedGraphConv" begin
        function gated_ref(l, s, t, xj, xi; evolve_src)
            pad(x) = vcat(x, zeros(Float32, l.dims - size(x, 1), size(x, 2)))
            h, hj = pad(xi), pad(xj)
            for k in 1:l.num_layers
                src = evolve_src ? h : hj
                m = zeros(Float32, l.dims, size(h, 2))
                for (j, i) in zip(s, t)
                    m[:, i] .+= l.weight[:, :, k] * src[:, j]
                end
                _, h = l.gru(m, h)
            end
            return h
        end

        eAB = ([1, 1, 2, 3], [1, 2, 2, 4])
        eBA = ([1, 2, 4, 4], [1, 1, 3, 2])
        eAA = ([1, 2, 3], [2, 3, 1])
        g = GNNHeteroGraph(((:A, :to, :B) => eAB, (:B, :to, :A) => eBA, (:A, :to, :A) => eAA);
                           num_nodes = Dict(:A => 3, :B => 4))
        x = (A = rand(Float32, 3, 3), B = rand(Float32, 2, 4))
        layers = HeteroGraphConv((:A, :to, :B) => GatedGraphConv(4, 3),
                                 (:B, :to, :A) => GatedGraphConv(4, 3),
                                 (:A, :to, :A) => GatedGraphConv(4, 3))
        y = layers(g, x)
        @test size(y.A) == (4, 3) && size(y.B) == (4, 4)

        lAB, lBA, lAA = layers.layers
        @test y.B ≈ gated_ref(lAB, eAB..., x.A, x.B; evolve_src = false)
        @test y.A ≈ gated_ref(lBA, eBA..., x.B, x.A; evolve_src = false) +
                    gated_ref(lAA, eAA..., x.A, x.A; evolve_src = true)

        loss(x) = sum(layers(g, x).A) + sum(abs2, layers(g, x).B)
        dx = gradient(loss, x)[1]
        _, ndx = finitediff_withgradient(loss, x)
        @test dx.A ≈ ndx[1].A rtol=1e-3
        @test dx.B ≈ ndx[1].B rtol=1e-3
    end

    @testset "NNConv" begin
        nA, nB = 2, 3
        nedges = 6
        g = rand_bipartite_heterograph((nA, nB), nedges;
            edata = Dict((:A, :to, :B) => (e = rand(Float32, 5, nedges),),
                        (:B, :to, :A) => (e = rand(Float32, 5, nedges),))
        )
        x = (A = rand(Float32, 4, nA), B = rand(Float32, 4, nB))
        nn = Dense(5 => 4 * 2)
        layers = HeteroGraphConv((:A, :to, :B) => NNConv(4 => 2, nn, tanh),
                                 (:B, :to, :A) => NNConv(4 => 2, nn, tanh))
        y = layers(g, x)
        @test size(y.A) == (2, nA) && size(y.B) == (2, nB)
    end
end
