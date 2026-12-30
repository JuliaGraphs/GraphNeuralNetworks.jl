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

    @testset "$L with empty relations" for L in (GATConv, GATv2Conv)
        g = GNNHeteroGraph(((:A, :to, :B) => ([1, 2], [3, 4]),
                            (:B, :to, :A) => (Int[], Int[]),
                            (:C, :to, :A) => (Int[], Int[]),
                            (:A, :to, :C) => (Int[], Int[]));
                           num_nodes = Dict(:A => 3, :B => 5, :C => 0))
        x = (A = rand(Float32, 4, 3), B = rand(Float32, 4, 5), C = rand(Float32, 4, 0))
        layers = HeteroGraphConv([et => L(4 => 2; heads = 2) for et in g.etypes])
        y = layers(g, x)
        @test size(y.A) == (4, 3) && size(y.B) == (4, 5) && size(y.C) == (4, 0)
        @test y.A == zeros(Float32, 4, 3) # only edgeless relations point to A

        f(x) = sum(sum, layers(g, x))
        dx = gradient(f, x)[1]
        _, (ndx,) = finitediff_withgradient(f, x)
        @test dx.A ≈ ndx.A rtol = 1e-3
    end

    @testset "AGNNConv with empty relations" begin
        g = GNNHeteroGraph(((:A, :to, :B) => ([1, 2], [3, 4]),
                            (:B, :to, :A) => (Int[], Int[]),
                            (:C, :to, :A) => (Int[], Int[]),
                            (:A, :to, :C) => (Int[], Int[]));
                           num_nodes = Dict(:A => 3, :B => 5, :C => 0))
        x = (A = rand(Float32, 4, 3), B = rand(Float32, 4, 5), C = rand(Float32, 4, 0))

        # add_self_loops=true must not add self-loops to bipartite relations
        agnn_layers = HeteroGraphConv([et => AGNNConv(add_self_loops = true) for et in g.etypes])
        y_agnn = agnn_layers(g, x)
        @test size(y_agnn.A) == (4, 3) && size(y_agnn.B) == (4, 5) && size(y_agnn.C) == (4, 0)
        @test y_agnn.A == zeros(Float32, 4, 3)
        f_agnn(x) = sum(sum, agnn_layers(g, x))
        dx_agnn = gradient(f_agnn, x)[1]
        _, (ndx_agnn,) = finitediff_withgradient(f_agnn, x)
        @test dx_agnn.A ≈ ndx_agnn.A rtol = 1e-3
        # nodes 3 and 4 have in-degree 1 in (:A, :to, :B), so softmax is constant 1 and dx.B == 0
        @test dx_agnn.B ≈ ndx_agnn.B rtol = 1e-3 atol = 1e-4
    end

    @testset "TransformerConv with empty relations" begin
        g = GNNHeteroGraph(((:A, :to, :B) => ([1, 2], [3, 4]),
                            (:B, :to, :A) => (Int[], Int[]),
                            (:C, :to, :A) => (Int[], Int[]),
                            (:A, :to, :C) => (Int[], Int[]));
                           num_nodes = Dict(:A => 3, :B => 5, :C => 0))
        x = (A = rand(Float32, 4, 3), B = rand(Float32, 4, 5), C = rand(Float32, 4, 0))

        # add_self_loops=true on bipartite empty relations preserves root_weight
        tr_layers = HeteroGraphConv([et => TransformerConv(4 => 2; heads = 2, add_self_loops = true)
                                     for et in g.etypes])
        y_tr = tr_layers(g, x)
        @test size(y_tr.A) == (4, 3) && size(y_tr.B) == (4, 5) && size(y_tr.C) == (4, 0)
        l_BA = tr_layers.layers[findfirst(==((:B, :to, :A)), tr_layers.etypes)]
        l_CA = tr_layers.layers[findfirst(==((:C, :to, :A)), tr_layers.etypes)]
        @test y_tr.A ≈ l_BA.W1(x.A) .+ l_CA.W1(x.A)
        f_tr(x) = sum(sum, tr_layers(g, x))
        dx_tr = gradient(f_tr, x)[1]
        _, (ndx_tr,) = finitediff_withgradient(f_tr, x)
        @test dx_tr.A ≈ ndx_tr.A rtol = 1e-3
        @test dx_tr.B ≈ ndx_tr.B rtol = 1e-3
    end

    @testset "GMMConv with empty relations" begin
        # empty relation preserves bias & residual while aggregating with non-empty relation
        ein = 3
        ge = GNNHeteroGraph(((:A, :to, :B) => ([1, 2], [3, 4]),
                             (:B, :to, :A) => (Int[], Int[]),
                             (:C, :to, :A) => ([1], [1]));
                            num_nodes = Dict(:A => 3, :B => 5, :C => 2),
                            edata = Dict((:A, :to, :B) => rand(Float32, ein, 2),
                                         (:B, :to, :A) => zeros(Float32, ein, 0),
                                         (:C, :to, :A) => rand(Float32, ein, 1)))
        xe = (A = rand(Float32, 4, 3), B = rand(Float32, 4, 5), C = rand(Float32, 4, 2))
        l_AB = GMMConv((4, ein) => 4, tanh; K = 2, residual = true)
        l_BA = GMMConv((4, ein) => 4, tanh; K = 2, residual = true)
        l_BA.bias .= Float32[0.1, 0.2, 0.3, 0.4]
        l_CA = GMMConv((4, ein) => 4, tanh; K = 2, residual = false)
        gmm_layers = HeteroGraphConv((:A, :to, :B) => l_AB,
                                     (:B, :to, :A) => l_BA,
                                     (:C, :to, :A) => l_CA)
        y_gmm = gmm_layers(ge, xe)
        @test size(y_gmm.A) == (4, 3) && size(y_gmm.B) == (4, 5)
        expected_BA = tanh.(zeros(Float32, 4, 3) .+ l_BA.bias) .+ xe.A
        @test y_gmm.A ≈ expected_BA .+ l_CA(edge_type_subgraph(ge, (:C, :to, :A)), (xe.C, xe.A))
        f_gmm(xe) = sum(abs2, gmm_layers(ge, xe).A) + sum(abs2, gmm_layers(ge, xe).B)
        dx_gmm = gradient(f_gmm, xe)[1]
        _, (ndx_gmm,) = finitediff_withgradient(f_gmm, xe)
        @test dx_gmm.A ≈ ndx_gmm.A rtol = 1e-3
        @test dx_gmm.B ≈ ndx_gmm.B rtol = 1e-3
        @test dx_gmm.C ≈ ndx_gmm.C rtol = 1e-3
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

    @testset "TransformerConv" for kws in ((;), (; gating = true, skip_connection = true))
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 4, 3))
        l = TransformerConv(4 => 2; heads = 2, kws...)
        y = HeteroGraphConv((:A, :to, :B) => l, (:B, :to, :A) => l)(hg, x)
        # reference: homogeneous layer on the graph with nodes A ∪ B
        sAB, tAB = edge_index(hg, (:A, :to, :B))
        sBA, tBA = edge_index(hg, (:B, :to, :A))
        g = GNNGraph([sAB; sBA .+ 2], [tAB .+ 2; tBA], num_nodes = 5)
        ŷ = l(g, [x.A x.B])
        @test y.A ≈ ŷ[:, 1:2]
        @test y.B ≈ ŷ[:, 3:5]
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
        nA, nB, din, dout, de = 2, 3, 4, 2, 5
        sAB, tAB = [1, 1, 2, 2], [1, 2, 2, 3]
        sBA, tBA = [1, 3, 3], [1, 1, 2]
        eAB, eBA = rand(Float32, de, 4), rand(Float32, de, 3)
        g = GNNHeteroGraph(((:A, :to, :B) => (sAB, tAB), (:B, :to, :A) => (sBA, tBA));
                           num_nodes = Dict(:A => nA, :B => nB),
                           edata = Dict((:A, :to, :B) => eAB, (:B, :to, :A) => eBA))
        x = (A = rand(Float32, din, nA), B = rand(Float32, din, nB))
        lAB = NNConv(din => dout, Dense(de => dout * din), tanh)
        lBA = NNConv(din => dout, Dense(de => dout * din), tanh)
        layers = HeteroGraphConv((:A, :to, :B) => lAB, (:B, :to, :A) => lBA)

        # reference: homogeneous NNConv on graphs whose nodes are [A nodes; B nodes]
        gAB = GNNGraph(sAB, nA .+ tAB, num_nodes = nA + nB)
        gBA = GNNGraph(nA .+ sBA, tBA, num_nodes = nA + nB)
        function ref(lAB, lBA, x)
            xAB = hcat(x.A, x.B)
            return (A = lBA(gBA, xAB, eBA)[:, 1:nA], B = lAB(gAB, xAB, eAB)[:, (nA + 1):end])
        end
        y = layers(g, x)
        yref = ref(lAB, lBA, x)
        @test y.A ≈ yref.A
        @test y.B ≈ yref.B

        loss(y) = sum(abs2, y.A) + sum(abs2, y.B)
        grad, dx = gradient((m, x) -> loss(m(g, x)), layers, x)
        gradAB, gradBA, dxref = gradient((lAB, lBA, x) -> loss(ref(lAB, lBA, x)), lAB, lBA, x)
        @test grad.layers[1].weight ≈ gradAB.weight
        @test grad.layers[1].nn.weight ≈ gradAB.nn.weight
        @test grad.layers[2].bias ≈ gradBA.bias
        @test dx.A ≈ dxref.A
        @test dx.B ≈ dxref.B

        @test_throws ArgumentError layers(rand_bipartite_heterograph((nA, nB), 4), x)
    end

    @testset "GMMConv" begin
        ein = 3
        et1, et2 = (:A, :to, :B), (:B, :to, :A)
        g = rand_bipartite_heterograph((2, 3), 6;
                edata = Dict(et1 => rand(Float32, ein, 6), et2 => rand(Float32, ein, 6)))
        # different feature sizes per node type: the residual must use the target features
        x = (A = rand(Float32, 4, 2), B = rand(Float32, 3, 3))
        l1 = GMMConv((4, ein) => 3, tanh; K = 2, residual = true)
        l2 = GMMConv((3, ein) => 2; K = 3)
        layers = HeteroGraphConv(et1 => l1, et2 => l2)
        y = layers(g, x)

        function gmm_ref(l, (s, t), xj, xi, e)
            (nin, _), out = l.ch
            Θ = reshape(l.dense_x.weight, out, l.K, nin)
            h = zeros(Float32, out, size(xi, 2))
            for i in axes(h, 2)
                nbrs = findall(==(i), t)
                for n in nbrs, k in 1:l.K
                    w = exp(-sum(abs2, (e[:, n] .- l.mu[:, k]) .* l.sigma_inv[:, k]) / 2)
                    h[:, i] .+= w .* (Θ[:, k, :] * xj[:, s[n]]) ./ (l.K * length(nbrs))
                end
            end
            h = l.σ.(h .+ l.bias)
            return l.residual ? h .+ xi : h
        end
        @test y.B ≈ gmm_ref(l1, edge_index(g, et1), x.A, x.B, g.edata[et1].e)
        @test y.A ≈ gmm_ref(l2, edge_index(g, et2), x.B, x.A, g.edata[et2].e)

        loss(x) = sum(abs2, layers(g, x).A) + sum(abs2, layers(g, x).B)
        dx = gradient(loss, x)[1]
        _, (ndx,) = finitediff_withgradient(loss, x)
        @test dx.A ≈ ndx.A rtol=1e-3
        @test dx.B ≈ ndx.B rtol=1e-3

        @test_throws ArgumentError layers(hg, x)
    end
end
