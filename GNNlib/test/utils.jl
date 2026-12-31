@testitem "utils" setup=[TestModuleGNNlib] begin
    using .TestModuleGNNlib
    # TODO test all graph types
    GRAPH_T = :coo
    De, Dx = 3, 2
    g = MLUtils.batch([rand_graph(10, 60, bidirected=true,
                                ndata = rand(Dx, 10),
                                edata = rand(De, 30),
                                graph_type = GRAPH_T) for i in 1:5])
    x = g.ndata.x
    e = g.edata.e

    @testset "reduce_nodes" begin
        r = reduce_nodes(mean, g, x)
        @test size(r) == (Dx, g.num_graphs)
        @test r[:, 2] ≈ mean(getgraph(g, 2).ndata.x, dims = 2)

        r2 = reduce_nodes(mean, graph_indicator(g), x)
        @test r2 == r
    end

    @testset "reduce_nodes" begin
        g = rand_bipartite_heterograph((5, 10), 20)
        x = (
            A = [Float32(i) for j = 1:1, i = 1:g.num_nodes[:A]],
            B = [Float32(0) for j = 1:2, _ = 1:g.num_nodes[:B]],
        )
        expected = sum(i for i = 1:g.num_nodes[:A])
        result = reduce_nodes(+, :A, g, x)
        @test result == [expected;;]
    end

    @testset "reduce_edges" begin
        r = reduce_edges(mean, g, e)
        @test size(r) == (De, g.num_graphs)
        @test r[:, 2] ≈ mean(getgraph(g, 2).edata.e, dims = 2)
    end

    @testset "softmax_nodes" begin
        r = softmax_nodes(g, x)
        @test size(r) == size(x)
        @test r[:, 1:10] ≈ softmax(getgraph(g, 1).ndata.x, dims = 2)
    end

    @testset "softmax_edges" begin
        r = softmax_edges(g, e)
        @test size(r) == size(e)
        @test r[:, 1:60] ≈ softmax(getgraph(g, 1).edata.e, dims = 2)
    end

    @testset "broadcast_nodes" begin
        z = rand(4, g.num_graphs)
        r = broadcast_nodes(g, z)
        @test size(r) == (4, g.num_nodes)
        @test r[:, 1] ≈ z[:, 1]
        @test r[:, 10] ≈ z[:, 1]
        @test r[:, 11] ≈ z[:, 2]
    end

    @testset "broadcast_edges" begin
        z = rand(4, g.num_graphs)
        r = broadcast_edges(g, z)
        @test size(r) == (4, g.num_edges)
        @test r[:, 1] ≈ z[:, 1]
        @test r[:, 60] ≈ z[:, 1]
        @test r[:, 61] ≈ z[:, 2]
    end

    @testset "softmax_edge_neighbors" begin
        s = [1, 2, 3, 4]
        t = [5, 5, 6, 6]
        g2 = GNNGraph(s, t)
        e2 = randn(Float32, 3, g2.num_edges)
        z = softmax_edge_neighbors(g2, e2)
        @test size(z) == size(e2)
        @test z[:, 1:2] ≈ NNlib.softmax(e2[:, 1:2], dims = 2)
        @test z[:, 3:4] ≈ NNlib.softmax(e2[:, 3:4], dims = 2)
    end

    @testset "topk_nodes" begin
        g = MLUtils.batch([rand_graph(4, 6), rand_graph(2, 2)])
        x = Float32[5 2 0 4 7 1
                    1 3 9 4 2 6]

        y, idx = topk_nodes(g, x, 3; sortby = 2)
        @test y isa Array{Float32, 3}
        @test y[:, :, 1] == [0 4 2; 9 4 3]
        @test y[:, :, 2] == [1 7 0; 6 2 0]
        @test idx == [3 2; 4 1; 2 0]

        y, idx = topk_nodes(g, x, 3)
        @test y[:, :, 1] == [5 4 2; 9 4 3]
        @test y[:, :, 2] == [7 1 0; 6 2 0]
        @test idx[:, :, 1] == [1 4 2; 3 4 2]
        @test idx[:, :, 2] == [1 2 0; 2 1 0]

        y, idx = topk_nodes(g, x, 1; rev = false, sortby = 1)
        @test y[:, 1, :] == [0 1; 9 6]
        @test idx == [3 2]

        y, _ = topk_nodes(g, -x, 3; sortby = 2)
        @test y[:, :, 2] == [-7 -1 0; -2 -6 0]

        if VERSION >= v"1.12"
            @inferred topk_nodes(g, x, 3; sortby = 2)
            @inferred topk_nodes(g, x, 3)
        end

        for sortby in (nothing, 2)
            f(g, x) = topk_nodes(g, x, 3; sortby)[1] .^ 2
            test_gradients(f, g, x; test_grad_f = false)
        end
    end
end


@testitem "utils GPU" setup=[TestModuleGNNlib] tags=[:gpu] begin
    
    @testset "topk_nodes" begin
        using .TestModuleGNNlib
        g = MLUtils.batch([rand_graph(4, 6), rand_graph(2, 2)])
        x = Float32[5 2 0 4 7 1
                    1 3 9 4 2 6]            
        dev = gpu_device(force = true)

        for sortby in (nothing, 2)
            y, idx = topk_nodes(g, x, 3; sortby)
            y_gpu, idx_gpu = topk_nodes(g |> dev, x |> dev, 3; sortby)
            @test Array(y_gpu) == y
            @test Array(idx_gpu) == idx

            f(g, x) = topk_nodes(g, x, 3; sortby)[1] .^ 2
            @test test_gradients(f, g, x; test_gpu = true, test_grad_f = false)
        end
    end
end

