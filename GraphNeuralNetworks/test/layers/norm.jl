@testitem "PairNorm" setup=[TestModule] begin
    using .TestModule

    # Reference in plain Julia, independent of the one in GNNlib:
    # each graph is normalized separately, given the node ranges of the graphs.
    function pairnorm_reference(l, x, ranges)
        y = similar(x)
        for r in ranges
            xc = x[:, r] .- mean(x[:, r], dims = 2)
            sqnorms = [sum(abs2, c) for c in eachcol(xc)]
            for (k, i) in enumerate(r)
                d = l.scale_individually ? sqnorms[k] : mean(sqnorms)
                y[:, i] = l.scale .* xc[:, k] ./ sqrt(d + l.ϵ)
            end
        end
        return y
    end

    # total squared distance between all pairs of nodes
    pairwise_sqdist(x) = sum(sum(abs2, xi .- xj) for xi in eachcol(x), xj in eachcol(x))

    # The default loss is the mean of the output, which is always zero for PairNorm:
    # use one that does not vanish.
    loss = (f, g, x) -> sum(sin.(f(g, x)) .* reshape(1:length(x), size(x)))

    ch = 4
    # graphs with 5, 1 and 4 nodes
    g1 = rand_graph(5, 10, ndata = rand(Float32, ch, 5))
    g2 = GNNGraph(Int[], Int[]; num_nodes = 1, ndata = rand(Float32, ch, 1))
    g3 = rand_graph(4, 8, ndata = rand(Float32, ch, 4))
    gb = Flux.batch([g1, g2, g3])
    ranges = (1:5, 6:6, 7:10)

    @testset "hand-computed example" begin
        g = rand_graph(3, 4)
        x = Float32[1 2 6; 0 3 0]
        # mean = (3, 1), centered nodes (-2, -1), (-1, 2), (3, -1),
        # with squared norms 5, 5, 10, whose mean is 20/3
        xc = Float32[-2 -1 3; -1 2 -1]
        @test PairNorm(eps = 0)(g, x) ≈ xc ./ sqrt(20.0f0 / 3)
        @test PairNorm(2; eps = 1 / 3)(g, x) ≈ 2 .* xc ./ sqrt(7.0f0)
        @test PairNorm(scale_individually = true, eps = 0)(g, x) ≈
              xc ./ sqrt.(Float32[5 5 10])
        @test PairNorm(2; scale_individually = true, eps = 1)(g, x) ≈
              2 .* xc ./ sqrt.(Float32[6 6 11])
    end

    @testset "scale_individually = $si" for si in (false, true)
        l = PairNorm(1.5; scale_individually = si, eps = 1.0f-3)

        @testset "batched graphs" begin
            y = l(gb, gb.x)
            @test y ≈ pairnorm_reference(l, gb.x, ranges)
            @test y ≈ hcat(l(g1, g1.x), l(g2, g2.x), l(g3, g3.x))
        end

        @testset "graphs without nodes" begin
            x = Float32[1 2 6; -2 0 4]
            x0 = zeros(Float32, 2, 0)
            full = GNNGraph(Int[], Int[]; num_nodes = 3)
            empty = GNNGraph(Int[], Int[]; num_nodes = 0)
            @test size(l(empty, x0)) == (2, 0)
            # empty graph at the start, at the end, and in the middle of a batch
            @test l(Flux.batch([empty, full]), x) ≈ l(full, x)
            @test l(Flux.batch([full, empty]), x) ≈ l(full, x)
            @test l(Flux.batch([full, empty, full]), [x x]) ≈ [l(full, x) l(full, x)]
            test_gradients(l, Flux.batch([full, empty]), x; rtol = 1e-3, atol = 1e-4, loss)
        end

        @testset "gradients" begin
            for g in TEST_GRAPHS
                @test size(l(g, g.x)) == (D_IN, g.num_nodes)
                test_gradients(l, g, g.x; rtol = 1e-3, atol = 1e-4, loss)
            end
            # gb contains a graph with one node, whose centered features are zero
            test_gradients(l, gb, gb.x; rtol = 1e-3, atol = 1e-4, loss)
        end

        @testset "element type" begin
            @test eltype(l(gb, gb.x)) == Float32
            @test eltype(l(gb, Float64.(gb.x))) == Float64
        end
    end

    @testset "total pairwise squared distance" begin
        # the property that gives the layer its name: 2 n² s² for any input
        s, n = 1.5f0, 5
        l = PairNorm(s; eps = 0)
        for c in (0.1f0, 1.0f0, 10.0f0)
            @test pairwise_sqdist(l(g1, c .* g1.x)) ≈ 2 * n^2 * s^2
        end
    end

    @testset "scaled individually" begin
        # each node has norm s
        y = PairNorm(1.5; scale_individually = true, eps = 0)(g1, g1.x)
        @test sum(abs2, y, dims = 1) ≈ fill(1.5f0^2, 1, 5)
    end

    @testset "GNNGraph input and GNNChain" begin
        l = PairNorm()
        @test l(gb).x ≈ l(gb, gb.x)
        m = GNNChain(GCNConv(ch => 6), l)
        @test m(gb, gb.x) ≈ l(gb, m[1](gb, gb.x))
        @test length(Flux.trainables(m)) == 2      # only the weight and bias of GCNConv
    end

    @testset "constructor, show and input checks" begin
        @test_throws ArgumentError PairNorm(eps = -1)
        @test sprint(show, PairNorm(2)) == "PairNorm(2)"
        @test sprint(show, PairNorm(scale_individually = true)) ==
              "PairNorm(1.0; scale_individually = true)"
        @test_throws AssertionError PairNorm()(g1, rand(Float32, ch, 6))
    end
end

@testitem "PairNorm GPU" setup=[TestModule] tags=[:gpu] begin
    using .TestModule
    loss = (f, g, x) -> sum(sin.(f(g, x)) .* reshape(1:length(x), size(x)))
    # batch of graphs of different sizes, ending with a graph without nodes
    gb = Flux.batch([rand_graph(5, 10), rand_graph(4, 8),
        GNNGraph(Int[], Int[]; num_nodes = 0)])
    x = rand(Float32, D_IN, gb.num_nodes)
    for si in (false, true)
        l = PairNorm(1.5f0; scale_individually = si, eps = 1.0f-3)
        for g in TEST_GRAPHS
            g.graph isa AbstractSparseMatrix && continue
            test_gradients(l, g, g.x; rtol = 1e-3, atol = 1e-4, loss, test_gpu = true)
        end
        test_gradients(l, gb, x; rtol = 1e-3, atol = 1e-4, loss, test_gpu = true)
    end
end
