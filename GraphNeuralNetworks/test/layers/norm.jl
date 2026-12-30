@testitem "GraphNorm" setup=[TolSnippet, TestModule] begin
    using .TestModule
    using GraphNeuralNetworks: GNNlib

    # Reference implementation in plain Julia, independent of the one in GNNlib:
    # each graph is normalized separately, given the node ranges of the graphs.
    function graphnorm_reference(l, x, ranges)
        y = similar(x)
        for r in ranges
            xg = x[:, r]
            μ = mean(xg, dims = 2)
            xc = xg .- l.mean_scale .* μ
            σ² = mean(xc .^ 2, dims = 2)
            y[:, r] = l.weight .* xc ./ sqrt.(σ² .+ l.ϵ) .+ l.bias
        end
        return y
    end

    # layer with non-default parameters, so that mistakes in where α, γ, β
    # enter the formula are not hidden by their default values
    function randomized_graphnorm(ch; kws...)
        l = GraphNorm(ch; kws...)
        l.weight .= 0.5f0 .+ rand(Float32, ch)
        l.bias .= randn(Float32, ch)
        l.mean_scale .= 0.2f0 .+ rand(Float32, ch)
        return l
    end

    ch = 4
    # graphs with 5, 1 and 4 nodes
    g1 = rand_graph(5, 10, ndata = rand(Float32, ch, 5))
    g2 = GNNGraph(Int[], Int[]; num_nodes = 1, ndata = rand(Float32, ch, 1))
    g3 = rand_graph(4, 8, ndata = rand(Float32, ch, 4))
    gb = Flux.batch([g1, g2, g3])
    ranges = (1:5, 6:6, 7:10)

    @testset "hand-computed example" begin
        g = rand_graph(3, 4, ndata = Float32[1 2 6])
        # α = γ = 1, β = 0, ϵ = 0: μ = 3, x - μ = (-2, -1, 3), σ² = 14/3
        l = GraphNorm(1; eps = 0.0f0)
        @test l(g, g.x) ≈ Float32[-2 -1 3] ./ sqrt(14.0f0 / 3)
        # α = 1/2, γ = 2, β = 1, ϵ = 1/10: x - μ/2 = (-1/2, 1/2, 9/2), σ² = 83/12
        l = GraphNorm(1; eps = 0.1f0)
        l.mean_scale .= 0.5f0
        l.weight .= 2
        l.bias .= 1
        @test l(g, g.x) ≈ 2 .* Float32[-0.5 0.5 4.5] ./ sqrt(83.0f0 / 12 + 0.1f0) .+ 1
    end

    @testset "matches reference, per graph" begin
        l = randomized_graphnorm(ch)
        @test l(gb, gb.x) ≈ graphnorm_reference(l, gb.x, ranges)
    end

    @testset "batch equals the graphs run separately" begin
        l = randomized_graphnorm(ch)
        @test l(gb, gb.x) ≈ hcat(l(g1, g1.x), l(g2, g2.x), l(g3, g3.x))
    end

    @testset "special cases of α" begin
        gb2 = Flux.batch([g1, g3])
        ranges2 = (1:5, 6:9)
        # α = 1 (the default): each channel of each graph has zero mean and unit variance
        l = GraphNorm(ch; eps = 0.0f0)
        y = l(gb2, gb2.x)
        for r in ranges2
            @test isapprox(mean(y[:, r], dims = 2), zeros(Float32, ch, 1); atol = 1e-5)
            @test mean(y[:, r] .^ 2, dims = 2) ≈ ones(Float32, ch, 1)
        end
        # α = 0: no centering, only scaling by the root mean square
        l.mean_scale .= 0
        y = l(gb2, gb2.x)
        for r in ranges2
            xg = gb2.x[:, r]
            @test y[:, r] ≈ xg ./ sqrt.(mean(xg .^ 2, dims = 2))
        end
    end

    @testset "graphs without nodes" begin
        l = randomized_graphnorm(2)
        x = Float32[1 2 6; -2 0 4]
        full = GNNGraph(Int[], Int[]; num_nodes = 3)
        empty = GNNGraph(Int[], Int[]; num_nodes = 0)
        @test size(l(empty, zeros(Float32, 2, 0))) == (2, 0)
        # empty graph at the start, at the end and in the middle of a batch
        for gs in ([empty, full], [full, empty], [full, empty, full], [empty, empty])
            g = Flux.batch(gs)
            xb = hcat((gi.num_nodes == 0 ? zeros(Float32, 2, 0) : x for gi in gs)...)
            @test all(isfinite, l(g, xb))
            @test l(g, xb) ≈ hcat((gi.num_nodes == 0 ? zeros(Float32, 2, 0) : l(gi, x) for gi in gs)...)
        end
        loss = (f, g, x) -> sum(sin.(f(g, x)) .* reshape(1:length(x), size(x)))
        test_gradients(l, Flux.batch([full, empty]), x; rtol = 1e-3, atol = 1e-4, loss)
    end

    @testset "one-node graph" begin
        # the shifted features are zero, so the output is the bias
        g = GNNGraph(Int[], Int[]; num_nodes = 1)
        l = randomized_graphnorm(2; eps = 1.0f-5)
        l.mean_scale .= 1
        @test l(g, reshape(Float32[2, -3], 2, 1)) ≈ reshape(l.bias, 2, 1)
    end

    @testset "half precision" begin
        # Float16 sums saturate at 2048 and overflow above 65504: constant features
        # must still be normalized to zero
        for n in (3000, 3001, 65520)
            g = GNNGraph(Int[], Int[]; num_nodes = n)
            @test GNNlib.num_nodes_per_graph(g) == [n;;]
            x = ones(Float16, 1, n)
            for l in (GraphNorm(1), Flux.f16(GraphNorm(1)))
                y = l(g, x)
                @test eltype(y) == Float16
                @test all(iszero, y)
            end
        end
        g = GNNGraph(Int[], Int[]; num_nodes = 3000)
        x = reshape(vcat(ones(Float16, 1500), fill(Float16(2), 1500)), 1, :)
        l = randomized_graphnorm(1)
        @test l(g, x) ≈ l(g, Float32.(x))
    end

    @testset "half-precision gradients" begin
        # gradients through the conversion to Float32 and back, against a reference
        g = GNNGraph(Int[], Int[]; num_nodes = 3)
        x = Float16[1 2 6; -2 0 4]
        l = GraphNorm(2; eps = 1.0f-3)
        l.mean_scale .= Float32[0.5, 0.7]
        l.weight .= Float32[2, 1.5]
        l.bias .= Float32[1, -0.2]
        w = reshape(Float32.(1:6), 2, 3)
        loss(x, l) = sum(Float32.(l(g, x)) .* w)
        function reference_loss(x, l)
            x32 = Float32.(x)
            xc = x32 .- l.mean_scale .* mean(x32, dims = 2)
            σ² = mean(xc .^ 2, dims = 2)
            y = Float16.(l.weight .* xc ./ sqrt.(σ² .+ l.ϵ) .+ l.bias)
            return sum(Float32.(y) .* w)
        end
        @test loss(x, l) ≈ reference_loss(x, l)
        gx, gl = Flux.gradient(loss, x, l)
        gx_ref, gl_ref = Flux.gradient(reference_loss, x, l)
        @test eltype(gx) == Float16
        @test isapprox(gx, gx_ref; rtol = 1e-3, atol = 1e-4)
        for k in (:weight, :bias, :mean_scale)
            @test isapprox(getproperty(gl, k), getproperty(gl_ref, k); rtol = 1e-3, atol = 1e-4)
        end
    end

    @testset "same output in train and test mode" begin
        # there are no running statistics
        l = randomized_graphnorm(ch)
        y_train = Flux.trainmode!(l)(gb, gb.x)
        y_test = Flux.testmode!(l)(gb, gb.x)
        @test y_train == y_test
    end

    @testset "gradients" begin
        # a loss that does not vanish for normalized features
        loss = (f, g, x) -> sum(sin.(f(g, x)) .* reshape(1:length(x), size(x)))
        l = randomized_graphnorm(D_IN)
        for g in TEST_GRAPHS
            @test size(l(g, g.x)) == (D_IN, g.num_nodes)
            test_gradients(l, g, g.x; rtol = 1e-3, atol = 1e-4, loss)
        end
        l = randomized_graphnorm(ch)
        test_gradients(l, gb, gb.x; rtol = 1e-3, atol = 1e-4, loss)
    end

    @testset "GNNGraph input and GNNChain" begin
        l = randomized_graphnorm(D_IN)
        g = TEST_GRAPHS[1]
        @test l(g).x ≈ l(g, g.x)
        m = GNNChain(GCNConv(D_IN => 6), GraphNorm(6))
        @test size(m(g, g.x)) == (6, g.num_nodes)
        @test size(m(g).x) == (6, g.num_nodes)
    end

    @testset "element type" begin
        l = GraphNorm(D_IN)
        g = TEST_GRAPHS[1]
        @test eltype(l(g, g.x)) == Float32
        @test eltype(l(g, Float64.(g.x))) == Float64
    end

    @testset "constructor and input checks" begin
        @test_throws ArgumentError GraphNorm(0)
        @test_throws ArgumentError GraphNorm(-3)
        @test_throws ArgumentError GraphNorm(3; eps = -1.0f-5)
        l = GraphNorm(D_IN)
        @test occursin("GraphNorm", sprint(show, l))
        g = TEST_GRAPHS[1]
        @test_throws DimensionMismatch l(g, rand(Float32, D_IN + 1, g.num_nodes))
        @test_throws AssertionError l(g, rand(Float32, D_IN, g.num_nodes + 1))
        # only the three parameter vectors are trainable
        @test length(Flux.trainables(l)) == 3
    end
end

@testitem "GraphNorm GPU" setup=[TolSnippet, TestModule] tags=[:gpu] begin
    using .TestModule
    loss = (f, g, x) -> sum(sin.(f(g, x)) .* reshape(1:length(x), size(x)))
    l = GraphNorm(D_IN)
    l.mean_scale .= 0.7f0
    l.weight .= 1.5f0
    l.bias .= 0.3f0
    for g in TEST_GRAPHS
        g.graph isa AbstractSparseMatrix && continue
        test_gradients(l, g, g.x; rtol = 1e-3, atol = 1e-4, loss, test_gpu = true)
    end
    # batch of graphs of different sizes, ending with a graph without nodes
    gb = Flux.batch([rand_graph(5, 10), GNNGraph(Int[], Int[]; num_nodes = 1),
                     GNNGraph(Int[], Int[]; num_nodes = 0)])
    x = rand(Float32, D_IN, gb.num_nodes)
    dev = gpu_device(force = true)
    @test Array(dev(l)(dev(gb), dev(x))) ≈ l(gb, x)
    test_gradients(l, gb, x; rtol = 1e-3, atol = 1e-4, loss, test_gpu = true)
end
