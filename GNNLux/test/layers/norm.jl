@testitem "GraphNorm" setup=[TestModuleLux] begin
    using .TestModuleLux
    using Zygote: Zygote

    rng = StableRNG(1234)
    ch = 4
    # graphs with 5, 1 and 4 nodes
    g1 = rand_graph(rng, 5, 10)
    g2 = GNNGraph(Int[], Int[]; num_nodes = 1)
    g3 = rand_graph(rng, 4, 8)
    g = batch([g1, g2, g3])
    ranges = (1:5, 6:6, 7:10)
    x = randn(rng, Float32, ch, g.num_nodes)

    @testset "layer interface" begin
        l = GraphNorm(ch)
        test_lux_layer(rng, l, g, x, sizey = (ch, g.num_nodes), outputsize = (ch,))
    end

    @testset "matches per-graph reference" begin
        l = GraphNorm(ch; epsilon = 1.0f-3)
        _, st = LuxCore.setup(rng, l)
        # non-default parameters, so that mistakes in where α, γ, β enter the formula show up
        ps = (weight = 0.5f0 .+ rand(rng, Float32, ch),
              bias = randn(rng, Float32, ch),
              mean_scale = 0.2f0 .+ rand(rng, Float32, ch))
        y, st2 = l(g, x, ps, st)
        @test st2 == st
        expected = similar(x)
        for r in ranges
            xg = x[:, r]
            μ = mean(xg, dims = 2)
            xc = xg .- ps.mean_scale .* μ
            σ² = mean(xc .^ 2, dims = 2)
            expected[:, r] = ps.weight .* xc ./ sqrt.(σ² .+ l.epsilon) .+ ps.bias
        end
        @test y ≈ expected
        # a batch equals the graphs run separately
        ys = [first(l(gi, x[:, r], ps, st)) for (gi, r) in zip((g1, g2, g3), ranges)]
        @test y ≈ hcat(ys...)
    end

    @testset "gradients" begin
        # LuxTestUtils disables its Zygote checks on Julia >= 1.12, so test_lux_layer may check
        # no gradients: compare Zygote through the layer with a plain-Julia per-graph reference.
        l = GraphNorm(ch; epsilon = 1.0f-3)
        _, st = LuxCore.setup(rng, l)
        ps = (weight = 0.5f0 .+ rand(rng, Float32, ch),
              bias = randn(rng, Float32, ch),
              mean_scale = 0.2f0 .+ rand(rng, Float32, ch))
        w = reshape(Float32.(1:length(x)), size(x))   # a loss that does not vanish
        layer_loss(x, ps) = sum(sin.(first(l(g, x, ps, st))) .* w)
        function reference_loss(x, ps)
            ys = map(ranges) do r
                xg = x[:, r]
                μ = mean(xg, dims = 2)
                xc = xg .- ps.mean_scale .* μ
                σ² = mean(xc .^ 2, dims = 2)
                ps.weight .* xc ./ sqrt.(σ² .+ l.epsilon) .+ ps.bias
            end
            return sum(sin.(reduce(hcat, ys)) .* w)
        end
        @test layer_loss(x, ps) ≈ reference_loss(x, ps)
        gx, gps = Zygote.gradient(layer_loss, x, ps)
        gx_ref, gps_ref = Zygote.gradient(reference_loss, x, ps)
        @test isapprox(gx, gx_ref; rtol = 1e-3, atol = 1e-4)
        for k in keys(ps)
            @test isapprox(gps[k], gps_ref[k]; rtol = 1e-3, atol = 1e-4)
        end
    end

    @testset "initialization" begin
        l = GraphNorm(ch)
        ps = LuxCore.initialparameters(rng, l)
        @test ps.weight == ones(Float32, ch)
        @test ps.bias == zeros(Float32, ch)
        @test ps.mean_scale == ones(Float32, ch)
        @test LuxCore.parameterlength(l) == 3 * ch
        @test LuxCore.statelength(l) == 0
        l = GraphNorm(ch; init_mean_scale = (rng, dims...) -> zeros(Float32, dims...))
        @test LuxCore.initialparameters(rng, l).mean_scale == zeros(Float32, ch)
    end

    @testset "constructor checks" begin
        @test_throws ArgumentError GraphNorm(0)
        @test_throws ArgumentError GraphNorm(3; epsilon = -1.0f-5)
        @test occursin("GraphNorm", sprint(show, GraphNorm(ch)))
    end
end
