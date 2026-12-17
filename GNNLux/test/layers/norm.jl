@testitem "PairNorm" setup=[TestModuleLux] begin
    using .TestModuleLux
    using Zygote: Zygote

    rng = StableRNG(1234)
    ch = 4
    # graphs with 5 and 4 nodes
    g1, g2 = rand_graph(rng, 5, 10), rand_graph(rng, 4, 8)
    g = batch([g1, g2])
    x = randn(rng, Float32, ch, g.num_nodes)

    # reference for a single graph in plain Julia, independent of the one in GNNlib
    function pairnorm_reference(l, x)
        xc = x .- mean(x, dims = 2)
        sqnorm = sum(abs2, xc, dims = 1)
        d = l.scale_individually ? sqnorm : mean(sqnorm)
        return l.scale .* xc ./ sqrt.(d .+ l.epsilon)
    end

    @testset "scale_individually = $si" for si in (false, true)
        l = PairNorm(1.5f0; scale_individually = si, epsilon = 1.0f-3)
        test_lux_layer(rng, l, g, x, sizey = (ch, g.num_nodes))

        ps, st = LuxCore.setup(rng, l)
        @test LuxCore.parameterlength(l) == 0
        @test LuxCore.statelength(l) == 0
        y, st2 = l(g, x, ps, st)
        @test st2 == st
        reference(x) = hcat(pairnorm_reference(l, x[:, 1:5]), pairnorm_reference(l, x[:, 6:9]))
        @test y ≈ reference(x)

        # test_lux_layer uses the mean of the output as loss, which is always zero for PairNorm,
        # so compare the gradient of another loss with the one of the reference
        w = reshape(Float32.(1:length(x)), size(x))
        gx, = Zygote.gradient(x -> sum(sin.(first(l(g, x, ps, st))) .* w), x)
        gx_ref, = Zygote.gradient(x -> sum(sin.(reference(x)) .* w), x)
        @test gx ≈ gx_ref rtol = 1e-3
    end

    @testset "GNNChain" begin
        m = GNNChain(GCNConv(ch => 6), PairNorm())
        ps, st = LuxCore.setup(rng, m)
        @test size(first(m(g, x, ps, st))) == (6, g.num_nodes)
    end

    @testset "constructor and show" begin
        @test_throws ArgumentError PairNorm(epsilon = -1)
        @test sprint(show, PairNorm(2)) == "PairNorm(2)"
        @test sprint(show, PairNorm(scale_individually = true)) ==
              "PairNorm(1.0; scale_individually = true)"
    end
end
