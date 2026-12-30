@testitem "Pooling" setup=[TestModuleLux] begin
    using .TestModuleLux
    using Zygote, NNlib, GNNlib
    @testset "Pooling" begin

        rng = StableRNG(1234)
        @testset "GlobalPool" begin
            g = rand_graph(rng, 10, 40)
            in_dims = 3
            x = randn(rng, Float32, in_dims, 10)
            l = GlobalPool(mean)
            test_lux_layer(rng, l, g, x, sizey=(in_dims,1))
        end
        @testset "GlobalAttentionPool" begin
            n = 10
            chin = 6
            chout = 5
            ng = 3
            g = batch([GNNGraph(rand_graph(rng, 10, 40),
                            ndata = rand(Float32, chin, n)) for i in 1:ng])

            fgate = Dense(chin, 1)
            ffeat = Dense(chin, chout)
            l = GlobalAttentionPool(fgate, ffeat)
    
            test_lux_layer(rng, l, g, g.ndata.x, sizey=(chout,ng), container=true)

            @testset "child state updates" begin
                l = GlobalAttentionPool(
                    Dense(chin => 1),
                    Chain(Dense(chin => chout), BatchNorm(chout)),
                )
                ps, st = LuxCore.setup(rng, l)
                _, st_new = l(g, g.ndata.x, ps, st)

                @test st_new.ffeat.layer_2.running_mean !=
                      st.ffeat.layer_2.running_mean
            end
        end

        @testset "TopKPool" begin
            N = 10
            k, in_channel = 4, 7
            X = rand(rng, Float32, in_channel, N)
            for T in [Bool, Float64]
                adj = rand(rng, T, N, N)
                p = GNNLux.TopKPool(adj, k, in_channel)
                @test p isa LuxCore.AbstractLuxLayer
                ps, st = Lux.setup(Xoshiro(0), p)
                @inferred LuxCore.initialstates(Xoshiro(0), p)
                @test LuxCore.parameterlength(p) == LuxCore.parameterlength(ps) == in_channel
                @test LuxCore.statelength(p) == LuxCore.statelength(st) == k * k
                @test eltype(ps.p) === Float32
                @test size(ps.p) == (in_channel,)
                @test eltype(st.Ã) === T
                @test size(st.Ã) == (k, k)
                @test all(iszero, st.Ã)

                # RNG initialization reproducibility and independence
                @test ps.p == first(Lux.setup(Xoshiro(0), p)).p
                @test ps.p != first(Lux.setup(Xoshiro(1), p)).p

                y, st′ = @inferred p(X, ps, st)
                @test size(y) == (in_channel, k)
                @test eltype(st′.Ã) === T
                @test size(st′.Ã) == (k, k)

                y_scores = vec(ps.p' * X) ./ sqrt(sum(abs2, ps.p))
                idx = GNNlib.topk_index(y_scores, k)
                @test y ≈ X[:, idx] .* σ.(y_scores[idx]')
                @test st′.Ã == adj[idx, idx]

                # Chain composition
                chain = Lux.Chain(p)
                ps_c, st_c = Lux.setup(Xoshiro(0), chain)
                y_c, st_c′ = @inferred chain(X, ps_c, st_c)
                @test y_c ≈ y
                @test st_c′.layer_1.Ã == st′.Ã

                # Forward pass uses ps.p and supports AD
                ps2 = (; p = -ps.p)
                y2, _ = p(X, ps2, st)
                @test y != y2

                grads = Zygote.gradient((x, p_arg) -> mean(first(p(x, p_arg, st))), X, ps)
                @test grads[1] !== nothing
                @test grads[2].p !== nothing
                @test size(grads[2].p) == size(ps.p)
            end

            # Tied projection scores keep fixed (k, k) state shape
            X_tied = zeros(Float32, in_channel, N)
            X_tied[1, :] .= 1.0f0
            adj_tied = rand(rng, Float32, N, N)
            p_tied = GNNLux.TopKPool(adj_tied, k, in_channel)
            _, st_tied0 = Lux.setup(Xoshiro(0), p_tied)
            ps_tied = (; p = Float32[1; zeros(in_channel - 1)])
            y_tied, st_tied = @inferred p_tied(X_tied, ps_tied, st_tied0)
            @test size(y_tied) == (in_channel, k)
            @test size(st_tied.Ã) == size(st_tied0.Ã) == (k, k)

            # Custom RNG-aware initializer
            init_ones(r::AbstractRNG, dims...) = ones(Float32, dims...)
            p_custom = GNNLux.TopKPool(rand(rng, Float32, N, N), k, in_channel; init = init_ones)
            ps_custom, _ = Lux.setup(Xoshiro(0), p_custom)
            @test all(isone, ps_custom.p)
        end
    end
end
