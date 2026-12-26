@testitem "Pooling" setup=[TestModuleLux] begin
    using .TestModuleLux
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

         @testset "WeightAndSumPool" begin
            n = 10
            chin = 6
            ng = 3
            g = batch([GNNGraph(rand_graph(rng, n, 40),
                            ndata = rand(Float32, chin, n)) for i in 1:ng])

            l = WeightAndSumPool(chin)

            test_lux_layer(rng, l, g, g.ndata.x, sizey=(chin,ng), container=true)

            ps, st = LuxCore.setup(rng, l)
            u, _ = l(g, g.ndata.x, ps, st)
            for i in 1:ng
                nodes = (i - 1) * n + 1 : i * n
                xi = g.ndata.x[:, nodes]
                wi, _ = l.dense_layer(xi, ps.dense_layer, st.dense_layer)
                @test u[:, i] ≈ vec(sum(wi .* xi, dims = 2))
            end
            
            l = WeightAndSumPool(Chain(BatchNorm(chin), Dense(chin => 1, sigmoid)))
            ps, st = LuxCore.setup(rng, l)
            _, st_new = l(g, g.ndata.x, ps, st)

            @test st_new.dense_layer.layer_1.running_mean !=
            st.dense_layer.layer_1.running_mean
        end


        @testset "TopKPool" begin
            N = 10
            k, in_channel = 4, 7
            X = rand(in_channel, N)
            ps = (;)
            st = (;)
            for T in [Bool, Float64]
                adj = rand(T, N, N)
                p = GNNLux.TopKPool(adj, k, in_channel)
                @test eltype(p.p) === Float32
                @test size(p.p) == (in_channel,)
                @test eltype(p.Ã) === T
                @test size(p.Ã) == (k, k)
                y, st = p(X, ps, st)
                @test size(y) == (in_channel, k)
            end
        end
    end
end
