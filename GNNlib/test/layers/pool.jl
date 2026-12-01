@testitem "topk_pool" setup=[TestModuleGNNlib] begin
    using .TestModuleGNNlib
    using Zygote: Zygote

    N = 10
    k, in_channel = 4, 7
    X = randn(Float32, in_channel, N)
    p = randn(Float32, in_channel)

    for T in (Bool, Float64)
        adj = rand(T, N, N)

        # Non-mutating 4-arg topk_pool
        X_, Ã = GNNlib.topk_pool(adj, k, p, X)
        @test size(X_) == (in_channel, k)
        @test eltype(X_) == Float32
        @test size(Ã) == (k, k)
        @test eltype(Ã) == T

        # Mutating 2-arg topk_pool (used by GraphNeuralNetworks.TopKPool)
        t = (; A = adj, k, p, Ã = similar(adj, k, k))
        X_mut = GNNlib.topk_pool(t, X)
        @test X_mut == X_
        @test t.Ã == Ã

        # Zygote gradient through topk_pool
        grads = Zygote.gradient((p_arg, x_arg) -> mean(first(GNNlib.topk_pool(adj, k, p_arg, x_arg))), p, X)
        @test grads[1] !== nothing
        @test size(grads[1]) == size(p)
        @test grads[2] !== nothing
        @test size(grads[2]) == size(X)
    end

    v = [8, 7, 6, 5, 4, 3, 2, 1]
    @test GNNlib.topk_index(v, 4) == [1, 2, 3, 4]
    @test GNNlib.topk_index(v', 4) == [1, 2, 3, 4]
end
