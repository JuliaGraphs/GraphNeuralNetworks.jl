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

        y_scores = vec(p' * X) ./ sqrt(sum(abs2, p))
        idx = GNNlib.topk_index(y_scores, k)
        @test X_ ≈ X[:, idx] .* σ.(y_scores[idx]')
        @test Ã == adj[idx, idx]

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
    @test GNNlib.topk_index([1, 5, 8, 2, 6, 7], 4) == [2, 3, 5, 6]
    @test GNNlib.topk_index([8, 7, 6], 5) == [1, 2, 3]

    # Tied projection scores must return at most k indices and keep top elements
    tied_all = ones(Float32, N)
    @test length(GNNlib.topk_index(tied_all, k)) == k
    tied_thresh = [10, 10, 10, 20, 30]
    idx_thresh = GNNlib.topk_index(tied_thresh, 3)
    @test length(idx_thresh) == 3
    @test 4 in idx_thresh && 5 in idx_thresh

    X_tied = zeros(Float32, in_channel, N)
    X_tied[1, :] .= 1.0f0
    p_tied = Float32[1; zeros(in_channel - 1)]
    X_tied_out, Ã_tied = GNNlib.topk_pool(rand(Float64, N, N), k, p_tied, X_tied)
    @test size(X_tied_out) == (in_channel, k)
    @test size(Ã_tied) == (k, k)
end
