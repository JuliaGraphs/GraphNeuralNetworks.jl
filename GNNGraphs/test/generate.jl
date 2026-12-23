@testitem "rand_graph" setup=[GraphsTestModule] begin
    using .GraphsTestModule
    n, m = 10, 20
    m2 = m ÷ 2
    x = rand(3, n)
    e = rand(4, m2)
    for GRAPH_T in GRAPH_TYPES
        g = rand_graph(n, m, ndata = x, edata = e, graph_type = GRAPH_T)
        @test g.num_nodes == n
        @test g.num_edges == m
        @test g.ndata.x === x
        if GRAPH_T == :coo
            s, t = edge_index(g)
            @test s[1:m2] == t[(m2 + 1):end]
            @test t[1:m2] == s[(m2 + 1):end]
            @test g.edata.e[:, 1:m2] == e
            @test g.edata.e[:, (m2 + 1):end] == e
        end

        rng = MersenneTwister(17)
        g = rand_graph(rng, n, m, bidirected = false, graph_type = GRAPH_T)
        @test g.num_nodes == n
        @test g.num_edges == m

        rng = MersenneTwister(17)
        g2 = rand_graph(rng, n, m, bidirected = false, graph_type = GRAPH_T)
        @test edge_index(g2) == edge_index(g)

        ew = rand(m2)
        rng = MersenneTwister(17)
        g = rand_graph(rng, n, m, bidirected = true, graph_type = GRAPH_T, edge_weight = ew)
        @test get_edge_weight(g) == [ew; ew] broken=(GRAPH_T != :coo)
        
        ew = rand(m)
        rng = MersenneTwister(17)
        g = rand_graph(n, m, bidirected = false, graph_type = GRAPH_T, edge_weight = ew)
        @test get_edge_weight(g) == ew broken=(GRAPH_T != :coo)
    end
end

@testitem "knn_graph" setup=[GraphsTestModule] begin
    using .GraphsTestModule
    has_valid_local_edges(gs) = all(gs) do h
        hs, ht = edge_index(h)
        length(hs) == h.num_edges &&
            all(1 .<= hs .<= h.num_nodes) &&
            all(1 .<= ht .<= h.num_nodes)
    end
    for GRAPH_T in GRAPH_TYPES
        n, k = 10, 3
        x = rand(3, n)
        g = knn_graph(x, k; graph_type = GRAPH_T)
        @test g.num_nodes == 10
        @test g.num_edges == n * k
        @test degree(g, dir = :in) == fill(k, n)
        @test has_self_loops(g) == false

        g = knn_graph(x, k; dir = :out, self_loops = true, graph_type = GRAPH_T)
        @test g.num_nodes == 10
        @test g.num_edges == n * k
        @test degree(g, dir = :out) == fill(k, n)
        @test has_self_loops(g) == true

        graph_indicator = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        g = knn_graph(x, k; graph_indicator, graph_type = GRAPH_T)
        @test g.num_graphs == 2
        s, t = edge_index(g)
        ne = n * k ÷ 2
        @test all(1 .<= s[1:ne] .<= 5)
        @test all(1 .<= t[1:ne] .<= 5)
        @test all(6 .<= s[(ne + 1):end] .<= 10)
        @test all(6 .<= t[(ne + 1):end] .<= 10)

        # Regression tests for issue #772: graph with n_i == k and self_loops = false
        x_small = Float32[0 0.1 5 5.1 5.2; 0 0 0 0 0]
        gi_small = [1, 1, 2, 2, 2]
        for dir in (:in, :out)
            @test_throws AssertionError knn_graph(
                x_small, 2; graph_indicator = gi_small, dir, graph_type = GRAPH_T)

            g_sl = knn_graph(
                x_small, 2; graph_indicator = gi_small, self_loops = true, dir,
                graph_type = GRAPH_T)
            @test g_sl.num_graphs == 2
            @test has_self_loops(g_sl) == true
            @test degree(g_sl; dir) == fill(2, 5)
            s_sl, t_sl = edge_index(g_sl)
            @test all(gi_small[s_sl] .== gi_small[t_sl])
            gs_sl = MLUtils.unbatch(g_sl)
            @test [h.num_edges for h in gs_sl] == [4, 6]
            @test has_valid_local_edges(gs_sl)
        end

        @test_throws AssertionError knn_graph(
            Float32[0 0.1; 0 0], 2; graph_indicator = [1, 1], graph_type = GRAPH_T)
        @test_throws AssertionError knn_graph(
            Float32[0 5; 0 0], 1; graph_indicator = [1, 2], graph_type = GRAPH_T)

        g_min_sl = knn_graph(
            Float32[0 5; 0 0], 1; graph_indicator = [1, 2], self_loops = true,
            graph_type = GRAPH_T)
        s_min, t_min = edge_index(g_min_sl)
        @test [1, 2][s_min] == [1, 2][t_min]
        gs_min_sl = MLUtils.unbatch(g_min_sl)
        @test [h.num_edges for h in gs_min_sl] == [1, 1]
        @test has_valid_local_edges(gs_min_sl)

        # Heterogeneous graph sizes (2, 3, 4, 5 nodes)
        x_var = hcat(Float32[0 0.1; 0 0],
            Float32[10 10.1 10.2; 0 0 0],
            Float32[20 20.1 20.2 20.3; 0 0 0 0],
            Float32[30 30.1 30.2 30.3 30.4; 0 0 0 0 0])
        gi_var = [1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4]
        for dir in (:in, :out)
            g_var = knn_graph(
                x_var, 1; graph_indicator = gi_var, dir, graph_type = GRAPH_T)
            sv, tv = edge_index(g_var)
            @test all(gi_var[sv] .== gi_var[tv])
            @test degree(g_var; dir) == fill(1, 14)
            gs_var = MLUtils.unbatch(g_var)
            @test [h.num_edges for h in gs_var] == [2, 3, 4, 5]
            @test has_valid_local_edges(gs_var)
        end

        @test_throws AssertionError knn_graph(
            x_var, 2; graph_indicator = gi_var, graph_type = GRAPH_T)
        g_var_sl = knn_graph(
            x_var, 2; graph_indicator = gi_var, self_loops = true, graph_type = GRAPH_T)
        svs, tvs = edge_index(g_var_sl)
        @test all(gi_var[svs] .== gi_var[tvs])
        gs_var_sl = MLUtils.unbatch(g_var_sl)
        @test [h.num_edges for h in gs_var_sl] == [4, 6, 8, 10]
        @test has_valid_local_edges(gs_var_sl)

        # Normal uneven batch where every graph has >= k + 1 nodes
        x_uneven = Float32[0 0.1 0.2 5 5.1 5.2 5.3; 0 0 0 0 0 0 0]
        gi_uneven = [1, 1, 1, 2, 2, 2, 2]
        g_uneven = knn_graph(x_uneven, 2; graph_indicator = gi_uneven, graph_type = GRAPH_T)
        su, tu = edge_index(g_uneven)
        @test all(gi_uneven[su] .== gi_uneven[tu])
        gs_uneven = MLUtils.unbatch(g_uneven)
        @test [h.num_edges for h in gs_uneven] == [6, 8]
        @test has_valid_local_edges(gs_uneven)

        # Invalid sizes and non-positive k
        @test_throws AssertionError knn_graph(
            x_small, 3; graph_indicator = gi_small, self_loops = false,
            graph_type = GRAPH_T)
        @test_throws AssertionError knn_graph(
            x_small, 3; graph_indicator = gi_small, self_loops = true,
            graph_type = GRAPH_T)
        @test_throws ArgumentError knn_graph(
            Float32[0 0.1; 0 0], 2; self_loops = false, graph_type = GRAPH_T)
        @test_throws ArgumentError knn_graph(
            Float32[0 0.1; 0 0], 3; self_loops = false, graph_type = GRAPH_T)
        g_unb_sl = knn_graph(
            Float32[0 0.1; 0 0], 2; self_loops = true, graph_type = GRAPH_T)
        @test g_unb_sl.num_edges == 4
        @test degree(g_unb_sl; dir = :in) == [2, 2]
        for sl in (false, true)
            @test knn_graph(
                x_small, 0; graph_indicator = gi_small, self_loops = sl,
                graph_type = GRAPH_T).num_edges == 0
            @test knn_graph(
                Float32[0 5; 0 0], 0; graph_indicator = [1, 2], self_loops = sl,
                graph_type = GRAPH_T).num_edges == 0
            @test knn_graph(
                x_small, 0; self_loops = sl, graph_type = GRAPH_T).num_edges == 0
            @test_throws ArgumentError knn_graph(
                x_small, -1; graph_indicator = gi_small, self_loops = sl,
                graph_type = GRAPH_T)
            @test_throws ArgumentError knn_graph(
                x_small, -1; self_loops = sl, graph_type = GRAPH_T)
        end

        # Unsorted and non-contiguous graph_indicator
        gi_unsorted = [2, 1, 2, 1, 2]
        g_unsorted = knn_graph(
            x_small, 1; graph_indicator = gi_unsorted, graph_type = GRAPH_T)
        s_uns, t_uns = edge_index(g_unsorted)
        @test all(gi_unsorted[s_uns] .== gi_unsorted[t_uns])
        @test_throws AssertionError knn_graph(
            x_small, 2; graph_indicator = gi_unsorted, graph_type = GRAPH_T)

        x_gap = Float32[0 0.1 0.2 5 5.1 5.2; 0 0 0 0 0 0]
        gi_gap = [1, 1, 1, 3, 3, 3]
        g_gap = knn_graph(x_gap, 2; graph_indicator = gi_gap, graph_type = GRAPH_T)
        s_gap, t_gap = edge_index(g_gap)
        @test all(gi_gap[s_gap] .== gi_gap[t_gap])
        @test_throws AssertionError knn_graph(
            x_small, 2; graph_indicator = [1, 1, 3, 3, 3], graph_type = GRAPH_T)
    end
end

@testitem "radius_graph" setup=[GraphsTestModule] begin
    using .GraphsTestModule
    for GRAPH_T in GRAPH_TYPES
        n, r = 10, 0.5
        x = rand(3, n)
        g = radius_graph(x, r; graph_type = GRAPH_T)
        @test g.num_nodes == 10
        @test has_self_loops(g) == false

        g = radius_graph(x, r; dir = :out, self_loops = true, graph_type = GRAPH_T)
        @test g.num_nodes == 10
        @test has_self_loops(g) == true

        graph_indicator = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        g = radius_graph(x, r; graph_indicator, graph_type = GRAPH_T)
        @test g.num_graphs == 2
        s, t = edge_index(g)
        @test (s .> 5) == (t .> 5)
    end
end

@testitem "rand_bipartite_heterograph" begin
    g = rand_bipartite_heterograph((10, 15), (20, 20))
    @test g.num_nodes == Dict(:A => 10, :B => 15)
    @test g.num_edges == Dict((:A, :to, :B) => 20, (:B, :to, :A) => 20)
    sA, tB = edge_index(g, (:A, :to, :B))
    for (s, t) in zip(sA, tB)
        @test 1 <= s <= 10
        @test 1 <= t <= 15
        @test has_edge(g, (:A,:to,:B), s, t)
        @test has_edge(g, (:B,:to,:A), t, s)
    end

    g = rand_bipartite_heterograph((2, 2), (4, 0), bidirected=false)
    @test has_edge(g, (:A,:to,:B), 1, 1)
    @test !has_edge(g, (:B,:to,:A), 1, 1)
end

@testitem "rand_temporal_radius_graph" begin
    using Statistics
    number_nodes = 30
    number_snapshots = 5
    r = 0.1
    speed = 0.1
    tg = rand_temporal_radius_graph(number_nodes, number_snapshots, speed, r)
    @test tg.num_nodes == [number_nodes for i in 1:number_snapshots]
    @test tg.num_snapshots == number_snapshots
    r2 = 0.95
    tg2 = rand_temporal_radius_graph(number_nodes, number_snapshots, speed, r2)
    @test mean(mean(degree.(tg.snapshots)))<=mean(mean(degree.(tg2.snapshots)))
end

@testitem "rand_temporal_hyperbolic_graph" begin
    using Statistics
    @test GNNGraphs._hyperbolic_distance([1.0,1.0],[1.0,1.0];ζ=1)==0
    @test GNNGraphs._hyperbolic_distance([0.23,0.11],[0.98,0.55];ζ=1) == GNNGraphs._hyperbolic_distance([0.98,0.55],[0.23,0.11];ζ=1)
    number_nodes = 30
    number_snapshots = 5
    α, R, speed, ζ = 1, 1, 0.1, 1
  
    tg = rand_temporal_hyperbolic_graph(number_nodes, number_snapshots; α, R, speed, ζ)
    @test tg.num_nodes == [number_nodes for i in 1:number_snapshots]
    @test tg.num_snapshots == number_snapshots
    R = 10
    tg1 = rand_temporal_hyperbolic_graph(number_nodes, number_snapshots; α, R, speed, ζ)
    @test mean(mean(degree.(tg1.snapshots)))<=mean(mean(degree.(tg.snapshots)))
end
