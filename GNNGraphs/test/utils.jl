@testitem "edge encoding/decoding" begin
    # not is_bidirected
    n = 5
    s = [1, 1, 2, 3, 3, 4, 5]
    t = [1, 3, 1, 1, 2, 5, 5]

    # directed=true
    idx, maxid = GNNGraphs.edge_encoding(s, t, n)
    @test maxid == n^2
    @test idx == [1, 3, 6, 11, 12, 20, 25]

    sdec, tdec = GNNGraphs.edge_decoding(idx, n)
    @test sdec == s
    @test tdec == t

    n1, m1 = 10, 30
    g = rand_graph(n1, m1)
    s1, t1 = edge_index(g)
    idx, maxid = GNNGraphs.edge_encoding(s1, t1, n1)
    sdec, tdec = GNNGraphs.edge_decoding(idx, n1)
    @test sdec == s1
    @test tdec == t1

    # directed=false
    idx, maxid = GNNGraphs.edge_encoding(s, t, n, directed = false)
    @test maxid == n * (n + 1) ÷ 2
    @test idx == [1, 3, 2, 3, 7, 14, 15]

    mask = s .> t
    snew = copy(s)
    tnew = copy(t)
    snew[mask] .= t[mask]
    tnew[mask] .= s[mask]
    sdec, tdec = GNNGraphs.edge_decoding(idx, n, directed = false)
    @test sdec == snew
    @test tdec == tnew

    n1, m1 = 6, 8
    g = rand_graph(n1, m1)
    s1, t1 = edge_index(g)
    idx, maxid = GNNGraphs.edge_encoding(s1, t1, n1, directed = false)
    sdec, tdec = GNNGraphs.edge_decoding(idx, n1, directed = false)
    mask = s1 .> t1
    snew = copy(s1)
    tnew = copy(t1)
    snew[mask] .= t1[mask]
    tnew[mask] .= s1[mask]
    @test sdec == snew
    @test tdec == tnew

    @testset "directed=false, self_loops=false" begin
        n = 5
        edges = [(1,2), (3,1), (1,4), (1,5), (2,3), (2,4), (2,5), (3,4), (3,5), (4,5)]
        s = [e[1] for e in edges]
        t = [e[2] for e in edges]
        g = GNNGraph(s, t)
        idx, idxmax = GNNGraphs.edge_encoding(s, t, n, directed=false, self_loops=false)
        @test idxmax == n * (n - 1) ÷ 2
        @test idx == 1:idxmax
        
        snew, tnew = GNNGraphs.edge_decoding(idx, n, directed=false, self_loops=false)
        @test snew == [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
        @test tnew == [2, 3, 4, 5, 3, 4, 5, 4, 5, 5]
    end

    @testset "directed=false, self_loops=false" begin
        n = 5
        edges = [(1,2), (3,1), (1,4), (1,5), (2,3), (2,4), (2,5), (3,4), (3,5), (4,5)]
        s = [e[1] for e in edges]
        t = [e[2] for e in edges]

        idx, idxmax = GNNGraphs.edge_encoding(s, t, n, directed=false, self_loops=false)
        @test idxmax == n * (n - 1) ÷ 2
        @test idx == 1:idxmax
        
        snew, tnew = GNNGraphs.edge_decoding(idx, n, directed=false, self_loops=false)
        @test snew == [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
        @test tnew == [2, 3, 4, 5, 3, 4, 5, 4, 5, 5]
    end

    @testset "directed=true, self_loops=false" begin
        n = 5
        edges = [(1,2), (3,1), (1,4), (1,5), (2,3), (2,4), (2,5), (3,4), (3,5), (4,5)]
        s = [e[1] for e in edges]
        t = [e[2] for e in edges]

        idx, idxmax = GNNGraphs.edge_encoding(s, t, n, directed=true, self_loops=false)
        @test idxmax == n^2 - n
        @test idx == [1, 9, 3, 4, 6, 7, 8, 11, 12, 16]
        snew, tnew = GNNGraphs.edge_decoding(idx, n, directed=true, self_loops=false)
        @test snew == s
        @test tnew == t
    end
end

@testitem "color_refinement" setup=[GraphsTestModule] begin
    using .GraphsTestModule
    using StableRNGs
    for GRAPH_T in GRAPH_TYPES
        rng = StableRNG(17)
        g = rand_graph(rng, 10, 20, graph_type = GRAPH_T)
        x0 = ones(Int, 10)
        x, ncolors, niters = color_refinement(g, x0)
        @test ncolors == 9
        @test niters == 3
        @test x == [1, 2, 3, 4, 5, 6, 7, 1, 8, 9]
        @test x0 == ones(Int, 10)

        x2, _, _ = color_refinement(g)
        @test x2 == x

        # Path graphs requiring >= 3 refinement steps
        for n in (5, 7, 9, 11)
            s = vcat(1:(n - 1), 2:n)
            t = vcat(2:n, 1:(n - 1))
            gp = GNNGraph(s, t; graph_type = GRAPH_T)
            xp, ncp, nip = color_refinement(gp)
            expected_colors = cld(n, 2)
            @test ncp == expected_colors
            @test nip == expected_colors
            @test xp == vcat(1:expected_colors, (expected_colors - 1):-1:1)
        end

        # Directed path graph: 1 -> 2 -> 3 -> 4 -> 5
        gd = GNNGraph(1:4, 2:5; graph_type = GRAPH_T)
        xd, ncd, nid = color_refinement(gd)
        @test ncd == 5
        @test nid == 5
        @test xd == [1, 2, 3, 4, 5]

        # Weighted graph should use unweighted topology for chunking
        gw = GNNGraph([1, 2, 2, 3], [2, 1, 3, 2], Float32[0.5, 0.5, 2.0, 2.0]; graph_type = GRAPH_T)
        xw, ncw, niw = color_refinement(gw)
        @test ncw == 2
        @test niw == 2
        @test xw == [1, 2, 1]

        # Graph with isolated nodes and 0-edge graph
        gi = GNNGraph([1, 2], [2, 1]; num_nodes = 4, graph_type = GRAPH_T)
        xi, nci, nii = color_refinement(gi)
        @test nci == 2
        @test nii == 2
        @test xi == [1, 1, 2, 2]

        g_no_edges = GNNGraph(Int[], Int[]; num_nodes = 4, graph_type = GRAPH_T)
        xne, ncne, nine = color_refinement(g_no_edges)
        @test ncne == 1
        @test nine == 1
        @test xne == [1, 1, 1, 1]

        # Empty graph (0 nodes)
        g_empty = GNNGraph(Int[], Int[]; num_nodes = 0, graph_type = GRAPH_T)
        xe, nce, nie = color_refinement(g_empty)
        @test isempty(xe)
        @test nce == 0
        @test nie == 0
    end

    # Custom / non-canonical x0 is not mutated and converges without extra iterations
    g_k3 = GNNGraph([1, 2, 2, 3, 3, 1], [2, 1, 3, 2, 1, 3])
    x0_custom = Int32[10, 20, 10]
    xc, ncc, nic = color_refinement(g_k3, x0_custom)
    @test x0_custom == Int32[10, 20, 10]
    @test ncc == 2
    @test nic == 1
    @test xc == [1, 2, 1]
end
