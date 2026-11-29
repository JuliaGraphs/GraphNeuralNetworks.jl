@testmodule TestModuleGNNlib begin

using Pkg

### GPU backends settings ############
# tried to put this in __init__ but is not executed for some reason

## Uncomment below to change the default test settings
# ENV["GNN_TEST_CUDA"] = "true"
# ENV["GNN_TEST_AMDGPU"] = "true"
# ENV["GNN_TEST_Metal"] = "true"

to_test(backend) = get(ENV, "GNN_TEST_$(backend)", "false") == "true"
has_dependecies(pkgs) = all(pkg -> haskey(Pkg.project().dependencies, pkg), pkgs)
deps_dict = Dict(:CUDA => ["CUDA", "cuDNN"], :AMDGPU => ["AMDGPU"], :Metal => ["Metal"])

for (backend, deps) in deps_dict
    if to_test(backend)
        if !has_dependecies(deps)
            Pkg.add(deps)
        end
        @eval using $backend
        if backend == :CUDA
            @eval using cuDNN
        end
        @eval $backend.allowscalar(false)
    end
end
######################################

import Reexport: @reexport

@reexport using GNNlib
@reexport using GNNGraphs
@reexport using NNlib
@reexport using MLUtils
@reexport using SparseArrays
@reexport using Test, Random, Statistics
@reexport using MLDataDevices
using Functors: fmap, fmapstructure_with_path
using FiniteDifferences: FiniteDifferences
using Zygote: Zygote
using Flux: Flux

# Mooncake.jl requires Julia >= 1.12
const TEST_MOONCAKE = VERSION >= v"1.12"
if TEST_MOONCAKE
    import Mooncake
end

# Enzyme runs only in the CI job on the latest Julia release, to keep the 1.10
# job's run time down.
const TEST_ENZYME = VERSION >= v"1.12"
if TEST_ENZYME
    import Enzyme # loads FluxEnzymeExt, which backs Flux.AutoEnzyme()
end

# from this module
export D_IN, D_OUT, GRAPH_TYPES, TEST_GRAPHS,
       test_gradients, finitediff_withgradient,
       check_equal_leaves, gpu_backend, TEST_MOONCAKE


const D_IN = 3
const D_OUT = 5

function finitediff_withgradient(f, x...)
    y = f(x...)
    # We set a range to avoid domain errors
    fdm = FiniteDifferences.central_fdm(5, 1, max_range=1e-2)
    return y, FiniteDifferences.grad(fdm, f, x...)
end

function check_equal_leaves(a, b; rtol=1e-4, atol=1e-4)
    equal = true
    fmapstructure_with_path(a, b) do kp, x, y
        if x isa AbstractArray
            # @show kp
            # @assert isapprox(x, y; rtol, atol)
            if !isapprox(x, y; rtol, atol)
                equal = false
            end
        end
    end
    @assert equal
end

# Gradient from a generic AD backend, compared against the reference (y, g).
function test_gradients_with_backend(backend, loss_fn, y, g, args...; rtol, atol)
    y2, g2 = Flux.withgradient(loss_fn, backend, args...)
    @assert isapprox(y, y2; rtol, atol)
    check_equal_leaves(g2, g; rtol, atol)
end

function test_gradients(
            f,
            graph::GNNGraph, 
            xs...;
            rtol=1e-5, atol=1e-5,
            test_gpu = false,
            test_grad_f = true,
            test_grad_x = true,
            # Reference AD: finite differences for CPU tests, Zygote (on CPU) for GPU tests.
            reference = test_gpu ? Flux.AutoZygote() : :finitediff,
            ad_backends = test_gpu ? [] :
                          [Flux.AutoZygote(), Flux.AutoMooncake(), Flux.AutoEnzyme()],
            loss = (f, g, xs...) -> mean(f(g, xs...)),
            # false skips Enzyme on :dense graphs, where `propagate(copy_xj, g, +)`
            # multiplies by the union-typed `adjacency_matrix(g; weighted = false)`
            # and Enzyme throws an IllegalTypeAnalysisException.
            enzyme_dense = true,
            )

    # Mooncake requires Julia >= 1.12 and errors on sparse graph internals.
    if !TEST_MOONCAKE || graph.graph isa AbstractSparseMatrix
        ad_backends = filter(b -> !(b isa Flux.AutoMooncake), ad_backends)
    end

    # Other layers Enzyme cannot handle opt out per call site via `ad_backends`.
    if !TEST_ENZYME || (!enzyme_dense && get_graph_type(graph) == :dense)
        ad_backends = filter(b -> !(b isa Flux.AutoEnzyme), ad_backends)
    end

    ## Let's make sure first that the forward pass works.
    l = loss(f, graph, xs...)
    @assert l isa Number
    if test_gpu
        gpu_dev = gpu_device(force=true)
        cpu_dev = cpu_device()
        graph_gpu = graph |> gpu_dev
        xs_gpu = xs |> gpu_dev
        f_gpu = f |> gpu_dev
        l_gpu = loss(f_gpu, graph_gpu, xs_gpu...)
        @assert l_gpu isa Number
    end

    if test_grad_x
        # Reference gradient with respect to input.
        y, g = if reference === :finitediff
            # Cast to Float64 to avoid precision issues.
            f64 = f |> Flux.f64
            xs64 = xs .|> Flux.f64
            finitediff_withgradient((xs...) -> loss(f64, graph, xs...), xs64...)
        else
            Flux.withgradient((xs...) -> loss(f, graph, xs...), reference, xs...)
        end
        @assert isapprox(l, y; rtol, atol)

        for backend in ad_backends
            test_gradients_with_backend(backend, (xs...) -> loss(f, graph, xs...), y, g, xs...; rtol, atol)
        end

        if test_gpu
            # Zygote gradient with respect to input on GPU.
            y_gpu, g_gpu = Zygote.withgradient((xs...) -> loss(f_gpu, graph_gpu, xs...), xs_gpu...)
            @assert get_device(g_gpu) == get_device(xs_gpu)
            @assert isapprox(y_gpu, y; rtol, atol)
            check_equal_leaves(g_gpu |> cpu_dev, g; rtol, atol)
        end
    end

    if test_grad_f
        # Reference gradient with respect to f.
        y, g = if reference === :finitediff
            # Cast to Float64 to avoid precision issues.
            f64 = f |> Flux.f64
            ps, re = Flux.destructure(f64)
            y_fd, g_fd = finitediff_withgradient(ps -> loss(re(ps), graph, xs...), ps)
            # Rebuild from a zeroed model, so non-trainable arrays (e.g. BatchNorm's
            # running stats) compare as zero gradients instead of as model values.
            _, re0 = Flux.destructure(fmap(x -> x isa AbstractArray ? zero(x) : x, f64))
            y_fd, (re0(g_fd[1]),)
        else
            Flux.withgradient(f -> loss(f, graph, xs...), reference, f)
        end
        @assert isapprox(l, y; rtol, atol)

        # Skip comparison for parameterless layers (no gradients wrt f).
        if !isempty(Flux.trainables(f))
            for backend in ad_backends
                test_gradients_with_backend(backend, f -> loss(f, graph, xs...), y, g, f; rtol, atol)
            end
        end

        if test_gpu
            # Zygote gradient with respect to f on GPU.
            y_gpu, g_gpu = Zygote.withgradient(f -> loss(f,graph_gpu, xs_gpu...), f_gpu)
            # @assert get_device(g_gpu) == get_device(xs_gpu)
            @assert isapprox(y_gpu, y; rtol, atol)
            check_equal_leaves(g_gpu |> cpu_dev, g; rtol, atol)
        end
    end
    @test true # if we reach here, the test passed
    return true
end

function generate_test_graphs(graph_type; do_coalesce=false)
    adj1 = [0 1 0 1
            1 0 1 0
            0 1 0 1
            1 0 1 0]

    g1 = GNNGraph(adj1,
                    ndata = rand(Float32, D_IN, 4);
                    graph_type)

    adj_single_vertex = [0 0 0 1
                         0 0 0 0
                         0 0 0 1
                         1 0 1 0]

    g_single_vertex = GNNGraph(adj_single_vertex,
                                ndata = rand(Float32, D_IN, 4);
                                graph_type)
    
    if graph_type == :coo && do_coalesce
        g1 = coalesce(g1)
        g_single_vertex = coalesce(g_single_vertex)
    end

    return (g1, g_single_vertex)
end

GRAPH_TYPES = [:coo, :dense, :sparse]
TEST_GRAPHS = [generate_test_graphs(:coo)...,
               generate_test_graphs(:coo, do_coalesce=true)...,
               generate_test_graphs(:dense)...,
               generate_test_graphs(:sparse)...]


function gpu_backend()
    dev = gpu_device()
    if dev isa CUDADevice
        return "CUDA"
    elseif dev isa AMDGPUDevice
        return "AMDGPU"
    elseif dev isa MetalDevice
        return "Metal"
    else
        return "Unknown"
    end
end

end # module