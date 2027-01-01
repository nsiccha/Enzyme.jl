import Enzyme
import Enzyme_jll
using ParallelTestRunner: addworker, filter_tests!, find_tests, parse_args, runtests

# Start with autodiscovered tests
testsuite = find_tests(@__DIR__)
# Add threads tests to be run with multiple Julia threads (will be configured in
# `test_worker`).
testsuite["threads/2"] = :(include($(joinpath(@__DIR__, "threads.jl"))))
testsuite["nested_threads/2"] = :(include($(joinpath(@__DIR__, "nested_threads.jl"))))
testsuite["task_results/2"] = :(include($(joinpath(@__DIR__, "task_results.jl"))))
testsuite["plain_add_tasks/2"] = :(include($(joinpath(@__DIR__, "plain_add_tasks.jl"))))
testsuite["tracked_tape_pool/2"] = :(include($(joinpath(@__DIR__, "tracked_tape_pool.jl"))))
testsuite["packed_cache_size_hints/2"] = :(include($(joinpath(@__DIR__, "packed_cache_size_hints.jl"))))
testsuite["tape_pool/2"] = :(include($(joinpath(@__DIR__, "tape_pool.jl"))))
# Also with the bounds checks of the other files (see `test_worker`).
testsuite["cleared_reference_slots/checked"] = :(include($(joinpath(@__DIR__, "cleared_reference_slots.jl"))))
# Exclude integration tests, they're handled differently (they each run in their
# own environment)
for (k, _) in testsuite
    startswith(k, "integration/") && delete!(testsuite, k)
end

# Parse arguments
args = parse_args(ARGS)

if filter_tests!(testsuite, args)
    # Skip GPU-specific tests by default.
    delete!(testsuite, "metal")
    delete!(testsuite, "cuda")
    delete!(testsuite, "amdgpu")
    delete!(testsuite, "common")

    # Skipped until https://github.com/EnzymeAD/Enzyme.jl/issues/2620 is fixed.
    if Sys.iswindows()
        delete!(testsuite, "ext/specialfunctions")
    end

    # On a 32-bit platform, each kernel of JLArrays fails in GPUCompiler with "Invalid
    # return type for runtime function 'unbox_int64'". The failure occurs without Enzyme.
    # Skipped until https://github.com/JuliaGPU/GPUCompiler.jl/issues/1085 is fixed.
    if Sys.WORD_SIZE == 32
        delete!(testsuite, "ext/jlarrays")
    end

    # Before Julia 1.14.0-beta3, LLVM loses the debug location of the `threadid` call in
    # `wait`. The module does not verify, and an assertions build of Julia aborts, so
    # these files cannot run. Julia fixed that with the LLVM build of
    # https://github.com/JuliaLang/julia/pull/65588.
    if v"1.14-" <= VERSION < v"1.14.0-beta3"
        for name in ("threads", "threads/2", "locks", "ext/jlarrays")
            haskey(testsuite, name) || continue
            testsuite[name] = quote
                using Test
                @test_broken false
            end
        end
    end
end

function test_worker(name)
    if name == "growing_vector_reloads"
        # An interactive thread enables atomic adds. Forced bounds checks
        # also hide the stale load on Julia 1.12.
        return addworker(; exeflags = ["--threads=1", "--check-bounds=auto"])
    end
    if name == "cleared_reference_slots"
        # Forced bounds checks inline the broadcast whose stack slot this file is about.
        return addworker(; exeflags = ["--check-bounds=auto"])
    end
    if name in ("vector_growth", "vector_resize", "vector_workspace")
        return addworker(; exeflags = ["--threads=2", "--check-bounds=auto"])
    end
    if name in (
            "threads/2", "nested_threads/2", "task_results/2", "tracked_tape_pool/2",
            "packed_cache_size_hints/2", "tape_pool/2", "plain_add_tasks/2",
        )
        # Run these testsets with multiple threads.
        return addworker(; exeflags = ["--threads=2"])
    end
    # It lifts the freeze of the compiler's world, which cannot be undone in its process.
    name == "attributor_stages" || return nothing
    return addworker()
end

const init_code = quote end

@info "Testing against" Enzyme_jll.libEnzyme
runtests(Enzyme, args; testsuite, init_code, test_worker)
