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
end

function test_worker(name)
    if name in (
            "threads/2", "nested_threads/2", "task_results/2", "tracked_tape_pool/2",
            "packed_cache_size_hints/2", "tape_pool/2", "plain_add_tasks/2",
        )
        # Run these testsets with multiple threads.
        return addworker(; exeflags = ["--threads=2"])
    end
end

const init_code = quote end

@info "Testing against" Enzyme_jll.libEnzyme
runtests(Enzyme, args; testsuite, init_code, test_worker)
