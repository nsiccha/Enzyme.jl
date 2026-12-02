using Enzyme, Test

pmap_record(i, values) = (values[i] = i)
pmap_fail(i) = error("pmap body failed")

function pmap_empty_parallel()
    Enzyme.@parallel for i in 1:0
        error("an empty parallel loop must not run its body")
    end
    return nothing
end

@testset "pmap balances threaded regions" begin
    before = ccall(:jl_in_threaded_region, Cint, ())
    @test Enzyme.pmap(pmap_fail, 0) === nothing
    @test pmap_empty_parallel() === nothing
    @test ccall(:jl_in_threaded_region, Cint, ()) == before

    values = zeros(Int, 5)
    @test Enzyme.pmap(pmap_record, length(values), values) === nothing
    @test values == collect(1:5)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before

    @test_throws ArgumentError Enzyme.pmap(pmap_fail, -1)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before
    @test_throws TaskFailedException Enzyme.pmap(pmap_fail, 1)
    @test ccall(:jl_in_threaded_region, Cint, ()) == before
end
