using Enzyme, Test

@testset "Tape-pool limits stay representable without partial updates" begin
    pool = Enzyme.Compiler
    previous = pool.tape_pool_stats().limit
    try
        for T in (Int, UInt, Int128, UInt128, BigInt)
            @test pool.tape_pool_limit!(T(typemax(Int))) == previous
            @test pool.tape_pool_stats().limit == typemax(Int)
            @test pool.tape_pool_limit!(previous) == typemax(Int)
        end
        before = pool.tape_pool_stats()
        for T in (UInt, Int128, UInt128, BigInt)
            @test_throws InexactError pool.tape_pool_limit!(T(typemax(Int)) + 1)
            @test pool.tape_pool_stats() == before
        end
        @test_throws ArgumentError pool.tape_pool_limit!(-1)
        @test pool.tape_pool_stats() == before
    finally
        pool.tape_pool_limit!(previous)
    end
end
