using Enzyme, Test

const ADDRESS_IDS = Dict{UInt, UInt}(7 => 1)

# On Julia 1.10 the failure path of getindex boxes the address for a KeyError.
# Type analysis used to treat that call as a possible escape of the pointer.
@inline address_id(key) = haskey(ADDRESS_IDS, key) ? ADDRESS_IDS[key] : key
@noinline address_id_call(key) = address_id(key)
@noinline address_has_id(key, id) = address_id(key) == id
@noinline address_has_id_call(key, id) = address_has_id(key, id)

@inline sum_by_address(x) = address_id(UInt(pointer(x))) == 3 ? 0.0 : sum(x)
sum_by_returned_id(x) = address_id_call(UInt(pointer(x))) == 3 ? 0.0 : sum(x)
sum_by_id_check(x) = address_has_id(UInt(pointer(x)), 3) ? 0.0 : sum(x)
sum_by_nested_check(x) = address_has_id_call(UInt(pointer(x)), 3) ? 0.0 : sum(x)

weighted_sum_by_address(x, w) = sum_by_address(x .* w)

# These only compare the address, with a key that the dictionary stores or with a stored number.
sum_if_not_a_key(x) = haskey(ADDRESS_IDS, UInt(pointer(x))) ? 0.0 : sum(x)
sum_if_not_the_id(x) = UInt(pointer(x)) == ADDRESS_IDS[UInt(7)] ? 0.0 : sum(x)

function gradient_of_sum(f)
    x = [2.0, -1.0, 4.0]
    dx = zero(x)
    GC.@preserve x autodiff(Reverse, f, Active, Duplicated(x, dx))
    return dx
end

function address_key_gradient(x, w)
    dx = zero(x)
    autodiff(Reverse, weighted_sum_by_address, Active, Duplicated(x, dx), Const(w))
    return dx
end

# On Julia 1.12 and 1.13 the lookup compares the address with a stored key that is known to be
# an integer. Type analysis accepts that, but not yet an address that is also the key of a
# possible KeyError, or that a branch replaces by the stored number.
@static if VERSION >= v"1.12-"
    @testset "An array address used as an integer dictionary key" begin
        @test gradient_of_sum(sum_if_not_a_key) == ones(3)
        @test gradient_of_sum(sum_if_not_the_id) == ones(3)
        @test_broken address_key_gradient([2.0, -1.0, 4.0], [0.5, 3.0, -2.0]) ≈ [0.5, 3.0, -2.0]
    end
elseif VERSION >= v"1.11-"
    @testset "An array address used as an integer dictionary key" begin
        @test_skip "not measured on Julia 1.11"
    end
else
    @testset "An array address used as an integer dictionary key" begin
        x = [2.0, -1.0, 4.0]
        w = [0.5, 3.0, -2.0]
        dx = zero(x)
        @test address_key_gradient(x, w) ≈ w
        @test gradient_of_sum(sum_if_not_a_key) == ones(3)
        @test gradient_of_sum(sum_if_not_the_id) == ones(3)

        # Use an existing array so that the same compiled derivative can take
        # both the address and the stored number through the comparison.
        @testset "$f" for f in (sum_by_address, sum_by_returned_id, sum_by_id_check, sum_by_nested_check)
            GC.@preserve x begin
                key = UInt(pointer(x))
                try
                    for id in (nothing, UInt(3), UInt(4))
                        if id !== nothing
                            ADDRESS_IDS[key] = id
                        end
                        fill!(dx, 0)
                        _, primal = autodiff(ReverseWithPrimal, f, Active, Duplicated(x, dx))
                        @test primal == (id == 3 ? 0.0 : sum(x))
                        @test dx == fill(id == 3 ? 0.0 : 1.0, length(x))
                    end
                finally
                    delete!(ADDRESS_IDS, key)
                end
            end
        end
    end
end
