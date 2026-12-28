using Enzyme, Test

# Base.unalias copies the indices if the two data addresses compare equal.
# On that edge LLVM used the parent's Float64 pointer as the source of the
# Int copy, even when the two fresh arrays never alias at run time.
const observations = [0.4, -0.2, 0.9]
const weights = [0.1, 0.2]
const coefficients = [1.0 2.0; 3.0 4.0]
view_loss(x) = sum(abs2, view(x .* 2, ones(Int, 3)) .- observations)
view_concat(x) = sum(view(vcat([x[1]], Vector{Float64}(undef, 0)), ones(Int, 3)))
view_repeated(s) = sum(view(s .* weights, ones(Int, 3)))
view_mixed(s) = sum(view(s .* weights, [1, 1, 2]))
view_column(s) = sum(view(s .* coefficients, ones(Int, 3), 1))

@testset "View of a computed array with local indices" begin
    for (f, expected) in ((view_loss, 12.4), (view_concat, 3.0))
        dx = zeros(1)
        autodiff(Reverse, f, Active, Duplicated([0.7], dx))
        @test only(dx) ≈ expected
    end
    for (f, expected) in ((view_repeated, 0.3), (view_mixed, 0.4), (view_column, 3.0))
        @test autodiff(Reverse, f, Active, Active(0.7))[1][1] ≈ expected
    end
    @test only(autodiff(Forward, view_loss, Duplicated([0.7], [1.0]))) ≈ 12.4
end

# The comparison still has to trigger a copy when the arrays share storage.
alias_weight(x, a, b) = Base.unalias(a, b) === b ? 2x : 3x

@testset "Comparison of data addresses" begin
    a = [1, 2]
    for (b, expected) in ((a, 3.0), (copy(a), 2.0))
        (dx, _, _), y = autodiff(ReverseWithPrimal, alias_weight, Active, Active(2.0), Const(a), Const(b))
        @test dx == expected
        @test y == 2 * expected
    end
end

# From Julia 1.12 on, a type check compares two addresses, too. LLVM has to see what it tells:
# otherwise it keeps the offset of the element, and Enzyme cannot differentiate that.
function list_in_list(a, x)
    lists = Any[Any[a]]
    b = (lists[1]::Vector{Any})[1]::Vector{Float64}
    return b[1] * x[1] + b[2] * x[2]
end
function list_in_two_lists(a, x)
    lists = Any[Any[Any[a]]]
    b = ((lists[1]::Vector{Any})[1]::Vector{Any})[1]::Vector{Float64}
    return b[1] * x[1] + b[2] * x[2]
end

@testset "Type check of an element: $f" for f in (list_in_list, list_in_two_lists)
    a, x = [5.0, 7.0], [0.5, 1.5]
    for A in (Const(a), Duplicated(a, zeros(2)))
        dx = zeros(2)
        autodiff(Reverse, Const(f), Active, A, Duplicated(copy(x), dx))
        @test dx == a
    end
    da = zeros(2)
    autodiff(Reverse, Const(f), Active, Duplicated(a, da), Const(x))
    @test da == x
    @test only(autodiff(Forward, Const(f), Const(a), Duplicated(x, [1.0, 0.0]))) == 5.0
end
