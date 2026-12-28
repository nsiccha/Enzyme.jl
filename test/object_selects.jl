using Enzyme, Test

# LLVM turns the merge after a short branch into a `select`, on Julia 1.13 also between two pointers it derived from
# objects before. Reverse cannot keep a derived pointer for later: `EnzymeInternalError`, "Illegal cached pointer".
# Enzyme now selects the object and derives the pointer from it (`object_selects`).
mutable struct SelectedArrays
    const u::Vector{Float64}
    v::Vector{Float64}
end
mutable struct SelectedNumbers
    a::Float64
    b::Float64
    u::Vector{Float64}
end

@noinline select_touch!(v, x) = (v[1] += x; nothing)
@noinline select_bump!(o::SelectedNumbers, x) = (o.a += x; o.b *= x; nothing)

function select_after_try(x, a, b, k)
    s = x
    o = a
    try
        o.v[k] = x
    catch
    end
    select_touch!(o.u, x)
    x > 0.3 || (s += 1.5x; o = k == 1 ? a : b)
    return s + o.v[2] * x
end
function select_length(x, a, b, k)
    s = x
    o = a
    try
        o.v[k] = x
    catch
    end
    select_touch!(o.u, x)
    x > 0.3 || (s += 1.5x; o = k == 1 ? a : b)
    return s + (checkbounds(Bool, o.v, 2) ? 0.5 : x)
end
function select_numbers(x, a, b, k)
    s = a.a * x
    select_bump!(a, x)
    o = a
    x > 0.8 && (s += 1.5x; o = b)
    select_bump!(o, x)
    return s + o.b * x + o.a
end

selected_arrays() = (SelectedArrays([0.6, 0.12], [0.3, 0.6]), SelectedArrays([0.5, 0.2], [0.8, 0.9]))
selected_numbers() = (SelectedNumbers(0.4, 0.7, [0.2]), SelectedNumbers(0.9, 0.3, [0.5]))

@testset "$f, x = $x, k = $k" for (f, make) in (
            (select_after_try, selected_arrays), (select_length, selected_arrays), (select_numbers, selected_numbers),
        ), x in (0.2, 0.7, 0.9), k in (1, 2)
    difference = (f(x + 1.0e-6, make()..., k) - f(x - 1.0e-6, make()..., k)) / 2.0e-6
    for mode in (Reverse, set_runtime_activity(Reverse))
        a, b = make()
        ga, gb = Enzyme.make_zero(a), Enzyme.make_zero(b)
        @test autodiff(mode, f, Active, Active(x), Duplicated(a, ga), Duplicated(b, gb), Const(k))[1][1] ≈ difference atol = 1.0e-6
    end
    a, b = make()
    ga, gb = Enzyme.make_zero(a), Enzyme.make_zero(b)
    @test autodiff(Forward, f, Duplicated(x, 1.0), Duplicated(a, ga), Duplicated(b, gb), Const(k))[1] ≈ difference atol = 1.0e-6
end

@testset "the selected object gets the derivative, x = $x, k = $k" for (x, k, da, db) in (
        (0.7, 1, [0.0, 0.7], [0.0, 0.0]), (0.2, 1, [0.0, 0.2], [0.0, 0.0]), (0.2, 2, [0.0, 0.0], [0.0, 0.2]),
        # The `try` replaced the number that is read.
        (0.7, 2, [0.0, 0.0], [0.0, 0.0]),
    )
    a, b = selected_arrays()
    ga, gb = Enzyme.make_zero(a), Enzyme.make_zero(b)
    autodiff(Reverse, select_after_try, Active, Active(x), Duplicated(a, ga), Duplicated(b, gb), Const(k))
    @test ga.v ≈ da
    @test gb.v ≈ db
end

# Without a defined condition, two `select`s could take the object from one side and the offset from the other.
if VERSION >= v"1.12"
    @testset "both selects use one condition" begin
        ir = """
        define double @f(ptr addrspace(10) %a, ptr addrspace(10) %b) {
          %p = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
          %q = getelementptr i8, ptr addrspace(11) %p, i64 80
          %r = addrspacecast ptr addrspace(10) %b to ptr addrspace(11)
          %s = select i1 undef, ptr addrspace(11) %q, ptr addrspace(11) %r
          %v = load double, ptr addrspace(11) %s
          ret double %v
        }"""
        Enzyme.LLVM.Context() do ctx
            mod = parse(Enzyme.LLVM.Module, ir)
            f = Enzyme.LLVM.functions(mod)["f"]
            Enzyme.Compiler.nodecayed_selects!(f)
            result = string(f)
            condition = match(r"(%\w+) = freeze i1 undef", result)
            @test condition !== nothing
            @test occursin("select i1 $(condition[1]), ptr addrspace(10) %a, ptr addrspace(10) %b", result)
            @test occursin("select i1 $(condition[1]), i64 80, i64 0", result)
        end
    end
end
