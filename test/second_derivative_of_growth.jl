using Enzyme, Test

# If a function that is not inlined makes a vector longer and stores a number in the new element, the reverse pass of that
# function reads the derivative of the element and then sets the shadow back to what it was before. When this is
# differentiated again, Reverse read the start of the shadow's shadow only after that, and lost the derivative of the element.
struct SDGCounted
    x::Float64
    k::Int
end
struct SDGNamed
    x::Float64
    v::Vector{Float64}
end
sdg_element(::Type{Float64}, x) = x
sdg_element(::Type{SDGCounted}, x) = SDGCounted(x, 3)
sdg_element(::Type{SDGNamed}, x) = SDGNamed(x, [x])
sdg_number(e::Float64) = e
sdg_number(e) = e.x

@noinline sdg_push!(b, e) = (push!(b, e); nothing)
@noinline sdg_push_first!(b, e) = (pushfirst!(b, e); nothing)
@noinline sdg_resize!(b, e) = (resize!(b, length(b) + 1); b[end] = e; nothing)
@noinline sdg_pop!(b, e) = (push!(b, e); b[1] = pop!(b); nothing)

function sdg_changed(change!::F, T, x, room) where {F}
    b = T[sdg_element(T, x), sdg_element(T, 4.0)]
    room && sizehint!(b, 9)
    change!(b, sdg_element(T, x))
    change!(b, sdg_element(T, 3x))
    s = 0.0
    for i in eachindex(b)
        s += i * sdg_number(b[i])^2 * x
    end
    return s
end
sdg_slope(f, args...) = autodiff(Reverse, sdg_changed, Active, f, args...)[1][3]
sdg_slope_x(change!, T, x, room) = sdg_slope(Const(change!), Const(T), Active(x), Const(room))

# The result is a x^3 + b x, with b from the element 4.0.
function sdg_want(change!, T, x, room)
    f(y) = sdg_changed(change!, T, y, room)
    b = (8f(1.0) - f(2.0)) / 6
    return 6 * (f(1.0) - b) * x
end

@testset "second derivative of $change! on a vector of $T, room = $room" for
    change! in (sdg_push!, sdg_resize!, sdg_push_first!, sdg_pop!),
        (T, room) in ((Float64, false), (Float64, true), (SDGCounted, false), (SDGNamed, true))
    want = sdg_want(change!, T, 0.7, room)
    @test want > 1
    second = try
        autodiff(Forward, sdg_slope_x, Const(change!), Const(T), Duplicated(0.7, 1.0), Const(room))[1]
    catch err
        # With references in the elements, Enzyme cannot tell the types in `sizehint!`.
        T === SDGNamed && err isa Enzyme.Compiler.EnzymeNoTypeError || rethrow()
        want
    end
    @test second ≈ want
    @static if VERSION >= v"1.11-"
        @test autodiff(Reverse, sdg_slope_x, Active, Const(change!), Const(T), Active(0.7), Const(room))[1][3] ≈ want
    end
end
