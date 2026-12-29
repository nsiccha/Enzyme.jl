using Enzyme, Test

# A C or C++ function can return a number and a pointer together, as `struct { double v; double *next; }`.
# If it is not inlined and its caller uses both, the pointer needs a shadow and the number an adjoint. The
# second was lost without an error, and from libEnzyme 26c3539c on Enzyme refused such a call (repair
# `returned_number_and_pointer`). Julia hands back such a pair in memory, so these are written in LLVM.

# Julia 1.10 and 1.11 name the type that a pointer points to, and pass a `Ptr` as an integer.
const TYPED_POINTERS = VERSION < v"1.12-"
const NUMBERS = TYPED_POINTERS ? "double*" : "ptr"
const ARGUMENT = TYPED_POINTERS ? "i64" : "ptr"
const AS_NUMBERS = TYPED_POINTERS ? "inttoptr i64 %x to double*" : "getelementptr double, ptr %x, i64 0"

# `take` returns the square of a number and a pointer to the number after it. `f` is x[1]^2 * x[2].
const TAKE_IR = """
define internal { double, $NUMBERS } @take($NUMBERS %p) noinline {
  %v = load double, $NUMBERS %p
  %square = fmul double %v, %v
  %next = getelementptr double, $NUMBERS %p, i64 1
  %a = insertvalue { double, $NUMBERS } undef, double %square, 0
  %b = insertvalue { double, $NUMBERS } %a, $NUMBERS %next, 1
  ret { double, $NUMBERS } %b
}
define double @f($ARGUMENT %x) {
  %p = $AS_NUMBERS
  %r = call { double, $NUMBERS } @take($NUMBERS %p)
  %square = extractvalue { double, $NUMBERS } %r, 0
  %next = extractvalue { double, $NUMBERS } %r, 1
  %w = load double, $NUMBERS %next
  %y = fmul double %square, %w
  ret double %y
}
"""

# `product` takes and returns such a pair, and calls itself. `f` is x[1] * x[2] * x[3] * x[4]: the pair
# that comes back holds the product of three numbers and a pointer to the fourth. LLVM merges its two
# returns, so the result of the recursive call is used as a whole.
const PRODUCT_IR = """
define internal { double, $NUMBERS } @product({ double, $NUMBERS } %h, i64 %n) noinline {
  %done = icmp eq i64 %n, 0
  br i1 %done, label %last, label %more
last:
  ret { double, $NUMBERS } %h
more:
  %v = extractvalue { double, $NUMBERS } %h, 0
  %p = extractvalue { double, $NUMBERS } %h, 1
  %w = load double, $NUMBERS %p
  %vw = fmul double %v, %w
  %next = getelementptr double, $NUMBERS %p, i64 1
  %a = insertvalue { double, $NUMBERS } undef, double %vw, 0
  %b = insertvalue { double, $NUMBERS } %a, $NUMBERS %next, 1
  %m = sub i64 %n, 1
  %r = call { double, $NUMBERS } @product({ double, $NUMBERS } %b, i64 %m)
  ret { double, $NUMBERS } %r
}
define double @f($ARGUMENT %x) {
  %p = $AS_NUMBERS
  %v = load double, $NUMBERS %p
  %next = getelementptr double, $NUMBERS %p, i64 1
  %a = insertvalue { double, $NUMBERS } undef, double %v, 0
  %b = insertvalue { double, $NUMBERS } %a, $NUMBERS %next, 1
  %r = call { double, $NUMBERS } @product({ double, $NUMBERS } %b, i64 2)
  %three = extractvalue { double, $NUMBERS } %r, 0
  %rest = extractvalue { double, $NUMBERS } %r, 1
  %w = load double, $NUMBERS %rest
  %y = fmul double %three, %w
  ret double %y
}
"""

@eval take(x) = GC.@preserve x Base.llvmcall(($TAKE_IR, "f"), Float64, Tuple{Ptr{Float64}}, pointer(x))
@eval product(x) = GC.@preserve x Base.llvmcall(($PRODUCT_IR, "f"), Float64, Tuple{Ptr{Float64}}, pointer(x))

# In a loop each call keeps what its reverse needs.
function summed(f::F, x, n) where {F}
    total = 0.0
    for i in 1:n
        total += i * f(x)
    end
    return total
end

function reverse_gradient(f::F, x, args...) where {F}
    dx = zero(x)
    autodiff(Reverse, f, Active, Duplicated(x, dx), map(Const, args)...)
    return dx
end

@testset "a number returned beside a pointer that the caller uses" begin
    x = [3.0, 5.0]
    @test take(x) == 45
    @test reverse_gradient(take, x) == [30.0, 9.0]
    @test reverse_gradient((x, n) -> summed(take, x, n), x, 3) == [180.0, 54.0]
end

@testset "a recursive function that takes and returns a number beside a pointer" begin
    x = [2.0, 3.0, 5.0, 7.0]
    @test product(x) == 210
    @test reverse_gradient(product, x) == [105.0, 70.0, 42.0, 30.0]
    @test reverse_gradient((x, n) -> summed(product, x, n), x, 3) == [630.0, 420.0, 252.0, 180.0]
end
