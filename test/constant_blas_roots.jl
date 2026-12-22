using Enzyme, LinearAlgebra, Test

# Passing a reshaped view by reference keeps the vararg tuple on the
# stack. Julia 1.10 reloads the constant matrix from the same tuple and
# roots the matrix at the BLAS call that reads its data.
@noinline function product_into!(dest, factors...)
    a, b = factors
    if size(dest, 1) == size(a, 1) && size(dest, 2) == size(b, 2)
        return mul!(dest, a, b)
    end
    return a * b
end

function product_energy(dest, x, a)
    b = reshape(view(x, 1:(size(a, 2) * size(dest, 2))), size(a, 2), size(dest, 2))
    y = product_into!(dest, a, b)
    energy = 0.0
    @inbounds for k in eachindex(y)
        energy += y[k]^2
    end
    return energy
end

function product_gradient!(dest, ddest, x, dx, a)
    fill!(ddest, 0)
    fill!(dx, 0)
    return autodiff(
        ReverseWithPrimal, product_energy, Active,
        Duplicated(dest, ddest), Duplicated(x, dx), Const(a),
    )[2]
end

@testset "Constant matrix rooted by a BLAS call" begin
    for n in (6, 80)
        a = reshape(sin.(1:(5n)), n, 5)
        original = copy(a)
        x = cos.(1:20)
        dest = zeros(n, 4)
        ddest = zero(dest)
        dx = zero(x)
        for i in 1:4
            x[1] = i / 2
            expected = original * reshape(x, 5, 4)
            @test product_gradient!(dest, ddest, x, dx, a) ≈ sum(abs2, expected)
            @test dest ≈ expected
            @test dx ≈ vec(2 * original' * expected)
            @test a == original
        end
        bytes = @allocated product_gradient!(dest, ddest, x, dx, a)
        if VERSION < v"1.11-"
            @test bytes == 0
        else
            # Julia 1.12 and 1.13 can save small, fixed-size records.
            # Even one zero shadow would need the entire matrix payload.
            @test bytes < sizeof(a)
        end
    end
end

# A GC root can also be an actual argument. A write through that argument
# must still disqualify the field, as must a bundle with unknown semantics.
# `name` declares the routine, and `attrs` its function attributes.
function blas_root_use(input, output, bundle; name = "dgemm_64_", attrs = "")
    L = Enzyme.LLVM
    return L.Context() do ctx
        ptr = L.supports_typed_pointers(ctx) ? "double*" : "ptr"
        mod = parse(
            L.Module, """
            declare void @"$name"($ptr nocapture readonly, $ptr nocapture) $attrs
            define void @caller($ptr %a, $ptr %b) {
                call void @"$name"($ptr %$input, $ptr %$output) [ "$bundle"($ptr %a) ]
                ret void
            }
            """
        )
        try
            L.verify(mod)
            caller = mod.functions["caller"]
            call = first(first(caller.blocks).instructions)
            return Enzyme.Compiler.blas_read_arguments(call, first(caller.parameters))
        finally
            L.dispose(mod)
        end
    end
end

@testset "BLAS root bundles and ordinary arguments" begin
    @test blas_root_use("b", "b", "jl_roots")
    @test blas_root_use("a", "b", "jl_roots")
    @test !blas_root_use("b", "a", "jl_roots")
    @test !blas_root_use("a", "a", "jl_roots")
    @test !blas_root_use("b", "b", "unknown")
    @test !blas_root_use("a", "b", "unknown")
end

# Julia 1.12 and later declare a routine it resolves at run time under a name of the call
# site, and `enzyme_math` names the routine.
@testset "a BLAS routine under a name of its call site" begin
    name = "ejlstr\$dgemm_64_\$libblastrampoline.so.5"
    attrs = "\"enzyme_math\"=\"dgemm_64_\""
    @test blas_root_use("a", "b", "jl_roots"; name, attrs)
    @test !blas_root_use("b", "a", "jl_roots"; name, attrs)
    @test !blas_root_use("a", "b", "jl_roots"; name)
    @test !blas_root_use("a", "b", "jl_roots"; attrs = "\"enzyme_math\"=\"enzyme_custom\"")
end
