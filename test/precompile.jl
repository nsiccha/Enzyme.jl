using Enzyme, Test

# Enzyme keeps what it compiles in globals of its own, and a thunk is held as the address of
# the code the JIT emitted for it. Neither survives the process that produced it, so a
# package that differentiates while it precompiles could write an image that refers to a dead
# session (EnzymeAD/Enzyme.jl#1549). What follows pins down that it no longer does for the
# derivatives `autodiff` compiles; these cases are what precompilation support must not
# regress.
#
# Enzyme keeps the caches its own workload fills out of an image by emptying them before the
# image is written. The derivatives of combined reverse mode and forward mode are compiled
# at their first call, and the code that calls one holds no address of that session (see
# `Enzyme.Compiler.LazyThunk`). What it holds instead, where `retention_supported()`, is the
# derivative with every address replaced by a name, which a later session links (see
# `Enzyme.Compiler.retained_derivatives!`, and the testsets at the end of this file). A split-mode thunk (`autodiff_thunk` with `ReverseSplit...`) is still compiled
# while its caller is inferred, because its type carries the tape type; while an image is
# written, the code of that call fetches the thunks at run time instead of holding them (see
# `Enzyme.Compiler.image_split_thunks`). The one-hot seeds of forward-mode `gradient` and
# `jacobian` are built by code that names objects by their addresses, which is replaced by
# plain Julia while an image is written (see `Enzyme.onehot_tuple`). The inner derivative of
# a nested one is still compiled while the outer one is inferred, as a constant of the
# inferred code; from Julia 1.11 that code sits in Julia's own cache, which writes what is
# valid in every later world into the image, so while an image is written it is made valid
# only in the world it was inferred in. Julia 1.10 reports it as newly inferred too, and
# widens that bound, so there Enzyme's interpreter keeps its results from being reported.
const RELOCATABLE_THUNKS = Enzyme.Compiler.HAS_GPUCOMPILER_2 &&
    Enzyme.Compiler.GPUCompiler.supports_relocatable_ir()

# Write the packages into a directory of their own and put it first on the child's load
# path. The depot is the one this test runs under, so the packages precompile next to the
# Enzyme the parent is testing instead of rebuilding the world in a fresh depot.
function precompile_test_harness(f)
    load_path = mktempdir()
    try
        f(load_path)
    finally
        try
            rm(load_path; recursive = true, force = true)
        catch  # Windows may still hold the image files open
        end
    end
    return nothing
end

# Options under which Julia ignores the package images it has and compiles from source
# instead. The test process may well be running under them, `--check-bounds=yes` and coverage
# being what CI tests with, and `Base.julia_cmd` would pass them on to the children, where
# they would leave nothing here testing what it says it does.
function ignores_pkgimages(arg::AbstractString)
    return startswith(arg, "--check-bounds") || startswith(arg, "--code-coverage") ||
        startswith(arg, "--track-allocation") || startswith(arg, "--inline") ||
        startswith(arg, "--pkgimages")
end

function child_julia_cmd()
    exec = String[arg for arg in Base.julia_cmd().exec if !ignores_pkgimages(arg)]
    push!(exec, "--pkgimages=yes")
    return Cmd(exec)
end

# Each child reports first whether it does have package images, so that a child which never
# loaded one cannot quietly stand in for one that did.
const CHILD_PREAMBLE = """
print(Int(Base.JLOptions().use_pkgimages), " ", Int(Base.JLOptions().code_coverage), " ")
flush(stdout)
"""

# For a child that reads the code a `MethodInstance` was inferred to: that of the first
# `CodeInstance` in its cache that holds any, compressed into a `String` or as a `CodeInfo`, which
# Julia 1.13 keeps for some code it loads from an image. `nothing` where none holds code.
const INFERRED_CODE = """
function inferred_code(mi::Core.MethodInstance)
    isdefined(mi, :cache) || return nothing
    ci = mi.cache
    while true
        # Before Julia 1.12 the field is undefined where the JIT dropped the code.
        src = isdefined(ci, :inferred) ? ci.inferred : nothing
        src isa String && return Base._uncompressed_ir(ci, src)
        src isa Core.CodeInfo && return src
        isdefined(ci, :next) || return nothing
        ci = ci.next
    end
end
"""

function child_command(load_path, code, flags = ``)
    return addenv(
        `$(child_julia_cmd()) $flags --project=$(Base.active_project()) --startup-file=no -e $code`,
        "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"),
    )
end

# Run a child, and give back whether it exited cleanly along with the fields it printed. The
# preamble is flushed before anything else runs, so those two come back even from a child
# that dies partway.
function run_child(load_path, code, flags = ``)
    out = IOBuffer()
    err = IOBuffer()
    ok = success(
        pipeline(
            child_command(load_path, CHILD_PREAMBLE * code, flags);
            stdout = out, stderr = err,
        )
    )
    # Show why a child failed; its output is all there is to go by.
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    fields = split(String(take!(out)))
    @test length(fields) >= 2 && fields[1] == "1" && fields[2] == "0"
    return ok, fields[3:end]
end

const USES_AD = """
module EnzymePrecompileUsesAD
using Enzyme

scalar(x) = x * x * x
harmonic(x) = sin(x) / x

# Only differentiated once the package is loaded, never while it precompiles.
rev(x) = Enzyme.autodiff(Reverse, scalar, Active(x))[1][1]
fwd(x) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]
end
"""

const AD_WHILE_PRECOMPILING = """
module EnzymePrecompileAtBuild
using Enzyme

scalar(x) = x * x * x
harmonic(x) = sin(x) / x

rev(x) = Enzyme.autodiff(Reverse, scalar, Active(x))[1][1]
fwd(x) = Enzyme.autodiff(Forward, harmonic, Duplicated(x, 1.0))[1]

# Differentiate as the package precompiles, so the thunks are compiled in the process that
# writes the image and whatever refers to them is what the image carries.
const PRECOMPILED = (rev(2.0), fwd(2.0))
end
"""

const rev_at_3 = 3 * 3.0^2
const fwd_at_3 = (cos(3.0) * 3.0 - sin(3.0)) / 3.0^2

@testset "a package that differentiates only once it is loaded" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileUsesAD.jl"), USES_AD)
        code = """
        using Enzyme, EnzymePrecompileUsesAD
        print(EnzymePrecompileUsesAD.rev(3.0), " ", EnzymePrecompileUsesAD.fwd(3.0))
        """

        # The first child writes the image, the second loads it.
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            if ok
                rev3, fwd3 = fields
                @test parse(Float64, rev3) ≈ rev_at_3
                @test parse(Float64, fwd3) ≈ fwd_at_3
            end
        end
    end
end

@testset "a package that differentiates while it precompiles" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileAtBuild.jl"), AD_WHILE_PRECOMPILING)

        # Differentiating during precompilation itself works, and the values it computed are
        # in the image: the first child precompiles the package, the second only loads it.
        values_code = """
        using Enzyme, EnzymePrecompileAtBuild
        print(EnzymePrecompileAtBuild.PRECOMPILED[1], " ", EnzymePrecompileAtBuild.PRECOMPILED[2])
        """
        for _ in 1:2
            ok, fields = run_child(load_path, values_code)
            @test ok
            if ok
                rev2, fwd2 = fields
                @test parse(Float64, rev2) ≈ 3 * 2.0^2
                @test parse(Float64, fwd2) ≈ (cos(2.0) * 2.0 - sin(2.0)) / 2.0^2
            end
        end

        # Differentiating again from a loaded image works too. The derivatives were first
        # called while the package precompiled, so the code the image holds kept no address
        # of that process: it links them again here, or where that is not supported, compiles them.
        call_code = """
        using Enzyme, EnzymePrecompileAtBuild
        print(EnzymePrecompileAtBuild.rev(3.0), " ", EnzymePrecompileAtBuild.fwd(3.0))
        """
        ok, fields = run_child(load_path, call_code)
        @test ok
        if ok
            rev3, fwd3 = fields
            @test parse(Float64, rev3) ≈ rev_at_3
            @test parse(Float64, fwd3) ≈ fwd_at_3
        end
    end
end

const MODES_WHILE_PRECOMPILING = """
module EnzymePrecompileModes
using Enzyme

f(v) = sum(abs2, v) + sin(v[1])
g(v) = v .* v .+ sin(v[1])

# Combined reverse mode of a function of a vector, as `gradient` takes it.
rev_gradient(x) = Enzyme.gradient(Reverse, f, x)[1]

# Split mode, as `autodiff_thunk` hands it out.
function split_gradient(x)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(x)})
    dx = zero(x)
    tape, _, _ = fwd(Const(f), Duplicated(x, dx))
    rev(Const(f), Duplicated(x, dx), 1.0, tape)
    return dx
end

# Reverse mode of a function returning a vector, which `jacobian` takes in split mode.
rev_jacobian(x) = vec(Enzyme.jacobian(Reverse, g, x)[1])

# Forward mode seeded with one-hot vectors.
fwd_gradient(x) = Enzyme.gradient(Forward, f, x)[1]

# Forward over reverse: the inner derivative is compiled while the outer one is.
inner(x) = Enzyme.gradient(Reverse, f, x)[1]
hvp(x) = Enzyme.autodiff(Forward, inner, Duplicated(x, [1.0, 0.0, 0.0]))[1]

const X = [0.3, -0.2, 0.1]
const PRECOMPILED = (rev_gradient(X), split_gradient(X), rev_jacobian(X), fwd_gradient(X), hvp(X))
end
"""

const modes_x = [0.5, 0.25, -1.0]
const modes_gradient = [2 * modes_x[1] + cos(modes_x[1]), 2 * modes_x[2], 2 * modes_x[3]]
const modes_expected = (
    rev_gradient = modes_gradient,
    split_gradient = modes_gradient,
    # Column by column: the first input reaches every output through `sin(v[1])`.
    rev_jacobian = [
        modes_gradient[1], cos(modes_x[1]), cos(modes_x[1]),
        0.0, modes_gradient[2], 0.0,
        0.0, 0.0, modes_gradient[3],
    ],
    fwd_gradient = modes_gradient,
    hvp = [2 - sin(modes_x[1]), 0.0, 0.0],
)

@testset "a package that takes derivatives of every kind while it precompiles" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileModes.jl"), MODES_WHILE_PRECOMPILING)

        # The first child precompiles the package, the second only loads it.
        values_code = """
        using Enzyme, EnzymePrecompileModes
        print(join(reduce(vcat, EnzymePrecompileModes.PRECOMPILED), " "))
        """
        for _ in 1:2
            ok, fields = run_child(load_path, values_code)
            @test ok
            @test length(fields) == 21
        end

        # Each kind in a session of its own, so that one that crashes does not hide the rest.
        for (name, expected) in pairs(modes_expected)
            @testset "$name" begin
                call_code = """
                using Enzyme, EnzymePrecompileModes
                print(join(EnzymePrecompileModes.$name($modes_x), " "))
                """
                ok, fields = run_child(load_path, call_code)
                @test ok && length(fields) == length(expected) &&
                    all(isapprox(parse(Float64, s), e; atol = 1.0e-12) for (s, e) in zip(fields, expected))
            end
        end
    end
end

const PLAIN_AND_NESTED = """
module EnzymePrecompilePlainAndNested
using Enzyme

@noinline callee(x) = x^3
f(v) = sum(callee, v)
gradient_of(g, x) = Enzyme.gradient(Reverse, g, x)[1]
inner(x) = Enzyme.gradient(Reverse, f, x)[1]
hessian_vector(x, v) = Enzyme.autodiff(Forward, inner, Duplicated(x, v))[1]

const PRECOMPILED = (gradient_of(f, [1.0, 2.0, 3.0]), hessian_vector([1.0, 2.0, 3.0], [1.0, 0.0, 0.0]))
end
"""

@testset "a package that takes a plain and a nested derivative of one function" begin
    # The inner derivative of a nested one holds the address of what it calls. On Julia 1.10
    # the code of that call used to reach the image as the native code of `gradient`, for
    # every later session to jump to. Only the nested derivative goes through that code, so
    # the plain one is what crashed.
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompilePlainAndNested.jl"), PLAIN_AND_NESTED)
        code = """
        using Enzyme, EnzymePrecompilePlainAndNested
        const P = EnzymePrecompilePlainAndNested
        print(join(P.gradient_of(P.f, [0.5, 1.5, 2.5, 3.5]), " "))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test parse.(Float64, fields) ≈ 3 .* [0.5, 1.5, 2.5, 3.5] .^ 2
    end
end

@testset "Enzyme's image holds the passes that act on branches" begin
    # The first derivative of a function with branches or selects runs passes that the
    # workload's `x^2` never reaches, such as `simplify_conditioned_selects!`. The workload
    # also differentiates `cos` so that Enzyme's image holds their code, and their helpers
    # are compiled once for every LLVM value type, so that code is all a later function
    # needs. Without both, the first Reverse gradient of a function calling `cos` or `log`
    # took 8-11 s on Julia 1.10, against about 2 s with registered Enzyme.
    precompile_test_harness() do load_path
        code = """
        using Enzyme
        function precompiled_specializations(f)
            world = Base.get_world_counter()
            n = 0
            for m in methods(f), mi in Base.specializations(m)
                mi isa Core.MethodInstance && isdefined(mi, :cache) || continue
                ci = mi.cache
                while true
                    if ci.min_world <= world <= ci.max_world && ci.invoke != C_NULL
                        n += 1
                        break
                    end
                    isdefined(ci, :next) || break
                    ci = ci.next
                end
            end
            return n
        end
        specializations(f) = sum(m -> Base.count(mi -> mi isa Core.MethodInstance, Base.specializations(m)), methods(f))
        f = Enzyme.Compiler.specialize_conditioned_select!
        native = precompiled_specializations(f)
        before = specializations(f)
        branchy(x) = x > 1.0 ? log(x) : exp(-x)
        grad = Enzyme.autodiff(Reverse, branchy, Active(2.0))[1][1]
        print(native, " ", before, " ", specializations(f), " ", grad)
        """
        ok, fields = run_child(load_path, code)
        @test ok
        if ok
            native, before, after, grad = fields
            @test parse(Int, native) > 0
            # Nothing of it was compiled again for this function.
            @test parse(Int, after) == parse(Int, before)
            @test parse(Float64, grad) ≈ 0.5
        end
    end
end

@testset "The first derivative does not compile Julia's inference again" begin
    # Whether an error message can be left to Julia depends on what Julia infers for the callee.
    # Asked for in the world of the session, that compiled Julia's own inference again, whose
    # code Enzyme's methods invalidate: 5 s in each session on Julia 1.12 and 1.13.
    precompile_test_harness() do load_path
        trace = joinpath(load_path, "trace.jl")
        code = """
        using Enzyme
        @noinline refuse(x) = throw(ArgumentError("refused \$x of \$(typeof(x))"))
        f(x) = (length(x) == 3 || refuse(x); x[1]^2)
        dx = zeros(3)
        Enzyme.autodiff(Reverse, f, Active, Duplicated([2.0, 1.0, 1.0], dx))
        print(dx[1])
        """
        ok, fields = run_child(load_path, code, `--trace-compile=$trace`)
        @test ok
        ok && @test parse(Float64, only(fields)) == 4.0
        compiled = readlines(trace)
        @test !isempty(compiled)
        @test filter(line -> occursin("typeinf_local", line) && occursin("NativeInterpreter", line), compiled) == []
    end
end

if VERSION < v"1.11-"
    @testset "The first checked Reverse call has the compiler for primal inference" begin
        precompile_test_harness() do load_path
            trace = joinpath(load_path, "trace.jl")
            code = """
            using Enzyme
            f(x) = sum(abs2, x) + x[1]
            checked(x, dx) = autodiff(Reverse, f, Active, Duplicated(x, dx))
            x = [2.0, 3.0]
            dx = zero(x)
            rt = only(Base.return_types(checked, Tuple{typeof(x), typeof(dx)}))
            @assert typeof(checked(x, dx)) === rt
            print(join(dx, " "))
            """
            ok, fields = run_child(load_path, code, `--trace-compile=$trace`)
            @test ok
            ok && @test parse.(Float64, fields) == [5.0, 6.0]
            compiled = readlines(trace)
            @test !isempty(compiled)
            for name in ("abstract_call", "abstract_apply", "abstract_call_method_with_const_args")
                @test filter(contains("typeof(Core.Compiler.$name), Enzyme.Compiler.Interpreter.EnzymeInterpreter"), compiled) == []
            end
        end
    end
end

# The activity of a type is compiled into a package image as a constant. Its edges are to
# the hook calls it was built from, here `eltype` of a pointer type that has no method for
# it while the package precompiles. Julia verifies them against the loaded methods when
# the image loads, so a package loaded first that adds the method is seen.
const ACTIVITY_TYPES = """
module EnzymePrecompileActivityTypes
primitive type DevPtr 64 end
end
"""

const ACTIVITY_AT_BUILD = """
module EnzymePrecompileActivity
using Enzyme, EnzymePrecompileActivityTypes
using EnzymePrecompileActivityTypes: DevPtr

Enzyme.Compiler.is_mutable_array(::Type{DevPtr}) = true
ptr_is_const() = Enzyme.Compiler.guaranteed_const(DevPtr)

# Compiled as the package precompiles, so the image carries the code.
const AT_BUILD = ptr_is_const()
end
"""

const ACTIVITY_ELTYPE = """
module EnzymePrecompileActivityEltype
using EnzymePrecompileActivityTypes: DevPtr
Base.eltype(::Type{DevPtr}) = Nothing
end
"""

@testset "activity compiled into a package image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileActivityTypes.jl"), ACTIVITY_TYPES)
        write(joinpath(load_path, "EnzymePrecompileActivity.jl"), ACTIVITY_AT_BUILD)
        write(joinpath(load_path, "EnzymePrecompileActivityEltype.jl"), ACTIVITY_ELTYPE)

        # Without the `eltype` method the elements are `Any`: the first child writes the
        # image, the second loads it.
        code = """
        using Enzyme, EnzymePrecompileActivity
        print(EnzymePrecompileActivity.AT_BUILD, " ", EnzymePrecompileActivity.ptr_is_const())
        """
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            ok && @test fields == ["false", "false"]
        end

        # With the method loaded first, the code in the image no longer holds.
        code = """
        using Enzyme, EnzymePrecompileActivityEltype, EnzymePrecompileActivity
        print(EnzymePrecompileActivity.AT_BUILD, " ", EnzymePrecompileActivity.ptr_is_const())
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields == ["false", "true"]
    end
end

# A hook method may forward to the hook of another type, and the result then depends on the
# call it forwards to as well. Julia verifies an edge on a method instance as a dispatch
# only, which a method for the inner type does not change, so the edge has to be the
# inferred code of the hook call.
const FORWARDING_TYPES = """
module EnzymePrecompileForwardingTypes
struct Inner end
# The parameter is not a field: only the hook reaches `Inner`.
struct Wrap{T}
    x::Float64
end
end
"""

const FORWARDING_AT_BUILD = """
module EnzymePrecompileForwarding
using Enzyme, EnzymePrecompileForwardingTypes
using EnzymePrecompileForwardingTypes: Inner, Wrap

Enzyme.EnzymeRules.inactive_type(::Type{Wrap{T}}) where {T} = Enzyme.EnzymeRules.inactive_type(T)
wrap_is_const() = Enzyme.Compiler.guaranteed_const(Wrap{Inner})

# Compiled as the package precompiles, so the image carries the code.
const AT_BUILD = wrap_is_const()
end
"""

const FORWARDING_INNER = """
module EnzymePrecompileForwardingInner
using Enzyme
using EnzymePrecompileForwardingTypes: Inner
Enzyme.EnzymeRules.inactive_type(::Type{Inner}) = true
end
"""

@testset "a forwarding hook compiled into a package image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileForwardingTypes.jl"), FORWARDING_TYPES)
        write(joinpath(load_path, "EnzymePrecompileForwarding.jl"), FORWARDING_AT_BUILD)
        write(joinpath(load_path, "EnzymePrecompileForwardingInner.jl"), FORWARDING_INNER)

        code = """
        using Enzyme, EnzymePrecompileForwarding
        print(EnzymePrecompileForwarding.AT_BUILD, " ", EnzymePrecompileForwarding.wrap_is_const())
        """
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            ok && @test fields == ["false", "false"]
        end

        # With the method for the inner type loaded first, the code in the image no longer
        # holds.
        code = """
        using Enzyme, EnzymePrecompileForwardingInner, EnzymePrecompileForwarding
        print(EnzymePrecompileForwarding.AT_BUILD, " ", EnzymePrecompileForwarding.wrap_is_const())
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields == ["false", "true"]
    end
end

@testset "Enzyme's own precompilation" begin
    precompile_test_harness() do load_path
        # Enzyme differentiates in its `@compile_workload`, and the caches that fills are
        # globals of Enzyme's, so whatever is left in them is serialized into Enzyme's image
        # along with the addresses that session's JIT handed out. `clear_caches!` at the end
        # of the workload is what keeps them out of it.
        code = """
        using Enzyme
        C = Enzyme.Compiler
        sizes = (length(C.cache), length(C.autodiff_cache), length(Enzyme.tape_cache),
                 length(C.aot_module_values), length(C.RuleAnswerCache),
                 length(C.Interpreter.SigCache), length(C.ActivityCache),
                 length(C.JIT.hnd_string_map), length(C.JIT.hnd_int_map))
        # Julia 1.10 has no cache for the code of a kernel, so Enzyme keeps some of its own.
        kernels = sum(n -> isdefined(C, n) ? length(getfield(C, n)) : 0, (:KERNEL_CACHES, :KernelRuleCaches))
        print(sum(sizes) + kernels, " ", Enzyme.autodiff(Reverse, x -> x * x, Active(4.0))[1][1])
        """
        ok, fields = run_child(load_path, code)
        @test ok
        if ok
            cached, grad = fields
            # Nothing the session that built the image compiled or looked up is left.
            @test parse(Int, cached) == 0
            # And a session that starts from nothing differentiates.
            @test parse(Float64, grad) ≈ 8.0
        end

        # An emptied cache is not the whole of it. The workload differentiates a function
        # that stays in Enzyme, and Enzyme's own image holds the code of that call just as a
        # package image does. The derivative was first called while Enzyme precompiled, so
        # that code kept no address of that session, and asking for it again compiles it.
        workload_code = """
        using Enzyme
        mods = [getfield(Enzyme, n) for n in names(Enzyme; all = true) if
                startswith(string(n), "#") && isdefined(Enzyme, n) &&
                getfield(Enzyme, n) isa Module]
        fns = [m.f for m in mods if isdefined(m, :f)]
        if isempty(fns)
            print("none")   # the workload stopped leaving a function behind
        else
            print(Enzyme.autodiff(Reverse, first(fns), Active(2.0))[1][1])
        end
        """
        ok, fields = run_child(load_path, workload_code)
        if ok && fields == ["none"]
            @test_skip ok
        elseif RELOCATABLE_THUNKS
            @test ok
            @test parse(Float64, only(fields)) ≈ 2 * 2.0
        else
            @test ok
        end

        # Custom `EnzymeRules` handlers sit behind `RuleTrampolines` (`infer = false`) and
        # `invoke_callback`, and `_codeinst_impl` sits behind `_invoke_current_world`. They
        # must already be compiled in Enzyme's package image on load, and
        # `enzyme_custom_common_rev` must not re-specialize per concrete `LLVM.Value` tape
        # subtype.
        custom_rules_code = """
        using Enzyme
        const LLVM = Enzyme.LLVM
        const C = Enzyme.Compiler

        function has_valid_code(f, types)
            m = which(f, types)
            sig = Tuple{Core.Typeof(f), types...}
            for s in Base.specializations(m)
                s === nothing && continue
                if s.specTypes == sig
                    isdefined(s, :cache) || return false
                    code = s.cache
                    while code.max_world != typemax(UInt)
                        isdefined(code, :next) || return false
                        code = code.next
                    end
                    return true
                end
            end
            return false
        end

        ptr_val = Ptr{LLVM.API.LLVMValueRef}
        entries = (
            (C.enzyme_custom_fwd, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val)),
            (C.enzyme_custom_augfwd, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val, ptr_val)),
            (C.enzyme_custom_rev, (LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, Union{Nothing, LLVM.Value})),
            (C.enzyme_custom_diffuse, (LLVM.CallInst, C.GradientUtils, LLVM.Value, Bool, Enzyme.API.CDerivativeMode)),
            (C.enzyme_custom_common_rev, (Bool, LLVM.IRBuilder, LLVM.CallInst, C.GradientUtils, ptr_val, ptr_val, Union{Nothing, LLVM.Value})),
            (C._codeinst_impl, (Core.MethodInstance, UInt)),
            (Enzyme.typetree, (Type, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (Enzyme.typetree_inner, (Type, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (Enzyme.typetree_inner, (Type{<:Union{Ptr, Core.LLVMPtr}}, LLVM.Context, String, Enzyme.TypeTreeTable)),
            (
                @static if VERSION < v"1.11-"
                    ((Enzyme.typetree_inner, (Type{<:Array}, LLVM.Context, String, Enzyme.TypeTreeTable)),)
                else
                    (
                        (Enzyme.typetree_inner, (Type{<:GenericMemory}, LLVM.Context, String, Enzyme.TypeTreeTable)),
                        (Enzyme.typetree_inner, (Type{<:GenericMemoryRef}, LLVM.Context, String, Enzyme.TypeTreeTable)),
                    )
                end
            )...,
            (C.Interpreter.codeinst_entry, (Core.CodeInstance,)),
            (
                C.julia_error,
                (Cstring, LLVM.API.LLVMValueRef, Enzyme.API.ErrorType, Ptr{Cvoid}, LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef),
            ),
            (
                C.julia_error,
                (String, LLVM.API.LLVMValueRef, Enzyme.API.ErrorType, Ptr{Cvoid}, LLVM.API.LLVMValueRef, LLVM.API.LLVMBuilderRef, Union{Enzyme.EnzymeContext, Nothing}),
            ),
        )
        all_precompiled = all(e -> has_valid_code(e[1], e[2]), entries)

        m_common = only(methods(C.enzyme_custom_common_rev))
        n_common_before = count(!isnothing, Base.specializations(m_common))

        struct _PrecompRuleOp end
        (::_PrecompRuleOp)(x::Vector{Float64}) = sum(x)
        function Enzyme.EnzymeRules.augmented_primal(
                config::Enzyme.EnzymeRules.RevConfigWidth{1},
                ::Const{_PrecompRuleOp},
                ::Type{RT},
                x::Enzyme.Annotation{Vector{Float64}},
            ) where {RT <: Active}
            primal = Enzyme.EnzymeRules.needs_primal(config) ? sum(x.val) : nothing
            return Enzyme.EnzymeRules.AugmentedReturn(primal, nothing, length(x.val))
        end
        function Enzyme.EnzymeRules.reverse(
                config::Enzyme.EnzymeRules.RevConfigWidth{1},
                ::Const{_PrecompRuleOp},
                dret::Active,
                tape::Int,
                x::Enzyme.Annotation{Vector{Float64}},
            )
            !(x isa Const) && (x.dval .+= dret.val)
            return (nothing,)
        end
        _call_precomp_rule(x, op) = op(x)
        g = Enzyme.gradient(Enzyme.ReverseWithPrimal, _call_precomp_rule, [1.0, 2.0], Const(_PrecompRuleOp()))

        n_common_after = count(!isnothing, Base.specializations(m_common))

        _nospec_probe(@nospecialize(T::Type), x::Float64) = (T, x)
        w = Base.get_world_counter()
        mi_probe = first(Base.method_instances(_nospec_probe, (Type{Float64}, Float64), w))
        ci_probe = C._codeinst_impl(mi_probe, w)
        ci_ok = ci_probe isa Core.CodeInstance && C.codeinst_mi(ci_probe) === mi_probe

        print(all_precompiled, " ", n_common_before == n_common_after, " ", g.val, " ", ci_ok)
        """
        ok, fields = run_child(load_path, custom_rules_code)
        @test ok
        if ok
            @test fields[1] == "true"
            @test fields[2] == "true"
            @test parse(Float64, fields[3]) ≈ 3.0
            @test fields[4] == "true"
        end
    end
end

# How many specializations of three functions every derivative is compiled through hold native
# code that is valid in the current world, read before anything is differentiated. On Julia
# 1.10 and 1.12 alike, loading StaticArrays left none of these three with any, and the
# extension's image gives each back what Enzyme's own image has, in either load order. Not
# every compiler function is restored that completely (`thunk_generator` is not, on 1.12).
#
# `specialize_conditioned_select!` is reached only by a function with branches, so it is here
# for the part of the workload that has them. On Julia 1.10 loading StaticArrays discards it
# too, and an extension differentiating only `x^2` left it with none in either load order. On
# Julia 1.12 StaticArrays leaves it alone, so there this count cannot tell the two apart.
#
# A method with keyword arguments only forwards to a hidden method that holds its body. The
# body is what a session would have to compile again, and an image can hold its code without
# holding any for the forwarding method, as Julia 1.12 and 1.13 do for `lower_convention`.
const PRECOMPILED_SPECIALIZATIONS = """
body_method(m) = isempty(Base.kwarg_decl(m)) ? m : only(methods(Base.bodyfunction(m)))
function precompiled_specializations(f, wanted = Returns(true))
    world = Base.get_world_counter()
    n = 0
    for m in methods(f), mi in Base.specializations(body_method(m))
        mi isa Core.MethodInstance && isdefined(mi, :cache) && wanted(mi) || continue
        ci = mi.cache
        while true
            if ci.min_world <= world <= ci.max_world && ci.invoke != C_NULL
                n += 1
                break
            end
            isdefined(ci, :next) || break
            ci = ci.next
        end
    end
    return n
end
"""

const PRECOMPILED_COMPILER = PRECOMPILED_SPECIALIZATIONS * """
    C = Enzyme.Compiler
    for f in (C.handle_compiled, C.lower_convention, C.check_ir!, C.specialize_conditioned_select!)
        print(precompiled_specializations(f), " ")
    end
    print(Enzyme.autodiff(Reverse, x -> x * x, Active(4.0))[1][1])
    """

@testset "StaticArrays leaves Enzyme's compiler precompiled" begin
    # StaticArrays' `Base.cconvert(::Type{Ptr{T}}, ...)` methods match the `cconvert` calls
    # Enzyme's compiler makes with an argument inferred as `Any`, so loading it discards the
    # native code Enzyme's image holds for that compiler, in either load order, and the first
    # derivative compiled it all again. `EnzymeStaticArraysExt` runs `@compiler_workload`, as
    # Enzyme's own image does, so that its image holds the compiler as it stands with both
    # packages loaded.
    # Enzyme alone is the control: what its image holds is what the other two must keep.
    precompile_test_harness() do load_path
        for packages in ("Enzyme", "StaticArrays, Enzyme", "Enzyme, StaticArrays")
            ok, fields = run_child(load_path, "using $packages\n" * PRECOMPILED_COMPILER)
            @test ok
            if ok
                @test length(fields) == 5
                @test all(n -> parse(Int, n) > 0, fields[1:4])
                @test parse(Float64, fields[5]) ≈ 8.0
            end
        end
    end
end

@testset "loading Enzyme leaves GPUCompiler precompiled" begin
    # The methods with which Enzyme compiles a derivative in a kernel apply to jobs and to an
    # interpreter of GPUCompiler. They discard the native code that GPUCompiler's image holds to
    # compile any kernel, also one without a derivative. Enzyme's workload compiles a kernel, so
    # that its own image holds this code again.
    precompile_test_harness() do load_path
        code = PRECOMPILED_SPECIALIZATIONS * """
            using Enzyme
            const G = Enzyme.GPUCompiler
            infers_kernels(mi) = Base.unwrap_unionall(mi.specTypes).parameters[2] <: G.GPUInterpreter
            print(precompiled_specializations(G.irgen), " ", precompiled_specializations(G.emit_llvm), " ",
                  precompiled_specializations(Core.Compiler.typeinf, infers_kernels))
            """
        ok, fields = run_child(load_path, code)
        @test ok
        if ok
            @test length(fields) == 3
            @test all(n -> parse(Int, n) > 0, fields)
        end
    end
end

@testset "Enzyme's image holds the handlers of rules and growing vectors" begin
    # `precompile_handlers` names the handlers of calls with a rule and of arrays that grow or
    # are copied, which no derivative in Enzyme's own image can reach. They do not specialize
    # on the kind of LLVM value they are given, so one signature each serves every function.
    precompile_test_harness() do load_path
        code = PRECOMPILED_SPECIALIZATIONS * """
            using Enzyme
            const C = Enzyme.Compiler
            handlers = (C.enzyme_custom_common_rev, C.enzyme_custom_augfwd, C.jl_array_grow_end_augfwd, C.jl_array_grow_end_rev, C.arraycopy_common, C.sink_adjoint_initializers!)
            specializations(f) = sum(m -> Base.count(mi -> mi isa Core.MethodInstance, Base.specializations(m)), methods(f))
            native = map(precompiled_specializations, handlers)
            before = map(specializations, handlers)
            function grown(x, scale)
                y = Float64[]
                for v in x
                    push!(y, hypot(v, scale))
                end
                return sum(abs2, y)
            end
            x = [1.0, 2.0]
            dx = zero(x)
            Enzyme.autodiff(Reverse, grown, Active, Duplicated(x, dx), Const(3.0))
            print(minimum(native), " ", sum(map(specializations, handlers)) - sum(before), " ", join(dx, " "))
            """
        ok, fields = run_child(load_path, code)
        @test ok
        if ok
            @test parse(Int, fields[1]) > 0
            # Nothing of them was compiled again for this function.
            @test parse(Int, fields[2]) == 0
            @test parse.(Float64, fields[3:4]) ≈ [2.0, 4.0]
        end
    end
end

const FIELDS_TYPE = "struct FieldsLike{T, N} <: AbstractArray{T, N} end"
const ARRAY_CONVERSION = "Base.convert(::Type{Array{T, N}}, ::FieldsLike{T, N}) where {T, N} = Array{T, N}(undef, ntuple(Returns(0), Val(N)))"

# Methods like those DataStructures, CategoricalArrays, CommonWorldInvalidations and
# VectorizationBase add to Base: each matches a call that Enzyme's compiler once made, or
# GPUCompiler's makes, with an argument it could not infer. Loading such a package then
# discarded the compiler's native code, in either load order, and the first derivative compiled
# it again. StaticArrays' extension of Enzyme runs the compiler workload once more, but a package
# loaded later can discard that copy, so Enzyme's own must not depend on StaticArrays' methods.
# GPUCompiler's own methods may be discarded: Enzyme calls those dynamically
# (`emit_unresolved_llvm`, `instruction_backtrace`), so that its methods, which are what counts
# here, stay.
const GENERIC_METHODS = """
module EnzymeGenericMethods
# As DataStructures: a sorted set, a dictionary that merges with anything, and tokens compared as tuples.
struct SortedLike{T} <: AbstractSet{T} end
Base.IteratorSize(::Type{T} where {T <: SortedLike}) = Base.HasLength()
struct DictLike end
Base.merge(d::DictLike, others...) = d
struct SwissLike{K, V} <: AbstractDict{K, V} end
Base.iterate(::Union{Base.KeySet{<:Any, <:SwissLike}, Base.ValueIterator{<:SwissLike}}, state = 1) = nothing
struct Token end
Base.:(==)(::Tuple{DictLike, Token}, ::Tuple{DictLike, Token}) = true
# As CategoricalArrays: a value equal to strings and characters, and arrays of it.
struct ValueLike{T} end
const Plain = Union{AbstractString, AbstractChar, Number}
Base.isequal(::ValueLike, ::Plain) = false
Base.isequal(::Plain, ::ValueLike) = false
Base.convert(::Type{T}, ::ValueLike) where {T <: Plain} = one(T)
struct ArrayLike{T, N} <: AbstractArray{T, N} end
Base.insert!(a::ArrayLike{<:Any, 1}, ::Integer, ::Any) = a
Base.similar(::Vector, ::Type{ValueLike{T}}, dims::NTuple{N, Int} = (0,)) where {T, N} = ArrayLike{ValueLike{T}, N}()
Base.similar(::Type{T}, dims::Dims{N}) where {N, U, T <: Array{ValueLike{U}}} = ArrayLike{eltype(T), N}()
# As CommonWorldInvalidations: numbers whose comparisons do not return a `Bool`.
struct NumberLike <: Real end
Base.:(!)(::NumberLike) = NumberLike()
for op in (:(==), :(!=), :(<), :(<=), :(>), :(>=), :(&), :(|))
    @eval Base.\$op(::NumberLike, ::NumberLike) = NumberLike()
end
Base.:(==)(::Nothing, ::NumberLike) = NumberLike()
Base.convert(::Type{T}, ::NumberLike) where {T <: Real} = one(T)
# As VectorizationBase: vectors of numbers that are numbers themselves.
abstract type VectorLike{W, T <: Real} <: Real end
Base.lcm(a::VectorLike, ::Real) = a
Base.lcm(::Real, b::VectorLike) = b
const Machine = Union{Bool, Int64, UInt64, Float64}
for op in (:(==), :(!=), :(<), :(<=), :(>), :(>=))
    @eval Base.\$op(a::VectorLike, ::Machine) = a
    @eval Base.\$op(::Machine, b::VectorLike) = b
end
struct IndexLike end
Base.:(+)(a, ::IndexLike) = a
Base.in(i::IndexLike, ::AbstractUnitRange) = i
# As Static, which VectorizationBase loads: an integer known by its type, and the ranges of it.
struct StaticLike <: Integer end
Base.:(:)(::Integer, b::StaticLike) = b
Base.:(:)(a::StaticLike, ::Integer) = a
# As StaticArrays: arrays that a C function can be given, and that convert to an `Array`.
$FIELDS_TYPE
Base.cconvert(::Type{<:Ptr}, a::FieldsLike) = a
$ARRAY_CONVERSION
Base.any(f::Function, ::FieldsLike; dims = :) = false
Base.all(f::Function, ::FieldsLike; dims = :) = true
# As a package with functions of its own that it compares by value.
struct FunctionLike <: Function end
Base.hash(::FunctionLike, h::UInt) = h
end
"""

const COMPILER_AFTER_LOADING = PRECOMPILED_SPECIALIZATIONS * """
    C = Enzyme.Compiler
    for f in (
        C.enzyme!, C.compile_unhooked_impl, C.check_ir!, C.thunk_generator, C.handle_compiled,
        C.shared_tape_reader, C.callee_storage_use,
    )
        print(precompiled_specializations(f), " ")
    end
    ours(mi) = mi.def isa Method && Base.moduleroot(mi.def.module) === Enzyme
    refused = Set(invalidations[i - 1] for i in 2:length(invalidations) if invalidations[i] == "verify_methods" && ours(invalidations[i - 1]))
    print(length(refused), " ", precompiled_specializations(Enzyme.LLVM.property_error))
    """

# Julia 1.10 can restore two invocations of setindex! with the same invoke signature
# onto one specialization (jl_collect_edges in staticdata_utils.c). Then push! on an
# IdSet of Any, which stores only nothing, depends on a dictionary that stores arrays.
# Check for that impossible dependency in a fresh process with just the conversion.
# Losing push! loses the code that computes the element types of keyword arguments.
function array_conversion_invalidates_idset()
    return mktempdir() do load_path
        code = """
        using Enzyme
        $FIELDS_TYPE
        invalidations = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
        $ARRAY_CONVERSION
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
        sig = Tuple{typeof(push!), Base.IdSet{Any}, Any}
        print(Int(any(x -> x isa Core.MethodInstance && x.specTypes === sig, invalidations)))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        return only(fields) == "1"
    end
end

function test_generic_methods(methods, lost_idset)
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeGenericMethods.jl"), methods)
        for packages in ("EnzymeGenericMethods, Enzyme", "Enzyme, EnzymeGenericMethods")
            load = """
            invalidations = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            using $packages
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            """
            ok, fields = run_child(load_path, load * COMPILER_AFTER_LOADING)
            @test ok
            @test length(fields) == 9
            lost_code = refused_code = false
            if lost_idset
                # Require the conversion alone to account for every lost specialization
                # and the full count of refused functions. It can affect just one order.
                precompile_test_harness() do control
                    source = "module EnzymeGenericMethods\n$FIELDS_TYPE\n$ARRAY_CONVERSION\nend\n"
                    write(joinpath(control, "EnzymeGenericMethods.jl"), source)
                    ok_control, alone = run_child(control, load * COMPILER_AFTER_LOADING)
                    @test ok_control
                    @test fields == alone
                    lost_code = "0" in alone[1:(end - 2)]
                    refused_code = startswith(packages, "EnzymeGenericMethods") && parse(Int, alone[end - 1]) > 0
                end
            end
            # On Julia 1.12, LLVM.jl up to 10.14 writes its error for an unknown property with calls
            # that these methods match. Most functions of the compiler read a property of an LLVM
            # value, so Julia discards them with that code, whatever Enzyme does.
            llvm_kept = parse(Int, fields[end]) > 0
            llvm_kept || @test v"1.12" <= VERSION < v"1.13-"
            @test all(n -> parse(Int, n) > 0, fields[1:(end - 2)]) broken = !llvm_kept || lost_code
            # On later versions Julia's own inference is discarded, and the methods with which
            # Enzyme's interpreter extends it.
            if VERSION < v"1.11"
                @test parse(Int, fields[end - 1]) == 0 broken = refused_code
            end
        end
    end
end

@testset "packages with generic methods leave Enzyme's compiler precompiled" begin
    lost_idset = VERSION < v"1.11" && array_conversion_invalidates_idset()
    test_generic_methods(GENERIC_METHODS, lost_idset)
    if lost_idset
        # Still require every other method to leave the compiler intact, in both orders.
        test_generic_methods(replace(GENERIC_METHODS, ARRAY_CONVERSION => ""), false)
    end
end

# One method each of functions of Base for a type of the package's own, as packages have that are
# often loaded together. Each matches a call with an argument that Enzyme's compiler, or
# GPUCompiler's, knew too little about, and loading such a package before Enzyme then discarded
# the native code that depended on it. In the other order the compiler keeps running in the
# world it was loaded in, but its code should not depend on these methods either.
const OWN_METHODS = """
module EnzymeOwnMethods
# As BayesianRegressionModels: a callable type that names itself.
struct NamedLike <: Function end
Base.nameof(::NamedLike) = :named
# As ChunkSplitters: chunks of an array that are numbered in their own way.
struct ChunksLike end
Base.enumerate(::ChunksLike) = ()
# As DataStructures: a dictionary whose keys and values are iterated from any state.
struct TableLike{K, V} <: AbstractDict{K, V} end
Base.iterate(::Union{Base.KeySet{<:Any, <:TableLike}, Base.ValueIterator{<:TableLike}}, ::Any) = nothing
# As FillArrays: an array of one value, combined with the value in a reference.
struct FillLike{T, N} <: AbstractArray{T, N} end
Base.Broadcast.broadcasted(::Base.Broadcast.DefaultArrayStyle{N}, op, ::Ref, a::FillLike{T, N}) where {T, N} = a
end
"""

@testset "packages with a method for a type of their own leave Enzyme's compiler precompiled" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeOwnMethods.jl"), OWN_METHODS)
        for packages in ("EnzymeOwnMethods, Enzyme", "Enzyme, EnzymeOwnMethods")
            code = """
            using $packages
            C = Enzyme.Compiler
            compiler = (
                C.enzyme!, C.compile_unhooked_impl, C.create_abi_wrapper, C.lookup_accesses, C.plan_const_args,
                C.readonly_checked_params, C.DisjointCheck.inline_read_layout, C.DisjointCheck.inline_read_mask,
            )
            print(join(map(precompiled_specializations, compiler), " "))
            """
            ok, fields = run_child(load_path, PRECOMPILED_SPECIALIZATIONS * code)
            @test ok
            @test length(fields) == 8
            @test all(n -> parse(Int, n) > 0, fields)
        end
    end
end

# A package that differentiates while it precompiles. Its image holds what Enzyme's compiler
# needs for functions like `weighted` and Enzyme's own image does not: methods of Base for sets
# and dictionaries of LLVM values, for the most part.
const LATER_IMAGE = """
module EnzymeLaterImage
using Enzyme

struct Terms
    a::Vector{Float64}
    b::Vector{Float64}
    shift::Float64
end

@noinline cell(x, y) = x > y ? sin(x) * y : x - y^2

function weighted(x::Vector{Float64}, t::Terms)
    out = Float64[]
    s = 0.0
    for i in eachindex(x)
        push!(out, cell(x[i], t.a[i]) + t.shift)
        s += out[end] * t.b[i]
    end
    y = similar(x)
    y .= x .* out .+ exp.(x)
    return s + sum(abs2, y) + maximum(out)
end

function combined(f, x, t)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx), Const(t))
    return dx
end

function split_mode(f, x, t)
    dx = zero(x)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, Duplicated{typeof(x)}, Const{typeof(t)})
    tape = first(fwd(Const(f), Duplicated(x, dx), Const(t)))
    rev(Const(f), Duplicated(x, dx), Const(t), 1.0, tape)
    return dx
end

# A package may keep its derivatives out of its image, which still holds the compiler's functions.
Enzyme.Compiler.RetainDerivatives[] = KEPT
Enzyme.PrecompileTools.@setup_workload begin
    t = Terms([1.0, 2.0, 0.5], [0.3, 0.2, 0.1], 0.7)
    Enzyme.PrecompileTools.@compile_workload begin
        combined(weighted, [0.1, 2.5, 0.7], t)
        split_mode(weighted, [0.1, 2.5, 0.7], t)
    end
end
end
"""

# A function of the session that is compiled through the same functions as `weighted`.
const AFTER_LATER_IMAGE = """
# The entries for Julia's own code in the cache of a specialization, and whether one of them is
# native code for the newest world.
function julia_code(mi)
    world = Base.get_world_counter()
    entries, native = 0, false
    isdefined(mi, :cache) || return entries, native
    ci = mi.cache
    while true
        if !hasfield(Core.CodeInstance, :owner) || ci.owner === nothing
            entries += 1
            native |= ci.min_world <= world <= ci.max_world && ci.invoke != C_NULL
        end
        isdefined(ci, :next) || return entries, native
        ci = ci.next
    end
end
# Those of sets and dictionaries, which the compiler itself uses. The generators of a few small
# functions run in the world of their own method and compile helpers for it, such as a `push!`
# to a vector of LLVM types, whatever world the compiler runs in.
is_collection(T) = T isa Type && T <: Union{AbstractSet, AbstractDict}
function native_code()
    found = IdDict{Any, Int}()
    for f in (push!, setindex!, get!, Base.in!), m in methods(f), mi in Base.specializations(m)
        mi isa Core.MethodInstance && any(is_collection, Base.unwrap_unionall(mi.specTypes).parameters) || continue
        entries, native = julia_code(mi)
        native && (found[mi] = entries)
    end
    return found
end
compiler_world() = isdefined(Enzyme.Compiler, :initialization_world) ? Enzyme.Compiler.initialization_world.world : UInt(0)

own = native_code()
as_enzyme_loads = compiler_world()
using EnzymeLaterImage
held = native_code()
after_image = compiler_world()
using EnzymeGenericMethods
after_methods = compiler_world()

@noinline part(x, y) = x < y ? cos(x) + y : x * y
function other(x::Vector{Float64}, t::EnzymeLaterImage.Terms)
    out = Float64[]
    s = 1.0
    for i in eachindex(x)
        push!(out, part(x[i], t.a[i]) * t.shift)
        s -= out[end] / t.b[i]
    end
    y = similar(x)
    y .= x .- out .* sin.(x)
    return s * sum(abs2, y) + minimum(out)
end
dx = derivative(other, [0.3, 1.5, 0.9], EnzymeLaterImage.Terms([1.0, 0.2, 2.0], [0.5, 1.5, 2.5], 1.3))
again = count(mi -> first(julia_code(mi)) > held[mi], collect(keys(held)))
print(length(held) - length(own), " ", again, " ", Int(after_image > as_enzyme_loads), " ", Int(after_methods == after_image), " ", join(dx, " "))
"""

@testset "The compiler uses the native code of an image loaded after Enzyme" begin
    # Enzyme runs its compiler in the world in which it was loaded, so that a later package
    # cannot discard its native code. Before Julia 1.12 the code of an image is valid only from
    # the world in which that image is loaded, so the first derivative of a session compiled
    # again what a later image held.
    precompile_test_harness() do load_path
        for (package, kept) in ("EnzymeLaterImage" => "true", "EnzymeLaterImageNotKept" => "false")
            write(joinpath(load_path, "$package.jl"), replace(LATER_IMAGE, "EnzymeLaterImage" => package, "KEPT" => kept))
        end
        write(joinpath(load_path, "EnzymeGenericMethods.jl"), GENERIC_METHODS)
        for (package, derivative) in (
                ("EnzymeLaterImage", "combined"), ("EnzymeLaterImage", "split_mode"), ("EnzymeLaterImageNotKept", "combined"),
            )
            code = "using Enzyme\nderivative(args...) = $package.$derivative(args...)\n" *
                replace(AFTER_LATER_IMAGE, "EnzymeLaterImage" => package)
            ok, fields = run_child(load_path, code)
            @test ok
            @test length(fields) == 7
            if ok && length(fields) == 7
                # The image does hold such code, and none of it was compiled again.
                @test parse(Int, fields[1]) > 0
                @test parse(Int, fields[2]) == 0
                # The compiler moves to the world of that image, and stays there when a package
                # without such code is loaded.
                moves = VERSION < v"1.12-" && isdefined(Enzyme.Compiler, :initialization_world)
                @test parse(Int, fields[3]) == moves
                @test parse(Int, fields[4]) == 1
                @test parse.(Float64, fields[5:7]) ≈ [-3.2606418979372958, -9.57436758005131, -4.619070864601714]
            end
        end
    end
end

const RETAINED = """
module EnzymeRetained
using Enzyme, LinearAlgebra
using Enzyme.EnzymeRules

# Compiling a large function grows the heap of the process that writes the image past 4 GiB,
# where ordinary code and data can look like an address in it. This takes address space only.
if Sys.islinux() && Sys.WORD_SIZE == 64
    for _ in 1:4
        ccall(:sbrk, Ptr{Cvoid}, (Int,), 4 << 30)
    end
end

@noinline callee(x) = x^3
@inline forced(x) = 2x
inlined(x) = 5x
middle(x) = inlined(x) + 1
through_callee(v) = sum(callee, v)
through_forced(v) = sum(forced, v)
through_middle(v) = sum(middle, v)

# The slope comes from a helper that only the reverse pass of the rule calls.
slope(x) = 4.0
ruled(x) = 4.0 * x
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(ruled)}, ::Type{<:Active}, x::Active)
    primal = EnzymeRules.needs_primal(config) ? ruled(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, x.val)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled)}, dret::Active, tape, x::Active)
    return (slope(tape) * dret.val,)
end
through_rule(v) = sum(ruled, v)

gradient_of(f, x) = Enzyme.gradient(Reverse, f, x)[1]

function split_gradient(x)
    fwd, rev = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(through_callee)}, Active, Duplicated{typeof(x)})
    dx = zero(x)
    tape, _, _ = fwd(Const(through_callee), Duplicated(x, dx))
    rev(Const(through_callee), Duplicated(x, dx), 1.0, tape)
    return dx
end

inner(x) = Enzyme.gradient(Reverse, through_callee, x)[1]
hessian_vector(x, v) = Enzyme.autodiff(Forward, inner, Duplicated(x, v))[1]

# The data is an input to the derivative, which holds neither its values nor its size.
least_squares(b, X, y) = 0.5 * sum(abs2, y .- X * b)
function least_squares_gradient(b, X, y)
    db = zero(b)
    Enzyme.autodiff(Reverse, least_squares, Active, Duplicated(b, db), Const(X), Const(y))
    return db
end

# The shadow of `start` is an array that Enzyme keeps between calls (repair `unread_zero_shadows`).
function carried(x, start, a, b, steps)
    state = start
    for k in 1:steps
        out = isodd(k) ? a : b
        for i in eachindex(state, x, out)
            out[i] = 0.5 * state[i] + x[i]
        end
        state = out
    end
    return sum(state)
end
function carried_gradient(x, start)
    dx = zero(x)
    buffer() = Duplicated(zero(x), zero(x))
    Enzyme.autodiff(Reverse, carried, Active, Duplicated(x, dx), Const(start), buffer(), buffer(), Const(2))
    return dx
end

function workload()
    x = [1.0, 2.0, 3.0]
    return (
        gradient_of(through_callee, x), gradient_of(through_forced, x), gradient_of(through_middle, x),
        gradient_of(through_rule, x), split_gradient(x), hessian_vector(x, [1.0, 0.0, 0.0]),
        least_squares_gradient([1.0, 2.0], [1.0 0.0; 0.0 1.0; 1.0 1.0], [1.0, 2.0, 3.0]),
        carried_gradient(x, [1.0, 1.0, 1.0]),
    )
end

const WORKLOAD = workload()
end
"""

# Defining these changes the result of everything in `RETAINED` that depends on one of them.
const RETAINED_CHANGES = """
EnzymeRetained.callee(x::Float64) = x^2
EnzymeRetained.forced(x::Float64) = 3x
EnzymeRetained.inlined(x::Float64) = 7x
EnzymeRetained.slope(x::Float64) = 9.0
"""

const RETAINED_PIRATE = """
module EnzymeRetainedPirate
using EnzymeRetained
$RETAINED_CHANGES
end
"""

# Other values and sizes than the image was built with.
const RETAINED_CHECK = """
const R = EnzymeRetained
x = [0.5, 1.5, 2.5, 3.5]
results = (
    R.gradient_of(R.through_callee, x), R.gradient_of(R.through_forced, x), R.gradient_of(R.through_middle, x),
    R.gradient_of(R.through_rule, x), R.split_gradient(x), R.hessian_vector(x, [1.0, 1.0, 0.0, 0.0]),
    R.least_squares_gradient([1.0, 2.0, 3.0], [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0; 1.0 0.0 1.0; 0.0 1.0 0.0], [1.0, 0.0, 1.0, 0.0, 1.0]),
    R.carried_gradient(x, [1.0, 2.0, 3.0, 4.0]),
    # Whether that gradient left its shadow for the next one.
    Float64[any(kept -> any(a -> a isa Vector{Float64} && length(a) == 4, kept.arrays), Enzyme.Compiler.UNREAD_SHADOWS)],
)
stats = Enzyme.Compiler.retained_derivative_stats()
print(stats.compiled, " ", stats.materialized, " ", isempty(stats.rejected), " ", isempty(stats.absent), " ")
print(join(reduce(vcat, results), " "))
"""

function retained_expected(; changed::Bool)
    x = [0.5, 1.5, 2.5, 3.5]
    X = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0; 1.0 0.0 1.0; 0.0 1.0 0.0]
    y = [1.0, 0.0, 1.0, 0.0, 1.0]
    b = [1.0, 2.0, 3.0]
    d_callee = changed ? 2 .* x : 3 .* x .^ 2
    d2_callee = changed ? [2.0, 2.0, 0.0, 0.0] : [6 * x[1], 6 * x[2], 0.0, 0.0]
    return vcat(
        d_callee, fill(changed ? 3.0 : 2.0, 4), fill(changed ? 7.0 : 5.0, 4),
        fill(changed ? 9.0 : 4.0, 4), d_callee, d2_callee, X' * (X * b .- y), fill(1.5, 4), 1.0,
    )
end

# Run a session against the packages in `load_path`, and give back what it linked and compiled
# and whether its gradients are the expected ones.
function retained_session(load_path, setup, expected; threads = 1, preload = "")
    code = "using Enzyme\n$preload\nusing EnzymeRetained\n$setup\n$RETAINED_CHECK"
    exec = `$(child_julia_cmd()) --threads=$threads --project=$(Base.active_project()) --startup-file=no -e $(CHILD_PREAMBLE * code)`
    cmd = addenv(exec, "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"))
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
    fields = split(String(take!(out)))
    @test length(fields) >= 2 && fields[1] == "1" && fields[2] == "0"
    @test length(fields) == 6 + length(expected)
    length(fields) == 6 + length(expected) || return (compiled = -1, linked = -1, clean = false, close = false)
    grads = parse.(Float64, fields[7:end])
    return (
        compiled = parse(Int, fields[3]),
        linked = parse(Int, fields[4]),
        clean = fields[5] == "true" && fields[6] == "true",
        close = all(isapprox(g, e; atol = 1.0e-10) for (g, e) in zip(grads, expected)),
    )
end

# The number of derivatives `RETAINED_CHECK` takes from the image.
const RETAINED_KINDS = 8

const RETAINED_ANOTHER_TYPE = """
using Enzyme, EnzymeRetained
g = EnzymeRetained.gradient_of(EnzymeRetained.through_callee, Float32[1, 2])
stats = Enzyme.Compiler.retained_derivative_stats()
reason = get(stats.absent, Enzyme.Compiler.NOT_FROM_AN_IMAGE, 0)
print(stats.compiled, " ", stats.materialized, " ", reason, " ", join(g, " "))
"""

@testset "a package image keeps the derivatives it compiled" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetained.jl"), RETAINED)
        write(joinpath(load_path, "EnzymeRetainedPirate.jl"), RETAINED_PIRATE)
        retained = Enzyme.Compiler.retention_supported()
        unchanged = retained_expected(; changed = false)
        changed = retained_expected(; changed = true)

        @testset "fresh processes link it, for values and sizes the image never saw" begin
            for _ in 1:2
                s = retained_session(load_path, "", unchanged)
                @test s.close
                if retained
                    @test s.compiled == 0
                    @test s.linked == RETAINED_KINDS
                    @test s.clean
                end
            end
        end

        @testset "with threads, it takes the variant that accumulates atomically" begin
            s = retained_session(load_path, "", unchanged; threads = 2)
            @test s.close
            if retained
                @test s.compiled == 0
                @test s.linked == RETAINED_KINDS
            end
        end

        @testset "a method defined before its first call reaches it" begin
            s = retained_session(load_path, RETAINED_CHANGES, changed)
            @test s.close
            # Only the last two gradients do not depend on what changed.
            retained && @test s.linked == 2
        end

        @testset "a package that changes a method reaches it" begin
            s = retained_session(load_path, "using EnzymeRetainedPirate", changed)
            @test s.close
            retained && @test s.linked == 2
        end

        @testset "a method defined after its first call reaches it" begin
            setup = """
            first_x = [1.0, 2.0]
            before = Enzyme.autodiff(Reverse, EnzymeRetained.through_callee, Active, Duplicated(first_x, zero(first_x)))
            $RETAINED_CHANGES
            """
            s = retained_session(load_path, setup, changed)
            @test s.close
        end

        @testset "options that change the code keep it from being used" begin
            s = retained_session(load_path, "Enzyme.API.strictAliasing!(false)", unchanged)
            @test s.close
            if retained
                @test s.linked == 0
                @test s.compiled >= RETAINED_KINDS
                @test !s.clean
            end
        end

        @testset "another element type compiles" begin
            ok, fields = run_child(load_path, RETAINED_ANOTHER_TYPE)
            @test ok
            @test parse(Int, fields[1]) == 1
            @test parse(Int, fields[2]) == 0
            # A session that compiled says why, and not with empty counts.
            @test parse(Int, fields[3]) == (retained ? 1 : 0)
            @test parse.(Float32, fields[4:5]) == Float32[3, 12]
        end

        retained && @testset "what the image holds" begin
            code = """
            using Enzyme, EnzymeRetained
            const C = Enzyme.Compiler
            $INFERRED_CODE
            function cells()
                found = Any[]
                for m in methods(C.thunk), mi in Base.specializations(m)
                    mi === nothing && continue
                    occursin("EnzymeRetained.through_callee", string(mi.specTypes)) || continue
                    occursin("DEM_ReverseModeCombined", string(mi.specTypes)) || continue
                    src = inferred_code(mi)
                    src === nothing && continue
                    for st in src.code, arg in (st isa Expr ? st.args : ())
                        arg isa C.LazyThunk && push!(found, arg)
                        if arg isa Expr
                            for a in arg.args
                                a isa C.LazyThunk && push!(found, a)
                            end
                        end
                    end
                end
                return found
            end
            function lock_cmpxchg(object)
                return any(i -> object[i] == 0xf0 && object[i + 2] == 0x0f && object[i + 3] == 0xb1, 1:(length(object) - 3))
            end
            cell = only(unique(objectid, cells()))
            r = cell.retained
            print(lock_cmpxchg(r.serial.object), " ", lock_cmpxchg(r.threaded.object), " ")
            print(C.address_in_object(r.serial.object) === nothing, " ", C.address_in_object(r.threaded.object) === nothing)
            """
            ok, fields = run_child(load_path, code)
            @test ok
            # Only the variant for several threads accumulates with a locked exchange.
            @test fields[1] == "false"
            @test fields[2] == "true"
            # Neither holds an address that is mapped in this process, or in the one that wrote it.
            @test fields[3] == "true"
            @test fields[4] == "true"
        end
    end
end

# Callees reached through dynamic dispatch, from a caller that asked for plain accumulation
# (`set_atomic_add(mode, false)`) and from one that left it to the default. A callee compiled for
# plain accumulation that runs no work in parallel has the same code whatever the number of
# threads, so an image keeps one variant of it. One that runs a threaded loop is compiled with
# the default instead, which depends on the number of threads, and has two.
const RETAINED_CALLEES = """
module EnzymeRetainedCallees
using Enzyme

function sumsq(x)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
serial(x) = sumsq(x)
function threaded(x)
    out = zeros(4)
    Threads.@threads for i in 1:4
        @inbounds out[i] = sumsq(x)
    end
    return sum(out)
end
const SERIAL = Ref{Any}(serial)
const THREADED = Ref{Any}(threaded)
through_serial(x) = SERIAL[](x)::Float64
through_threaded(x) = THREADED[](x)::Float64

function gradient_with(setting, f, x)
    dx = zero(x)
    autodiff(set_atomic_add(Reverse, setting), Const(f), Active, Duplicated(x, dx))
    return dx
end

workload(x) = (
    gradient_with(false, through_serial, x), gradient_with(nothing, through_serial, x),
    gradient_with(false, through_threaded, x),
)
const WORKLOAD = workload([1.0, 2.0])
end
"""

# What the image holds of the derivative the run-time rules asked for, for one callee and
# `AtomicAdd` setting: whether it has a variant for one thread and one for several, and the
# number of locked exchanges in each. The primal code of a threaded loop may hold some itself.
const RETAINED_CALLEES_HELD = """
using Enzyme, EnzymeRetainedCallees
const C = Enzyme.Compiler
$INFERRED_CODE
function held(callee, setting)
    for m in methods(C.runtime_thunk), mi in Base.specializations(m)
        mi isa Core.MethodInstance || continue
        occursin("EnzymeRetainedCallees." * callee, string(mi.specTypes)) || continue
        src = inferred_code(mi)
        src === nothing && continue
        for st in src.code, arg in (st isa Expr ? st.args : ())
            arg isa C.LazySplitThunks || continue
            arg.job.config.params.atomicAdd === setting || continue
            return arg.retained
        end
    end
    return nothing
end
function lock_cmpxchgs(object)
    return count(i -> object[i] == 0xf0 && object[i + 2] == 0x0f && object[i + 3] == 0xb1, 1:(length(object) - 3))
end
describe(::Nothing) = "none"
describe(reason::String) = "failed"
describe(variant::C.RetainedDerivative) = string(lock_cmpxchgs(variant.object))
for (callee, setting) in (("serial", Enzyme.InheritedPlainAdd), ("serial", nothing), ("threaded", Enzyme.InheritedPlainAdd))
    r = held(callee, setting)
    print(r === nothing ? "absent absent " : describe(r.serial) * " " * describe(r.threaded) * " ")
end
"""

# Other values and sizes than the image was built with.
const RETAINED_CALLEES_CHECK = """
using Enzyme, EnzymeRetainedCallees
const R = EnzymeRetainedCallees
x = [0.5, 1.5, 2.5, 3.5]
results = Any[
    R.gradient_with(false, R.through_serial, x), R.gradient_with(nothing, R.through_serial, x),
    R.gradient_with(false, R.through_threaded, x),
]
stats = Enzyme.Compiler.retained_derivative_stats()
print(stats.compiled, " ", stats.materialized, " ", isempty(stats.rejected), " ", isempty(stats.absent), " ")
print(join(reduce(vcat, results), " "))
"""

@testset "a package image keeps the callees a derivative reaches through dynamic dispatch" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedCallees.jl"), RETAINED_CALLEES)
        retained = Enzyme.Compiler.retention_supported()
        x = [0.5, 1.5, 2.5, 3.5]

        @testset "sessions link them with --threads=$threads" for threads in ("1", "2", "1,1")
            exec = `$(child_julia_cmd()) --threads=$threads --project=$(Base.active_project()) --startup-file=no -e $(CHILD_PREAMBLE * RETAINED_CALLEES_CHECK)`
            cmd = addenv(exec, "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"))
            out = IOBuffer()
            err = IOBuffer()
            ok = success(pipeline(cmd; stdout = out, stderr = err))
            ok || println(stderr, "Child process failed:\n", String(take!(err)))
            @test ok
            fields = split(String(take!(out)))
            @test length(fields) >= 2 && fields[1] == "1" && fields[2] == "0"
            expected = vcat(2 .* x, 2 .* x, 8 .* x)
            @test length(fields) == 6 + length(expected)
            if length(fields) == 6 + length(expected)
                @test parse.(Float64, fields[7:end]) == expected
                if retained
                    # The caller and the callee of each of the three gradients.
                    @test parse(Int, fields[3]) == 0
                    @test parse(Int, fields[4]) == 6
                    @test fields[5] == "true" && fields[6] == "true"
                end
            end
        end

        retained && @testset "what the image holds" begin
            ok, fields = run_child(load_path, RETAINED_CALLEES_HELD)
            @test ok
            @test length(fields) == 6
            locked = map(field -> tryparse(Int, field), fields)
            # Plain accumulation inherited by a callee that runs serially: one variant.
            @test locked[1] == 0
            @test fields[2] == "none"
            # The default: one variant for one thread and one for several, which accumulates
            # with locked exchanges.
            @test locked[3] == 0
            @test locked[4] !== nothing && locked[4] > 0
            # A callee that runs a threaded loop keeps the default under inherited plain
            # accumulation, so it has both variants too.
            @test locked[5] !== nothing && locked[6] !== nothing && locked[6] > locked[5]
        end
    end
end

# Derivatives in which the number of threads decides more than how the function itself
# accumulates. The body of a threaded loop is compiled with the default under every setting, and
# so is the inner derivative of a nested one, taken with `autodiff` or with `autodiff_deferred`.
# Each is linked into the derivative that reaches it, and an image is written with one thread:
# the variant it keeps for sessions with several must hold them as such a session compiles them.
# The iterations of the loop share the shadow of `x`, and so do the calls `shared_hvps` makes
# from the threads of the session, which the default setting allows.
const RETAINED_THREADS = """
module EnzymeRetainedThreads
using Enzyme

function sumsq(x)
    s = 0.0
    @inbounds for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
function threaded(x)
    out = zeros(64)
    Threads.@threads for i in 1:64
        @inbounds out[i] = sumsq(x)
    end
    return sum(out)
end

# Enzyme's own parallel loops. Julia 1.10 keeps the two body derivatives
# separately in the image. Later versions inline them.
function fill_sumsq!(i, out, x)
    @inbounds out[i] = sumsq(x)
    return nothing
end
function mapped(x)
    out = zeros(64)
    Enzyme.pmap(fill_sumsq!, 64, out, x)
    return sum(out)
end
function paralleled(x)
    out = zeros(64)
    Enzyme.@parallel out x for i in 1:64
        @inbounds out[i] = sumsq(x)
    end
    return sum(out)
end

function gradient_with(setting, f, x)
    dx = zero(x)
    autodiff(set_atomic_add(Reverse, setting), Const(f), Active, Duplicated(x, dx))
    return dx
end
function split_gradient(x)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(threaded)}, Active, Duplicated{Vector{Float64}})
    dx = zero(x)
    tape, _, _ = forward(Const(threaded), Duplicated(x, dx))
    reverse(Const(threaded), Duplicated(x, dx), 1.0, tape)
    return dx
end

# Add the gradient of `sumsq` at `x` to `dx`.
function accumulate!(dx, x)
    autodiff(Reverse, Const(sumsq), Active, Duplicated(x, dx))
    return nothing
end
function accumulate_deferred!(dx, x)
    autodiff_deferred(Reverse, Const(sumsq), Active, Duplicated(x, dx))
    return nothing
end
# Add the gradient of `threaded`: the inner derivative runs a threaded loop itself, whose
# body the outer derivative differentiates again.
function accumulate_threaded!(dx, x)
    autodiff(Reverse, Const(threaded), Active, Duplicated(x, dx))
    return nothing
end
# Forward over Reverse: add the gradient to `dx` and the Hessian-vector product to `ddx`.
function hvp!(inner!, dx, ddx, x, v)
    autodiff(Forward, Const(inner!), Const, Duplicated(dx, ddx), Duplicated(x, v))
    return nothing
end
function hvp(inner!, x, v)
    dx = zero(x)
    ddx = zero(x)
    hvp!(inner!, dx, ddx, x, v)
    return vcat(dx, ddx)
end
function shared_hvps(inner!, x, v, calls)
    dx = zero(x)
    ddx = zero(x)
    Threads.@threads for _ in 1:calls
        hvp!(inner!, dx, ddx, x, v)
    end
    return vcat(dx, ddx)
end

function workload(x)
    dx = zero(x)
    ddx = zero(x)
    hvp!(accumulate!, dx, ddx, x, x)
    hvp!(accumulate_deferred!, dx, ddx, x, x)
    return (
        gradient_with(nothing, threaded, x), gradient_with(true, threaded, x),
        gradient_with(true, sumsq, x), split_gradient(x), dx, ddx,
        gradient_with(nothing, mapped, x), gradient_with(nothing, paralleled, x),
        hvp(accumulate_threaded!, x, x),
    )
end
const WORKLOAD = workload([1.0, 2.0])
end
"""

# Every number here is an integer small enough to be exact, so a result is either the expected
# one or an update was lost. A loop body that accumulates plainly loses one in about a quarter
# of the gradients of `threaded` with two threads, so 200 of them do not all come out right
# by chance.
const RETAINED_THREADS_CHECK = """
using Enzyme, EnzymeRetainedThreads
const R = EnzymeRetainedThreads
x = collect(1.0:6.0)
v = collect(6.0:-1.0:1.0)
exact = Bool[
    all(_ -> R.gradient_with(nothing, R.threaded, x) == 128 .* x, 1:200),
    all(_ -> R.gradient_with(true, R.threaded, x) == 128 .* x, 1:200),
    all(_ -> R.split_gradient(x) == 128 .* x, 1:200),
    all(_ -> R.shared_hvps(R.accumulate!, x, v, 2000) == 4000 .* vcat(x, v), 1:5),
    all(_ -> R.shared_hvps(R.accumulate_deferred!, x, v, 2000) == 4000 .* vcat(x, v), 1:5),
    all(_ -> R.gradient_with(nothing, R.mapped, x) == 128 .* x, 1:200),
    all(_ -> R.gradient_with(nothing, R.paralleled, x) == 128 .* x, 1:200),
    all(_ -> R.hvp(R.accumulate_threaded!, x, v) == 128 .* vcat(x, v), 1:200),
    R.gradient_with(true, R.sumsq, x) == 2 .* x,
]
stats = Enzyme.Compiler.retained_derivative_stats()
print(stats.compiled, " ", stats.materialized, " ", isempty(stats.rejected), " ", isempty(stats.absent), " ", join(Int.(exact), " "))
"""

# What the image holds of the derivative `autodiff` asked for, for one function, `AtomicAdd`
# setting and mode: the number of locked exchanges in the variant for one thread and in the
# one for several, or `none` where there is no such variant. Then whether this session uses the
# second one of the first function.
const RETAINED_THREADS_HELD = """
using Enzyme, EnzymeRetainedThreads
const C = Enzyme.Compiler
$INFERRED_CODE
function held(f, setting, mode)
    for m in methods(C.thunk), mi in Base.specializations(m)
        mi isa Core.MethodInstance || continue
        occursin("typeof(EnzymeRetainedThreads." * f * ")", string(mi.specTypes)) || continue
        src = inferred_code(mi)
        src === nothing && continue
        for st in src.code, arg in (st isa Expr ? st.args : ())
            arg isa C.LazyThunk || continue
            params = arg.job.config.params
            params.mode == mode && params.atomicAdd === setting || continue
            return arg.retained
        end
    end
    return nothing
end
function locked(object)
    return count(i -> object[i] == 0xf0 && object[i + 2] == 0x0f && object[i + 3] == 0xb1, 1:(length(object) - 3))
end
describe(::Nothing) = "none"
describe(reason::String) = "failed"
describe(variant::C.RetainedDerivative) = string(locked(variant.object))
const REVERSE = Enzyme.API.DEM_ReverseModeCombined
const FORWARD = Enzyme.API.DEM_ForwardMode
for (f, setting, mode) in (("threaded", nothing, REVERSE), ("threaded", true, REVERSE), ("sumsq", true, REVERSE), ("accumulate_threaded!", nothing, FORWARD))
    r = held(f, setting, mode)
    print(r === nothing ? "absent absent " : describe(r.serial) * " " * describe(r.threaded) * " ")
end
let r = held("threaded", nothing, REVERSE)
    print(r === nothing ? "absent" : C.session_variant(r) === r.threaded)
end
"""

@static if VERSION < v"1.11-"
    # Growing a local array brings Julia values into the derivative of
    # the loop body. The native loader cannot resolve Enzyme's JIT names.
    const MAPPED_GROWTH = """
    module EnzymeMappedGrowth
    using Enzyme
    function grow!(i, out, x)
        v = Float64[]
        for j in eachindex(x)
            push!(v, i * x[j]^2)
        end
        out[i] = sum(v)
        return nothing
    end
    function mapped(x)
        out = zeros(4)
        Enzyme.pmap(grow!, 4, out, x)
        return sum(out)
    end
    function grad(x)
        dx = zero(x)
        autodiff(Reverse, mapped, Active, Duplicated(x, dx))
        return dx
    end
    const IN_IMAGE = ccall(:jl_generating_output, Cint, ()) != 0
    const RESULT = grad([0.5, 1.5, 2.0])
    end
    """
    const MAPPED_GROWTH_CHECK = """
    using Enzyme, EnzymeMappedGrowth
    const G = EnzymeMappedGrowth
    @assert G.IN_IMAGE && G.RESULT == [10.0, 30.0, 40.0]
    for n in (3, 19, 40)
        x = collect(1.0:n)
        @assert G.grad(x) == 20 .* x
    end
    stats = Enzyme.Compiler.retained_derivative_stats()
    print(stats.compiled, " ", stats.materialized, " ", isempty(stats.rejected), " ", isempty(stats.absent))
    """
    @testset "A package image with vector growth in a pmap body" begin
        precompile_test_harness() do load_path
            write(joinpath(load_path, "EnzymeMappedGrowth.jl"), MAPPED_GROWTH)
            for threads in ("1", "2", "1,1")
                ok, fields = run_child(load_path, MAPPED_GROWTH_CHECK, `--threads=$threads`)
                @test ok
                if Enzyme.Compiler.retention_supported()
                    @test fields == ["0", "2", "true", "true"]
                end
            end
        end
    end
end

@testset "a package image keeps threaded loops and nested derivatives for several threads" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedThreads.jl"), RETAINED_THREADS)
        retained = Enzyme.Compiler.retention_supported()

        @testset "sessions with --threads=$threads lose no update" for threads in ("1", "2", "1,1")
            exec = `$(child_julia_cmd()) --threads=$threads --project=$(Base.active_project()) --startup-file=no -e $(CHILD_PREAMBLE * RETAINED_THREADS_CHECK)`
            cmd = addenv(exec, "JULIA_LOAD_PATH" => join([load_path, "@", "@v#.#", "@stdlib"], Sys.iswindows() ? ";" : ":"))
            out = IOBuffer()
            err = IOBuffer()
            ok = success(pipeline(cmd; stdout = out, stderr = err))
            ok || println(stderr, "Child process failed:\n", String(take!(err)))
            @test ok
            fields = split(String(take!(out)))
            @test length(fields) == 15 && fields[1] == "1" && fields[2] == "0"
            if length(fields) == 15
                # A threaded loop under the default, under `true` and in split mode; Forward over
                # Reverse with the inner derivative taken by `autodiff` and by
                # `autodiff_deferred`; `Enzyme.pmap` and `Enzyme.@parallel`; Forward over
                # Reverse of a threaded loop; a serial function under `true`.
                @test fields[7:15] == fill("1", 9)
                if retained
                    @test parse(Int, fields[3]) == 0
                    # The mapped and paralleled kernels each link one
                    # additional body on Julia 1.10.
                    @test parse(Int, fields[4]) == (VERSION < v"1.11-" ? 11 : 9)
                    @test fields[5] == "true" && fields[6] == "true"
                end
            end
        end

        retained && @testset "what the image holds" begin
            # A thread in each pool is two threads, as Julia 1.12 and later have without flags.
            for (flags, several) in ((`--threads=1`, "false"), (`--threads=2`, "true"), (`--threads=1,1`, "true"))
                ok, fields = run_child(load_path, RETAINED_THREADS_HELD, flags)
                @test ok
                @test last(fields) == several
            end
            ok, fields = run_child(load_path, RETAINED_THREADS_HELD)
            @test ok
            @test length(fields) == 9
            if length(fields) == 9 && !("absent" in fields) && !("failed" in fields)
                default_serial, default_several, forced_serial, forced_several = fields[1:4]
                # The counts include what the primal code of a threaded loop holds itself, which
                # depends on the Julia version, so they are compared with each other.
                # `true` settles the function's own accumulation and leaves the loop body to
                # the number of threads, so there are two variants of it as well. The one for
                # one thread has the function's locked exchanges on top of the default's, and
                # the one for several threads the body's on top of those.
                @test forced_several != "none"
                @test parse(Int, forced_several) > parse(Int, forced_serial) > parse(Int, default_serial)
                # For several threads the default is that same code.
                @test default_several == forced_several
                # A serial function under `true` is the same code whatever the number of threads.
                @test fields[6] == "none" && parse(Int, fields[5]) > 0
                # Forward over Reverse of the threaded loop takes the derivative of the loop's
                # body up a second time. For several threads that one accumulates atomically
                # too. For one thread nothing does: where the primal code of the loop holds no
                # locked exchange, the variant holds none.
                nested_serial, nested_several = fields[7:8]
                @test nested_several != "none" && parse(Int, nested_several) > parse(Int, nested_serial)
                @test default_serial != "0" || nested_serial == "0"
            else
                @test fields == ["k", "n", "m", "n", "m", "none", "j", "l"]
            end
        end
    end
end

# Nothing here is about derivatives: a real number type with generic conversions, each of which
# matches calls Enzyme's compiler makes with an argument it could not infer. The `convert` methods
# invalidate the compiler on Julia 1.12 and 1.13, as a missing-value number type can, and
# the `cconvert` method does on 1.10, as StaticArrays' does.
const RETAINED_INVALIDATOR = """
module EnzymeRetainedInvalidator
using Enzyme
struct Unrelated{T} <: Real end
Base.convert(::Type{S}, ::Unrelated) where {S <: Number} = zero(S)
Base.convert(::Type{Unrelated{T}}, x::Unrelated{T}) where {T} = x
Base.cconvert(::Type{Ptr{T}}, ::Unrelated) where {T} = C_NULL
# `enzyme!` calls this function of the compiler for any LLVM type, so this method discards it.
Enzyme.Compiler.tape_type(::Enzyme.LLVM.LabelType) = Nothing
end
"""

@testset "a package that invalidates Enzyme's compiler leaves the derivatives an image keeps" begin
    # The code that holds a kept derivative used to call the compiler directly, so it depended on
    # all of the compiler. Julia then invalidated it with the compiler, in either load order, and
    # the session compiled a derivative nothing had changed.
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetained.jl"), RETAINED)
        write(joinpath(load_path, "EnzymeRetainedInvalidator.jl"), RETAINED_INVALIDATOR)
        retained = Enzyme.Compiler.retention_supported()
        unchanged = retained_expected(; changed = false)
        load = "using EnzymeRetainedInvalidator"

        @testset "the package does invalidate the compiler" begin
            # `enzyme!` differentiates every function. The package's methods for `convert` and
            # `cconvert` used to discard it, until the compiler's calls named their types (repair
            # `compiler_code_kept`). Its method for `tape_type` does so on every version.
            check = PRECOMPILED_SPECIALIZATIONS * "print(precompiled_specializations(Enzyme.Compiler.enzyme!))"
            ok, fields = run_child(load_path, "using Enzyme\n" * check)
            @test ok
            @test parse(Int, only(fields)) > 0
            ok, fields = run_child(load_path, "using Enzyme\n$load\n" * check)
            @test ok
            @test parse(Int, only(fields)) == 0
        end

        @testset "loaded before the image" begin
            s = retained_session(load_path, "", unchanged; preload = load)
            @test s.close
            if retained
                @test s.compiled == 0
                @test s.linked == RETAINED_KINDS
                @test s.clean
            end
        end

        @testset "loaded after the image" begin
            s = retained_session(load_path, load, unchanged)
            @test s.close
            if retained
                @test s.compiled == 0
                @test s.linked == RETAINED_KINDS
                @test s.clean
            end
        end

        @testset "and a method the derivative depends on still reaches it" begin
            s = retained_session(load_path, "$load\n$RETAINED_CHANGES", retained_expected(; changed = true))
            @test s.close
            retained && @test s.linked == 2
        end
    end
end

# A rule whose augmented primal has a constant result. From an image on Julia 1.13 its
# `CodeInstance` already has the constant-return entry point, and a session that had to compile
# a derivative through it used to stop at an assertion in GPUCompiler (Enzyme todo `0wovnyy`).
# Each session reports how many derivatives it compiled and how many it linked from the image,
# so that the one meant to compile cannot pass by linking the derivative the image keeps.
const RETAINED_CONST_RULE = """
module EnzymeRetainedConstRule
using Enzyme
using Enzyme.EnzymeRules
ruled(x) = 4.0 * x
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(ruled)}, ::Type{<:Active}, x::Active)
    primal = EnzymeRules.needs_primal(config) ? ruled(x.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end
function EnzymeRules.reverse(::EnzymeRules.RevConfig, ::Const{typeof(ruled)}, dret::Active, tape, x::Active)
    return (4.0 * dret.val,)
end
through_rule(v) = sum(ruled, v)
gradient_of(f, x) = Enzyme.gradient(Reverse, f, x)[1]
const WORKLOAD = gradient_of(through_rule, [1.0, 2.0])
end
"""

@testset "a rule with a constant result, held in an image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedConstRule.jl"), RETAINED_CONST_RULE)
        call = """
        g = EnzymeRetainedConstRule.gradient_of(EnzymeRetainedConstRule.through_rule, [1.0, 2.0, 3.0])
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(stats.compiled, " ", stats.materialized, " ", join(g, " "))
        """
        # Linked from the image where that is supported, and compiled in the session otherwise.
        linked = Enzyme.Compiler.retention_supported() ? 1 : 0
        ok, fields = run_child(load_path, "using Enzyme, EnzymeRetainedConstRule\n" * call)
        @test ok
        ok && @test parse.(Int, fields[1:2]) == [1 - linked, linked]
        ok && @test parse.(Float64, fields[3:end]) == [4.0, 4.0, 4.0]
        # Compiled in the session, as it is when the derivative cannot be used.
        ok, fields = run_child(load_path, "using Enzyme, EnzymeRetainedConstRule\nEnzyme.API.strictAliasing!(false)\n" * call)
        @test ok
        ok && @test parse.(Int, fields[1:2]) == [1, 0]
        ok && @test parse.(Float64, fields[3:end]) == [4.0, 4.0, 4.0]
    end
end

# A large inline argument goes to a derivative by pointer (repair `by_pointer_arguments`). The
# code that calls it and the derivative both sit in the image, and must agree there too.
const RETAINED_BY_POINTER = """
module EnzymeRetainedByPointer
using Enzyme
struct Record
    scale::Float64
    unused::NTuple{100, Float64}
    last::Float64
end
(r::Record)(x) = r.scale * x * x + r.last * x
const RECORD = Record(1.5, ntuple(Float64, 100), 2.0)
gradient_of(r, x) = Enzyme.autodiff(Reverse, Const(r), Active, Active(x))[1][1]
function split_gradient_of(r, x)
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(r)}, Active, Active{typeof(x)})
    tape, y, _ = fwd(Const(r), Active(x))
    return rev(Const(r), Active(x), 1.0, tape)[1][1] + y
end
const WORKLOAD = (gradient_of(RECORD, 1.0), split_gradient_of(RECORD, 1.0))
end
"""

@testset "a derivative that takes an argument by pointer, held in an image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedByPointer.jl"), RETAINED_BY_POINTER)
        call = """
        using EnzymeRetainedByPointer: RECORD, gradient_of, split_gradient_of
        g = gradient_of(RECORD, 2.0)
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(Int(Enzyme.Compiler.by_pointer_argument(typeof(RECORD))), " ")
        print(stats.compiled, " ", stats.materialized, " ", g, " ", split_gradient_of(RECORD, 2.0))
        """
        linked = Enzyme.Compiler.retention_supported() ? 1 : 0
        for (setup, compiled) in (("", 1 - linked), ("Enzyme.API.strictAliasing!(false)\n", 1))
            ok, fields = run_child(load_path, "using Enzyme, EnzymeRetainedByPointer\n" * setup * call)
            @test ok
            ok && @test parse.(Int, fields[1:3]) == [1, compiled, 1 - compiled]
            ok && @test parse.(Float64, fields[4:5]) == [8.0, 18.0]
        end
    end
end

const RETAINED_OFF = """
module EnzymeNotRetained
using Enzyme
Enzyme.Compiler.RetainDerivatives[] = false
f(v) = sum(abs2, v)
const WORKLOAD = Enzyme.gradient(Reverse, f, [1.0, 2.0])
Enzyme.Compiler.RetainDerivatives[] = true
end
"""

# The derivative looks for an array behind another object when it runs, by a search that Enzyme's JIT knows by name
# (repair `direct_object_search`).
const RETAINED_SEARCH = """
module EnzymeRetainedSearch
using Enzyme
function late(W, x)
    for i in eachindex(x)
        x[i] = 2 * x[i]
    end
    return sum(abs2, W)
end
behind(p, x) = late(p[1], x)
between(p, q) = late(p[1], q[1])
function raises(f, p, x)
    try
        Enzyme.autodiff(Reverse, Const(f), Active, Const(p), Duplicated(x, Enzyme.make_zero(x)))
    catch err
        err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        return true
    end
    return false
end
function searches()
    x = [1.0, 2.0]
    return (raises(behind, [[3.0]], x), raises(behind, [x], x), raises(between, [[3.0]], [x]), raises(between, [x], [x]))
end
const WORKLOAD = searches()
end
"""

# The derivative looks for an error of Enzyme that a `catch` took, by a search that Enzyme's JIT knows by name
# (repair `direct_error_search`).
const RETAINED_CATCH = """
module EnzymeRetainedCatch
using Enzyme
struct Writes
    w::Vector{Float64}
end
function (h::Writes)(x)
    return try
        h.w[1] = x
        h.w[1] * x
    catch
        -x
    end
end
recovers(x) = try
    x > 1 ? throw(ArgumentError("x")) : x^2
catch
    3 * x
end
function raises(h, x)
    try
        Enzyme.autodiff(Reverse, h, Active, Active(x))
    catch err
        err isa Enzyme.Compiler.EnzymeMutabilityException || rethrow()
        return true
    end
    return false
end
derivatives() = (
    Enzyme.autodiff(Reverse, Const(recovers), Active, Active(0.5))[1][1],
    Enzyme.autodiff(Reverse, Const(recovers), Active, Active(2.0))[1][1], raises(Writes([1.0]), 2.0),
)
const WORKLOAD = derivatives()
end
"""

@testset "a derivative linked from an image raises the error that a catch took" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedCatch.jl"), RETAINED_CATCH)
        code = """
        using Enzyme, EnzymeRetainedCatch
        found = EnzymeRetainedCatch.derivatives()
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(stats.compiled, " ", stats.materialized, " ", join(EnzymeRetainedCatch.WORKLOAD, " "), " ", join(found, " "))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields[3:end] == repeat(["1.0", "3.0", "true"], 2)
        ok && Enzyme.Compiler.retention_supported() && @test fields[1:2] == ["0", "2"]
    end
end

@testset "a derivative linked from an image looks for arrays behind objects" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedSearch.jl"), RETAINED_SEARCH)
        code = """
        using Enzyme, EnzymeRetainedSearch
        found = EnzymeRetainedSearch.searches()
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(stats.compiled, " ", stats.materialized, " ", join(EnzymeRetainedSearch.WORKLOAD, " "), " ", join(found, " "))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        ok && @test fields[3:end] == repeat(["false", "true"], 4)
        # Both functions have a derivative for arguments that share no memory, and one for those that do.
        ok && Enzyme.Compiler.retention_supported() && @test fields[1:2] == ["0", "4"]
    end
end

# findfirst on an ASCII character calls memchr, which on glibc resolves to an
# unnamed implementation selected for this CPU. Its exported name still resolves
# to that address, even though dladdr cannot recover the name from the address.
const RETAINED_FOREIGN = """
module EnzymeRetainedForeign
using Enzyme
f(x, s) = x * something(findfirst('a', s), 0)
rev(x, s) = autodiff(Reverse, f, Active, Active(x), Const(s))[1][1]
fwd(x, s) = autodiff(Forward, f, Duplicated(x, 1.0), Const(s))[1]
const WORKLOAD = (rev(2.0, "banana"), fwd(2.0, "banana"))
end
"""

# A record that a call takes by reference goes to the stack where the reverse pass does not read it
# (repair `unread_call_records`), and while an image is written its type is known by a name only.
const RETAINED_RECORD = """
module EnzymeRetainedRecord
using Enzyme
@noinline function gather!(out, x)
    for j in eachindex(out)
        out[j] = x[j]^2
    end
    return nothing
end
@noinline function rows!(rows, x, n)
    for i in eachindex(rows)
        gather!(rows[i], view(x, ((i - 1) * n + 1):(i * n)))
    end
    return nothing
end
function loss(x, rows, n)
    rows!(rows, x, n)
    s = 0.0
    for row in rows, r in row
        s += r
    end
    return s
end
function gradient!(dx, x, rows, drows, n)
    Enzyme.autodiff(Reverse, loss, Active, Duplicated(x, dx), Duplicated(rows, drows), Const(n))
    return nothing
end
function bytes(n)
    x = collect(1.0:(3n))
    dx = zero(x)
    rows = [zeros(n) for _ in 1:3]
    drows = [zeros(n) for _ in 1:3]
    gradient!(dx, x, rows, drows, n)
    fill!(dx, 0.0)
    foreach(Base.Fix2(fill!, 0.0), drows)
    allocated = @allocated gradient!(dx, x, rows, drows, n)
    return allocated, dx == 2 .* x
end
const WORKLOAD = bytes(2)
end
"""

@testset "a derivative linked from an image keeps call records on the stack" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedRecord.jl"), RETAINED_RECORD)
        code = """
        using Enzyme, EnzymeRetainedRecord
        allocated, correct = EnzymeRetainedRecord.bytes(5)
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(allocated, " ", correct, " ", stats.compiled, " ", stats.materialized)
        """
        ok, fields = run_child(load_path, code)
        @test ok
        @test fields[1:2] == ["0", "true"]
        Enzyme.Compiler.retention_supported() && @test fields[3:4] == ["0", "1"]
    end
end

@testset "retained foreign functions with unnamed implementations" begin
    if Enzyme.Compiler.retention_supported()
        C = Enzyme.Compiler
        @test C.foreign_address(UInt(0)) === nothing
        for symbol in ("memchr", "memset", "memcpy", "memmove", "memcmp", "malloc")
            ptr = C.LLVM.find_symbol(symbol)
            @test ptr != C_NULL
            foreign = C.foreign_address(UInt(ptr))
            @test foreign !== nothing
            if foreign !== nothing
                handle = C.Libdl.dlopen(foreign.library)
                try
                    @test C.Libdl.dlsym(handle, foreign.symbol) == ptr
                finally
                    C.Libdl.dlclose(handle)
                end
            end
            # A nearby address is not the entry point, even if dladdr attributes
            # it to the same function or shared library.
            @test C.foreign_address(UInt(ptr) + UInt(1)) === nothing
        end
    end
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedForeign.jl"), RETAINED_FOREIGN)
        code = """
        using Enzyme, EnzymeRetainedForeign
        for s in ("abc", "banana", "xyz", "λa", repeat("x", 4096) * "a")
            print(EnzymeRetainedForeign.rev(3.0, s), " ", EnzymeRetainedForeign.fwd(3.0, s), " ")
        end
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(stats.compiled, " ", stats.materialized, " ", isempty(stats.rejected), " ", isempty(stats.absent))
        """
        for _ in 1:2
            ok, fields = run_child(load_path, code)
            @test ok
            ok || continue
            @test parse.(Float64, fields[1:10]) == repeat([1.0, 2.0, 0.0, 3.0, 4097.0]; inner = 2)
            if Enzyme.Compiler.retention_supported()
                @test parse(Int, fields[11]) == 0
                @test parse(Int, fields[12]) == 2
                @test fields[13:14] == ["true", "true"]
            end
        end
    end
end

@testset "a package can keep its derivatives out of its image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeNotRetained.jl"), RETAINED_OFF)
        code = """
        using Enzyme, EnzymeNotRetained
        g = Enzyme.gradient(Reverse, EnzymeNotRetained.f, [3.0, 4.0, 5.0])[1]
        stats = Enzyme.Compiler.retained_derivative_stats()
        print(stats.compiled, " ", stats.materialized, " ", join(g, " "))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        @test parse(Int, fields[1]) == 1
        @test parse(Int, fields[2]) == 0
        @test parse.(Float64, fields[3:5]) == [6.0, 8.0, 10.0]
    end
end

# What `Enzyme.derivative_report` says about a derivative that a session links from an image.
# That session has no module to read, so the image carries what the scan of the compiled code
# found when the image was written. The same function defined in the session is compiled
# there, and its code makes the same calls on the paths that return. Code for an image names
# every address, and the paths that end in an error can come out arranged differently.
const RETAINED_REPORT = """
using Enzyme, EnzymeRetained
X = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0; 1.0 0.0 1.0; 0.0 1.0 0.0]
y = [1.0, 0.0, 1.0, 0.0, 1.0]
b = [1.0, 2.0, 3.0]
linked = Enzyme.derivative_report() do
    EnzymeRetained.least_squares_gradient(b, X, y)
end
session_least_squares(b, X, y) = 0.5 * sum(abs2, y .- X * b)
compiled = Enzyme.derivative_report() do
    db = zero(b)
    Enzyme.autodiff(Reverse, session_least_squares, Active, Duplicated(b, db), Const(X), Const(y))
    db
end
calls(d) = sort([(String(f.kind), f.callee, f.in_loop, something(f.bytes, -1), f.count) for f in d.findings if !f.throw_only])
l = only(linked.derivatives)
c = only(compiled.derivatives)
stats = Enzyme.Compiler.retained_derivative_stats()
print(
    stats.materialized, " ", l.origin, " ", c.origin, " ", l.findings !== nothing && !isempty(l.findings), " ",
    any(f -> f.kind === :gc_allocation && !f.throw_only, l.findings), " ",
    any(f -> occursin("gemv", f.callee) && !f.throw_only, l.findings), " ",
    calls(l) == calls(c), " ", linked.value == compiled.value, " ", Enzyme.Compiler.unrecorded_derivative_calls[],
)
"""

# A finding in a function called from two places names both, also when the derivative is
# linked from an image: the image keeps the call sites with the findings.
const RETAINED_SITES = """
module EnzymeRetainedSites
using Enzyme
@noinline function scaled(v, s)
    out = similar(v)
    @inbounds for i in eachindex(v)
        out[i] = s * v[i]
    end
    return out
end
function two_sites(x)
    a = scaled(x, 2.0)
    b = scaled(x, 3.0)
    return sum(a) + sum(b)
end
gradient_of(x) = Enzyme.gradient(Reverse, two_sites, x)[1]
const WORKLOAD = gradient_of([1.0, 2.0, 3.0])
end
"""

const RETAINED_SITES_REPORT = """
using Enzyme, EnzymeRetainedSites
report = Enzyme.derivative_report() do
    EnzymeRetainedSites.gradient_of([1.0, 2.0, 3.0])
end
d = only(report.derivatives)
sited = [f for f in d.findings if !f.throw_only && f.kind === :gc_allocation && !isempty(f.call_sites)]
lines = unique([[(site.frames[1].func, site.frames[1].line) for site in f.call_sites] for f in sited])
stats = Enzyme.Compiler.retained_derivative_stats()
print(
    stats.materialized, " ", d.origin, " ", !isempty(sited), " ", lines == [[(:two_sites, 11), (:two_sites, 12)]], " ",
    all(f -> last(f.frames).func === :scaled && length(Enzyme.call_chains(f)) == 2, sited), " ", report.value == [5.0, 5.0, 5.0],
)
"""

@testset "call sites in a report on a derivative linked from an image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetainedSites.jl"), RETAINED_SITES)
        retained = Enzyme.Compiler.retention_supported()
        ok, fields = run_child(load_path, RETAINED_SITES_REPORT)
        @test ok
        if ok
            @test fields == [retained ? "1" : "0", retained ? "image" : "compiled", "true", "true", "true", "true"]
        end
    end
end

@testset "a report on a derivative linked from an image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeRetained.jl"), RETAINED)
        retained = Enzyme.Compiler.retention_supported()
        for _ in 1:2
            ok, fields = run_child(load_path, RETAINED_REPORT)
            @test ok
            ok || continue
            @test length(fields) == 9
            length(fields) == 9 || continue
            @test fields[1] == (retained ? "1" : "0")
            @test fields[2] == (retained ? "image" : "compiled")
            @test fields[3] == "compiled"
            # The linked derivative has findings: an allocation and the BLAS product, by name.
            @test fields[4:6] == ["true", "true", "true"]
            # On returning paths they are the calls the same code makes when the session compiles it.
            @test fields[7] == "true"
            @test fields[8] == "true"
            @test fields[9] == "0"
        end
    end
end

# Which fields of a mutable struct are `const` or `@atomic` is in memory that has another
# address in every process. Code in an image must not hold that address (JuliaLang/julia#61590).
const FIELD_MARKS = """
module EnzymePrecompileFieldMarks
using Enzyme

mutable struct ConstFields
    const w::Float64
    const x::Vector{Float64}
    y::Float64
end
mutable struct AtomicField
    @atomic v::Float64
    y::Float64
end

# Julia takes the `const` fields of an object it sees constructed from the constructor call,
# not from the object, which the runtime writes to here. The barrier hides the object.
numbers(s) = fields(Base.inferencebarrier(s)::typeof(s))
fields(s::ConstFields) = (s.w, s.x..., s.y)
fields(s::AtomicField) = ((@atomic s.v), s.y)

const_fields() = ConstFields(2.0, [1.0, 2.0], 3.0)
atomic_field() = AtomicField(2.0, 3.0)

zeroed(s) = numbers(Enzyme.make_zero(s))
function zeroed!(s)
    Enzyme.make_zero!(s)
    return numbers(s)
end

function loss(s)
    t = deepcopy(s)
    return t.w * t.y * sum(abs2, t.x)
end
# The rule for `deepcopy` adds the copy's derivative to `ds`, field by field.
function copied(s)
    ds = ConstFields(0.0, zero(s.x), 0.0)
    Enzyme.autodiff(Reverse, loss, Active, Duplicated(s, ds))
    return numbers(ds)
end

const AT_BUILD = (
    zeroed(const_fields()), zeroed!(const_fields()),
    zeroed(atomic_field()), zeroed!(atomic_field()),
    copied(const_fields()),
)
end
"""

@testset "const and @atomic fields in a package image" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymePrecompileFieldMarks.jl"), FIELD_MARKS)
        # One child per call: where the code holds an old address, the child dies.
        for (call, expected) in (
                "zeroed(M.const_fields())" => zeros(4),
                "zeroed!(M.const_fields())" => zeros(4),
                "zeroed(M.atomic_field())" => zeros(2),
                "zeroed!(M.atomic_field())" => zeros(2),
                "copied(M.const_fields())" => [15.0, 12.0, 24.0, 10.0],
            )
            code = """
            using Enzyme, EnzymePrecompileFieldMarks
            const M = EnzymePrecompileFieldMarks
            print(join(M.$call, " "))
            """
            ok, fields = run_child(load_path, code)
            @test ok
            @test parse.(Float64, fields) == expected
        end
    end
end

# A derivative calls the code that prints an error message through Julia (see
# `error_only_callees.jl`), by a method instance that the image has to keep.
const ERROR_MESSAGES = """
module EnzymeErrorMessages
using Enzyme
struct Settings
    tolerance::Float64
    names::Vector{Symbol}
end
@noinline refuse(x, settings) = throw(ArgumentError("refused \$(x) of \$(typeof(x)) with \$(settings) and \$(axes(x))"))
loss(x, tolerance) = (length(x) == 3 || refuse(x, Settings(tolerance, [:a, :b])); tolerance * sum(abs2, x))
function gradient_of(x, tolerance)
    dx = zero(x)
    autodiff(Reverse, loss, Active, Duplicated(x, dx), Const(tolerance))
    return dx
end
const WORKLOAD = gradient_of([1.0, 2.0, 3.0], 0.5)
end
"""

@testset "a derivative from a package image raises an error with its message" begin
    precompile_test_harness() do load_path
        write(joinpath(load_path, "EnzymeErrorMessages.jl"), ERROR_MESSAGES)
        code = """
        using Enzyme, EnzymeErrorMessages
        const M = EnzymeErrorMessages
        raised(f) = try f(); "" catch err; sprint(showerror, err) end
        g = M.gradient_of([2.0, 3.0, 4.0], 1.5)
        same = raised(() -> M.gradient_of([1.0, 2.0], 1.5)) == raised(() -> M.loss([1.0, 2.0], 1.5))
        named = occursin("refused [1.0, 2.0] of Vector{Float64} with", raised(() -> M.gradient_of([1.0, 2.0], 1.5)))
        print(Enzyme.Compiler.retained_derivative_stats().compiled, " ", same, " ", named, " ", join(g, " "))
        """
        ok, fields = run_child(load_path, code)
        @test ok
        @test fields[1] == (Enzyme.Compiler.retention_supported() ? "0" : "1")
        @test fields[2:3] == ["true", "true"]
        @test parse.(Float64, fields[4:end]) == [6.0, 9.0, 12.0]
    end
end

# A generated function runs its generator in the world of its method's definition (Julia
# 1.12+), where a helper defined later in `Enzyme.jl` does not exist yet when Enzyme is loaded
# from source instead of from a package image. `runtime_iterate_rev` calls `vaEltypes` from
# its generator, and iterating a tuple of run-time length is what reaches it.
@testset "Enzyme loaded without a package image" begin
    code = """
    using Enzyme
    apply(v, f) = f(v)
    energy(t, v) = sum(b -> (b[1] - v[1])^2, t)
    closure(m) = v -> energy(Tuple(a for a in Base.inferencebarrier(m) if length(a) == 1), v)
    v = [0.3]
    dv = zero(v)
    autodiff(Reverse, apply, Active, Duplicated(v, dv), Const(closure(([0.8], [1.8], [1.0, 2.0]))))
    print(dv[1])
    """
    exec = String[arg for arg in Base.julia_cmd().exec if !ignores_pkgimages(arg)]
    push!(exec, "--compiled-modules=no")
    out = IOBuffer()
    err = IOBuffer()
    ok = success(
        pipeline(
            `$(Cmd(exec)) --project=$(Base.active_project()) --startup-file=no -e $code`;
            stdout = out, stderr = err,
        )
    )
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
    ok && @test parse(Float64, String(take!(out))) ≈ -4.0
end
