using Enzyme, Test
using Enzyme.Compiler: LLVM

# An array reloaded from a stack slot, such as the argument tuple of a vararg method, had
# elements of unknown type: libEnzyme keeps the element type of a pointer stored into the
# slot for the first element only, and nothing at all more than 500 bytes into the slot.
# It then took an integer stored into the array for a pointer and copied it into the
# shadow, also where it is the bits of a float (`slot_reload_layouts`). The caches here
# are read at a run-time index, which keeps the tuple on the stack on Julia 1.10.

const ABS_MASK = 0x7fffffffffffffff

# The bits of active floats, stored as integers.
function abs_bits!(dest, src, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = reinterpret(Float64, reinterpret(UInt64, a[i]) & ABS_MASK)
    end
    return nothing
end
# The bits of constant floats, with active data added to one element.
function abs_bits_const!(dest, src, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = reinterpret(Float64, reinterpret(UInt64, b[i]) & ABS_MASK)
    end
    @inbounds dest[2] += a[2]^2
    return nothing
end
# Integers, between two reloaded arrays of integers.
function low_bits!(dest, src, a, b)
    @inbounds for i in eachindex(dest)
        dest[i] = src[i] & 0xffff
    end
    return nothing
end

struct CacheKernel{F}
    f::F
end
function (k::CacheKernel)(a::Vector{Float64}, contexts::Vararg{Any, N}) where {N}
    caches = getfield(contexts, N)
    pack = getfield(contexts, 1)
    k.f(caches[pack[1]][], caches[pack[2]][], a, getfield(contexts, 2))
    return nothing
end

caches(xs...) = map(Ref, xs)

# Runs `f` into the second of three caches, which starts with the seed `w`. `npack` floats
# precede the caches in the slot. Returns the gradient in `a`, the two caches used, the
# shadow of the second, and what compilation printed.
function cache_gradient(mode, f, a, b, src, w, npack)
    da = zero(a)
    pack = (2, 3, ntuple(Float64, npack)...)
    c = caches(zero(w), zero(w), copy(src))
    dc = caches(zero(w), copy(w), zero(src))
    path, io = mktemp()
    try
        redirect_stderr(io) do
            autodiff(
                mode, Const(CacheKernel(f)), Const, Duplicated(a, da), Const(pack), Const(b), Duplicated(c, dc)
            )
        end
        flush(io)
        return da, c[2][], dc[2][], read(path, String)
    finally
        close(io)
        rm(path; force = true)
    end
end

@testset "integers stored into a reloaded cache, $label, $npack floats before it" for
    (label, mode) in ("static activity" => Reverse, "runtime activity" => set_runtime_activity(Reverse)),
        npack in (10, 100)

    a = [0.3, -1.0, 2.0, 0.6, -0.2]
    b = [0.1, -0.4, -1.0, 0.5, 0.3]
    w = [1.0, 2.0, 3.0, 4.0, 5.0]

    @testset "bits of active floats" begin
        da, out, dout, log = cache_gradient(mode, abs_bits!, copy(a), b, zero(w), w, npack)
        @test out == abs.(a)
        @test da ≈ w .* sign.(a)
        @test iszero(dout)
        @test !occursin("Cannot deduce type of store", log)
    end

    @testset "bits of constant floats" begin
        da, out, dout, log = cache_gradient(mode, abs_bits_const!, copy(a), b, zero(w), w, npack)
        @test out ≈ abs.(b) .+ [0, a[2]^2, 0, 0, 0]
        @test da ≈ [0, 2 * a[2] * w[2], 0, 0, 0]
        @test iszero(dout)
        @test !occursin("Cannot deduce type of store", log)
    end

    # The shadow of an array of integers is left alone.
    @testset "integers" begin
        seed = [10, 20, 30, 40, 50]
        da, out, dout, log = cache_gradient(mode, low_bits!, copy(a), b, [65537, 2, 3, 4, 5], seed, npack)
        @test out == [1, 2, 3, 4, 5]
        @test iszero(da)
        @test dout == seed
        @test !occursin("Cannot deduce type of store", log)
    end
end

@testset "Forward through a reloaded cache" begin
    a, da = [0.3, -1.0, 2.0], [1.0, 2.0, 3.0]
    c, dc = caches(zeros(3), zeros(3), zeros(3)), caches(zeros(3), ones(3), zeros(3))
    pack = (2, 3, ntuple(Float64, 100)...)
    autodiff(Forward, CacheKernel(abs_bits!), Const, Duplicated(a, da), Const(pack), Const(zeros(3)), Duplicated(c, dc))
    @test c[2][] == abs.(a)
    @test dc[2][] ≈ sign.(a) .* da
end

# Caches of two element types: the reload has no one layout, and each branch keeps its own.
function mixed_caches(a::Vector{Float64}, contexts::Vararg{Any, N}) where {N}
    cs = getfield(contexts, N)
    d = cs[getfield(contexts, 1)[1]][]
    if d isa Vector{Float64}
        @inbounds for i in eachindex(d)
            d[i] = reinterpret(Float64, reinterpret(UInt64, a[i]) & ABS_MASK) * a[i]
        end
    else
        @inbounds for i in eachindex(d)
            d[i] = i
        end
    end
    return nothing
end
@testset "caches of two element types" begin
    a, w, seed = [0.3, -1.0, 2.0], [1.0, 2.0, 3.0], [7, 8, 9]
    for pick in (1, 2)
        da = zero(a)
        c, dc = caches(zeros(3), zeros(Int, 3)), caches(copy(w), copy(seed))
        autodiff(
            Reverse, Const(mixed_caches), Const, Duplicated(a, da),
            Const((pick, ntuple(Float64, 10)...)), Duplicated(c, dc)
        )
        @test da ≈ (pick == 1 ? w .* 2 .* abs.(a) : zero(a))
        @test c[pick][] == (pick == 1 ? abs.(a) .* a : [1, 2, 3])
        @test dc[2][] == seed
    end
end

# The pass itself, on written-out functions. `%a`, `%b` hold a `Vector{Float64}`, `%i` a
# `Vector{Int}`, `%u` a `Union`, and `%any` an object of unknown type.
function layout_ir(typed_pointers::Bool)
    obj = typed_pointers ? "{} addrspace(10)*" : "ptr addrspace(10)"
    slot = typed_pointers ? "$obj*" : "ptr"
    # The field `idx` of `%s`, a slot of type `ty`.
    field(ty, idx) = "getelementptr inbounds $ty, $(typed_pointers ? "$ty*" : "ptr") %s, i64 0, $idx"
    tag(T, cc) = "\"enzymejl_parmtype\"=\"$(UInt(Enzyme.Compiler.unsafe_to_pointer(T)))\" " *
        "\"enzymejl_parmtype_ref\"=\"$(UInt(cc))\""
    ref = Enzyme.Compiler.GPUCompiler.MUT_REF
    args = join(
        (
            "$obj $(tag(Vector{Float64}, ref)) %a", "$obj $(tag(Vector{Float64}, ref)) %b",
            "$obj $(tag(Vector{Int}, ref)) %i", "$obj $(tag(Union{Vector{Float64}, Vector{Int}}, ref)) %u",
            "$obj %any", "i64 %n", "i1 %c",
        ), ", "
    )
    three = "{ i64, [3 x $obj] }"
    # Three stores into the array of `three`, then `body`.
    function indexed(name, vals, body)
        stores = join(
            (
                "%f$k = $(field(three, "i32 1, i64 $(k - 1)"))\n store $obj $v, $slot %f$k, align 8"
                    for (k, v) in enumerate(vals)
            ), "\n"
        )
        return "define $obj @$name($args) {\nentry:\n %s = alloca $three, align 8\n $stores\n $body\n}\n"
    end
    single(name, body) = "define $obj @$name($args) {\nentry:\n %s = alloca $obj, align 8\n $body\n}\n"
    load(ptr) = "%reload = load $obj, $slot $ptr, align 8\n ret $obj %reload"
    # Two stores into a slot of two references, and a load `%n` steps of type `step` from its start.
    flat(name, vals, step = obj) = """
    define $obj @$name($args) {
    entry:
     %s = alloca [2 x $obj], align 8
     %second = getelementptr inbounds $obj, $slot %s, i64 1
     store $obj $(vals[1]), $slot %s, align 8
     store $obj $(vals[2]), $slot %second, align 8
     %q = getelementptr inbounds $step, $slot %s, i64 %n
     $(load("%q"))
    }
    """
    # With typed pointers, such an address needs a cast of the slot first.
    flat_reads = typed_pointers ? () : (
            flat("flat", ("%a", "%b")),
            flat("flat_mixed", ("%a", "%i")),
            flat("flat_bytes", ("%a", "%b"), "i8"),
            indexed("flat_record", ("%a", "%b", "%a"), "%q = getelementptr $obj, $slot %s, i64 %n\n $(load("%q"))"),
        )
    at_n = "%p = $(field(three, "i32 1, i64 %n"))"
    # A bounds check that hands the slot to the error it raises.
    checked(before) = """
    $before
     br i1 %c, label %ok, label %oob
    oob:
     call void @raise($slot %f1)
     unreachable
    ok:
     $at_n
     $(load("%p"))"""
    return """
    target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-ni:10:11:12:13"
    declare void @opaque($slot)
    declare void @raise($slot) noreturn
    declare i32 @julia.except_enter() returns_twice
    """ * join(
        (
            single("one", "store $obj %a, $slot %s, align 8\n $(load("%s"))"),
            single("integers", "store $obj %i, $slot %s, align 8\n $(load("%s"))"),
            single("cleared", "store $obj null, $slot %s, align 8\n store $obj %a, $slot %s, align 8\n $(load("%s"))"),
            single("same_twice", "store $obj %a, $slot %s, align 8\n store $obj %b, $slot %s, align 8\n $(load("%s"))"),
            single("changing", "store $obj %a, $slot %s, align 8\n store $obj %i, $slot %s, align 8\n $(load("%s"))"),
            single("union", "store $obj %u, $slot %s, align 8\n $(load("%s"))"),
            single("unknown", "store $obj %any, $slot %s, align 8\n $(load("%s"))"),
            single("escaped", "store $obj %a, $slot %s, align 8\n call void @opaque($slot %s)\n $(load("%s"))"),
            indexed("indexed", ("%a", "%b", "%a"), "$at_n\n $(load("%p"))"),
            indexed("indexed_mixed", ("%a", "%b", "%i"), "$at_n\n $(load("%p"))"),
            indexed("indexed_unknown", ("%a", "%any", "%a"), "$at_n\n $(load("%p"))"),
            # The same walk one element further on: its last field is past the array.
            indexed(
                "indexed_shifted", ("%a", "%b", "%a"),
                "%q = getelementptr $obj, $slot %f1, i64 %n\n $(load("%q"))"
            ),
            indexed("checked", ("%a", "%b", "%a"), checked("")),
            indexed("caught", ("%a", "%b", "%a"), checked("%h = call i32 @julia.except_enter()")),
            flat_reads...,
        ), "\n"
    )
end

# The layout libEnzyme reads off `enzyme_type` for a reference to a `T`, as text.
function reference_layout(T, ctx, dl)
    tree = copy(Enzyme.Compiler.typetree(T, ctx, dl))
    Enzyme.Compiler.merge!(tree, Enzyme.Compiler.TypeTree(Enzyme.API.DT_Pointer, ctx))
    Enzyme.Compiler.only!(tree, -1)
    return string(Enzyme.Compiler.to_md(tree, ctx))
end

# The array type whose layout the pass attaches to each function's `%reload`, `nothing`
# where it attaches none, and how many loads it typed.
function attached_layouts()
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, layout_ir(LLVM.supports_typed_pointers(ctx)))
        LLVM.verify(mod)
        enzyme_ctx = Enzyme.Compiler.EnzymeContext(Base.get_world_counter())
        dl = string(mod.datalayout)
        seen = Enzyme.Compiler.TypeTreeTable()
        count = Enzyme.Compiler.type_slot_reload_layouts!(mod, enzyme_ctx, dl, ctx, seen)
        layouts = Dict(reference_layout(T, ctx, dl) => T for T in (Vector{Float64}, Vector{Int}))
        found = Dict{String, Any}()
        for f in mod.functions, bb in f.blocks, inst in bb.instructions
            inst.name == "reload" || continue
            found[f.name] = haskey(inst.metadata, "enzyme_type") ?
                layouts[string(inst.metadata["enzyme_type"])] : nothing
        end
        found, count
    end
end

@testset "Which reloads get the layout of the stored array" begin
    found, count = attached_layouts()
    opaque = haskey(found, "flat")
    @test opaque == (VERSION >= v"1.12-")
    typed = ("one", "cleared", "same_twice", "indexed", "checked", (opaque ? ("flat",) : ())...)
    @testset "$name" for name in typed
        @test found[name] === Vector{Float64}
    end
    @test found["integers"] === Vector{Int}
    # Two types over time, a `Union`, an object of unknown type, a slot other code may
    # write, a run-time index that can select fields of two types or whose range is not
    # known, and an error that the function may catch after the slot reached other code.
    # A run-time index from the start of the slot selects its elements only if the slot is
    # an array and the index counts them.
    @testset "$name" for name in (
            "changing", "union", "unknown", "escaped", "indexed_mixed",
            "indexed_unknown", "indexed_shifted", "caught",
            (opaque ? ("flat_mixed", "flat_bytes", "flat_record") : ())...,
        )
        @test found[name] === nothing
    end
    @test count == length(typed) + 1
end
