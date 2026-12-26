using Enzyme, Test

# A combined Reverse derivative cuts its small caches out of chunks. The first chunk is in the
# derivative's own frame, so a derivative whose small caches fit takes none with `malloc`
# (repair `tape_frame_chunk`).

const TFC = Enzyme.Compiler
const TFC_IN_FRAME = TFC.tape_pool_supported()

# The reverse of each loop needs `s` from before each round: one cache of `length(x)` numbers.
@inline function tfc_horner(x)
    s = 1.0
    @inbounds for i in eachindex(x)
        s = s * x[i] + 1.0
    end
    return s
end
tfc_three(a, b, c) = tfc_horner(a) * tfc_horner(b) * tfc_horner(c)

function tfc_dhorner(x)
    before, s = similar(x), 1.0
    for i in eachindex(x)
        before[i] = s
        s = s * x[i] + 1.0
    end
    after = 1.0
    for i in reverse(eachindex(x))
        before[i] *= after
        after *= x[i]
    end
    return s, before
end

tfc_data(n, shift) = [0.7 + 0.2 * sin(i + shift) for i in 1:n]

# The same loop in a function that is not inlined, which takes its caches from the arena of its
# caller, once per column.
@noinline tfc_column(X, j) = tfc_horner(view(X, :, j))
function tfc_columns(X)
    t = 0.0
    for j in axes(X, 2)
        t += tfc_column(X, j)
    end
    return t
end

# The module of the derivative that `f` compiles, as it runs.
function tfc_running_ir(f, args...)
    path, io = mktemp()
    try
        redirect_stderr(io) do
            TFC.DumpPostOpt[] = true
            try
                autodiff(Reverse, f, Active, map(x -> Duplicated(x, zero(x)), args)...)
            finally
                TFC.DumpPostOpt[] = false
            end
        end
        close(io)
        return read(path, String)
    finally
        rm(path; force = true)
    end
end

function tfc_three_gradient!(ds, xs)
    foreach(d -> fill!(d, 0.0), ds)
    autodiff(Reverse, tfc_three, Active, map(Duplicated, xs, ds)...)
    return nothing
end

@testset "The first chunk of a tape arena is in the frame" begin
    ir = tfc_running_ir(tfc_three, tfc_data(3, 0), tfc_data(3, 1), tfc_data(3, 2))
    @test occursin(TFC.TAPE_ARENA_RESERVE, ir) || occursin(TFC.TAPE_SCOPE_RESERVE, ir)
    @test occursin("@$(TFC.TAPE_FRAME_RELEASE)(", ir) == TFC_IN_FRAME
    @test occursin("@$(TFC.TAPE_ARENA_RELEASE)(", ir) != TFC_IN_FRAME
end

# Caches that fit in the frame (256 bytes), that need a further chunk, and that get a chunk of
# their own (more than 4096 bytes), in every order. A chunk of its own is linked behind the
# current one, which may be the one in the frame.
@testset "Gradients with caches in the frame and beyond" begin
    lengths = (0, 1, 15, 32, 33, 300, 512, 513, 3000)
    data = Dict((n, k) => tfc_data(n, k) for n in lengths, k in 1:3)
    expected = Dict(key => tfc_dhorner(x) for (key, x) in data)
    right = true
    for na in lengths, nb in lengths, nc in lengths
        xs = (data[(na, 1)], data[(nb, 2)], data[(nc, 3)])
        ds = map(zero, xs)
        tfc_three_gradient!(ds, xs)
        (va, da), (vb, db), (vc, dc) = expected[(na, 1)], expected[(nb, 2)], expected[(nc, 3)]
        right &= isapprox(ds[1], da .* (vb * vc); rtol = 1.0e-12)
        right &= isapprox(ds[2], db .* (va * vc); rtol = 1.0e-12)
        right &= isapprox(ds[3], dc .* (va * vb); rtol = 1.0e-12)
    end
    @test right

    for (m, n) in ((1, 1), (4, 3), (10, 20), (40, 50), (600, 5))
        X = reshape(tfc_data(m * n, 4), m, n)
        dX = zero(X)
        autodiff(Reverse, tfc_columns, Active, Duplicated(X, dX))
        @test dX ≈ reduce(hcat, [tfc_dhorner(X[:, j])[2] for j in 1:n]) rtol = 1.0e-12
    end
end

@testset "Every chunk but the one in the frame is freed once" begin
    # Without the pool each chunk goes back to the C library, which aborts on a second `free`
    # and on one of an address in a frame. `mallinfo2` tells what stays allocated.
    lib = Sys.islinux() ? Base.Libc.Libdl.dlopen("libc.so.6"; throw_error = false) : nothing
    mallinfo2 = lib === nothing ? nothing : Base.Libc.Libdl.dlsym(lib, :mallinfo2; throw_error = false)
    in_use() = mallinfo2 === nothing ? 0 : Int(ccall(mallinfo2, NTuple{10, Csize_t}, ())[8])
    previous = TFC.tape_pool_limit!(0)
    try
        for ns in ((3, 3, 3), (20, 20, 20), (3, 3000, 3), (3000, 3, 300), (300, 3000, 3000))
            xs = ntuple(k -> tfc_data(ns[k], k), 3)
            ds = map(zero, xs)
            tfc_three_gradient!(ds, xs)
            @test (@allocated tfc_three_gradient!(ds, xs)) == 0
            before = in_use()
            for _ in 1:2000
                tfc_three_gradient!(ds, xs)
            end
            # One lost chunk per call would be at least 2000 * 272 bytes.
            @test in_use() - before < 200_000
        end
    finally
        TFC.tape_pool_limit!(previous)
    end
end

@testset "Gradients in many tasks keep their own chunk" begin
    xs = [tfc_data(n, 1) for n in 1:40]
    tasks = map(xs) do x
        Threads.@spawn begin
            ds = (zero(x), zero(x), zero(x))
            for _ in 1:50
                tfc_three_gradient!(ds, (x, x, x))
                yield()
            end
            ds[1]
        end
    end
    for (x, task) in zip(xs, tasks)
        v, d = tfc_dhorner(x)
        @test fetch(task) ≈ d .* v^2 rtol = 1.0e-12
    end
end

# What the pass makes of the state of an arena, in LLVM IR.
const TFC_TYPED_POINTERS = TFC.LLVM.version() < v"17"
function tfc_ir(ir::String)
    TFC_TYPED_POINTERS && return ir
    return replace(ir, r"(\{ i8\*, i64, i64 \}|i8\*|i8|i64)\*" => "ptr", "i8*" => "ptr")
end
const TFC_HEAD = """
declare i8* @malloc(i64)
declare void @free(i8*)
declare void @elsewhere({ i8*, i64, i64 }*)
define private i8* @__enzyme_caller_tape_reserve({ i8*, i64, i64 }* %arena, i64 %n) noinline {
entry:
  %p = call i8* @malloc(i64 %n)
  ret i8* %p
}
define private void @__enzyme_caller_tape_release({ i8*, i64, i64 }* %arena) noinline {
entry:
  %field = getelementptr inbounds { i8*, i64, i64 }, { i8*, i64, i64 }* %arena, i64 0, i32 0
  %p = load i8*, i8** %field
  call void @free(i8* %p)
  ret void
}
define internal void @callee({ i8*, i64, i64 }* %arena) {
entry:
  %p = call i8* @__enzyme_caller_tape_reserve({ i8*, i64, i64 }* %arena, i64 8)
  ret void
}
"""
const TFC_ZEROS = "  store { i8*, i64, i64 } zeroinitializer, { i8*, i64, i64 }* %arena\n"
const TFC_FIELDS = """
  %chunk = getelementptr inbounds { i8*, i64, i64 }, { i8*, i64, i64 }* %arena, i64 0, i32 0
  store i8* null, i8** %chunk
  %used = getelementptr inbounds { i8*, i64, i64 }, { i8*, i64, i64 }* %arena, i64 0, i32 1
  store i64 0, i64* %used
  %size = getelementptr inbounds { i8*, i64, i64 }, { i8*, i64, i64 }* %arena, i64 0, i32 2
  store i64 0, i64* %size
"""
tfc_body(start, more = "") = """
define void @d() {
entry:
  %arena = alloca { i8*, i64, i64 }
$start  %p = call i8* @__enzyme_caller_tape_reserve({ i8*, i64, i64 }* %arena, i64 8)
$more  call void @__enzyme_caller_tape_release({ i8*, i64, i64 }* %arena)
  ret void
}
"""

function tfc_pass(ir::String)
    return TFC.LLVM.Context() do _
        mod = parse(TFC.LLVM.Module, tfc_ir(TFC_HEAD * ir))
        try
            TFC.mark_tape_pool!(mod)
            changed = TFC.use_tape_frame_chunks!(mod)
            TFC.LLVM.verify(mod)
            return (; changed, ir = string(mod))
        finally
            TFC.LLVM.dispose(mod)
        end
    end
end

@testset "Which arenas start in the frame" begin
    if TFC_IN_FRAME
        callee = "  call void @callee({ i8*, i64, i64 }* %arena)\n"
        for start in (TFC_ZEROS, TFC_FIELDS), more in ("", callee)
            out = tfc_pass(tfc_body(start, more))
            @test out.changed
            @test occursin("call void @$(TFC.TAPE_FRAME_RELEASE)(", out.ir)
            @test !occursin("@$(TFC.TAPE_ARENA_RELEASE)(", out.ir)
            @test occursin("i64 $(TFC.TAPE_FRAME_CHUNK_BYTES), ", out.ir)
        end
    end
    # Not where the state starts otherwise, only in part or after a use, or where code not
    # known here may use it.
    partly = join(split(TFC_FIELDS, "\n")[1:4], "\n") * "\n"
    late = "  call void @callee({ i8*, i64, i64 }* %arena)\n"
    fields = split(TFC_FIELDS, "\n")
    between = join(fields[1:2], "\n") * "\n" * late * join(fields[3:6], "\n") * "\n"
    unknown = "  call void @elsewhere({ i8*, i64, i64 }* %arena)\n"
    for body in (tfc_body(""), tfc_body(partly), tfc_body(between), tfc_body(TFC_ZEROS, unknown))
        out = tfc_pass(body)
        @test !out.changed
        @test !occursin(TFC.TAPE_FRAME_RELEASE, out.ir)
    end
    # Nor where a function frees the chunks of an arena it was given.
    given = """
    define internal void @gives({ i8*, i64, i64 }* %arena) {
    entry:
      call void @__enzyme_caller_tape_release({ i8*, i64, i64 }* %arena)
      ret void
    }
    """
    @test !tfc_pass(given * tfc_body(TFC_ZEROS)).changed
end
