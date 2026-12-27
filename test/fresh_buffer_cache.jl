using Enzyme, Test

@noinline function fresh_buffer_distance(x, m)
    total = zero(m)
    for i in eachindex(x)
        total += (x[i] - m)^2
    end
    return total
end

function fresh_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    scratch = zeros(length(x))
    for i in eachindex(x)
        scratch[i] = x[i] + m
    end
    return distance + sum(scratch)
end

# The scratch allocation follows the first call but precedes the second.
# Only the second reader needs the values from before the final fill.
function two_reader_buffer_loss(n, m)
    x = fill(2.0, n)
    a = fresh_buffer_distance(x, m)
    scratch = fill(3.0, n)
    b = fresh_buffer_distance(scratch, m)
    fill!(scratch, 0.0)
    return a + b + sum(scratch)
end

function overwritten_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    for i in eachindex(x)
        x[i] += 2.0
    end
    return distance + sum(x)
end

# The losses inspected here take a `Const` vector. With repair `const_origin_writes`
# `autodiff` uses the derivative compiled with `ConstArgsDisjoint` because the other
# arguments hold no memory. Inspect that derivative's IR.
fresh_buffer_ir(f, argtypes) = sprint() do io
    Enzyme.Compiler.enzyme_code_llvm(
        io, f, Active, argtypes;
        dump_module = true, second_stage = false, debuginfo = :none,
        ConstArgsDisjoint = const_origin_writes
    )
end

# On Julia 1.10 a split callee rereads x in reverse when nothing after the call
# can overwrite x, so its augmented forward pass has no tape to return. Where the
# loss only adds the result to others, libEnzyme may instead differentiate the
# call in one pass, after everything that follows it. That derivative rereads x
# too, and no augmented forward pass exists.
const tape_free_distance = r"define[^\n]*void @augmented_julia_fresh_buffer_distance_"
const augmented_distance = r"define[^\n]*@augmented_julia_fresh_buffer_distance_"
const distance_derivative = r"define[^\n]*@diffejulia_fresh_buffer_distance_"
rereads_distance(ir) = occursin(tape_free_distance, ir) ||
    (!occursin(augmented_distance, ir) && occursin(distance_derivative, ir))

# Julia 1.11 and later keep an array's elements in a Memory, which they merge
# with the shared empty Memory and, on Julia 1.13 or with bounds checks forced
# on, reload from the array header. libEnzyme follows writes into such new
# storage with repair `unexposed_memory_storage`. The losses that keep a tape
# with it write their arrays through calls Julia does not inline: the
# channels of `fresh_buffer_channels`, `_mapreducedim!` and a matrix product.
# The channels are tape-free, also without the repair, on Julia 1.12 with
# default bounds checks, and from Julia 1.13.2 on: the readout always, the
# doses with default bounds checks. Measured on Julia 1.12.7 and 1.13.1 to
# 1.13.4; other versions from 1.11 on skip the check.
const memory_repair = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:unexposed_memory_storage)
const forced_bounds = Base.JLOptions().check_bounds == 1
# With repair `const_origin_writes` (libEnzyme 1d733454), a later write of
# differentiable data cannot overwrite a Const input: `_mapreducedim!` fills
# its result with sums of active data, so the row sum keeps a tape only where
# its channels do. The fields fill a matrix with a constant and multiply
# through BLAS, writes that may still overwrite x. Measured on Julia 1.10.12,
# 1.12.7 and 1.13.1.
const const_origin_writes = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:const_origin_writes)
# With repair `const_origin_pointer_writes` as well, a later write through a pointer that
# activity analysis holds active cannot overwrite a Const input, whatever it stores.
const const_origin_pointer_writes = const_origin_writes &&
    Enzyme.has_dogfood_repair(:const_origin_pointer_writes)
const channel_losses = const_origin_writes ?
    (:doses_buffer_loss, :readout_buffer_loss, :rowsum_buffer_loss) :
    (:doses_buffer_loss, :readout_buffer_loss)
const call_written_losses = const_origin_writes ?
    (:second_field_loss, :structured_field_loss) :
    (:rowsum_buffer_loss, :second_field_loss, :structured_field_loss)

function channels_free(loss::Symbol)
    if const_origin_pointer_writes
        return loss !== :doses_buffer_loss || !forced_bounds
    end
    v"1.12-" <= VERSION < v"1.13-" && return !forced_bounds
    VERSION >= v"1.13.2" || return false
    loss === :readout_buffer_loss && return true
    return loss === :doses_buffer_loss && !forced_bounds
end

function tape_free_expected(loss::Symbol)
    VERSION < v"1.11-" && return true
    loss in channel_losses && return channels_free(loss)
    return memory_repair && !(loss in call_written_losses)
end

function test_tape_free(loss::Symbol, ir)
    return if VERSION < v"1.11-" || v"1.12-" <= VERSION < v"1.14-"
        @test rereads_distance(ir) broken = !tape_free_expected(loss)
    else
        @test_skip rereads_distance(ir)
    end
end

# `vec` of a fresh matrix after the call: Julia 1.10 fills a dims box and calls
# jl_reshape_array, which writes only the header it creates.
function reshaped_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    scratch = zeros(length(x), 1)
    for i in eachindex(x)
        scratch[i, 1] = x[i] + m
    end
    return distance + sum(vec(scratch))
end

# The same with x carried by a structured Const operand, which reaches the
# compiled function as a field of an aggregate argument.
function structured_buffer_loss(data, m)
    distance = fresh_buffer_distance(data.x, m)
    scratch = zeros(length(data.x), 1)
    for i in eachindex(data.x)
        scratch[i, 1] = data.x[i] + m
    end
    return distance + sum(vec(scratch))
end

# A broadcast after the call that allocates its output on each of its branches
# and merges the headers before writing through them.
function broadcast_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    a = zeros(length(x), 1)
    b = ones(length(x), 1)
    for i in eachindex(x)
        a[i, 1] = x[i] + m
    end
    return distance + sum(vec(a) .- vec(b))
end

# A genuine overwrite of the structured operand after the call.
function structured_overwrite_loss(data, m)
    distance = fresh_buffer_distance(data.x, m)
    for i in eachindex(data.x)
        data.x[i] += 2.0
    end
    return distance + sum(vec(reshape(data.x, :, 1)))
end

@testset "Fresh buffer writes preserve earlier reads" begin
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3])
        m = 0.2
        expected = 2sum(m .- x)
        @test autodiff(Reverse, fresh_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ expected + length(x)
        n = length(x)
        dm = autodiff(Reverse, two_reader_buffer_loss, Active, Const(n), Active(m))[1][2]
        @test dm ≈ 2n * ((m - 2.0) + (m - 3.0))
        # A genuine overwrite must retain the old values for the reverse pass.
        @test autodiff(Reverse, overwritten_buffer_loss, Active, Const(copy(x)), Active(m))[1][2] ≈ expected
    end

    ir = fresh_buffer_ir(fresh_buffer_loss, Tuple{Const{Vector{Float64}}, Active{Float64}})
    # The split callee rereads x in reverse, so its augmented forward pass has
    # no tape to return (on Julia 1.11 and later with the repair).
    test_tape_free(:fresh_buffer_loss, ir)
end

# The reader sees an inactive header, but the caller can still write the
# elements through a different pointer. Only x was checked for disjointness.
function scratch_reader_loss(x, m)
    scratch = fill(3.0, length(x))
    b = fresh_buffer_distance(scratch, m)
    fill!(scratch, 0.0)
    return b + sum(scratch)
end

# With just an integer length there is no Const input holding memory.
function scratch_reader_loss(n::Int, m)
    scratch = fill(3.0, n)
    b = fresh_buffer_distance(scratch, m)
    fill!(scratch, 0.0)
    return b + sum(scratch)
end

function two_reader_loss(x, m, ::Val{write}) where {write}
    a = fresh_buffer_distance(x, m)
    scratch = fill(3.0, length(x))
    b = fresh_buffer_distance(scratch, m)
    if write === :zero
        fill!(scratch, 0.0)
    elseif write === :partial
        isempty(scratch) || (scratch[1] = 0.0)
    elseif write === :nonzero
        fill!(scratch, -1.0)
    else
        copyto!(scratch, x)
    end
    return a + b + sum(scratch)
end

@testset "Reverse uses the scratch values seen by the reader" begin
    m = 0.2
    h = 1.0e-5
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3])
        expected = 2length(x) * (m - 3.0)
        for arg in (x, length(x))
            dm = autodiff(Reverse, scratch_reader_loss, Active, Const(arg), Active(m))[1][2]
            fd = (scratch_reader_loss(arg, m + h) - scratch_reader_loss(arg, m - h)) / (2h)
            @test dm ≈ expected
            @test dm ≈ fd atol = 1.0e-8
        end
        for write in (Val(:zero), Val(:partial), Val(:nonzero), Val(:copy))
            dm = autodiff(Reverse, two_reader_loss, Active, Const(x), Active(m), Const(write))[1][2]
            fd = (two_reader_loss(x, m + h, write) - two_reader_loss(x, m - h, write)) / (2h)
            @test dm ≈ expected + 2sum(m .- x)
            @test dm ≈ fd atol = 1.0e-8
        end
    end
end

@testset "Fresh boxes and reshapes after the call preserve earlier reads" begin
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3])
        m = 0.2
        expected = 2sum(m .- x) + length(x)
        @test autodiff(Reverse, reshaped_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ expected
        data = (; x)
        @test autodiff(Reverse, structured_buffer_loss, Active, Const(data), Active(m))[1][2] ≈ expected
        @test autodiff(Reverse, broadcast_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ expected
        # A genuine overwrite must retain the old values for the reverse pass.
        overwritten = (; x = copy(x))
        @test autodiff(Reverse, structured_overwrite_loss, Active, Const(overwritten), Active(m))[1][2] ≈
            expected - length(x)
        @test overwritten.x == x .+ 2.0
    end

    reshaped = fresh_buffer_ir(reshaped_buffer_loss, Tuple{Const{Vector{Float64}}, Active{Float64}})
    merged = fresh_buffer_ir(broadcast_buffer_loss, Tuple{Const{Vector{Float64}}, Active{Float64}})
    structured = fresh_buffer_ir(
        structured_buffer_loss,
        Tuple{Const{@NamedTuple{x::Vector{Float64}}}, Active{Float64}}
    )
    overwrite = fresh_buffer_ir(
        structured_overwrite_loss,
        Tuple{Const{@NamedTuple{x::Vector{Float64}}}, Active{Float64}}
    )
    @test !rereads_distance(overwrite)
    test_tape_free(:reshaped_buffer_loss, reshaped)
    test_tape_free(:structured_buffer_loss, structured)
    test_tape_free(:broadcast_buffer_loss, merged)
end

# Calls after the differentiated call that Julia does not inline, as a model
# kernel makes them: they read an earlier result and write only arrays they
# allocate, or the array an earlier such call returned.
@noinline fresh_buffer_doses(field, level) = exp.(field .+ permutedims(level))

@noinline function fresh_buffer_readout(field, channel)
    out = similar(field, size(field, 1))
    for i in eachindex(out)
        out[i] = field[i, channel[i]]
    end
    return out
end

@noinline function fresh_buffer_double!(y)
    for i in eachindex(y)
        y[i] *= 2
    end
    return y
end

function fresh_buffer_channels(x, m)
    field = zeros(length(x), 2)
    for i in eachindex(x)
        field[i, 1] = x[i] + m
        field[i, 2] = x[i] - m
    end
    return field
end

# A broadcast that allocates its own output (on Julia 1.10, on either branch).
function doses_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    return distance + sum(fresh_buffer_doses(fresh_buffer_channels(x, m), [0.1, -0.2]))
end

# A readout of chosen columns into an array from `similar`.
function readout_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    channel = [isodd(i) ? 1 : 2 for i in eachindex(x)]
    return distance + sum(fresh_buffer_readout(fresh_buffer_channels(x, m), channel))
end

# A reduction over dims: on Julia 1.10 reducedim_initarray splats tuples
# through Core._apply_iterate, and _mapreducedim! fills the array it returned.
function rowsum_buffer_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    return distance + sum(abs2, vec(sum(fresh_buffer_channels(x, m); dims = 2)))
end

# A later call that writes the operand itself.
function doubled_operand_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    return distance + sum(fresh_buffer_double!(x))
end

# A later call that writes an array allocated before the call. Its values
# depend on m, so with `const_origin_writes` the write cannot overwrite x.
function doubled_prior_loss(x, m)
    prior = x .+ m
    distance = fresh_buffer_distance(x, m)
    return distance + sum(fresh_buffer_double!(prior))
end

@noinline function fresh_buffer_fill!(y)
    for i in eachindex(y)
        y[i] = 1.0
    end
    return y
end

# The same call storing a constant instead. Const memory may hold a constant, so
# without repair `const_origin_pointer_writes` the store may overwrite x; with it,
# a store through `prior`, which activity analysis holds active, cannot reach x.
function filled_prior_loss(x, m)
    prior = x .+ m
    distance = fresh_buffer_distance(x, m)
    return distance + sum(fresh_buffer_fill!(prior))
end

@testset "Calls that write only new arrays after the call preserve earlier reads" begin
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3])
        m = 0.2
        d = 2sum(m .- x)
        doses = sum(exp.(x .+ m .+ 0.1) .- exp.(x .- m .- 0.2))
        readout = sum(isodd(i) ? 1.0 : -1.0 for i in eachindex(x); init = 0.0)
        @test autodiff(Reverse, doses_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ d + doses
        @test autodiff(Reverse, readout_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ d + readout
        # (x + m) + (x - m) does not depend on m.
        @test autodiff(Reverse, rowsum_buffer_loss, Active, Const(x), Active(m))[1][2] ≈ d
        @test autodiff(Reverse, doubled_prior_loss, Active, Const(x), Active(m))[1][2] ≈ d + 2length(x)
        @test autodiff(Reverse, filled_prior_loss, Active, Const(x), Active(m))[1][2] ≈ d
        # A genuine overwrite must retain the old values for the reverse pass.
        overwritten = copy(x)
        @test autodiff(Reverse, doubled_operand_loss, Active, Const(overwritten), Active(m))[1][2] ≈ d
        @test overwritten == 2 .* x
    end

    argtypes = Tuple{Const{Vector{Float64}}, Active{Float64}}
    @test !rereads_distance(fresh_buffer_ir(doubled_operand_loss, argtypes))
    filled_prior = fresh_buffer_ir(filled_prior_loss, argtypes)
    if const_origin_pointer_writes
        test_tape_free(:filled_prior_loss, filled_prior)
    else
        @test !rereads_distance(filled_prior)
    end
    doubled_prior = fresh_buffer_ir(doubled_prior_loss, argtypes)
    if const_origin_writes
        test_tape_free(:doubled_prior_loss, doubled_prior)
    else
        @test !rereads_distance(doubled_prior)
    end
    for loss in (doses_buffer_loss, readout_buffer_loss, rowsum_buffer_loss)
        test_tape_free(nameof(loss), fresh_buffer_ir(loss, argtypes))
    end
end

# Calls after the differentiated call that a model kernel makes for its other
# fields and readouts: they write only arrays they allocate, but through calls
# that write the arrays they are given (a matrix product filling the result
# through gemv! and BLAS), or by filling an array with arrays they compute
# collect. The product takes x itself: on Julia 1.12 with bounds checks,
# `reshape` of a Const array needs runtime activity whatever follows it.
@noinline fresh_buffer_mix(x) = fill(0.5, length(x), length(x)) * x

@noinline fresh_buffer_groups(y, groups) = [y[g] for g in groups]

# A second field evaluated after the first, as a kernel evaluates several.
function second_field_loss(x, m)
    distance = fresh_buffer_distance(x, m)
    return distance + sum(fresh_buffer_mix(x))
end

# The same with x carried by a structured Const operand, as a kernel receives
# its data arrays.
function structured_field_loss(data, m)
    distance = fresh_buffer_distance(data.x, m)
    return distance + sum(fresh_buffer_mix(data.x))
end

# A readout that groups an earlier result before summing each group.
function grouped_buffer_loss(x, m, groups)
    distance = fresh_buffer_distance(x, m)
    return distance + sum(sum, fresh_buffer_groups(exp.(x .+ m), groups); init = 0.0)
end

@testset "Calls that fill only new arrays through other calls preserve earlier reads" begin
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3], [0.4, -0.7, 1.3, 0.2, -1.1])
        m = 0.2
        d = 2sum(m .- x)
        @test autodiff(Reverse, second_field_loss, Active, Const(x), Active(m))[1][2] ≈ d
        @test autodiff(Reverse, structured_field_loss, Active, Const((; x)), Active(m))[1][2] ≈ d
        groups = [collect(i:2:length(x)) for i in 1:min(2, length(x))]
        grouped = sum(exp(x[i] + m) for g in groups for i in g; init = 0.0)
        @test autodiff(Reverse, grouped_buffer_loss, Active, Const(x), Active(m), Const(groups))[1][2] ≈
            d + grouped
    end

    argtypes = Tuple{Const{Vector{Float64}}, Active{Float64}}
    structured = Tuple{Const{@NamedTuple{x::Vector{Float64}}}, Active{Float64}}
    grouped = Tuple{Const{Vector{Float64}}, Active{Float64}, Const{Vector{Vector{Int}}}}
    test_tape_free(:second_field_loss, fresh_buffer_ir(second_field_loss, argtypes))
    test_tape_free(:structured_field_loss, fresh_buffer_ir(structured_field_loss, structured))
    test_tape_free(:grouped_buffer_loss, fresh_buffer_ir(grouped_buffer_loss, grouped))
end

# A fresh buffer allocated after either of two calls and passed to a later call
# that Julia does not inline, followed by many branches. libEnzyme asked whether
# that later call can run before the differentiated call with a walk that gave
# up after about 30 blocks and then answered yes, so in a large function the
# zeroing of the buffer counted as a write that may overwrite x, and x was
# taped (repair `fresh_buffer_large_function`). The branches only read the
# Const weights w.
@noinline fresh_buffer_head(y, n) = y[1:n]

macro fresh_buffer_branches(t, w, k)
    ex = Expr(:block)
    for i in 1:k
        push!(
            ex.args, :(
                if $(esc(w))[$i] > 0.0
                    $(esc(t)) += log($(esc(w))[$i])
                end
            )
        )
    end
    return ex
end

for (name, k) in ((:near_use_buffer_loss, 2), (:far_use_buffer_loss, 40))
    @eval function $name(x, m, w)
        distance = length(w) > length(x) ? fresh_buffer_distance(x, m) : fresh_buffer_distance(x, -m)
        scratch = zeros(length(x) + 1)
        for i in eachindex(x)
            scratch[i + 1] = x[i] + m
        end
        head = fresh_buffer_head(scratch, length(x))
        t = 0.0
        @fresh_buffer_branches t w $k
        return distance + sum(head) + t
    end
end

@testset "Fresh buffer writes preserve earlier reads in a large function" begin
    w = fill(2.0, 40)
    for x in (Float64[], [0.4], [0.4, -0.7, 1.3])
        m = 0.2
        expected = 2sum(m .- x) + max(length(x) - 1, 0)
        @test autodiff(Reverse, near_use_buffer_loss, Active, Const(x), Active(m), Const(w))[1][2] ≈ expected
        @test autodiff(Reverse, far_use_buffer_loss, Active, Const(x), Active(m), Const(w))[1][2] ≈ expected
    end

    argtypes = Tuple{Const{Vector{Float64}}, Active{Float64}, Const{Vector{Float64}}}
    test_tape_free(:near_use_buffer_loss, fresh_buffer_ir(near_use_buffer_loss, argtypes))
    test_tape_free(:far_use_buffer_loss, fresh_buffer_ir(far_use_buffer_loss, argtypes))
end
