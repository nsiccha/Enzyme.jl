using Enzyme, Test
using Enzyme.Compiler: LLVM

# The slot of a union holds an integer on one path and a `Float64` on another. Where the integer is smaller, a
# loop carried the other bytes of an earlier `Float64` on, in an integer of odd width
# (src/compiler/started_slots.jl).

@inline eu_column(x, c) = c == 1 ? x[1] : x[2]
@noinline function eu_squares(x, columns, offsets)
    total = 0.0
    for c in columns
        total += (eu_column(x, c) - offsets[c])^2
    end
    return total
end
@noinline function eu_products(x, columns, offsets)
    total = 0.0
    for c in columns
        total += eu_column(x, c) * offsets[c]
    end
    return total
end
# The numbers are read in the loop.
@noinline function eu_rows(rows, columns, offsets)
    total = 0.0
    for i in eachindex(rows, columns)
        total += eu_column(rows[i], columns[i]) * offsets[columns[i]]
    end
    return total
end
eu_loss(f::F, x, columns, offsets) where {F} = f(x, columns, offsets)

const EU_COLUMNS = (Int[], [1], [2], [1, 2, 2, 1, 2], [2, 1, 1, 2, 1])

@testset "A smaller integer beside a Float64 in a loop, $T" for T in (Int8, UInt16, Int32)
    x = (T(3), 3.25)
    offsets = [0.5, 1.0]
    for columns in EU_COLUMNS
        n1, n2 = count(==(1), columns), count(==(2), columns)
        doffsets = zero(offsets)
        grad, result = autodiff(
            ReverseWithPrimal, eu_loss, Active, Const(eu_squares), Active(x), Const(columns), Duplicated(offsets, doffsets),
        )
        @test result == 2.5^2 * n1 + 2.25^2 * n2
        @test grad[2] == (0, 4.5 * n2)
        @test doffsets == [-5.0 * n1, -4.5 * n2]
        tangent, = autodiff(
            Forward, eu_loss, Const(eu_squares), Duplicated(x, (T(0), 2.0)), Const(columns), Duplicated(offsets, [1.0, 10.0]),
        )
        @test tangent == -5.0 * n1 + 4.5 * (2.0 - 10.0) * n2
    end
end

@testset "A product that needs the number again in Reverse" begin
    x = (Int8(-2), 3.25)
    offsets = [0.5, 1.5]
    for columns in EU_COLUMNS
        n1, n2 = count(==(1), columns), count(==(2), columns)
        doffsets = zero(offsets)
        grad, result = autodiff(
            ReverseWithPrimal, eu_loss, Active, Const(eu_products), Active(x), Const(columns), Duplicated(offsets, doffsets),
        )
        @test result == -1.0 * n1 + 4.875 * n2
        @test grad[2] == (0, 1.5 * n2)
        @test doffsets == [-2.0 * n1, 3.25 * n2]
    end
end

@testset "Numbers that are read in the loop" begin
    for columns in EU_COLUMNS
        rows = [(Int8(i), i + 0.25) for i in eachindex(columns)]
        drows = [(Int8(0), 0.0) for _ in columns]
        offsets = [0.5, 1.5]
        doffsets = zero(offsets)
        _, result = autodiff(
            ReverseWithPrimal, eu_loss, Active, Const(eu_rows), Duplicated(rows, drows), Const(columns), Duplicated(offsets, doffsets),
        )
        @test result == sum(eu_column(rows[i], c) * offsets[c] for (i, c) in pairs(columns); init = 0.0)
        @test last.(drows) == [c == 2 ? 1.5 : 0.0 for c in columns]
        @test doffsets == [sum(Float64(eu_column(rows[i], c)) for (i, c) in pairs(columns) if c == k; init = 0.0) for k in 1:2]
    end
end

# `first` and `second` are the two stores; `bytes` is what the mark covers.
eu_slot(first, second; bytes = -1, slot = "i64") = """
declare void @llvm.lifetime.start.p0i8(i64, i8*)
define i64 @f(i1 %c, i8 %small, i64 %large) {
entry:
    %slot = alloca $slot, align 8
    %wide = bitcast $slot* %slot to i64*
    %address = bitcast $slot* %slot to i8*
    br i1 %c, label %one, label %two
one:
    call void @llvm.lifetime.start.p0i8(i64 $bytes, i8* %address)
    $first
    br label %read
two:
    call void @llvm.lifetime.start.p0i8(i64 $bytes, i8* %address)
    $second
    br label %read
read:
    %result = load i64, i64* %wide, align 8
    ret i64 %result
}
"""

# The same with opaque pointers.
eu_opaque(source) = replace(source, r"(i8|i64|\[\d x i\d+\])\*" => "ptr", "p0i8" => "p0")

function eu_emptied(source)
    return LLVM.Context() do ctx
        text = LLVM.version() >= v"17" ? eu_opaque(source) : source
        mod = parse(LLVM.Module, text)
        count = Enzyme.Compiler.empty_started_slots!(mod)
        LLVM.verify(mod)
        stores = [string(inst) for bb in mod.functions["f"].blocks for inst in bb.instructions if inst isa LLVM.StoreInst]
        return count, length(stores), Base.count(contains("undef"), stores)
    end
end

@testset "Which slots are emptied" begin
    small = "store i8 %small, i8* %address, align 8"
    large = "store i64 %large, i64* %wide, align 8"
    @test eu_emptied(eu_slot(small, large)) == (2, 4, 2)
    @test eu_emptied(eu_slot(small, large; slot = "[8 x i8]")) == (2, 4, 2)
    @test eu_emptied(eu_slot(small, large; slot = "[2 x i64]")) == (2, 4, 2)
    @test eu_emptied(eu_slot(small, large; bytes = 8)) == (2, 4, 2)
    # Every member fills the slot, or the mark covers a part of it.
    @test eu_emptied(eu_slot(large, large)) == (0, 2, 0)
    @test eu_emptied(eu_slot(small, large; bytes = 4)) == (0, 2, 0)
end

@testset "A number put together from its own parts" begin
    for (low, high, joined) in (
            ("zext i8 %byte to i64", "and i64 %x, -256", true),
            ("and i64 %x, 255", "and i64 %x, -256", true),
            ("zext i8 %byte to i64", "shl i64 %shifted, 8", true),
            ("zext i8 %byte to i64", "shl i64 %rest, 8", true),
            # A bit is missing, or a part is that of another number.
            ("zext i8 %byte to i64", "and i64 %x, -512", false),
            ("zext i8 %byte to i64", "shl i64 %shifted, 9", false),
            ("zext i8 %byte to i64", "and i64 %y, -256", false),
            ("zext i8 %other to i64", "and i64 %x, -256", false),
        )
        LLVM.Context() do ctx
            mod = parse(
                LLVM.Module, """
                define i64 @f(i64 %x, i64 %y, i8 %other) {
                    %byte = trunc i64 %x to i8
                    %shifted = lshr i64 %x, 8
                    %cut = trunc i64 %shifted to i56
                    %rest = zext i56 %cut to i64
                    %low = $low
                    %high = $high
                    %number = or i64 %high, %low
                    ret i64 %number
                }
                """
            )
            fn = mod.functions["f"]
            number = only(inst for inst in LLVM.instructions(LLVM.entry(fn)) if inst.name == "number")
            @test Enzyme.Compiler.joined_number(number) == (joined ? LLVM.parameters(fn)[1] : number)
        end
    end
end
