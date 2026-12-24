using Enzyme, Test
using Enzyme: LLVM

function retained_section_object(asm::String)
    LLVM.@dispose ctx = LLVM.Context() mod = LLVM.Module("retained_sections") begin
        mod.triple = LLVM.triple(Enzyme.Compiler.JIT.get_jit())
        push!(mod.inline_asm, asm)
        return Enzyme.Compiler.emit_retained_object(mod)
    end
end

@testset "Retained objects distinguish loaded bytes from ELF metadata" begin
    if Enzyme.Compiler.retention_supported()
        data = zeros(UInt8, 16)
        GC.@preserve data begin
            address = UInt(pointer(data))
            # A real mapped address makes these independent of address-space layout.
            metadata = retained_section_object(
                """
                .section .retained_metadata,"",@progbits
                .quad $address
                .text
                ret
                """
            )
            @test Enzyme.Compiler.address_in_object(metadata) === nothing

            # Section names are arbitrary: the flags, not a name whitelist, decide
            # whether bytes can become part of the linked code or data.
            loaded = retained_section_object(
                """
                .section .retained_data,"a",@progbits
                .byte 0x55
                .quad $address
                """
            )
            @test Enzyme.Compiler.address_in_object(loaded) == address

            code = retained_section_object(
                """
                .text
                movabsq \$$address, %rax
                ret
                """
            )
            @test Enzyme.Compiler.address_in_object(code) == address

            # NOBITS reserves storage but has no bytes at its file offset. Here that
            # offset belongs to metadata containing the address.
            bss = retained_section_object(
                """
                .section .retained_bss,"aw",@nobits
                .zero 16
                .section .retained_metadata,"",@progbits
                .quad $address
                """
            )
            @test Enzyme.Compiler.address_in_object(bss) === nothing

            # Two adjacent sections are separate loader allocations. A word must
            # fit entirely inside one section, even if their file bytes abut.
            low = join([Int((address >> (8 * i)) & 0xff) for i in 0:3], ",")
            high = join([Int((address >> (8 * i)) & 0xff) for i in 4:7], ",")
            boundary = retained_section_object(
                """
                .text
                .byte $low
                .section .retained_tail,"a",@progbits
                .byte $high
                """
            )
            @test Enzyme.Compiler.address_in_object(boundary) === nothing
        end
    end
end

function retained_module(f, ir::String)
    return LLVM.Context() do ctx
        mod = parse(LLVM.Module, ir)
        mod.triple = LLVM.triple(Enzyme.Compiler.JIT.get_jit())
        return f(mod)
    end
end

@testset "Small numbers side by side are not an address in a heap above 4 GiB" begin
    if Enzyme.Compiler.retention_supported()
        # As if the heap had grown to 64 GiB.
        heap = [(UInt(1) << 32, UInt(64) << 30)]
        in_heap(mod) = Enzyme.Compiler.address_in_constants(mod, heap)

        for ir in (
                # The bytes of each of these hold a number from 2^32 on, at some offset.
                "define <8 x i32> @f(<8 x i32> %x) {\n %y = add <8 x i32> %x, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n ret <8 x i32> %y\n}",
                "define <4 x i64> @f(<4 x i64> %x) {\n %y = add <4 x i64> %x, <i64 0, i64 1, i64 2, i64 3>\n ret <4 x i64> %y\n}",
                "@g = constant [4 x i32] [i32 123456, i32 1, i32 123456, i32 2]",
                # Two fields of 32 bits that LLVM stores as one number: (0, 1), (5, 2) and (-1, 3).
                "define i64 @f() {\n ret i64 4294967296\n}",
                "define i64 @f() {\n ret i64 8589934597\n}",
                "define i64 @f() {\n ret i64 17179869183\n}",
            )
            @test retained_module(in_heap, ir) === nothing
            object = retained_module(Enzyme.Compiler.emit_retained_object, ir)
            @test Enzyme.Compiler.address_in_object(object) === nothing
        end

        # A number of 64 bits that is an address there is one, wherever the module holds it.
        address = (UInt(6) << 30) + 0x1230
        number = string(Int(address))
        for ir in (
                "define i64 @f() {\n ret i64 $number\n}",
                "define <2 x i64> @f(<2 x i64> %x) {\n %y = add <2 x i64> %x, <i64 7, i64 $number>\n ret <2 x i64> %y\n}",
                "@g = constant { i32, [2 x i64] } { i32 1, [2 x i64] [i64 3, i64 $number] }",
                "@h = global i8 0\ndefine i64 @f() {\n ret i64 add (i64 ptrtoint (ptr @h to i64), i64 $number)\n}",
            )
            if LLVM.version() < v"17"
                ir = replace(ir, "(ptr @h" => "(i8* @h")
            end
            @test retained_module(in_heap, ir) === address
        end

        # Only the heap grows through those numbers: whatever else a process maps above 4 GiB
        # is far above, where the bytes of an object tell an address.
        starts = [parse(UInt, first(split(l, '-')); base = 16) for l in eachline("/proc/self/maps") if !endswith(l, "[heap]")]
        @test all(start -> start < UInt(1) << 32 || start >= Enzyme.Compiler.RETAINED_TELLING_ADDRESS, starts)
    end
end
