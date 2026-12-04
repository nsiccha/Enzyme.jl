using Enzyme, Test, Libdl
using Enzyme: LLVM, GPUCompiler

@testset "Foreign library names preserve dollar signs" begin
    mktempdir() do dir
        for leaf in ("plain", "with\$dollar\$suffix")
            library = joinpath(dir, leaf * "." * Libdl.dlext)
            # Julia caches lookup handles for the process lifetime. Windows cannot
            # remove a loaded DLL, so exercise its retained path without loading it.
            handle = if Sys.iswindows()
                nothing
            else
                cp(Libdl.dlpath(Base.libm_name), library; follow_symlinks = true)
                Libdl.dlopen(library)
            end
            try
                expected = handle === nothing ? nothing : Libdl.dlsym(handle, :cos)
                encoded = "ejlstr\$cos\$" * library
                if handle !== nothing
                    @test Enzyme.Compiler.JIT.fix_ptr_lookup(encoded) == expected
                    # The pointer form carries a C string, not an encoded library name.
                    GC.@preserve library begin
                        encoded_ptr = "ejlptr\$cos\$" * string(Int(pointer(library)))
                        @test Enzyme.Compiler.JIT.fix_ptr_lookup(encoded_ptr) == expected
                    end
                else
                    @test_skip Enzyme.Compiler.JIT.fix_ptr_lookup(encoded) == expected
                end

                if Enzyme.Compiler.HAS_GPUCOMPILER_2
                    LLVM.@dispose ctx = LLVM.Context() mod = LLVM.Module("foreign_names") begin
                        LLVM.Function(mod, encoded, LLVM.FunctionType(LLVM.DoubleType(), [LLVM.DoubleType()]))
                        symbols = Enzyme.Compiler.RetainedSymbols("retained_")
                        Enzyme.Compiler.finish_retained_module!(mod, symbols, GPUCompiler.Relocations(), String[])
                        @test length(symbols.foreign) == 1
                        name, foreign = only(symbols.foreign)
                        @test name == "retained_" * encoded
                        @test foreign.symbol == "cos"
                        @test foreign.library == library
                        if handle !== nothing
                            @test Enzyme.Compiler.JIT.fix_ptr_lookup("ejlstr\$" * foreign.symbol * "\$" * foreign.library) == expected
                        end
                    end
                end
            finally
                handle === nothing || Libdl.dlclose(handle)
            end
        end
    end
    @test Enzyme.Compiler.JIT.fix_ptr_lookup("ordinary_symbol") === nothing
end
