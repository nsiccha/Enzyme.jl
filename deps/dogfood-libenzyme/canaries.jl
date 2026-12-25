# Run in the consumer environment, in a new Julia process after install.jl.
using Enzyme, EnzymeCore, SHA, TOML, Test

include("enzymecore_source.jl")

quadratic(v) = sum(abs2, v)

function summed_running_max(x)
    m = -Inf
    s = 0.0
    for i in eachindex(x)
        m = ifelse(x[i] > m, x[i], m)
        s += m
    end
    return s
end

const SOURCE = normpath(joinpath(@__DIR__, "..", ".."))
const BUNDLE_FILE = VERSION.major == 1 && VERSION.minor == 13 ? "bundle-llvm20.toml" : "bundle.toml"
const SPEC = TOML.parsefile(joinpath(@__DIR__, BUNDLE_FILE))
const JLL = Enzyme.Compiler.Enzyme_jll

@testset "public libEnzyme provenance and derivatives" begin
    @test realpath(pkgdir(Enzyme)) == realpath(SOURCE)
    @test is_matching_enzymecore(pkgdir(EnzymeCore), SOURCE)
    @test Enzyme.dogfood_libenzyme().matches
    @test Enzyme.dogfood_libenzyme().declared == SPEC["commit"]
    for path in (JLL.libEnzyme_path, JLL.libEnzymeBCLoad_path)
        digest = bytes2hex(open(sha256, path))
        @test digest == SPEC["libraries"][basename(path)]
        @test basename(dirname(path)) == "llvm$(VersionNumber(SPEC["llvm"]).major)"
        @test basename(dirname(dirname(path))) == SPEC["commit"]
        println("LOADED_LIBRARY_SHA256 ", digest, " ", path)
    end
    control = Enzyme.gradient(Reverse, quadratic, [1.0, 2.0, 3.0])[1]
    @test control == [2.0, 4.0, 6.0]
    println("CANARY quadratic ", control)
    x = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 0.5, 7.0]
    before = copy(x)
    dx = zero(x)
    Enzyme.autodiff(Reverse, summed_running_max, Active, Duplicated(x, dx))
    @test dx == [1.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 1.0]
    @test x == before
    println("CANARY running_max ", dx)
end
println("PUBLIC_CANARIES_COMPLETE Julia=", VERSION, " LLVM=", Base.libllvm_version)
