# Package an existing, verified library pair. This script never builds native code.
# Usage: julia --startup-file=no package.jl LIBRARY_DIRECTORY NATIVE_GIT_DIRECTORY OUTPUT_DIRECTORY
using Pkg.Artifacts, SHA, TOML

length(ARGS) == 3 || error("Expected LIBRARY_DIRECTORY NATIVE_GIT_DIRECTORY OUTPUT_DIRECTORY")
const LIBRARY_DIRECTORY, NATIVE_GIT_DIRECTORY, OUTPUT_DIRECTORY = abspath.(ARGS)
const BUNDLE = TOML.parsefile(joinpath(@__DIR__, "bundle.toml"))
const NAME = "libenzyme-$(BUNDLE["commit"])-llvm15-x86_64-linux-gnu"

function stage_bundle(root)
    directory = joinpath(root, BUNDLE["commit"], "llvm15")
    mkpath(directory)
    sums = String[]
    for name in sort!(collect(keys(BUNDLE["libraries"])))
        source = joinpath(LIBRARY_DIRECTORY, name)
        actual = bytes2hex(open(sha256, source))
        actual == BUNDLE["libraries"][name] || error("Unexpected bytes in $source")
        cp(source, joinpath(directory, name))
        push!(sums, "$actual  $name\n")
    end
    write(joinpath(directory, "SHA256SUMS"), join(sums))
    cp(joinpath(@__DIR__, "bundle.toml"), joinpath(directory, "BUILD_INFO.toml"))
    license = read(`git --git-dir=$NATIVE_GIT_DIRECTORY show $(BUNDLE["commit"]):LICENSE`, String)
    write(joinpath(directory, "LICENSE"), license)
    return nothing
end

mkpath(OUTPUT_DIRECTORY)
const TREE = create_artifact(stage_bundle)
const ARCHIVE = joinpath(OUTPUT_DIRECTORY, "$NAME.tar.gz")
ispath(ARCHIVE) && error("Refusing to overwrite $ARCHIVE")
const DIGEST = archive_artifact(TREE, ARCHIVE)
const URL = "https://github.com/nsiccha/Enzyme/releases/download/dogfood-$(BUNDLE["commit"])/$NAME.tar.gz"
bind_artifact!(joinpath(OUTPUT_DIRECTORY, "Artifacts.toml"), NAME, TREE; download_info = [(URL, DIGEST)], lazy = true, force = true)
println("ARCHIVE ", ARCHIVE)
println("SHA256 ", DIGEST)
println("TREE_SHA1 ", TREE)
