# Package an existing, verified library pair. This script never builds native code.
# Usage: julia --startup-file=no package.jl LIBRARY_DIRECTORY NATIVE_GIT_DIRECTORY OUTPUT_DIRECTORY [BUNDLE_FILE]
using Pkg.Artifacts, SHA, TOML

length(ARGS) in (3, 4) || error("Expected LIBRARY_DIRECTORY NATIVE_GIT_DIRECTORY OUTPUT_DIRECTORY [BUNDLE_FILE]")
const LIBRARY_DIRECTORY, NATIVE_GIT_DIRECTORY, OUTPUT_DIRECTORY = abspath.(ARGS[1:3])
const BUNDLE_FILE = length(ARGS) == 4 ? abspath(ARGS[4]) : joinpath(@__DIR__, "bundle.toml")
const BUNDLE = TOML.parsefile(BUNDLE_FILE)
const LLVM_MAJOR = VersionNumber(BUNDLE["llvm"]).major
const NAME = "libenzyme-$(BUNDLE["commit"])-llvm$LLVM_MAJOR-x86_64-linux-gnu"

# A published file must not name folders of the machine that built it.
function refuse_local_paths(path)
    found = unique!([m.match for m in eachmatch(r"/(?:home|Users)/[!-~]*"a, read(path, String))])
    isempty(found) && return nothing
    return error("$path names $(length(found)) local paths, such as $(first(found)). Build it with the current build.sh, which leaves them out.")
end

function stage_bundle(root)
    directory = joinpath(root, BUNDLE["commit"], "llvm$LLVM_MAJOR")
    mkpath(directory)
    sums = String[]
    for name in sort!(collect(keys(BUNDLE["libraries"])))
        source = joinpath(LIBRARY_DIRECTORY, name)
        actual = bytes2hex(open(sha256, source))
        actual == BUNDLE["libraries"][name] || error("Unexpected bytes in $source")
        refuse_local_paths(source)
        cp(source, joinpath(directory, name))
        push!(sums, "$actual  $name\n")
    end
    write(joinpath(directory, "SHA256SUMS"), join(sums))
    refuse_local_paths(BUNDLE_FILE)
    cp(BUNDLE_FILE, joinpath(directory, "BUILD_INFO.toml"))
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
