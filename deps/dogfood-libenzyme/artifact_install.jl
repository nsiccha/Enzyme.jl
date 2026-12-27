module DogfoodArtifact

using Pkg, Preferences, SHA, TOML
using Pkg.Artifacts
using Base.BinaryPlatforms: HostPlatform, arch, os, libc

include("enzymecore_source.jl")

const SOURCE = normpath(joinpath(@__DIR__, "..", ".."))
const ENZYME = Base.UUID("7da242da-08ed-463a-9acd-ee780be4f1d9")
const CORE = Base.UUID("f151be2c-9106-41f4-ab19-57ee4f262869")
const JLL = Base.UUID("7cc45869-7501-5eee-bdea-0790c847d4ef")

function select_bundle(;
        source = SOURCE, julia_version = VERSION,
        llvm_version = Base.libllvm_version, platform = HostPlatform(),
    )
    filename = julia_version.major == 1 && julia_version.minor == 13 ? "bundle-llvm20.toml" : "bundle.toml"
    spec = TOML.parsefile(joinpath(source, "deps", "dogfood-libenzyme", filename))
    declaration = TOML.parsefile(joinpath(source, "deps", "dogfood_libenzyme.toml"))
    declaration["commit"] == spec["commit"] && declaration["repository"] == spec["repository"] ||
        error("No public artifact for this checkout's declared libEnzyme build: $(declaration["commit"])")
    supported_julia = VersionNumber(spec["julia"])
    julia_version.major == supported_julia.major && julia_version.minor == supported_julia.minor &&
        llvm_version == VersionNumber(spec["llvm"]) &&
        arch(platform) == "x86_64" && os(platform) == "linux" && libc(platform) == "glibc" ||
        error("Public libEnzyme artifacts support official Julia 1.10 / LLVM 15.0.7 and Julia 1.13 / LLVM 20.1.8 on x86_64 Linux glibc (validated on Ubuntu 24.04)")
    return spec
end

llvm_major(spec) = VersionNumber(spec["llvm"]).major
artifact_name(spec) = "libenzyme-$(spec["commit"])-llvm$(llvm_major(spec))-x86_64-linux-gnu"

function verify_libraries(directory, spec)
    for (name, expected) in spec["libraries"]
        path = joinpath(directory, name)
        isfile(path) || error("Missing libEnzyme artifact library: $path")
        actual = bytes2hex(open(sha256, path))
        actual == expected || error("SHA256 mismatch for $path: expected $expected, got $actual")
    end
    return directory
end

function provision(spec; artifacts_toml = joinpath(@__DIR__, "Artifacts.toml"))
    name = artifact_name(spec)
    hash = artifact_hash(name, artifacts_toml)
    hash === nothing && error("No public artifact binding for $name")
    ensure_artifact_installed(name, artifacts_toml)
    # Verify existing cache entries and overrides too; a directory name is not proof.
    verify_artifact(hash; honor_overrides = true) || error("libEnzyme artifact tree hash mismatch: $hash")
    directory = joinpath(artifact_path(hash), spec["commit"], "llvm$(llvm_major(spec))")
    return verify_libraries(directory, spec)
end

"""
    root_artifact(environment, hash)

Keep the artifact `hash` installed for as long as `environment` exists. `Pkg.gc` deletes an
artifact unless a file that Pkg has on record names it. The environment names its libEnzyme
only in its preferences, which Pkg does not read, so this writes such a file beside them;
`bind_artifact!` puts it on record. The file has one entry: installing another build
releases the former one.
"""
function root_artifact(environment, hash)
    directory = mkpath(joinpath(environment, ".dogfood-libenzyme"))
    # The environment can be a directory of a repository.
    write(joinpath(directory, ".gitignore"), "*\n")
    bind_artifact!(joinpath(directory, "Artifacts.toml"), "libenzyme", hash; force = true)
    return nothing
end

function dependency_source(uuid)
    info = get(Pkg.dependencies(), uuid, nothing)
    info === nothing && return nothing
    return info.source !== nothing && isdir(info.source) ? info.source : nothing
end

describe_source(directory) = directory === nothing ? "no installed copy" : directory

function check_checkout(source)
    enzyme = dependency_source(ENZYME)
    enzyme !== nothing && realpath(enzyme) == realpath(source) || error(
        "Develop Enzyme from $source in the target environment before installing libEnzyme, ",
        "or run the installer of the Enzyme it uses. The environment has $(describe_source(enzyme))",
    )
    core = dependency_source(CORE)
    core !== nothing && is_matching_enzymecore(core, source) || error(
        "Develop EnzymeCore from $(joinpath(source, "lib", "EnzymeCore")) in the target environment ",
        "before installing libEnzyme, or add it by URL at the commit of Enzyme with ",
        "subdir=\"lib/EnzymeCore\". The environment has $(describe_source(core))",
    )
    return nothing
end

function install(environment; source = SOURCE, artifacts_toml = joinpath(@__DIR__, "Artifacts.toml"))
    spec = select_bundle(; source)
    isdir(environment) || error("Target environment does not exist: $environment")
    Pkg.activate(environment)
    check_checkout(source)
    directory = provision(spec; artifacts_toml)
    root_artifact(dirname(Base.active_project()), artifact_hash(artifact_name(spec), artifacts_toml))
    Preferences.set_preferences!(
        (JLL, "Enzyme_jll"),
        "libEnzyme_path" => joinpath(directory, "libEnzyme-$(llvm_major(spec)).so"),
        "libEnzymeBCLoad_path" => joinpath(directory, "libEnzymeBCLoad-$(llvm_major(spec)).so");
        force = true,
    )
    println("LIBENZYME_ARTIFACT ", spec["commit"], " ", directory)
    for name in sort!(collect(keys(spec["libraries"])))
        println("LIBRARY_SHA256 ", spec["libraries"][name], " ", name)
    end
    println("Preferences installed in ", Base.active_project(), "; start a new Julia process before importing Enzyme.")
    return directory
end

end
