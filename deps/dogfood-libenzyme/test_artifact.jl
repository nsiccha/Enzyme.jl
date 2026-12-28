# Run with --project=deps/dogfood-libenzyme, after instantiating that environment.
using Test, TOML, SHA, Pkg, Dates
using Base.BinaryPlatforms: Platform
include("artifact_install.jl")
using .DogfoodArtifact
include("local_paths.jl")

@testset "Public packages and ARM64 installations must omit local paths" begin
    mktemp() do path, io
        close(io)
        write(path, "enzyme/Enzyme.cpp\0build/generated.h\0llvm/include")
        @test isnothing(refuse_local_paths(path, "/work/source", "/tools/llvm"))
        for root in ("/home/example", "/Users/example", "/work/source", "/tools/llvm")
            write(path, UInt8[0x00, 0xff], root, "/header.h\0")
            @test_throws "local build path" refuse_local_paths(path, "/work/source", "/tools/llvm")
        end
    end
end

# An environment whose manifest names these two package directories, without resolving
# Enzyme's dependencies.
function write_environment(directory, enzyme, core)
    mkpath(directory)
    write(
        joinpath(directory, "Project.toml"),
        "[deps]\nEnzyme = \"$(DogfoodArtifact.ENZYME)\"\nEnzymeCore = \"$(DogfoodArtifact.CORE)\"\n",
    )
    entry(uuid, path) = Any[Dict{String, Any}("uuid" => string(uuid), "version" => "0.0.1", "path" => path)]
    manifest = Dict{String, Any}(
        "julia_version" => string(VERSION), "manifest_format" => "2.0",
        "deps" => Dict{String, Any}(
            "Enzyme" => entry(DogfoodArtifact.ENZYME, enzyme),
            "EnzymeCore" => entry(DogfoodArtifact.CORE, core),
        ),
    )
    open(io -> TOML.print(io, manifest), joinpath(directory, "Manifest.toml"), "w")
    return directory
end

function check_environment(directory, source)
    project = Base.active_project()
    Pkg.activate(directory; io = devnull)
    return try
        DogfoodArtifact.check_checkout(source)
    finally
        Pkg.activate(dirname(project); io = devnull)
    end
end

@testset "source checks of the target environment" begin
    mktempdir() do root
        checkout_core = joinpath(DogfoodArtifact.SOURCE, "lib", "EnzymeCore")
        source = joinpath(root, "Enzyme")
        core = joinpath(source, "lib", "EnzymeCore")
        mkpath(dirname(core))
        cp(checkout_core, core)
        # Pkg installs a package added by URL in a directory of its own.
        separate = joinpath(root, "EnzymeCore")
        cp(checkout_core, separate)
        chmod(separate, 0o755; recursive = true)
        environment = joinpath(root, "environment")
        @test check_environment(write_environment(environment, source, core), source) === nothing
        @test check_environment(write_environment(environment, source, separate), source) === nothing
        @test_throws "Develop Enzyme from" check_environment(write_environment(environment, separate, core), source)
        extra = joinpath(separate, "src", "extra.jl")
        write(extra, "")
        @test_throws "Develop EnzymeCore from" check_environment(write_environment(environment, source, separate), source)
        rm(extra)
        open(io -> write(io, "\n"), joinpath(separate, "src", "EnzymeCore.jl"), "a")
        @test_throws "Develop EnzymeCore from" check_environment(write_environment(environment, source, separate), source)
        @test_throws "no installed copy" check_environment(write_environment(environment, source, joinpath(root, "absent")), source)
    end
end

@testset "the installer writes nothing beside itself" begin
    mktempdir() do root
        deps = joinpath(root, "Enzyme", "deps")
        installer = joinpath(deps, "dogfood-libenzyme")
        mkpath(installer)
        cp(joinpath(@__DIR__, "..", "dogfood_libenzyme.toml"), joinpath(deps, "dogfood_libenzyme.toml"))
        for name in ("Artifacts.toml", "Project.toml", "install.jl", "artifact_install.jl", "enzymecore_source.jl", "bundle.toml", "bundle-llvm20.toml")
            cp(joinpath(@__DIR__, name), joinpath(installer, name))
        end
        before = sort!(readdir(installer))
        environment = joinpath(root, "environment")
        mkpath(environment)
        write(joinpath(environment, "Project.toml"), "[deps]\n")
        # Once in a writable directory, where a write leaves a file, and once in a read-only
        # one, where it fails. Without Enzyme in the environment the installer stops at its
        # source check, after the step that used to write here.
        for mode in (0o755, 0o555)
            chmod(installer, mode)
            try
                command = `$(Base.julia_cmd()) --startup-file=no $(joinpath(installer, "install.jl")) $environment`
                log = joinpath(root, "install.log")
                @test !success(pipeline(command; stdout = log, stderr = log))
                @test occursin("Develop Enzyme from", read(log, String))
                @test sort!(readdir(installer)) == before
            finally
                chmod(installer, 0o755)
            end
        end
    end
end

# Write the source files that `install` reads, declaring a libEnzyme build of small
# text files, with that build in the first depot. Returns the build's artifact hash.
function write_source(source, commit)
    declaration = "commit = \"$commit\"\nrepository = \"fixture\"\n"
    installer = mkpath(joinpath(source, "deps", "dogfood-libenzyme"))
    write(joinpath(source, "deps", "dogfood_libenzyme.toml"), declaration)
    bundle = VERSION.minor == 13 ? "bundle-llvm20.toml" : "bundle.toml"
    spec = TOML.parsefile(joinpath(@__DIR__, bundle))
    merge!(spec, Dict("commit" => commit, "repository" => "fixture"))
    spec["libraries"] = Dict(name => bytes2hex(sha256("$commit $name")) for name in keys(spec["libraries"]))
    open(io -> TOML.print(io, spec), joinpath(installer, bundle), "w")
    hash = Pkg.Artifacts.create_artifact() do root
        directory = mkpath(joinpath(root, commit, "llvm$(DogfoodArtifact.llvm_major(spec))"))
        for name in keys(spec["libraries"])
            write(joinpath(directory, name), "$commit $name")
        end
    end
    metadata = Dict(DogfoodArtifact.artifact_name(spec) => Dict("git-tree-sha1" => string(hash), "lazy" => true))
    open(io -> TOML.print(io, metadata), joinpath(installer, "Artifacts.toml"), "w")
    return hash
end

function install_fixture(environment, source)
    project = Base.active_project()
    return try
        DogfoodArtifact.install(environment; source, artifacts_toml = joinpath(source, "deps", "dogfood-libenzyme", "Artifacts.toml"))
    finally
        Pkg.activate(dirname(project); io = devnull)
    end
end

function collect_depot(depot)
    # `Pkg.gc` collects the first depot, which must never be the user's here.
    first(DEPOT_PATH) == depot || error("Refusing to collect $(first(DEPOT_PATH))")
    # Julia 1.13 deletes at once and warns about the delay.
    return VERSION < v"1.13-" ? Pkg.gc(; collect_delay = Day(0), io = devnull) : Pkg.gc(; io = devnull)
end

@testset "Pkg.gc keeps the installed build while its environment exists" begin
    mktempdir() do root
        root = realpath(root)
        depot = mkpath(joinpath(root, "depot"))
        pushfirst!(DEPOT_PATH, depot)
        try
            source = joinpath(root, "Enzyme")
            core = joinpath(source, "lib", "EnzymeCore")
            mkpath(dirname(core))
            cp(joinpath(DogfoodArtifact.SOURCE, "lib", "EnzymeCore"), core)
            environment = write_environment(joinpath(root, "environment"), source, core)
            installed(hash) = isdir(joinpath(depot, "artifacts", string(hash)))

            unused = write_source(joinpath(root, "unused"), repeat("0", 40))
            first_build = write_source(source, repeat("1", 40))
            directory = install_fixture(environment, source)
            collect_depot(depot)
            @test !installed(unused)
            @test installed(first_build)
            preferences = TOML.parsefile(joinpath(environment, "LocalPreferences.toml"))["Enzyme_jll"]
            @test dirname(preferences["libEnzyme_path"]) == directory
            @test isfile(preferences["libEnzyme_path"])
            @test read(joinpath(environment, ".dogfood-libenzyme", ".gitignore"), String) == "*\n"

            second_build = write_source(source, repeat("2", 40))
            install_fixture(environment, source)
            collect_depot(depot)
            @test !installed(first_build)
            @test installed(second_build)

            rm(environment; recursive = true)
            collect_depot(depot)
            @test !installed(second_build)
        finally
            popfirst!(DEPOT_PATH)
        end
    end
end

@testset "public artifact selection and integrity" begin
    spec = DogfoodArtifact.select_bundle()
    llvm15 = DogfoodArtifact.select_bundle(; julia_version = v"1.10.13", llvm_version = v"15.0.7")
    llvm20 = DogfoodArtifact.select_bundle(; julia_version = v"1.13.4", llvm_version = v"20.1.8")
    @test endswith(DogfoodArtifact.artifact_name(llvm15), "-llvm15-x86_64-linux-gnu")
    @test endswith(DogfoodArtifact.artifact_name(llvm20), "-llvm20-x86_64-linux-gnu")
    @test haskey(llvm20["libraries"], "libEnzyme-20.so")
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; julia_version = v"1.13.4", llvm_version = v"15.0.7")
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; julia_version = v"1.10.13", llvm_version = v"20.1.8")
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; llvm_version = v"18.1.7")
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; julia_version = v"1.12.0")
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; platform = Platform("aarch64", "linux"))
    @test_throws "official Julia 1.10" DogfoodArtifact.select_bundle(; platform = Platform("x86_64", "linux"; libc = "musl"))
    mktempdir() do directory
        mkpath(joinpath(directory, "deps", "dogfood-libenzyme"))
        cp(joinpath(@__DIR__, "bundle.toml"), joinpath(directory, "deps", "dogfood-libenzyme", "bundle.toml"))
        cp(joinpath(@__DIR__, "bundle-llvm20.toml"), joinpath(directory, "deps", "dogfood-libenzyme", "bundle-llvm20.toml"))
        write(joinpath(directory, "deps", "dogfood_libenzyme.toml"), "commit = \"$(repeat("0", 40))\"\nrepository = \"$(spec["repository"])\"\n")
        @test_throws "No public artifact" DogfoodArtifact.select_bundle(; source = directory)
    end
    mktempdir() do directory
        for name in keys(spec["libraries"])
            write(joinpath(directory, name), "corrupt library")
        end
        @test_throws "SHA256 mismatch" DogfoodArtifact.verify_libraries(directory, spec)
    end
    mktempdir() do directory
        write(joinpath(directory, "Project.toml"), "[deps]\n")
        preferences = joinpath(directory, "LocalPreferences.toml")
        original = "[OtherPackage]\nsetting = 17\n[Enzyme_jll]\nlibEnzyme_path = \"existing\"\n"
        write(preferences, original)
        @test_throws "Develop Enzyme" DogfoodArtifact.install(directory)
        @test read(preferences, String) == original
    end
    # Corruption of an already cached artifact must not bypass verification.
    mktempdir() do directory
        hash = Pkg.Artifacts.create_artifact() do root
            write(joinpath(root, "fixture"), basename(directory))
        end
        try
            fixture = joinpath(Pkg.Artifacts.artifact_path(hash), "fixture")
            chmod(fixture, 0o644)
            write(fixture, "corrupted cache entry")
            toml = joinpath(directory, "Artifacts.toml")
            Pkg.Artifacts.bind_artifact!(toml, DogfoodArtifact.artifact_name(spec), hash)
            @test_throws "tree hash mismatch" DogfoodArtifact.provision(spec; artifacts_toml = toml)
        finally
            Pkg.Artifacts.remove_artifact(hash)
        end
    end
    # This fixture has a deliberately invalid download checksum and an absent tree.
    # It exercises Pkg's download verification without changing the real artifact.
    mktempdir() do directory
        archive = joinpath(directory, "corrupt.tar.gz")
        write(archive, "not the reviewed archive")
        metadata = Dict(
            DogfoodArtifact.artifact_name(spec) => Dict(
                "git-tree-sha1" => repeat("0", 40), "lazy" => true,
                "download" => [Dict("url" => "file://$archive", "sha256" => repeat("0", 64))],
            )
        )
        toml = joinpath(directory, "Artifacts.toml")
        open(toml, "w") do io
            TOML.print(io, metadata)
        end
        withenv("JULIA_PKG_SERVER" => "") do
            @test_throws "Unable to automatically download/install artifact" DogfoodArtifact.provision(spec; artifacts_toml = toml)
        end
    end
end
