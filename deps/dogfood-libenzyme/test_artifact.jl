# Run with --project=deps/dogfood-libenzyme, after instantiating that environment.
using Test, TOML, SHA, Pkg
using Base.BinaryPlatforms: Platform
include("artifact_install.jl")
using .DogfoodArtifact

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
