# Run in a fresh process, before importing Enzyme in the consumer.
using Pkg

length(ARGS) == 1 || error("Usage: julia --startup-file=no install.jl ENVIRONMENT_DIRECTORY")
const TARGET_ENVIRONMENT = abspath(only(ARGS))
Pkg.activate(@__DIR__)
Pkg.instantiate(; allow_autoprecomp = false)
include("artifact_install.jl")
DogfoodArtifact.install(TARGET_ENVIRONMENT)
