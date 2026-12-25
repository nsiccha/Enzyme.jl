# Run in a fresh process, before importing Enzyme in the consumer.
using Pkg

length(ARGS) == 1 || error("Usage: julia --startup-file=no install.jl ENVIRONMENT_DIRECTORY")
const TARGET_ENVIRONMENT = abspath(only(ARGS))
# This directory can be a package folder in a Julia depot, which is read-only or shared
# between environments. Resolve the installer's own packages in a temporary copy of its
# project, so that nothing is written here.
const INSTALLER_ENVIRONMENT = mktempdir()
write(joinpath(INSTALLER_ENVIRONMENT, "Project.toml"), read(joinpath(@__DIR__, "Project.toml")))
Pkg.activate(INSTALLER_ENVIRONMENT)
Pkg.instantiate(; allow_autoprecomp = false)
include("artifact_install.jl")
DogfoodArtifact.install(TARGET_ENVIRONMENT)
