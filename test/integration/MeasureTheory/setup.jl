# Julia 1.10 ignores [sources], so develop the repaired dependency with Enzyme.
using Pkg
using TOML

source = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["MeasureTheory"]
checkout = joinpath(ENV["RUNNER_TEMP"], "MeasureTheory.jl")
run(`git clone --no-checkout $(source["url"]) $checkout`)
run(`git -C $checkout checkout --detach $(source["rev"])`)
Pkg.develop(
    [
        PackageSpec(path = normpath(joinpath(@__DIR__, "../../.."))),
        PackageSpec(path = normpath(joinpath(@__DIR__, "../../../lib/EnzymeCore"))),
        PackageSpec(path = checkout),
    ]
)
