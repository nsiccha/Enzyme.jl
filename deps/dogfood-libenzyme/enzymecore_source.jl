# Shared by artifact_install.jl and canaries.jl, which run in different environments.

function relative_files(directory)
    files = String[]
    for (root, _, names) in walkdir(directory), name in names
        push!(files, relpath(joinpath(root, name), directory))
    end
    return sort!(files)
end

"""
    is_matching_enzymecore(directory, source)

Whether `directory` is the EnzymeCore of the Enzyme checkout `source`: its
`lib/EnzymeCore` itself, or a copy with the same files. Pkg makes such a copy when an
environment adds both packages by URL and commit, because it installs each package in a
folder of its own.
"""
function is_matching_enzymecore(directory, source)
    expected = joinpath(source, "lib", "EnzymeCore")
    isdir(directory) && isdir(expected) || return false
    realpath(directory) == realpath(expected) && return true
    files = relative_files(expected)
    files == relative_files(directory) || return false
    for file in files
        read(joinpath(directory, file)) == read(joinpath(expected, file)) || return false
    end
    return true
end
