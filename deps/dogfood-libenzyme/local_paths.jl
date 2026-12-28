# Search the bytes, including strings after NULs and invalid UTF-8 in native libraries.
function refuse_local_paths(path, roots...)
    bytes = read(path, String)
    if occursin(r"/(?:home|Users)/"a, bytes) || any(occursin(bytes), roots)
        error("$(basename(path)) names a local build path. Rebuild with the current build script.")
    end
    return nothing
end
