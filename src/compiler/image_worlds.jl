# Which world the compiler runs in where packages are loaded after Enzyme.
#
# Enzyme's compiler runs in the world captured as Enzyme loads (`initialization_world`), so
# that a package loaded later cannot discard the native code Enzyme's image holds for it.
# Before Julia 1.12, that world also hides the native code of every image loaded later: Julia
# makes the code of an image valid from the world in which the image is loaded, not from the
# oldest world in which it is right. A package that differentiates while it precompiles holds
# the functions its derivatives are compiled through, and the first derivative of a session
# compiled them all again beside it.
#
# There, the compiler's world is therefore captured again after each package whose image holds
# such functions. The package says so with a specialization of `image_mark` in its image,
# which costs a lookup as a package is loaded instead of a search for the code itself.
const IMAGE_CODE_STARTS_AT_ITS_LOAD = VERSION < v"1.12-"

image_mark(::Val) = nothing

# Whether an image being written gets the mark. Off for the workload that repeats what Enzyme's own
# image holds (`@compiler_workload`), whose code adds nothing to that image.
const MarkImages = Ref(true)

image_key(id::Base.PkgId) = id.uuid === nothing ? Symbol(id.name) : id.uuid.value

"""
    mark_image_with_compiler_code()

Called as a derivative is compiled while a package image is written: that image will hold the
functions of the compiler which the derivative needs, also where the derivative itself is not
kept in it (see [`RetainDerivatives`](@ref)).
"""
function mark_image_with_compiler_code()
    @static if IMAGE_CODE_STARTS_AT_ITS_LOAD
        id = Base.precompilation_target
        id isa Base.PkgId && MarkImages[] && precompile(image_mark, (Val{image_key(id)},))
    end
    return nothing
end

function has_image_mark(id::Base.PkgId)
    marked = Tuple{typeof(image_mark), Val{image_key(id)}}
    for mi in Base.specializations(which(image_mark, Tuple{Val}))
        mi isa Core.MethodInstance && mi.specTypes === marked && return true
    end
    return false
end

# Whether Julia has native code for a method of `f` in the newest world.
function has_native_code(@nospecialize(f))
    world = Base.get_world_counter()
    for m in methods(f), mi in Base.specializations(m)
        mi isa Core.MethodInstance && isdefined(mi, :cache) || continue
        ci = mi.cache
        while true
            ci.min_world <= world <= ci.max_world && ci.invoke != C_NULL && return true
            isdefined(ci, :next) || break
            ci = ci.next
        end
    end
    return false
end

# Every derivative is compiled through these. Where a package loaded before the marked one
# discarded one of them and the marked image does not hold it either, the older world has more
# to lose than the newer one gives.
compiler_is_native() = has_native_code(_thunk) && has_native_code(enzyme!) && has_native_code(handle_compiled)

"""
    follow_image(id::Base.PkgId)

Package callback: run the compiler in the current world from now on if the image of the
package just loaded holds code of the compiler.
"""
function follow_image(id::Base.PkgId)
    has_image_mark(id) && compiler_is_native() && freeze_compiler!()
    return nothing
end

"""
    freeze_compiler_for_session!()

Keep the compiler in the current world as Enzyme loads. While a package image is written
before Julia 1.12, leave it in the world of its caller: a function that a dependency of that
package discarded is then compiled again into the image, which has to be complete for
[`follow_image`](@ref) to move the sessions that load it to a newer world.
"""
function freeze_compiler_for_session!()
    @static if IMAGE_CODE_STARTS_AT_ITS_LOAD
        generating_output() && return nothing
        push!(Base.package_callbacks, follow_image)
    end
    return freeze_compiler!()
end

"""
    call_in_compiler_world(world, f, args...)

Call `f(args...)` from a generator whose caller is in `world`, in the world the compiler runs
in elsewhere. Julia runs a generator in the world in which its method was defined, which hides
later images as above, and `Base.invoke_in_world` does not leave that world.
"""
@inline function call_in_compiler_world(world::UInt, f, args...)
    @static if IMAGE_CODE_STARTS_AT_ITS_LOAD
        return Core._call_in_world_total(generator_compiler_world(world), f, args...)
    else
        return f(args...)
    end
end
