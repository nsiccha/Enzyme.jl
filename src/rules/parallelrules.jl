
function referenceCaller(fn::Ref{Clos}, args...) where {Clos}
    fval = fn[]
    fval = fval::Clos
    return fval(args...)
end

# The derivative of a `Threads.@threads` loop runs the derivative of the loop's body on
# every thread. `ForwardPFor`, `AugmentedPFor` and `ReversePFor` are the callables it hands
# to `threading_run` for that, one per derivative of the body.
#
# `thunk` holds the body's derivative by its address, which the rule that emits the loop's
# derivative takes from the module it compiles (`threadsfor_common`). Code that runs calls
# it through that address. An outer derivative of such code, as in Forward over Reverse,
# differentiates the callable itself, and a call through an address it does not know has no
# derivative. So the rule of the outer derivative differentiates the callable with
# `Rederived = true` instead (`rederived_body`): the same data, called by a method that
# asks `thunk` for the body's derivative. That one is a constant where it is compiled, so
# the outer derivative takes its code up like that of any other nested derivative.
#
# `S` is `(ModifiedBetween, RuntimeActivity, StrongZero)`: the settings of the body's
# derivative that the type of its thunk does not carry. Below a caller that accumulates
# plainly it has a fourth element, `true` (`derivative_settings`). Its `AtomicAdd` setting is
# the default, as for every loop body (`threadsfor_common`). The body runs on every thread,
# and all of them add into the same shadows, so the number of threads decides how it
# accumulates. A package image is written with one thread for sessions with any number: the
# derivative it keeps for sessions with several takes the body's derivative up as such a
# session compiles it (see `Compiler.ForSeveralThreads`), like everything else that is
# linked into it.
struct ForwardPFor{ThunkTy, FT, S, Rederived}
    thunk::ThunkTy
    ft::FT
end

struct AugmentedPFor{ThunkTy, FT, AnyJL, byRef, TT, S, Rederived}
    thunk::ThunkTy
    ft::FT
    tapes::TT
    seeds::Union{Nothing, OutputSeeds}
end

struct ReversePFor{ThunkTy, FT, AnyJL, byRef, TT, S, Rederived}
    thunk::ThunkTy
    ft::FT
    tapes::TT
    pending::Vector{GrowthHead}
end

"""
    rederived_body(T)

The type an outer derivative differentiates in place of the loop body `T` of a
`Threads.@threads` loop: for one of the callables Enzyme's own derivative of such a loop
runs (`ForwardPFor`, `AugmentedPFor`, `ReversePFor`), the same type with `Rederived = true`,
whose fields and layout are the same; for any other type, `T` itself.
"""
rederived_body(@nospecialize(T::Type)) = T
rederived_body(::Type{ForwardPFor{ThunkTy, FT, S, false}}) where {ThunkTy, FT, S} =
    ForwardPFor{ThunkTy, FT, S, true}
rederived_body(::Type{AugmentedPFor{ThunkTy, FT, AnyJL, byRef, TT, S, false}}) where {ThunkTy, FT, AnyJL, byRef, TT, S} =
    AugmentedPFor{ThunkTy, FT, AnyJL, byRef, TT, S, true}
rederived_body(::Type{ReversePFor{ThunkTy, FT, AnyJL, byRef, TT, S, false}}) where {ThunkTy, FT, AnyJL, byRef, TT, S} =
    ReversePFor{ThunkTy, FT, AnyJL, byRef, TT, S, true}

# The settings `S` of the derivative of the body of a threaded loop or a task (see
# `ForwardPFor`), whether `S` is of a body that runs below a caller that accumulates plainly,
# and the `AtomicAdd` setting the derivative of the body was compiled with.
derivative_settings(modifiedBetween, runtimeActivity::Bool, strongZero::Bool, below_plain::Bool) =
    below_plain ? (modifiedBetween, runtimeActivity, strongZero, true) : (modifiedBetween, runtimeActivity, strongZero)
@inline is_below_plain(::Tuple{Any, Bool, Bool}) = false
@inline is_below_plain(S::Tuple{Any, Bool, Bool, Bool}) = S[4]
@inline body_atomic_add(S::Tuple) = is_below_plain(S) ? Val(BelowPlainAdd) : Val(nothing)

# The forward derivative of a loop body, for the thunk type and settings the loop's
# derivative holds it with.
@inline function rederived_forward(
        ::Type{<:ForwardModeThunk{<:Any, FA, RT, TT, Width, ReturnPrimal}}, ::Val{S},
    ) where {FA, RT, TT, Width, ReturnPrimal, S}
    return thunk(
        Val(0),
        FA,
        RT,
        TT,
        Val(API.DEM_ForwardMode),
        Val(Width),
        Val(S[1]),
        Val(ReturnPrimal),
        Val(false),
        FFIABI,
        Val(false),
        Val(S[2]),
        Val(S[3]),
        Val(nothing),
    )
end

# The augmented forward and the reverse derivative of a loop body, likewise. Both callables
# of one loop get them from this one compilation, so the tape the first writes is the tape
# the second reads. The type of an adjoint thunk does not say whether the augmented forward
# pass compiled with it returns the primal result, so the caller does.
@inline function rederived_split(
        ::Type{<:Union{AugmentedForwardThunk{<:Any, FA, RT, TT, Width}, AdjointThunk{<:Any, FA, RT, TT, Width}}},
        ::Val{S},
        ::Val{ReturnPrimal} = Val(false),
    ) where {FA, RT, TT, Width, S, ReturnPrimal}
    return thunk(
        Val(0),
        FA,
        RT,
        TT,
        Val(API.DEM_ReverseModePrimal),
        Val(Width),
        Val(S[1]),
        Val(ReturnPrimal),
        Val(false),
        FFIABI,
        Val(false),
        Val(S[2]),
        Val(S[3]),
        body_atomic_add(S),
    )
end

# The tapes of a loop are stored as the loop's derivative allocated them, for the tape
# type of the body's derivative it was compiled with, and so is the tape of a task
# (`AugmentedTask`). A rederived body has to write that same type.
@inline rederived_tape_check(
    ::AbstractThunk, ::Type{<:Union{Vector{TapeType}, Ptr{TapeType}, Base.RefValue{TapeType}}},
) where {TapeType} = throw(
    AssertionError(
        "The derivative of the body of a Threads.@threads loop or of a task, compiled again for an outer derivative, keeps another tape than the $TapeType the first derivative stores",
    ),
)
@inline rederived_tape_check(
    ::Union{
        AugmentedForwardThunk{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, TapeType},
        AdjointThunk{<:Any, <:Any, <:Any, <:Any, <:Any, TapeType},
    },
    ::Type{<:Union{Vector{TapeType}, Ptr{TapeType}, Base.RefValue{TapeType}}},
) where {TapeType} = nothing

@inline function pfor_forward(thunk, ft, tid_args...)
    if length(tid_args) == 0
        thunk(ft)
    else
        thunk(ft, Const(tid_args[1]))
    end
    return nothing
end

@inline function pfor_augmented(thunk, ft, tapes, ::Val{AnyJL}, ::Val{byRef}, tid) where {AnyJL, byRef}
    tres = if byRef
        thunk(Const(referenceCaller), ft, Const(tid))
    else
        thunk(ft, Const(tid))
    end

    if !AnyJL
        unsafe_store!(tapes, tres[1], tid)
    else
        @inbounds tapes[tid] = tres[1]
    end
    return nothing
end

@inline function pfor_reverse(thunk, ft, tapes, ::Val{AnyJL}, ::Val{byRef}, tid) where {AnyJL, byRef}
    tres = if !AnyJL
        unsafe_load(tapes, tid)
    else
        @inbounds tapes[tid]
    end

    if byRef
        thunk(Const(referenceCaller), ft, Const(tid), tres)
    else
        thunk(ft, Const(tid), tres)
    end
    return nothing
end

function (st::ForwardPFor{ThunkTy, FT, S, false})(tid_args...) where {ThunkTy, FT, S}
    return pfor_forward(st.thunk, st.ft, tid_args...)
end

function (st::ForwardPFor{ThunkTy, FT, S, true})(tid_args...) where {ThunkTy, FT, S}
    return pfor_forward(rederived_forward(ThunkTy, Val(S)), st.ft, tid_args...)
end

function (st::AugmentedPFor{ThunkTy, FT, AnyJL, byRef, TT, S, false})(tid) where {ThunkTy, FT, AnyJL, byRef, TT, S}
    previous = growth_state()
    st.seeds === nothing || set_growth_state!(SeedCallee(st.seeds))
    try
        return pfor_augmented(st.thunk, st.ft, st.tapes, Val(AnyJL), Val(byRef), tid)
    finally
        st.seeds === nothing || set_growth_state!(previous)
    end
end

function (st::AugmentedPFor{ThunkTy, FT, AnyJL, byRef, TT, S, true})(tid) where {ThunkTy, FT, AnyJL, byRef, TT, S}
    augmented = rederived_split(ThunkTy, Val(S))[1]
    rederived_tape_check(augmented, TT)
    return pfor_augmented(augmented, st.ft, st.tapes, Val(AnyJL), Val(byRef), tid)
end

function (st::ReversePFor{ThunkTy, FT, AnyJL, byRef, TT, S, false})(tid) where {ThunkTy, FT, AnyJL, byRef, TT, S}
    enter_loop_task!(st.tapes)
    pass_growth_frame!()
    pfor_reverse(st.thunk, st.ft, loop_tapes(st.tapes), Val(AnyJL), Val(byRef), tid)
    st.pending[tid] = take_task_growth!(current_task())
    leave_loop_task!(st.tapes)
    return nothing
end

function (st::ReversePFor{ThunkTy, FT, AnyJL, byRef, TT, S, true})(tid) where {ThunkTy, FT, AnyJL, byRef, TT, S}
    adjoint = rederived_split(ThunkTy, Val(S))[2]
    rederived_tape_check(adjoint, loop_tapes(TT))
    enter_loop_task!(st.tapes)
    # Imported adjoints omit the growth frame. Leave this worker's slot
    # at nothing so the outer derivative never has to trace task storage.
    pfor_reverse(adjoint, st.ft, loop_tapes(st.tapes), Val(AnyJL), Val(byRef), tid)
    leave_loop_task!(st.tapes)
    return nothing
end

function runtime_pfor_fwd(
        thunk::ThunkTy,
        ft::FT,
        ::Val{S},
        threading_args...,
    )::Cvoid where {ThunkTy, FT, S}
    Base.Threads.threading_run(ForwardPFor{ThunkTy, FT, S, false}(thunk, ft), threading_args...)
    return
end

function runtime_pfor_augfwd(
        thunk::ThunkTy,
        ft::FT,
        ::Val{AnyJL},
        ::Val{byRef},
        ::Val{S},
        threading_args...,
    ) where {ThunkTy, FT, AnyJL, byRef, S}
    TapeType = EnzymeRules.tape_type(ThunkTy)

    n = Base.Threads.threadpoolsize()
    tapes = if AnyJL
        Vector{TapeType}(undef, n)
    else
        Base.unsafe_convert(
            Ptr{TapeType},
            Libc.malloc(sizeof(TapeType) * n),
        )
    end

    Base.Threads.threading_run(
        AugmentedPFor{ThunkTy, FT, AnyJL, byRef, typeof(tapes), S, false}(thunk, ft, tapes, shared_output_seeds!()),
        threading_args...,
    )
    return tapes
end

function runtime_pfor_rev(
        thunk::ThunkTy,
        ft::FT,
        ::Val{AnyJL},
        ::Val{byRef},
        ::Val{S},
        tapes,
        threading_args...,
    ) where {ThunkTy, FT, AnyJL, byRef, S}
    loop = is_below_plain(S) ? TeamLoop(tapes) : tapes
    # One writer per loop slot. The parent reads these only after the join.
    pending = Vector{GrowthHead}(nothing, Threads.threadpoolsize())
    Base.Threads.threading_run(
        ReversePFor{ThunkTy, FT, AnyJL, byRef, typeof(loop), S, false}(thunk, ft, loop, pending),
        threading_args...,
    )
    collect_worker_growth!(pending)
    if !AnyJL
        Libc.free(tapes)
    end
    return nothing
end

# The derivative of a task (`Threads.@spawn`) starts tasks that run the derivative of the
# task's body, which takes no arguments: one for its forward derivative, or one for its
# augmented forward pass and one for its reverse pass, which the derivative's reverse pass
# runs. `ForwardTask`, `AugmentedTask` and `ReverseTask` are the callables it starts them
# with. Like those of a `Threads.@threads` loop (see `ForwardPFor`), they hold the body's
# derivative by its address, so an outer derivative differentiates them with
# `Rederived = true` (`rederived_task`), whose methods ask `thunk` for it. `S` holds the
# same settings as for a loop. The body's derivative returns its primal result.
#
# `fetch` reads the result of a task from the task, so a derivative reads the shadow of the
# result from the shadow of the task. The body's derivative puts it there (`shadow`) before
# the task it runs in finishes. A result that holds no derivative is its own shadow.
# `claimed` says whether the task or its shadow has started (`claim!`).
#
# A batched derivative (`width` > 1) makes one task for all lanes, and a shadow of the task for
# each lane, as every lane has a shadow of the result of its own. `shadow` is then the tuple of
# them.
struct ForwardTask{ThunkTy, FT, ShadowT <: Union{Task, Tuple{Vararg{Task}}}, S, Rederived}
    thunk::ThunkTy
    ft::FT
    shadow::ShadowT
    claimed::Threads.Atomic{Bool}
end

# `tape` holds the tape that the augmented forward pass writes and the reverse pass reads.
# `adjoint` holds the shadow of a result with floating-point numbers it stores by value, a
# `Ref` into which the uses of the result add its adjoint and from which the reverse pass
# starts, or a tuple with one for each lane. It is `nothing` for any other result.
struct AugmentedTask{ThunkTy, FT, TapeRef, AdjointRef, ShadowT <: Union{Task, Tuple{Vararg{Task}}}, S, Rederived}
    thunk::ThunkTy
    ft::FT
    tape::TapeRef
    adjoint::AdjointRef
    shadow::ShadowT
    seeds::Union{Nothing, OutputSeeds}
end

# `waits` counts the waits for the task (`count_wait!`).
struct ReverseTask{ThunkTy, FT, TapeRef, AdjointRef, S, Rederived}
    thunk::ThunkTy
    ft::FT
    tape::TapeRef
    adjoint::AdjointRef
    waits::Threads.Atomic{Int}
end

# The reverse passes of tasks below a caller that accumulates plainly are counted: `running` of
# a team do (the docstring of `ReverseTeam` below says what for). `REVERSE_LOCK` guards the
# fields of both types.
mutable struct ReverseTeam
    running::Int
    const settled::Threads.Condition
end

# One such reverse pass, in the team that counts it. `tasks` Julia tasks run it, one or those of
# a threaded loop, and `blocked` of them wait for the reverse passes of other tasks. `waiting`
# holds the passes that wait for this one to end, once for each Julia task that does.
mutable struct ReverseMember
    team::Union{Nothing, ReverseTeam}
    finished::Bool
    tasks::Int
    blocked::Int
    const waiting::Vector{ReverseMember}
end
ReverseMember() = ReverseMember(nothing, false, 1, 0, ReverseMember[])

# The tapes of a threaded loop below such a caller, with the reverse pass of a task that the
# loop's is part of, if any, and how many Julia tasks still run a part of the loop.
struct TeamLoop{TT}
    tapes::TT
    member::Union{Nothing, ReverseMember}
    remaining::Threads.Atomic{Int}
end
@inline loop_tapes(tapes) = tapes
@inline loop_tapes(loop::TeamLoop) = loop.tapes
@inline loop_tapes(::Type{TeamLoop{TT}}) where {TT} = TT

# The callable of the task of such a reverse pass.
struct TeamReverse{R <: ReverseTask}
    reverse::R
    member::ReverseMember
end

# The reverse pass of a task, for all lanes of a batched derivative, runs in the shadow of the
# first lane. This is the callable of the shadows of the other lanes, which do not run: they
# only hold their lanes' shadows of the result.
struct LaneTask
    reverse::Task
end

# The callable of the shadow of a task in Forward mode, that of lane `Lane`. Where the differentiated function
# starts the task, the shadow does not run: it only holds the tangent of the result. Where
# it returns the task without starting it, the caller of the derivative may have only the
# shadow. Started there, the shadow runs the derivative of the body and returns the tangent.
struct TangentTask{ThunkTy, FT, Lane}
    thunk::ThunkTy
    ft::FT
    claimed::Threads.Atomic{Bool}
end

# The callable of the task and of the shadow that an outer derivative makes for the shadow
# of a task. It keeps the body, so that the outer derivative does not take it for constant.
struct NestedTangentTask{FT}
    ft::FT
end

# A task whose body has no derivative holds a `PrimalErrorThunk`, which is not rederived.
rederived_body(::Type{ForwardTask{ThunkTy, FT, ShadowT, S, false}}) where {ThunkTy <: ForwardModeThunk, FT, ShadowT, S} =
    ForwardTask{ThunkTy, FT, ShadowT, S, true}
rederived_body(::Type{AugmentedTask{ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S, false}}) where {ThunkTy <: AugmentedForwardThunk, FT, TapeRef, AdjointRef, ShadowT, S} =
    AugmentedTask{ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S, true}
rederived_body(::Type{ReverseTask{ThunkTy, FT, TapeRef, AdjointRef, S, false}}) where {ThunkTy <: AdjointThunk, FT, TapeRef, AdjointRef, S} =
    ReverseTask{ThunkTy, FT, TapeRef, AdjointRef, S, true}
rederived_body(::Type{TeamReverse{R}}) where {R} = TeamReverse{rederived_body(R)}

@inline task_fields(st::ForwardTask) = (st.thunk, st.ft, st.shadow, st.claimed)
@inline task_fields(st::AugmentedTask) = (st.thunk, st.ft, st.tape, st.adjoint, st.shadow, st.seeds)
@inline task_fields(st::ReverseTask) = (st.thunk, st.ft, st.tape, st.adjoint, st.waits)

"""
    rederived_task(fn, dfn)

The callable that an outer derivative starts a task with, and its shadow, in place of the
callable `fn` of a task and its shadow `dfn`: for one of the callables Enzyme's own
derivative of a task starts (`ForwardTask`, `AugmentedTask`, `ReverseTask`), the same data
in the type `rederived_body` gives; for anything else, `fn` and `dfn` themselves. `dfn` is
the tuple of the lanes' shadows in a batched derivative.
"""
rederived_task(fn, dfn) = (fn, dfn)
function rederived_task(fn::T, dfn::T) where {T <: Union{ForwardTask, AugmentedTask, ReverseTask}}
    R = rederived_body(T)
    R === T && return (fn, dfn)
    return (R(task_fields(fn)...), R(task_fields(dfn)...))
end
function rederived_task(fn::T, dfn::T) where {T <: TeamReverse}
    reverse, dreverse = rederived_task(fn.reverse, dfn.reverse)
    return (TeamReverse(reverse, fn.member), TeamReverse(dreverse, dfn.member))
end
@inline rederived_lanes(fn, ::Tuple{}) = ()
@inline rederived_lanes(fn, dfns::Tuple) =
    (rederived_task(fn, first(dfns))[2], rederived_lanes(fn, Base.tail(dfns))...)
function rederived_task(
        fn::T, dfns::Tuple{T, Vararg{T}},
    ) where {T <: Union{ForwardTask, AugmentedTask, ReverseTask, TeamReverse}}
    return (rederived_task(fn, first(dfns))[1], rederived_lanes(fn, dfns))
end

# The derivative of a task's body is compiled with `ReturnPrimal` (`runtime_newtask_augfwd`).
@inline task_split(::Type{ThunkTy}, ::Val{S}) where {ThunkTy, S} = rederived_split(ThunkTy, Val(S), Val(true))

# A field of a task that has not started holds what is written to it: Julia overwrites
# `result` when the task finishes, or when it waits.
@inline set_task_result!(task::Task, @nospecialize(result)) = (setfield!(task, :result, result); nothing)

# The body runs once, in the task or in its shadow.
@noinline function claim!(claimed::Threads.Atomic{Bool})
    Threads.atomic_xchg!(claimed, true) &&
        error("The derivative of this task has already started. Start either the task or the shadow that Forward mode returned for it, not both.")
    return nothing
end

# Put the shadow `dres` of the result of a task into the shadow of the task, and with several
# lanes that of each lane into the lane's.
@inline set_shadow_result!(shadow::Task, @nospecialize(dres)) = set_task_result!(shadow, dres)
@inline set_shadow_result!(::Tuple{}, ::Tuple{}) = nothing
@inline function set_shadow_result!(shadows::Tuple, dres::Tuple)
    set_task_result!(first(shadows), first(dres))
    return set_shadow_result!(Base.tail(shadows), Base.tail(dres))
end

@inline function task_forward(thunk, ft, shadow, claimed)
    claim!(claimed)
    # The tangent of the result, if it has one, and the result
    res = thunk(ft)
    set_shadow_result!(shadow, result_shadow(return_type(thunk), res[end], res[1], shadow))
    return res[end]
end

# The shadow of the result `primal` of a task's body whose derivative returned `dres` for it,
# for the shadow of the task or the tuple of the lanes' shadows. The augmented forward pass
# allocates none for an `Active` result.
@inline result_shadow(::Type{<:Const}, primal, dres, ::Task) = primal
@inline result_shadow(::Type{<:Const}, primal, dres, ::NTuple{N, Task}) where {N} = ntuple(Returns(primal), Val(N))
@inline result_shadow(::Type{<:Active}, primal, dres, ::Task) = Ref(make_zero(primal))
@inline result_shadow(::Type{<:Active}, primal, dres, shadows::Tuple{Vararg{Task}}) = zero_refs(primal, shadows)
@inline result_shadow(::Type, primal, dres, shadow) = dres

@inline zero_refs(primal, ::Tuple{}) = ()
@inline zero_refs(primal, shadows::Tuple) = (Ref(make_zero(primal)), zero_refs(primal, Base.tail(shadows))...)

@inline keep_adjoint!(::Nothing, shadow) = nothing
@inline keep_adjoint!(adjoint::Base.RefValue, shadow) = (adjoint[] = shadow; nothing)

# The adjoint of the result that the reverse pass of a task starts from.
@inline result_adjoint(shadow::Base.RefValue) = shadow[]
@inline result_adjoint(shadows::Tuple) = map(getindex, shadows)

@inline function task_augmented(thunk, ft, tape, adjoint, shadow)
    res = thunk(ft)
    tape[] = res[1]
    dres = result_shadow(return_type(thunk), res[2], res[3], shadow)
    keep_adjoint!(adjoint, dres)
    set_shadow_result!(shadow, dres)
    return res[2]
end

@inline function task_reverse(thunk, ft, tape, ::Nothing)
    thunk(ft, tape[])
    return 0
end

@inline function task_reverse(thunk, ft, tape, adjoint::Base.RefValue)
    thunk(ft, result_adjoint(adjoint[]), tape[])
    return 0
end

function (st::ForwardTask{ThunkTy, FT, ShadowT, S, false})() where {ThunkTy, FT, ShadowT, S}
    return task_forward(st.thunk, st.ft, st.shadow, st.claimed)
end

function (st::ForwardTask{ThunkTy, FT, ShadowT, S, true})() where {ThunkTy, FT, ShadowT, S}
    return task_forward(rederived_forward(ThunkTy, Val(S)), st.ft, st.shadow, st.claimed)
end

function (st::AugmentedTask{ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S, false})() where {ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S}
    previous = growth_state()
    st.seeds === nothing || set_growth_state!(SeedCallee(st.seeds))
    try
        return task_augmented(st.thunk, st.ft, st.tape, st.adjoint, st.shadow)
    finally
        st.seeds === nothing || set_growth_state!(previous)
    end
end

function (st::AugmentedTask{ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S, true})() where {ThunkTy, FT, TapeRef, AdjointRef, ShadowT, S}
    augmented = task_split(ThunkTy, Val(S))[1]
    rederived_tape_check(augmented, TapeRef)
    return task_augmented(augmented, st.ft, st.tape, st.adjoint, st.shadow)
end

function (st::ReverseTask{ThunkTy, FT, TapeRef, AdjointRef, S, false})() where {ThunkTy, FT, TapeRef, AdjointRef, S}
    pass_growth_frame!()
    return task_reverse(st.thunk, st.ft, st.tape, st.adjoint)
end

function (st::ReverseTask{ThunkTy, FT, TapeRef, AdjointRef, S, true})() where {ThunkTy, FT, TapeRef, AdjointRef, S}
    adjoint = task_split(ThunkTy, Val(S))[2]
    rederived_tape_check(adjoint, TapeRef)
    # As in the rederived loop body, the imported adjoint has no frame.
    return task_reverse(adjoint, st.ft, st.tape, st.adjoint)
end

function (st::TeamReverse)()
    try
        return st.reverse()
    finally
        leave_team!(st.member)
    end
end

# The tangent of lane `Lane`, from what the derivative of a task's body returned.
@inline lane_tangent(::AbstractThunk, res, ::Val{nothing}) = res[1]
@inline lane_tangent(::AbstractThunk{<:Any, <:Const}, res, ::Val{nothing}) = res[1]
@inline lane_tangent(::AbstractThunk{<:Any, <:Const}, res, ::Val) = res[1]
@inline lane_tangent(::AbstractThunk, res, ::Val{Lane}) where {Lane} = res[1][Lane]

function (st::TangentTask{ThunkTy, FT, Lane})() where {ThunkTy, FT, Lane}
    claim!(st.claimed)
    return lane_tangent(st.thunk, st.thunk(st.ft), Val(Lane))
end

(::LaneTask)() =
    error("This task holds the shadow of a result in a batched derivative. It cannot be started.")

(::NestedTangentTask)() =
    error("Enzyme cannot run the derivative of a task from its shadow in a nested derivative. Start the task instead.")

@inline new_task(@nospecialize(fn), @nospecialize(post), ssize::Int) =
    ccall(:jl_new_task, Ref{Task}, (Any, Any, Int), fn, post, ssize)

# The task a rule starts in place of the original one, and its shadow.
struct Return2
    ret1::Any
    ret2::Any
end

# What such a rule returns, with the tuple of the lanes' shadows in a batched derivative.
task_and_shadow(task::Task, shadow::Task) = Return2(task, shadow)
task_and_shadow(task::Task, shadows::NTuple{N, Task}) where {N} = AnyArray(1 + N)((task, shadows...))

# The reverse pass of a task has to start after the reverse of everything that used its
# result or what it wrote. All of that came after a wait for the task, so the reverse of a
# wait starts it, and where there are several, the last of them to run. They can run at the
# same time, in the reverse passes of other tasks. So the augmented forward pass counts the
# waits, and their reverses count down.
#
# The reverse of starting the task waits for its reverse pass. It also starts it where
# nothing waited for the task in a way a rule sees.
const REVERSE_STARTED = typemin(Int)

# The counter belongs to the task of the reverse pass, which is the shadow of the original
# one. Where an outer derivative starts that task, its callable runs the derivative of the
# one that holds the counter. A task that no rule made has none: one that the caller of the
# derivative passed as a shadow, or with runtime activity a constant task, which has run.
task_waits(@nospecialize(fn)) = nothing
task_waits(st::ReverseTask) = st.waits
task_waits(st::TeamReverse) = task_waits(st.reverse)
task_waits(st::LaneTask) = task_waits(st.reverse)
task_waits(st::Union{ForwardTask, AugmentedTask}) = task_waits(st.ft.val)
task_waits(task::Task) = task_waits(task.code)::Union{Nothing, Threads.Atomic{Int}}

@noinline function count_wait!(task::Task)
    waits = task_waits(task)
    waits === nothing || Threads.atomic_add!(waits, 1)
    return nothing
end

# Whether the caller is the one to start the reverse pass `task`.
@noinline function last_wait!(task::Task)
    waits = task_waits(task)
    waits === nothing && return !istaskstarted(task)
    count = waits[]
    while true
        last = count == 1
        seen = Threads.atomic_cas!(waits, count, last ? REVERSE_STARTED : count - 1)
        seen == count && return last
        count = seen
    end
    return
end

@noinline function never_awaited!(task::Task)
    waits = task_waits(task)
    waits === nothing && return false
    return Threads.atomic_cas!(waits, 0, REVERSE_STARTED) == 0
end

"""
    ReverseTeam

The reverse passes of tasks that have to end before a caller that accumulates plainly
(`set_atomic_add(mode, false)`) continues its own reverse pass.

Such a caller runs no task itself, but a function it reaches through dynamic dispatch may. The
reverse of a wait starts the reverse pass of the task, and the reverse of starting the task
waits for it. The two may be in different callees. Between them the caller goes on, and its
plain additions would lose updates, or undo those of the task, where both add to one shadow.
So the reverse of a dynamic call from such a caller does not return while the reverse pass of a
task still runs (`settle_reverses`). Until then those passes run beside each other and beside
the callee, which all accumulate with the default (`BelowPlainAdd`).

A team counts the reverse passes that a Julia task started, and those they started in turn:
the reverse pass of a task that waited for another task starts the other's. The passes
that only wait do not count (`await_reverse!`). One may wait for a pass that has not started,
since it is the caller that starts it, later: the function got hold of a task before the task
that spawned it ended. A pass that waited counts again from the moment the one it waited for
ends, in the team of that one, so no moment goes by in which neither counts.

The caller has its team in its task-local storage. So has any other Julia task that starts such
a pass and runs in none itself, like those of a threaded loop or of `Enzyme.pmap`: it waits for
its team before it ends, as the caller does not know of it.
"""
ReverseTeam

const REVERSE_LOCK = ReentrantLock()
const REVERSE_TEAM_KEY = :enzyme_reverse_team
const REVERSE_MEMBER_KEY = :enzyme_reverse_member

# The reverse passes that count in some team or wait in one. A process that runs none, as any
# that does not use tasks this way, pays for a dynamic call no more than reading this.
const TEAM_REVERSES = Threads.Atomic{Int}(0)

ReverseTeam() = ReverseTeam(0, Threads.Condition(REVERSE_LOCK))

team_member(@nospecialize(fn)) = nothing
team_member(st::TeamReverse) = st.member
team_member(st::Union{ForwardTask, AugmentedTask}) = team_member(st.ft.val)
# The task a thread begins with has no callable.
team_member(task::Task) = (isdefined(task, :code) ? team_member(task.code) : nothing)::Union{Nothing, ReverseMember}

function stored(key::Symbol)
    storage = current_task().storage
    return storage === nothing ? nothing : get(storage::IdDict{Any, Any}, key, nothing)
end

# The team in the storage of the current task.
own_team() = stored(REVERSE_TEAM_KEY)::Union{Nothing, ReverseTeam}

# The reverse pass of a task that the current task runs, or runs a part of a threaded loop of,
# unless it is at a derivative of its own that a custom rule takes (`before_callee`).
function current_member()::Union{Nothing, ReverseMember}
    own_team() === nothing || return nothing
    member = stored(REVERSE_MEMBER_KEY)::Union{Nothing, ReverseMember}
    return member === nothing ? team_member(current_task()) : member
end

# The reverse pass `task` starts. This comes before, so that it counts from the start.
@noinline function join_team!(task::Task)
    member = team_member(task)
    member === nothing && return nothing
    starter = current_member()
    team = starter === nothing ? get!(ReverseTeam, task_local_storage(), REVERSE_TEAM_KEY)::ReverseTeam : nothing
    Threads.atomic_add!(TEAM_REVERSES, 1)
    lock(REVERSE_LOCK)
    try
        member.team = team === nothing ? starter.team : team
        member.team.running += 1
    finally
        unlock(REVERSE_LOCK)
    end
    return nothing
end

# Whether a reverse pass that has started counts as running.
is_running(member::ReverseMember) = member.blocked < member.tasks

# One fewer reverse pass of `team` runs.
function stop_counting!(team::ReverseTeam)
    team.running -= 1
    iszero(team.running) && notify(team.settled)
    return nothing
end

# The reverse pass `member` ends.
@noinline function leave_team!(member::ReverseMember)
    lock(REVERSE_LOCK)
    try
        team = member.team::ReverseTeam
        member.finished = true
        for other in member.waiting
            if !is_running(other)
                other.team = team
                team.running += 1
            end
            other.blocked -= 1
        end
        empty!(member.waiting)
        is_running(member) && stop_counting!(team)
    finally
        unlock(REVERSE_LOCK)
    end
    Threads.atomic_sub!(TEAM_REVERSES, 1)
    return nothing
end

# The current task is about to wait for the reverse pass `task`.
@noinline function await_reverse!(task::Task)
    awaited = team_member(task)
    awaited === nothing && return nothing
    member = current_member()
    member === nothing && return nothing
    lock(REVERSE_LOCK)
    try
        if !awaited.finished
            push!(awaited.waiting, member)
            member.blocked += 1
            is_running(member) || stop_counting!(member.team::ReverseTeam)
        end
    finally
        unlock(REVERSE_LOCK)
    end
    return nothing
end

# Wait until no reverse pass runs in the team of the current task.
@noinline function wait_for_team()
    team = own_team()
    team === nothing && return nothing
    lock(REVERSE_LOCK)
    try
        while !iszero(team.running)
            wait(team.settled)
        end
    finally
        unlock(REVERSE_LOCK)
    end
    return nothing
end

@inline function settle_reverses()
    iszero(TEAM_REVERSES[]) || wait_for_team()
    return nothing
end

# The reverse of a threaded loop runs on `threadpoolsize()` tasks, as many as there are tapes
# (`runtime_pfor_augfwd`), while the one that runs the loop waits for them.
@noinline function TeamLoop(tapes)
    n = Threads.threadpoolsize()
    member = current_member()
    if member !== nothing
        lock(REVERSE_LOCK)
        try
            member.tasks += n - 1
        finally
            unlock(REVERSE_LOCK)
        end
    end
    return TeamLoop{typeof(tapes)}(tapes, member, Threads.Atomic{Int}(n))
end

@inline enter_loop_task!(tapes) = nothing
@noinline function enter_loop_task!(loop::TeamLoop)
    loop.member === nothing || task_local_storage(REVERSE_MEMBER_KEY, loop.member)
    return nothing
end

@inline leave_loop_task!(tapes) = nothing
@noinline function leave_loop_task!(loop::TeamLoop)
    settle_reverses()
    member = loop.member
    # After the last one, the task that runs the loop goes on.
    (Threads.atomic_sub!(loop.remaining, 1) == 1 || member === nothing) && return nothing
    lock(REVERSE_LOCK)
    try
        member.tasks -= 1
        is_running(member) || stop_counting!(member.team::ReverseTeam)
    finally
        unlock(REVERSE_LOCK)
    end
    return nothing
end

# Around the reverse of a dynamic call, whose callee got the setting `CalleeAtomicAdd`: from a
# caller that accumulates plainly (`InheritedPlainAdd`), the reverse passes of the tasks the
# callee started end before the caller goes on.
#
# The caller itself may run in the reverse pass of a task: a custom rule may take a derivative
# of its own there. That derivative gets a team for itself. The team that counts the pass it
# runs in could not settle before the pass ends.
@inline before_callee(::Val) = false
@inline before_callee(::Val{InheritedPlainAdd}) = !iszero(TEAM_REVERSES[]) && separate_team!()

@noinline function separate_team!()
    current_member() === nothing && return false
    task_local_storage(REVERSE_TEAM_KEY, ReverseTeam())
    return true
end

@inline after_callee(::Val, separate::Bool) = nothing
@inline function after_callee(::Val{InheritedPlainAdd}, separate::Bool)
    settle_reverses()
    separate && delete!(task_local_storage(), REVERSE_TEAM_KEY)
    return nothing
end

# Only a standalone reverse pass registers vectors. Keep the join and the
# dynamic caller's saved state opaque when importing that pass, just like
# the task accounting below. The worker lists stay inside the join.
@noinline function collect_worker_growth!(pending::Vector{GrowthHead})
    for head in pending
        collect_task_growth!(head)
    end
    return nothing
end

@noinline function collect_worker_growth!(task::Task)
    collect_task_growth!(take_task_growth!(task))
    return nothing
end

EnzymeRules.inactive(::typeof(collect_worker_growth!), args...) = nothing
EnzymeRules.inactive(::typeof(pass_growth_frame!), args...) = nothing
EnzymeRules.inactive(::typeof(pass_output_seeds!), args...) = nothing
EnzymeRules.inactive(::typeof(consume_output_seeds!), args...) = nothing
# This field of AugmentedPFor and AugmentedTask belongs to the enclosing
# forward pass. A rederived worker never reads it. Treat the field like
# its producer so copying the worker does not require a tangent table.
EnzymeRules.inactive_type(::Type{OutputSeeds}) = true
EnzymeRules.inactive(::typeof(shared_output_seeds!), args...) = nothing
EnzymeRules.inactive(::typeof(hide_output_seeds!), args...) = nothing
EnzymeRules.inactive(::typeof(restore_output_seeds!), args...) = nothing
@static if VERSION < v"1.11-"
    EnzymeRules.inactive(::typeof(hide_record_seeds!), args...) = nothing
    EnzymeRules.inactive(::typeof(restore_record_seeds!), args...) = nothing
end
EnzymeRules.inactive(::typeof(reclaim_growth_frame!), args...) = nothing
EnzymeRules.inactive(::typeof(claim!), args...) = nothing
EnzymeRules.inactive(::typeof(count_wait!), args...) = nothing
EnzymeRules.inactive(::typeof(last_wait!), args...) = nothing
EnzymeRules.inactive(::typeof(never_awaited!), args...) = nothing
EnzymeRules.inactive(::typeof(join_team!), args...) = nothing
EnzymeRules.inactive(::typeof(leave_team!), args...) = nothing
EnzymeRules.inactive(::typeof(await_reverse!), args...) = nothing
EnzymeRules.inactive(::typeof(settle_reverses), args...) = nothing
EnzymeRules.inactive(::typeof(enter_loop_task!), args...) = nothing
EnzymeRules.inactive(::typeof(leave_loop_task!), args...) = nothing
EnzymeRules.inactive(::typeof(before_callee), args...) = nothing
EnzymeRules.inactive(::typeof(after_callee), args...) = nothing

# What the rules of `wait` and of starting a task call, with the task of the reverse pass.
# An outer derivative differentiates them.
#
# `sync_end`'s rule may pass the shadow of a lane other than the first: its task does not run.
reverse_pass_task(task::Task) = (task.code isa LaneTask ? task.code.reverse : task)::Task

function runtime_wait_aug(task::Task)
    count_wait!(task)
    return nothing
end

function runtime_wait_rev(shadow::Task)
    task = reverse_pass_task(shadow)
    if last_wait!(task)
        join_team!(task)
        Base.enq_work(task)
    end
    return nothing
end

function runtime_enq_work_rev(task::Task)
    if never_awaited!(task)
        join_team!(task)
        Base.enq_work(task)
    end
    await_reverse!(task)
    wait(task)
    # This is the reverse of task creation. The reverse of a wait can
    # run on a different task, which need not be the creator.
    collect_worker_growth!(task)
    return nothing
end

function nested_tangent_tasks(@nospecialize(fn), @nospecialize(dfn), @nospecialize(post), ssize::Int, ::Val{width}) where {width}
    task = new_task(NestedTangentTask(fn), post, ssize)
    width == 1 && return task_and_shadow(task, new_task(NestedTangentTask(dfn), post, ssize))
    dfns = dfn === nothing ? ntuple(Returns(nothing), Val(Int(width))) : dfn
    return task_and_shadow(task, map(NestedTangentLane(post, ssize), dfns))
end

struct NestedTangentLane
    post::Any
    ssize::Int
end
(lane::NestedTangentLane)(@nospecialize(dfn)) = new_task(NestedTangentTask(dfn), lane.post, lane.ssize)

# The annotation of the callable `fn` of a task, with the shadow `dfn` that a rule gets for it:
# `nothing` for a constant one, and the tuple of the lanes' shadows in a batched derivative. A
# mixed-activity callable has its shadow in a `Ref` (`newtask_fn_shadow`).
function annotated_task_body(fn::FT, dfn, ::Val{width}) where {FT, width}
    if dfn === nothing || guaranteed_const(FT)
        return Const(fn)
    elseif width == 1
        dfn isa Base.RefValue && !(fn isa Base.RefValue) && return MixedDuplicated(fn, dfn)
        return Duplicated(fn, dfn)
    else
        first(dfn) isa Base.RefValue && !(fn isa Base.RefValue) && return BatchMixedDuplicated(fn, dfn)
        return BatchDuplicated(fn, dfn)
    end
end

# The activity of the result of a task's body, for the derivative of the body.
function task_result_activity(@nospecialize(rt), mode::API.CDerivativeMode, width::Int)
    annotation = guess_activity(rt, mode)
    if annotation <: Const
        return Const
    elseif width != 1 && annotation <: Duplicated
        return BatchDuplicated{rt, width}
    elseif width != 1 && annotation <: MixedDuplicated
        return BatchMixedDuplicated{rt, width}
    end
    return annotation
end

function runtime_newtask_fwd(
        fn::FT1,
        dfn::FT2,
        post::Any,
        ssize::Int,
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
    ) where {FT1, FT2, width, RuntimeActivity, StrongZero}
    fn isa Union{TangentTask, NestedTangentTask, LaneTask} && return nested_tangent_tasks(fn, dfn, post, ssize, Val(width))
    tfn, tdfn = rederived_task(fn, dfn)
    rt = callee_primal_return_type(Forward, tfn, Tuple{})
    ft = forward_callee(rt, annotated_task_body(tfn, tdfn, Val(width)), ())
    annotation = task_result_activity(ft.val isa MayReturn ? Nothing : rt, API.DEM_ForwardMode, Int(width))
    forward = thunk(
        Val(0),
        Core.Typeof(ft),
        annotation,
        Tuple{},
        Val(API.DEM_ForwardMode),
        Val(Int(width)),
        Val((false,)),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero
    ) #=erriffuncwritten=#
    S = ((false,), RuntimeActivity, StrongZero)
    claimed = Threads.Atomic{Bool}(false)
    shadow = tangent_tasks(forward, ft, claimed, post, ssize, Val(Int(width)))
    st = ForwardTask{Core.Typeof(forward), Core.Typeof(ft), Core.Typeof(shadow), S, false}(forward, ft, shadow, claimed)
    return task_and_shadow(new_task(st, post, ssize), shadow)
end

tangent_task(forward::T, ft::FT, claimed, post, ssize, ::Val{Lane}) where {T, FT, Lane} =
    new_task(TangentTask{T, FT, Lane}(forward, ft, claimed), post, ssize)

# The shadow of a task in Forward mode, or the tuple of the lanes' shadows.
tangent_tasks(forward, ft, claimed, post, ssize, ::Val{1}) = tangent_task(forward, ft, claimed, post, ssize, Val(nothing))
@generated function tangent_tasks(forward, ft, claimed, post, ssize, ::Val{width}) where {width}
    lanes = Expr[]
    for lane in 1:width
        push!(lanes, :(tangent_task(forward, ft, claimed, post, ssize, Val($lane))))
    end
    return :(($(lanes...),))
end

function runtime_newtask_augfwd(
        fn::FT1,
        dfn::FT2,
        post::Any,
        ssize::Int,
        runtimeActivity::Val{RuntimeActivity},
        strongZero::Val{StrongZero},
        ::Val{width},
        ::Val{ModifiedBetween},
        ::Val{BelowPlain},
    ) where {FT1, FT2, width, ModifiedBetween, RuntimeActivity, StrongZero, BelowPlain}
    fn isa Union{TangentTask, NestedTangentTask, LaneTask} && return nested_tangent_tasks(fn, dfn, post, ssize, Val(width))
    # TODO make this AD subcall type stable
    tfn, tdfn = rederived_task(fn, dfn)
    ft = annotated_task_body(tfn, tdfn, Val(width))
    annotation = task_result_activity(callee_primal_return_type(Reverse, tfn, Tuple{}), API.DEM_ReverseModePrimal, Int(width))
    S = derivative_settings(ModifiedBetween, RuntimeActivity, StrongZero, BelowPlain)
    forward, adjoint = runtime_thunk(
        Val(0),
        Core.Typeof(ft),
        annotation,
        Tuple{},
        Val(API.DEM_ReverseModePrimal),
        Val(Int(width)),
        Val(ModifiedBetween),
        Val(true),
        Val(false),
        FFIABI,
        Val(false),
        runtimeActivity,
        strongZero,
        body_atomic_add(S),
    ) #=erriffuncwritten=#
    return newtask_split(forward, adjoint, ft, post, ssize, Val(S), Val(Int(width)))
end

# The tape of a task's body, which `runtime_thunk` only knows once it has compiled the body's
# derivative, so `runtime_newtask_augfwd` gets the thunks untyped and calls this with them.
task_tape_type(::Type{T}) where {T <: AugmentedForwardThunk} = EnzymeRules.tape_type(T)
task_tape_type(::Type) = Any

# Where the tasks keep the `Ref` that takes the adjoint of the body's result, or the tuple of
# the lanes' `Ref`s.
adjoint_ref(::Type, ::Val) = nothing
adjoint_ref(::Type{<:Union{Active{T}, MixedDuplicated{T}, BatchMixedDuplicated{T}}}, width::Val) where {T} =
    isconcretetype(T) ? Ref{lane_refs_type(T, width)}() : Ref{Any}()

lane_refs_type(::Type{T}, ::Val{1}) where {T} = Base.RefValue{T}
lane_refs_type(::Type{T}, ::Val{width}) where {T, width} = NTuple{width, Base.RefValue{T}}

struct NewLaneTask
    reverse::Task
    post::Any
    ssize::Int
end
(lane::NewLaneTask)(::Int) = new_task(LaneTask(lane.reverse), lane.post, lane.ssize)

# The shadow of a task in Reverse mode, whose reverse pass runs in `rtask`, or the tuple of the
# lanes' shadows.
reverse_shadow(rtask::Task, post, ssize, ::Val{1}) = rtask
reverse_shadow(rtask::Task, post, ssize, ::Val{width}) where {width} =
    (rtask, ntuple(NewLaneTask(rtask, post, ssize), Val(width - 1))...)

function newtask_split(
        forward::AugT, adjoint::AdjT, ft::FT, post::Any, ssize::Int, ::Val{S}, ::Val{width},
    ) where {AugT, AdjT, FT, S, width}
    tape = Ref{task_tape_type(AugT)}()
    dres = adjoint_ref(return_type(forward), Val(width))
    TapeRef = Core.Typeof(tape)
    AdjointRef = Core.Typeof(dres)
    waits = Threads.Atomic{Int}(0)
    reverse = ReverseTask{AdjT, FT, TapeRef, AdjointRef, S, false}(adjoint, ft, tape, dres, waits)
    rtask = new_task(is_below_plain(S) ? TeamReverse(reverse, ReverseMember()) : reverse, post, ssize)
    shadow = reverse_shadow(rtask, post, ssize, Val(width))
    ftask = new_task(
        AugmentedTask{AugT, FT, TapeRef, AdjointRef, Core.Typeof(shadow), S, false}(forward, ft, tape, dres, shadow, shared_output_seeds!()),
        post, ssize,
    )
    return task_and_shadow(ftask, shadow)
end

function link_loop_body!(mod, body, enzyme_ctx, value_table, job, entry_names::Vararg{String})
    merge_julia_value_table!(enzyme_ctx, body, value_table)
    # _thunk resolved the worker's Julia slots for this process. In a package
    # image the parent needs their names again, before LLVM can fold a load
    # (e.g. the GrowthCallee type check) into a process-local address.
    retains_derivatives(job) && make_slots_symbolic!(body, enzyme_ctx)
    return _link_thunk_module!(mod, body, entry_names...)
end

function _link_thunk_module!(mod::LLVM.Module, cmod::LLVM.Module, entry_names::Vararg{String})
    modfns = mod.functions
    entries = Set{LLVM.Function}()
    renamed = entry_names
    for (i, fname) in pairs(entry_names)
        f = cmod.functions[fname]
        push!(entries, f)
        if haskey(modfns, fname)
            idx = 1
            newname = "$(fname).$(idx)"
            while haskey(modfns, newname) || haskey(cmod.functions, newname)
                idx += 1
                newname = "$(fname).$(idx)"
            end
            LLVM.name!(f, newname)
            renamed = Base.setindex(renamed, newname, i)
        end
    end
    for gv in Iterators.flatten((cmod.functions, cmod.globals))
        (gv in entries || isdeclaration(gv)) && continue
        if gv.linkage == LLVM.Linkage.External
            gv.linkage = LLVM.Linkage.Internal
        end
    end
    LLVM.link!(mod, cmod)
    return renamed
end

@inline function threadsfor_common(orig, gutils, B, mode, enzyme_ctx, tape = nothing)

    mod = orig.parent.parent.parent

    llvmfn = orig.called_operand
    mi = nothing
    for fattr in collect(llvmfn.function_attributes)
        if isa(fattr, LLVM.StringAttribute) && fattr.kind == "enzymejl_mi"
            ptr = reinterpret(Ptr{Cvoid}, parse(UInt, fattr.value))
            mi = Base.unsafe_pointer_to_objref(ptr)
            break
        end
    end

    funcT = mi.specTypes.parameters[2]

    # Since JuliaLang/julia#63184, `threading_run` does not specialize on the loop
    # body, so the body is passed boxed and its type is only known at the call site.
    boxed = funcT === Any
    if boxed
        legal, funcT, _ = abs_typeof(orig.operands[1], enzyme_ctx)
        if !legal || !Base.isconcretetype(funcT)
            # Nor is it known at the call site. The caller then dispatches on the type of
            # the body at runtime, see `threadsfor_dynamic`.
            return nothing
        end
    end

    # Enzyme's own derivative of a loop runs a callable that reaches the body's derivative
    # through an address. Differentiating that callable takes the one that asks for the
    # body's derivative instead (see `ForwardPFor`).
    rederived = rederived_body(funcT) !== funcT
    funcT = rederived_body(funcT)

    e_tt = Tuple{Const{Int}}
    closure_mod = if mode == API.DEM_ForwardMode || isghostty(funcT)
        false
    else
        uncacheable = get_uncacheable(gutils, orig)
        uncacheable[1] != 0 || (!boxed && inline_roots_type(funcT) != 0 && uncacheable[2] != 0)
    end
    modifiedBetween = (closure_mod, false)

    world = enzyme_world()

    pfuncT = funcT

    mi2 = my_methodinstance(mode == API.DEM_ForwardMode ? Forward : Reverse, funcT, Tuple{map(eltype, e_tt.parameters)...}, world)
    @assert mi2 !== nothing

    refed = false

    # TODO: Clean this up and add to `nested_codegen!` asa feature
    width = Int(get_width(gutils))

    dupClosure = !guaranteed_const_nongen(funcT, world)
    if dupClosure
        if is_constant_value(gutils, orig.operands[1])
            dupClosure = false
            if !boxed && inline_roots_type(funcT) != 0
                if !is_constant_value(gutils, orig.operands[2])
                    dupClosure = true
                end
            end
        end
    end

    pdupClosure = dupClosure

    # Record compiled derivatives on the call site keyed by activity/caching flags so
    # multiple call sites (or differentiations) sharing `threading_run` do not collide.
    attr_key = "$(Int(dupClosure))_$(width)_$(Int(closure_mod))_$(Int(get_runtime_activity(gutils)))_$(Int(get_strong_zero(gutils)))"
    tapetype_attr = "enzymejl_tapetype_" * attr_key
    forward_attr = "enzymejl_forward_" * attr_key
    augforward_attr = "enzymejl_augforward_" * attr_key
    adjoint_attr = "enzymejl_adjoint_" * attr_key

    fwdmodenm = nothing
    augfwdnm = nothing
    adjointnm = nothing
    TapeType = nothing
    attributes = orig.function_attributes
    for fattr in collect(attributes)
        if isa(fattr, LLVM.StringAttribute)
            if fattr.kind == tapetype_attr
                ptr = reinterpret(Ptr{Cvoid}, parse(UInt, fattr.value))
                TapeType = Base.unsafe_pointer_to_objref(ptr)
            elseif fattr.kind == forward_attr
                fwdmodenm = fattr.value
            elseif fattr.kind == augforward_attr
                augfwdnm = fattr.value
            elseif fattr.kind == adjoint_attr
                adjointnm = fattr.value
            end
        end
    end

    subfunc = nothing

    dFT = (dupClosure ? (width == 1 ? Duplicated : (BatchDuplicated{T, Int(width)} where {T})) : Const){funcT}

    if mode == API.DEM_ForwardMode
        if fwdmodenm === nothing
            etarget = Compiler.EnzymeTarget()
            eparams = Compiler.EnzymeCompilerParams(
                Tuple{dFT, e_tt.parameters...},
                API.DEM_ForwardMode,
                width,
                Const{Nothing},
                true,
                true,
                modifiedBetween,
                false,
                false,
                UnknownTapeType,
                FFIABI,
                false,
                get_runtime_activity(gutils),
                get_strong_zero(gutils),
                Compiler.linked_default_atomic_add(enzyme_ctx),
            ) #=ErrIfFuncWritten=#
            ejob = Compiler.CompilerJob(
                mi2,
                CompilerConfig(etarget, eparams; kernel = false),
                world,
            )

            cmod, edges, fwdmodenm, _, _, _, value_table = _thunk(ejob, false) #=postopt=#

            (fwdmodenm,) = link_loop_body!(mod, cmod, enzyme_ctx, value_table, ejob, fwdmodenm)

            push!(attributes, StringAttribute(forward_attr, fwdmodenm))
            push!(
                mod.functions[fwdmodenm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[fwdmodenm])
        end
        thunkTy = ForwardModeThunk{
            Ptr{Cvoid},
            dFT,
            Const{Nothing},
            e_tt,
            width,
            false,
        }  #=returnPrimal=#
        subfunc = mod.functions[fwdmodenm]

    elseif mode == API.DEM_ReverseModePrimal || mode == API.DEM_ReverseModeGradient
        if dupClosure
            if !guaranteed_nonactive(funcT, world)
                refed = true
                e_tt = Tuple{width == 1 ? Duplicated{Base.RefValue{funcT}} : BatchDuplicated{Base.RefValue{funcT}, Int(width)}, e_tt.parameters...}
                funcT = Core.Typeof(referenceCaller)
                dupClosure = false
                modifiedBetween = (false, modifiedBetween...)
                mi2 = my_methodinstance(mode == API.DEM_ForwardMode ? Forward : Reverse, funcT, Tuple{map(eltype, e_tt.parameters)...}, world)
                @assert mi2 !== nothing
                dFT = (dupClosure ? (width == 1 ? Duplicated : (BatchDuplicated{T, Int(width)} where {T})) : Const){funcT}
            end
        end

        if augfwdnm === nothing || adjointnm === nothing
            etarget = Compiler.EnzymeTarget()
            eparams = Compiler.EnzymeCompilerParams(
                Tuple{dFT, e_tt.parameters...},
                API.DEM_ReverseModePrimal,
                width,
                Const{Nothing},
                true,
                true,
                modifiedBetween,
                false,
                false,
                UnknownTapeType,
                FFIABI,
                false,
                get_runtime_activity(gutils),
                get_strong_zero(gutils),
                Compiler.linked_default_atomic_add(enzyme_ctx),
            ) #=ErrIfFuncWritten=#
            ejob = Compiler.CompilerJob(
                mi2,
                CompilerConfig(etarget, eparams; kernel = false),
                world,
            )

            cmod, edges, adjointnm, augfwdnm, TapeType, _, value_table = _thunk(ejob, false) #=postopt=#

            (augfwdnm, adjointnm) = link_loop_body!(mod, cmod, enzyme_ctx, value_table, ejob, augfwdnm, adjointnm)

            push!(attributes, StringAttribute(augforward_attr, augfwdnm))
            push!(
                mod.functions[augfwdnm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[augfwdnm])

            push!(attributes, StringAttribute(adjoint_attr, adjointnm))
            push!(
                mod.functions[adjointnm].function_attributes,
                EnumAttribute(:alwaysinline),
            )
            permit_inlining!(mod.functions[adjointnm])

            push!(
                attributes,
                StringAttribute(
                    tapetype_attr,
                    string(convert(UInt, unsafe_to_pointer(TapeType))),
                ),
            )

        end

        if mode == API.DEM_ReverseModePrimal
            thunkTy = AugmentedForwardThunk{
                Ptr{Cvoid},
                dFT,
                Const{Nothing},
                e_tt,
                width,
                true,
                TapeType,
            } #=returnPrimal=#
            subfunc = mod.functions[augfwdnm]
        else
            thunkTy = AdjointThunk{
                Ptr{Cvoid},
                dFT,
                Const{Nothing},
                e_tt,
                width,
                TapeType,
            }
            subfunc = mod.functions[adjointnm]
        end
    else
        @assert "Unknown mode"
    end

    ppfuncT = pfuncT
    dpfuncT = width == 1 ? pfuncT : NTuple{Int(width), pfuncT}

    if refed
        dpfuncT = Base.RefValue{dpfuncT}
        pfuncT = Base.RefValue{pfuncT}
    end

    dfuncT = pfuncT
    if pdupClosure
        if width == 1
            dfuncT = Duplicated{dfuncT}
        else
            dfuncT = BatchDuplicated{dfuncT, Int(width)}
        end
    else
        dfuncT = Const{dfuncT}
    end

    vals = LLVM.Value[]

    alloctx = LLVM.IRBuilder()
    position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))
    ll_th = convert(LLVMType, thunkTy)
    al = alloca!(alloctx, ll_th)
    # The thunk is on the stack, and no object of the GC: its address must not be a tracked
    # pointer on the way. Julia's GC lowering roots a tracked pointer that is live across a
    # call, and the GC then reads the stack as an object. Optimization folds two casts into
    # one, but Julia compiles the thunks of the `InlineABI` without it at `-O0`, and always
    # while it generates an image.
    al = addrspacecast!(B, al, LLVM.PointerType(ll_th, Derived))
    push!(vals, al)
    @assert inline_roots_type(thunkTy) == 0

    copies = Tuple{LLVM.Value, LLVM.Value, LLVM.LLVMType}[]
    if !isghostty(dfuncT)

        llty = convert(LLVMType, dfuncT)

        num_arg_roots = inline_roots_type(llty)

        alloctx = LLVM.IRBuilder()
        position!(alloctx, LLVM.at_end(LLVM.BasicBlock(API.EnzymeGradientUtilsAllocationBlock(gutils))))

        llty_foralloca = if VERSION >= v"1.12" && num_arg_roots != 0
            strip_tracked_pointers(llty)
        else
            llty
        end

        al = alloca!(alloctx, llty_foralloca)
        al2 = if num_arg_roots != 0
            create_rooted_array(alloctx, num_arg_roots)
        end

        if !isghostty(ppfuncT)
            v = new_from_original(gutils, orig.operands[1])
            pllty = convert(LLVMType, ppfuncT)

            pv = nothing

            fwdbuilder = if mode == API.DEM_ReverseModeGradient
                B2 = LLVM.IRBuilder()
                position!(B2, LLVM.before(new_from_original(gutils, orig)))
                B2
            else
                B
            end

            if v.value_type != pllty
                if boxed
                    v = addrspacecast!(fwdbuilder, v, LLVM.PointerType(pllty, Derived))
                end
                pv = v
                v = load!(fwdbuilder, pllty, v)
            end

            if !boxed && inline_roots_type(ppfuncT) != 0
                v2 = new_from_original(gutils, orig.operands[2])
                v = recombine_value!(fwdbuilder, v, v2)
            end

            if mode == API.DEM_ReverseModeGradient
                v = lookup_value(gutils, v, B)
            end

        else
            v = makeInstanceOf(B, ppfuncT)
        end

        if refed
            val0 = val = emit_allocobj!(B, pfuncT)
            val = bitcast!(B, val, LLVM.PointerType(pllty, val.value_type.addrspace))
            val = addrspacecast!(B, val, LLVM.PointerType(pllty, Derived))

            if !(pv isa Nothing)
                push!(copies, (pv, val, pllty))
            end

            store!(B, v, val)

            if any_jltypes(pllty)
                emit_writebarrier!(B, get_julia_inner_types(B, val0, v))
            end
        else
            val0 = v
        end

        ptr = inbounds_gep!(
            B,
            llty,
            al,
            [LLVM.ConstantInt(LLVM.IntType(64), 0), LLVM.ConstantInt(LLVM.IntType(32), 0)],
        )

        if al2 !== nothing
            extract_roots_from_value!(B, val0, al2)
            T_jlvalue = LLVM.StructType(LLVMType[])
            T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
            al3 = gep!(B, T_prjlvalue, al2, LLVM.Value[ConstantInt(CountTrackedPointers(val0.value_type).count)])
        end

        store!(B, val0, ptr)

        if pdupClosure

            if !isghostty(ppfuncT)
                # Inverting an inactive pointer can emit the tuple of
                # lane pointers. Build it where we unpack the closure,
                # before its forward uses, even for the reverse rule.

                dv = invert_pointer(gutils, orig.operands[1], fwdbuilder)

                spllty = LLVM.LLVMType(API.EnzymeGetShadowType(width, pllty))
                pv = nothing

                dv2 = if !boxed && inline_roots_type(ppfuncT) != 0
                    invert_pointer(gutils, orig.operands[2], fwdbuilder)
                end

                # The closure's tracked pointers live in the roots array, so its bits
                # fields alone can make it inactive. Its shadow is then the primal
                # itself, so in forward mode start from zero rather than copying the
                # primal floats.
                const_bits = mode == API.DEM_ForwardMode && dv2 !== nothing &&
                    is_constant_value(gutils, orig.operands[1])

                if const_bits
                    if width == 1
                        dv = recombine_value!(fwdbuilder, LLVM.null(spllty), dv2)
                    else
                        shadowres = UndefValue(spllty)
                        for idx in 1:width
                            arg2 = extract_value!(fwdbuilder, dv2, idx - 1)
                            arg = recombine_value!(fwdbuilder, LLVM.null(pllty), arg2)
                            shadowres = insert_value!(fwdbuilder, shadowres, arg, idx - 1)
                        end
                        dv = shadowres
                    end
                elseif dv.value_type != spllty
                    pv = dv
                    if width == 1
                        if boxed
                            dv = addrspacecast!(fwdbuilder, dv, LLVM.PointerType(spllty, Derived))
                            pv = dv
                        end
                        dv = load!(fwdbuilder, spllty, dv)
                        if dv2 !== nothing
                            dv = recombine_value!(fwdbuilder, dv, dv2)
                        end
                    else
                        shadowres = UndefValue(spllty)
                        for idx in 1:width
                            arg = extract_value!(fwdbuilder, dv, idx - 1)
                            if boxed
                                arg = addrspacecast!(fwdbuilder, arg, LLVM.PointerType(pllty, Derived))
                            end
                            arg = load!(fwdbuilder, pllty, arg)
                            if dv2 !== nothing
                                arg2 = extract_value!(fwdbuilder, dv2, idx - 1)
                                arg = recombine_value!(fwdbuilder, arg, arg2)
                            end
                            shadowres = insert_value!(fwdbuilder, shadowres, arg, idx - 1)
                        end
                        dv = shadowres
                    end
                end

                if mode == API.DEM_ReverseModeGradient
                    dv = lookup_value(gutils, dv, B)
                end
            else
                @assert false
            end

            if refed
                dval0 = dval = emit_allocobj!(B, dpfuncT)
                dval =
                    bitcast!(B, dval, LLVM.PointerType(spllty, dval.value_type.addrspace))
                dval = addrspacecast!(B, dval, LLVM.PointerType(spllty, Derived))
                store!(B, dv, dval)
                if any_jltypes(spllty)
                    emit_writebarrier!(B, get_julia_inner_types(B, dval0, dv))
                end
                pvl = lookup_value(gutils, pv, B)
                if mode == API.DEM_ReverseModeGradient
                    if width == 1
                        copy_floats_into!(B, spllty, dval, pvl)
                    else
                        for idx in 1:width
                            arg = extract_value!(B, pvl, idx - 1)
                            g0 = inbounds_gep!(B, spllty, dval, LLVM.Value[LLVM.ConstantInt(Int64(0)), LLVM.ConstantInt(Int32(idx - 1))])
                            copy_floats_into!(B, pllty, g0, arg)
                        end
                    end
                end
                if pv !== nothing
                    push!(copies, (pv, dval, spllty))
                end
            else
                dval0 = dv
            end

            dptr = inbounds_gep!(
                B,
                llty,
                al,
                [
                    LLVM.ConstantInt(LLVM.IntType(64), 0),
                    LLVM.ConstantInt(LLVM.IntType(32), 1),
                ],
            )

            if al2 !== nothing
                extract_roots_from_value!(B, dval0, al3)
            end
            store!(B, dval0, dptr)
        end

        al = addrspacecast!(B, al, LLVM.PointerType(llty, Derived))

        push!(vals, al)

        if num_arg_roots != 0
            push!(vals, al2)

        end
    end

    if tape !== nothing
        push!(vals, tape)
    end

    lastarg = new_from_original(gutils, orig.arguments[end])
    if mode == API.DEM_ReverseModeGradient
        lastarg = lookup_value(gutils, lastarg, B)
    end
    push!(vals, lastarg)

    # What the body's derivative was compiled with beyond what `thunkTy` says (see `ForwardPFor`).
    settings = derivative_settings(
        modifiedBetween, get_runtime_activity(gutils), get_strong_zero(gutils), Compiler.below_plain_add(enzyme_ctx),
    )

    return refed, subfunc.name, dfuncT, vals, thunkTy, TapeType, copies, settings
end

# Since JuliaLang/julia#63184, `threading_run` does not specialize on the loop body. These
# do, so that the type of the body is known within them.
typed_threading_run(fun::F) where {F} = Base.Threads.threading_run(fun, false)
typed_threading_run_static(fun::F) where {F} = Base.Threads.threading_run(fun, true)

# Differentiate a call of `threading_run` whose loop body has no known type: call
# `typed_threading_run` instead, with a dynamic dispatch on the type of the body through
# `func` (`runtime_generic_fwd`, `runtime_generic_augfwd` or `runtime_generic_rev`).
function threadsfor_dynamic(orig, func, ReturnType, gutils, B, lookup, enzyme_ctx; tape = nothing)
    # Within `typed_threading_run` the type of the body is known. If it were not, this would
    # dispatch to itself without end.
    caller, _ = enzyme_custom_extract_mi(orig.parent.parent, false)
    typed = Union{typeof(typed_threading_run), typeof(typed_threading_run_static)}
    if caller !== nothing && Base.unwrap_unionall(caller.specTypes).parameters[1] <: typed
        throw(AssertionError("Could not determine the type of the Threads.@threads loop body $(string(orig.operands[1]))"))
    end
    @assert length(orig.arguments) == 2
    static = new_from_original(gutils, orig.arguments[2])
    if lookup
        static = lookup_value(gutils, static, B)
    end
    static = icmp!(B, LLVM.IntPredicate.NE, static, LLVM.ConstantInt(static.value_type, 0))
    callee = select!(
        B,
        static,
        unsafe_to_llvm(B, typed_threading_run_static),
        unsafe_to_llvm(B, typed_threading_run),
    )
    return generic_setup(orig, func, ReturnType, gutils, 1, B, lookup, enzyme_ctx; tape, callee, stop = 1)
end

function erase_threadsfor_primal!(gutils, orig, normal, normalR, repl)
    if normal !== nothing
        unsafe_store!(normalR, C_NULL)
    else
        ni = new_from_original(gutils, orig)
        API.EnzymeReplaceOriginalToNew(gutils, orig, repl)
        API.EnzymeGradientUtilsErase(gutils, ni)
    end
    return nothing
end

@register_fwd function threadsfor_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    common = threadsfor_common(orig, gutils, B, API.DEM_ForwardMode, enzyme_ctx)
    if common === nothing
        cal = threadsfor_dynamic(
            orig, runtime_generic_fwd, AnyArray(1 + Int(get_width(gutils))), gutils, B, false, enzyme_ctx,
        )
        erase_threadsfor_primal!(gutils, orig, normal, normalR, cal)
        return false
    end

    _, sname, dfuncT, vals, thunkTy, _, _, settings = common

    tt = Tuple{thunkTy, dfuncT, Val{settings}, Bool}
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_fwd, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    cal = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, cal, orig)

    # Delete the primal code
    erase_threadsfor_primal!(gutils, orig, normal, normalR, cal)
    return false
end

@register_aug function threadsfor_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()

    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    shadow =
        (unsafe_load(shadowR) != C_NULL) ? LLVM.Instruction(unsafe_load(shadowR)) : nothing

    common = threadsfor_common(orig, gutils, B, API.DEM_ReverseModePrimal, enzyme_ctx)
    if common === nothing
        width = Int(get_width(gutils))
        sret = threadsfor_dynamic(
            orig, runtime_generic_augfwd, AnyArray(2 + width), gutils, B, false, enzyme_ctx,
        )
        T_prjlvalue = LLVM.PointerType(LLVM.StructType(LLVMType[]), Tracked)
        AT = LLVM.ArrayType(T_prjlvalue, 2 + width)
        tape = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(1 + width)]),
        )
        erase_threadsfor_primal!(gutils, orig, normal, normalR, tape)
        unsafe_store!(tapeR, tape.ref)
        return false
    end

    byRef, sname, dfuncT, vals, thunkTy, _, copies, settings = common

    tt = Tuple{
        thunkTy,
        dfuncT,
        Val{any_jltypes(EnzymeRules.tape_type(thunkTy))},
        Val{byRef},
        Val{settings},
        Bool,
    }
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_augfwd, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    tape = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, tape, orig)

    if !any_jltypes(EnzymeRules.tape_type(thunkTy))
        if tape.value_type != convert(LLVMType, Ptr{Cvoid})
            tape = LLVM.ConstantInt(0)
            @safe_warn "Illegal calling convention for threadsfor augfwd"
        end
    end

    # Delete the primal code
    erase_threadsfor_primal!(gutils, orig, normal, normalR, tape)

    unsafe_store!(tapeR, tape.ref)

    return false
end

@register_rev function threadsfor_rev(B, orig, gutils, tape)
    mod = orig.parent.parent.parent
    enzyme_ctx = enzyme_context()
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return
    end

    require_growth_frame!(mod)
    common = threadsfor_common(orig, gutils, B, API.DEM_ReverseModeGradient, enzyme_ctx, tape)
    if common === nothing
        threadsfor_dynamic(orig, runtime_generic_rev, Nothing, gutils, B, true, enzyme_ctx; tape)
        return nothing
    end

    byRef, sname, dfuncT, vals, thunkTy, TapeType, copies, settings = common

    STT = if !any_jltypes(TapeType)
        Ptr{TapeType}
    else
        Vector{TapeType}
    end

    tt = Tuple{
        thunkTy,
        dfuncT,
        Val{any_jltypes(EnzymeRules.tape_type(thunkTy))},
        Val{byRef},
        Val{settings},
        STT,
        Bool,
    }
    mode = get_mode(gutils)
    entry = nested_codegen!(mode, mod, runtime_pfor_rev, tt)
    push!(entry.function_attributes, EnumAttribute(:alwaysinline))

    pval = mod.functions[sname]
    if VERSION < v"1.12"
        pval = const_ptrtoint(pval, convert(LLVMType, Ptr{Cvoid}))
    end
    pval = LLVM.ConstantArray(pval.value_type, [pval])
    store!(B, pval, vals[1])

    cal = LLVM.call!(B, entry.function_type, entry, vals)
    debug_from_orig!(gutils, cal, orig)

    for (pv, val, pllty) in copies
        ld = load!(B, pllty, val)
        pv = lookup_value(gutils, pv, B)
        store!(B, ld, pv)
    end
    return nothing
end

# Return the `fn`, `post` and `ssize` operands of a call that makes a task.
# If `offset === nothing`, the call is `ccall(:jl_new_task, ..., fn, post, ssize)`.
# Julia 1.14 and later use the builtin `Core._task(fn, ssize[, invoked])` through
# `julia.call`. Then `offset` is the index of the operand before the arguments.
# The builtin has no `post` argument. Thus `post` is `nothing`.
# The optional `invoked` operand refers to the original closure.
# The rules do not use it.
function newtask_operands(B, orig, gutils, offset)
    if offset === nothing
        fn = orig.operands[1]
        post = new_from_original(gutils, orig.operands[2])
        ssize = (sizeof(Int) == sizeof(Int64) ? emit_box_int64! : emit_box_int32!)(
            B,
            new_from_original(gutils, orig.operands[3]),
        )
    else
        fn = orig.operands[offset + 1]
        post = unsafe_to_llvm(B, nothing)
        ssize = new_from_original(gutils, orig.operands[offset + 2])
    end
    return fn, post, ssize
end

function newtask_fn_shadow(B, orig, gutils, fn, width)
    if is_constant_value(gutils, fn)
        return unsafe_to_llvm(B, nothing)
    end
    inv_fn = invert_pointer(gutils, fn, B)
    if width == 1
        return inv_fn
    end
    dfns = LLVM.Value[extract_value!(B, inv_fn, idx - 1) for idx in 1:width]
    dfn = emit_tuple!(B, dfns, enzyme_context())
    if isa(dfn, LLVM.Instruction)
        debug_from_orig!(gutils, dfn, orig)
    end
    return dfn
end

# Call the function of `vals` that makes a task and its shadow, or the shadow of each lane
# (`task_and_shadow`), and store them.
function store_task_pair!(B, orig, gutils, vals, normalR, shadowR)
    ntask = emit_apply_generic!(B, vals)
    debug_from_orig!(gutils, ntask, orig)

    width = Int(get_width(gutils))
    T_jlvalue = LLVM.StructType(LLVMType[])
    T_prjlvalue = LLVM.PointerType(T_jlvalue, Tracked)
    AT = LLVM.ArrayType(T_prjlvalue, 1 + width)
    sret = LLVM.addrspacecast!(B, ntask, LLVM.PointerType(T_jlvalue, Derived))
    sret = LLVM.pointercast!(B, sret, LLVM.PointerType(AT, Derived))

    if shadowR != C_NULL && unsafe_load(shadowR) != C_NULL
        shadows = LLVM.UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            shadow = LLVM.load!(
                B,
                T_prjlvalue,
                LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(idx)]),
            )
            shadows = width == 1 ? shadow : insert_value!(B, shadows, shadow, idx - 1)
        end
        unsafe_store!(shadowR, shadows.ref)
    end

    if normalR != C_NULL
        normal = LLVM.load!(
            B,
            T_prjlvalue,
            LLVM.inbounds_gep!(B, AT, sret, [LLVM.ConstantInt(0), LLVM.ConstantInt(0)]),
        )
        unsafe_store!(normalR, normal.ref)
    end
    return nothing
end

function common_newtask_fwd(offset, B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)
    mode = get_mode(gutils)

    fn, post, ssize = newtask_operands(B, orig, gutils, offset)
    vals = LLVM.Value[
        unsafe_to_llvm(B, runtime_newtask_fwd),
        new_from_original(gutils, fn),
        newtask_fn_shadow(B, orig, gutils, fn, width),
        post,
        ssize,
        unsafe_to_llvm(B, Val(get_runtime_activity(gutils))),
        unsafe_to_llvm(B, Val(get_strong_zero(gutils))),
        unsafe_to_llvm(B, Val(width)),
    ]

    store_task_pair!(B, orig, gutils, vals, normalR, shadowR)
    return false
end

function common_newtask_augfwd(offset, B, orig, gutils, normalR, shadowR, tapeR)
    # fn, dfn = augmentAndGradient(fn)
    # t = jl_new_task(fn)
    # # shadow t
    # dt = jl_new_task(dfn)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end

    width = get_width(gutils)
    mode = get_mode(gutils)

    uncacheable = get_uncacheable(gutils, orig)
    fn_idx = offset === nothing ? 1 : offset + 1
    ModifiedBetween = (uncacheable[fn_idx] != 0,)

    fn, post, ssize = newtask_operands(B, orig, gutils, offset)
    vals = LLVM.Value[
        unsafe_to_llvm(B, runtime_newtask_augfwd),
        new_from_original(gutils, fn),
        newtask_fn_shadow(B, orig, gutils, fn, width),
        post,
        ssize,
        unsafe_to_llvm(B, Val(get_runtime_activity(gutils))),
        unsafe_to_llvm(B, Val(get_strong_zero(gutils))),
        unsafe_to_llvm(B, Val(width)),
        unsafe_to_llvm(B, Val(ModifiedBetween)),
        unsafe_to_llvm(B, Val(Compiler.below_plain_add(enzyme_context()))),
    ]

    store_task_pair!(B, orig, gutils, vals, normalR, shadowR)
    return false
end

@register_fwd function newtask_fwd(B, orig, gutils, normalR, shadowR)
    return common_newtask_fwd(nothing, B, orig, gutils, normalR, shadowR)
end

@register_aug function newtask_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    return common_newtask_augfwd(nothing, B, orig, gutils, normalR, shadowR, tapeR)
end

@register_rev function newtask_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function set_task_tid_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig.operands[1])
        return true
    end

    inv = invert_pointer(gutils, orig.operands[1], B)
    width = get_width(gutils)
    if width == 1
        nops = LLVM.Value[inv, new_from_original(gutils, orig.operands[2])]
        valTys = API.CValueType[API.VT_Shadow, API.VT_Primal]
        cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, nops, valTys, false) #=lookup=#
        debug_from_orig!(gutils, cal, orig)
        cal.callconv = orig.callconv
    else
        for idx in 1:width
            nops = LLVM.Value[
                extract_value!(B, inv, idx - 1),
                new_from_original(gutils, orig.operands[2]),
            ]
            valTys = API.CValueType[API.VT_Shadow, API.VT_Primal]
            cal = call_samefunc_with_inverted_bundles!(B, gutils, orig, nops, valTys, false) #=lookup=#

            debug_from_orig!(gutils, cal, orig)
            cal.callconv = orig.callconv
        end
    end

    return false
end

@register_aug function set_task_tid_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    set_task_tid_fwd(B, orig, gutils, normalR, shadowR)
end

@register_rev function set_task_tid_rev(B, orig, gutils, tape)
    return nothing
end

@register_fwd function enq_work_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end

    return false
end

@register_aug function enq_work_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    enq_work_fwd(B, orig, gutils, normalR, shadowR)
end

# Call `rule`, one of the functions `runtime_*(task)`, with the task of the reverse pass: the
# shadow of the task that `orig` starts or waits for.
function emit_task_rule!(B, orig, gutils, rule, shadowtask)
    cal = emit_apply_generic!(B, LLVM.Value[unsafe_to_llvm(B, rule), shadowtask])
    debug_from_orig!(gutils, cal, orig)
    return nothing
end

# The task of the reverse pass of the task that `orig` starts or waits for: its shadow, the
# first lane's of several (see `LaneTask`).
function reverse_task(B, gutils, orig)
    return first_lane(B, gutils, invert_pointer(gutils, orig.operands[1], B))
end

# The same in the reverse pass, which has to look the shadow up before it takes the lane: only
# values of the forward pass can be looked up.
function lookup_reverse_task(B, gutils, orig)
    shadowtask = invert_pointer(gutils, orig.operands[1], B)
    return first_lane(B, gutils, lookup_value(gutils, shadowtask, B))
end

first_lane(B, gutils, shadow) = get_width(gutils) == 1 ? shadow : extract_value!(B, shadow, 0)

# Whether a call that starts or waits for a task needs no derivative. The shadow of a
# constant task is that task, which has no reverse pass.
function is_constant_task(gutils, orig)
    return is_constant_value(gutils, orig.operands[1]) ||
        (is_constant_value(gutils, orig) && is_constant_inst(gutils, orig))
end

@register_rev function enq_work_rev(B, orig, gutils, tape)
    is_constant_task(gutils, orig) && return nothing
    require_growth_frame!(LLVM.parent(LLVM.parent(B.insert_block)))
    emit_task_rule!(B, orig, gutils, runtime_enq_work_rev, lookup_reverse_task(B, gutils, orig))
    return nothing
end

@register_fwd function wait_fwd(B, orig, gutils, normalR, shadowR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    return false
end

@register_aug function wait_augfwd(B, orig, gutils, normalR, shadowR, tapeR)
    if is_constant_value(gutils, orig) && is_constant_inst(gutils, orig)
        return true
    end
    normal =
        (unsafe_load(normalR) != C_NULL) ? LLVM.Instruction(unsafe_load(normalR)) : nothing
    if shadowR != C_NULL && normal !== nothing
        width = get_width(gutils)
        shadowres = UndefValue(LLVM.LLVMType(API.EnzymeGetShadowType(width, orig.value_type)))
        for idx in 1:width
            if width == 1
                shadowres = normal
            else
                shadowres = insert_value!(B, shadowres, normal, idx - 1)
            end
        end
        unsafe_store!(shadowR, shadowres.ref)
    end
    is_constant_task(gutils, orig) ||
        emit_task_rule!(B, orig, gutils, runtime_wait_aug, reverse_task(B, gutils, orig))
    return false
end

@register_rev function wait_rev(B, orig, gutils, tape)
    is_constant_task(gutils, orig) && return nothing
    emit_task_rule!(B, orig, gutils, runtime_wait_rev, lookup_reverse_task(B, gutils, orig))
    return nothing
end
