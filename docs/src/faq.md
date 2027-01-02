```@meta
CurrentModule = Enzyme
DocTestSetup = quote
    using Enzyme
end
```

# Frequently asked questions

## Supplying a gradient

Use [`WithGradient`](@ref) when a scalar-valued function already has a gradient,
including a native library whose implementation Enzyme cannot differentiate.
Wrapping the function explicitly selects the supplied derivative:

```@example supplied_gradient
using Enzyme

quadratic(x) = sum(abs2, x)
quadratic_with_gradient(x) = (quadratic(x), 2 .* x)
f = WithGradient(quadratic, quadratic_with_gradient)
x = [1.0, -2.0, 3.0]

@assert f(x) == 14.0
@assert gradient(Reverse, Const(f), x) == ([2.0, -4.0, 6.0],)
@assert autodiff(Forward, Const(f), Duplicated(x, ones(3))) == (4.0,)
```

The provider returns the value and gradient together. Both callables must leave
the input unchanged and agree on the value. An array gradient must have the
input's axes. Enzyme treats captured data as constant, contracts the gradient
with Forward tangents, and accumulates seeded Reverse gradients into existing
adjoints. Reverse mode copies an array gradient into its tape, allowing the
provider to reuse its output buffer.

The wrapper supports floating-point scalars and arrays, including batched
derivatives. Its work and storage are linear in the input size; it does not
construct a Jacobian. Higher derivatives require differentiable provider code
or derivative rules for the provider.

## Implementing pullbacks

In combined reverse mode, Enzyme's [`autodiff`](@ref) function can only handle functions with scalar output (this is not true for split reverse mode, aka `autodiff_thunk`).
To implement pullbacks (back-propagation of gradients/tangents) for array-valued functions, use a mutating function that returns `nothing` and stores its result in one of the arguments, which must be passed wrapped in a [`Duplicated`](@ref).
Regardless of AD mode, this mutating function will be much more efficient anyway than one which allocates the output.

Given a function `mymul!` that performs the equivalent of `R = A * B` for matrices `A` and `B`, and given a gradient (tangent) `∂z_∂R`, we can compute `∂z_∂A` and `∂z_∂B` like this:

```@example pullback
using Enzyme, Random

function mymul!(R, A, B)
    @assert axes(A,2) == axes(B,1)
    @inbounds @simd for i in eachindex(R)
        R[i] = 0
    end
    @inbounds for j in axes(B, 2), i in axes(A, 1)
        @inbounds @simd for k in axes(A,2)
            R[i,j] += A[i,k] * B[k,j]
        end
    end
    nothing
end

Random.seed!(1234)
A = rand(5, 3)
B = rand(3, 7)

R = zeros(size(A,1), size(B,2))
∂z_∂R = rand(size(R)...)  # Some gradient/tangent passed to us
∂z_∂R0 = copyto!(similar(∂z_∂R), ∂z_∂R)  # exact copy for comparison

∂z_∂A = zero(A)
∂z_∂B = zero(B)

Enzyme.autodiff(Reverse, mymul!, Const, Duplicated(R, ∂z_∂R), Duplicated(A, ∂z_∂A), Duplicated(B, ∂z_∂B))
```

Now we have:

```@example pullback
R ≈ A * B            &&
∂z_∂A ≈ ∂z_∂R0 * B'  &&  # equivalent to Zygote.pullback(*, A, B)[2](∂z_∂R)[1]
∂z_∂B ≈ A' * ∂z_∂R0      # equivalent to Zygote.pullback(*, A, B)[2](∂z_∂R)[2]
```

Note that the result of the backpropagation is *added to* `∂z_∂A` and `∂z_∂B`, they act as accumulators for gradient information.

## Identical types in `Duplicated` / Memory Layout

Enzyme checks that `x` and `∂f_∂x` have the same types when constructing objects of type `Duplicated`, `DuplicatedNoNeed`, `BatchDuplicated`, etc.
This is not a mathematical or practical requirement within Enzyme, but rather a guardrail to prevent user error.
The memory locations of the shadow `∂f_∂x` can only be accessed in the derivative function `∂f` if the corresponding memory locations of the variable `x` are accessed by the function `f`.
Imposing that the variable `x` and shadow `∂f_∂x` have the same type is a heuristic way to ensure that they have the same data layout.
This helps prevent some user errors, for instance when the provided shadow cannot be accessed at the relevant memory locations.

In some ways, type equality is too strict: two different types can have the same data layout.
For instance, a vector and a view of a matrix column are arranged identically in memory.
But in other ways it is not strict enough.
Suppose you have a function `f(x) = x[7]`.
If you call `Enzyme.autodiff(Reverse, f, Duplicated(ones(10), ones(1))`, the type check alone will not be sufficient.
Since the original code accesses `x[7]`, the derivative code will try to set `∂f_∂x[7]`.
The length is not encoded in the type, so Julia cannot provide a high-level error before running `autodiff`, and the user may end up with a segfault (or other memory error) when running the generated derivative code.
Another typical example is sparse arrays, for which the sparsity pattern of `x` and `∂f_∂x` should be identical.

To make sure that `∂f_∂x` has the right data layout, create it with `∂f_∂x = Enzyme.make_zero(x)`.

Do not write such a shadow as a literal in a function if its fields have no concrete type.
With `struct P; a; b; end`, Julia creates `P(0.0, 0.0)` and its two numbers only once, so each call would add to the derivatives of the call before.
`Enzyme.make_zero` creates new numbers in each call.

### Circumventing Duplicated Restrictions / Advanced Memory Layout

Advanced users may leverage Enzyme's memory semantics (only touching locations in the shadow that were touched in the primal) for additional performance/memory savings, at the obvious cost of potential safety if used incorrectly.

Consider the following function that loads from offset 47 of a Ptr

```jldoctest dup
function f(ptr)
    x = unsafe_load(ptr, 47)
    x * x
end

ptr = Base.reinterpret(Ptr{Float64}, Libc.malloc(100*sizeof(Float64)))
unsafe_store!(ptr, 3.14, 47)

f(ptr)

# output
9.8596
```

The recommended (and guaranteed sound) way to differentiate this is to pass in a shadow pointer that is congruent with the primal. That is to say, its length (and recursively for any sub types) are equivalent to the primal.

```jldoctest dup
ptr = Base.reinterpret(Ptr{Float64}, Libc.malloc(100*sizeof(Float64)))
unsafe_store!(ptr, 3.14, 47)
dptr = Base.reinterpret(Ptr{Float64}, Libc.calloc(100*sizeof(Float64), 1))

autodiff(Reverse, f, Duplicated(ptr, dptr))

unsafe_load(dptr, 47)

# output
6.28
```

However, since we know the original function only reads from one float64, we could choose to only allocate a single float64 for the shadow, as long as we ensure that loading from offset 47 (the only location accessed) is in bounds.

```jldoctest dup
ptr = Base.reinterpret(Ptr{Float64}, Libc.malloc(100*sizeof(Float64)))
unsafe_store!(ptr, 3.14, 47)
dptr = Base.reinterpret(Ptr{Float64}, Libc.calloc(sizeof(Float64), 1))

# offset the pointer to have unsafe_load(dptr, 47) access the 0th byte of dptr
# since julia one indexes we subtract 46 * sizeof(Float64) here
autodiff(Reverse, f, Duplicated(ptr, dptr - 46 * sizeof(Float64)))

# represents the derivative of the 47'th elem of ptr, 
unsafe_load(dptr)

# output
6.28
```

However, this style of optimization is not specific to Enzyme, or AD, as one could have done the same thing on the primal code where it only passed in one float. The difference, here however, is that performing these memory-layout tricks safely in Enzyme requires understanding the access patterns of the generated derivative code -- like discussed here.


```jldoctest dup
ptr = Base.reinterpret(Ptr{Float64}, Libc.calloc(sizeof(Float64), 1))
unsafe_store!(ptr, 3.14)
# offset the pointer to have unsafe_load(ptr, 47) access the 0th byte of dptr
# again since julia one indexes we subtract 46 * sizeof(Float64) here
f(ptr - 46 * sizeof(Float64))

# output
9.8596
```

### `const` fields of a shadow

Reverse mode adds derivatives into the shadow of a mutable struct, also into fields that the struct declares `const`. The derivative that Enzyme stores there is right. But Julia assumes that a `const` field never changes, so code that reads the field from the shadow can get an earlier or a later value, without an error:

```julia
mutable struct Params
    const w::Float64
    y::Float64
end
energy(p) = p.w * p.y  # the derivative for `w` is `p.y`

function wrong_constructor(p)
    dp = Params(0.0, 0.0)
    Enzyme.autodiff(Reverse, energy, Active, Duplicated(p, dp))
    return dp.w  # 0.0, the value given to the constructor
end

function wrong_order(p, dp)
    Enzyme.autodiff(Reverse, energy, Active, Duplicated(p, dp))
    dw = dp.w
    Enzyme.make_zero!(dp)
    return dw  # 0.0, although `dp.w` was read before `make_zero!`
end
```

This concerns fields that hold numbers, or tuples and other immutable data with numbers in them. A `const` field that holds an array is not affected, because the derivative goes into the elements of the array.

The reliable way out is to leave out `const` for a field whose derivative you need. If you cannot change the struct, do both of these:

- Create the shadow with `Enzyme.make_zero`, not with the constructor. Julia can carry the constructor's values even into a function that is not inlined.
- Read the field in a function marked `@noinline`.

```jldoctest constfields
mutable struct Params
    const w::Float64
    y::Float64
end
energy(p) = p.w * p.y
@noinline weight(p) = p.w

function weight_derivative!(p, dp)
    Enzyme.autodiff(Reverse, energy, Active, Duplicated(p, dp))
    dw = weight(dp)
    Enzyme.make_zero!(dp)
    return dw
end

p = Params(2.0, 3.0)
dp = Enzyme.make_zero(p)
weight_derivative!(p, dp)

# output
3.0
```

## CUDA support

[CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) is only supported on Julia v1.7.0 and onwards. On v1.6, attempting to differentiate CUDA kernel functions will not use device overloads correctly and thus returns fundamentally wrong results.

Specifically, differentiating within device kernels is supported. See our [cuda tests](https://github.com/EnzymeAD/Enzyme.jl/blob/main/test/cuda.jl) for some examples. 

Differentiating through a heterogeneous (e.g. combined host and device) code presently requires defining a custom derivative that tells Enzyme that differentiating an `@cuda` call is done by performing `@cuda` of its generated derivative. For an example of this in Enzyme-C++ see [here](https://enzyme.mit.edu/getting_started/CUDAGuide/). Automating this for a better experience for CUDA.jl requires an update to [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl/pull/1869/files), and is now available for Kernel Abstractions.

Differentiating host-side code when accesses device memory (e.g. `sum(CuArray)`) is not yet supported, but in progress.

## Linear Algebra

Enzyme supports presently some, but not all of Julia's linear algebra library. This is because some of Julia's linear algebra library is not pure Julia code and calls external functions such as BLAS, LaPACK, CuBLAS, SuiteSparse, etc.

For all BLAS functions, Enzyme will generate a correct derivative function. If it is a `gemm` (matmul), `gemv` (matvec), `dot` (dot product), `axpy` (vector add and scale), and a few others, Enzyme will generate a fast derivative using another corresponding BLAS call.  For other BLAS functions, Enzyme will presently emit a warning `Fallback BLAS [functionname]` that indicates that Enzyme will differentiate this function by differentiating a serial implementation of BLAS. This will still work for all BLAS codes, but may be slower on a parallel platform.

Other libraries do not yet have derivatives (either fast or fallback) implemented within Enzyme. Supporting these is not a fundamental limitation, but requires implementing a rule in Enzyme describing how to differentiate them. Contributions welcome!

## Sparse arrays

Differentiating code using sparse arrays is supported, but care must be taken because backing arrays drop zeros in Julia (unless told not to).

```jldoctest sparse
using SparseArrays
a = sparse([2.0])
da1 = sparse([0.0]) # Incorrect: SparseMatrixCSC drops explicit zeros
Enzyme.autodiff(Reverse, sum, Active, Duplicated(a, da1))
da1

# output

1-element SparseVector{Float64, Int64} with 0 stored entries
```

```jldoctest sparse
da2 = sparsevec([1], [0.0]) # Correct: Prevent SparseMatrixCSC from dropping zeros
Enzyme.autodiff(Reverse, sum, Active, Duplicated(a, da2))
da2

# output

1-element SparseVector{Float64, Int64} with 1 stored entry:
  [1]  =  1.0
```


Sometimes, determining how to perform this zeroing can be complicated.
That is why Enzyme provides a helper function `Enzyme.make_zero` that does this automatically.

```jldoctest sparse
Enzyme.make_zero(a)
Enzyme.gradient(Reverse, sum, a)[1] # This calls make_zero(a)

# output

1-element SparseVector{Float64, Int64} with 1 stored entry:
  [1]  =  1.0
```

Some Julia libraries sparse linear algebra libraries call out to external C code like SuiteSparse which we don't presently implement derivatives for (we have some but have yet to complete all). If that case happens, Enzyme will throw a "no derivative found" error at the callsite of that function. This isn't a fundamental limitation, and is easily resolvable by writing a custom rule or internal Enzyme support. Help is certainly welcome :).

### Advanced Sparse arrays

Essentially the way Enzyme represents all data structures, including sparse data structures, is to have the shadow (aka derivative) memory be the same memory layout as the primal. Suppose you have an input data structure `x`. The derivative of `x` at byte offset 12 will be stored in the shadow dx at byte offset 12, etc.

This has the nice property that the storage for the derivative, including all intermediate computations, is the same as that of the primal (ignoring caching requirements for reverse mode).

It also means that any arbitrary data structure can be differentiated with respect to, and we don’t have any special handling required to register every data structure one could create.

This representation does have some caveats (e.g. see Identical types in `Duplicated` above).

Sparse data structures are often represented with say a Vector{Float64} that holds the actual elements, and a Vector{Int} that specifies the index n the backing array that corresponds to the true location in the overall vector.

We have no explicit special cases for sparse Data structures, so the layout semantics mentioned above is indeed what Enzyme uses.

Thus the derivative of a sparse array is to have a second backing array of the same size, and another Vector{Int} (of the same offsets).

As a concrete example, suppose we have the following: `x = { 3 : 2.7, 10 : 3.14 }`. In other words, a sparse data structure with two elements, one at index 3, another at index 10. This could be represented with the backing array being `[2.7, 3.14]` and the index array being `[3, 10]`.

A correctly zero-initialized shadow data structure would be to have a backing array of size 2 with zero’s, and an index array again being `[3, 10]`.

In this form the second element of the derivative backing array is used to store/represent the derivative of the second element of the original backing array, in other words the derivative at index 10.

Like mentioned above, a caveat here is that this correctly zero’d initializer is not the default produced by `sparse([0.0])` as this drops the zero elements from the backing array. Enzyme.make_zero recursively goes through your data structure to generate the shadows of the correct structure (and in this case would make a new backing array of appropriate size). The `make_zero` function is not special cased to sparsity, but just comes out as a result.

Internally, when differentiating a function this is the type of data structure that Enzyme builds and uses to represent variables. However, at the Julia level that there’s a bit of a sharp edge.

Consider a function `f(A(x))` where `x` is a scalar or dense input, `A(x)` returns a sparse array, and `f(A(x))` returns a scalar loss. 

The derivative that Enzyme creates for `A(x)` would create both the backing/index arrays for the original result A, as well as the equal sized backing/index arrays for the derivative.

For any program which generates sparse data structures internally, like the total program `f(A(x))`, this will always give you the answer you expect. Moreover, the memory requirements of the derivative will be the same as the primal (other AD tools will blow up the memory usage and construct dense derivatives where the primal was sparse).

The added caveat, however, comes when you differentiate a top level function that has a sparse array input. For example, consider the sparse `sum` function which adds up all elements. While in one definition, this function represents summing up all elements of the virtual sparse array (including the zero's which are never materialized), in a more literal sense this `sum` function will only add elements 3 and 10 of the input sparse array -- the only two nonzero elements -- or equivalently the sum of the whole backing array. Correspondingly Enzyme will update the sparse shadow data structure to mark both elements 3 and 10 as having a derivative of 1 (or more literally set all the elements of the backing array to derivative 1). These are the only variables that Enzyme needs to update, since they are the only variables read (and thus the only ones which have a non-zero derivative). Thus any function which may call this method and compose via the chain rule will only ever read the derivative of these two elements. This is why this memory-safe representation composes within Enzyme, though may produce counter-intuitive results at the top level.

If the name we gave to this data structure wasn’t "SparseArray" but instead "MyStruct" this is precisely the answer we would have desired. However, since the sparse array printer prints zeros for elements outside of the sparse backing array, this isn’t what one would expect. Making a nicer user conversion from Enzyme’s form of differential data structures, to the more natural "Julia" form where there is a semantic mismatch between what Julia intends a data structure to mean by name, and what is being discussed [here](https://github.com/EnzymeAD/Enzyme.jl/issues/1334).

The benefit of this representation is that : (1) all of our rules compose correctly (you get the correct answer for `f(A(x)`), (2) without the need to special case any sparse code, and (3) with the same memory/performance expectations as the original code.

## Activity of temporary storage

If you pass in any temporary storage which may be involved in an active computation to a function you want to differentiate, you must also pass in a duplicated temporary storage for use in computing the derivatives. For example, consider the following function which uses a temporary buffer to compute the result.

```jldoctest storage
function f(x, tmp, k, n)
    tmp[1] = 1.0
    for i in 1:n
        tmp[k] *= x
    end
    tmp[1]
end

# output

f (generic function with 1 method)
```

Marking the argument for `tmp` as Const (aka non-differentiable) means that Enzyme believes that all variables loaded from or stored into `tmp` must also be non-differentiable, since all values inside a non-differentiable variable must also by definition be non-differentiable. The derivative of what is stored in `tmp` would be lost, so Enzyme raises an error where it sees that a function uses a `Const` argument this way.
```jldoctest storage
try
    Enzyme.autodiff(Reverse, f, Active(1.2), Const(Vector{Float64}(undef, 1)), Const(1), Const(5))  # Incorrect
catch err
    err isa Enzyme.Compiler.EnzymeRuntimeActivityError
end

# output

true
```

Passing in a duplicated (e.g. differentiable) variable for `tmp` now leads to the correct answer.

```jldoctest storage
Enzyme.autodiff(Reverse, f, Active(1.2), Duplicated(Vector{Float64}(undef, 1), zeros(1)), Const(1), Const(5))  # Correct (returns 10.367999999999999 == 1.2^4 * 5)

# output

((10.367999999999999, nothing, nothing, nothing),)
```

A callable object can hold temporary storage too. Here the first call allocates the buffer. Later calls can reuse it.

```julia
struct Buffered
    slot::Base.RefValue{Union{Nothing, Vector{Float64}}}
end

function (b::Buffered)(u, x)
    z = b.slot[]
    if !(z isa Vector{Float64}) || length(z) != length(x)
        z = similar(x)
        b.slot[] = z
    end
    z .= exp.(u .* x)
    return sum(z)
end

b = Buffered(Ref{Union{Nothing, Vector{Float64}}}(nothing))
x = [0.0, 0.5, -0.25]
b(0.3, x)
Enzyme.autodiff(Reverse, Duplicated(b, Enzyme.make_zero(b)), Active, Active(0.3), Const(x))
```

With `Const(b)`, the reused buffer has no derivative storage. When a branch chooses between constant and active storage, or the function puts constant data beside active data in a tuple or an object, Enzyme can raise `EnzymeRuntimeActivityError` for the constant data if it sees a possible write of differentiated values and a read of the same data. The write and read can occur in separate helpers. The error identifies the argument when the compiler can trace it.

This check cannot catch every misuse. If a call hides the write, the derivative can still be wrong. Turning on runtime activity can also silently lose the derivative. Pass the object that owns the buffer as `Duplicated`.

## One array as both `Const` and `Duplicated`

The same array can be passed twice, as `Const(x)` for `W` and as `Duplicated(x, dx)` for `x`. `Const` asks for no derivative of what `W` holds when the function is called. What the function itself stores through `x` has a derivative, but a read through `W` gives it none. If the function reads an element through `W` after it has stored something there through `x`, part of the gradient would be lost, so Enzyme raises `EnzymeRuntimeActivityError`:

```julia
function f(W, x)
    x .= 2 .* x
    return sum(abs2, W)  # reads what the line before stored
end

x = [1.0, 2.0]
Enzyme.autodiff(Reverse, Const(f), Active, Const(x), Duplicated(x, zero(x)))  # raises
```

A function that reads each element before it overwrites it, such as `x .= W .* x`, keeps its right gradient. Two arrays that share no memory never raise.

One buffer can also hold constants in one part and what the function computes in another. Then nothing is lost:

```julia
function g(W, x)
    x[3] = 2 * x[1]
    return W[4] * x[3]  # the function never stores anything in element 4
end

x = [1.0, 2.0, 0.0, 5.0]
Enzyme.autodiff(Reverse, Const(g), Active, Const(x), Duplicated(x, zero(x)))
```

Which elements a function stores and reads is often only known when it runs. If the arguments share memory, the derivative therefore notes both and raises if they overlap. That error comes at the end of the function, which may have changed the arrays by then. In some cases the derivative cannot tell the elements, and all elements of the array count. That goes for functions that call themselves, for calls that Julia only resolves when they run, for arrays that change their size, and for a derivative that is differentiated again. Gaps can count, too: for a loop that skips elements, such as `x[3i] = …`, all elements from the first to the last one count, and if a function stores something in more than 16 separate places, so do elements in some of the gaps between them.

The array can also sit in a tuple, a struct, a view, a `Ref` or a callable, as in `Const((x, 1))` or `Const(view(x, 1:2))`. Two views of one array, such as two columns of a matrix, only count as sharing memory if they have an element in common.

The `Const` argument can also hold the array behind another object: in a vector of arrays, a `Dict`, a `Ref` inside a tuple, or a field whose type does not name it, such as `a::Any`. Where such an array is, is only known when the function runs. If the function may read one after it stored something, the derivative looks through what the function reads from the `Const` argument on every call, which takes longer the more arrays a vector or `Dict` holds. There, a function that reads each element before it overwrites it raises, too.

The `Duplicated` argument can hold the array in the same way, such as a work array in a nested model. Only arrays that the function writes there count, so the model can hold the constant data, too, as long as the function only reads it. If the function writes one array of a vector or `Dict`, all arrays in it count as written.

The same goes for an array that the function has from a global instead of an argument, such as a preallocated buffer in a `const` `Ref`:

```julia
const BUFFER = Ref(zeros(2))

function g(W, x)
    BUFFER[] .= 2 .* x
    return sum(abs2, W)  # reads the buffer if `W` is that array
end

Enzyme.autodiff(Reverse, Const(g), Active, Const(BUFFER[]), Duplicated(x, zero(x)))  # raises
```

What the function stores in a global has no derivative at all, so it raises as well if it reads the buffer back through the global:

```julia
h(x) = (BUFFER[] .= 2 .* x; sum(abs2, BUFFER[]))
Enzyme.autodiff(Reverse, Const(h), Active, Duplicated(x, zero(x)))  # raises
```

Pass the buffer as a `Duplicated` argument and use it through that argument, or allocate it in the function. A function that only reads the global array, or reads it before it stores something with a derivative there, does not raise. Neither does one that only adds to the array, such as a log.

The buffer can also come from a global container, such as `POOL[i]` in a vector of arrays or `TABLE[:work]` in a `Dict`. All arrays of one container count as one there, so a function that stores into one buffer of a pool and reads another one raises, too. If the global buffer is also passed as `Duplicated`, only what goes through the argument has a derivative.

Two arguments that are both `Const` raise in the same way, if they are the same array and the function reads through one what it stored through the other.

Some of these programs still give a wrong gradient without an error. Data from a global that is not declared `const` has no known type, so Julia looks up the functions that use it only when they are called. The check knows such a function by its name alone: it takes one that ends in `!` to store in its arguments, and any other one to only read them. It misses

- a store that such a function makes in another array, or in an argument although its name has no `!`
- a buffer that such a function returns, such as an entry of a `Dict` in a global that is not `const`
- an array that a global only refers to after the call has started.

The check follows the first two if the global is declared `const`, or has a type as in `global BUFFER::Vector{Float64} = zeros(3)`, so that Julia knows which function it calls.

## Reused zero shadows of constant data

A function can store constant data into a `Duplicated` argument, for example a view of a struct that holds a `Const` array beside active data, assigned to a `Duplicated` `Ref`. The stored struct then needs a shadow, and Enzyme gives the constant array a zero-filled copy as its part of that shadow. Derivatives written into that copy are discarded.

In combined Reverse mode (`autodiff(Reverse, ...)`), a later call can reuse the zero copy an earlier call stored at the same place instead of allocating a new one. This happens only when the differentiated function itself stores into one of its own `Duplicated` arguments, which it only writes and does not capture, when neither it nor anything it calls touches global memory or has unknown memory effects, and only when the copy

- was allocated by Enzyme itself,
- has the constant array's type and size,
- shares no memory with any argument or shadow of the call, and
- holds only positive zeros, for example after `make_zero!` of the output's shadow.

A copy the caller supplied is never reused, because Enzyme reads a caller's shadow only where the primal accesses the corresponding memory (see "Identical types in `Duplicated` / Memory Layout" above). Checking a copy reads all of it, so reusing it saves the allocation, not time proportional to its length.

As a consequence, a reference kept to an earlier call's output shadow may hold the same buffer as a later call's shadow:

```julia
kept = dbox[]
Enzyme.autodiff(Reverse, f, Active, Duplicated(x, dx), Duplicated(box, dbox), Const(data))
parent(kept).base === parent(dbox[]).base  # may be true
```

Copy what you need out of an output shadow before the next call. Do not pass an earlier output shadow, or part of it, as the shadow of another argument of a later call: Enzyme recognizes that only for arrays passed directly or held in inline fields of an argument.

## [Runtime Activity](@id faq-runtime-activity)

When computing the derivative of mutable variables, Enzyme also needs additional temporary storage space for the corresponding derivative variables. If an argument `tmp` is marked as Const, Enzyme does not have any temporary storage space for the derivatives!

Enzyme will error when they detect these latter types of situations, which we will refer to as `activity unstable`. This term is chosen to mirror the Julia notion of type-unstable code (e.g. where a type is not known at compile time). If an expression is activity unstable, it could either be constant, or active, depending on data not known at compile time. For example, consider the following:

```@example runtime
using Enzyme

function g(cond, active_var, constant_var)
    if cond
        return active_var
    else
        return constant_var
    end
end

x, dx = [1.0], [2.0];
y = [3.0];
condition = false;  # return the constant variable
try  #hide
Enzyme.autodiff(Forward, g, Const(condition), Duplicated(x, dx), Const(y))
catch err; showerror(stderr, err); end  #hide
```

The returned value here could either by constant or duplicated, depending on the runtime-defined value of `cond`. If `cond` is true, Enzyme simply returns the shadow of `active_var` as the derivative. However, if `cond` is false, there is no derivative shadow for `constant_var` and Enzyme will throw a `EnzymeRuntimeActivityError` error. For some simple types, e.g. a float Enzyme can circumvent this issue, for example by returning the float 0. Similarly, for some types like the Symbol type, which are never differentiable, such a shadow value will never be used, and Enzyme can return the original "primal" value as its derivative.  However, for arbitrary data structures, Enzyme presently has no generic mechanism to resolve this.

For example consider a third function:

```@example runtime
function h(cond, active_var, constant_var)
  return [g(cond, active_var, constant_var), g(cond, active_var, constant_var)]
end

try  #hide
Enzyme.autodiff(Forward, h, Const(condition), Duplicated(x, dx), Const(y))
catch err; showerror(stderr, err); end  #hide
```

Enzyme provides a nice utility `Enzyme.make_zero` which takes a data structure and constructs a deepcopy of the data structure with all of the floats set to zero and non-differentiable types like Symbols set to their primal value. If Enzyme gets into such a "Mismatched activity" situation where it needs to return a differentiable data structure from a constant variable, it could try to resolve this situation by constructing a new shadow data structure, such as with `Enzyme.make_zero`. However, this still can lead to incorrect results. In the case of `h` above, suppose that `active_var` and `constant_var` are both arrays, which are mutable (aka in-place) data types. This means that the return of `h` is going to either be `result = [active_var, active_var]` or `result = [constant_var, constant_var]`.  Thus an update to `result[1][1]` would also change `result[2][1]` since `result[1]` and `result[2]` are the same array. 

If one created a new zero'd copy of each return from `g`, this would mean that the derivative `dresult` would have one copy made for the first element, and a second copy made for the second element. This could lead to incorrect results, and is unfortunately not a general resolution. However, for non-mutable variables (e.g. like floats) or non-differentiable types (e.g. like `Symbol`s) this problem can never arise.

Instead, Enzyme has a special mode known as "Runtime Activity" which can handle these types of situations. It can come with a minor performance reduction, and is therefore off by default. It can be enabled with by setting runtime activity to true in a desired differentiation mode.

The way Enzyme's runtime activity resolves this issue is to return the original primal variable as the derivative whenever it needs to denote the fact that a variable is a constant. As this issue can only arise with mutable variables, they must be represented in memory via a pointer. All additional loads and stores will now be modified to first check if the primal pointer is the same as the shadow pointer, and if so, treat it as a constant. Note that this check is not saying that the same arrays contain the same values, but rather the same backing memory represents both the primal and the shadow (e.g. `a === b` or equivalently `pointer(a) == pointer(b)`).

Enabling runtime activity does therefore, come with a sharp edge, which is that if the computed derivative of a function is mutable, one must also check to see if the primal and shadow represent the same pointer, and if so the true derivative of the function is actually zero.

Generally, the preferred solution to these type of activity unstable codes should be to make your variables all activity-stable (e.g. always containing differentiable memory or always containing non-differentiable memory). However, with care, Enzyme does support "Runtime Activity" as a way to differentiate these programs without having to modify your code. One can enable runtime activity for your code by changing the mode, such as

```@example runtime
dout, out = Enzyme.autodiff(Enzyme.set_runtime_activity(ForwardWithPrimal), g, Const(condition), Duplicated(x, dx), Const(y))
```

!!! warning
    If using runtime activity, care **must** be taken to check derivative aliasing afterwards:

    ```@example runtime
    dout === out  # if true and pointer-like, the actual derivative is zero 
    ```

## Enzyme's errors and `try`/`catch`

Some of Enzyme's errors are raised while the derivative runs, at the instruction that cannot be differentiated. That instruction can sit inside a `try` of the function itself:

```julia
struct Model
    w::Vector{Float64}
end
function (m::Model)(x)
    try
        m.w[1] = x           # `m` is not `Const`, so Enzyme raises here
        return m.w[1] * x
    catch
        return -x
    end
end
```

`autodiff(Reverse, Model([1.7]), Active, Active(0.3))` raises `EnzymeMutabilityException`. It does not return the derivative of `-x`, because the `catch` is meant for the exceptions of the function, and the function without Enzyme never gets there.

The `catch` block does run, up to its end. Enzyme then raises its error again, as `rethrow()` would. `finally` blocks run too, so locks are released and files are closed.

If the `catch` block throws an exception of its own, that one reaches the caller, and Julia shows Enzyme's error as its cause.

The function's own exceptions are caught as usual, and Enzyme differentiates what really ran: the part of the `try` before the exception, then the `catch` block.

This also holds for a function that calls `autodiff` in a `try` and is itself differentiated: it cannot catch the errors of the inner call.

### `EnzymeExceptionPayloadError`

The exception object has no derivative. Forward and Reverse raise `EnzymeExceptionPayloadError`
when they detect a direct floating-point read from the exception, such as
`(e::Rejected).value` or `(e::Rejected).array[1]`. Enzyme allows some reads that it can
prove constant, such as a `BoundsError` on an array filled with literals. It cannot prove
that for data from an argument marked `Const`, so such a read raises the error too. Checking the
type, an integer code or a message is fine. Enzyme cannot tell whether data returned by
an arbitrary function came from the exception. An indirect read can still silently lose
the derivative.

Keep the value in a variable and read it directly in the `catch` block.

```julia
function f(x)
    value = x * x
    try
        throw(Rejected(value))
    catch e
        e isa Rejected || rethrow()
        return value        # not e.value
    end
end
```

### `EnzymeCaughtExceptionError`

Reverse mode undoes what a `try` changed before an exception. It cannot do so in these cases: the exception comes from a call inside a loop of the `try`, from a function that had already changed an array before it threw, or, in some cases, from code in or after a `GC.@preserve` block of the `try`. If the derivative depends on such a change, Enzyme raises `EnzymeCaughtExceptionError`:

```julia
function f(x, n)
    s = 0.0
    try
        for i in 1:n
            s += x * i
            check(i)      # throws for i = 3
        end
    catch
    end
    return s              # uses what the loop added before the exception
end
```

Don't change in the `try` what the code after it uses. Here, put the `try` inside the loop, or compute the new value first and assign it after the `try`. `Forward` computes most of these cases and raises the same error in the others.

Tasks are a fourth case. If the `try` starts a task or waits for one, also through `@sync`, `fetch` or `Threads.@threads`, and the task fails or the `try` throws later, `Reverse` always raises this error. Put the `try` inside the task instead of around it.

Enzyme can't always tell what a function changed before it threw, so the error can also appear where the derivative doesn't depend on the change. A mutable struct counts as changed as a whole. If it holds both parameters and a work array, pass the work array on its own, or make the struct immutable. If the function changed memory through a `Ptr` that Enzyme can't trace to an array, or changed numbers and also put another array in an object, the error appears whenever the exception happens.

## Mixed activity

Sometimes in Reverse mode (but not forward mode), you may see an error `Type T has mixed internal activity types` for some type. This error arises when a variable in a computation cannot be fully represented as either a Duplicated or Active variable.

Active variables are used for immutable variables (like `Float64`), whereas Duplicated variables are used for mutable variables (like `Vector{Float64}`). Speciically, since Active variables are immutable, functions with Active inputs will return the adjoint of that variable. In contrast Duplicated variables will have their derivatives `+=`'d in place.

This error indicates that you have a type, like `Tuple{Float, Vector{Float64}}` that has immutable components and mutable components. Therefore neither Active nor Duplicated can be used for this type.

Internally, by virtue of working at the LLVM level, most Julia types are represented as pointers, and this issue does not tend to arise within code fully differentiated by Enzyme internally. However, when a program needs to interact with Julia API's (e.g. as arguments to a custom rule, a type unstable call, or the outermost function being differentiated), Enzyme must adhere to Julia's notion of immutability and will throw this error rather than risk an incorrect result.

For example, consider the following code, which has a type unstable call to `myfirst`, passing in a mixed type `Tuple{Float64, Vector{Float64}}`.

```julia
@noinline function myfirst(tup::T) where T
    return tup[1]
end

function f(x::Float64)
    vec = [x]
    tup = (x, vec)
    Base.inferencebarrier(myfirst)(tup)::Float64
end

Enzyme.autodiff(Reverse, f, Active, Active(3.1))
```

When this situation arises, it is often easiest to resolve it by adding a level of indirection to ensure the entire variable is mutable. For example, one could enclose this variable in a reference, such as `Ref{Tuple{Float, Vector{Float64}}}`, like as follows.


```julia
@noinline function myfirst_ref(tup_ref::T) where T
    tup = tup_ref[]
    return tup[1]
end

function f2(x::Float64)
    vec = [x]
    tup = (x, vec)
    tup_ref = Ref(tup)
    Base.inferencebarrier(myfirst_ref)(tup_ref)::Float64
end

Enzyme.autodiff(Reverse, f2, Active, Active(3.1))
```

### Custom rules that return references and numbers together

A custom rule's result can hold both, such as the tuple `(A, s)` of an array and a number. Its shadow lives in memory, so in Reverse mode `augmented_primal` is called with a `Duplicated` return type and returns a shadow of the result's type. The numbers in that shadow are ignored: their derivatives accumulate after the call. To receive them, give the rule a `reverse` method that takes the return as `dret::Active`. Its `dret.val` has the result's type: the references are the shadows `augmented_primal` returned, and the numbers are their derivatives. A batch passes `dret::NTuple{N, <:Active}`, one per derivative. Each call, in a loop or in split mode too, receives the shadow its own `augmented_primal` returned, and where nothing after the call uses a number, its derivative is zero.

```julia
@noinline wrap(A, s) = (A, s)

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, ::Const{typeof(wrap)}, ::Type, A::Duplicated, s::Active)
    primal = needs_primal(config) ? wrap(A.val, s.val) : nothing
    shadow = needs_shadow(config) ? (A.dval, 0.0) : nothing
    return AugmentedReturn(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfigWidth{1}, ::Const{typeof(wrap)}, dret::Active, tape, A::Duplicated, s::Active)
    # dret.val[1] === A.dval, and dret.val[2] is the derivative with respect to the result's number.
    return (nothing, dret.val[2])
end
```

A rule whose `reverse` method takes the return only as a type, `::Type{<:Duplicated}`, cannot receive these derivatives. It is called as before, and Enzyme raises `MixedReturnException` when a number of the result received a derivative that is not zero, rather than drop it. Enzyme cannot tell a number that depends on no differentiated argument from one whose derivative the rule would drop, so this also raises for a constant number that later code multiplies with differentiated data. When the function and all its arguments are `Const`, nothing can receive a derivative, and no check runs. A `reverse` method that declares the return without a type receives `dret::Active` and is not checked.

## [Strong Zero](@id faq-strong-zero)

By default, Enzyme (and essentially all other) AD tools may assume that intermediate values are finite and not nan. This is beneficial for performance, but also can lead to some non-intuitive behaviors.

Consider the following code snippet:

```jldoctest strongzero
function f(x)
    y = 1.0 / x
    return min(1.0, y)
end

f(0.0)

# output
1.0
```

When evaluated at `x=0.0`, `y=Inf`. However due to the `min` the result will be a finite value. 

Let's consider what happens for the derivative by applying Enzyme. 

```jldoctest strongzero
Enzyme.gradient(Reverse, f, 0.0)

# output
(NaN,)
```

We find the derivative is NaN, which is perhaps less than helpful. Let's look at why this happens by writing out the chain rule ourselves.


```jldoctest strongzero
function grad_f(x)
    y = 1.0 / x
    z = min(1.0, y)

    # Initialization of the shadow derivatives (which will be +='d into)
    dx = dy = dz = 0.0

    # derivative of return
    dz = 1.0

    # derivative of min(1.0, y)
    dy += (1.0 > y) ? dz : 0.0
    dz = 0.0

    # derivative of 1.0 / x
    dx += dy * - 1.0 / x^2 
    dy = 0.0

    return dx
end

grad_f(0.0)

# output
NaN
```

The problematic point for us that creates the NaN is the derivative rule for `1.0 / x`. In particular it computes `dy * - 1.0 / x^2 `. The right hand side `-1.0 / x^2` is of course infinite (in this case `-Inf`). However, `dy = 0.0` since we computed that the term was not used in the final returned expression. Multiplying these together indeed produces a `NaN`. The problem here, is that in this case the fact that we didn't use the value of `y` in a differentiable way should bind more **tightly** -- in other words, if the partial derivative wrt y is zero (aka `dy == 0.0`), the partial derivative wrt all operands of y should be zero.

This is exactly what the strong zero mode of Enzyme does. It tells the derivative rules to perform an additional runtime check that the derivative to propagate is non-zero. It comes with a nontrivial additional compute cost as a result, but ensures correctness in cases like this where intermediate values of a computation (even if unused) may be infinite or `NaN`.

One can use this from Enzyme.jl as follows and get the intended result:

```jldoctest strongzero
Enzyme.gradient(set_strong_zero(Reverse), f, 0.0)

# output
(-0.0,)
```

## [Multithreading and atomic accumulation](@id faq-atomic-add)

In reverse mode, Enzyme adds derivatives into shadow memory: `autodiff(Reverse, f, Active, Duplicated(x, dx))` performs updates like `dx[i] += ...`. If several threads may update the same shadow at the same time, for example because `autodiff` is called on several threads with one shared `dx`, these updates must be atomic, or some of them are lost.

By default Enzyme therefore compiles every CPU derivative with atomic updates whenever Julia runs tasks on more than one thread, whether or not that derivative is ever run concurrently. The threads of both thread pools count: `Threads.nthreads(:default) + Threads.nthreads(:interactive) > 1`. That is also the case for Julia 1.12 and later started without thread flags, although `Threads.nthreads()` is 1 there: the main task runs on a thread of the interactive pool, and a spawned task runs beside it on one of the default pool. An atomic floating-point add is a compare-and-swap loop on most CPUs and keeps loops from vectorizing, so a derivative can run several times slower in such a process than with `--threads=1`, which starts a single thread.

If no shadow is updated concurrently while the derivative runs, use [`set_atomic_add`](@ref) to accumulate with plain updates instead:

```julia
f(x) = sum(abs2, x)
x = rand(1000)
dx = zero(x)
autodiff(set_atomic_add(Reverse, false), f, Active, Duplicated(x, dx))
```

The setting works for every reverse mode (`ReverseWithPrimal`, the split modes of [`autodiff_thunk`](@ref), [`gradient`](@ref), ...). A function that itself starts or waits for a task or runs a threaded loop cannot opt out, because the reverse pass of a task runs concurrently with its caller's; `set_atomic_add(Reverse, false)` on such a function throws an `EnzymeAtomicAddError` instead of silently using atomics. GPU code always uses atomic updates. `set_atomic_add(Reverse, true)` requests atomic updates even when Julia runs a single thread, and `set_atomic_add(Reverse, nothing)` restores the default.

The setting also reaches the functions the derivative calls through dynamic dispatch, that is, through a call Julia resolves at run time: `Base.invokelatest`, a call it could not infer, or a splat. Enzyme compiles the derivative of such a callee when the call first runs, with the caller's setting: plain updates under `false`, atomic ones under `true`.

```julia
g(x) = Base.invokelatest(f, x)::Float64
autodiff(set_atomic_add(Reverse, false), g, Active, Duplicated(x, dx))  # `f` accumulates with plain updates too
```

The caller cannot know which method a dynamic call reaches, so a callee that itself starts or waits for a task or runs a threaded loop does not raise the error under `false`. It is compiled with the default instead, and so are the functions it calls dynamically, since those may run while its tasks do.

Such a callee may also start a task that another one waits for:

```julia
work(x) = sum(abs2, x)
start(x) = Threads.@spawn work(x)
finish(t) = fetch(t)::Float64
function h(x)
    t = Base.invokelatest(start, x)
    s = work(x)                                       # plain updates of `dx`
    return s + Base.invokelatest(finish, t)::Float64
end
autodiff(set_atomic_add(Reverse, false), h, Active, Duplicated(x, dx))
```

The reverse pass of the task starts with the reverse of `finish`, and the reverse of `start` waits for it. In between, `h` adds into `dx` itself. Under `false` the reverse of a dynamic call therefore only returns once the reverse passes of tasks that it started have ended, so the plain updates of `h` never run beside them. Tasks whose reverse passes one callee starts, as in `sum(fetch, tasks)`, still run in parallel with each other. With the default or `true`, `h` continues at once, which can be faster when both the tasks and `h` have much to do.

The bodies of `Threads.@threads` loops and spawned tasks are compiled separately and keep the default under every setting, together with what they call dynamically, so `true` does not reach them in a process with one thread.

## [What a compiled derivative calls at run time](@id faq-derivative-report)

Enzyme differentiates a function by compiling a second program, the derivative, and Julia's own tools do not describe that program: `@code_warntype` shows the function you wrote, and `@allocated` counts Julia's heap, not the native memory of Enzyme's tape. [`Enzyme.derivative_report`](@ref) runs a piece of code and reports the derivatives Enzyme used for it:

```julia
using Enzyme

@noinline dispatched(v) = Base.inferencebarrier(sin)(v)   # Julia looks `sin` up when this runs

function f(x)
    s = 0.0
    for i in eachindex(x)
        s += dispatched(x[i])::Float64
    end
    return s
end

report = Enzyme.derivative_report() do
    Enzyme.gradient(Reverse, f, [0.3, -0.2, 0.5])
end
```

`report.value` is what the block returned. `report.derivatives` has one [`Enzyme.ReportedDerivative`](@ref) for each derivative that was compiled, linked from a package image, or asked for again while the block ran, on the calling task and the tasks it started. The block may take derivatives directly (`autodiff`, `autodiff_thunk`, `gradient`, `jacobian`) or through another package. Here there are two: the derivative of `f`, and the derivative of `sin`, which Enzyme compiled when the dispatched call first ran.

Each entry says what was differentiated (`func`, `mode`, `arguments`, `return_annotation`), where its code came from (`origin`: `:compiled` during the block, `:cached` from earlier in the session, `:image` from a package image, `:inlined`), and lists the calls in its compiled code that leave it (`findings`, see [`Enzyme.DerivativeFinding`](@ref)):

| `kind` | The call |
| --- | --- |
| `:dynamic_dispatch` | Julia looks the method up when the call runs |
| `:enzyme_runtime_fallback` | Enzyme differentiates the callee when the call runs, and compiles a further derivative for it then |
| `:box` | a value is boxed |
| `:gc_allocation` | an allocation on Julia's heap |
| `:native_allocation` | `malloc` and friends: Enzyme's tape and caches, and temporaries of foreign calls |
| `:runtime_call` | any other call into the Julia runtime, a native library such as BLAS, or separately compiled Julia code |

A finding also names the callee, the compiled function and sweep, the source lines, whether the call is in a loop (`in_loop`), whether it is only reached on a path that ends in an error (`throw_only`), and the allocation size when constant (`bytes`). Its source lines (`frames`) go up through the call of its compiled function while that function has exactly one call site. A function Julia did not inline can be called from several places, such as a `copyto!` that two lines of your code reach; the frames then stop inside it, and `call_sites` lists those places, each an [`Enzyme.DerivativeCallSite`](@ref) with its own frames and, where they stop again, its own `call_sites`. [`Enzyme.call_chains`](@ref) turns that into one complete chain of source lines per call path. For example, allocations inside a recursive helper that formats an exception are marked `throw_only` if the derivative calls it only on error paths. The report omits calls it can prove unreachable and treats functions that may be called indirectly as possible entry points.

Printing the report of the example, run from a file `example.jl` on Julia 1.10, shows (the directory of the file is left out)

```
DerivativeReport(2 derivatives)
[1] reverse derivative of typeof(f) with (Duplicated{Vector{Float64}}) -> Active{Float64}; compiled during the report
  on paths that return: 2 enzyme_runtime_fallback, 4 gc_allocation, 1 native_allocation, 9 runtime_call
  on error paths: 2 runtime_call
  - enzyme_runtime_fallback runtime_generic_augfwd in augmented_julia_dispatched_110 (forward), in a loop
    at dispatched @ example.jl:3
       f @ example.jl:8
  - enzyme_runtime_fallback runtime_generic_rev in diffejulia_dispatched_110 (reverse), in a loop
    at dispatched @ example.jl:3
       f @ example.jl:8
  - gc_allocation jl_gc_pool_alloc (16 bytes) ×2 in augmented_julia_dispatched_110 (forward), in a loop
    at dispatched @ example.jl:3
       f @ example.jl:8
  - gc_allocation jl_gc_alloc_typed ×2 in diffejulia_f_107wrap (combined)
    at getindex @ ./essentials.jl:13
       f @ example.jl:8
  - native_allocation malloc in diffejulia_f_107wrap (combined)
    at getindex @ ./essentials.jl:13
       f @ example.jl:8
[2] reverse_split derivative of typeof(sin) with (Active{Float64}) -> Active{Float64}; compiled during the report
  on paths that return: none
  on error paths: 1 dynamic_dispatch, 1 gc_allocation, 1 runtime_call
```

The numbers in the names of compiled functions differ from session to session, and what a derivative calls differs between Julia versions.

The report judges nothing. A check that a derivative is free of run-time dispatch is a filter over it:

```julia
unstable = [
    (d.func, f) for d in report.derivatives for f in something(d.findings, [])
        if !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback, :box)
]
```

Enzyme reads the code of every derivative once, when it compiles it, and keeps what it found with the compiled code and with the machine code a package image keeps. So a report costs no second compile, and it does not depend on when a derivative was compiled. `Enzyme.derivative_report(f; ir = true)` also returns, as `ir`, the LLVM bitcode of the optimized module of each derivative compiled during the block.

Two things are not inspected. A derivative nested in another one, such as the inner one of Forward over Reverse, runs as part of the outer one's code and is reported there. A derivative compiled for inlining into its caller (`InlineABI`) is listed with the origin `:inlined` and `findings === nothing`, and `note` says why: Julia optimizes it as part of that caller. `sweep` is `:combined` for a call in a function that holds both sweeps, where the call cannot be proven to be in the reverse one.

A derivative compiled before the block ran is seen when the block asks Enzyme for it, which every call of `autodiff`, `autodiff_thunk`, `gradient` and `jacobian` does. Two uses of such a derivative are not seen: a call through `autodiff_deferred`, and a call of a split-mode thunk that the caller got from `autodiff_thunk` before the report and kept. Code that runs on a device shares the code of these calls, and it cannot ask the host whether a report is running. Take the report around the first call to see them.

## [Derivatives of `@noinline` functions are compiled once](@id faq-shared-callees)

Enzyme compiles the derivative of a function together with the derivatives of everything
that function calls. Functions that call the same expensive function therefore used to pay
for differentiating it once each:

```julia
@noinline heavy(x) = ...          # expensive to differentiate
f1(x) = heavy(x) + x[1]
f2(x) = heavy(x) * x[2]
f3(x) = 2 * heavy(x) - x[3]

Enzyme.gradient(Reverse, f1, x)   # differentiates heavy
Enzyme.gradient(Reverse, f2, x)   # differentiates heavy in a second form
Enzyme.gradient(Reverse, f3, x)   # calls the derivative that f1 compiled
```

In Reverse mode, the derivative of a function that is declared `@noinline` is compiled once
per process. The first derivative that needs it compiles it with its own code, as before, and
every later derivative calls that machine code. A function that Julia inlines into its caller
has no derivative of its own to share, so declare the functions your gradients have in common
`@noinline` where compiling their derivatives takes long.

Enzyme decides call by call in which form it needs the derivative of a callee: one function
that runs the callee and its reverse pass together, or a forward pass and a reverse pass that
share a tape, each with or without the value the callee returns. `f1` and `f2` above need two
different forms, and `f3` needs the one `f1` did. Each form, for the activities the arguments
have at the call, is compiled once.

What is not shared is differentiated with its caller, as before:

- a callee that returns a struct through memory, which is how Julia returns most structs and
  tuples larger than a pointer;
- a callee that calls itself, in the form with a tape;
- a callee whose code depends on which data of this caller is constant, or in which the
  check that a `Const` function argument is not written guards a write;
- every callee in Forward mode, in a batch, in a derivative that another derivative
  differentiates again, in a derivative with the inline ABI, in the split-mode thunks of
  `autodiff_thunk`, and while Julia writes a package image.

A shared derivative is dropped, and compiled again when it is needed, once its callee, a
function that callee calls, or a rule is redefined.

```julia
Enzyme.Compiler.shared_callee_stats()
# (compiled = 2, reused = 1, declined = Dict{String, Int64}())
```

counts the shared derivatives this process compiled, how often a derivative called one that
existed already, and how often a callee was differentiated with its caller instead, by
reason. `Enzyme.Compiler.SharedCalleeDerivatives[] = false` makes every derivative compiled
afterwards hold derivatives of its own for its callees again.

## Complex numbers

Differentiation of a function which returns a complex number is ambiguous, because there are several different gradients which may be desired. Rather than assume a specific of these conventions and potentially result in user error when the resulting derivative is not the desired one, Enzyme forces users to specify the desired convention by returning a real number instead.

Consider the function `f(z) = z*z`. If we were to differentiate this and have real inputs and outputs, the derivative `f'(z)` would be unambiguously `2*z`. However, consider breaking down a complex number down into real and imaginary parts. Suppose now we were to call `f` with the explicit real and imaginary components, `z = x + i y`. This means that `f` is a function that takes an input of two values and returns two values `f(x, y) = u(x, y) + i v(x, y)`. In the case of `z*z` this means that `u(x,y) = x*x-y*y` and `v(x,y) = 2*x*y`.


If we were to look at all first-order derivatives in total, we would end up with a 2x2 matrix (i.e. Jacobian), the derivative of each output wrt each input. Let's try to compute this, first by hand, then with Enzyme.

```
grad u(x, y) = [d/dx u, d/dy u] = [d/dx x*x-y*y, d/dy x*x-y*y] = [2*x, -2*y];
grad v(x, y) = [d/dx v, d/dy v] = [d/dx 2*x*y, d/dy 2*x*y] = [2*y, 2*x];
```

Reverse mode differentiation computes the derivative of all inputs with respect to a single output by propagating the derivative of the return to its inputs. Here, we can explicitly differentiate with respect to the real and imaginary results, respectively, to find this matrix.

```jldoctest complex
f(z) = z * z

# a fixed input to use for testing
z = 3.1 + 2.7im

grad_u = Enzyme.autodiff(Reverse, z->real(f(z)), Active, Active(z))[1][1]
grad_v = Enzyme.autodiff(Reverse, z->imag(f(z)), Active, Active(z))[1][1]

(grad_u, grad_v)
# output
(6.2 - 5.4im, 5.4 + 6.2im)
```

This is somewhat inefficient, since we need to call the forward pass twice, once for the real part, once for the imaginary. We can solve this using batched derivatives in Enzyme, which computes several derivatives for the same function all in one go. To make it work, we're going to need to use split mode, which allows us to provide a custom derivative return value.

```jldoctest complex
fwd, rev = Enzyme.autodiff_thunk(ReverseSplitNoPrimal, Const{typeof(f)}, Active, Active{ComplexF64})

# Compute the reverse pass seeded with a differential return of 1.0 + 0.0im
grad_u = rev(Const(f), Active(z), 1.0 + 0.0im, fwd(Const(f), Active(z))[1])[1][1]
# Compute the reverse pass seeded with a differential return of 0.0 + 1.0im
grad_v = rev(Const(f), Active(z), 0.0 + 1.0im, fwd(Const(f), Active(z))[1])[1][1]

(grad_u, grad_v)

# output
(6.2 - 5.4im, 5.4 + 6.2im)
```

Now let's make this batched

```jldoctest complex
fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWidth(ReverseSplitNoPrimal, Val(2)), Const{typeof(f)}, Active, Active{ComplexF64})

# Compute the reverse pass seeded with a differential return of 1.0 + 0.0im and 0.0 + 1.0im in one go!
rev(Const(f), Active(z), (1.0 + 0.0im, 0.0 + 1.0im), fwd(Const(f), Active(z))[1])[1][1]

# output
(6.2 - 5.4im, 5.4 + 6.2im)
```

In contrast, Forward mode differentiation computes the derivative of all outputs with respect to a single input by providing a differential input. Thus we need to seed the shadow input with either 1.0 or 1.0im, respectively. This will compute the transpose of the matrix we found earlier.

```
d/dx f(x, y) = d/dx [u(x,y), v(x,y)] = d/dx [x*x-y*y, 2*x*y] = [ 2*x, 2*y];
d/dy f(x, y) = d/dy [u(x,y), v(x,y)] = d/dy [x*x-y*y, 2*x*y] = [-2*y, 2*x];
```

```jldoctest complex
d_dx = Enzyme.autodiff(Forward, f, Duplicated(z, 1.0+0.0im))[1]
d_dy = Enzyme.autodiff(Forward, f, Duplicated(z, 0.0+1.0im))[1]

(d_dx, d_dy)

# output
(6.2 + 5.4im, -5.4 + 6.2im)
```

Again, we can go ahead and batch this.
```jldoctest complex
Enzyme.autodiff(Forward, f, BatchDuplicated(z, (1.0+0.0im, 0.0+1.0im)))[1]

# output
(var"1" = 6.2 + 5.4im, var"2" = -5.4 + 6.2im)
```

Taking Jacobians with respect to the real and imaginary results is fine, but for a complex scalar function it would be really nice to have a single complex derivative. More concretely, in this case when differentiating `z*z`, it would be nice to simply return `2*z`. However, there are four independent variables in the 2x2 jacobian, but only two in a complex number. 

Complex differentiation is often viewed in the lens of directional derivatives. For example, what is the derivative of the function as the real input increases, or as the imaginary input increases. Consider the derivative along the real axis, $\texttt{lim}_{\Delta x \rightarrow 0} \frac{f(x+\Delta x, y)-f(x, y)}{\Delta x}$. This simplifies to $\texttt{lim}_{\Delta x \rightarrow 0} \frac{u(x+\Delta x, y)-u(x, y) + i \left[ v(x+\Delta x, y)-v(x, y)\right]}{\Delta x} = \frac{\partial}{\partial x} u(x,y) + i\frac{\partial}{\partial x} v(x,y)$. This is exactly what we computed by seeding forward mode with a shadow of `1.0 + 0.0im`.

For completeness, we can also consider the derivative along the imaginary axis  $\texttt{lim}_{\Delta y \rightarrow 0} \frac{f(x, y+\Delta y)-f(x, y)}{i\Delta y}$. Here this simplifies to $\texttt{lim}_{u(x, y+\Delta y)-u(x, y) + i \left[ v(x, y+\Delta y)-v(x, y)\right]}{i\Delta y} = -i\frac{\partial}{\partial y} u(x,y) + \frac{\partial}{\partial y} v(x,y)$. Except for the $i$ in the denominator of the limit, this is the same as the result of Forward mode, when seeding x with a shadow of `0.0 + 1.0im`. We can thus compute the derivative along the real axis by multiplying our second Forward mode call by `-im`.

```jldoctest complex
d_real = Enzyme.autodiff(Forward, f, Duplicated(z, 1.0+0.0im))[1]
d_im   = -im * Enzyme.autodiff(Forward, f, Duplicated(z, 0.0+1.0im))[1]

(d_real, d_im)

# output
(6.2 + 5.4im, 6.2 + 5.4im)
```

Interestingly, the derivative of `z*z` is the same when computed in either axis. That is because this function is part of a special class of functions that are invariant to the input direction, called holomorphic. 

Thus, for holomorphic functions, we can simply seed Forward-mode AD with a shadow of one for whatever input we are differenitating. This is nice since seeding the shadow with an input of one is exactly what we'd do for real-valued functions as well.

Reverse-mode AD, however, is more tricky. This is because holomorphic functions are invariant to the direction of differentiation (aka the derivative inputs), not the direction of the differential return.

However, if a function is holomorphic, the two derivative functions we computed above must be the same. As a result, $\frac{\partial}{\partial x} u = \frac{\partial}{\partial y} v$ and $\frac{\partial}{\partial y} u = -\frac{\partial}{\partial x} v$. 

We saw earlier, that performing reverse-mode AD with a return seed of `1.0 + 0.0im` yielded `[d/dx u, d/dy u]`. Thus, for a holomorphic function, a real-seeded Reverse-mode AD computes `[d/dx u, -d/dx v]`, which is the complex conjugate of the derivative.


```jldoctest complex
conj(grad_u)

# output

6.2 + 5.4im
```

In the case of a scalar-input scalar-output function, that's sufficient. However, most of the time one uses reverse mode, it involves either several inputs or outputs, perhaps via memory. This case requires additional handling to properly sum all the partial derivatives from the use of each input and apply the conjugate operator at only the ones relevant to the differential return.

For simplicity, Enzyme provides a helper utility `ReverseHolomorphic` which performs Reverse mode properly here, assuming that the function is indeed holomorphic and thus has a well-defined single derivative.

```jldoctest complex
Enzyme.autodiff(ReverseHolomorphic, f, Active, Active(z))[1][1]

# output

6.2 + 5.4im
```

For even non-holomorphic functions, complex analysis allows us to define $\frac{\partial}{\partial z} = \frac{1}{2}\left(\frac{\partial}{\partial x} - i \frac{\partial}{\partial y} \right)$. For non-holomorphic functions, this allows us to compute `d/dz`.  Let's consider `myabs2(z) = z * conj(z)`. We can compute the derivative wrt z of this in Forward mode as follows, which as one would expect results in a result of `conj(z)`:

```jldoctest complex
myabs2(z) = z * conj(z)

dabs2_dx, dabs2_dy = Enzyme.autodiff(Forward, myabs2, BatchDuplicated(z, (1.0 + 0.0im, 0.0 + 1.0im)))[1]
(dabs2_dx - im * dabs2_dy) / 2

# output

3.1 - 2.7im
```

Similarly, we can compute `d/d conj(z) = d/dx + i d/dy`.

```jldoctest complex
(dabs2_dx + im * dabs2_dy) / 2

# output

3.1 + 2.7im
```

Computing this in Reverse mode is more tricky. Let's expand `f` in terms of `u` and `v`. $\frac{\partial}{\partial z} f = \frac12 \left( [u_x + i v_x] - i [u_y + i v_y] \right) = \frac12 \left( [u_x + v_y] + i [v_x - u_y] \right)$. Thus `d/dz = (conj(grad_u) + im * conj(grad_v))/2`.

```jldoctest complex
abs2_fwd, abs2_rev = Enzyme.autodiff_thunk(ReverseSplitWidth(ReverseSplitNoPrimal, Val(2)), Const{typeof(myabs2)}, Active, Active{ComplexF64})

# Compute the reverse pass seeded with a differential return of 1.0 + 0.0im and 0.0 + 1.0im in one go!
gradabs2_u, gradabs2_v = abs2_rev(Const(myabs2), Active(z), (1.0 + 0.0im, 0.0 + 1.0im), abs2_fwd(Const(myabs2), Active(z))[1])[1][1]

(conj(gradabs2_u) + im * conj(gradabs2_v)) / 2

# output

3.1 - 2.7im
```

For `d/d conj(z)`, $\frac12 \left( [u_x + i v_x] + i [u_y + i v_y] \right) = \frac12 \left( [u_x - v_y] + i [v_x + u_y] \right)$. Thus `d/d conj(z) = (grad_u + im * grad_v)/2`.

```jldoctest complex
(gradabs2_u + im * gradabs2_v) / 2

# output

3.1 + 2.7im
```

Note: when writing rules for complex scalar functions, in reverse mode one needs to conjugate the differential return, and similarly the true result will be the conjugate of that value (in essence you can think of reverse-mode AD as working in the conjugate space).

## What types are differentiable?

Enzyme tracks differentiable dataflow through values. Specifically Enzyme tracks differentiable data in base types like Float32, Float64, Float16, BFloat16, etc.

As a simple example:

```jldoctest types
f(x) = x * x
Enzyme.autodiff(Forward, f, Duplicated(3.0, 1.0))

# output

(6.0,)
```

Enzyme also tracks differentiable data in any types containing these base types (e.g. floats). For example, consider a struct or array containing floats.

```jldoctest types
struct Pair
    lhs::Float64
    rhs::Float64
end
f_pair(x) = x.lhs * x.rhs
Enzyme.autodiff(Forward, f_pair, Duplicated(Pair(3.0, 2.0), Pair(1.0, 0.0)))

# output

(2.0,)
```

```jldoctest types
Enzyme.autodiff(Forward, sum, Duplicated([1.0, 2.0, 3.0], [5.0, 0.0, 100.0]))


# output

(105.0,)
```

A differentiable data structure can be arbitrarily complex, such as a linked list.


```jldoctest types

struct LList
    prev::Union{Nothing, LList}
    value::Float64
end

function make_list(x::Vector)
   result = nothing
   for value in reverse(x)
      result = LList(result, value)
   end
   return result
end

function list_sum(list::Union{Nothing, LList})
   result = 0.0
   while list != nothing
     result += list.value
     list = list.prev
   end
   return result
end

list = make_list([1.0, 2.0, 3.0])
dlist = make_list([5.0, 0.0, 100.0])

Enzyme.autodiff(Forward, list_sum, Duplicated(list, dlist))

# output

(105.0,)
```

Presently Enzyme only considers floats as base types. As a result, Enzyme does not support differentiating data contained in Ints, Strings, or Vals. If it is desirable for Enzyme to add a base type, please open an issue.

```jldoctest types
f_int(x) = x * x
Enzyme.autodiff(Forward, f_int, Duplicated, Duplicated(3, 1))

# output

ERROR: Return type `Int64` not marked Const, but type is guaranteed to be constant
```

```jldoctest types
f_str(x) = parse(Float64, x) * parse(Float64, x)

autodiff(Forward, f_str, Duplicated("1.0", "1.0"))

# output

(0.0,)
```

```jldoctest types
f_val(::Val{x}) where x = x * x

autodiff(Forward, f_val, Duplicated(Val(1.0), Val(1.0)))

# output

ERROR: Type of ghost or constant type Duplicated{Val{1.0}} is marked as differentiable.
```

## Finalizers

Julia supports attaching finalizers to objects (see the listing below for an example) 

```julia
mutable struct Obj
    x::Float64
    function Obj(x)
        o = new(x)
        finalizer(o) do o
            # do something with o
        end
        return o
    end
end
```

When Enzyme encounters a code like:

```julia
function f(x)
    o = Obj(x)
    # computations over o
    return o.x
end

autodiff(Forward, f, Duplicated(1.0, 1.0))
```

Enzyme has to allocate a shadow object for `o` and in the process encounters the finalizer being attached to the primal object.
Now the question is what should Enzyme do with the finalizer for the shadow objects? One option would be to simply ignore it,
but finalizers are often used for resource management (like manually allocating memory) and thus we would leak resources that are attached
to the shadow object. Instead, we define finalizers to be inactive (contain no instructions that are relevant with respect to AD),
yet we must attach them to the shadow object to release resources attached to them. 


## [Standalone binaries with `juliac --trim`](@id faq-juliac)

Enzyme works in programs that `juliac` compiles ahead of time (the `juliac.jl` that Julia 1.12
ships, and `JuliaC.jl` from Julia 1.13 on), also with `--trim`. Differentiate with `Reverse`,
`Forward`, `Enzyme.gradient`, and friends as usual:

```julia
using Enzyme

cubic(x) = x * x * x

Base.@ccallable function d_cubic(x::Float64)::Float64
    return Enzyme.autodiff(Reverse, cubic, Active(x))[1][1]
end

Base.@ccallable function main()::Cint
    println(Core.stdout, d_cubic(2.0))
    return 0
end
```

On Julia 1.12:

```bash
julia --project=. $(julia -e 'print(Sys.BINDIR)')/../share/julia/juliac/juliac.jl \
    --output-exe app --experimental --trim=safe --compile-ccallable app.jl
```

With `JuliaC.jl`, on Julia 1.13 and later:

```bash
juliac --output-exe app --experimental --trim=safe --compile-ccallable --project . app.jl
```

A trimmed program has no compiler, neither Julia's nor Enzyme's. Enzyme thus generates every
derivative while `juliac` builds the program, and Julia compiles it into the code that calls
it: the [`InlineABI`](@ref) stands in for the default [`FFIABI`](@ref) while an image is
generated (a system image, or the package image of a package that differentiates while it
precompiles), because the latter calls the derivative through an address of the process that
builds the image. The code of the derivative holds no address of that process: Julia
relocates the Julia values that the code refers to, and the program looks up the functions of
the libraries that the code calls (such as BLAS) when it runs. The derivatives do not call
into `libEnzyme`.

Whether the program loads `libEnzyme` at all depends on how it is built. The `__init__` of
Enzyme sets `libEnzyme`'s default flags when the program starts if Julia's code generator is
loaded (`Base.libllvm_path() !== nothing`):

- A program that runs against a full Julia installation (built by Julia 1.12's `juliac.jl`, or
  by `JuliaC.jl` without `--bundle`) has the code generator loaded, so it loads `libEnzyme`,
  which must then be where it was when the program was built.
- A `JuliaC.jl` bundle (`--bundle` with `--trim`) leaves the code generator out, and the
  program loads neither `libEnzyme` nor `libLLVMExtra`. `JuliaC.jl` still copies the artifacts
  of every loaded JLL package into the bundle, including these.

`--trim` requires of the code that you differentiate what it requires of all code: Julia must
be able to resolve every call while it compiles the program. Enzyme compiles the derivative
of some code only when that code runs, which a trimmed program cannot do. Nothing reports
this while the program is built: the program throws a `MethodError` when it gets there (in a
`TaskFailedException`, if a task does).

- A call that Julia resolves only when the program runs (a type-unstable call).
- `Threads.@threads`, `Threads.@spawn`, and tasks in general.
- `autodiff_deferred`, and the other code paths that compile on demand (GPU kernels, nested
  differentiation through `deferred_codegen`).

Known limitations:

- In Julia 1.12's bundled `juliac.jl` and in released versions of `JuliaC.jl`, three calls
  reached by loading Enzyme do not pass the trim verifier: the `__init__` of Pkg's REPL
  extension (Pkg is loaded via LazyArtifacts, REPL via GPUCompiler; tracked in
  [JuliaC.jl#230](https://github.com/JuliaLang/JuliaC.jl/pull/230)), `Base.ttyhascolor` on
  Unix (called by `GPUCompiler.__init__` to check whether `stderr` supports color), and, from
  Julia 1.13 on, `REPL.History.__init__` (the latter two are fixed by
  [JuliaC.jl#228](https://github.com/JuliaLang/JuliaC.jl/pull/228), which is in no release
  yet). Until those fixes are in the `juliac` you use, patch them in your program the way
  `juliac-trim-base.jl` and `juliac-trim-stdlib.jl` patch `Base` and stdlibs. This works in a
  program that is a file, not in one that is a package, which cannot change another module
  while it precompiles.

  ```julia
  using Enzyme
  let
      Pkg = Base.maybe_root_module(Base.PkgId(Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg"))
      if Pkg !== nothing
          REPLExt = Base.get_extension(Pkg, :REPLExt)
          REPLExt === nothing || @eval REPLExt __init__() = Base.time_ns()
      end
      if !Sys.iswindows()
          @eval Base ttyhascolor() = !(get(ENV, "TERM", "") in ("", "dumb"))
      end
      REPL = Base.maybe_root_module(Base.PkgId(Base.UUID("3fa0cd96-eef1-5676-8a61-b3b8758bbffb"), "REPL"))
      if REPL !== nothing && isdefined(REPL, :History)
          @eval REPL.History __init__() = Base.time_ns()
      end
  end
  ```

- On Linux, a derivative that calls the C math library (e.g., the derivative of `sin` calls
  `cos`) needs `-lm` on the link line. `JuliaC.jl` passes `-Wl,--as-needed -lm` automatically,
  but Julia 1.12's bundled `juliac.jl` does not: set `JULIA_CC="cc -Wl,--no-as-needed -lm"`.

- A derivative calls a function of a library under the name that the library has in the
  process that builds the program. The libraries that Julia ships (BLAS, LAPACK) are found
  wherever the program runs. A library of a JLL package is named by its path, which holds
  only on the machine that built the program.
