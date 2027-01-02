# Changelog

This file has two parts. The first lists the changes of the `dogfood` line of
[nsiccha/Enzyme.jl](https://github.com/nsiccha/Enzyme.jl), a fork that carries repairs no
Enzyme release has yet. The second part, from "Enzyme release notes" on, is the changelog
of [EnzymeAD/Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl), kept as upstream writes it.

## Unreleased

- Reverse with runtime activity no longer stops with "UndefVarError: `fwd` not defined" where a program puts a constant array
  next to one with a derivative in a tuple whose type Julia does not know, as in `(Base.inferencebarrier(x), y)` with
  `Const(x)`. The merge of upstream's forward rule for tuples on January 2 had left a part of the old one in the reverse rule.
- Reverse now differentiates a loop that makes an object and then tests its type, as in `E = c .* Diagonal(u); s += E[end, end]` on
  Julia 1.10, where the type of `E` is only known when the program runs, if the loop is in a function that is called and not inlined,
  or if the forward and the reverse pass are separate (`autodiff_thunk`). The reverse pass tested the type before it had made the object
  again. It stopped with an `EnzymeRuntimeException` ("The original primal code hits this error condition"), or ended Julia with a
  segmentation fault if the loop read a field, as in `E isa Diagonal ? E.diag[end] : E[end, end]`. Check for `split_replay_type_test`
  with `Enzyme.has_dogfood_repair`. It needs the libEnzyme build that this version declares.
- Reverse can now differentiate the input of a vectorized loop that reads it only with masked loads and carries its address as an
  integer. It stopped with `EnzymeNoTypeError` ("Cannot deduce type of phi"), because a masked load does not tell Enzyme that
  its address is a pointer. LoopVectorization makes such a loop for the last rows of a matrix. So
  `Octavian.matmul_serial!` with a differentiated matrix stopped for some sizes: with AVX-512 and `Float64`, where the number
  of rows is 1 to 8 above a multiple of 64. Enzyme now finds the type from the pointer that the address starts at. A function
  that combines the bits of two addresses with `|`, `&` or `xor`, as to test the alignment of both, no longer stops with
  "Illegal binopIn(down)". This needs the new libEnzyme build. Check for `carried_masked_addresses` with
  `Enzyme.has_dogfood_repair`. If Julia runs several threads, which Julia 1.12 and later do unless started with `--threads=1`,
  Reverse still stops at such a loop, with "Unimplemented masked atomic fadd". If nothing else adds to the same shadow
  meanwhile, use `Enzyme.set_atomic_add(Reverse, false)`.
- Compiling a Reverse derivative could use up all memory for a loop that has many branches after one of its exits. To find out how
  often the loop runs, Enzyme searched for a way from each exit back to the loop's start, and the search remembered every path:
  its memory could double with each branch that splits and rejoins, and 28 `if`/`else` branches needed 2 GiB. Enzyme now leaves the search out,
  because every exit of a loop has such a way. The derivative is unchanged. Check for `loop_limit_memory` with
  `Enzyme.has_dogfood_repair`. It needs the libEnzyme build that this version declares.
- Forward and Reverse differentiate `@fastmath rem(x, y)`. Reverse had no derivative for it, and Forward could crash Julia 1.10.
  Its derivatives are those of `rem(x, y)`. Check for `fast_remainder` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Forward and Reverse differentiate a direct call of a C math function that names no library, such as
  `ccall(:fmod, Float64, (Float64, Float64), x, y)` or `ccall(:log, Float64, (Float64,), x)`. Most such calls stopped with an
  `EnzymeNoDerivativeError` like "No reverse pass found for `__fmod_finite`" or "`logf64`": Julia 1.10 calls an address, and the
  C library on Linux has several names, or none, for the function there. Check for `c_math_names` with
  `Enzyme.has_dogfood_repair`.
- Reverse differentiates a function that compares an array address with an integer from memory, as in
  `haskey(ids, UInt(pointer(x)))` on Julia 1.12 and 1.13 or the bounds check `(uintptr_t)p < bounds->begin` in C and C++. It
  stopped with an `IllegalTypeAnalysisException`. On Julia 1.12 and 1.13, reading the stored value with that key, as in
  `ids[key]` or `get(ids, key, 0)`, still does. Check for `compared_integer_addresses` with `Enzyme.has_dogfood_repair`. It needs
  the libEnzyme build that this version declares.
- If Forward reaches a compiler function for which Enzyme has no derivative, such as LLVM's `fshl` or `canonicalize`, it raises
  `EnzymeNoDerivativeError`. It wrote the code for that error to freed memory, which could crash Julia.
  Check for `forward_missing_derivative` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now work if a called function returns a sum that starts with `s = 0` instead of `s = 0.0`, as in
  `s = 0; for v in x; s += v^2; end; return s`. Such a function returns an integer for an empty array and a float otherwise,
  and Enzyme stopped with an `IllegalTypeAnalysisException`. The same goes for a product that starts with `s = 1`, and for
  `isempty(x) && return 0` before a float. A sum that is only added to on a condition, as in `v > 0 && (s += v)`, still
  raises this error. Check for `integer_start_sums` with `Enzyme.has_dogfood_repair`.
- Enzyme no longer raises a `TypeError` such as "expected `T`, got a value of type `T`" in a correct program that makes an
  object from a raw address and names its type, as in `unsafe_pointer_to_objref(p)::T`. If a called function had returned
  `p` as a part of a tuple, Enzyme took the type of the address, `Ptr{Nothing}`, for that of the object
  (`raw_object_types`). If the program holds the address as a `UInt`, or as a pointer to another type such as
  `Ptr{Float64}`, the `TypeError` is gone too, but Enzyme can still refuse the program with an
  `IllegalTypeAnalysisException`.
- On Julia 1.12 and 1.13, Forward and Reverse now work where a test picks an integer or a float of the same size, as in
  `c == 1 ? x[1] : x[2]` with an `x::Tuple{Int64, Float64}`, also in a loop, for the fields of a struct and for a tuple with
  more members. They stopped with an `IllegalTypeAnalysisException`, because LLVM reads both numbers through one load. Check
  for `selected_field_reads` with `Enzyme.has_dogfood_repair`. Some choices within a choice, and a tuple that mixes integers
  of two sizes with a float, such as `Tuple{Int64, Float64, Int32, Float64}`, still raise this error.
- On Julia 1.13, Reverse no longer stops the whole process for a loop that chooses between an integer and a `Float64`, as in
  `c == 1 ? x[1] : x[2]` with an `x::Tuple{Int8, Float64}`. Julia keeps both in one stack slot, and the loop carried the
  bytes of an earlier `Float64` on behind a smaller integer, in an integer of 56 bits. Enzyme now treats these bytes as
  undefined. Check for `emptied_union_slots` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now give the right derivative with respect to `C` in `mul!(C, A', A, α, β)` and `mul!(C, A, A', α, β)`,
  also with `transpose`, when `C` happens to be symmetric and `β` is not 0, as in `C = Matrix(1.0I, n, n)`. In this case
  LinearAlgebra computes one triangle of `C` and copies it over the other, so it reads only half of the old `C`. Reverse gave
  twice the derivative for the entries in one triangle and 0 for the other, without an error. The sum of the two was right, so a
  `C` that stays symmetric whatever the inputs are was not affected. If `C` has a derivative, Enzyme now computes the full
  product, and the result is still exactly symmetric, as `cholesky` needs it. Check for `symmetric_output_slopes` with
  `Enzyme.has_dogfood_repair`.
- Enzyme no longer returns a wrong derivative, or ends Julia, if a called function changes something and then throws an
  error that the program catches:
  - `Forward` once **lost the derivative of such a change without an error** if the function always throws, also in
    `Forward` over `Forward`. That includes functions that throw on a condition whose value is known to the compiler, as
    `k > 1` in a call with `k = 2`, functions that Julia only finds when the program runs, as in `f = functions[1]; f(x)`,
    and those on other threads or tasks. It also includes changes that the `try` itself made before such a call. The
    derivative is now right, or there is an `EnzymeCaughtExceptionError`, as in some loops. It can still be wrong without
    an error if a rule throws after it has changed its argument, as that of `cholesky!` does for a matrix that is not
    positive definite. With `@atomicswap` before the error, there now is an `EnzymeNoDerivativeError`, as there is without
    a `try`.
  - `Forward` and `Reverse` once **returned a wrong value and a wrong derivative without an error** if the `try` was in a
    called function, because Enzyme took that function for one that only reads.
  - `Reverse` once read and wrote beyond the end of a derivative if the function made an array longer or put another array
    in its place. It **returned the derivative of only one factor without an error**, or ended Julia with a segmentation
    fault. The derivative is now right if the function stored only constants, or an array of the program itself.
    Otherwise there is an `EnzymeCaughtExceptionError`. That error now also comes in a few programs that were right
    before: if the function changes an element of an `Any` or `Real` array that is an argument of the differentiated
    function, pushes a tuple of constants onto an array of tuples, or has the `try` itself and stores a constant there
    that it got as an argument.
  - `Reverse` once **lost derivatives without an error** if the function made an array shorter, as with `empty!`, and the
    program then added elements to it. In loops, this ended in a `BoundsError` on Julia 1.10.
  - `Reverse` over `Reverse` once crashed for each function that changed an active array and then threw.
  - `Reverse` once refused a program with an `EnzymeCaughtExceptionError` if the function that throws only read an element
    of an `Any` array.
  - `Forward` and `Reverse` once **lost a derivative without an error** if the function stored a number in a global array,
    `Dict` or object and then always threw, and the program read it there afterwards. The same went for `Reverse` and an
    array in an argument marked `Const`, also inside another object. There now is an `EnzymeRuntimeActivityError`, as
    there is without an exception. Logs that nothing differentiated reads, counters and stored times still work
    (`constant_stores_before_throw`). Enzyme can now refuse a few programs that were right before. All that we found are
    refused without the exception as well, such as a function that puts the old number back before it throws, or on Julia
    1.12 and later one that passes the global array on to a function that checks the bounds.
  - `Forward` once **lost a write without an error** if the function wrote to a new object that another function had put
    into an older one, as in `l[1] = wrap(p); fill!(p, x)` with a `fill!` that always throws.
  - **Still wrong without an error**, with and without an exception: a number that the program reads back from a global,
    if it got there by `push!` onto a list of tuples, by an atomic exchange, or by a function that Julia only finds when
    the program runs.
- `Reverse` over `Reverse` once **lost part of a second derivative without an error** on Julia 1.11 and later if a function
  that is not inlined made a vector longer and stored an active number in the new element, as with `push!`. For
  `b = [x, 4.0]; f!(b, x); b[3] * x`, with a function `f!` that calls `push!(b, x)`, it gave 1 instead of 2.
- `Reverse` over `Reverse` no longer ends Julia with a segmentation fault, or raises a `BoundsError` that the program does
  not, if the program copies an array of structs that hold both numbers and references, such as
  `struct P; w::Float64; v::Vector{Float64}; end`.
- The same crash is gone for `Reverse` over `Reverse` on Julia 1.11 and later if the program makes a vector of structs longer,
  as with `push!`, and a struct holds an integer or a reference beside its number.
- Reverse gradients no longer get slower by a step when a function reads many constant arrays and writes many others. Before
  each call, Enzyme checks that the written arrays share no memory with the constant ones. Past 256 pairs of arrays, such
  as 40 constant and 7 written ones, that check went through all objects in every call, and could also allocate. It now
  compares up to 64 constant arrays directly, however many arrays are written. Check for `many_written_ranges` with
  `Enzyme.has_dogfood_repair`.
- `mul!(C, A, B, α, β)` with a `Tridiagonal` matrix `A` of up to 3×3 and a matrix `B` no longer stops on Julia 1.12 if `α`
  or `β` has a derivative and `A` and `B` have none. It stopped with `EnzymeRuntimeActivityError` ("Mismatched activity
  for: ... select ..."). LinearAlgebra computes each entry there with `sum` over a generator, which returns its number in
  a slot of the caller, but the caller also tests whether the number came as an object. It never does. Enzyme could not
  rule out that this object holds `α` and `β`, while the slot holds constant data. Enzyme now removes the test if the
  function never returns an object. A function of your own that computes such a sum next to a struct with an active number
  could stop on Julia 1.13 too. Check for `union_box_tests` with `Enzyme.has_dogfood_repair`.
- On Julia 1.11 and later, a second derivative is now right if a vector and its tangent start at different places in their
  memory, such as after `popfirst!(v)`. If the function reads the vector in a loop, Forward over Reverse, Reverse over
  Forward and Forward over Forward read the tangent in front of or behind its elements, without an error. Forward over
  Reverse could also stop with an `IllegalTypeAnalysisException`, even if the starts were the same. Check for
  `nested_shadow_starts` with `Enzyme.has_dogfood_repair`.
- Reverse and Forward no longer stop on Julia 1.12 where a value is a `Diagonal` or a `Matrix` and the code reads the size
  of the `Diagonal`, as in `E = c .* Diagonal(u); E[end, end]` in a loop, or `E = Diagonal(u) .+ c` where `E` is used
  again. They stopped with `EnzymeNoDerivativeError: cannot handle unknown binary operator` and the warning "Cannot deduce
  type of load". Julia tests for the `Matrix` only, and takes the value for a `Diagonal` if the test fails. Enzyme took the
  type of such a value from a test that succeeded only. It now also takes it from tests that failed, if they leave one
  type. Check for `remaining_object_types` with `Enzyme.has_dogfood_repair`.
- Reverse and Forward no longer stop with `IllegalTypeAnalysisException` where a value is a `Diagonal` or a `Matrix`, say,
  and the code passes it to a function for a `Matrix` after it has tested that it is one. Enzyme took the layout of the
  `Matrix` from that function back to the `Diagonal`, in two cases. In the first, LLVM knows that the value is a
  `Diagonal`, as in `E = Diagonal(u) .+ Float64(n & 0)`, so that the call never runs. Enzyme now removes a test of two
  types that it knows. In the second, the value is one of several objects that the code chooses in more than one step. The
  function now gets a value that can only be one of those that pass the test. Check for `tested_merges` with
  `Enzyme.has_dogfood_repair`.
- The same programs no longer stop with `IllegalTypeAnalysisException` on Julia 1.10, where LLVM can make one `switch` of the
  tests for a `Matrix` and for a `Diagonal`, say. Enzyme read single comparisons only. It now also reads what each case of such
  a `switch` tells about the value, and removes the cases that are never taken. Check for `type_test_switches` with
  `Enzyme.has_dogfood_repair`.
- `mul!(C, A, B, α, β)` with a scale that has a derivative no longer stops with an error on Julia 1.10 where `A` and `B`
  share memory, as in `mul!(C, A', A, α, β)` or `mul!(y, Diagonal(x), x, α, β)`. Julia finds the inner functions of the product at run
  time there, and Enzyme took them to store in all their arguments. A number as a factor, as in `mul!(C, 2.0, B, α, β)`, no longer
  stops with an `EnzymeRuntimeActivityError` in Reverse or a `MethodError` in Forward. Check for `product_operands` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.12, Forward and Reverse no longer lose the derivative of a number in a caught exception that the program only stores
  or hands on, as in `catch err; y[1] = err.value; end`. Julia moves such a number as an integer, and Enzyme did not see that
  it is one. It now raises `EnzymeExceptionPayloadError`, as on Julia 1.10. Check for `moved_exception_reads` with
  `Enzyme.has_dogfood_repair`.
- Forward and Reverse no longer lose the derivative of a number that a helper takes from a caught error which it fetches itself,
  as in `err = first(current_exceptions()).exception`. Such a helper often gets nothing with a derivative, so Enzyme made no
  derivative of it. It now raises `EnzymeExceptionPayloadError` if the helper writes or returns such a number, as it does if
  the `catch` reads the number itself. This includes a number from an argument marked `Const`, for which the derivative was
  right before, and a helper that only prints a part of an array, as `a[1:n]`, or a rounded number. On Julia 1.13 it also
  includes a helper that returns a small error without arrays, such as one number and one integer, if the program knows its
  type and only uses the integer or prints the error. Otherwise, helpers that only look at
  the type of the error, a whole number in it, or the size of an array, and those that compare, print or log a number or the
  whole error, work as before. So do functions that return a value or the error, as long as there is no error, and helpers
  that are declared inactive with `EnzymeRules.inactive`. The derivative is still lost without an error if the helper that
  reads the number gets the error from the `catch`, through a function that Julia only finds at run time, as in
  `[e.exception for e in current_exceptions()]`, or from an object into which the program put it before, such as a `Ref` or a
  list of errors. The old derivative of an array also stays if a helper only sets the array in the error to a constant. Check
  for `fetched_exception_reads` with `Enzyme.has_dogfood_repair`.
- Reverse no longer loses the derivative where a function writes a value with several numbers into `Const` data at once, and the
  program then reads only one of them, such as the imaginary part of a `ComplexF32`. LLVM writes such a value as one integer
  if it is small, like an immutable object of two `Float32`, or of an `Int32` and a `Float32`. Enzyme only compared where the
  write and the read begin, so it missed a read of any number but the first. It now raises `EnzymeRuntimeActivityError`,
  as it does for a write of a single number. It also raises if the number that the program reads is a constant that a helper
  wrote together with a differentiated one, which loses nothing. Check for `const_number_parts` with `Enzyme.has_dogfood_repair`.
- Reverse no longer loses the derivative of a number that the function of a custom rule writes into `Const` data through an
  error that it caught, such as the array in a `BoundsError`. The gradient is right if the rule gets that array as
  `Duplicated`, because it came in a tuple or an object with differentiated data, and the program later reads the array from
  there, too. Otherwise Enzyme raises `EnzymeRuntimeActivityError`, as it does for a function that writes into the array
  directly. This includes a write in a helper that only gets the error, if that holds the number, too, and a write before an
  error that the function catches, as in a helper that always throws. A rule still gets `Const` if its function only checks
  bounds, or only reads, prints or logs the error that it caught. If the function hands the error to other code that Enzyme
  cannot see through, the rule may get `Duplicated` although nothing is written. All of this also holds for a helper that does
  not get the error, but fetches it with `current_exceptions()`. As any function can do that, the rule may also get `Duplicated`
  if the `catch` calls a function that is only known at run time. A write can still be lost without an error if a method writes
  there that Enzyme cannot find out when it compiles the derivative: one for an error that only code of unknown type throws,
  or one that always throws after its write. If Enzyme finds such a method, it may also raise where nothing reads the array
  later, as in a loop. Check for `rule_caught_errors` with `Enzyme.has_dogfood_repair`.
- Reverse no longer loses the derivative of a number that the function of a custom rule writes into an array from a `Const`
  tuple or immutable object, if the function first puts the array and the number into a new tuple, `Ref` or object and a helper
  writes through that. Enzyme raises `EnzymeRuntimeActivityError`, as it does if the array itself is a `Const` argument. A rule
  whose function only reads through such a tuple works as before. Check for `rule_held_writes` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer loses the derivative of a number that the function of a custom rule writes into `Const` data through a call
  that Julia only resolves at run time, such as `fill!(ref[], a)` with a `Ref{Any}`. Enzyme now looks up the method when it
  compiles the derivative, and raises `EnzymeRuntimeActivityError` if that method writes such a number, as it does for a
  function that writes into the array directly. A rule whose function only reads, copies, prints or logs the array behind such
  a call works as before. If the rule gets the array as `Duplicated`, because it came in a tuple or a `Ref` with differentiated
  data, the gradient is still right if the program later reads the array from there, too. On Julia 1.12 this now also holds
  for a tuple that has plain data beside the array, such as an immutable object with the array and an `Int`, where Enzyme
  raised the error. It still raises the error if the program reads the array from somewhere else, or makes such a tuple in each
  round of a loop. This also refuses a few programs that were right before: those that fill the array again before they read it
  from another tuple. The program itself still resolves the call when it runs. A write can still be lost without an error if
  Enzyme cannot know the method when it compiles, as for a callback that the function takes from a `Vector{Any}`, and for a
  call through `Base.invoke_in_world`. Check for `rule_runtime_writes` with `Enzyme.has_dogfood_repair`.
- Reverse raises `EnzymeRuntimeActivityError` where a function stores a number in `Const` data that it computed before a `try`
  and uses after it, or in its `catch`, and then reads the data. Julia keeps such a number in a stack slot as an integer, and
  its derivative was lost without an error. Julia 1.12 does so with complex numbers and tuples, too. A constant that is stored
  in this way is also refused if Julia kept it in one tuple with a differentiated number. On Julia 1.10, Enzyme now also
  raises this error if the function begins with a `try`. It crashed Julia or never returned there. Check for
  `const_storage_after_try` with `Enzyme.has_dogfood_repair`.
- Reverse no longer stops with an `EnzymeNoTypeError` ("Cannot deduce type of phi") at a loop that builds a struct which only
  an error message uses, as the bounds checks of nested broadcasts do on Julia 1.12. LLVM read a field of that struct once before
  the loop, before anything had written it, and Enzyme could not tell the type of what it found. Whether LLVM left such a read
  depended on the size of the function, so a longer or shorter version of the same code could work. Check for
  `unwritten_slot_reads` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now keep the derivative with respect to a scale that is exactly 0 or 1 in `mul!(C, A, B, α, β)`,
  and in `axpy!(α, x, y)` and `axpby!(α, x, β, y)` where they do not reach BLAS, as with an integer or a sparse `x`. For a sparse `x`, this
  includes -1. The libraries leave such a scale out of the computation, and the derivative was silently 0, for example with respect to `α` at `α == 0`. The
  values stay the ones that Julia computes, also beside `Inf` and `NaN`, and a constant scale still takes the short way.
  This needs a real or complex floating-point scale and an output `C` or `y` that is not sparse. Check for `scale_slopes`
  with `Enzyme.has_dogfood_repair`.
- A custom rule now receives a `Const` array as `Const` in two more cases where the array comes from a tuple or an object that
  also holds active data: the function of the rule passes the array to a method that is only known when the program runs, if Julia
  infers that this method changes nothing, as for `length` or `sum`, or keeps the array in a tuple or a broadcast that a function
  which is not inlined reads. The rule used to get `Duplicated` with a zero-filled copy, made on every call. The gradient was
  right, but a rule that accepts only `Const` for that argument stopped with its own error. A rule that accepts only `Duplicated`
  there now has no matching method, as when the array is passed to it directly. For a method that may write to the array, such as
  `fill!`, the rule still gets `Duplicated`. Check for `unknown_calls_in_rules` with `Enzyme.has_dogfood_repair`.
- Reverse can now differentiate the weights in a vectorized product when the loop
  carries the address of a constant input as an integer and uses masked loads.
  Enzyme could stop at the pointer increment with `Could not keep minus one`
  while testing a possible type for the address (`phi_address_increment`).
- The derivative of `rem(x, y)`, `mod(x, y)` and `divrem(x, y)[2]` in `y` was off by one where `x` is just below a multiple of
  `y`, as at `x = 1.0` and `y = 0.1`: Forward and Reverse gave -10 instead of -9. `rem(x, y, RoundNearest)` could be off by
  two. `rem(x, y)` is `x - n * y`, and Enzyme took the whole number `n` from the rounded quotient `x / y`, which is `10.0`
  here, while `rem` itself uses 9. It now computes `n` from the remainder. The same holds for `fmod` and `remainder` in C and
  C++ and for Fortran's `MOD` and `MODULO`. At an exact multiple, where the function jumps, the derivative is still that of one
  side. Check for `remainder_quotient` with `Enzyme.has_dogfood_repair`. It needs the libEnzyme build that this version declares.
- Forward and Reverse no longer lose the derivative with respect to an entry of `B` that is exactly zero in a product
  `A * B` that does not go to BLAS, for example if `A` is a view with gaps in its rows or an integer matrix, real or
  complex. **The derivative was 0 there without an error.** Since Julia 1.11, LinearAlgebra leaves out the terms of such an
  entry, and Enzyme differentiated only the terms that were computed. `dot(x, A, y)` had the same fault in the zeros of `y`
  (before Julia 1.10.14 and 1.13; with a sparse `A` on every Julia 1.10). So had `dot(x, A, y)` with a symmetric sparse `A`
  where `x` and `y` are both zero, as in a quadratic form `dot(x, A, x)`, `A * x` in the stored zeros of a sparse vector
  `x`, and `mul!(C, c, s * I, α, β)` at `s == 0`. The values stay as Julia computes them, also if `A` has an `Inf` or `NaN`
  beside a zero of `B`: that term has no part in the value or in the derivative. A zero in a `Const` factor is still left
  out, so it costs no time; a zero in an active factor now takes the time of any other entry. On Julia 1.11, `dot(x, A, y)`
  with a symmetric sparse `A` stays as it is: Julia itself leaves out too many terms there, so the value is wrong too if
  only one of `x` and `y` is zero in a place. Write `dot(x, A * y)`. Check for `zero_factor_slopes` with
  `Enzyme.has_dogfood_repair`.
- The gradient of a view with gaps times its own transpose or adjoint, as in `transpose(G) * G` or `G * G'` with
  `G = view(F, 1:2:10, :)`, no longer has a call that Enzyme differentiates only when it runs (Julia 1.12). The same holds for
  `transpose(G) * H` with two views of one type, since Julia tests whether both are one matrix when the product runs. For a
  matrix times its own transpose, the call made the gradient of a small product slower, about four times for a 4×4 result, and
  code that checks `Enzyme.derivative_report` for calls of this kind refused both gradients. The gradients were right. Check for
  `self_product_calls` with `Enzyme.has_dogfood_repair`.
- Enzyme no longer refuses a function that only reads the data it holds, passed without `Const`, because the function asks
  about a type that Julia cannot infer. It stopped with an `EnzymeMutabilityException` if such a type, or a value of such a
  type, reached a method with static parameters that Julia inlined (Julia 1.12), `T <: S`, `x::AbstractVector` or another
  type that is not concrete, `fieldtype`, `TypeVar`, `Vector{T}`, `isassigned` (Julia 1.12) or `Base.donotdelete`. A
  function that stores its active argument in the data is still refused. Check for `readonly_runtime_builtins` with
  `Enzyme.has_dogfood_repair`.
- Forward and Reverse now differentiate a function that makes a `Timer` itself, as in `wait(Timer(0.1))` or
  `t = Timer(0.1); close(t)`. They stopped with the same errors as for `sleep` (next entry). `Timer(f, seconds)`
  calls `f` when its time has come. It works if `f` has no data with a derivative. Otherwise it still stops with an error, now
  an `EnzymeTimerCallbackError` that says what to do instead: Enzyme cannot tell when Julia runs `f`, and would lose its
  derivative. Check for `timer_calls` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now differentiate a function that calls `sleep`, also in a `try` or in a task that the function starts.
  They stopped with "No forward mode derivative found for `jl_uv_associate_julia_struct`" and "No augmented forward pass found
  for `jl_uv_associate_julia_struct`". The function still waits, and the derivative goes past the wait. Check for
  `sleep_calls` with `Enzyme.has_dogfood_repair`.
- With the option `Enzyme.API.strictAliasing!(false)`, Reverse could stop on Julia 1.12 with an `EnzymeNoTypeError`
  ("Cannot deduce type of memset") for a function that broadcasts into an array, such as `b .= 0.5 .* a .+ x`. Julia passes
  the arrays of such a broadcast in a stack slot that it clears first, and Enzyme did not know that the slot holds
  references. Enzyme can still print "Cannot deduce type of store" or "of load" with that option off. Check for
  `cleared_reference_slots` with `Enzyme.has_dogfood_repair`.
- With `Enzyme.API.strictAliasing!(false)` and `--check-bounds=yes`, which `Pkg.test` uses by default, Reverse could stop on
  Julia 1.12 with an `EnzymeNoTypeError` ("Cannot deduce type of phi"), or crash while it wrote that message. This happened
  for a sum over an array that a loop took out of a tuple, such as `for out in (a, b)`. Check for `indexed_tuple_reloads`
  with `Enzyme.has_dogfood_repair`.
- A Reverse gradient of a loop that starts from a `Const` array and goes on with `Duplicated` buffers no longer allocates on
  each call after the first, as in `state = initial; for k in 1:n; out = buffers[k]; step!(out, state, x); state = out; end`.
  Static activity made a new zero-filled copy of `initial` on each call as its shadow. If the function only reads `initial`,
  Reverse only adds to that copy, and nothing reads what it added, so the derivative now uses an array that an earlier call
  left. Each thread keeps up to 16 such arrays; the GC can free those above 64 KiB. This needs an array of floating-point or
  complex numbers. Forward, runtime activity and derivatives that are differentiated again make a new copy as before, and so
  does Reverse if `reshape`, a custom rule or a function known only at run time gets the array. A `Const` array used as
  temporary storage still raises an `EnzymeRuntimeActivityError`. Check for `unread_zero_shadows` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.12, Reverse no longer makes a zero-filled copy of every `Const` array in a struct or closure on each call if the
  struct or closure also holds a tuple of numbers. This happened if a function reads the tuple with `t[c]`, in a loop that the
  compiler does not unroll, or if the compiler copies the tuple into the closure as a whole. An example is
  `ntuple(j -> row(s, t, j), Val(K))` with constant arrays in `s` and active numbers in `t`. The copies grew with the size of
  the arrays, also of those that the function never reads, for example 720 kB per call for an array of 300 x 300. Values and
  gradients do not change. Check for `indexed_constant_fields` with `Enzyme.has_dogfood_repair`.
- Reverse clears the old derivative when a called function overwrites an array element
  with a constant in a `catch`. On Julia 1.12 and 1.13, it also handles a cache cleared
  after the `try` and an array held in a `Vector{Any}` across loop iterations
  (`saved_try_references`). It can still silently keep the old derivative if the array is
  assigned inside the `try`, or if the function also reads it from a `Vector{Any}`, or
  from a list or an object that it made itself. On Julia 1.10, this also happens if the
  array comes in a struct that another function returned.
- Reverse no longer copies a `Const` array on every call because another call of the same function passes active data in its
  place, also if that function calls itself, as `Base.mapreduce_impl` does. A loop that sums `abs2(X[i, j] - m[i, j])` for
  each column with `mapreduce_impl`, called once with `X` and `m` and elsewhere with the two exchanged, made a zero-filled
  copy of the whole constant matrix for each column, even where the second call never ran. The gradient was right. The calls
  that pass constant data are now differentiated through a copy of the function that calls itself. Check for
  `recursive_constant_callers` with `Enzyme.has_dogfood_repair`.
- Reverse keeps calls that can throw inside the `try`, even when only the primal needs
  their return value. The function's own exception used to escape (`calls_in_try`).
- Forward and Reverse raise `EnzymeExceptionPayloadError` on direct reads of potentially
  active numbers from a caught exception or an array it carries. Those reads used to
  give a silent zero derivative. The error also appears if the number comes from an
  argument marked `Const`, for which the derivative was right before. Indirect reads
  through other calls can still lose the derivative (`caught_exception_reads`).
- On Julia 1.10, Enzyme now differentiates `insert!`, `pushfirst!`, `popfirst!`, `deleteat!` and other functions that add or
  remove elements in front of others, in Forward and Reverse. They stopped with an `EnzymeNoDerivativeError`, and so did
  functions that call them, such as some products of sparse matrices. As on later versions of Julia, the shadow of an
  argument has the elements of the input at their old positions after Reverse. The functions still stop with an error if
  the elements are a small union of numbers, such as `Union{Float64, Missing}`. Check for `julia110_array_shifts` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Forward over Reverse no longer loses the derivative of a copy such as `copyto!` or `append!` if the type of the
  vector is only known when the program runs, as for `v = r[]` with `r::Ref{Any}`. **The second derivative was wrong, without an
  error.** The reverse step of the copy keeps only addresses, and the outer derivative took them for constants. Julia 1.11 and
  later did not have this error. Check for `copied_address_tangents` with `Enzyme.has_dogfood_repair`.
- Reverse no longer writes into constant data if the program puts it into one of several wrapper types, chosen at run time, and
  passes that on. On Julia 1.10, `mul!` does this with a constant `Symmetric` or `Hermitian` sparse matrix. The gradient was right, but
  **Reverse added derivatives to the entries of the constant matrix itself, without an error**, so every later result with that
  matrix was wrong. With `set_runtime_activity`, this did not happen. Check for `merged_constant_boxes` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse no longer loses gradients if a vector shares its memory with a matrix, as after `v = vec(m)`, and then
  changes its length with `push!`, `pop!`, `resize!`, `sizehint!` or the like. Julia gives the vector memory of its own at that point, and
  what Reverse had collected there did not get back to `m`. **Such a function now returns another gradient**: it was wrong
  before, without an error. Check for `julia110_array_shifts`, too.
- On Julia 1.10, Reverse keeps the derivatives that the shadow of an argument already holds if the function removes elements of
  that vector and adds others, also for complex numbers, tuples and structs. Only vectors of floating-point numbers kept them;
  for the others, **the gradient was silently too small**. Check for `julia110_array_shifts`, too.
- On Julia 1.11 and later, Reverse no longer gives a wrong gradient if a vector shares its memory with another array, as after
  `v = vec(m)`, its elements hold an integer beside a number, as in `struct P; k::Int; w::Float64; end`, and `popfirst!`,
  `deleteat!` or the like removes elements in front of others. If the function read `m` afterwards, **its gradient was shifted
  by one place, without an error**. Such vectors now follow the rules for elements that hold references. For both, Forward over
  Reverse also keeps the derivative of a weight in the shadow that is zero itself. Check for
  `shared_integer_records` with `Enzyme.has_dogfood_repair`.
- Forward over Reverse no longer stops with an `EnzymeNoDerivativeError` ("cannot handle unknown binary operator") if only one
  branch of a function needs an integer for its reverse pass. This happened on Julia 1.12 for the length of a vector in
  `insert!(v, length(v), a)` if another branch removes elements. Check for `repeated_tape_reads` with `Enzyme.has_dogfood_repair`.
- Reverse could raise `EnzymeNoTypeError` in a loop that selects a `Float32` or a `Float64`. LLVM can split
  the double into two integers and put its bits back together (Julia 1.10), or pack the single into the
  low half of a wider value (Julia 1.12). Enzyme now uses the original load when all its bits reach the
  read in order. Check for this repair with `Enzyme.has_dogfood_repair(:rejoined_float_loads)`.
- Reverse can differentiate a loop that chooses between an integer and a floating-point number at run time,
  for example `c == 1 ? x[1] : x[2]` for a tuple `x::Tuple{Int8,Float64}`. When the loop carried the chosen
  number and the test separately, Enzyme could report that a floating-point number was copied in parts
  (Julia 1.10) or that it could not deduce a type (Julia 1.12). It now uses the test to separate the two
  values before type analysis. Check for this repair with `Enzyme.has_dogfood_repair(:loop_selected_payloads)`.
- On Julia 1.12, static Reverse could raise `EnzymeRuntimeActivityError` when copying a
  reshaped view into a nested broadcast. Julia passes the array reference separately,
  leaving its word in the stack copy unwritten. Enzyme now checks that no write touches
  the word before giving it a zero shadow. Check for `unwritten_slot_words` with
  `Enzyme.has_dogfood_repair`.
- A derivative through `Base.invokelatest(f, x)` is now always that of the method Julia calls, the newest one. If code that
  started before `f` was redefined took the derivative, as a function that redefines `f` with `eval` does, Enzyme
  differentiated the old method and **returned a wrong value and a wrong derivative without an error**. If `f` itself was new,
  it stopped with a `MethodError` ("method too new to be called from this world context"). On Julia 1.13 only reverse mode was
  wrong, and a redefined `f` gave the right value with the derivative of the old method. `Base.invoke_in_world(world, f, x)`
  had the same fault, because Enzyme ignored `world`. It now differentiates the method that `f` has in that world. The reverse
  pass uses the same method as the forward pass, also if `f` is redefined between them. If `world` is from before Enzyme was
  loaded, Enzyme raises an `EnzymeWorldAgeError`, because its own methods do not exist there. Load Enzyme before the code that
  records the world. Check for `latest_world_callees` with `Enzyme.has_dogfood_repair`.
- A derivative that failed with a `MethodError` because the call had no method works once a method exists. Enzyme kept the
  error for that call until the end of the session. This happened to a function that was too new for the code that took the
  first derivative ("method too new to be called from this world context"), and then failed from the newest world as well,
  where Julia calls it. It also happened if the missing method was defined after the first attempt. Check for
  `missing_method_worlds` with `Enzyme.has_dogfood_repair`.
- Enzyme now differentiates a function that reads or writes a mutable object through a pointer with `unsafe_load(p)` or
  `unsafe_store!(p, o)`, as in `mutable struct N; x::Float64; y::Float64; end` and `p::Ptr{N}`, also if it follows pointers
  from one object to the next. It stopped with an `AssertionError` ("Expected cc to be bits_value"), or with an
  `IllegalTypeAnalysisException`, for example if the function passed the object on to one that is not inlined. Enzyme took the
  memory behind every such pointer for the storage of an array of mutable objects, which holds references to them. It now
  decides this for each read, and gives no type to one that can be either. On Julia 1.10, it also differentiates a function
  that is not inlined and reads such a reference as a `Ptr{Cvoid}`. Reverse also silently lost a gradient if
  `unsafe_copyto!(p, q, 1)` copied a reference to a mutable object into a `Const` array. It now raises an
  `EnzymeRuntimeActivityError`. Check for `pointer_to_objects` with `Enzyme.has_dogfood_repair`.
- Repeated Forward over Reverse calls now release each direction's copy of the
  buffers that Reverse uses for nested loops with variable trip counts. A lookup
  such as `findfirst` inside a loop could retain native memory on every call
  even when the gradient and its directional derivatives were correct.
  Check with `Enzyme.has_dogfood_repair(:packed_cache_buffer_frees)`.
- `make_zero(d)` for a `Dict` puts each value at the place of the table where `d` has it. It had inserted the entries again,
  which can give them other places. The derivative of `d[k]` uses the place from `d`, so with `Duplicated(d, make_zero(d))`
  derivatives came to other keys without an error. This happened to about one in eight random dictionaries with 8 entries
  and to half of those with 150, and also after `delete!` or `sizehint!`. The shadow of an `IdDict` now has the keys of the
  original, so that `dd[k]` finds the derivative also if `k` is an array. `make_zero!` and `remake_zero!` keep the places and
  the keys. Check for `dictionary_shadows` with `Enzyme.has_dogfood_repair`.
- Reverse keeps the derivative of what a function reads from `deepcopy(d)` of a `Dict` or an `IdDict`. On Julia 1.11 and
  later it was zero without an error, also for a `Memory` in a struct. On Julia 1.10 Reverse could change keys of `d` that
  are arrays, or give a derivative to another key. The derivative belongs to the value that was copied, also if the
  function later stores another value for its key in either `Dict`. Reverse stops with an error in three cases. One is a
  value with a derivative for which the copy has another key: a mutable key without its own `==`, an immutable struct
  without its own `==` that holds such an object or an array, and in an `IdDict` each key that is or holds a mutable
  object. Another is a number with a derivative that was in `d`, alone or in a field of an immutable value that also holds
  a number directly, if the function stores something else than a number of that type in its place. The third is an
  immutable struct that refers to its own type or that can have undefined fields, if the function calls `deepcopy` on the
  struct alone, or if its copy has a derivative and the function itself makes the struct or reads it from a place without
  a concrete type, such as a `Vector{Any}`. Before, the result could be zero. A `deepcopy` of an immutable struct also
  keeps the numbers of an immutable value in a field without a concrete type. Check for `deepcopied_dictionaries` with
  `Enzyme.has_dogfood_repair`. Not repaired, with or without `deepcopy`: a number that a function reads from a `Dict` for
  `Any` loses its derivative if the function then stores another value for the key. So does a number in an immutable
  struct that refers to its own type, and a number in a field without a concrete type of an immutable value, if the `Dict`
  holds such values inline or the value holds no number directly. In these cases the derivative is in the shadow of the
  value that was replaced. If it deletes the key after reading a number or an array, Reverse stops with an error.
- Reverse no longer mixes up or repeats derivatives if a function reads an immutable struct with a number from an array or
  a `Dict` whose element type is not concrete, such as `Any`, or from a field whose name or index is only known at run
  time. If the struct also has a number in a field without a concrete type, all reads from arrays and dictionaries used
  the same object for the first zero of that field, so the derivative of one read was added to the others. In a read by
  name, such a number was counted twice, and each further call also repeated what was in the shadow already. There was no
  error in any of these cases. Check for `own_zeros_of_reads` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse no longer crashes Julia after a function waits for a timer, as with `sleep` in a task that it starts.
  Enzyme gives calls in a `try` an exception handler of their own, also in Julia's code for that wait. Leaving the one around
  the call that takes Julia's lock for files and timers released the lock at once, and releasing it again later broke the list
  of locks. Such calls no longer get a handler.
  Check for `handler_state_calls` with `Enzyme.has_dogfood_repair`.
- `autodiff_deferred` and `autodiff_deferred_thunk` inside a kernel use custom rules, as `autodiff` does outside of one:
  `EnzymeRules.augmented_primal`, `reverse`, `forward` and `inactive`. Before, the compiler of the kernel inlined a function that has a rule like any other,
  and Enzyme differentiated its code instead, without an error. So if a rule gives another derivative than the code, as for a
  function with `inactive`, **a gradient that such a kernel computes now changes**. If the function was not inlined, or was
  the differentiated function itself, compilation stopped with an `InvalidIRError` about `julia.get_pgcstack`, because Enzyme
  compiled the rule for the processor. It now compiles the rule for the device, so a rule can only do there what a kernel can.
  A rule that calls BLAS, allocates or uses a `Dict` stops the compilation of the kernel with an error, where the code of the
  function may have compiled before. The rules that Enzyme has itself, as for `hypot`, also apply. A derivative of a derivative
  inside a kernel still does not compile. The first kernel of a session with Enzyme and its first derivative in a kernel
  together take about 9 s to compile on Julia 1.12, before 14 s. On Julia 1.10 they take 8 s as before, of which a second has
  moved from the derivative to the kernel. Check for `kernel_custom_rules` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse can differentiate through a function that returns a copy of a
  `Const` array together with a reshape of that copy. If the function was not inlined,
  even reading only the copy could raise `EnzymeNoDerivativeError` at `ijl_reshape_array`.
  Check with `Enzyme.has_dogfood_repair(:constant_copy_reshape)`.
- On Julia 1.10, Reverse can differentiate a function that uses an array address as a
  dictionary key and compares the address, or the number stored for it, with a constant.
  The possible `KeyError` of the lookup caused an `IllegalTypeAnalysisException` at
  `UInt(pointer(x))`, also with the lookup in a function that is not inlined. Check for
  `integer_address_keys` with `Enzyme.has_dogfood_repair`. This repair requires the
  declared libEnzyme build. On Julia 1.12 and 1.13 such a lookup still fails.
- Reverse no longer ends the Julia process with a segmentation fault (Julia 1.10 and 1.12), or stops with an
  `IllegalTypeAnalysisException` (Julia 1.13), if a function that is not inlined reads the addresses of several mutable objects
  at once from an array of them, as in `unsafe_load(Ptr{NTuple{2, Ptr{Cvoid}}}(pointer(v)))`, follows the first of them, and the
  type of the objects starts with a floating-point number, as in
  `mutable struct S; scale::Float64; n::Int; a::Vector{Float64}; end`. An address read as an integer, as in
  `unsafe_load(Ptr{UInt}(pointer(v)))`, stopped it with an `IllegalTypeAnalysisException` on every version. An array of mutable
  objects holds references to them, but Enzyme took the copied bytes for the fields of an object, so it treated an address as a
  number. Check for `boxed_slot_copies` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse keep integer array indices intact when a branch chooses the index and
  the function also tests the bits of a `Float32` and a `Float64`. On Julia 1.12 a bounds
  check could then cause `IllegalTypeAnalysisException` even for an index in bounds.
  Check for `mixed_float_integer_stores` with `Enzyme.has_dogfood_repair`.
- Forward now gives right derivatives after a copy from a constant array of plain structs whose numbers follow an
  integer or have several types, for example `copyto!(a, b)` with a `Const` array `b` of
  `struct S; n::Int; x::Float64; end`. If the count was known only at run time, it took the numbers in `b` for derivatives
  without an error. With runtime activity, `copyto!` inside one array of such structs no longer stops with an
  `EnzymeNoTypeError`. Reverse was right. `copyto!` and slices now copy these arrays field by field in Forward too.
  Check for `mixed_number_forward_copies` with `Enzyme.has_dogfood_repair`.
  - Structs with a raw pointer (`Ptr`) beside a number are copied as before: Forward still gives a wrong derivative
    without an error if they come from a constant array and the count is known only at run time.
- Several C and C++ derivatives need the new libEnzyme build. Use `Enzyme.has_dogfood_repair` to check for each repair.
  - In C and C++, Reverse through `a[i] = b[j]` could lose the derivatives of the numbers in a struct that also has an
    integer or a pointer, such as `struct { double v[3]; int id; }`, when both indices were known only at run time.
    Forward could take the numbers of a constant `b` for derivatives (`indexed_record_copies`). A struct that also has
    an array of pointers or integers, a union or plain bytes can still give a wrong derivative without a warning.
    So can a `memcpy` of an array of structs whose length is known only at run time: it counts as a copy of whatever
    the first field is.
  - Split Forward in C and C++ keeps the shadow of a buffer in the loop iteration that allocates and frees
    it (`split_forward_buffers`). When the function fills the buffer and then overwrites it with zeros or
    constant data, the old numbers no longer contribute to the derivative (`split_forward_constants`).
    They still do, without a warning, if only the caller fills the buffer, if a nested loop fills a matrix, or if a
    loop fills one field of an array of structs.
  - On LLVM 15, optimization could turn several derivatives computed together into zeros if the original
    function accessed memory only through its arguments (`batch_argument_memory`).
  - Split Forward reports an unsupported indirect call when a callback passes its own address to another
    function. The compiler could abort while building the callback table (`split_callback_diagnostic`).
- A new libEnzyme repairs these faults. Check for each with `Enzyme.has_dogfood_repair`. They need the libEnzyme build that this
  version declares.
  - On Julia 1.10, Reverse now updates the correct array when a recursive call swaps two arguments and returns one of them
    (`recursive_swapped_arguments`).
  - Reverse handles early returns from `GC.@preserve`, including a return inside a `catch`. It reports an error for regions
    it cannot reverse safely (`gc_preserve_return`).
  - In C and C++, Reverse now includes contributions from floating-point fields passed as integer bits to `enzyme_out`
    (`integer_argument_lanes`) and from a mutable file-local static variable written by a caller and read by a callee
    (`static_scalar_loads`).
  - Reverse keeps a constant array intact when one virtual method stores its address in an active object and another
    reads it (`virtual_pointer_fields`).
  - Separate forward and reverse passes now use the original pointers from a masked load even when the program later
    overwrites them (`masked_pointer_tapes`).
  - A copy of constant data ends the derivative of the number that it overwrites, also if a struct has an integer before that
    number, as in `copyto!(s, TABLE)` for `struct S; n::Int; v::Float64; end`. Reverse kept the old derivative without an error.
    `set_runtime_activity(Reverse)` no longer sets an array of the program to zero, if the array has no derivative and the
    program copies constant data into it or calls `fill!(y, 0.0)`. `set_runtime_activity(Forward)` no longer does that for a
    copy inside of one array, such as `copyto!(y, 2, y, 1, n)` (`copied_constant_data`).
  - Reverse no longer ends Julia 1.12 and later for an array of constant length whose elements have two or more integers in a
    row, as in `v = [(p[i], i, i) for i in 1:6]; copy(v)` (`aligned_shadow_parts`).
  - Reverse with several shadows no longer ends Julia 1.12 and later while it compiles `reduce` over a vector of structs with
    numbers (`replaced_batch_shadows`).
  - In C and C++, a loop can read one buffer, write another and then swap them. The gradient was wrong without a warning if the
    program keeps the addresses in variables, also if a function reads or writes the buffers. The same happened with `restrict`
    arguments of a function that Clang inlines into a loop, as in `step(u + (t + 1) % 2 * n, u + t % 2 * n)`. Reverse now keeps
    the values that a later round overwrites. No Julia program with this fault is known (`swapped_loop_buffers`). If Enzyme warns
    with "Mismatched activity" for such a loop, as it can for buffers from `malloc` with `-O2`, the gradient is still wrong. It is
    right with `enzyme_runtime_activity`.
  - In C and C++, Reverse could read such a buffer after the program's own `free`. It now frees the buffer after the reverse
    pass. If a program has the addresses of its buffers in memory and a function gets them from there, this can keep all
    buffers of a loop without need: 16 kB for each round with two buffers of 8 kB (`freed_loop_buffers`).
  - In C and C++, a buffer of pointers that the reverse pass fills again in a loop got all pointers in one element of its shadow
    (`refilled_loop_buffers`).
  - In C and C++, a value can hold numbers of several types, such as a struct of a `float` and a `double`, or a number at an
    unusual place, as in a packed struct. Where a program uses such a value twice, the sum of the derivatives was wrong without
    a warning, or the compiler stopped with an assertion. Each number now gets its own sum. If the compiler has moved a part of
    a number elsewhere and uses it twice, Enzyme stops with "Cannot add to a part of a number". If it does not know what some
    bytes hold, it warns with "Cannot deduce type of the bytes from" or "Cannot deduce type of a part of" and says what it
    assumes (`values_with_number_types`).
  - In C and C++, a function that is called through a pointer or a virtual method can return an address beside a number, as
    `std::span` and `std::string_view` do. Enzyme stopped with "Cannot deduce type of insertvalue" (`returned_views`).
  - With several shadows, a loop keeps the shadow of a pointer once for each round of the outer loop. It kept it for each round
    of the inner loop, which only needed more memory.
- On Julia 1.12, the second derivative of a call such as `ccall((:cos, library()), Float64, (Float64,), x)` works again if `library()`
  computes the name, and evaluates `library()` only once together with the first derivative. The repair of vectors of structs had
  broken this: it stopped with an `IllegalTypeAnalysisException`.
- Reverse now raises `EnzymeRuntimeActivityError` when `copyto!(w, v)` copies references to differentiated arrays or mutable
  objects into `Const(w)` and the function reads their numbers through `w`. It silently gave a zero gradient. Pass
  `Duplicated(w, dw)` for that work array. Check for `const_copied_references` with `Enzyme.has_dogfood_repair`.
- Reverse no longer refuses a `Const` object because a function copies a struct without a derivative into it or out of it, such
  as a handle of a C library with a number, or a few integers. It stopped with the error "Constant data is used as temporary
  storage for differentiated values". Enzyme now looks at the Julia type of the copied bytes. A struct with a number, with a
  reference to one, or with a pointer that may lead to one (`Ptr{Float64}`, `Ptr{Cvoid}`, `CuPtr`) still counts, as before.
  Together with a rule that a `CuStream` holds no derivative, this makes `copyto!(dst, src)` between two CUDA arrays work again
  with `Const(src)` and CUDA 6.6. Check for `const_plain_copies` with `Enzyme.has_dogfood_repair`.
- Reverse could silently return a zero gradient when a function copied a struct containing a pointer
  to differentiated numbers into a `Const` object and read the numbers back through it. Reverse now raises
  `EnzymeRuntimeActivityError` for a direct read through the copy and when Julia 1.13 copies the pointer as an integer.
  Check for `const_copied_addresses` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse silently lost part or all of a gradient when a called function wrote
  differentiated numbers through a pointer into a `Const` array and the caller read them back.
  Reverse now raises `EnzymeRuntimeActivityError` for both a single store and a bulk copy.
  Check for `const_pointer_writes` with `Enzyme.has_dogfood_repair`.
- Reverse no longer gives a wrong gradient without an error if one array is passed as both `Duplicated` and `Const`, the function
  stores into it, and another function that is not inlined then reads those elements through the `Const` argument, as in
  `f(x, z, b) = (z .= 2 .* x; dot_called(b, z))` with `z === b` and `@noinline dot_called(b, z) = …`. It now raises
  `EnzymeRuntimeActivityError`, as it did before if the reads were inlined. Enzyme had run the whole call in the reverse pass,
  after it had checked what was stored and read. The same holds if that function reads the elements with `unsafe_load`. Arrays
  that share no memory gave the right gradient and still do. Check for
  `overwritten_called_reads` with `Enzyme.has_dogfood_repair`.
- Checking for an overwritten array on each derivative call is faster if a small mutable object such as a `Ref` holds the array
  and the function has more than four other arrays to compare it with. Enzyme had searched the object in a general way then. It
  now compares the array that the object holds at that time directly with any number of others. Check for
  `inline_array_fields_beside_many` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now run a package's own method for a dotted expression such as `f.(u)`. A package can add one to hand
  the whole array to a library, for example
  `Base.copyto!(y::Vector{Float64}, bc::Broadcasted{DefaultArrayStyle{1}, <:Any, typeof(f)})`. Enzyme computed such an
  expression with a loop of its own and never asked which method Julia runs. So the value and the derivatives were those of
  `f` for each number, without an error. This holds for methods of `copyto!`, `copy`, `similar`, `instantiate` and
  `materialize` for a `Broadcasted`, also if they are added after a first derivative, and for a rule for one of these calls.
  Enzyme needs a rule if such a method calls C code that it cannot differentiate, and then gives an error without one.
  Three other expressions now give what Julia gives: `f.(x)` for an `x` whose indices do not start at one, such as an
  OffsetArray, had wrong values and read and wrote outside its arrays, and storing into the result of `identity.(x)` failed for
  a range or a `Symmetric` matrix. Check for `broadcast_copy_methods` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse differentiate structs that hold a `Float16` right beside a `Float32`, such as
  `struct S; h::Float16; f::Float32; v::Vector{Float64}; end`. If a function copied such a struct, as in `v[1] = v[2]`, a swap or
  a filter, or chose one of two, as in `c ? a : b` or `reduce`, Enzyme could end the Julia process while it compiled, with the
  failed assertion `ty == ty2`. LLVM copies both numbers as one integer, and libEnzyme can give an integer only one number type.
  Enzyme now cuts the integer into its numbers before.
  Some programs with such structs still stop with an error: `push!` into an empty vector if the struct has more numbers beside
  these two, `sort!` and `filter!` on Julia 1.11 and later, `filter` and `reduce` for some structs on Julia 1.13, `@atomicswap`,
  and on Julia 1.10 others too, such as a swap of two elements or a loop that looks for the greatest one. A loop on Julia 1.10
  that also carries a `Bool` of the struct can still end the process. Check for `packed_floats` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse now gives the right gradient if a function reads a vector and then moves it to new storage with a
  call that Julia only finds when the program runs, such as `push!(r[], x)` for `r = Ref{Any}(v)`. The derivatives of what the
  function had read before got lost without an error, and Enzyme wrote to freed memory. That happened in split mode, and in
  plain Reverse if another function called the one with that call. This needs the libEnzyme build that this version declares.
  Check for `array_grow_dynamic_shadow_address` with `Enzyme.has_dogfood_repair`.
- On Julia 1.11 and later, Reverse no longer changes derivatives of another array when it makes a shadow longer. That happened
  without an error if a function makes a vector longer and moves it to new memory while its shadow shares memory with another
  shadow, such as that of `m` for `w = vec(m); pop!(w)` and then `pushfirst!(w, x)` in the function. The longer shadow now
  stays in its memory only if it has room there and was at the same place after the forward pass, as for `push!(w, x)` with
  room, or if it has only zeros behind its end. Otherwise it gets new memory. So it never shares memory with another shadow
  where the arrays do not.
  - If a function moves such a vector inside its memory, as `popfirst!` does, and `pushfirst!` if there is room in front of the
    vector, the two shadows can share other elements than the arrays after the call, or none. A second call with the same
    shadows can then give a wrong gradient without an error. For vectors of numbers, and of structs with only numbers, that is
    as before. For elements that also hold references it is new, because their shadow now has the elements of the input at
    their old positions again after the call. Before a second call, make new shadows that share memory as the arrays do.
    `make_zero` does not do that.
  Check for `grown_shadow_memory` with `Enzyme.has_dogfood_repair`.
- Reverse now gives the right gradient if a function changes the length of a vector whose elements hold numbers beside
  references, such as `Vector{P}` for `struct P; w::Float64; v::Vector{Float64}; end`. The derivatives of the numbers got
  lost or ended up in another element, often without an error. The numbers must be `Float16`, `Float32` or `Float64`, also
  in a tuple or a struct inside the element. After the call, the shadow has the elements of the input at their old
  positions. If the vector has become longer, elements with zeros follow. As before, `v[i] = v[j]` also puts the array of
  that element into the shadow.
  - So the shadow fits the vector as it was before the call. You can set the shadow to zero and call Reverse again with a new
    vector like the first one. Do not go on with the vector that the function has changed: if the function has moved elements,
    as `popfirst!`, `deleteat!`, `insert!` and `pushfirst!` do, the arrays in the shadow then belong to other elements, and
    the second gradient is wrong without an error. That is new: the arrays in the shadow used to move with the elements. Make a
    new shadow for the changed vector, such as `make_zero(v)`.
  - On Julia 1.11 and later, this holds for `push!`, `append!`, `pop!`, `popfirst!`, `pushfirst!`, `insert!`,
    `deleteat!`, `resize!` and `sizehint!`.
  - On Julia 1.10, it holds for `push!`, `append!`, `pop!` and `resize!`. The other functions still stop with an
    `EnzymeNoDerivativeError`, and the shadow does not get longer. If the shadow holds derivatives before the call, they
    can get lost or end up in other elements, without an error.
  - Elements that also hold a `BigFloat`, a `BFloat16` or a number in a small union, such as `Union{Float64, Missing}`,
    are not covered. Their derivatives can still be wrong without an error. Neither are elements that hold a vector of
    their own type.
  - The gradient can still be wrong without an error if another array shares the memory of the vector, and `push!`, `insert!`
    or a similar function moves only one of the vector and its shadow to new memory. That happens if only one of them has
    reserved memory.

  This needs the libEnzyme build that this version declares.
  Check for `number_and_reference_records` with `Enzyme.has_dogfood_repair`.
- On Julia 1.11 and later, derivatives no longer end up in the wrong elements when a vector of structs and its shadow start
  at different places in their memory. That is so after `popfirst!(v)` and `dv = make_zero(v)`. It happened without an error if
  a loop read a number and an array from each element, as in `s += x.w * x.v[1]` for
  `struct P; w::Float64; v::Vector{Float64}; end`. Reverse wrote some derivatives in front of or behind the shadow, and Forward
  read tangents from there. These cases can still give a wrong derivative without an error if the starts differ:
  - The function asks for the start of the vector itself, with `Base.memoryrefoffset(v.ref)`.
  - The elements are small unions, such as `Union{Float64, Missing}`. Enzyme can then also write outside the shadow.
  - `push!` or a similar function moves the shadow to new memory, but not the vector, as that has reserved some.
  - The function moves the start itself, with `setfield!(v, :ref, …)`, after a loop with `eachindex(v)`. That is so for equal
    starts, too.

  Check for `vector_shadow_starts` with `Enzyme.has_dogfood_repair`.
- On Julia 1.11 and later, Reverse now gives the right gradient if a function removes or inserts elements of a vector
  while another array shares its memory, such as `m = reshape(w, 2, :)` and then `popfirst!(w)`. The derivative of
  `m[1]` ended up in another element of `w`, without an error. The repair is for vectors of floating-point numbers, of
  complex numbers, and of tuples and structs that hold only floating-point numbers. These cases can still give a wrong
  gradient without an error:
  - The shadow of `w` is not zero at that point, for example because it has the gradient of an earlier call.
  - The vector holds structs with an integer.
  - `push!` or a similar function moves only one of `w` and its shadow to new memory. That happens if `w` has reserved
    memory, as after an earlier `push!`, and its shadow is `zeros(length(w))` or `make_zero(w)`, which have none.
  - The vector grows over elements of the other array whose derivatives were not zero before the call.
  - The memory in front of the shadow's first element is not zero, and the function inserts elements there. That happens
    after `popfirst!` on both `w` and its shadow if the derivatives were not zero, and after `pushfirst!` on both, because
    Julia does not set the new memory in front.

  This needs the libEnzyme build that this version declares.
  Check for `shared_memory_resize` with `Enzyme.has_dogfood_repair`.
- Reverse now gives right derivatives when an array of plain structs is copied whose numbers follow an
  integer or have several types, for example `struct S; n::Int; x::Float64; end`. With `w = v[1:end]`, `vcat`,
  `copyto!` or a copy inside one array, the derivative of `x` was lost without an error. For a `Float32` before a
  `Float64` it was a wrong number, also with `copy`. Such arrays are now copied field by field in Reverse; arrays
  with one type of number are copied as before. On Julia 1.11 and later, `filter!`, `insert!` and `deleteat!` now also give
  right derivatives if the number stands beside a `Char`, an enum or a raw pointer. `filter!` gave them to other elements
  without an error, and the others could stop with an `EnzymeNoTypeError`. For structs with two fields of 32 bits or less
  side by side, `insert!` and `filter!` can still stop with an error.
  `sort` and `sort!` now also give right derivatives for structs with several numbers before another field, such as
  `{Float64, Float64, Int8}`. On Julia 1.10, all numbers but the first lost their derivatives without an error if that field
  was a `Bool` or an `Int8`, and Reverse stopped with an `EnzymeNoTypeError` if it was a larger integer. On Julia 1.12, Reverse
  stopped with this error for all of them.
  - These copies still have the fault for such structs: a direct call of `memmove` or `memcpy`, and `unsafe_copyto!` if
    Julia does not know the type of the count or of the pointers when it compiles.
  - A second derivative with Forward over Reverse can still be 0 without an error if the function calls
    `autodiff_deferred` itself. `Enzyme.hvp` is right.
  - Elements with a raw pointer (`Ptr`) that come from constant memory now need runtime activity: on Julia 1.10, and on
    later versions with `unsafe_copyto!(p, q, n)` for pointers `p` and `q`.
  - Elements with a primitive type of an odd size, such as 24 bits, before a number now stop with an error.

  Check for `mixed_number_copies` with `Enzyme.has_dogfood_repair`.

- On Julia 1.10, Reverse now gives the right derivative of a number in a small struct if a `Bool`, an `Int8` or a `UInt8`
  comes before it, such as `struct W; flag::Bool; x::Float64; end`. If a call at run time made the struct, because Julia did
  not know the type of a field, a function that returned the struct or stored it in another one lost the derivative of `x`
  without an error. Newer Julia versions were right.
  Check for `whole_struct_copies` with `Enzyme.has_dogfood_repair`.
  A vector literal of such structs with a `Float32`, such as `[f(x), f(2x)]`, still stops with an
  `EnzymeNoShadowError` in Reverse if Julia runs with bounds checks on, as before.
- Reverse and Forward work through a function that returns either a view or a new vector, as
  `axes(x, 1) == Base.OneTo(n) ? x : ones(n) .* x` does, when Julia inlines it and the caller reads
  two such results. The compiled code keeps the view and the vector in one variable and repeats the
  test to choose a method for each. Enzyme gave both the same layout and raised
  `IllegalTypeAnalysisException`. It now follows the repeated test back to the object it chose,
  for any two objects whose types are known and differ. Check for `mixed_object_merges` with
  `Enzyme.has_dogfood_repair`.

- CPU `autodiff_deferred` in Reverse and Forward could silently return an old
  derivative after a callee changed or a `ccall` library constant was redefined.
  This happened when the first call used an older Julia world after the change.
  Each call now uses the definitions visible in its world. Check for
  `Enzyme.has_dogfood_repair(:deferred_inference_worlds)`.

- Differentiating a `ccall` that names a library such as `Mod.lib` no longer makes
  Julia 1.12 warn about reading the binding before its definition. Enzyme resolves
  the name in the world of the code being differentiated. Check with
  `Enzyme.has_dogfood_repair(:ccall_world_age)`.

- On Julia 1.10, reading `weights[i]` from a tuple could make Enzyme lose track
  of a `Const` array in another field of the tuple. Storing that array alongside
  an active array then raised `EnzymeRuntimeActivityError`. Reverse and Forward
  now recognize the constant field even when `i` is known only at run time.
  Check for `Enzyme.has_dogfood_repair(:const_slot_indexed_reads)`.

- A combined Reverse gradient that reads arrays inside a `Const` list of structs, such as
  `fits::Vector{Fit}` with arrays in each `Fit`, no longer walks all the storage it reads before
  every call. The check that the arguments share no memory then took longer than the derivative of
  a small function. It now follows such a list directly, even if it is empty, and compares the
  arrays in it as it does arrays in plain fields. So it does for arrays behind a mutable `Const`
  object, arrays of arrays, and a tuple of arrays read at an index known only when it runs, if the
  types of all fields beside that tuple are known. The walk still decides past 64 arrays and objects,
  and where a type does not tell what is stored, such as `Vector{Any}` or `Ref{Any}`. Values and
  gradients do not change. Check for `followed_const_reads` with `Enzyme.has_dogfood_repair`.

- Forward over Reverse works again through calls that Reverse resolves at run time,
  including a computed library name in a Julia 1.12 `ccall`. The `refilled_vector_seeds`
  change had caused `IllegalTypeAnalysisException` during compilation. Check for
  `Enzyme.has_dogfood_repair(:nested_growth_state)`. Two older limitations remain.
  Splatting a vector into a dynamic call on Julia 1.12 and 1.13 and differentiating
  `cumsum(A; dims = 2)` for a matrix on Julia 1.13 can raise `EnzymeRuntimeActivityError`.

- Reverse could silently lose gradient terms when a function wrote through a `Duplicated`
  array and then read the same bytes with `unsafe_load` through a `Const` pointer. For
  floating-point loads and array stores that Enzyme can see, this now raises
  `EnzymeRuntimeActivityError` with or without runtime activity. The pointer can be a
  separate argument or come from a list. Give it the corresponding pointer into the
  array's shadow to get the full gradient. A pointer into separate constant data can
  stay `Const`. Check with `Enzyme.has_dogfood_repair(:raw_pointer_reads)`.

- A Reverse gradient no longer searches everything that an object holds for overwritten arrays
  when the function puts the object in an array or a list. It follows only the references that
  the function loads. This matters for an object that keeps much else beside its arrays, such as
  a compiled model with the expressions it was made from. In a small example with 1,000 such
  expressions, a gradient takes 9,000 instructions instead of 8 million. In one compiled
  model it takes half as many as before. Nothing changes for a function that calls code Enzyme
  cannot see, such as most C functions, starts a task or a threaded loop, or gives an object to a
  custom rule, as that code may load any reference. A raw pointer may lead to any array.
  The search stays conservative unless the check above covers its reads and the writes.
  Check with `Enzyme.has_dogfood_repair(:typed_object_walks)`.

- On Julia 1.12 and 1.13, Reverse can now differentiate sums of floating-point
  values stored in a `Vector{Any}`. When Julia could not infer the type
  of a value, `Base.reduce_first(Base.add_sum, value)` could raise
  `IllegalTypeAnalysisException` during differentiation.
  Check for `Enzyme.has_dogfood_repair(:runtime_box_layouts)`.

- A package that adds a method to `Base.sizeof` for one of its types no longer makes Julia discard
  a large part of Enzyme's compiled code. The first derivative after loading such a package had to compile
  that code again. Derivatives were right.

- A loop that reads a `Ref` or a field of a mutable struct and changes it later in the same round now gives
  the right value and derivative, for example `r = Ref(x); for i in 1:n; s += r[]; grow!(r, x); end` with a
  function `grow!` that is not inlined. From the second round on, Enzyme used the value from before the
  loop. Forward gave a wrong derivative without an error. So did Reverse where the derivative depends on
  that variable, such as a counter `c` in `s += x^c[]`. The value that `ReverseWithPrimal` and
  `ForwardWithPrimal` return could be wrong too. On Julia 1.10 this also happened to a tuple that a loop in
  a `try` replaces. C and C++ code can have the same fault. This needs the libEnzyme build that this version
  declares. Check for `loop_variable_changes` with `Enzyme.has_dogfood_repair`.
- A branch entered by `a == 1` now has the slope of the side that is taken, as it is written,
  in Forward and Reverse. `a == 1 ? 2 * sin(a) : sin(a) + sin(a)` had the slope 0 at 1 without
  an error, where it is `2 * cos(1)`. LLVM and Julia read the constant in place of `a` behind
  such a test, and its derivative was lost, in whole or in part. The same held for `!=`,
  `isone`, `===`, `1 <= a <= 1` and every other number than 0; for 0 only `===` was affected.
  Check with `Enzyme.has_dogfood_repair(:equality_branch_slopes)`.

- Reverse no longer returns `NaN` in place of 0 for a function such as
  `-1 <= x <= 1 ? (y = x * x; y * y) : zero(x)` at an `x` above the range for which the side that is
  not taken overflows, such as `Inf`. The repair `equality_branch_slopes` had caused this, for a range
  with an integer as its upper end. Only versions of `dogfood` from 29 December 2026 are affected.

- Reverse can differentiate a function that uses an array in a `try` and later copies a number from
  one array into another, as in `u[k] = get(v, i, x)`. It raised `EnzymeNoTypeError`, because an array
  that Julia reads back from a stack slot after a `try` lost the type of its elements. Check for
  `array_types_after_try` with `Enzyme.has_dogfood_repair`.
- Reverse no longer raises `EnzymeInternalError` with "Illegal cached pointer" on Julia 1.13 where a
  short `if` picks one of two mutable objects after a `try`. Check for `object_selects` with
  `Enzyme.has_dogfood_repair`.
- Enzyme no longer crashes Julia with a segmentation fault while it compiles the derivative of a function
  in which a loop replaces a small object or array in one branch of an `if`, as in
  `k = Box([2x, 2x])`, and the function reads it after the loop. On Julia 1.12, it also crashed
  for a `catch` in a loop that assigns a new array to a variable. Reverse is also right when a loop
  chooses between a constant array and one from the round before: the gradient was wrong without an
  error, or Julia crashed. Check for `loop_merge_tails` with
  `Enzyme.has_dogfood_repair`.
- Reverse and `gradient` give the right derivatives for structs whose fields hold numbers but have
  no concrete type, as in `struct P; a; b; end` or `a::Real`. All such fields got the sum of their
  derivatives, without an error, and the next call could start with old values. `make_zero`,
  `make_zero!` and `remake_zero!` gave them one shared zero. The same holds for `Ref{Any}`, `Vector{Any}`,
  `Dict{Symbol, Any}` and variables that a closure changes, and for two immutable structs with equal
  contents. If a function reads such a field and a loop stores into it later, or if it copies an
  immutable struct of that kind with `deepcopy`, the derivative of the read is no longer lost. It
  still is if the function reads such a field of a mutable struct and also copies the struct with
  `deepcopy`. With runtime activity, `deepcopy` of a struct of numbers that are all zero no longer
  loses the derivative. Check for `untyped_field_zeros` with `Enzyme.has_dogfood_repair`.
- Reverse no longer loses the derivative of a number that is copied between arrays with missing
  values, as in `u[i] = v[i]` for elements of `Union{Missing, Float64}` or `Union{Nothing, Float64}`.
  There was no error. Not repaired: copies between arrays of `Union{Int, Float64}` and other unions of
  several types with data, copies of elements wider than 8 bytes, such as `ComplexF64`, on Julia 1.13,
  copies from an array that is chosen at run time, and functions that also sort such numbers. On
  Julia 1.11 and later, Forward gave wrong derivatives without an error for `copy(v)` of constant
  data with missing values, and for `copyto!` between such arrays that does not start at the first
  element. Both are right now. Check for `union_element_copies` with
  `Enzyme.has_dogfood_repair`.
- A C or C++ function that returns a number beside a pointer, such as
  `struct { double v; double *next; }`, keeps the derivative of the number if it is not inlined and
  its caller uses both. Since libEnzyme `26c3539c` this stopped with "No derivative available for the
  number in the result of a call whose pointer is used, too", and before that the derivative was lost
  without an error. The same holds for such a function in LLVM code that Julia calls with `llvmcall`.
  It still stops with the error if the function ends in a call that has to be a tail call.
  A recursive function that takes a number beside a pointer in one argument no longer gets about a
  hundred derivatives, or a compilation that does not end if one recursive call uses the result of
  another. Check with `Enzyme.has_dogfood_repair(:returned_number_and_pointer)`.
  Reverse over Reverse met the same error in calls that are not inlined. It works again for most of
  them, but still stops with an error where the values kept for the reverse pass include a number
  themselves, as with bounds checks forced on in Julia 1.12.

- Reverse and Forward now give an infinite slope of `log1p` the right sign. The derivative
  of `-log1p(x)` at `x = -1`, and of `log1p(-x)` at `x = 1`, was `Inf` instead of `-Inf`.
  Enzyme let LLVM ignore the sign of a zero in derivatives, also where the derivative
  divides by that zero. In C and C++, `-atanh(x)` at `x = 1` had the same fault. The repair
  is in libEnzyme. Check for `signed_zero_divisors` with `Enzyme.has_dogfood_repair`.

- On Julia 1.13, Reverse can now differentiate `copyto!(dest, 1, view(m, inds), 1, n)` when
  `inds` is a matrix of indices. It stopped with an `EnzymeInternalError` while it compiled
  the derivative. `copyto!` first copies the view if it may overlap `dest`, and LLVM read the
  arrays of the view and of its copy through one address that Enzyme could not move.
  Check with `Enzyme.has_dogfood_repair(:merged_reference_slots)`.

- Reverse through a matrix literal of complex numbers, such as `[z 1.0im; 2.0 w]`, now gives
  its gradient. It was zero, without an error. Matrix literals also work in a batch
  (`BatchDuplicated`), where they stopped with `ReverseRuleReturnError`. Floating-point
  constants in a matrix of `Any` or `Real`, such as `Any[1.0 2.0; 3.0 4.0]`, no longer crash
  Julia. A literal that stores numbers whose derivative the rule does not know now raises an
  error.
  Check for `Enzyme.has_dogfood_repair(:matrix_literal_derivatives)`.

- Reverse no longer stops with "type Const has no field dval" (on Julia 1.12
  "FieldError: type Const has no field `dval`") in a function that builds a matrix
  literal of integers, such as the index matrix in `x[[2 1; 1 2]]`.
  Check for `Enzyme.has_dogfood_repair(:integer_matrix_literals)`.

- Reverse and Forward now raise `EnzymeRuntimeActivityError` when a function writes numbers that depend on a
  differentiated argument through an error that it caught, for example
  `try b[5] catch e; e.a[1] = x[1] end`, and then reads `b[1]`. The error holds the array, but Enzyme has no
  derivative for what is read from an error, so it was lost without an error, also with runtime activity.
  Write through the variable that holds the array instead. The check runs where the number is written, or
  where a function is called that may write it, and only raises if the error really leads to that array: a copy
  of the array, a new array made from it and any other array stay right. It also follows the array into views,
  closures, keyword arguments and methods that are only known when the program runs.
  It also raises if the error holds an array that has a derivative and the program gets that array back from a
  method, or a closure that writes into it: use the variable there, too. A correct program raises as well if it writes
  such a number through the error and never reads it, calls a function that could write such a number there but does
  not, or hands a function that is not inlined a tuple of a copy and of an array that the error holds.
  Not covered: a `catch` that writes there and then calls `rethrow()`, if another `catch` goes on; a function that
  writes there, or into any other array, and then stops with an error that the program also catches; a task that the
  `catch` starts and that writes there; `f(args...)` if `f` or the arguments come from the error; `unsafe_wrap` around
  the array on Julia 1.10; and numbers that depend on an argument and are read from the error, as in
  `catch e; e.val end` or from an array that it holds. With runtime activity, also errors kept in a list, a view or
  closure with the array that is kept in a `Ref` until after the `catch` block, and `reshape` or `vec` of the array
  from Julia 1.11 on. On Julia 1.10 without runtime activity, also an array from the error that a function returns, or
  that is kept in a list, a `Ref` or a field of a mutable struct, if the program writes there after the `catch` block.
  The derivative can still be lost without an error there.
  Check with `Enzyme.has_dogfood_repair(:caught_error_storage)`.

- On Julia 1.11 and later, Reverse no longer loses derivatives after `sizehint!` with a keyword, as in
  `sizehint!(v, n; first = true)`, on a vector of complex numbers, or of tuples or structs with numbers. They got lost without
  an error if the call made the memory smaller, or if the shadow held derivatives before the call and the function then removed
  one element and added another. Check for `record_size_hints` with `Enzyme.has_dogfood_repair`.
- The derivatives of LogExpFunctions' `xlog1py(x, y)` and `xexpy(x, y)` by `x` are now right
  at `x = 0`, in Forward and Reverse. They were 0 without an error, where they are `log1p(y)`
  and `exp(y)`. The slope of a `Beta(a, b)` log density by `b` was therefore wrong at `b = 1`.
  `xlogy` had the same error unless both arguments were `Float64`. The derivative of `xlogx`
  at 0 is now `-Inf`, as for `xlogy(x, 0.0)` by `x`, and no longer 0. A broadcast of `xexpy`
  over 1,000 numbers takes about 1.5 times as long to differentiate as before.
  Check with `Enzyme.has_dogfood_repair(:product_limit_slopes)`.

- Loading Enzyme now warns when its native library is not the build this source declares in
  `deps/dogfood_libenzyme.toml`, for example when a project pins a commit of this line and
  keeps the stock `Enzyme_jll`. Repairs in the library can then be missing, and a gradient be
  wrong without an error: on Julia 1.10, split Reverse through a `push!` that moves a vector
  can lose gradients of the elements it held before. The warning names the declared build, the
  library that loaded and the preferences that select it. `Enzyme.dogfood_libenzyme()` returns
  the same facts. Check with `Enzyme.has_dogfood_repair(:library_mismatch_warning)`.

- On Julia 1.10, a second Reverse call could write past the end of the
  gradient buffer after a vector of complex numbers or homogeneous tuples
  of floats grew at the end. Reverse now preserves the input gradients and
  extends the buffer with zeros up to the final vector length.
  Check for `Enzyme.has_dogfood_repair(:reusable_record_shadows)`.

- Forward and Reverse can now differentiate `popfirst!` and `deleteat!` on
  vectors of inline records that hold a number and an array. Julia 1.12
  and 1.13 could report `IllegalTypeAnalysisException` when clearing the
  record. With `--check-bounds=yes`, `insert!` could fail the same way.
  Check for `Enzyme.has_dogfood_repair(:inline_record_clears)`.
- Forward and Reverse can differentiate arithmetic on values that may each be a `Float32` or a
  `Float64`, such as `f(x[1]) + f(x[2])` with `f(a) = a > 0.5 ? Float32(a) : a * a`, a running
  total of such values, and `sum` or `maximum` of a `Vector{Union{Float32, Float64}}`. They raised
  `IllegalTypeAnalysisException`. On Julia 1.12 and 1.13 they can also differentiate a loop with
  a declared local that is a `Float64` or a `Float32`, such as
  `y::Float64 = active[i] ? exp(x[i]) : 1.5f0`, which raised `EnzymeNoTypeError`. A loop that
  copies the elements of such an array to another keeps their derivative in Reverse, which could
  be lost without an error. Not covered are `copy` and `copyto!` of the whole array, copying an
  element to a field of a struct that may hold either type, and values that may be a float or an
  integer. Check with
  `Enzyme.has_dogfood_repair(:mixed_float_payloads)`.

- After a floating-point work vector grows, Reverse leaves its gradient
  buffer large enough for another call. On Julia 1.10, reusing the pair
  could write past the end of the buffer and crash Julia. The gradients
  of the original entries come first, followed by zeros.
  Check for `Enzyme.has_dogfood_repair(:reusable_vector_shadows)`.

- Reverse uses the incoming weights of a floating-point output vector
  when the function empties and refills it. On Julia 1.10 these weights
  could be lost. On Julia 1.12 and 1.13 unused capacity could contribute
  spurious weights. Check `Enzyme.has_dogfood_repair(:refilled_vector_seeds)`.

- On Julia 1.11 and later, Reverse now restores the shadow of a floating-point
  vector when undoing growth or deletion at the end, front or middle.
  `append!`, `push!`, `resize!` followed by writes, `prepend!`, `pushfirst!` and
  `insert!` could silently lose gradients from earlier iterations. After
  `popfirst!`, the caller could get a gradient one element too short.
  Check for `Enzyme.has_dogfood_repair(:vector_growth_adjoints)`.

- On Julia 1.11 and later, Reverse now preserves earlier gradients as a
  vector of complex numbers, numeric tuples or inline numeric structs
  grows. Integer fields keep their input values when the gradient moves.
  Check `Enzyme.has_dogfood_repair(:numeric_record_growth)`.

- Reverse and Forward no longer raise `EnzymeRuntimeActivityError` ("Constant data is used as temporary
  storage") on Julia 1.11 and later for a correct program that keeps a `Const` array in the records of a
  list and only reads it, such as `w = [(t, a)]; push!(w, (2t, a)); w[2][1]`. The error came with the
  repair `const_in_lists`, if a function stored the records at an index only known when it runs. A list
  of more than 32 arrays could raise it as well. A write into the array through such a list still raises.
  Check with `Enzyme.has_dogfood_repair(:const_in_records)`.
- On Julia 1.10 a package that differentiated `Enzyme.pmap` during
  precompilation could fail to load in the next session. Loop bodies
  that grow a local vector now use saved derivatives that Julia can
  load in a fresh process. Check `Enzyme.has_dogfood_repair(:pmap_image_workers)`.
- On Julia 1.10, Reverse and Forward no longer raise `EnzymeRuntimeActivityError` for a function that
  compares two `Const` arrays of integers with `==`, `!=` or `cmp` when both are the same array, such as
  `f(x, a, b) = a == b ? sum(abs2, x[b]) : 0.0` with `Const(i)` for `a` and `b`. The arrays can also be
  fields of a `Const` struct. Julia compares them with the C function `memcmp`, and Enzyme took that call
  for a store. A function that does store differentiated values through one of the two names and reads them
  through the other still raises. Check for `compared_const_arrays` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse compiles a loop again in which a function calls another one that returns an array and a number,
  such as `(zeros(n), x[1])`, and uses only the number. It stopped with "Illegal replace ficticious phi" since the
  libEnzyme build of 28 December 2026. This needs the libEnzyme build that this version declares.
  Check for `zeroed_record_buffers` with `Enzyme.has_dogfood_repair`.
- Reverse no longer ends the Julia process while it compiles a loop such as `for (k, v) in d; r += k * v[1]; end`
  over a `Dict` whose values are arrays. The error was "undef value upon lcssa". It happened where a loop looks for
  an array with an inner loop and still needs the array in its next round, so other loops can be affected too, also
  in C and C++. C and C++ code of this kind could also get a wrong gradient without an error, if the inner loop runs
  a different number of times in each round and the array is used after the outer loop. No Julia program with a wrong
  gradient from this is known. This needs the libEnzyme build that this version declares.
  Check for `filled_slot_loops` with `Enzyme.has_dogfood_repair`.
- Reverse with several shadows (`BatchDuplicated`) gives the right gradient for a loop that moves an object from one
  field to another and still uses it in its next round, for example
  `for _ in 1:n; t = p.a; p.a = p.b; p.b = [3.0 * t[1]]; end`. The derivative went to the wrong object, without an
  error. With one shadow it was right. This needs the libEnzyme build that this version declares.
  Check for `batched_moved_objects` with `Enzyme.has_dogfood_repair`.
- Reverse through a loop could crash Julia 1.12, or return a wrong gradient without an error, when
  one pass makes an object and the next pass needs a number or an address read from it. An
  example is a loop that replaces a vector by a longer copy of `x[2:end]`, with bounds checks on
  (`--check-bounds=yes`, the default of `Pkg.test`): the reverse pass read the length of the
  previous pass from the array of the current one. C and C++ programs can be affected too,
  through local variables. The repair is in libEnzyme, which now keeps such a value from the forward
  pass. Check for `loop_carried_loads` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse no longer copies a `Const` array on every call because a function that is
  not inlined compares the array's address and returns the answer, as in
  `pointer(a) != pointer(b)` or `Base.mightalias(a, b)`. This happened where the array sits in one
  tuple with active data, for example with a function that takes its data and its work arrays as
  `contexts...`. A constant array of 1,000 numbers cost 8 kB per gradient. The gradient was right.
  Check for `constant_compared_addresses` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse on Julia 1.12 no longer lose part of a derivative, without an error, or crash when
  LLVM keeps a small array that a function creates on the stack, such as `[3x, 0.2]`, and the function
  reads one of several addresses after an `if` or in a loop: of that array, of another one on the stack,
  of an array on the heap, or of an argument. Check for `stack_array_address_merges` with `Enzyme.has_dogfood_repair`.
- A warm Reverse gradient no longer allocates in functions such as `copyto!(out, view(a, inds))` with
  a matrix of indices. Julia copies the view if it may overlap `out`, and since `view_aliasing` the
  derivative has that branch too. It allocated two objects for the copy on each call, 64 to 96 bytes,
  also where nothing overlapped. Enzyme now keeps the fields it reads from the copy instead, and does
  so for other structs that a call returns, unless a loop reads them or they hold a `Ptr` or a
  `MemoryRef`. An inner derivative of a nested one allocates as before, and so does a split derivative
  (`autodiff_thunk`). Gradients do not change. Check with
  `Enzyme.has_dogfood_repair(:returned_slot_reads)`.
- Reverse can differentiate matrix literals that mix numbers with dense array blocks,
  such as `[s .* A v; 0.0 0.0 1.0]` with constant `A` and `v`. Julia 1.10 could report
  an activity error and Julia 1.12 could fail type analysis. Check for `mixed_hvcat`
  with `Enzyme.has_dogfood_repair`.
- The first Reverse gradient of a large function with many branches spends much less time in
  LLVM's stack slot promotion. Enzyme's faster promotion of these slots, added earlier, did
  nothing once a derivative was inlined into its caller, as `autodiff` does, and it never
  covered the values that a call under a condition keeps for its reverse. It now covers both.
  For a function that updates 700 buffers under conditions, this step takes 0.6 s of CPU time
  where it took 47 s or more, and the first gradient takes 280 s where it took 314 s, with the
  same gradient. `Enzyme.Compiler.PrintSlotCounts[] = true` prints one line of counts for each
  such derivative, without names or values of the program. Check with
  `Enzyme.has_dogfood_repair(:inlined_slot_promotion)`.
- A `try` that changes a variable or an array and then throws, in a function that goes on with what was
  changed, now gets the right derivative. For `s = 0.3x; try; s += x; error(); catch; s += 2x; end; s`,
  Enzyme left out the `x` without an error. For a variable, the value and both modes were wrong; for an
  array or a mutable struct, only Reverse was. Reverse cannot undo the change if the exception comes from a call
  inside a loop of the `try`, from a function that has changed an array itself, or in some cases
  from code in or after a `GC.@preserve` block of the `try`. If the derivative
  depends on such a change, it now raises an `EnzymeCaughtExceptionError`. It also does so for some
  derivatives that would be right, because it can't always tell what a function changed; a mutable struct
  counts as a whole. Reverse also raises it if a task that the `try` starts or waits for fails, or if the `try` throws
  after waiting for one. Forward supports these too. A number that the `catch` reads from the exception itself still
  has no derivative, without an error (see the FAQ).
  For a few functions with a `GC.@preserve` block in a `try`, Reverse now raises an
  `EnzymeNoDerivativeError` ("cannot reverse gc preserve region with several ends"), also when nothing throws.
  Check for `caught_exceptions` with `Enzyme.has_dogfood_repair`.
- Reverse works for a `try` in a loop when the function also uses a struct or tuple of arrays and
  numbers, such as `for row in rows; s += d.scale * d.v[1]; try; check(row); catch; end; end`. It raised
  `EnzymeNoTypeError`, or `EnzymeInternalError` on Julia 1.12 for a `Const` struct. Julia keeps the
  struct in memory for the `catch`; on Julia 1.12 Enzyme found a copy of the array's address there
  that nothing uses, and on Julia 1.10 it read the array and the number as one value. Check for
  `unread_try_slots` with `Enzyme.has_dogfood_repair`.
- Reverse and Forward now raise `EnzymeRuntimeActivityError` when a function writes numbers that depend
  on a differentiated argument into a `Const` array through a list or a dictionary that holds it, for
  example `h = Any[a]; (h[1]::Vector{Float64})[1] = 2 * x[1]; a[1] * x[2]`. The derivative was lost
  without an error. This covers lists that are copied, reshaped, extended or changed, a
  `Dict{Symbol, Any}`, an `IdDict` that is filled with `d[key] = a`, and arrays that a function with a
  custom rule returns next to another one, as in `[zeros(2), a]`. Pass the array as
  `Duplicated(a, zero(a))`. A correct program can raise as well if it writes into another array of the
  same list or dictionary and Enzyme cannot tell the two apart: after `append!`, after an element was
  replaced or swapped, in a dictionary, or if a function that is not inlined stores or picks an element.
  An array that `IdDict(key => a)` holds can still lose its derivative without an error in Reverse on
  Julia 1.12. Check with `Enzyme.has_dogfood_repair(:const_in_lists)`.
- On Julia 1.10, adding a more specific method for a function called by
  differentiated code could silently give a wrong value and derivative in
  Reverse and Forward, even when the return type stayed the same. Check
  with `Enzyme.has_dogfood_repair(:callee_specializations)`.
- Reverse no longer raises `EnzymeRuntimeActivityError` for a correct program that fills a `Const`
  array with constants from an array that the function makes, such as `copyto!(a, [3.0, 4.0])` or
  `a .= [3.0, 4.0]` on Julia 1.10, and `copyto!(view(a, 1:2), [3.0, 4.0])`. Numbers that depend on a
  differentiated argument still raise, also where they get into that array later or through another
  function. This also holds with forced bounds checks (`--check-bounds=yes`, the default of `Pkg.test`)
  on Julia 1.12, and for two gradients at once. If the program catches the error of an index and writes
  through the array that the error names, Enzyme raises.
  Check with `Enzyme.has_dogfood_repair(:const_filled_with_constants)`.
- Reverse now raises `EnzymeRuntimeActivityError` when a function copies a single number that
  depends on a differentiated argument into a `Const` array and reads it there, for example
  with `copyto!(a, 2, x, 1, 1)`. It returned zeros without an error. Copies of two or more
  numbers already raised. Pass the array as `Duplicated`. Check with
  `Enzyme.has_dogfood_repair(:const_copied_elements)`.
- Reverse now gives the right gradient in three more cases where a function reads a `Const` array
  and later overwrites it with numbers that depend on the active input: through an array returned
  by a function that is only known when the program runs (such as `h.f(a)` with `f::Any`), through
  an element of a list such as `Any[a]`, and through `unsafe_wrap(Array, pointer(a), n)`. It was
  wrong without an error. Where the result of such a call is written to, Enzyme now keeps a copy
  of what it reads from the array, also if the call returns another array. Check for
  `const_overwritten_through_unknown` with `Enzyme.has_dogfood_repair`.
- Reverse can again differentiate a function that reads an array from a list in another list, such as
  `h = Any[Any[a]]; (h[1]::Vector{Any})[1]::Vector{Float64}`, on Julia 1.12 and later. It stopped with
  `EnzymeNoDerivativeError` ("cannot handle unknown binary operator") since the repair
  `view_index_copy`, which hid type checks from LLVM.
- Reverse can differentiate through a view such as `view(2 .* x, ones(Int, 3))`
  on Julia 1.12. When checking whether the arrays share storage, the compiler
  could use the floating-point data pointer to copy the integer indices.
  This caused an `IllegalTypeAnalysisException`. Check for `view_index_copy`
  with `Enzyme.has_dogfood_repair`.
- On Julia 1.13, Reverse gives the right gradient when a function makes an array and hands it to one
  function that both appends to it and reads it, such as `append_and_sum!([1.0, 0.0], k)`, if that
  function is not inlined and the result is used again, for example squared or in a loop. The
  gradient was zero without an error, or the reverse wrote past the end of the array's storage and
  Julia's garbage collector crashed later. Julia 1.10 and 1.12 were right before. On 1.12 the
  compiler cannot show that such a function keeps no reference to the array, so Enzyme already
  kept the array's derivatives for the reverse pass. The repair is in libEnzyme.
  Check for `grown_local_shadow` with `Enzyme.has_dogfood_repair`.
- In the C and C++ plugin, Forward now returns both the correct value and the derivative
  through a function pointer or virtual method. It could substitute the derivative for
  the value. Split Forward now reports an unsupported indirect call at compile time.
  Calls with `char`, `bool` and other integers narrower than 16 bits could also crash
  in both modes. Check for `forward_pointer_calls` and `small_integer_pointer_calls`.
- Reverse supports `enzyme_width` greater than one through function pointers and
  virtual methods. It passes a zero seed for an unused numerical result, including
  when the caller only compares the result. Check for `batched_pointer_calls` and
  `unused_pointer_results`.
- C and C++ derivatives can use one constant function table or class with virtual
  methods in different modes and widths. Reverse no longer stores derivatives of
  numbers into constant data beside function pointers. The plugin also handles
  tables encoded as relative offsets by LLVM from `-O1` on. If another file defines
  a constant function table whose derivatives are unavailable, the compiler reports
  an error, or warns when only some targets are unknown. Check for
  `function_tables_by_mode`, `constant_table_numbers`, `relative_tables` and
  `unknown_function_tables`.
- Forward could read what Reverse accumulated into the derivative of a global
  variable. The plugin separates the shadows of private globals by mode and width.
  For an externally visible variable `g`, `g_shadow` keeps the layout of width one.
  Wider derivatives have separate lanes. If the compiler sees both scalar modes
  share that buffer without a program-supplied shadow, it warns for width one alone
  and reports an error when the program also uses a wider derivative. Check for
  `global_shadows_by_mode`.
- On Julia 1.10, Reverse no longer crashes Julia when a vector or tuple holds a `Const` array
  beside a product that nothing reads, such as `w = [a, x * x']; g(w[1], x)` with a `Const`
  matrix `a`. The reverse of the call that makes the product got an undefined pointer in place
  of the shadow of `x`. The same happened in C and C++ code when a call returns a pointer that
  is stored and never read. This needs the libEnzyme build that this version declares. Check
  for `inactive_call_shadows` with `Enzyme.has_dogfood_repair`.
- Reverse no longer returns a wrong gradient, at times with `NaN`, for a loop that makes an object
  in each round and passes it to a function that is not inlined, such as
  `for i in eachindex(x); s += value(Node(2x[i], x)); end`. The reverse pass added to memory that
  it had not filled, so the result depended on what that memory held before. C and C++ code that
  allocates in a loop was affected, too. This needs the libEnzyme build that this version declares.
  Check for `unfilled_loop_shadows` with `Enzyme.has_dogfood_repair`.
- With the same libEnzyme build, more derivatives of C and C++ code are right. They were
  wrong before without a message:
  - A function that returns a number beside another value, such as `struct { double v; long n; }`,
    keeps the derivative of the number (`returned_number_beside_value`). Where the plugin cannot
    carry the derivative, it now stops with an error. That can also stop a program that was right
    before, if it returns a number and a pointer together and uses both, although the number does
    not depend on the input or does not matter.
  - So does a number in `struct { float v; int n; }`, which C returns as one integer
    (`returned_number_in_integer`).
  - A number that is passed beside another value in one argument, such as `{ double, ptr }` or the
    integer of a `struct { float v; int n; }`, keeps its derivative, too
    (`number_in_mixed_argument`). A call through a function pointer with such an argument stops
    with an error if the number may depend on the input, even where the function called does not
    use it.
  - A number keeps its derivative where a struct is put together from a vector that holds it beside
    zeros, such as `<2 x double>` with one element set, or where it follows a pointer and an integer,
    as in `struct { void *p; int n; float v; }` (`returned_number_beside_value`). A vector that holds
    an integer and the bits of a `float` no longer stops the compiler there.
  - A callback that returns a number which nothing uses no longer adds a leftover value to the
    gradient (`callback_result_adjoint`).
  - A call that is inactive and returns a struct through memory of its caller no longer crashes the
    compiler or the program (`inactive_call_shadows`). A call marked `enzyme_inactive_inst` read
    and wrote through undefined shadows; it now gets the real ones, so a number that it returns
    through memory carries its derivative, as in forward mode.
- The C/C++ plugin no longer stops with "Illegal replace ficticious phi" where only the shadow of
  a value that a function returns is used. Nor does it where a function fills its own memory with a
  masked store (from LLVM 16 on), or with a call marked `enzyme_inactive` that only writes to that
  memory (`write_only_local_memory`).
- The plugin now reconstructs floating-point copies made in parts, such as a
  `double` copied byte by byte, or diagnoses a recognized copy it cannot reconstruct.
  A function that only sees untyped bytes can still lose the derivative. Check for
  `number_parts`.
- Copying a whole struct could silently give a zero derivative for a number
  following an array, pointer or integer, including in a nested struct copied
  into another record. Check for `pointer_first_structs`.
- C and C++ programs that use libEnzyme as a compiler plugin can register a derivative that takes all shadows
  at once: put the text `"width_<n>"` behind the functions in the registration, where `<n>` is the value of
  `enzyme_width`. It takes the shadows of each argument as separate parameters and is called once. A
  derivative registered for one shadow is still called once per shadow, which is an error where it changes
  memory that the next call reads. Check for `rules_for_all_shadows` with `Enzyme.has_dogfood_repair`.
- Reverse in C and C++ on x86-64 can return derivatives as a small struct, such as `struct { float a, b; }`
  for two `float` arguments, or `struct { double a, b; }` for two derivatives of one `double`. The compiler
  stopped with "Cannot cast return type of gradient". Check for `returned_derivatives` with
  `Enzyme.has_dogfood_repair`.
- A derivative that a C or C++ program registers can take a parameter by reference that the function takes by
  value: `"byref_<n>"` in the registration says so of parameter `<n>` of the registered derivative. With LLVM
  16 or newer, the compiler stopped with an assertion. Check for `rule_parameters_by_reference` with
  `Enzyme.has_dogfood_repair`.
- Reverse in C and C++ reports a registered derivative that uses the shadow of a constant argument. Constant
  memory has no shadow, so the derivative gets the address of the argument itself. One that did not compare
  the two addresses changed the program's constant data, or took it for a derivative, and the result was
  silently wrong. This is now a compile error that names the argument and the check to add, `if (dw != w)`. It
  is a warning where the compiler cannot see what the derivative does, and an error at run time where the
  function is called through a pointer. Check for `registered_rule_constants` with `Enzyme.has_dogfood_repair`.
- Reverse in C and C++ warns about a registered derivative whose first (augmented) pass overwrites the
  floating-point shadow of an argument, for example to clear it. The shadow can already hold the derivative that
  the second pass needs, so the result was silently zero. Read the derivative in the second pass before clearing
  it there.
- Forward in C and C++ uses a registered derivative also where an argument is a literal `0` or null. It
  silently differentiated the function itself. Where an argument points to constant memory it still does that,
  and the compiler now warns. Check for `forward_rules_with_zero` with `Enzyme.has_dogfood_repair`.
- In C and C++, a derivative is right where the program calls a function through a pointer, or a virtual
  method, with a constant array or struct. Only the caller knows that it is constant. The called function took
  the constant numbers for derivatives, so that Forward was wrong, and Reverse added to them, which changed
  the program's constant data. Both gave no error. The same happened if such a function returned the address
  of the constant array or stored it for its caller, for example in an object. Functions that are called
  through a pointer now have a second derivative for this, and a comparison of the addresses at the start of
  the call chooses it. This takes about 30 instructions per call in Reverse and 13 in Forward. A constant
  table of functions gets a second table for it, so that the first call that Enzyme differentiates no longer
  decides for all others whether addresses are compared, which also made `enzyme_runtime_activity` unreliable.
  If a registered derivative cannot handle a constant argument there, the program stops with an error that
  names it. Check for `constant_pointer_arguments` with `Enzyme.has_dogfood_repair`.
- Reverse in C and C++ gives an integer argument of `__enzyme_autodiff` that is not marked constant the
  derivative zero. The compiler stopped with "Cannot deduce adding type". An integer of more than 64 bits can
  hold a floating-point number and still gives this error.
- `Enzyme.has_dogfood_repair(:kept_rule_shadows)` identifies the earlier native
  repair for a registered C or C++ rule that saves a shadow address for Reverse.
- `Enzyme.has_dogfood_repair(:returned_addresses)` now identifies the native repair for
  reads and writes through addresses returned by calls. A write through a returned object
  could abort Julia 1.10 while compiling Reverse with
  `Attributes 'readonly and writeonly' are incompatible!`. In C and C++ the gradient
  could silently be zero.
- On Julia 1.10, Reverse no longer crashes Julia while it compiles the derivative of `copyto!` or
  `unsafe_copyto!` between two arrays that a function receives as arguments, when their elements are
  structs that hold an array. The repair is in the native library, so install the declared libEnzyme
  build. Check with `Enzyme.has_dogfood_repair(:preserved_copy_arguments)`.
- Checking for an overwritten array on each derivative call is faster when a small
  mutable object such as a `Ref` holds the buffer and the other array is known.
  Enzyme can compare the current storage ranges directly. Check with
  `Enzyme.has_dogfood_repair(:inline_array_fields)`.
- On Julia 1.10, Enzyme now precompiles more of the code that infers a
  primal's return type. The first Reverse derivative of an array reduction
  previously compiled these inference routines during the call.
- When compiling a Reverse gradient with many arrays, Enzyme now indexes
  possible reads and writes once per batch. Looking up another array skips
  unrelated instructions and reuses the locations of simple pointer fields.
  Check with `Enzyme.has_dogfood_repair(:indexed_array_accesses)`.
- Reverse through `make_zero` now contributes zero to the gradient of an
  active input in every batch lane. On Julia 1.10, differentiating
  `x^2 + make_zero(x)` could raise a `MethodError` when the call survived
  constant folding. Check with `Enzyme.has_dogfood_repair(:make_zero_reverse)`.

- Forward and Reverse now preserve Julia's `Base.mightalias` check for overlapping
  views. Passing a pair of views to a function taking `args...` could silently
  change both the return value and the derivative on Julia 1.10.
  Check with `Enzyme.has_dogfood_repair(:view_aliasing)`.
- Record that the repair `kept_stack_slot_markers` also prevents a crash of registered
  Enzyme 0.13.234 (Enzyme_jll 0.0.321). There, a Reverse derivative of a Reverse
  derivative with runtime activity could end Julia with a segmentation fault while it
  compiled, even when the program never called it, because the kept code of the inner one
  carried libEnzyme's marks of moved stack slots. Seen on Julia 1.10.12, 1.12.7 and
  1.13.5, for functions that pass tuples to a function Julia does not inline. On Julia
  1.10.12, Enzyme 0.13.233 gives the right result. The new test `test/kept_stack_slots.jl`
  uses first derivatives only: it checks that the code Enzyme keeps of them has no such marks.
- A function whose rule declares with `EnzymeRules.has_readonly_rule` that it only reads its
  arguments can now get one array both as part of a `Const` and of a `Duplicated` argument. Reverse
  raised `EnzymeRuntimeActivityError` if the function called something that Enzyme cannot follow, as
  `solve` of DifferentialEquations does. It still raises without that declaration, or if the caller
  stores in that array, also where it gets the array back from the function. If only a call that
  Enzyme cannot follow returns the array, Enzyme misses that store, as it did before for functions
  with no other such call. Check for `readonly_rule_shared_arrays` with `Enzyme.has_dogfood_repair`.
- Reverse and Forward now raise `EnzymeRuntimeActivityError` in more programs that store
  differentiated values in a `Const` array and read them back. They returned a wrong derivative
  without a message when the store went through an array, tuple or object that the function makes,
  through a recursive call, through a custom rule that returns either the array or another one, or
  through a method that is only known when the program runs, such as a function from a `Ref{Any}` or
  `Base.invokelatest`. The error names the argument; pass it as `Duplicated`. Not seen yet: a call
  with splatted arguments whose method is only known when the program runs, and a store that only
  another such call reads. Check for `constant_lost_writes` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, the derivative of a function that calls a BLAS routine for which Enzyme uses a
  fallback, such as `asum`, could fail to compile with `TypeError: in <:, expected Type` or crash
  Julia. Enzyme took the address of a field of a global object for that of an object. It could also
  miss an array in such an object, and then lose part of a gradient without the error it raises for
  that. The same could happen in the derivative of a derivative that calls a custom rule. Check for
  `literal_field_addresses` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse through `pop!`, `resize!` or `empty!` on a vector whose elements are arrays or
  mutable objects cleared memory behind the vector, and a later garbage collection could stop Julia with a
  segmentation fault. `shortened_vectors`, the entry below, repaired only vectors that hold their elements
  directly, such as numbers. Check with `Enzyme.has_dogfood_repair(:shortened_reference_vectors)`.
- On Julia 1.10, Reverse could crash Julia after differentiating a function that makes a
  vector and then shortens it with `pop!` or `resize!`. The derivative wrote past the end of
  the vector, and a later garbage collection stopped with a segmentation fault or "GC error
  (probable corruption)". If the vector had grown first, as with `push!` before `pop!`, the
  gradient could be wrong without an error. Check with
  `Enzyme.has_dogfood_repair(:shortened_vectors)`.
- Reverse through a helper that repeatedly calls `push!` and then reads the
  vector now uses the current storage on each iteration. With one Julia thread
  and no interactive thread, the second push could raise `Vector has invalid
  state` on Julia 1.12. On Julia 1.13 the loop could exhaust memory.

- When checking for overwritten reads in many arrays, Enzyme now formats the
  stores and reads in a batch during compilation. The overlap checks and
  the instructions shown in each error stay the same. Metadata numbers in
  large batches now match LLVM's print of the function. Check with
  `Enzyme.has_dogfood_repair(:batched_overwrite_messages)`.
- On Julia 1.10, Reverse and Forward could silently return the old derivative
  after a method looked up only by a generator changed. Check for `generator_edges`
  with `Enzyme.has_dogfood_repair`.
- Reverse can now differentiate loops that use `===` to choose between reusing a
  buffer and allocating a new vector. Saving a derived pointer for the comparison
  could abort Julia 1.10 or raise an LLVM pointer type error on Julia 1.12.
  Check with `Enzyme.has_dogfood_repair(:tracked_object_comparisons)`.
- Forward through `LAPACK.trtrs!` now accepts calls that need only the tangent, including
  batches of directions. These could raise a `MethodError` on Julia 1.12 and later.
  The rule also stops copying the n×n matrix tangent. It allocates nothing for a vector
  on the right-hand side and uses one 16×16 buffer per active direction for a matrix.
  Check for `trtrs_forward` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now differentiate through a caught error whose message prints both
  a number and a type, such as `string(x[1], typeof(x))` for a `Vector{Float64}`. This
  could raise an assertion about `Core.TypeName` while compiling the derivative.
  Check with `Enzyme.has_dogfood_repair(:caught_message_types)`.
- On Julia 1.11 and later, Forward and Reverse now raise `EnzymeNoDerivativeError`
  when a function calls an opaque closure (`Base.Experimental.@opaque`) that Julia did
  not inline. The error names the closure's type. When the closure was an argument, such
  a derivative could crash Julia. Calls that Julia inlines still work, and Julia 1.10
  still differentiates opaque closures. Tested on Julia 1.12 and 1.13, not on 1.11. Check
  with `Enzyme.has_dogfood_repair(:opaque_closure_call_error)`.
- On Julia 1.10, Reverse and Forward could miss a match when comparing an argument
  with an object from an array using `===`. This gave wrong values and derivatives.
  In Reverse through a CUDA kernel launch it could raise “Deactivating wrong context”
  while computing the tape type. Check for `object_identity_search` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, the first derivative of a session now uses the native code that a package loaded
  after Enzyme holds for Enzyme's compiler, because it takes derivatives while it precompiles.
  Enzyme compiled those functions again in every session: in split mode always, and in the other
  modes since 0.13.234, which runs the compiler in the world in which Enzyme was loaded. The
  compiler now moves to the world of such a package as that package is loaded. Other packages
  still cannot discard its native code. Check for `later_image_compiler_code` with
  `Enzyme.has_dogfood_repair`.
- `make_zero` now preserves named tuple fields declared as `Type{T}`, such as
  `Type{Int}` or `Type{Vector}`, while zeroing differentiable fields alongside them.
  Check for `make_zero_namedtuple_types` with `Enzyme.has_dogfood_repair`.
- Reverse and Forward can again differentiate host code that copies arrays to and from
  the GPU, such as `sum(abs2, Array(cu(x)))`. Sharing bookkeeping such as a CUDA stream
  could raise `EnzymeRuntimeActivityError` even when the arrays held separate data.
  Check for `shared_array_metadata` with `Enzyme.has_dogfood_repair`.
- The first derivative can compile faster on the CPU when a check formats an error message.
  Enzyme can now call helpers through Julia when they never return or run only on paths that
  raise an error, such as `string` in `throw(ArgumentError("got $x"))`. Julia may compile the
  helpers the first time the check fails. Their names can appear in the backtrace, and
  `within_autodiff()` returns `false` in them, which can affect messages that depend on it.
  Code that may run inside a `try` in the differentiated function and GPU code compile as
  before. Check with `Enzyme.has_dogfood_repair(:error_only_callees)`.
- Reverse again removes a cache of numbers that nothing reads when libEnzyme reserves it from the
  derivative's tape arena. Since `tape_arena` such a cache stayed, with the stores that fill it, and
  a long one could take memory with `malloc`. `Enzyme.derivative_report` listed that as a native
  allocation. Check for `unread_arena_tapes` with `Enzyme.has_dogfood_repair`.
- On Julia 1.13 and later, Forward and Reverse now differentiate the real
  scaling factor in `lmul!(s, X)` and `rmul!(X, s)` at `s == 1` for floating-point
  arrays and their views. This fixes gradients of normalizations when the
  entries already sum to one. Check for `scalar_array_scaling` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.12 and 1.13, Reverse now works through `copy` of an array that the function has
  just computed, such as `sum(copy(2 .* q))`. It raised `EnzymeNoTypeError` ("Cannot deduce type of
  copy"), whatever the length. Check for `copied_fresh_arrays` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.12 and later, a custom rule can again take an immutable that holds a number beside its
  arrays or other references when a tuple or a broadcast keeps it next to an active array. A
  function with a rule and such fields, as in `dot(w, rule.(x))`, is one. A constant object reaches
  the rule as `Const`. If only the number is constant, as in `Scaled(x, 2.0)`, the rule gets a
  shadow whose number is zero. Both raised `CallingConventionMismatchError`. When the object was
  the function itself, a `BoundsError` inside Enzyme hid that message, and any other error about
  an argument of a rule. If the rule of such a function has no method for the annotation it gets,
  the `MethodError` now says so, where an `AssertionError` named the type of a tape. On Julia 1.10,
  a global constant with references raised `EnzymeRuntimeActivityError` in such a tuple, and also
  reaches the rule as `Const` now. Check for `split_rule_argument_activity` with
  `Enzyme.has_dogfood_repair`.
- Reverse through a triangular solve with a real matrix (`ldiv!`, `\` or `LAPACK.trtrs!`) no
  longer makes an n×n matrix on every call when the triangular matrix has a shadow. For a
  vector on the right-hand side the rule now allocates nothing: with 300 rows, a gradient of an
  in-place solve allocated 720 kB and took 63 µs, and now takes 21 µs (Julia 1.10, one BLAS
  thread). For a matrix of right-hand sides it allocates one buffer of at most 16×16 elements.
  Gradients are the same up to rounding. Check for `trtrs_adjoint_storage` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.12 and 1.13, a package image keeps its compiled code that calls
  `Enzyme.has_dogfood_repair`, `Enzyme.require_dogfood_repairs` or `Enzyme.dogfood_repairs` when
  another package adds methods that convert its values to strings, as CategoricalArrays does.
  Julia discarded that code, with every function that calls it, and compiled it again.
- Reverse now gives the augmented primal of a custom rule the shadow of an object or array that
  the calling function makes for itself, such as `s = Slot(x)` before `rule!(out, s)` in a function
  that is not inlined. It passed an undefined address, so a rule that kept `s.dval` in its tape and
  used it in `reverse` returned a wrong gradient without an error. A rule that only uses the shadows
  passed to `reverse` was right. The same holds for C and C++ rules registered with
  `__enzyme_register_gradient`, also when they compare a shadow with its primal to see whether the
  argument is constant. A C or C++ rule that is called through another function now also gets the
  address of an argument that this function only writes through or ignores, so it can read its own
  output in the reverse pass; the gradient was zero or `nan`. Check for `custom_rule_local_shadow`
  with `Enzyme.has_dogfood_repair`.
- Reverse in several directions at once (`BatchDuplicated`) gives the right gradient when a loop
  reads structs that hold a number beside an array, an integer or a number of another type, such as
  `struct O; w::Union{Nothing, Float64}; v::Vector{Float64}; end` on Julia 1.10 or an array of
  `struct Q; v::Vector{Float64}; a::Float32; w::Float64; end` after `reverse` on Julia 1.12 and 1.13.
  Only the first direction was right: in the others each element also got the derivatives of the
  elements after it, without an error. The repair is in libEnzyme.
  Check for `struct_load_every_direction` with `Enzyme.has_dogfood_repair`.
- Reverse can infer the type of a floating-point store when a vararg method
  packs a zero and a view into a tuple. Compiling calls such as `typed_vcat`
  on Julia 1.10 could warn `Cannot deduce type of store` even though the
  assumed type was correct. Check for `float_slot_stores` with
  `Enzyme.has_dogfood_repair`.
- When several arrays might be read after writes through the same group of
  arguments, Reverse now reuses the search for those writes during compilation.
  Each read still has its own ordering and overlap checks. Check for
  `shared_writer_groups` with `Enzyme.has_dogfood_repair`.
- Reverse no longer loses derivatives when Julia copies an array of structs that hold both numbers
  and references, such as `struct P; w::Float64; v::Vector{Float64}; end`. On Julia 1.11 and later,
  `copy`, `copyto!`, `push!`, `append!`, `vcat` and slices of such an array gave a gradient without
  the part that goes through the copied numbers, and no error. `copyto!` into a `Duplicated` array
  also replaced the derivatives that the caller passed in its shadow. On Julia 1.10, `copy` lost
  them if the reference comes first in the struct, and crashed when the derivative used the
  reference in the copy if a number comes first. If a union of several types with data, such as
  `Union{Int, Float64}`, hides where the numbers are, Reverse now raises an error. Check for
  `copied_struct_numbers` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse no longer loses derivatives when an array is copied after it grew. For
  `b = Float64[]; push!(b, x[1]); sum(copy(b))` the gradient was zero, without an error. The same
  happened after `append!` and `resize!`. Check for `grown_array_copies` with
  `Enzyme.has_dogfood_repair`.
- Static Reverse can again read a field of a `Const` object by name through a
  helper that Julia does not inline. If the same helper reads a `Duplicated`
  object, Reverse still adds to that object's derivative. Check for
  `constant_field_readers` with `Enzyme.has_dogfood_repair`.
- `Pkg.gc` keeps the libEnzyme that `deps/dogfood-libenzyme/install.jl` installed for as long
  as the environment exists. An environment names the library only in its preferences, which
  Pkg does not read, so a cleanup deleted it and Enzyme then stopped with
  `could not load library`. `Pkg.rm`, `Pkg.up`, `Pkg.pin` and `Pkg.free` start a cleanup about
  once a week. Run the installer again in an environment that an older installer set up.
- Reverse no longer raises `EnzymeNoTypeError` on Julia 1.10 in a loop over structs with a field
  that the loop does not use, such as the `Int` of
  `struct Item; p::Inner; k::Int; m::Union{Nothing, Float64}; end` in
  `for p in items; s += p.m * p.p.v[1] * p.p.v[2]; end`. Enzyme.jl loads such a struct field by
  field, and the loads now keep the types of the fields. Check for `unused_record_fields` with
  `Enzyme.has_dogfood_repair`.
- `sort!` on floating-point arrays now supports batched Reverse and constant
  inputs. Each direction sends its derivatives back to the original positions.
  A constant input is still sorted in place, even when the caller ignores the
  return value. With runtime activity, a shadow that shares the input array no
  longer causes a second permutation. Check for `sort_batched_and_const` with
  `Enzyme.has_dogfood_repair`.
- Redefining a function that a differentiated function calls now always reaches its
  derivative. When the differentiated function also called a generated function whose
  generator bounds its code at the current world, as some generators do to follow what
  they looked up, `autodiff` kept returning the derivative of the old definition without
  an error. A plain call of the function before the redefinition hid the fault. Check for
  `present_world_bounds` with `Enzyme.has_dogfood_repair`.
- Reverse keeps a `Float64` derivative through local `Float32` arithmetic when reversing
  a conversion to `Float64`. For example, the derivative of `(x / 1.0f-30) * 1.0e-60`
  at `x = 2.0f0` is now `1.0f-30`. It used to round to zero before the division.
  The original calculation and gradient buffer types stay the same. Mixed-precision
  gradients can round differently. Check for `mixed_precision_adjoints` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse now accepts a reused cache of records that keep references
  to read-only rows of a `Const` argument. Replacing the records no longer counts
  as writing the rows. Check for `read_only_record_rows` with
  `Enzyme.has_dogfood_repair`.
- Reverse can now vectorize the sum for each entry of the gradient of `q` in
  `mul!(r, X, q)` when `X` is a `Matrix{Float32}` and `r` and `q` are `Vector{Float64}`.
  Enzyme lets the compiler regroup these additions when it recognizes the row loop
  in LinearAlgebra. Large terms that cancel can leave a different result. Atomic
  accumulation keeps its order. Check for `mixed_matvec_adjoint_sum` with
  `Enzyme.has_dogfood_repair`.
- When a function writes to many arrays and then reads from others, Enzyme spends less
  time compiling the checks for shared storage. It reuses what it knows about each array
  across the possible pairs. Check for `shared_array_accesses` with
  `Enzyme.has_dogfood_repair`.
- `autodiff_deferred` inside a kernel differentiates a math function itself, such as `Const(sin)`. The
  function got the method of the processor, where every function that it calls gets the one of the
  kernel. With the `CPU` backend of KernelAbstractions 0.10, compilation stopped with an
  `InvalidIRError` about 128-bit integers. Check for `deferred_kernel_methods` with
  `Enzyme.has_dogfood_repair`.
- Two calls of one function can hold a `Const` array in different fields of a struct, as in
  `f(S(c, x)) + f(S(x, c))`. In a kernel, Reverse raised `EnzymeRuntimeActivityError` for it, and
  on the processor each call copied the array. No gradient was wrong. Check for
  `constant_fields_by_call` with `Enzyme.has_dogfood_repair`.
- Gradients of functions that read and write many arrays inside other objects, such as a
  tuple of vectors of vectors, take less work to compile and run. Enzyme plans where to
  look once per argument and checks the arrays together. It still checks only the pairs
  where a read might follow a store. Check for `batched_object_walks` with
  `Enzyme.has_dogfood_repair`.
- `autodiff_deferred` inside a kernel that is compiled to SPIR-V differentiates `sin`, `exp`,
  `sqrt`, `muladd` and the other math functions that such a kernel calls as OpenCL built-ins. The
  `CPU` backend of KernelAbstractions 0.10 compiles kernels this way. libEnzyme did not know the
  names of these built-ins, such as `_Z3sind`, and compilation stopped with an `InvalidIRError`.
  No gradient was wrong. Check for `opencl_builtins` with `Enzyme.has_dogfood_repair`.
- An error that Enzyme raises inside such a kernel, such as a missing derivative, reaches the user
  as a `KernelException` with Enzyme's own message. Enzyme called `gpu_report_exception`, which a
  backend that uses GPUCompiler's exception sites does not define, so an `InvalidIRError` about
  that function hid the message. Check for `exception_site_errors` with
  `Enzyme.has_dogfood_repair`.
- Reverse mode in such a kernel saves the values that its reverse pass needs, as for a loop that
  writes its results into an array. An OpenCL kernel cannot allocate memory, and compilation stopped
  with an `InvalidIRError` at a call to `malloc`. Each differentiated call now has 16384 bytes for
  these values on the stack of its work-item, and the preference `opencl_tape_bytes` of Enzyme sets
  this size. If the values do not fit, the kernel stops with an error that names the preference. The
  more stack a kernel uses, the fewer work-items the backend allows per group, in the tests 384. A
  split reverse pass (`autodiff_deferred_thunk`) still cannot save values in such a kernel, and now
  says so. Check for `opencl_tape` with `Enzyme.has_dogfood_repair`.
- Reverse mode in such a kernel no longer fails with "unsupported atomic operation in address space 0"
  when a function that is not inlined reads a number from a struct that it gets by reference. Enzyme
  added the derivative atomically into the shadow of the struct, which is on the stack of the
  work-item. That addition is now a plain one. Additions into arrays stay atomic. Check for
  `opencl_private_additions` with `Enzyme.has_dogfood_repair`.
- A `Const` array beside an active one in an immutable struct inside a GPU or OpenCL kernel no
  longer raises `EnzymeRuntimeActivityError`. Enzyme already proved on the host that such a field
  holds only constant data. The proof followed Julia arrays only, not the arrays of a kernel.
  Check for `device_constant_fields` with `Enzyme.has_dogfood_repair`.
- A Reverse gradient of a loop that adds up squares, such as `s += abs2(y[i] - a - b * x[i])`, does
  one addition less per element. The derivative of a square adds the same product twice; Enzyme
  now doubles the factor that is the same for the whole loop once before it. On Julia 1.10 the
  gradient of that loop over 1,000 rows runs 5% fewer instructions. The gradient is the same bit
  for bit, unless that factor is within a factor of two of the largest number of its type or a
  product is subnormal. Check for `doubled_loop_products` with `Enzyme.has_dogfood_repair`.
- Reverse on Julia 1.10 now differentiates filtered nested sums such as
  `sum(x * y^2 for x in q for y in q if x > y)`. The inner sum can return a number or an
  empty marker. Enzyme used to mistake the number's bits for a pointer and abort Julia
  during compilation. Check for `single_union_payload` with `Enzyme.has_dogfood_repair`.
- A Reverse gradient of a small function takes less time per call. The check that a `Const` array
  shares no memory with the other arguments compares a few arrays directly instead of first
  looking up an earlier answer (`plain_check_first`), the caches of a short loop are in the
  derivative's own frame instead of memory taken for each call (`tape_frame_chunk`, Linux and
  macOS), and `exp` and similar functions are not computed again for their own derivative
  (`merged_math_calls`). On Julia 1.10, a gradient through a loop of one round that keeps a running
  sum runs 370 instructions instead of 893. A function with `ifelse` in its loop still takes longer
  than with the registered Enzyme, as its derivative guards the branch not taken against `NaN`.
  Check for these names with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, Reverse now differentiates a loop that calls `dot(previous, row)` for each
  row of a matrix, where `previous` starts as a vector and becomes the previous row view.
  Enzyme used to assign both layouts to one reference and raise `IllegalTypeAnalysisException`.
  Check for `loop_carried_references` with `Enzyme.has_dogfood_repair`.
- Where Enzyme looks for an overwritten array behind another object, as in a vector of arrays, the
  derivative now calls that search directly. Before, `Enzyme.derivative_report` listed two calls of
  `jl_apply_generic` for each search, so a tool that refuses run-time dispatch in a derivative
  refused the gradient of a type-stable function. The search is still compiled only once, and results
  are the same. On Julia 1.12 and later, the first derivative that runs after a new method is defined
  allocates 112 bytes for each search. Check for `direct_object_search` with
  `Enzyme.has_dogfood_repair`.
- The derivative of a function with a `catch` no longer looks up a method where the `catch` ends.
  Since the repair `swallowed_errors`, `Enzyme.derivative_report` listed a call of `jl_apply_generic`
  and one of `jl_box_int64` for each `catch`, so a tool that refuses run-time dispatch in a
  derivative refused the gradient of a type-stable function. Results are the same. Check for
  `direct_error_search` with `Enzyme.has_dogfood_repair`.
- Enzyme uses the custom rule of a function that returns one of its arguments unchanged, such as
  `scaled(a) = a` with a rule that scales the gradient, and takes the result of such a function for
  constant if it is marked with `EnzymeRules.inactive`. On `dogfood` since 25 December 2026, it put
  the argument in place of the result of the call before it differentiated, and the gradient was
  wrong without an error. On Julia 1.11 and later, a `Const` array that is filled with a copy, as in
  `t.b .= x`, and then read through what a function with a rule returned, as in `y = sort!(t.b)`, now
  raises `EnzymeRuntimeActivityError` like one that is filled element by element.
  Check for `returned_argument_rules` with `Enzyme.has_dogfood_repair`.
- With `--check-bounds=yes`, Enzyme could refuse a correct gradient when
  a loop read an array before overwriting it or only read a global array.
  The check for reads after a write now recognizes when Julia uses the array
  address only to compute loop limits and report an uncaught bounds error.
  In a matrix broadcast such as `x .= W .* x` with `W` and `x` the same
  matrix, it also recognizes when a size check keeps the remaining loop
  from reading the first row again (`overwritten_array_bounds`).

- With runtime activity enabled, Reverse could silently return a zero gradient when
  `mul!(C, A, B)` with sparse `A` returned a constant destination selected at run time.
  Batched Reverse could also modify the original arrays. The rule now checks each
  direction separately. If `C` is a plain `Array` of numbers and cannot hold the
  derivative, reading the product through the returned array or through `C`
  now raises `EnzymeRuntimeActivityError`. With the default settings, selecting
  a constant destination and leaving the product unread could raise that error
  unnecessarily (`sparse_mul_constant_storage`).

- On Julia 1.13, `push!(history, y)` could make Enzyme refuse a correct
  gradient when `history` was a global list and the function used `y`
  directly. Enzyme now recognizes the copy that makes room in the list.
  If the compiled function loads the new vector through the list, Enzyme
  now detects the lost derivative even when the list started empty
  (`global_vector_push`).

- On Julia 1.12, Enzyme could refuse a correct gradient when a function
  appended the same vector to two global lists, as soon as both lists held it.
  The check followed the elements into the function with which Julia makes room
  in a list, and then took every vector in both lists as read and written. It now
  knows that this function only moves them (`global_vector_shared`).

- On Julia versions before 1.13, compiling a Reverse gradient with atomic accumulation
  could crash when a custom rule returned a shadow whose only use was an atomic addition.
  The compiler now keeps storage for the field being updated (`atomic_shadow_fields`).

- A function that stores differentiated values in a `Const` array and then solves or multiplies with
  that array, as in `t.b .= 2 .* x; y = t.A \ t.b`, now raises `EnzymeRuntimeActivityError` in
  Reverse and Forward. The derivative was zero without an error: `\`, `ldiv!`, `mul!` and `dot` have
  rules of their own, which get the array without a shadow. The same check covers
  `mul!(t.b, t.A, x)` when the caller reads `t.b` afterwards. For sparse products it also covers
  reading the returned array. Pass the argument holding the destination as `Duplicated`.
  Some correct programs can also raise, for example when a second product replaces the contents of
  the array before a solve reads it. Check for `const_read_by_rule` with
  `Enzyme.has_dogfood_repair`.
- More functions that write differentiated values into `Const` data and read them back now raise
  `EnzymeRuntimeActivityError`. Reverse and Forward lost the derivative without an error where
  - the function itself moves such a number to another place of the array, as in
    `for i in length(v):-1:2; v[i] = v[i - 1]; end`, or a helper does so in an array of a `Const`
    tuple or struct;
  - an active array is put into a field of a `Const` object and read from there;
  - the number is written with `flipsign`, which changes its bits;
  - a helper writes through a view with a vector of indices, such as `view(vec(a), [1, 3])`;
  - a round of a loop leaves the number for a later round, which reads it through a view or
    `vec(a)` of its own;
  - two functions that call each other write and read it;
  - a helper returns either an array of a `Const` tuple or struct, or a view of it, or a new array, and
    the function writes into what it got. The arrays are compared when the derivative runs, so that a
    write into the new one is accepted. If the `Const` array is itself an argument of the differentiated
    function, both raise, as before.

  On the other hand, constants from an array that a helper builds with `push!`, `pushfirst!`,
  `insert!`, `popfirst!` or `deleteat!` may be written into a `Const` array and read back. That
  raised, though no derivative is lost. Check for `constant_storage_losses` with
  `Enzyme.has_dogfood_repair`. Some functions that lose nothing now raise, too: for example, one that
  calls a helper with an array twice in one tuple, as in `f((t, t.b))`, if the helper writes a
  differentiated number into one array of `t` and a constant into another, and only the constant is read.
  Still lost without an error: a number that a round of a loop leaves for a later one, if each round
  goes to other places of the array or if the loop writes or reads it at an index instead of through
  a function.
- A gradient that raises an error no longer breaks later ones. If a function calls a `@noinline`
  function with a view and its derivative raises, such as with "Constant data is used as temporary
  storage", the derivative that it compiled of the callee lacked data that the reverse pass of the
  callee reads. A later gradient of another function that calls the same callee used that
  derivative and crashed. That was only seen on Julia 1.13, with a view that has a vector of
  indices and one of the new errors above. Check for `shared_callee_before_error` with
  `Enzyme.has_dogfood_repair`.
- Julia 1.11 and later: Reverse returns the right gradient for a function that reads a `Const` array
  and then overwrites it with differentiated values through `vec(a)`, `reshape(a, 4)` or a view such
  as `view(a, 1:2)`. It did not keep what the array held before, and the gradient was wrong without
  an error. Check for `const_overwritten_after_read` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse now use a custom derivative when Julia infers that a function
  returns a constant floating-point value. Previously the call could disappear
  before differentiation, silently giving a zero derivative for that function.
  Check for `constant_result_rules` with `Enzyme.has_dogfood_repair`.
- An error that Enzyme throws inside a `try` of the differentiated function now reaches the caller of
  `autodiff`. The function's own `catch` used to take it for one of its own, and Enzyme returned the
  value and derivative of the `catch` block without an error. This happened to a callable that is not
  `Const` and may write its data inside a `try` (`EnzymeMutabilityException`), and to every other
  error that a derivative can raise, such as `EnzymeRuntimeActivityError`. The `catch` and `finally`
  blocks still run first, and the function's own exceptions are caught as before. A function that
  calls `autodiff` in a `try` and is itself differentiated can no longer catch an error of that inner
  call. Check for `swallowed_errors` with `Enzyme.has_dogfood_repair`.
- `stack` of a zero-dimensional array and a number, such as `stack((fill(x[1]), x[2]))`, and loops
  over a tuple or `Vector{Any}` that holds arrays and numbers no longer raise
  `IllegalTypeAnalysisException` where one variable is the array in one step and the number in
  another. Julia tests which of the two it is and reads the same object as either, and Enzyme found
  both layouts in it. Check for `shared_union_boxes` with `Enzyme.has_dogfood_repair`.
- Julia no longer crashes in the garbage collector when a differentiated function makes an object
  with an array field that no code reads, such as `h = Holder(x, 1); work!(h); h.n * x[1]`, and
  the collector runs while the object is in use. LLVM deleted the store of the field, and the
  collector followed whatever the memory held before. This happened in Reverse and Forward on Julia
  1.10, and in Forward on Julia 1.12 for a field that is never set. Enzyme now keeps the first store
  of every reference in a new object.
  Check for `unwritten_references` with `Enzyme.has_dogfood_repair`.
- One buffer passed as both `Const` and `Duplicated`, with constants in one part and what the
  function computes in another, no longer raises `EnzymeRuntimeActivityError`, in Reverse and
  Forward. Enzyme compared whole arrays before the function ran. If the arrays share memory, the
  derivative now notes which elements the function stores through one argument and which it reads
  through the other, and raises only if they overlap. That error now comes at the end of the
  function instead of before it. Elements are told apart in loops, broadcasts, copies, functions
  that the function calls, and the common products and vector routines of BLAS. In functions that
  call themselves, in calls that Julia only resolves at run time, for arrays that change their size,
  and in a derivative that is itself differentiated, all elements still count. For a loop that skips
  elements, such as `x[3i] = …`, all from the first to the last one count, so constants that lie
  between the results still raise. When no memory is shared, nothing is noted. Check for
  `stored_ranges` with `Enzyme.has_dogfood_repair`.
- C and C++ programs that use libEnzyme as a compiler plugin can register derivative rules for a
  function in more forms. Enzyme.jl does not register rules this way, so Julia code compiles as before.
  Check for `registered_rule_values`, `registered_rule_struct_arguments` and `registered_rule_forms` with
  `Enzyme.has_dogfood_repair`. Reverse works where the caller uses the value of a function that
  has a rule; the compiler stopped. A rule for a function that takes a struct of more than 16 bytes by
  value gets that struct; unless LLVM inlined the rule, it read other memory, which gave a wrong value
  and gradient without an error. A Forward rule may return two `float`s, which x86-64 passes in one
  register; the compiler stopped. And a function with a Reverse rule may be called through a pointer,
  with any type of tape; the compiler stopped, or the gradient was wrong for some tapes.
- Split Forward mode in C and C++ (`__enzyme_augmentfwd` and `__enzyme_fwdsplit`) works for functions
  with a local variable, an allocation or a loop whose values are kept. The compiler stopped for
  them unless `enzyme_nofree` was given, and then some loops gave a wrong derivative without an
  error. The second pass now also frees that memory. Memory that the program itself does not free, and a
  local variable of a block that need not run or runs more than once, are not freed. Check for
  `split_forward_memory` with `Enzyme.has_dogfood_repair`.
- C and C++ code that uses the integer part from `modf`, as in `f = modf(x, &n); return f * n;`, gets the
  right derivative in Reverse and Forward. The integer part jumps between whole numbers, so its derivative
  is zero, but Enzyme kept the one of the number that was in the variable before. The result was wrong
  without an error. Julia's own `modf` does not call the C function and was right.
  Check for `modf_integer_part` with `Enzyme.has_dogfood_repair`.
- C and C++: static Enzyme no longer stops the compiler for a registered rule when a static struct
  holds the address of a constant string or of another global, such as a table of names beside
  numbers. Check for `static_struct_addresses` with `Enzyme.has_dogfood_repair`.
- C and C++ with LLVM 17 or older: Reverse is right after `-O2` when a loop reuses a local number,
  pointer, struct or index that another function fills. LLVM took the value of the first step for
  all of them, and the gradient was wrong without an error. Check for `reused_local_variables` with
  `Enzyme.has_dogfood_repair`.
- A function that only reads the arrays of a `Const` tuple or object, and writes its results into
  `Duplicated` buffers that sit beside it in one tuple of arguments, no longer raises
  `EnzymeRuntimeActivityError` ("Constant data is used as temporary storage"). A method with varargs
  has its arguments in such a tuple, and Enzyme took all of it for the constant record. Programs
  that use an array of the record as temporary storage raise as before. Check for
  `constant_record_neighbours` with `Enzyme.has_dogfood_repair`.
- Julia 1.12: a function that picks one of two containers and reads an array's size from one of
  their abstract fields, such as `W = c.a::Vector{Float64}; W[length(W)]` with `a::AbstractVector`,
  no longer fails with `EnzymeNoDerivativeError` in Reverse and Forward. LLVM merges the two arrays
  into one value without a Julia type; Enzyme now takes the type from the check (`::T` or `isa`)
  that comes before the load.
  Check for `tested_object_types` with `Enzyme.has_dogfood_repair`.
- A function that writes differentiated values into a `Const` array through a view of `vec` or
  `reshape`, such as `view(vec(a), 1:2)`, and reads them back now raises
  `EnzymeRuntimeActivityError`, as it does for a write through `vec(a)` or `view(a, :, 1)`.
  Reverse and Forward lost the derivative without an error. The same goes for a value that the
  function stores in a `Const` array or mutable struct and that a helper then moves to another
  place in it, such as `shift!(v) = (v[2] = v[1]; nothing)`. An array that is only read or only
  written this way keeps its gradient and is not copied. Pass such an array as `Duplicated`.
  Whether Enzyme found such a write also depended on the order in which it looked at the code:
  `view(W, :, 1) .= 2 .* a; out .= W .* a[1]` with a `Const` matrix `W` lost the derivative
  without an error on Julia 1.12, in Reverse and Forward, and now raises, too.
  Check for `constant_view_storage` with `Enzyme.has_dogfood_repair`.
- On Julia 1.13, a function that takes a `Const` tuple or object no longer raises
  `EnzymeRuntimeActivityError` for writing into a view that a helper returned when nothing is
  lost, for example because the view is of an array that the helper made. Check for
  `constant_helper_views` with `Enzyme.has_dogfood_repair`. The same goes for Julia 1.11 and later
  with `--check-bounds=yes` when a mutable struct made in the function holds the arrays of a
  `Const` tuple and exchanges them.
- On Julia 1.11 and later with `--check-bounds=yes`, the default of `Pkg.test`, Reverse no longer
  allocates 16 or 32 bytes on every call for a dotted expression such as `out .= W .* a[1]`,
  where `W` is a `Const` array and a plain argument of the function. A small function that gets
  the arrays in a tuple or a struct can still allocate 32 bytes there.
- A derivative of a function that calls itself and returns its own array argument, such as
  `again(a, n) = n == 0 ? a : again(a, n - 1)`, no longer stops with `AssertionError`
  ("Deleting argument with an unknown dependency"). On Julia 1.11 and later, such a function no
  longer raises `EnzymeRuntimeActivityError` for a `Const` array when it only changes the array
  with constant numbers. Check for `recursive_returned_argument` with
  `Enzyme.has_dogfood_repair`.
- Reverse gets the right gradient where a function that is not inlined and takes a `Ptr`, such as
  `BLAS.axpy!`, overwrites an array that an earlier call read, as in
  `s = dot(y, x); BLAS.axpy!(2.0, x, y); s + dot(y, x)`. Before Julia 1.12 a `Ptr` is an integer,
  and libEnzyme took a call that gets only integers not to change any array. It kept no copy, and
  the reverse of the first call used the new values, without an error. Julia 1.12 was not
  affected. Check for `integer_address_overwrites` with `Enzyme.has_dogfood_repair`.
- On Julia 1.12, Enzyme no longer stops with `ArgumentError: Cannot index into non-aggregate type
  VectorType(<2 x double>)` where a struct holds a tuple of `Core.VecElement`, which Julia stores as
  one vector, next to an array or another reference. That happened in the forward half of
  `autodiff_thunk` when it kept such a vector for the reverse half or the function returned one,
  and with a custom rule whose tape holds one. No gradient was wrong. Check for
  `vector_tape_fields` with `Enzyme.has_dogfood_repair`.
- `deps/dogfood-libenzyme/install.jl` also runs from the copy of Enzyme that Pkg installs in a
  Julia depot, so environments can add Enzyme and EnzymeCore by URL and commit and share their
  compiled packages. The installer wrote a `Manifest.toml` beside itself, which fails in a
  read-only folder, and it refused an EnzymeCore outside Enzyme's own directory. It now writes
  only the target environment's files and accepts an EnzymeCore whose files are the same as in
  `lib/EnzymeCore`.
- Reverse of a function that is called once, is not inlined and calls another such function
  in a loop no longer makes one `malloc` and one `free` per cache in every iteration.
  A combined Reverse derivative lent its tape arena only to calls in its own loops, so a
  function called outside a loop had no arena to pass on. On Julia 1.10, a gradient that
  fills an array this way, row by row, took about twice as long as with the function
  inlined, and now takes the same time. Check for `single_call_tape_arena` with
  `Enzyme.has_dogfood_repair`.
- On Julia 1.10, a function that calls `dot` on an array, changes the array and calls `dot` on it
  again gets the right value and derivative, as in
  `s = dot(x, x); x .= 2 .* x; s + dot(x, x)`. LLVM took the two calls to be the same and kept only
  the first, in Reverse and Forward, without an error. Julia 1.12 was not affected. Check for
  `blas_call_pointers` with `Enzyme.has_dogfood_repair`.
- libEnzyme creates the Reverse derivative of a function with a chain of merges faster, such as
  the length of a broadcast over many arrays when the loop over it is in a function of its own.
  To rebuild the length, the reverse function rebuilt a step of the chain again for every later
  step, and tried a step again for both of its uses. The first gradient of such a loop took 41 s
  with 30 arrays and takes 3.4 s, with the same gradient and the same tape.
  Check for `merge_chain_rebuild` with `Enzyme.has_dogfood_repair`.
- Large Reverse derivatives with branches can spend less time in LLVM's stack slot
  promotion. When LLVM combines reads of cached pointers into a single load, Enzyme
  can put the reads back in their branches so libEnzyme can promote the slots itself.
- Creating and optimizing a large Reverse derivative takes less time in libEnzyme, with the same
  gradient. The promotion of stack slots, described below, also covers the slots that keep a
  value of the forward part for the reverse part. The Attributor run before differentiation, on
  Julia 1.10, no longer derives the alignment of pointers, which took about half of its time on
  a large function. Three steps of the analysis look up what they need where they copied or
  listed it for every value: the trial types of merged values, the values Reverse needs, and the
  numbers in messages about mismatched activity. The first gradient of a function that reads and
  writes 200 buffers with bounds checks executes 369 billion instructions, where it executed 767
  billion. For 900 buffers without bounds checks it is 104 billion, where it was 111 billion.
  Check for `stack_slot_promotion_by_uses`, `attributor_without_alignment`, `type_trial_lookup`,
  `settled_value_lookup` and `mismatch_message_numbering` with `Enzyme.has_dogfood_repair`.
- The first derivative of a session that calls a function with a rule, or grows, copies or
  sorts an array, compiles less of Enzyme's own compiler on Julia 1.10. Enzyme's package image
  now holds the code that handles these, and that code is compiled once and not once for each
  kind of LLVM value it is given. The first Reverse gradient of a function that pushes to a
  vector and calls `hypot` took 9.3 CPU s and takes 5.9.
  Check for `handlers_in_image` with `Enzyme.has_dogfood_repair`.
- Linking a large derivative takes less time. Enzyme copies a compiled module into a context of
  its own before Julia's JIT compiles it, and made that copy twice. For a module of 93 MB of
  LLVM text, handing it over took 3.2 to 3.7 CPU s and takes 1.7 to 2.2.
  Check for `jit_module_copied_once` with `Enzyme.has_dogfood_repair`.
- Compiling the derivative of a large model takes less time. Julia compiles functions of Enzyme's
  own compiler for the types of each model, and most of them run once. It now compiles them at
  optimization level 1 while Enzyme compiles a derivative. The Reverse gradient of a model with 16
  loops takes 62 CPU s to prepare on Julia 1.10, where it took 78. What a derivative calls each
  time it runs is compiled later, when it first runs, at the level Julia was started with, so
  warm calls take the same time as before. If another thread compiles a derivative at that
  moment, such a function can stay at level 1.
  Check for `compiler_code_level` with `Enzyme.has_dogfood_repair`.
- On Julia 1.11 and later, `autodiff` no longer throws `Type GenericMemory does not have a
  definite size.` when the call has a `Const` argument and another argument holds an
  `AtomicMemory`, in a field of that type or of type `Any`. Before the call, Enzyme checks
  whether a `Const` argument shares storage with the others. That check does not read an
  `AtomicMemory`, whose elements can carry a lock, and now answers that storage may be shared,
  so the call runs the derivative that assumes nothing about sharing. Julia 1.10 has no
  `AtomicMemory`. Check for `atomic_memory_storage_check` with `Enzyme.has_dogfood_repair`.
- The first call of a large Reverse gradient spends less time turning stack slots into
  SSA values. For a slot that several blocks store to, LLVM 15, 18 and 20 walk every block
  that one of those blocks dominates, so the time grew with the number of slots times the
  number of blocks, however few blocks use each slot. libEnzyme now promotes such slots
  itself, at a cost per slot of the places that use it. Enzyme asks for that in Reverse
  functions with at least 2,048 floating-point slots, after it has moved the initial zeros of
  the adjoints. A function of 4,000 loops with one slot each took LLVM 15 5.1 s to promote and
  takes 0.25 s. The promoted code is the same up to the order of the PHI nodes in a block.
  Check for `stack_slot_promotion` with `Enzyme.has_dogfood_repair`.
- libEnzyme creates the Reverse derivative of a function over a wide tuple or struct
  faster, and creates the same derivative. Three things changed. A field read reuses the
  shadow its tuple or struct already has; before, each read first rebuilt the type
  description of the whole value, so reading every field of a tuple of n arrays took time in
  proportion to n squared. The values Reverse saves for its second pass are chosen by a
  maximum-flow search on numbered values; the former search walked the whole graph once for
  each saved value. And three scans that ran once per call, per load or per erased
  instruction now run once per block or not at all. The first gradient of straight-line code
  over a tuple of 900 buffers took 136 s and takes 68 s with these changes alone. With the
  other changes listed here it takes 30 s, and the gradient is bit for bit the same.
  Check for `aggregate_field_shadow_reuse`, `cache_cut_flow` and `cache_analysis_scans`
  with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, the first derivative of a session no longer compiles most of Enzyme's own
  compiler again after DataStructures (which Distributions loads) or CategoricalArrays was
  loaded, before or after Enzyme. Those packages add methods to `merge`, `isequal`, `similar`,
  `iterate` and `==`, and Julia then discarded the compiler's native code wherever it made
  such a call with an argument of unknown type. With the public packages of a large model
  loaded first, the first Reverse gradient of a three-argument function took 17.1 CPU s
  and takes 3.6. Enzyme alone takes 2.1. Warm calls are unchanged.
  The repair also covers CommonWorldInvalidations and VectorizationBase (which
  LoopVectorization loads), whose types add methods to `==`, `convert`, `lcm` and `+`. The
  first Reverse gradient of a small function took 12.1 CPU s with the former loaded and 23.3
  with the latter, and takes 4.3 and 4.5. Enzyme alone takes 3.0.
  The same now holds on Julia 1.13. There, VectorizationBase took native code from 230 of 1,165
  compiler functions, and takes it from none. The first Reverse gradient of a small function
  took 40 CPU s with it loaded and 18 with CategoricalArrays, and takes 14 and 2.7. Enzyme
  alone takes 1.6.
  On Julia 1.12, DataStructures and CommonWorldInvalidations no longer discard any of the
  compiler. The first gradient took 27 CPU s with the latter loaded, and takes 12. Enzyme alone
  takes 2.0. CategoricalArrays and VectorizationBase still discard 441 of 1,138 compiler
  functions there, because their methods reach the code that writes the error messages of
  LLVM.jl (up to version 10.14), so the first gradient takes about as long as before.
  The repair also covers StaticArrays, whose arrays add methods to `cconvert`, `convert`, `any`
  and `all`, and packages with a `hash` method for functions of their own. With StaticArrays
  loaded before Enzyme and such a package after it, the first Reverse gradient of a small
  function with a custom rule took 6.3 CPU s on Julia 1.10, 21 on 1.12 and 15 on 1.13. It takes
  1.5, 10 and 7.4, about as long as with Enzyme alone.
  On Julia 1.12 and 1.13 such packages also discard part of Julia's own inference, and with it
  the methods with which Enzyme extends it. The first derivative still compiles these again.
  The repair also covers packages with a method of `nameof` or `enumerate` for a type of their
  own, such as ChunkSplitters, when they are loaded before Enzyme. With such
  methods of `nameof`, `enumerate`, `iterate` and `broadcasted` loaded first, the first Reverse
  gradient of a small loop took 3.5 CPU s on Julia 1.10, 7.3 on 1.12 and 5.1 on 1.13. It takes
  0.5, 1.1 and 0.9, about as long as with Enzyme alone.
  With ChunkSplitters, DataStructures, FillArrays and Distributions loaded first, it took 2.1
  on Julia 1.10 and takes 1.0. Of that, 0.5 goes to code of GPUCompiler, which the `merge`
  method of DataStructures still discards.
  Another package that adds generic methods can still discard part of the compiler.
  Check for `compiler_code_kept` with `Enzyme.has_dogfood_repair`.
- Reverse derivatives with many caches are smaller. Where a derivative keeps Julia objects,
  such as an array per iteration, in a cache whose size is known only at run time, it now calls
  one function to fill the cache and one to look up its type. Before, it held a copy of both for
  each cache. The derivative of a function with 40 loops that each keep an array per iteration
  has 28% fewer LLVM instructions. A warm gradient of it executes as many instructions as before,
  to within 0.15%, when each loop runs 20 times or more, and 0.7% to 2.5% more when each runs
  fewer than ten times: where a cache grows, the derivative now calls the function that fills it.
  Check for `shared_cache_helpers` with `Enzyme.has_dogfood_repair`.
- A package image keeps the derivatives of a large function again. Compiling one can grow the
  heap of the process that writes the image past 4 GiB. From there on, ordinary code and data
  looked like an address in that heap, such as a stored `1` or the constant vector
  `<0, 1, 2, 3>`. The derivative was left out, and each session compiled it again.
  `Enzyme.Compiler.retained_derivative_stats().absent` gave the reason `the object holds the
  address 0x000000012043c748, which is mapped in this process`. Below 2^44 Enzyme now asks the
  LLVM module, which knows the 64-bit integers among those bytes. Code that holds a real address
  is still left out. An image written before has to be written again. Check for
  `retained_large_heap` with `Enzyme.has_dogfood_repair`.
- On Julia 1.10, a vector whose element type is an array without its number of dimensions, such as
  `[matrix, vector]` with the type `Vector{Array{Float64}}`, no longer stops a derivative with
  `EnzymeInternalError` ("Illegal TypeTree::orIn").
- On Julia 1.10, Reverse no longer writes past the end of the shadow of a vector whose element type
  is a union of references, such as `Union{Vector{Float64}, Nothing}[x, nothing]`. It cleared one
  byte per element too many, which could crash Julia in a later garbage collection.
- On Julia 1.10, a function that keeps a buffer in a global, such as a
  `Ref{Union{Nothing, Vector{Float64}}}`, and allocates it in its first call now raises
  `EnzymeRuntimeActivityError` from the second call on, as on later versions of Julia. Reverse
  returned a wrong gradient without an error, because it took what the global held while the
  derivative was compiled for what it holds when the derivative runs. `set_runtime_activity(Reverse)`
  gives the right gradient. Check for `reused_global_buffer` with `Enzyme.has_dogfood_repair`.
- `unsafe_wrap` around the data of a constant array no longer changes that array in Reverse, and no longer
  gives a wrong derivative in Forward. The constant numbers served as derivative storage of the
  wrapper, so Reverse added to them. The wrapper now has zeros of its own. A function that stores
  differentiated values through a wrapper of a `Const` array and reads them through the array or
  another wrapper raises `EnzymeRuntimeActivityError`. Several derivatives at once (`BatchDuplicated`)
  now work with such wrappers, too. Check for `wrapped_constant_data` with
  `Enzyme.has_dogfood_repair`.
- A function that puts a `Const` array into an object beside active data, such as
  `Ref((A, x))` or a mutable struct, now raises `EnzymeRuntimeActivityError` when it writes
  differentiated values into the array through that object and reads them directly or through
  another object. Reverse and Forward lost their derivative without an error. Written and read
  through one object, the array keeps its right gradient, unless the function makes the object
  in a loop or calls a function that does all of this more than once: that raises too. Pass
  such an array as `Duplicated`. The array is also found in an object inside another object, in
  a vector of arrays, at any position, and in one of two objects chosen when the function runs.
  What a function called through run-time dispatch writes is not seen and can still lose the
  derivative. Some functions raise although no derivative is lost: one that writes constant numbers into the
  array through such an object, that writes another element of a vector at a position only
  known when it runs, or in which a `Const` array changes places with a differentiated one in
  such an object. A function that puts a `Const` array into such an object is
  differentiated with each of its callers and not once for all of them, which takes longer to
  compile. Check for `constant_object_storage` with
  `Enzyme.has_dogfood_repair`.
- The check before a Reverse gradient that no `Const` argument shares memory with the others no
  longer allocates on each call for a value stored inline in a struct whose type does not name
  that value's type, such as `struct Counters; at::Ptr{Int}; n::Int; end` beside the arrays of a
  `Duplicated` argument. It took 16 bytes for a pointer, more for a tuple that holds arrays, and
  one allocation per element for an array of such structs. An array whose elements are a
  `Union` of `nothing` and a pointer still allocates on Julia before 1.13. Check for
  `const_walk_inline_values` with `Enzyme.has_dogfood_repair`.
- An array in a `Const` tuple or callable object, such as `Const((buffer, 1))`, now raises
  `EnzymeRuntimeActivityError` when the function uses it as temporary storage for
  differentiated values, as an array passed on its own does. Reverse and Forward lost the
  derivative of what was written there without an error. The error comes where the function
  writes, so a call that does not take that path, or that allocates a buffer of its own
  instead, still gets its derivative. For a write through `vec`, `reshape`, a view, or an array
  that a function returns, it comes before the call that writes, whether or not that call
  takes the path. Pass such an argument as
  `Duplicated(x, make_zero(x))`. An array that a function with a custom rule returns has the
  shadow its rule gives it, so it still works as such storage if it is read the same way.
  Check for `constant_aggregate_storage` with `Enzyme.has_dogfood_repair`.
- Reverse no longer copies a `Const` array on every call when a dotted expression reads it
  through `view`, `vec` or `reshape` from a tuple or an object, such as
  `vec(out) .= vec(W) .* a`: a constant matrix of 1,024 numbers cost 8 kB per gradient. Where
  an array or a view in a dotted expression may share memory with the destination, the result
  now goes through a new array instead of a copy of that operand; the values are the same.
  `vec` and `reshape` still allocate their small headers.

  A gradient could be wrong without an error when a function wrote differentiated values
  through `vec` or `reshape` into a `Const` array from a tuple or an object that also holds
  active data, and its caller or a later call read them. This now raises
  `EnzymeRuntimeActivityError`, as a write through a view did. A function that reads them back
  itself keeps its right gradient, unless it is called in a loop: that raises too. Pass such an
  array as `Duplicated`.

  Check for `constant_view_broadcasts` with `Enzyme.has_dogfood_repair`.
- A function that compares two arrays and picks one, such as `W === x ? x : copy(W)`, no longer
  gets a zero gradient without an error when one array is passed as both `x` (`Duplicated`) and `W`
  (`Const`), or when a global constant holds the array passed as `x`. Where two arrays are equal,
  LLVM may use either in place of the other, and Enzyme then took the derivative of the wrong one.
  LLVM no longer sees such comparisons before differentiation. `W === x ? x : copy(W)` was wrong
  on Julia 1.10 and 1.12, `x === W ? x : copy(W)` and the global constant on Julia 1.10. On Julia
  1.10 such a function now allocates one or two more arrays of that size on every call through
  `autodiff_deferred` or `autodiff_thunk`, which do not check whether the arguments share memory.
  Check for `constant_or_copy_pick` with `Enzyme.has_dogfood_repair`.
- One array passed as both `Const(W)` and `Duplicated(x, dx)` no longer loses part of the gradient
  without an error. That happened when the function wrote the array through `x` and then read the
  written elements through `W`. Such a call now raises `EnzymeRuntimeActivityError`, in Reverse and
  Forward, and names the store and the read. A function that reads each element before it
  overwrites it, such as `x .= W .* x` or `x[i] = W[i + 1] * x[i]`, keeps its right gradient.
  Enzyme has to prove that order when it compiles the derivative. Where it cannot, the call raises
  although nothing would be lost. That happens for some loops that pick between `W` and another
  array of other sizes, for loops whose stride is only known at run time, and for functions that
  resize an array, catch an error, or get `W` back from a call that Enzyme cannot look into. Two
  arrays that share no memory never raise. Pass the array as `Duplicated` only, or read what is
  needed from `W` first. Check for `overwritten_const_reads` with `Enzyme.has_dogfood_repair`.
- The same goes for an array that sits in a `Const` tuple, struct, view, `Ref` or callable, such as
  `Const((x, 1))` or `Const(view(x, 1:3))` beside `Duplicated(x, dx)`, and for one that the
  `Duplicated` argument holds. The gradient lost what the function wrote and read back, without an
  error, and now raises `EnzymeRuntimeActivityError`. Views of one array are compared by their
  indices, so two columns, rows or blocks of a matrix that have no element in common never raise.
  Where one of the two arrays is reached through a view that does share elements, a function that
  reads each element before it overwrites it in the same loop raises too, although nothing would be
  lost, and so does one that picks one of two containers when it runs and reads it after the write,
  whichever it picks. Check for `overwritten_container_reads` with `Enzyme.has_dogfood_repair`.
- The same call now raises if the `Const` argument reaches the array through another object: one in a
  vector of arrays, a `Dict`, a `Ref` inside a tuple, or a field whose type does not name it. The
  gradient was zero without an error. The derivative looks for the array when it runs, along the
  references that the function reads, but only if the function may read such an array after it stored
  something. The search visits every element of a vector or `Dict` that the function reads from. A
  function that reads each element before it overwrites it raises too if the array is behind another
  object, although nothing would be lost. Check for `overwritten_object_reads` with
  `Enzyme.has_dogfood_repair`.
- The same goes for an array that the `Duplicated` argument reaches through another object, such as a
  work array in a nested model, while the `Const` argument is that array or reaches it, too. The
  gradient was zero without an error. Only arrays that the function writes through the `Duplicated`
  argument count: data that is also in the model, where the function only reads it, never raises.
  If the function writes one element of a vector or `Dict` of arrays, all of them count as written.
  Check for `overwritten_object_writes` with `Enzyme.has_dogfood_repair`.
- A function that stores into an array which it has from a global, such as a buffer in a `const`
  `Ref`, now raises `EnzymeRuntimeActivityError` if it reads the array back through a `Const`
  argument. The gradient was zero without an error, because what is stored in a global has no
  derivative. Check for `overwritten_global_reads` with `Enzyme.has_dogfood_repair`.
- The same function now also raises if it reads the array back through the global, as in
  `BUFFER[] .= 2 .* x; sum(abs2, BUFFER[])`. The part of the gradient that goes through the buffer
  was lost without an error. Pass the buffer as `Duplicated` and use it only through that argument, or
  allocate it in the function. Reading a global array before anything with a derivative is stored there is fine,
  and so is an array that the function only adds to, such as a log. A function that reads the buffer
  for something without a derivative, such as printing it, can raise although nothing is lost. So can
  one that gets the buffer from another function in a loop, or in a function that it calls. Of a function
  that Julia looks up at run time, as for data from a global that is not `const`, only the name counts:
  one that ends in `!` stores into its arguments. A store that such a function makes elsewhere, or into a
  buffer that such a function returns, is still lost without an error. Check
  for `overwritten_global_buffers` with `Enzyme.has_dogfood_repair`.
- The same goes for a buffer that the function picks out of a global container, such as `POOL[i]`,
  `TAB[:work]` in a `Dict` or `IdDict`, or `CACHES[i].work`. All arrays of one container count as one: a
  function that stores into one buffer of a pool and reads another one raises although nothing is
  lost. Containers that the function only reads never raise.
  Check for `pooled_global_buffers` with `Enzyme.has_dogfood_repair`.
- The same goes for a buffer in a global that is also passed as `Duplicated`, if the function stores
  through the argument and reads through the global, or the other way round. A function that uses
  only the argument gets the right gradient.
  Check for `duplicated_global_buffers` with `Enzyme.has_dogfood_repair`.
- A function that stores into a `Const` array and reads it back through another argument that is the
  same array, as in `f(a, b, x) = (a .= 2 .* x; sum(abs2, b))` with `f(buf, buf, x)`, now raises
  `EnzymeRuntimeActivityError`, whether the other argument is `Const` or `Duplicated`. The gradient was
  zero without an error. Two different arrays work as before.
  Check for `overwritten_const_arguments` with `Enzyme.has_dogfood_repair`.
- A warm Reverse gradient no longer allocates the caches of a loop anew on every call because
  the loop is in a function that is not inlined and tests a condition its caller changes after
  the call. The gradient was right, but allocated memory for each iteration of the loop: 48 bytes
  with 4 rows and 336 with 40 in the test, now none. Check for `frozen_tapes` with
  `Enzyme.has_dogfood_repair`.
- A derivative no longer stops with `(INTERNAL ERROR - IR Validity): Argument type mismatch in
  Expr(:invoke)` on Julia 1.13 at a call marked `@noinline` where it is made, such as
  `@noinline Base.materialize(bc)` or `@noinline vcat(a, b)`. Enzyme computes these calls with
  functions of its own, and the compiled call still passed the original function to them. The
  same error no longer stops a `foldl` over a long tuple of mixed types, which needs no
  `@noinline`. A direct call of the internal `Base._mapreduce` on an array that can have one of
  two types no longer runs the code for the wrong type, which could crash Julia; `sum`, `vcat`
  and broadcasts were not affected. Check for `noinline_replaced_calls` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer copies a `Const` array on every call because the compiler merged addresses
  of fields of the struct that holds the array beside active data. The usual case is a function
  that checks several fields of a struct for overlap with the destination, with
  `Base.mightalias`, before it fills it: LLVM duplicates a branch and joins two copies of one
  field's address. Code that picks one of two fields at run time, `c ? s.a : s.b`, is covered
  too. A `Const` array used as temporary storage for differentiated values still raises
  `EnzymeRuntimeActivityError` where it did. Check for `constant_merged_addresses` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer copies a `Const` array on every call because the program compares it with
  the array it writes to, as in `out === W`. Base's `copyto!` from a lazy broadcast asks this for
  every array of the expression. Where the two are equal the compiler may use either in place
  of the other, and Enzyme then took the constant array for data that needs a derivative: on
  Julia 1.10 a constant array of 1,024 numbers cost 8 kB per gradient. A function that picks
  between the two itself, such as `dest = out === W ? W : out`, could also stop with
  `EnzymeRuntimeActivityError`, on Julia 1.12 too. This holds for `autodiff` where the `Const`
  arguments share no memory with the others; other calls can still do either. On Julia 1.12 a function
  that writes to `out` only where `W === out` holds can still stop with that error. A function
  that is given one empty array as both the `Const` and the differentiated argument, and then makes
  it longer and stores differentiated values in it, can now give a zero derivative instead of the
  error. Check for `constant_equal_pointers` with `Enzyme.has_dogfood_repair`.
- `autodiff` with `ReverseHolomorphic` no longer stops with `setfield!: const field ... cannot
  be changed` when a `Duplicated` argument is a mutable struct that declares a differentiated
  field `const`. Check for `holomorphic_const_fields` with `Enzyme.has_dogfood_repair`.
- The FAQ now says how to read the derivative of a `const` field from the shadow of a mutable
  struct. Julia assumes that such a field never changes, so reading it in the function that
  calls `autodiff` can silently return another value than the derivative Enzyme stored.
- Reverse no longer copies a `Const` array on every call because a function that Enzyme does
  not differentiate reads the tuple or object that holds the array beside active data. The
  usual case is code that fills an array from a lazy broadcast or a tuple of operands and first
  asks `Base.mightalias` whether one of them overlaps the destination: on Julia 1.10 a constant
  array of 1,024 numbers cost 8 kB per gradient. The same goes, on Julia 1.12 too, for a function
  of your own with an `EnzymeRules.inactive` or `EnzymeRules.inactive_noinl` rule that only reads
  its argument, such as a check of lengths. A `Const` array used as temporary storage for
  differentiated values still raises `EnzymeRuntimeActivityError` where it did. Check for
  `constant_inactive_reads` with `Enzyme.has_dogfood_repair`.
- `make_zero`, `make_zero!` and Reverse through `deepcopy` no longer crash when a package
  image holds their code for a mutable struct with a `const` or `@atomic` field. A package
  that calls them while it precompiles, or takes a gradient that needs such a shadow, stored
  the address at which Julia keeps those marks in that one process. The next process read the
  marks from that address: a segmentation fault in `isconst` or `isfieldatomic`. The cause is
  in Julia ([JuliaLang/julia#61590](https://github.com/JuliaLang/julia/issues/61590)): 1.10,
  1.12 and 1.13 before 1.13.3 have it. Code of your own that calls `Base.isconst` on a type
  the compiler knows can still fail there. Check for `image_field_marks` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer changes the caller's data, and Forward no longer returns a wrong
  derivative, when a function copies a `Const` array of arrays, as in `sum(sum, copy(W)) * x`
  with `W::Vector{Vector{Float64}}`. On Julia 1.12 the copy's shadow referred to the inner
  arrays of `W` itself: Reverse added adjoints to them, often beside a right gradient, and
  Forward read their numbers as tangents. On Julia 1.10 the shadow held null references and
  the derivative crashed, with runtime activity too. The inner arrays of the shadow are now
  zero-filled copies, which costs their memory on every call where Enzyme does not prove
  the copy constant. The same holds for `copyto!` between arrays of arrays.
  Enzyme 0.13.228 has the same defect.
  - If the function writes differentiated values into an inner array through the copy and
    reads them through `W` or another copy, `W` is temporary storage. That raises
    `EnzymeRuntimeActivityError`, as for other `Const` arrays; the gradient was wrong.
    Writing and reading through the same copy raises no error.
  - This holds too where `W` sits in a `Const` tuple or object, such as `Const((W, 1))`.
  - With runtime activity such a function still loses the derivative.
  - Check for `constant_reference_copies` with `Enzyme.has_dogfood_repair`.
- Reverse no longer copies a `Const` array on every call when a dotted expression combines it
  with an active value, such as `out .= W .* a[1]`, or `out .= W .* C` with a matrix type of
  your own for `C`. The array is only read, but Base's check whether it overlaps `out` can
  return a copy of it, which Enzyme took for data that needs a derivative. An expression that
  reads the array twice, such as `out .= W .* a[1] .+ W .* C`, could also stop with
  `EnzymeRuntimeActivityError`. A `Const` array used as temporary storage for differentiated
  values still raises that error. A call that passes one array as both the `Const` argument and the
  `Duplicated` destination, against the meaning of `Const`, now gets the same gradient on
  Julia 1.10 as on later versions and as a loop over the elements gives: without the part
  that flows through the `Const` argument. Check for `constant_broadcast_copies` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer copies a `Const` array on every call because the function reads it with
  `copyto!`. This happened when the array sat beside active data in a tuple or an object that
  is passed to a function Julia does not inline, such as one that concatenates columns into a
  buffer: a constant column of 1,024 numbers cost 8 kB per gradient. The elements have to be
  numbers or other data without references, such as tuples of numbers. A `Const` array used as
  temporary storage for differentiated values still raises `EnzymeRuntimeActivityError` where
  it did. Check for `constant_array_copies` with `Enzyme.has_dogfood_repair`.
- Forward and Reverse no longer lose an object that the differentiated function stores, inside a
  loop, into an older mutable object, when that loop also starts a garbage collection before
  the store. The collector was told of the reference too early, did not see it, and freed the
  object while it was still in use: a wrong value or derivative, a `TypeError`, or a crash.
  This repairs derivatives only. Julia 1.10 to 1.14 and a nightly of 1.15 compile the function
  itself with the same fault
  ([JuliaLang/julia#65995](https://github.com/JuliaLang/julia/issues/65995)), so calling it
  without Enzyme can still fail. Check for `loop_write_barriers` with
  `Enzyme.has_dogfood_repair`.
- Reverse no longer stops with `Illegal replace ficticious phi` for a comprehension with two
  `for` clauses over a view, such as `sum([d[i] * d[j] for i in 1:n for j in 1:i])` with
  `d = view(x, 1:n)`. This failed on `dogfood` since 22 December 2026, when it took over
  upstream libEnzyme changes. More generally, the reverse pass now keeps a number that it
  needs to rebuild the shadow of a tuple or struct, also when that number can be recomputed.
  Check for `recomputed_shadow_fields` with `Enzyme.has_dogfood_repair`.
- Reverse no longer crashes when another thread starts a garbage collection while a gradient
  runs a loop whose number of iterations is known only at its end, such as a `while` loop or a
  loop that returns early. The derivative keeps what such a loop needs in a cache that grows. A
  collection could see a cache it had just allocated before the smaller one was copied into it,
  and followed words that are not references: a segmentation fault in `gc_mark_obj8` or
  `gc_mark_obj16`, or `GC error (probable corruption)`. Most such caches come from a pool and
  were never affected. Check for `grown_tape_slots` with `Enzyme.has_dogfood_repair`.
- Reverse no longer returns `NaN` when a Cholesky factorization fails and the function then
  does not use the factor, such as one that calls `LAPACK.potrf!`, sees that it failed and
  returns something else. The factor has a zero adjoint there, which the reverse of `potrf!`
  divided by a pivot that was zero or `NaN`. The gradient through the factor is now zero, for
  real and complex matrices. A function that does use a failed factor gets what it got before:
  a gradient without meaning for a real matrix, often `NaN`, and a `PosDefException` for a
  complex one whose status reports the failure. Check for `failed_potrf_zero_adjoint` with
  `Enzyme.has_dogfood_repair`.
- Forward and Reverse no longer return a wrong derivative, without an error, when a `Const`
  array argument is temporary storage for differentiated values: the function fills the
  array with values that depend on a differentiated input and reads them back. They now
  raise `EnzymeRuntimeActivityError`, as for an array in a tuple or an object. Pass such an
  array as `Duplicated`. Enzyme without this change, registered releases included, returns
  the wrong derivative.
  - An array that is only read, only written or added into, read before it is overwritten,
    or filled with constant data raises no error.
  - Three kinds of functions are refused although their derivative was right: one that reads
    and overwrites the elements in the same loop, one that fills a part of the array and
    reads only another part, and one that has a helper fill the array with constant data, if
    the helper also gets a differentiated argument and the array is read outside of it.
  - With runtime activity nothing changes.

  Check for `constant_argument_storage` with `Enzyme.has_dogfood_repair`.

- Reverse no longer returns a wrong gradient, without an error, when a `Const` array in a
  plain tuple is temporary storage for differentiated values: a function takes `(A, x)`,
  writes values that depend on `x` into `A` and reads them back. The derivative of what it
  wrote was lost. It now raises `EnzymeRuntimeActivityError`, as for an array in an object.
  This includes arrays written through `view` or `vec`, a field of a struct in the tuple, a
  function with a custom rule, or the result of one. Pass such an array as `Duplicated`.
  - An array the function only reads raises no error and is not copied for it.
  - A function that reads the data of a `Const` array and then overwrites it is refused too,
    although its gradient was right. On Julia 1.12 it already was.

  Check for `constant_tuple_storage` with `Enzyme.has_dogfood_repair`.

- Two repairs for a `Const` array held beside active data in a tuple or an object.
  - A gradient could be wrong, without an error, when the array sat in an object and was
    temporary storage for differentiated values. This happened when it was written through
    `vec` or `reshape` on Julia 1.12 and later, or by a function with a custom rule, or was
    moved into the object from a tuple. `constant_object_fields`, below, brought this in.
    Such a gradient is right again, or raises the error it raised before.
  - On Julia 1.12 and later, `mul!` no longer gives a `Const` matrix a zero-filled copy on
    every gradient call when it reads the matrix from a tuple or an object. A 103×7 matrix
    cost 5,912 bytes per call in a tuple and now costs none, as on Julia 1.10.

  Check for `constant_matrix_products` with `Enzyme.has_dogfood_repair`.

- On Julia 1.10, a function can take scratch memory from C and give it back: a `Libc.free` of
  memory from `Libc.malloc`, `Libc.calloc` or `Libc.realloc`, or the same through `ccall`. Every
  derivative of such a function failed with `IllegalTypeAnalysisException`, and Reverse over
  `Libc.realloc` aborted the process with a failed assertion, also without a `free`. Before
  Julia 1.12 a `Ptr` is an integer in a `ccall`; Enzyme now passes these functions pointers.
  Julia 1.12 and 1.13 were not affected. Check for `c_allocation_pointers` with
  `Enzyme.has_dogfood_repair`.

- A `@noinline` function that moves floating-point data through a `Ptr{Cvoid}` or `Ptr{UInt8}`
  argument, such as a wrapper of `memcpy`, keeps its derivative. Enzyme took these arguments
  for constant because their element type holds no derivative, and returned a zero gradient
  without an error, in Reverse and in Forward mode. The caller now decides whether the data is
  active. Two kinds of function that counted as constant can fail with an error instead, as
  they already did with a `Ptr{Float64}` argument: one that copies floating-point data byte by
  byte (`IllegalTypeAnalysisException`), and one that hands active data to a C function Enzyme
  has no derivative for (`EnzymeNoDerivativeError`). A pointer that is loaded from a field or
  returned by a call still counts as constant. Check for `opaque_pointer_arguments` with
  `Enzyme.has_dogfood_repair`.

- A large record that holds many references no longer costs more by pointer than by
  value. Since `by_pointer_arguments` a derivative loaded the references of such a
  record from the copy on its caller's stack. Julia then rooted each of them again on
  every call, in the derivative and also in its caller. A gradient over a record of 31
  arrays took up to 222 more instructions than by value on Julia 1.10 (942 against 720),
  and one over 31 arrays and 16 numbers up to 164 more on 1.13.1 (952 against 788). The
  references are now arguments of their own, as they are by value, and only the rest of
  the record goes by pointer, if that is 128 bytes or more. Gradients are unchanged.
  Check for `by_pointer_references` with `Enzyme.has_dogfood_repair`.

- Reverse no longer returns a wrong derivative, or crashes with `free(): invalid size`, over a
  function that saves values in branches that exclude each other and then in a loop, when it
  is differentiated in two passes: a `@noinline` helper called in a loop, or any split
  Reverse. Since the libEnzyme build `e6ad205c`, values of such branches share a slot of the
  tape, but the notes on the loop caches after it kept their old slot numbers, so the
  reverse pass freed memory of the caller or read one cache as another. Gradients of such
  functions computed with that build should be recomputed. Check for `shared_tape_slots` with
  `Enzyme.has_dogfood_repair`.

- The first Reverse gradient of a large kernel no longer spends most of its time in
  activity analysis. Since the libEnzyme build `e6ad205c`, a search of the function's
  memory accesses that found an active load of a pointer was repeated after every new
  fact, and the number of searches grew with the square of the kernel's size. A search is
  now repeated only when the value or instruction that decided it is shown inactive. On a
  kernel of 40 records read back from local slots, the searches fell from 777,000 to
  1,300 and the first gradient from 37 s to 7 s. Of 21,195 analyses of libEnzyme's own
  test functions, 3 now keep some pointers active that need not be, all with every
  argument constant. That direction cannot lose a derivative. Check for
  `activity_search_causes` with `Enzyme.has_dogfood_repair`.

- Reverse and Forward keep the element type of an array reloaded from a stack slot, such as
  a cache a vararg method takes from its argument tuple at a run-time index
  (`caches[i][]`). libEnzyme lost that type at the reload. It then took an integer stored
  into the array for a pointer, although it may be the bits of a float, as in
  `dest[i] = reinterpret(Float64, reinterpret(UInt64, x) & mask)`. On Julia 1.10 this printed
  `Cannot deduce type of store ... assumed {[-1]:Pointer}`, copied the stored value into the
  shadow of the array and raised `EnzymeNoDerivativeError`. Enzyme now attaches the layout of
  the reloaded object where all writes into the slot store objects of one concrete type,
  also with runtime activity. Check for `slot_reload_layouts` with
  `Enzyme.has_dogfood_repair`.

- Reverse and Forward now use libEnzyme's own derivatives of the triangular BLAS
  routines `trsv` and `trsm`, and Forward also those of `trmv` and `trmm`. Forward
  with runtime activity uses the native BLAS derivatives too. This line had kept
  the slower fallback implementations for these calls, because the libEnzyme build
  it declared did not have the rules. Upstream made the same changes in #4292 and
  #4298. The derivatives are the same, except that Forward with runtime activity no
  longer raises `EnzymeNoDerivativeError` for a Cholesky factorization of a constant
  matrix whose shadow is the matrix itself.

- Fix a wrong Reverse gradient, given without an error, when a custom rule's reverse pass
  reads data of a `Const` mutable struct that the function itself does not read, such as
  the derivative values of an interpolation table, and a `Duplicated` argument shares that
  data and is written after the call. The aliasing check before the derivative covered
  only what the primal code reads, so the rule was told that nothing overwrites the data
  and reread it after the write. The check now covers everything the rule can reach.
  Check for `rule_const_reads` with `Enzyme.has_dogfood_repair`.

- Static Forward over Reverse through a product with the Q of an LQ or Hessenberg factorization
  held `Const`, such as `Q * x`, no longer raises `EnzymeRuntimeActivityError` on Julia 1.10
  with the message that constant data is used as temporary storage. Nothing was stored into Q.
  The check followed `nothing`, which the derivative merges with a field of Q on one branch and
  with other objects elsewhere, and took a store through one of those for a store into Q. It
  now leaves out objects without bytes, such as `nothing`. Check for `empty_object_storage`
  with `Enzyme.has_dogfood_repair`.

- On Julia 1.12 and 1.13, Reverse can now differentiate a gather of rows from a
  reshaped view when a helper takes the indices as a tuple. It could raise
  `IllegalTypeAnalysisException` by treating a dimension of the view as a
  pointer to the row indices. Check for `partial_argument_copies` with
  `Enzyme.has_dogfood_repair`.

  The same repair keeps a derivative that Reverse lost without an error on Julia 1.10
  and 1.12. A function takes a tuple or struct such as `(x, a, s)`, where `x` is an array
  or another field of 8 bytes and `a` and `s` are `Float32`. It passes `(x, a)` to a
  function that is not inlined, and uses `s` itself. The derivative for `s` was 0, or
  Reverse stopped with `EnzymeNoTypeError` or `IllegalTypeAnalysisException`. The function
  that gets `(x, a)` read it from the memory of `(x, a, s)`, where `s` lies in the padding
  of `(x, a)`. This came with the repair `argument_copies` and affected `dogfood` from
  `ab254d13` until `147e3f11`.

- On Julia 1.10, a Reverse gradient no longer allocates on each call of a `@noinline` method
  that collects its operands with `args::Vararg` and passes a `view` among them to another
  function, even on a branch that is not taken, such as
  `fits(c, args[1]) ? copyto!(c, args[1]) : copy(args[1])`. The method copies the view into
  the tuple `args` on the stack. The reverse pass needs what that call was given, so the copy
  and its shadow were made Julia objects: 128 bytes per call for two columns of a matrix. The
  method now reads the view it was passed, as a method that takes it as an argument of its own
  already did. Julia 1.12 and 1.13 did not allocate here. Check for `argument_copies` with
  `Enzyme.has_dogfood_repair`.

- On Julia 1.10, a Reverse gradient no longer allocates on each call of a `@noinline`
  method that collects its operands with `args::Vararg`, only to keep a number that is
  one of them, such as the divisor of a lazy broadcast. Where a bounds check can pass an
  operand to its error, the method keeps the operands in a tuple on the stack, and the
  reverse pass read the number again from there. For that the tuple was made a Julia
  object and kept in the tape: one 80-byte object per call in the reported program. The
  tape now holds the number, as it already did with `@inbounds`, with the method inlined,
  or with operands passed by position. An array that the reverse pass reads from the
  tuple is still read from there. Check for `forwarded_slot_fields` with
  `Enzyme.has_dogfood_repair`.

- Reverse no longer copies a `Const` array on every call because another call of the same
  non-inlined function passes active data in its place. On Julia 1.10, a vararg method that
  multiplies a `Const` matrix in one call and an active one in the next gave the constant
  matrix two zero-filled copies per gradient, and one where the operands came in a tuple
  passed by reference. The calls that pass constant data are now differentiated through a
  copy of the function. The array is still copied where the function hands it to a custom
  rule. A `Const` array used as temporary storage for differentiated values still raises
  `EnzymeRuntimeActivityError` where it did. Check for `constant_shared_callees` with
  `Enzyme.has_dogfood_repair`.

- Reverse no longer fails when a non-inlined function passes a number to a
  non-inlined callee whose reverse pass never reads it, such as a value the
  callee only subtracts. Since `ignored_call_primals` such a number is not
  taped, but the forward pass still hands it to the callee. Where that call had
  no side effect and its result was unused, the forward pass dropped the
  computation of the number all the same: a number from a call with a custom
  rule failed with "Illegal replace ficticious phi", one from a plain call
  aborted Julia with "calling with wrong number of arguments". Registered
  Enzyme was not affected. Check for `augmented_call_ignored_primals` with
  `Enzyme.has_dogfood_repair`.

- The native build now also carries the weekly merge of upstream libEnzyme
  (`78e9f214`). Forward over Reverse through `mul!(C, A, B, α, β)` with an active
  `β` gives the whole Hessian-vector product, where it raised
  `EnzymeNoDerivativeError`. Reverse of a complex packed matrix-vector product
  (`spmv`, `ComplexF64`) is differentiated, where it aborted Julia 1.10 and failed
  to compile on later versions. The reverse pass no longer keeps the shadow of a
  GC allocation only to free it (EnzymeAD/Enzyme#4104).
- A direct `llvm.pow` call, and C or C++ `pow` through the Enzyme plugin, now
  also give a zero derivative in the base for a zero exponent, at a zero or NaN
  base too. These reach libEnzyme's native `pow` rule instead of the Julia one
  below, and that rule computed `y * pow(x, y - 1)`, which is `0 * Inf = NaN` at
  `x = 0`. It now selects zero for a zero exponent, as its integer `powi` rule
  already did. Check for `native_pow_zero_exponent` with
  `Enzyme.has_dogfood_repair`.

- Type analysis keeps the float type of a select between a floating-point value
  and a constant that may be anything (`0.0`, `undef`, an all-zero vector), as it
  already did for a phi of the same values. On Julia 1.10, `max(x, 0.0)` and
  `min(x, 0.0)` compile to such a select, testing the sign bit of `x` rather than
  comparing `x` with `0.0`; `ifelse(c, x, 0.0)` does on every version. Stored into
  an array whose element type type analysis had lost, such as a cache slot reloaded
  through a stack slot in a large non-allocating kernel, it printed `Cannot deduce
  type of store ... assumed {[-1]:Float@double}`. The derivative was already right,
  since the assumed type was the right one. Check for `float_select_types` with
  `Enzyme.has_dogfood_repair`.

- Reverse no longer fails with `KeyError: key "augmented_julia_..._shared_0" not found` over a
  function that calls itself around a `@noinline` function, such as a recursion over rows that
  fills one row per level. The first gradient threw while it compiled. Enzyme can give up its
  first attempt at the shared derivative of such a function, and it then erased all functions
  that attempt had added. The finished derivative of the inner function was among them, and the
  second attempt still looked it up by name. Enzyme now keeps it, so it is also made only once.
  The same error met a `@noinline` function that calls another one and gets no shared derivative
  because its types cannot all be deduced without its caller.
  Check for `shared_callee_in_recursion` with `Enzyme.has_dogfood_repair`.

- A Reverse gradient no longer allocates for a `view`, or another immutable that
  Julia passes by reference, that one `@noinline` function gives another when the
  reverse pass does not read it. The outer function allocated the record and its
  shadow on every call: two 48-byte objects for a `view` of a vector on Julia 1.10,
  two 16-byte ones on Julia 1.12 and later, and more with more such arguments. Both
  now stay on the stack, as they already did with either function inlined. A record
  that the reverse pass reads stays an object. Check for `unread_call_records` with
  `Enzyme.has_dogfood_repair`.

- Reduce first-call compilation time for a large combined Reverse derivative, such as the
  gradient of a function with hundreds of separate statements or loops. The reverse sweep
  needs values from the start of the forward sweep, such as array addresses, lengths and
  cache addresses. LLVM tried to keep all of them in registers across the whole function,
  and the time that took grew with the square of its size. Enzyme now keeps such values in
  stack slots, in functions large enough for this to matter. Gradients are unchanged. A
  warm gradient of such a function runs about 2% more instructions.
  Check for `distant_value_slots` with `Enzyme.has_dogfood_repair`.

- When compiling a large Reverse gradient, LLVM can spend much of the first call
  walking the whole function once for each scalar adjoint. Enzyme now moves the
  initial zero for each private scalar adjoint closer to its uses. Outside loops
  it moves the zero to a place that runs once before the first use. For an
  adjoint that a single block reads and writes, and sets back to zero at the end,
  it moves the zero to the top of that block, also inside a loop. Before that it
  merges each chain of blocks that only follow one another, as the reverse pass
  of bounds-checked code is, so that an adjoint written in one of them and read
  in the next counts as used by one block. This applies to derivatives with at
  least 2,048 such adjoints, however few basic blocks they have: one long block
  with 8,000 adjoints took 4.2 s to promote and takes 0.4 s.
  Check for `adjoint_slots` with `Enzyme.has_dogfood_repair`; `adjoint_block_chains`
  says that the loop-block step, the merging of chains and the threshold without
  a block count are present.

- A derivative now takes an inline argument of 128 bytes or more by pointer to a copy on
  the caller's stack. `autodiff(Reverse, Const(c), Active, Active(x))` used to pass an
  immutable callable `c` by value, with a load and a store for each of its words on every
  call, also for fields the derivative never reads. With 3,656 unread bytes, a gradient on
  Julia 1.10 took 945 instructions and now takes 250. Compiling the call was slow for a
  much larger record, and no longer is: the first gradient over a 32 KB record read from a
  field took 39 seconds and now takes less than 0.1. The copy remains, so the cost of a
  call still grows with the size of the record, but more slowly. Smaller arguments are
  passed as before, and so are records that hold references on Julia 1.12 and 1.13.0,
  where `unsafe_store!` does not store them correctly. Check for `by_pointer_arguments`
  with `Enzyme.has_dogfood_repair`.

- A `Const` array held beside active data in an object on the heap no longer gets a
  zero-filled copy on every gradient call. `Ref((A, transpose(x)))` passed to a function
  that is not inlined cost one copy of `A` per call, 35,568 bytes for a 103×43 matrix. It
  now costs 64 bytes at any size, the `Ref` and its shadow. This holds while the function
  only reads `A` through the object, and nothing it calls can keep the object. Otherwise
  the copy stays, as does the error for a `Const` array used as temporary storage for
  differentiated values. Check for
  `constant_object_fields` with `Enzyme.has_dogfood_repair`.

- The derivative of `x^y` in `x` is now zero when `y` is a `Float64` or `Float32`
  zero, also at a zero or NaN base. Julia gives `x^0.0 == 1` for every `x`, but the
  rule computed `0 * x^(-1)`, which is `0 * Inf = NaN` at `x = 0`, in Forward and
  Reverse. A survival weight such as `(1 - a) .^ lags` with `lags = [0.0, 1.0, ...]`
  therefore gave a NaN gradient at `a = 1`, although its value and the slopes on
  both sides were finite. An integer exponent already gave zero, and `@fastmath`
  powers call the same rule. A direct `llvm.pow` call reaches the native
  libEnzyme rule instead (above). Check for `pow_zero_exponent` with
  `Enzyme.has_dogfood_repair`.

- On Julia 1.12 and later, combined Reverse can pass a view's existing garbage
  collection root to a call that would otherwise receive its own copy
  (`forwarded_argument_roots`). A helper that concatenates a view and a vector
  into a reusable buffer used to allocate two 16-byte objects on Julia 1.13.1
  even when both fallback calls to `vcat` were skipped. Its warmed gradient now
  allocates zero bytes on that path. The fallbacks still return fresh vectors.

- Speed up the first Reverse call when a loop over reusable buffers gets
  its length from many broadcast inputs. Enzyme can reuse the length that
  the forward pass computed. Check for `available_loop_bounds` with
  `Enzyme.has_dogfood_repair`.
- Reduce first-call compilation time for derivatives that build a wide
  record, such as a helper returning a large tape or many adjoints.
  Check for `wide_struct_sccp` with `Enzyme.has_dogfood_repair`.

- A Reverse gradient call now borrows a workspace for its spare caches and gives it up when
  it returns. Both pools of Reverse caches (`thread_tape_pool` for native memory below 8 MiB,
  `tracked_tape_pool` for caches of Julia references) kept what gradients gave back in one
  part per thread, each behind a lock. A task can give a cache back on another thread than
  the one it took it on, so a part saw other threads, and a block had to find its way back
  to the part that handed it out. A workspace belongs to one gradient call from its first
  cache to its return, on whichever threads its task runs: no lock is taken, no cache passes
  between threads, and the parts, their locks and their padding are gone. The limits (1 GiB
  and 256 MiB) and `tape_pool_limit!`, `tracked_tape_pool_limit!` and their `_stats` are as
  before; blocks of at least 8 MiB stay in the list all tasks share.

  The two repairs of the parts below stay in force by other means. A workspace has no table
  of the blocks it lent (`exact_tape_loans`): it counts by size class what its own gradient
  call took, starts again with the next call, and keeps a block only in place of one of the
  same class, so blocks that the C library allocated or freed do not pile up. And what two
  workspaces write for each cache lies on separate 64-byte cache lines, as
  `padded_tape_shards` arranged for the parts.

  The derivative can borrow with the first cache it takes, in the same call, and give the
  workspace up with one store before it returns. If a helper can take the first cache,
  a combined derivative can now borrow just before calling that helper. Paths around all
  such calls and allocations leave the workspace alone. A loop or a join still borrows
  at most once. Enzyme keeps entry at the start when it cannot trace a borrowing helper's
  callers or when every returning path reaches a possible borrower and a helper can be
  first. Check for `lazy_tape_scope` with `Enzyme.has_dogfood_repair`.

  This is for robustness, not for speed. With one, two and four tasks taking gradients at
  once on four threads, a gradient takes the same time as with the parts per thread, to
  within 2%: 113 ns with one cache of 8 numbers, 6.4 µs with one of 512, 3.2 µs with 64
  caches (Julia 1.10.12, Ryzen 9 9950X, six processes per build in rotating order). One case
  differs by more: with four tasks the smallest of these gradients takes 114 instead of
  120 ns.

  Four things behave differently:
  - A gradient that throws does not give its workspace up. The task keeps it, and its caches
    stay pooled there, until its next gradient that starts at the same place on its stack or
    above, or until the task ends.
  - A request of at least 64 KiB that the workspace cannot serve calls `malloc`. It no
    longer takes a block that a gradient on another thread gave back.
  - A limit of `0`, or a lowered limit that the pool exceeds, empties at once the workspaces
    that no task holds and the one of the task that lowers it. A workspace that another task
    holds gives up what is beyond the limit when that task's next derivative borrows it, or
    when another gradient takes the workspace after the task has ended.
  - The first call of a split derivative makes its task keep a workspace, which the task
    gives up with its next combined gradient or when it ends.

  `Enzyme.has_dogfood_repair(:tape_workspaces)` reports this repair; the tests are in
  `test/tape_pool.jl` and `test/tracked_tape_pool.jl`.

- Remove repeated floating-point tests from local helpers when a guard
  at their only call proves the result. For example, a positive scale
  checked by the caller rules out a zero scale inside a separate reverse
  loop. Check for `guarded_call_comparisons` with `Enzyme.has_dogfood_repair`.

- Move repeated singleton checks out of small broadcast loops when all
  inputs use the row index. One fallback loop still handles every mix of
  singleton and full inputs. Check for `full_index_loops` with
  `Enzyme.has_dogfood_repair`.

- Let LLVM load a gradient array's address once before a reverse loop
  when the caller passes a private stack record to a local helper.
  Check for `private_stack_arguments` with `Enzyme.has_dogfood_repair`.

- Avoid allocating a tape for each recursive call when Reverse differentiates
  a loop that repeatedly sums a view of a reused buffer. Julia still groups
  the additions in its usual pairwise order. Check for
  `recursive_array_arguments` with `Enzyme.has_dogfood_repair`.

- Speed up Reverse compilation when a product has distant uses in
  branches without loops. The compiler can now share searches for paths
  that skip all uses, even across a wide branch. This covers any three
  use blocks and some larger sets. The derivative rules stay the same.
  Check for `acyclic_bypass_analysis` with `Enzyme.has_dogfood_repair`.

- Speed up Reverse compilation when a wide branch feeds several joins.
  The compiler can reuse paths through unchanged parts of the branch,
  even when the uses of a product are far apart. The derivative rules stay
  the same. Check for `gap_bypass_analysis` with `Enzyme.has_dogfood_repair`.

- Keep Reverse compilation searches local when checking whether a path skips
  every use of a product. A wide branch that joins before the products no
  longer disables sharing later in the function. Derivative rules are
  unchanged. Check for `regional_bypass_analysis` with
  `Enzyme.has_dogfood_repair`.

- Separate the counters and locks of neighbouring threads in the two pools of
  Reverse caches. They used to share 64-byte cache lines, so independent workers
  could slow each other down on every cache access. In a four-thread benchmark
  of the native pool, the slowest worker took 22 ns per take and return, down
  from 39 ns. The same layout change applies to the pool of Julia references.
  Check for `padded_tape_shards` with `Enzyme.has_dogfood_repair`.

- Track the addresses of small native Reverse caches lent to a gradient. Counting
  blocks by size allowed a thread to keep another thread's block while its own
  was still in use. Returning blocks on different threads could then fill the
  pool with blocks the next call would never use. A return now checks the
  address before locking another thread's part of the pool. In a benchmark
  with 32 parts and two busy workers, returning a block to the last part took
  69 ns, down from 1.85 µs. A local take and return on a single worker cost
  about 4% more. These are measurements of the pool alone.
  Check for `exact_tape_loans` with `Enzyme.has_dogfood_repair`. Both repairs
  have regression tests in `test/tape_pool.jl`.

- Combined Reverse now looks up a derivative's storage check once per
  call. When a read plan selects only some fields of a `Const` argument,
  the inline check skips comparisons for the other fields. It still checks
  the current buffers on every call that relies on disjoint storage.
  `Enzyme.has_dogfood_repair(:disjoint_check_lookup)` identifies this change.
  See `test/inline_const_reads.jl` and `test/const_origin_writes.jl`.

- Reverse can reuse an outer loop's cache when it stores a newly allocated
  inner cache. Enzyme supplies the write barrier that a reused object needs.
  It also recognizes barriers for records whose fields pass separately
  through a loop exit. Check `Enzyme.has_dogfood_repair(:nested_cache_barriers)`.

- Reverse avoids two zero-filled copies of a `Const` matrix reloaded from
  a tuple for a matrix product on Julia 1.10. A BLAS call may keep the
  matrix alive as a GC root while reading its data through a separate
  pointer. Enzyme checks the access mode of each argument independently.
  `Enzyme.has_dogfood_repair(:constant_blas_roots)` identifies this change.

- Reverse can avoid saving a tuple and its shadow on the heap when a
  fallback branch concatenates numbers and dense vectors or their views.
  For example, a function that uses `vcat(scalar, view)` only when its
  output buffer is too small can reuse a large enough buffer without
  these two allocations. Check `Enzyme.has_dogfood_repair(:scalar_vector_vcat)`.

- Combined Reverse avoids repeating a storage check that visits many small
  objects in `Const` arguments. After a successful scan of more than 64 objects
  averaging less than 128 bytes per visit, it uses the ordinary derivative
  for that call and later calls of the same derivative. A large array in the
  same scan can still make it worthwhile to avoid a copy.
  `Enzyme.has_dogfood_repair(:const_walk_cost)` reports this change.
  See `test/inline_const_reads.jl`.

- Reverse can read a field of a tuple or named tuple directly from its shadow
  when the index is known only at run time and the fields need no separate
  gradient accumulators. For example, on Julia 1.10, concatenating a view of
  a custom vector with a dense vector no longer boxes the tuple index or
  dispatches to `idx_jl_getfield_aug` in the copy loop.
  `Enzyme.has_dogfood_repair(:tuple_field_shadows)` reports this repair.
  See `test/tuple_field_layouts.jl`.

- Reverse now reuses the search for skipped uses when branches repeatedly
  share successors. On a two-block-wide ladder this analysis takes at most
  log-linear time and linear space. Wider graphs can still require a search
  per product. The zero-adjoint rules are unchanged.
  `Enzyme.has_dogfood_repair(:layered_bypass_analysis)` identifies this
  optimization in libEnzyme build `9b8b5ff1`.

- Reverse can compile faster when many products are computed before a long
  series of branches. libEnzyme now shares the search for paths that skip
  every use of a product. On a chain of diamonds, the analysis takes at most
  log-linear time and linear space. Graphs with shared branch targets can
  still require a search per product. The rules for zero adjoints and IEEE
  arithmetic are unchanged. `Enzyme.has_dogfood_repair(:shared_bypass_analysis)`
  identifies this optimization in libEnzyme build `53267023`.

- When several cases of a switch lead to the same block, Reverse now counts the
  contribution of a value selected there only once. This can occur for a singleton
  array when a partial overwrite precedes a sum. The two-reader example in
  `test/fresh_buffer_cache.jl` then gave the scratch reader's contribution twice
  even with the original element saved.
  `Enzyme.has_dogfood_repair(:repeated_switch_edges)` reports this repair.

- Reverse could silently use the wrong values when a call read a local array and its
  caller later overwrote it. For example, with `x` passed as `Const`, a non-inlined
  sum of squared distances from `m` to `fill(3.0, length(x))` could differentiate as
  if the array already held the zeros written after the call. libEnzyme
  now checks that the reader's inactive pointers actually come from checked inputs
  before using their disjointness to ignore a later write. A call that passes such
  a local array compiles its own derivative of the reader instead of sharing one
  with other callers. A tuple holding a `Const` struct beside an active array is
  checked field by field, so the struct's references still count as checked.
  `Enzyme.has_dogfood_repair(:scratch_reader_overwrite)` reports this repair.
  See `test/fresh_buffer_cache.jl` for the one- and two-reader cases.

- Reverse can now remove redundant comparisons even when a loop's only math
  call has moved outside it. For example, when a sum runs only for `s > 0`
  and computes `log(s)` once before the loop, the reverse loop can still
  drop a repeated `s == 0` test. Enzyme also asks LLVM to delete empty
  reverse loops before it decides which loops to specialize.
  `Enzyme.has_dogfood_repair(:guarded_reverse_comparisons)` reports this repair.
  The tests are in `test/invariant_branch_unswitching.jl`.

- Reverse can now specialize more loops on conditions that stay the same
  across rows. For example, when a sum runs only for `s > 0`, Enzyme removes
  a redundant `s == 0` test before LLVM makes copies of the loop. On Julia
  1.10 this can move the choice between a single value and a vector of values
  out of the reverse loop even when the sum is inlined.
  `Enzyme.has_dogfood_repair(:guarded_loop_comparisons)` reports this repair.
  The tests are in `test/invariant_branch_unswitching.jl`.

- Combined Reverse can avoid saving a matrix of values or indices when a
  later helper fills an array by calling another function. Enzyme checks
  which arrays the helper writes and whether they share storage with the
  `Const` inputs. It can also trace an index vector passed together with
  a computed range to a small loop helper. Overlapping inputs still use
  the ordinary derivative.
  `Enzyme.has_dogfood_repair(:array_writes)` reports this repair.
  The tests are in `test/array_writes.jl`.

- On Julia 1.10, Reverse could reject the integer addition that indexes a view
  when `vcat` combined a view of a custom vector with a dense vector. Enzyme
  now uses the layout of a tuple field where a type check identifies the field's
  concrete type. This lets it recognize the view's offset as an integer.
  `Enzyme.has_dogfood_repair(:tuple_field_layouts)` reports this repair.
  The tests are in `test/tuple_field_layouts.jl`.

- Ordinary Reverse no longer returns `NaN` when one path skips several uses of a
  product, each behind its own guard, and the product has an infinite factor. An
  example is a truncated log density summed over observations whose upper bound is
  `Inf`: two arms read `upper * rate`, and each read is guarded by `upper == Inf`.
  LLVM computes the product ahead of all the arms. When none ran, its zero adjoint
  multiplied the infinite bound. Zero protection already covered a product when one
  branch could skip all of its uses. It now also covers uses in separate arms whenever
  some returning path avoids all of them. A product read on every returning path keeps
  IEEE arithmetic, as before. `Enzyme.has_dogfood_repair(:bypassed_use_adjoints)`
  reports this repair; the tests are in `test/bypassed_use_adjoints.jl`. The same
  analysis now decides each value once, after all of its users, instead of again for
  every user that became protected, so a value with 8,000 protected users costs
  0.25 s instead of 3.8 s. libEnzyme build `5179460b` is the previously declared
  `2d161fc4` plus these two changes.

- Combined Reverse now skips compiling a second derivative when the first
  call already exceeds the disjointness check's budget on the non-`Const`
  arguments alone. The read plan can still skip unused `Const` fields.
  Repair `disjoint_compile_budget` is covered by `test/const_origin_writes.jl`.

- Static Reverse could raise `EnzymeRuntimeActivityError` when a variadic function
  packed a constant named tuple containing an array and a scalar beside active
  arguments. On Julia 1.12 and later, Enzyme now skips the unused array slot
  when copying the inline data. Julia passes the array reference separately.

- On Julia 1.10 and 1.12 or later, Reverse now uses the inferred argument
  types for calls such as `deepcopy(x)` on a float when the primal uses `@nospecialize`
  and the call has a reverse rule and only isbits arguments. This avoids
  differentiating the copy at run time. Repair `isbits_rule_invokes` is
  covered by `test/specialized_invokes.jl`.

- On Julia 1.10, nested calls to a generated method through a variadic
  wrapper can now keep their argument types when the wrapper forwards a
  different callable. Previously, inference could widen the trailing
  arguments to `Vararg{Any}`, forcing Reverse to differentiate calls at
  run time. Repair `forwarded_argument_inference` is covered by
  `test/inference_recursion.jl`.

- Reverse through a mixed-activity site whose inactive operand holds an LLVM array or
  vector, such as a closure that captures a tuple, no longer fails inside the
  mixed-activity handler with `MethodError: no method matching holds_pointer(::Type{Any})`.
  From dogfood `1406ce73` through `3d9a588f`, the check of whether such a site can expose
  written `Const` memory, and the compile-time read plan of the disjointness check (both
  part of the `const_origin_pointer_writes` entry below), read the element type of an LLVM
  array or vector through `Base.eltype`, which LLVM.jl 10 does not define for LLVM types.
  `4fffc63c`, which dogfood carries from `6b3ce28d`, reads it through `element_type` and
  `read_plan_array_eltype`. ReactiveKernels' native ODE gradient through a right-hand side
  that captures an active named tuple beside an integer table failed this way with both
  FBDF and DP5. `test/const_origin_writes.jl` covers these sites, and
  `Enzyme.has_dogfood_repair(:mixed_site_array_elements)` reports the repair.

- Compiling a Reverse derivative of a large function can be faster when many
  calls precede writes through array data pointers. Enzyme now traces the
  source of each loaded pointer once and checks separately which calls could
  have read the data. A later write still makes Enzyme save the old values
  for any call that needs them in reverse.

- On Julia 1.10, Reverse could raise `IllegalTypeAnalysisException` when a comparison
  filled a cached `Matrix{Bool}` or returned a fresh `BitMatrix`. The two arrays store
  their entries differently. When the branch that chose the array runs again to send
  each reference to its own reader, Enzyme now keeps the two layouts separate.
  `Enzyme.has_dogfood_repair(:forwarded_references)` reports this repair. The tests
  are in `test/forwarded_references.jl`.
- Generated derivatives with many calls to the same math function can share its body
  again. Copying all the branches of `exp` into hundreds of loops made LLVM spend
  much longer assigning registers on the first gradient. After differentiation,
  Enzyme now estimates how many instructions inlining known math functions would
  add to each caller. If the total exceeds 2,048 instructions, Enzyme spends that
  budget on loops, starting with the deepest. Calls at the same depth must fit
  together. This lets a small inner loop inline `exp` even in a large derivative
  while keeping the limit across generated columns.
  `Enzyme.has_dogfood_repair(:known_math_loop_budget)` reports this refinement.
  See `test/known_math_inline_budget.jl`.
- On Julia 1.10, the Reverse derivative of code that grows a vector read from a place that
  can also hold other types no longer dispatches and boxes at run time for the grow. An
  example is `resize!`, `push!` or `append!` of a buffer kept in a
  `Ref{Union{Nothing, Vector{Float64}}}`, after the code has checked that it is not
  `nothing`. The grow calls helpers that keep the vector's derivative storage
  (`array_grow_storage_adjoints`), and it called them directly only where the place's type was
  one vector type, so each such grow made two dynamic calls and boxed three integers, also
  where the vector did not have to move. Only a vector can grow, so the rule now takes the
  vector type out of the place's type. Where more than one is left (`Union{Vector{Float32},
  Vector{Float64}}`) or the place says nothing (`Any`), it calls the helpers compiled for any
  vector. The derivatives were right before and do not change. Where another derivative
  differentiates this one, such as Forward over Reverse, it gets a variant of this one that
  makes the dynamic calls for these places, as before.
  `Enzyme.has_dogfood_repair(:array_grow_dispatch_free_slots)` reports this repair; the tests
  are in `test/array_grow_storage.jl`.
- The pool of a Reverse gradient's native caches below 8 MiB no longer fills with small
  blocks that no gradient takes back, and memory no longer grows once it is full. Each
  thread's part kept every block freed on its thread, so when a gradient's tasks took caches
  on one thread and freed them on another, the first thread called `malloc` for every cache
  while the second kept the blocks. The pool grew by hundreds of thousands of blocks a second
  until it held its limit (1 GiB) in tens of millions of blocks of 16 to 48 bytes. From then
  on each block given back freed one of the largest other class to make room, and a large
  block given back freed small ones one at a time until it fitted, so the set of blocks the
  pool kept moved through glibc's heap, which grew around them by about 1 GiB every 20
  seconds; only a full garbage collection gave the memory back. Now a part keeps a block
  only in place of a block of its class that it handed out and that has not come back. A
  block freed on another thread goes back to the part that handed it out, a block no part
  handed out is freed, and a full pool frees the block it is given instead of other blocks.
  A request of at least 64 KiB that its thread's part cannot serve takes a block from
  another thread's part, as the pool of Julia references does. In a synthetic load of four
  threads whose caches are freed by tasks on other threads, memory peaks at 1.7 GiB, against
  2.9 GiB before and 2.0 GiB with the pool off. With 200 blocks per gradient that the pool did
  not hand out, it peaks at 1.6 GiB, against 8.6 GiB before and 1.6 GiB with the pool off. A
  `malloc` and `free` pair through the pool costs 12.1 to 12.5 ns on one thread, against 11.8
  to 12.2 ns before.
  `Enzyme.has_dogfood_repair(:lent_tape_blocks)` reports this repair; the tests are in
  `test/tape_pool.jl`.
- Forward and Reverse now differentiate products of a `Float64` coefficient
  and `Int128` array elements, including sums with bounds checking enabled.
  Enzyme treats `Float64(::Int128)` as inactive instead of inferring conflicting
  integer and floating-point types for the bits Julia uses to build the result.

- An error raised inside libEnzyme while it makes the shared Reverse derivative of a
  `@noinline` callee no longer aborts the process. For example, an
  `IllegalTypeAnalysisException` in a callee of that callee used to abort with libEnzyme's
  assertion `AssertingReplacingVH::deleted()`: the Julia exception jumps over libEnzyme's
  cleanup, so its value handles stay on the functions it was making, and erasing those
  functions in order to differentiate the callee with its caller deleted values that still
  had handles. Now those functions stay in the module, and the error fails the compilation
  as it would without shared derivatives. Nothing is cached, so the next attempt fails the
  same way. Errors raised by the shared-callee code after libEnzyme has returned still
  decline the shared derivative as before. Repair `shared_callee_unwound_errors`, with a
  regression in `test/shared_callee_derivatives.jl`.
- Reverse through a call that inference splits over methods returning different types of
  number, such as one returning `Float64` and one `Float32`, no longer raises
  `IllegalTypeAnalysisException`. Julia returns such a `Union{Float32, Float64}` unboxed:
  both members go through one payload slot, which each path writes and reads as its own
  type, and libEnzyme's type analysis, which does not tell the paths apart, found a `float`
  and a `double` in the same place. On Julia 1.13, which inlines the call, GVN also rereads
  the slot as a `Float64` right after the `Float32` path stores into it; that load is now
  read one member at a time, as `simplify_conditioned_selects!` already does for other
  numbers. On Julia 1.10 to 1.12 the slot is the call's return buffer, which the callee
  writes and its callers read. Enzyme now gives each member its own offset in it: in the
  function that returns the union, in each caller's stack slot and in Enzyme's own copies.
  An access belongs to the member that the returned type index guards it with or selects
  its value for. Where Julia 1.10 falls back to dynamic dispatch and returns the result
  boxed, the function first copies a member's box into that member's offset, behind a test
  of the box's type, which libEnzyme types apart since repair `boxed_union_layouts`. Where
  Julia 1.10 copies a `Float16` member into the slot through a stack slot of its own, which
  LLVM reads back as a `float` to keep its low 16 bits, the copy now uses the stored value.
  Where members of one size, such as `Float64` and `Int64`, share one store that LLVM
  merged, it is split back into one store per member. On Julia 1.13 such members never reach
  memory: their bits meet in a PHI, which the `Float64` arm reads through arithmetic such as
  the `+ zero(x)` of `f(x) + zero(x)`. `simplify_conditioned_selects!` now specializes
  operations that cannot trap, as well as casts, for the arm a select picks. Repair
  `split_union_float_returns`; the test is `test/split_union_float_returns.jl`, which also
  covers three float members and a `Union{Float64, Int64}`.
- On Julia 1.10, Reverse of a `@simd ivdep` loop that uses a value from outside the loop, such
  as the bias in `y[i, j] = tanh_fast(x[i, j] + b[j])`, vectorizes. The reverse loop sums into
  the adjoint of `b[j]`. LLVM could not vectorize that sum, because nothing told it that `@simd`
  lets the sum be reordered, and because it read `b[j]`, and updated its shadow, in every
  iteration. The loop stayed scalar, where the zero tests of the repair `select_strong_zero`, one
  per product of a guarded expression such as `tanh_fast`, made it about three times as slow as
  with registered Enzyme. Lux layers run such a loop for every bias, in place, with `x` and `y`
  two arrays over one buffer. Enzyme now reads `b[j]` once before an `ivdep` loop, and tells
  libEnzyme which loops `@simd` marked. libEnzyme declares the reverse of an `ivdep` loop
  parallel when each iteration reads its own elements, so that LLVM no longer runs it scalar
  behind a check that the adjoints of `x` and `y` do not overlap. The zero tests are unchanged. A
  loop without `@simd` keeps the order of its sums and stays scalar. From Julia 1.11 on, the
  reverse loop reads the data pointer of an argument's shadow from the shadow array in every
  iteration, so it still stays scalar there.
  Repair `simd_loop_adjoint_sums`; the tests are in `test/simd_loop_adjoint_sums.jl` and
  libEnzyme's `test/Enzyme/ReverseMode/adjoint-simd-loop-sum.ll` and
  `test/Enzyme/ReverseMode/parallel-loop-reverse.ll`.

  libEnzyme build `f281abbb` is `1760b5a2` plus this repair.

- On Julia 1.13 a Reverse derivative that sums over the columns of a matrix of more than 16 rows
  shares the derivative of `Base.mapreduce_impl` again (repair `shared_callee_derivatives`),
  instead of differentiating it with each caller. Since `shared_callee_declared_types`, the
  types Julia declares for the arguments of that function, which calls itself, gave its
  augmented forward pass a tape of a type only its own module knows, and such a derivative is
  never shared. Gradients were right, but each caller compiled its own copy, and
  `test/shared_callee_derivatives.jl` failed its reuse check for `sc_column_sum` there, which
  ended the file before its later test sets ran. A callee in that case is now made once more
  without the declared types, as before that repair, and kept only if libEnzyme types all of
  its code. `Enzyme.has_dogfood_repair(:shared_callee_self_tape)` reports this repair; the
  test is in `test/shared_callee_derivatives.jl`.
- Static Reverse of C or C++ through the clang or `opt` plugin stopped with
  `Illegal updateAnalysis` in more programs of the kind `guarded_induction_offsets` repaired: a
  loop that reads an element only past its first iteration, in an array stored behind a header
  in the same allocation. That repair found a guard only on the single path into the read, and
  only in a conditional branch. Enzyme now also finds one that LLVM repeated on each of several
  paths, one whose conditions are merged before the branch, and a `switch` on the index. The
  first arises where a loop that frees temporaries runs before
  `out[i - 1] = i == 1 ? x[0] : out[i - 2] + ...`, at `-O2` and above; the last, where the
  expression tests several indices (`i == 1 ? a : i == 2 ? b : ...`). Type analysis follows every
  path back from the read through the iteration, and rules out an index value that no path
  allows. An address that LLVM computes ahead of its guard is typed as before. Julia code goes
  through the same type analysis, in which only such a guarded address is typed differently.
  Repair `guarded_induction_paths`; the test is libEnzyme's
  `test/TypeAnalysis/guarded_induction_paths.ll`. libEnzyme build `1760b5a2` is `9e85705d`
  plus this repair.
- A custom rule whose `augmented_primal` returns a union of tapes of which some are
  objects, such as `(2.0, UInt64(1))` on one branch and `[3.0]` on another, no longer gives a
  wrong gradient. Enzyme passed the tape to the reverse rule as the isbits member alone,
  while the forward pass had stored it boxed. The reverse rule then read the box pointer as
  that member: in the test the rule's part of the gradient was lost without an error (4.0
  rather than 8.0). Where the member is passed by value it failed with "Illegal calling
  convention fixup". `Enzyme.pmap` met the second case for a body with a loop of its own,
  beside a task the caller spawned: its rule cannot tell at compile time whether its tapes go
  in a `Vector` or in malloc'd memory. Now the reverse rule takes the union boxed.
  `Enzyme.has_dogfood_repair(:mixed_union_rule_tape)` reports this repair; the tests are in
  `test/small_typetag_boxes.jl` and `test/threads.jl`.
- Reverse no longer loses gradient updates in Julia 1.12 and later started without thread
  flags, when a function runs a task beside its caller, as in
  `t = Threads.@spawn g(x); f(x) + fetch(t)`. Such a session has one thread in the default
  pool and one in the interactive pool. The second runs the main task, so a spawned task
  runs beside it, but Enzyme counted only the default pool (`Threads.nthreads()`, 1) and
  added into shadow memory with plain updates. No error was raised, and
  `set_atomic_add(Reverse, true)` did not help, since the body of a task is compiled with the
  default. Now the threads of both pools count, for a derivative compiled in the session, for
  the one it takes from a package image, and in `Enzyme.pmap`. Every CPU derivative in such a
  session therefore accumulates atomically by default, as it does with `--threads=2`, and can
  be slower than before. `--threads=1`, which starts a single thread, and
  `set_atomic_add(Reverse, false)` keep plain updates.
  `Enzyme.has_dogfood_repair(:thread_pools_atomic_add)` reports this repair; the tests are in
  `test/thread_pools.jl` and `test/precompile.jl`.
- `set_atomic_add(Reverse, false)` no longer returns a wrong gradient when one function
  reached through dynamic dispatch starts a task and another waits for it, as in
  `t = Base.invokelatest(start, x); s = work(x); s + Base.invokelatest(finish, t)`. The
  reverse of `finish` started the reverse pass of the task and returned. The caller then
  added into `dx` with plain updates while the task added into it too, and updates were
  lost without an error, in up to 22 of 50 gradients of the report. Now the reverse of a
  dynamic call under `false` returns only once the reverse passes of tasks it started have
  ended, also those started by such a pass in turn, by a threaded loop or by
  `Enzyme.pmap`. Passes that one callee starts still run in parallel with each other. The
  default and `true` do not wait, before and after.
  `Enzyme.has_dogfood_repair(:plain_add_split_tasks)` reports this repair; the tests are in
  `test/plain_add_tasks.jl`.
- A Reverse gradient no longer hangs when it gives a cache back to a pool that is near its
  limit (1 GiB for caches in native memory, 256 MiB for caches of Julia references). The
  thread asking for room for one more cache also lost what its own quota left unused, so the
  cache never fitted and the thread tried again without end. Gradients that run tasks reach
  the limit over time, since a task's caches are taken on one thread and given back on
  another. `Enzyme.has_dogfood_repair(:full_tape_pool_return)` reports this repair; the tests
  are in `test/tape_pool.jl` and `test/tracked_tape_pool.jl`.
- Reverse no longer throws `EnzymeNoTypeError` ("Cannot deduce type of phi") in a callee
  declared `@noinline` that merges a scalar argument with an element of an array, as
  `pk(p, i, f) = i > 0 ? p[i] : f` does. Every Reverse derivative that called the callee's
  shared derivative (repair `shared_callee_derivatives`) threw, while split mode and the
  same callee without `@noinline` were right. The shared derivative is made without its
  caller, and libEnzyme was told nothing of the callee's arguments and return: it reads the
  types Julia declares for them only where the function is called. It is now given those
  types. A shared derivative whose code still has a value of no type is declined, and the
  callee is differentiated with its caller, rather than made into a derivative that throws
  whenever it runs. Repair `shared_callee_declared_types`; the test is in
  `test/shared_callee_derivatives.jl`.
- A Reverse gradient takes its caches from the thread's part of a pool, and gives them back, at
  about 40% less cost: 15 instead of 26 ns, for a cache of one Julia reference as for one of 64
  bytes in native memory (Julia 1.10.12, Ryzen 9 9950X). A gradient of a ReactiveKernels model
  over one table of 50 rows, which takes many such caches, now takes 8.7 instead of 10.3 µs (the
  mean of the fastest times of four runs). Where a gradient does more work per cache, the
  difference is lost in the noise. Both pools, `thread_tape_pool` and `tracked_tape_pool`, took a
  `Threads.SpinLock` for every cache. It is released with a second atomic swap, and switches
  finalizers off and on. The pools now have a lock of their own that does neither: it is released
  with a store, and no finalizer can run while it is held, because nothing allocates or reaches a
  safepoint then. What threads share, and the limits of the pools, did not change.
  `Enzyme.has_dogfood_repair(:cheap_tape_shard_lock)` reports this repair; the tests are in
  `test/tape_pool.jl` and `test/tracked_tape_pool.jl`.
- A Reverse compile no longer reads freed memory when several releases give back one cache
  of Julia references, as they do the first cache of a loop of unknown trip count: where the
  loop outgrows it and again at the end. The pool's lowering (`use_tracked_tapes!`) took such
  a cache at the first of these releases and erased it, and at the next one looked at the
  erased cache before it asked whether it had already taken it. On macOS that read found a
  null operand and the compile stopped with `UndefRefError` in `tape_allocation`; on Linux
  it went unnoticed. The lowering now asks first. Repair `repeated_tape_releases`; the test is
  in `test/tracked_tape_pool.jl`.
- On Julia 1.10, Reverse no longer loses the derivative of an array entry that is read behind
  a branch, as in `p = 2 .* u; a = i > 0 ? p[i] : 0.0`, when a BLAS call or a call dispatched
  at run time follows. The gradient came out as zero, or as arbitrary values after a garbage
  collection, without an error. Split mode was affected, and ordinary Reverse where the read
  sits in a function that is not inlined. libEnzyme kept the address of the array's shadow on
  the tape because such a call might resize the array, although the reverse pass allocates
  that shadow anew; it now uses the new one. The defect came with
  `array_grow_callee_shadow_address`. Repair `reverse_only_array_shadows`; the tests are in
  `test/reverse_only_array_shadows.jl` and in libEnzyme's
  `test/Enzyme/ReverseMode/julia_array_reverse_only_shadow.ll`.
- A repeated Reverse gradient whose cache grows with `realloc` no longer adds a block to the
  pool of native caches on every call. libEnzyme grows the cache of a loop whose trip count
  is known only once it ends, such as a `while` loop that stops at a value it reads, with
  `realloc`. That call went to the C library, so the cache's first block, which came from
  the pool, was gone, and the grown block went to the pool when the derivative freed it, at
  a size the next gradient never asked for, since its cache started small again. The pool
  gained that block on every gradient until it held its limit (1 GiB by default): 262,144
  bytes per gradient for a loop of 30,000 steps. Near the limit a gradient could then hang
  (repair `full_tape_pool_return`). The `realloc` now takes the larger block from the pool
  and gives the smaller one back, so the pool keeps one block of each size the cache passes
  through, about twice its final size, and the next gradient takes them all back. For that
  loop the pool holds 11 blocks (524,032 bytes) from the first gradient on. Gradients and
  their speed do not change. `Enzyme.has_dogfood_repair(:tape_pool_realloc)` reports this
  repair; the tests are in `test/tape_pool.jl`.

- Combined Reverse no longer walks a `Const` callable before every call because the callable
  carries many fields that the derivative never reads. The direct comparison of byte ranges
  gave up after 64 fields of all arguments together, read or not. A prepared kernel keeps
  the few arrays it reads beside the record of how it was built (505 fields in the reported
  regression), so each of its gradients paid for the walk, more than for the derivative.
  Fields of a `Const` argument no longer count against that limit. The check lists the
  arrays they hold, up to 64 or 256 comparisons, and compares those the derivative reads;
  a read of anything past them still takes the walk. The other arguments, which are compared
  in full, keep the limit of 64 fields. Values and gradients do not change.
  `Enzyme.has_dogfood_repair(:inline_unread_fields)` reports this repair; the test is in
  `test/inline_const_reads.jl`.
- Combined Reverse checks two more kinds of small calls for overlapping storage without
  walking their objects. One passes its scratch arrays in a mutable struct; until now only
  a `Ref` holding one array was compared directly. Each call compares the struct's own
  bytes and the arrays it holds at that moment, nested structs included. The other passes a
  `Const` callable that keeps its data in a mutable box. The box counts with its own bytes
  when the derivative reads no pointer from it. If it does, or if the box holds a raw
  pointer the derivative loads, the walk still decides. Values and gradients do not change.
  `Enzyme.has_dogfood_repair(:inline_record_reads)` reports this repair; the test is in
  `test/inline_const_reads.jl`.
- On Julia 1.10 with GPUCompiler 2.30, a derivative follows a later redefinition of a
  function its primal calls again. GPUCompiler 2.30 keeps the code it infers valid up to
  `typemax(UInt) - 1` instead of `typemax(UInt)`. Enzyme infers the primal in generated
  functions, where Julia reports the world counter as `typemax(UInt)`, so every callee
  inferred before looked replaced already and Julia stored no backedges for it. Redefining
  one kept the derivative of its old code. The old gradient came back without an error, or,
  when the return type had changed, a `TypeError` or meaningless numbers. Enzyme now reads
  that bound as unlimited.
  Other Julia versions and older GPUCompiler versions are unaffected.
  `Enzyme.has_dogfood_repair(:capped_inference_bounds)` reports this repair; the test is in
  `test/thunk_inference_worlds.jl`.
- Reverse through the Cholesky factorization of a dense complex matrix (`cholesky`,
  `cholesky!` or `LAPACK.potrf!`) costs less. For `ComplexF64` matrices with 4 to 320 rows,
  a gradient took 6.2 to 9.2 times as long as the function itself on one machine and 8.7 to
  11.8 on another. It now takes 2.6 to 3.9 and 4.1 to 6.7 times as long (Julia 1.10, one
  BLAS thread): 1.5 to 3.6 times faster, most for the largest matrices. The old rule multiplied by the whole factor
  and solved with it twice, on new n×n matrices. The new rule reverses the factorization in
  blocks of 16 columns (I. Murray, "Differentiation of the Cholesky decomposition",
  arXiv:1602.07527) and allocates two 16×16 buffers. Gradients are the same up to rounding.
  Real matrices are unaffected: libEnzyme has their rule.
  Repair `blocked_complex_potrf_reverse`; the tests are in `test/potrf_blocked_reverse.jl`.

- A `Const` vector that a function only writes values derived from an active input into
  no longer raises `EnzymeRuntimeActivityError` ("Constant data is used as temporary
  storage for differentiated values") because the function may grow it. On Julia 1.13 the
  triangular `ldiv!(Y, A, B)` copies `B` into `Y` with `copy!`, which grows `Y` when it is
  shorter, so Reverse and Forward with a `Const` `Y` and an active `B` raised, while Julia
  1.10 and 1.12 gave the zero derivative such a `Y` has. Growing a vector (`resize!`,
  `push!`, `append!`, `copy!` to another length) copies its elements to new memory and
  stores the new pointer where the old one was. The check counted that copy as a read of
  the stored values; it is a move that keeps every value in the vector at its index, and a
  read of the vector afterwards is still seen. Julia 1.10's runtime calls that grow or
  shrink a vector at its end count the same way. Julia 1.11 and 1.12 grow a vector in a
  closure that gets the vector and its data pointer in the copy of its captures that the
  caller puts on the stack (and on 1.12 the vector again in an array of the objects they
  refer to). The check now follows a pointer into the object through such a stack slot,
  and summarizes a callee that receives one with everything the slot holds, so there too
  growing is no read (their triangular `ldiv!` copies with `copyto!` and does not grow).
  A `Const` vector that is filled and read back still raises. This refines repair
  `const_storage_error`; the tests are in `test/const_temporary_storage.jl`.

- On Julia 1.10, Reverse no longer caches what earlier calls read when a later call fills a
  new array and factors blocks of it in place, as
  `LAPACK.potrf!('L', reshape(view(L, r), K, K))` does. libEnzyme proves that a call writes
  only memory it allocated by following the pointers it writes through. It followed one load
  from an argument, but a view passed by reference needs two: the view's parent array, then
  the array's data pointer. It also gave up when an earlier call had filled the array and
  returned it. Either one made the whole later call count as a write to unknown memory.
  libEnzyme now follows up to four loads, also through a stack slot that holds the view, and
  accepts an earlier call that writes only the new array's elements. For 57 blocks of size
  40×40 after a stage that sums over a data-dependent range, a gradient caches 1.38 MB
  instead of 1.78 MB; the gradients are bitwise identical. Values read from an array before
  a later call factors that same array are still cached, and so are the inputs of the
  function that fills the blocks when one function calls both.
  Repair `owned_view_writes`; the tests are in `test/lapack_view_owned_writes.jl`.

  libEnzyme build `d4ea6e59` adds this repair to `cc7c8a45`.

- On Julia 1.13, a gradient compiled while a package precompiles no longer uses
  instructions the machine does not offer. A virtual machine can report a CPU that has
  AVX-512, such as `znver4` or `sapphirerapids`, and hide AVX-512. LLVM switches on every
  feature a CPU's name implies unless it is told otherwise, and since Julia 1.13
  `jl_get_cpu_features` no longer names the absent ones (JuliaLang/julia#59080). Enzyme
  compiles the derivatives it keeps in a package image for that name and those features, so
  precompilation could stop with `signal 4: Illegal instruction`. Enzyme now takes the
  absent features from LLVM and names them. Code for a machine that offers AVX-512 still
  uses it, and on Julia 1.10 to 1.12 the features are the same as before.
  Repair `absent_cpu_features`; the tests are in `test/cpu_features.jl`.
- Reverse through a call that returns a Union whose members are all stored unboxed, such
  as Base's sum over a generator (`_foldl_impl` returns `Union{Base._InitialValue,
  Float64}`) or a `@noinline` function returning `Union{Nothing, Float64}`, raised
  `EnzymeRuntimeActivityError` ("Mismatched activity for: ... select ...") since libEnzyme
  build `3f8006c8`. Such a call returns a null box pointer beside its type index on every
  path, and `constant_return_fields` proved that null box constant; the caller's select
  between box and buffer then met an active buffer with a constant pointer, which has no
  shadow. libEnzyme now proves constant only returned fields that hold no pointer; the
  integer and floating-point fields that repair targets are still proven constant.
  libEnzyme build `4656d068` is `d1ba3a87` plus this repair. Registered Enzyme 0.13.224
  gives the correct gradient. `Enzyme.has_dogfood_repair(:union_return_null_box)` reports
  it; the tests are in `test/union_return_null_box.jl`.
- On Julia 1.10, Reverse no longer crashes with a segmentation fault in
  `llvm::Instruction::insertBefore` while it compiles a function that creates a vector
  with zeros in it, such as `[1.0, 0.0, 0.0]`, and passes it to a function that may grow
  it. Since `array_grow_callee_shadow_address` the reverse pass finds the vector's shadow
  through a saved plain pointer, and zeroes it with a `memset` through a pointer in one of
  Julia's address spaces that is cast from the saved one. Julia's
  `PropagateJuliaAddrspaces` pass, which Enzyme runs before and after differentiation,
  makes such a `memset` use the plain pointer, but inserted the bitcast that needs without
  saying where. On Julia 1.10 through 1.13 the same pass also made the `memset` call the
  declaration for a length of type `i8` whatever the type of its length, which is invalid
  LLVM IR. Enzyme now runs the pass between two small ones that avoid the crash and
  restore the declaration. `Enzyme.has_dogfood_repair(:addrspace_memset_lifting)` reports
  this repair; the test is in `test/addrspace_memset.jl`.
- Reverse no longer allocates Julia memory on every gradient for a loop whose trip count is
  known only once it ends, such as a `while` loop, where its body keeps Julia references for the
  reverse sweep (the tape of a call, for example). Such a loop keeps them in a cache that doubles
  its size when it is full. The pool of Reverse caches (`tracked_tape_pool`) took only caches of a
  size known when the loop starts; it now takes these too, with each smaller one they replace. It
  also follows a cache that a callee returns to its caller through memory, as it does when the
  callee's tape is too large for registers. Since `1406ce73`, `autodiff` runs the derivative that
  relies on disjoint `Const` arguments for more functions. Its tapes refer to those arguments, so
  its caches are Julia objects where the other derivative's were `malloc`ed, and such a loop could
  allocate more than before.
  `Enzyme.has_dogfood_repair(:growing_tracked_tapes)` reports this repair; the tests are
  in `test/tracked_tape_pool.jl`.
- A branch that merges active data with a fresh constant array differentiates without
  runtime activity in two more cases, where Forward and Reverse used to stop with an
  `EnzymeRuntimeActivityError`. The fresh array can come from a call that is not inlined,
  such as `size(x, 3) == 0 ? ones(n, m, 2) : x`. It can also have a small constant size,
  such as `e ? ones(3, 1) : x`, which failed on Julia 1.13. Enzyme now follows what the
  call returns, and recognizes a `Memory` that Julia allocates together with its data.
  Arrays whose elements are references or isbits unions still need runtime activity there.
  Repair `fresh_array_sources`; the tests are in `test/constant_array_branch.jl`.
- On Julia 1.13.4, Forward and Reverse through a callable stored in a fresh `Ref{Any}` and
  called through it (`f[](x)` with `f = Ref{Any}(c)`) no longer crash with a segmentation
  fault in `typekeyvalue_hash`. Julia 1.13.4 sets the reference's field with a release
  store, which LLVM's alias analysis also counts as a read. libEnzyme's activity analysis
  then found the reference active, but the pointer the store writes through inactive,
  so the derivative allocated the reference's shadow and never stored the callable into
  it. libEnzyme now keeps a pointer into an allocation active once the allocation is
  known to be active. The same examples gave the right gradient on Julia 1.12.7 and
  1.13.1, where Julia emits the same store; what makes only 1.13.4 reach this order was
  not determined. Upstream `main` crashed in the same way at `63aebf61` (Enzyme_jll 0.0.314)
  and gives the right derivatives at `355da8a9` (Enzyme_jll 0.0.318). Repair
  `allocation_pointer_activity` is tested in `test/fresh_ref_callable.jl` and in
  libEnzyme's `test/ActivityAnalysis/ordered_store_alloc.ll`. libEnzyme build `cc7c8a45`
  is `4656d068` plus this repair.
- Differentiating a branch that returns either its input or a fresh array, such as
  `sum(abs2, size(x, 2) == 0 ? ones(size(x, 1), 1) : x)`, no longer corrupts memory on
  Julia 1.13 with default bounds checks. Where the branch takes the fresh array, Reverse
  crashed Julia, raised `OutOfMemoryError` or `ArgumentError: invalid Array dimensions`, or
  corrupted its heap. Forward and batched Forward raised the same errors, or silently
  returned a wrong derivative, for example `NaN` or `7.4e37` instead of `0`. Vectors, such
  as `sum(e ? ones(length(x)) : x)`, were affected as well as matrices. The derivative
  makes a zero-filled shadow of the fresh array at run time, which took its size from the
  array's header. Where the function does not read that size after the branch, optimization
  before differentiation removes the store of it, so the shadow had whatever size that
  memory held before. The shadow now takes the dimensions that are still stored, and the
  rest from the length of the array's `Memory`.
  Repair `fresh_array_shadow_size`; the tests are in `test/constant_array_branch.jl`.
- Static Reverse passes a custom rule its `Const` argument as `Const` when the argument
  shares a vararg tuple with a `Const` record that a callee reads at a nonzero offset,
  such as `D.n` of `D = (; m, n)`. Julia checks the field pointer against null before
  such a load (`icmp eq %field_ptr, null`; LLVM folds the check away only for a field at
  offset 0). The constant-field proof took that comparison for an escape of the whole
  tuple slot, so the rule's argument in the same slot lost its proof and arrived as
  `Duplicated`, its shadow a zero-filled copy of its arrays made on every call (1,152
  extra bytes per gradient for two 64-element vectors). A rule or adapter that refuses
  an active annotation on read-only data raised instead. A comparison of the address is
  no access, so the proof now ignores it. A rule argument that can hold active data
  still gets its shadow. `Enzyme.has_dogfood_repair(:constant_field_address_compares)` reports
  this repair; the test is in `test/constant_rule_arguments.jl`.
- A gradient that is called again and again no longer regrows its packed ragged cache on
  every call. Each buffer of such a cache used to start empty and double as it filled,
  copying what it held each time; the blocked Cholesky log-determinant of the report
  (57 blocks of 41×41) made 40 such allocations and copied 16 MB in every gradient. Each
  buffer now starts at the most elements an earlier call of the same derivative stored in
  it, so a call that needs no more than earlier ones allocates each buffer once and copies
  nothing. Values and gradients are unchanged; only allocation sizes depend on earlier
  calls. After one unusually large call, later calls of the same derivative allocate that
  much as well. GPU targets keep the old growth, and
  `Enzyme.API.EnzymeSetCLBool(:EnzymePackedCacheSizeHints, false)`, set before the
  derivative is compiled, restores it everywhere. libEnzyme build `d1ba3a87` is `d106f97c`
  plus this repair. `Enzyme.has_dogfood_repair(:packed_cache_size_hints)` reports it; see
  `test/packed_cache_size_hints.jl`.
- On Julia 1.10, Reverse now preserves gradients when a function fills a vector
  and a call to another function grows it. A non-inlined `push!` loop could
  move the vector to a new buffer. Reversing the loop freed that buffer before
  Reverse finished using it, causing incorrect gradients or a later crash in
  `malloc` or `free`. Split Reverse now saves the original shadow address for
  calls that may change the vector header and reach a resize. It ignores calls
  on paths that cannot return, such as those that only construct error messages.
  The repair is `array_grow_callee_shadow_address`.

- On Julia 1.10, Reverse can compile a function that reads a vector of vectors
  before growing a second vector, either directly or in a callee. The
  `loaded_pointer_forwarding` repair keeps the load that Julia's garbage
  collector needs and avoids `Illegal address space cast involving loaded ptr`.
  Both regressions are covered by `test/array_grow_callee.jl`.

  libEnzyme build `d106f97c` adds these two repairs to `5e01a16f`.

- On Julia 1.10, a gradient through `map`, `collect` or a generator over a
  `Base.Experimental.@opaque` closure no longer goes back to the compiler for every element.
  Such a collection calls the closure by dynamic dispatch. For each call, in the forward and
  in the reverse pass, Enzyme made a new LLVM context, inferred the return type of the
  closure's method and looked its derivative up by the hash of the compile job. With 1000
  elements that took about 330 ms on every evaluation and now takes about 5. Enzyme
  now keeps the derivative and the return type by the closure's method, because two closures
  of one type can run different methods. It drops them when that method, a function it calls
  or a rule changes. RuntimeGeneratedFunctions turns every generator and comprehension of a
  generated body into such a closure by default.
  `Enzyme.has_dogfood_repair(:opaque_closure_thunk_reuse)` reports this repair; the tests are
  in `test/opaque_closures.jl`.
- Forward and Reverse differentiate the result of a task. With
  `t = Threads.@spawn x[1]^2`, the derivative of `x[2]^2 + fetch(t)` was wrong, without an
  error: Reverse left out what went through the task, and Forward took the result itself
  as its tangent. Reverse could also crash Julia, for example when the result was an array.
  The rules for tasks gave the result no derivative. Now the shadow of the task holds the
  shadow of its result, in Reverse also the adjoint that the uses of the result add up.
  The reverse pass of a task now starts after the reverse of every wait for it; the
  reverse of each wait used to start it. So `fetch(t) + fetch(t)`, `wait(t)` before
  `fetch(t)`, and a task whose result several other tasks fetch work. A function that waits
  for a task another function started no longer stops with "could not find jl_enq_work fn to
  create shadow of wait". The warning "active variables passed by value to jl_new_task are
  not yet supported" is gone: they are supported, and it appeared for every task. In
  Forward mode the shadow of a task is now a task of its own. Where the differentiated
  function returns a task without starting it, start either the task or its shadow; the
  shadow returns the tangent. Nested derivatives through a fetched result work too, also
  Reverse or Forward over Forward with a `Const` direction, which raised an
  `EnzymeRuntimeActivityError`. Several directions at once (`BatchDuplicated`) through a
  task remain unsupported.
  `Enzyme.has_dogfood_repair(:fetched_task_results)` reports this repair; the tests are in
  `test/task_results.jl` and `test/nested_threads.jl`.
- A repeated Reverse gradient takes every native cache it allocates from a pool, so after its
  first call on a thread it calls neither `malloc` nor `free` for them. A cache below 8 MiB
  that a derivative frees goes to the running thread's part of the pool, in a list for its
  size class (four classes per power of two); the next gradient on that thread takes it back.
  This includes the buffers that grow while a loop runs, such as the packed caches of a
  triangular loop nest, which double several times per gradient. Before, only caches of at
  least 8 MiB were kept, so a blocked Cholesky log-determinant made 47 `malloc` and 47 `free`
  calls per gradient (17 MB). Where freed blocks go back to the kernel, as they do under
  glibc with `MALLOC_MMAP_THRESHOLD_=131072`, the next gradient faulted them in again: 3,712
  page faults and 9.4 ms per gradient, against none and 4.9 ms with the pool. With glibc's
  default settings, which keep these blocks, the gradient takes as long as before. Gradients
  are bitwise identical. The pool now also runs on macOS (`malloc_size`), where it has not
  been tested; Windows keeps `malloc` and `free`. Its parts together keep at most the limit
  `Enzyme.Compiler.tape_pool_limit!` sets (1 GiB; 0 turns the pool off), and
  `Enzyme.Compiler.tape_pool_stats()` counts both. A derivative that another derivative
  differentiates again still keeps `malloc` and `free`.
  `Enzyme.has_dogfood_repair(:thread_tape_pool)` reports this repair; see
  `test/tape_pool.jl`.
- A method declared `@noinline` whose every path throws (its return type is `Union{}`),
  such as an entry point that throws until a package extension is loaded, raises its own
  error under Reverse and Forward differentiation, whether it is called dynamically or
  differentiated directly. Enzyme does not differentiate such a method: its thunk runs the
  primal. Compiling that thunk used to fail LLVM verification instead, with "broken gc
  calling conv fix: Attributes 'noinline and alwaysinline' are incompatible!" followed by
  a dump of the whole module, because the thunk's entry kept the method's `noinline` next
  to the `alwaysinline` every thunk entry gets. Registered Enzyme 0.13.223 fails the same
  way, and EnzymeAD/Enzyme.jl `main` has the same code.
  `Enzyme.has_dogfood_repair(:noinline_never_returns)` reports this repair.
- Reverse through Base's pairwise `cumsum!` now avoids allocating a tape at
  every recursive call. In split mode, libEnzyme checks whether the reverse
  pass of the called function needs the original value of a floating-point
  argument. It can omit a running sum that the function only adds to its
  output. It keeps values needed for operations such as squaring the sum.
  Shared derivatives must agree on which arguments they can omit. libEnzyme
  build `5e01a16f` is `32c7df5a` plus this repair. Check
  `Enzyme.has_dogfood_repair(:ignored_call_primals)` and see
  `test/ignored_call_primals.jl`.

- Forward and Reverse no longer abort Julia while they compile a check whether two arrays
  overlap that subtracts one address before it adds the other, such as
  `(offset - UInt(pointer(x))) + UInt(pointer(y)) < 32` (`TypeTree::orIn`, ``Assertion
  `LegalOr' failed``). LLVM also writes `UInt(pointer(y)) - (UInt(pointer(x)) - offset)` this
  way. In C and C++, clang puts such a check in front of a copy loop that it vectorizes, so
  there a plain loop could stop the Enzyme plugin. Type analysis took both terms of an integer
  sum for integers. It now counts the addresses that each term adds up, so an address with its
  sign reversed is neither a pointer nor an integer. An address compared with an integer that
  is loaded from memory still stops with an error. libEnzyme build `32c7df5a` is `3f8006c8`
  plus this repair.
  `Enzyme.has_dogfood_repair(:overlap_check_addresses)` reports it; the tests are in
  `test/overlap_check_addresses.jl`.
- Static Reverse recognizes a constant field returned alongside active data in a
  container. A factory called with a literal zero length can return that length
  through branches without making its integer arithmetic active, even when an
  allocation-size argument or indexing through a nullable pointer prevents the
  existing integer-use proof. Activity analysis follows the requested aggregate
  field and requires the same constant on every return path; it retains activity
  for unknown fields and does not use replaceable function definitions.
  `Enzyme.has_dogfood_repair(:constant_return_fields)` reports this repair.
  libEnzyme build `3f8006c8` is `126d4f11` plus the constant returned-field analysis.
- The Reverse derivative of a `@simd` sum whose terms call a math function Enzyme
  differentiates itself (`exp`, `log1p`, ...), taken with respect to scalars that every
  term uses, vectorizes. A logistic regression's intercept and slope, summed over rows as
  `s -= softplus(ifelse(y[i], -z, z))` with `z = a + b * x[i]` and an inlined
  `exp(-abs(z))`, cost about 50 ns per row for the value and both derivatives on Julia
  1.13 and now cost about 8. The adjoint sums of such scalars inherit the sum's
  permission to reassociate when every term is plain arithmetic (repair
  `simd_adjoint_reduction`). libEnzyme refused it as soon as a term called a function,
  even one it differentiates by its own rule, and also because Julia's math functions may
  throw (the log of a negative number), which ends the primal before any reverse pass
  and so cannot change the order of the sums. Where a strong zero masked a term, the sum
  also took a form LLVM does not vectorize. libEnzyme build `126d4f11` is `d303e526` plus
  the repair of both.
  Repair `simd_known_math_adjoints`; the tests are in `test/simd_known_math_adjoints.jl`.

- Reverse can differentiate a select (`ifelse`, or a branch LLVM turns into one) or a
  floating-point conversion of the result of a call whose reverse pass needs a tape, such
  as a call that overwrites an array it read, when code that can throw lies between the
  call and the select or conversion. libEnzyme took the type of the adjoint's zero, or of
  the converted adjoint, from the call's augmented forward pass, which returns the tape.
  LLVM then aborted Julia with `Invalid operands for select instruction!` or an invalid
  `fptrunc`, followed by `function failed verification`. libEnzyme build `d303e526` is
  `c599e260` plus upstream EnzymeAD/Enzyme#4133, which takes these types from the
  original operand, also for `insertelement`. Check
  `Enzyme.has_dogfood_repair(:augmented_call_operand_types)`.
- Batched Reverse of `mul!` on a sparse column view now updates both factors and
  scales every output seed even when the batch has more directions than the view
  has entries. The rule used the direction to index the shared matrix and could
  throw `BoundsError` partway through the updates. Repair `sparse_mul_batched_view`.

- On Julia 1.10, Reverse through `fill!(m, 0.0)` of a matrix read from a slot whose type
  is a union, such as `Union{Nothing, Matrix{Float64}}` or `Union{Vector{Float64},
  Matrix{Float64}}`, no longer stops with `EnzymeNoTypeError` ("Cannot deduce type of
  memset"). Julia splits the code on the value's type and reads the matrix's data pointer
  in the matrix arm. Since libEnzyme `9d03586d` (`boxed_union_layouts`), type analysis
  gave such an arm no layout of the value at all. An arm now receives the layout declared
  where the value is defined, and all that is known of the value when no other arm uses
  its memory, as for a `nothing` arm. What an arm finds still stays in that arm, so a
  `Union{SubArray, Vector}` keeps its repair. Builds before `9d03586d` and Julia 1.12 and
  1.13 were not affected. libEnzyme build `c599e260` is `e3ff0a6d` plus this repair.
  `Enzyme.has_dogfood_repair(:dispatch_object_layout)` reports it; the tests are in
  `test/dispatch_object_layout.jl`.

- Reverse can differentiate a sum over a freshly allocated array when
  Julia computes its inline data address on one branch and loads it on
  another. Enzyme used to raise a pointer rooting error where the branches
  meet. Check `Enzyme.has_dogfood_repair(:inline_memory_phi)`.

- Batched Reverse now differentiates loops that only divide a running value,
  such as `s /= 1.5 + v[i]`. With `BatchDuplicated`, libEnzyme tried to divide
  the whole batch by the scalar product of the divisors. LLVM rejected the
  resulting `fdiv` of `[2 x double]` by `double` and Julia aborted during
  compilation. Each direction now divides by the product separately and
  gives the same gradient as `Duplicated` with that seed. Single-direction
  derivatives are unchanged. The repair is registered as
  `batched_divide_reduce` and tested in `test/batched_divide_reduce.jl`.

- Reverse can differentiate a broadcast whose mean is either a scalar or a
  vector when Julia checks the vector type on a separate branch. Enzyme used
  to read the scalar through a pointer that could also point to the boxed
  vector wrapper, raising `IllegalTypeAnalysisException`. A read guarded by
  the scalar test now uses the scalar's stack slot (`guarded_stack_union`).

- Forward over Reverse now preserves curvature at a smooth stationary point
  inside a guard. For `r = exp(x)` and `r > 0 ? log(r) - r : -Inf`, the gradient
  at zero is zero and its derivative is `-1`. The automatic protection for
  discarded branches used to replace both with zero. It still prevents NaN
  from a discarded `log(0)` when `exp(x)` underflows. Explicit `set_strong_zero`
  keeps its previous behavior. Check `Enzyme.has_dogfood_repair(:guarded_curvature)`.

- `test/runtime_activity_writeonly_arguments.jl` passes again. Its static-activity case
  passed a struct as `Const` that the differentiated function writes a value depending on
  `x` into and reads back, and expected the whole derivative; repair
  `const_storage_error` raises `EnzymeRuntimeActivityError` for that by design. The test
  now expects that error, and gets the whole derivative with the struct passed as
  `Duplicated`. No source change.

- A derivative that Enzyme compiles in two functions, one that runs the code and writes a
  tape and one that reads it back (split mode, and a call that a Reverse gradient
  differentiates that way), is the same again on every compilation of the same code.
  Since libEnzyme `c9b69caf` (repair `split_loop_tapes`) the accesses of such a derivative
  to the program's memory are declared not to touch the tape, which lets LLVM vectorize
  its loops. One or two of them could miss that declaration, a different one in each run:
  libEnzyme kept the addresses of deleted loads from the tape, and a load the allocator
  later put at such an address was taken for one. Through the C++ plugin, 5 runs of one
  gradient gave 5 different modules; values do not change, but whether a loop is
  vectorized could. libEnzyme now forgets a load from the tape when it is deleted. The
  same stale address could also have let libEnzyme recompute a load of the program in the
  reverse pass as if it read the tape, which is never overwritten; that was found by
  reading the code and was not seen to change a value.
  `Enzyme.has_dogfood_repair(:deleted_cache_loads)` reports it. The declared libEnzyme
  build also contains `5d642acc`, which takes the zero fill of a structure returned
  through `sret` as its initialization also behind control flow, where no path into the
  fill may write the cleared bytes.
- Combined Reverse checks small calls for overlapping storage faster. For
  example, a callable can hold two arrays it reads and a `Ref` it never
  reads. Enzyme now compares their byte ranges directly with the other
  arguments' storage on each call. If a read array overlaps, Enzyme still
  uses the derivative that saves values before a write. Repair
  `inline_const_reads` is tested in `test/inline_const_reads.jl`.

- A Reverse gradient no longer fails with "Enzyme Internal Error: did not have sret when
  expected" on Julia 1.12 and later where it calls a function declared `@noinline` whose
  derivative an earlier gradient of the session already compiled. A loop that passes the
  elements of a vector of structs holding arrays to such a function did, and on Julia 1.12
  and 1.13.0 so did `sum(W; dims = 1)[2]` for a `W` that is a reshaped view with more than
  16 rows: the first gradient that took such a column sum worked, and the next different
  one failed. Julia passes the arrays of such an argument in a separate array of GC roots.
  Where Enzyme keeps the shadow of that array in an object of the heap, it passes a copy
  on the stack, whose size it reads from the called function, and the declaration of a
  shared derivative (repair `shared_callee_derivatives`) did not say which parameters are
  such arrays. It does now. Gradients that compiled before are unchanged.
  Repair `shared_callee_roots_arguments`; the tests are in
  `test/shared_callee_derivatives.jl`.

- Forward and Reverse differentiate integer masks that retain or clear whole packed
  floating-point lanes. In particular, `Matrix(Hermitian(...))` of `ComplexF32` on
  Julia 1.13 no longer rejects the `and i64 ..., 4294967295` that clears a diagonal
  element's imaginary part. The same mask selects the tangent and adjoint lanes;
  partial-bit masks and integer data retain their existing handling. libEnzyme has the
  repair since `db3ff08c`, so the declared build `c9b69caf` already contains it.
  `Enzyme.has_dogfood_repair(:packed_float_masks)` now reports it; the tests are in
  `test/packed_float_masks.jl`.

- A Reverse gradient of column loops behind a call in a loop now costs about what it does
  when the call is not in a loop. Enzyme differentiates such a call in two functions, one
  that runs it and writes a tape and one that reads the tape back. Two things made loops in
  them slow. A value that a loop carries from one iteration to the next, and that is only
  used after the loop, such as a flag, a running minimum or the position of a search, was
  taped in every iteration, in a buffer that grew with `realloc`. It is now taped once for
  each entry of the loop. And LLVM could not tell the tape from the arrays a loop reads and
  writes, so it vectorized none of the loops that use the tape ("cannot identify array
  bounds"). Accesses to the tape now say that they touch nothing else. On Julia 1.10 the
  loops of the reverse pass also needed a change in Enzyme.jl, which had put different
  no-alias lists on the load and the store of a shadow that is updated in place. On Julia
  1.10.12, a check of an index table, a running product over 28 columns of 295 rows and a
  weighted sum took 14.0 to 16.3 µs per gradient in a loop of one iteration and 7.6 to
  9.0 µs outside it; in the loop they now take 7.6 to 8.4 µs. The index check alone went
  from about 4.3 to 1.3 µs. The gradients are bit for bit the same.
  `Enzyme.has_dogfood_repair(:split_loop_tapes)` reports it; the tests are in
  `test/split_loop_tape.jl`. The declared libEnzyme build also contains upstream Enzyme
  through `99ffcd64` (11 December).

- Batched Reverse no longer aborts Julia while it compiles a function that stores reshaped
  arrays in a new array, such as `collect(map(vec, (a, c)))`, with `BatchDuplicated` on Julia
  1.13 (`erasing something in invertedPointers map`). A pass that does not use the shadow of
  the new array has a placeholder in its place, for several directions an LLVM constant
  array that nothing uses. Compiling the rule of `reshape` then links a module, and LLVM
  ends a link by destroying such arrays, as in `batched_constant_shadows` below. The
  placeholder is now kept alive too. Derivatives of width 1 were not affected.

  Check for `batched_placeholder_shadows` with `Enzyme.has_dogfood_repair`.

- Batched Forward and Reverse no longer crash Julia while they compile a branch that picks
  a fresh constant matrix, such as `sum(e ? zeros(n, n) : x .* x')` with `BatchDuplicated`
  on Julia 1.13 with default bounds checks (a segmentation fault, or the LLVM assertion
  `Invalid GetElementPtrInst indices for type!`). An empty matrix holds Julia's empty
  `Memory`, so the merge meets that constant and then the fresh memory. The batched shadow
  of the constant is an LLVM constant array that nothing uses yet, making the zero-filled
  shadow of the fresh memory links a helper, and LLVM ends a link by destroying constant
  arrays without a use. libEnzyme still held the first shadow and read freed memory. The
  handler that makes these shadows now keeps them alive. A `select` between a constant and
  such a merge crashed in the same way, also under `--check-bounds=yes`. Derivatives of
  width 1 were not affected.
  Repair `batched_constant_shadows`; the tests are in `test/constant_array_branch.jl`.

- In static Reverse, a custom rule no longer copies what a `Const` argument leads to on
  every gradient when only writes of differentiable data follow its call. Enzyme's sparse
  `mul!(c, A, x)` rule, reached through a `@noinline` step with a `Const`
  `SparseMatrixCSC` and followed by a store into another `Duplicated` buffer, copied
  `colptr`, `rowval` and `nzval` in its augmented pass (21,824 B per gradient for a
  170 x 295 band matrix). The rule's `overwritten(config)` flag for the matrix was set
  for any write after the call that could reach mutable memory. Three changes:

  - libEnzyme now tells a front end which operands of a call point to memory reached
    from a constant argument (`EnzymeGradientUtilsGetConstantOriginArgs`), and reports
    writes of differentiable data alone as their own kind
    (`EnzymeGradientUtilsGetSubsequentStoreKinds`). Under the per-call disjointness
    check of `const_origin_writes`, such writes cannot reach that memory, so the flag
    stays clear. The derivative is then marked `enzyme_const_origin_relied` and runs
    only for calls the check accepts; an aliasing call keeps the copy.
  - The derivative of a `@noinline` callee shared between callers keeps the kind of the
    writes that follow the call, instead of taking every later write as any write. The
    shared callee key now holds that kind.
  - An argument passed by reference to an immutable value, or in registers, no longer
    counts as overwritten because its own bytes may change after the call: Enzyme
    already gives the rule's reverse pass the bytes it had at the call. Only memory its
    references lead to counts.

  libEnzyme also reports to a custom rule every later write that goes only through
  differentiable pointers, also where the call reads no operand activity analysis holds
  constant, and passes a callee that may call a custom rule the property that all the
  writes after its call do (`SubsequentWritesDifferentiablePointers`, kept in the shared
  callee key). These serve a `Const` matrix carried in a tuple beside active arrays,
  which reaches the rule as `Const` with repair `constant_rule_arguments`: its flag now
  stays clear too, since what it refers to is reached from `Const` arguments alone, also
  when Julia passes it split into its data and an array of its references and repair
  `constant_rule_split_arguments` tags that array. A ReactiveKernels sparse
  matrix-vector product benchmark takes 2.92 us and 0 B per
  gradient (20.10 us and 66,960 B before both repairs, 4.81 us and 21,824 B with
  `constant_rule_arguments` alone). The tuple case takes 1.08 us and 0 B.

  The same product run again later, as in a loop, copied the matrix on every call but
  the last: libEnzyme does not read the code of a function whose derivative a rule
  replaces, so the next call of `mul!` could have written anything. Enzyme now declares
  that SparseArrays' `mul!(C, A, B, α, β)` with a sparse `A` writes only the elements of
  `C` (`Enzyme.Compiler.rule_primal_writes`, set on the function as
  `enzymejl_rule_writes` for an `Array` of plain values), and libEnzyme takes such a call,
  also inside a `@noinline` step, for a write of differentiable data alone when activity
  analysis holds `C` active. A loop that runs the tuple step twice takes 2.16 us
  and 0 B per gradient, against 4.97 us and 21,824 B (Julia 1.10.12, a loaded host).
  A rule that declares nothing, a later product into memory reached from a `Const`
  argument, and a `C` that is a view keep the copy.

  With plain arguments the step takes 1.01 us and 0 B per gradient, against 1.83 us and
  21,824 B, with the same gradient. Split mode, `autodiff_thunk` and runtime activity
  keep the copy, as does a later write into the matrix through a pointer loaded from a
  tuple that also holds an active array.

  Julia 1.12 passes an immutable such as `SparseMatrixCSC` as a pointer to its bytes and,
  beside it, an array of the references it holds, both in stack slots that the caller
  fills before the call: the array from the `Const` matrix, the bytes sometimes from a
  local copy of a tuple of constant fields, as ReactiveKernels' `call(active,
  contexts...)` builds. Neither counted as memory reached from a `Const` argument, so the
  rule copied the matrix in every shape. libEnzyme now counts a stack slot that holds only
  zeros and values of constant origin, integers included, and whose address goes nowhere
  a write could come from, as such for the rule; and it takes a slot refilled with the
  value it already held before a later call, as in an unrolled loop, as unchanged. On
  Julia 1.12.7 the plain shape takes 0 B per gradient, the tuple shape 32 B (the array of
  references, kept for the rule's reverse pass) and the loop 96 B, against 21,720,
  21,720 and 43,408 B; the ReactiveKernels program takes 0 B per gradient against
  21,656 B, all with the same gradients.

  libEnzyme build `33918224` is `f9225657`, the native dogfood line, plus the two entry
  points, the property, the declared writes and the Julia 1.12 slots. The existing entry
  points are unchanged. Builds `7a0e1087` on `53a4fcd8` and `5bc53d7c` on `67292cb8`
  carried the same patch during validation.
  libEnzyme's own caching changes for a call that declares what it writes, and for an
  argument whose slot is refilled with the value it held, which it no longer counts as
  overwritten. Repair `const_origin_rule_arguments`.

- Forward through a branch that picks a fresh array of constant contents against active
  data, such as `sum(e ? zeros(length(x)) : x .* 2.0)` with `e` true, gives `0` again on
  Julia 1.13, for every length. It returned an arbitrary value (with default bounds checks
  `10.0` for a 2-element `x` in a fresh process, a denormal or a few hundred for longer
  ones, `NaN` for a matrix; under `--check-bounds=yes` a wrong sum for 3 elements or more)
  and could crash, for `zeros`, `ones`, `fill`, `undef` and complex arms alike. The
  zero-filled shadow of the fresh array is made from it at run time, and reads its
  `Memory`'s length. `jl_alloc_genericmemory_unchecked` leaves that length to the code
  after the call, and optimization before differentiation can remove that store as dead,
  for instance where the function reads only the array's data. The shadow then had the
  length its memory cell held before. The length is now stored again after each such
  allocation that a zero-filled shadow is made from, recovered from the allocation's byte
  count. Reverse already gave the right derivatives on these shapes.
  Repair `fresh_memory_shadow_length`.

- A combined Reverse gradient of a loop over calls that are not inlined no longer allocates
  the cache of their tapes on every gradient when one tape holds more than 64 Julia
  references. Such a cache stayed out of the pool, as the check that each stored reference
  has a write barrier compared all of them with each other and stopped at 64. It now looks
  them up and stops at 1024. A nested plate whose cell is one call with 139 references
  allocated about 6 kB per cell on every gradient for these caches.
  `Enzyme.has_dogfood_repair(:wide_call_tapes)` reports it; the tests are in
  `test/tracked_tape_pool.jl`.

- A combined Reverse gradient spends less time on the pool that its caches of Julia
  references come from, and gradients on several threads no longer wait for each other
  there. A loop body that runs once keeps each reference its reverse pass needs in a cache
  of its own, so a likelihood with two nested plates took 96 caches from the pool on every
  gradient and gave them back. Each call looked the cache up in hash tables under the
  pool's one lock, and on Julia 1.10 and 1.11 also went through a generic call. The pool
  now finds a cache's type by its address without a lock, and each thread keeps the caches
  it gave back in a part of its own. A thread that has none of a type takes one of another
  thread's before it allocates. On Julia 1.10.12 that gradient went from 73.7 to 61.3 µs on
  one thread and from 112 to 57 µs on each of four; the pool's share of it went from 17% to
  4.5%. Gradients are unchanged, and a warm one still allocates nothing. The limit of 256
  MiB holds for all threads together, as before; the limit of 4096 caches is now one for
  each thread. Enzyme's package image now holds the functions of both pools of Reverse
  caches. On Julia 1.10 loading Enzyme compiled those of the pool of large caches; it now
  takes about 0.1 s less processor time. `Enzyme.has_dogfood_repair(:cheap_tracked_tape_pool)`
  reports it; the tests are in `test/tracked_tape_pool.jl`.

- Static activity tracking now preserves `Const` argument data through LLVM
  `freeze` instructions. On Julia 1.13, extracting an array field from a frozen
  by-value record could raise `EnzymeRuntimeActivityError` when a broadcast or
  unalias operation stored it beside active data. Frozen active values and
  aggregates assembled from active data remain active. The repair is available
  as `Enzyme.has_dogfood_repair(:frozen_constant_arguments)`.

- In ordinary Reverse, spelling out a bounds check can no longer turn a
  derivative of `NaN` into `-1.0` for a store of `x * Inf` followed by a read
  of another slot minus `x`. Every path that returns executes the store, so
  the product's zero adjoint still multiplies infinity. A path that throws
  never runs the reverse pass. A returning branch that skips the use still
  gets zero protection, as does explicit `set_strong_zero`. Repair
  `returning_use_adjoints`, tested in `test/returning_use_adjoints.jl` and
  `test/select_strong_zero.jl`. libEnzyme build `d5d9fb39` is `9d03586d` plus
  the fix.

- Reverse mode no longer writes derivatives into `Const` data, and Forward mode no longer
  takes that data's values as tangents, when a call dispatched at run time receives a
  field of a `Const` argument that the function receives by reference, such as a record
  of arrays inside an immutable struct. Enzyme passes such an argument by value and
  copies it into a stack slot for the function it differentiates. Julia 1.10 boxes the
  field for the dynamic call with one `memcpy` from that slot. The repair that keeps a box
  `Const` when its payload is copied from `Const` memory did not recognize the slot, so
  the callee received the box as `Duplicated`, with the field's own arrays as their
  shadow. The gradient was right, but each Reverse call added its derivatives into the
  arrays. Split mode, where the slot moves to the heap for the reverse pass, did the
  same. Through WarmupHMC's `MarkovChain` with scale-dependent controls (`midpoint`,
  `kappa`), one gradient moved every midpoint from -3 to about -2. The slot of a `Const`
  argument, which Enzyme tags `enzyme_inactive`, now counts as `Const` memory, also after
  libEnzyme moves it to the heap.
  `Enzyme.has_dogfood_repair(:boxed_constant_argument_slot)` reports the repair. A test in
  `test/typeunstable.jl` covers the shape without packages.
- `test/union_view_or_array.jl` covers ordinary Reverse, ReverseWithPrimal and Forward
  through a helper that returns either its view argument or a fresh `Vector`, so that its
  result is a boxed `Union{SubArray, Vector{Float64}}` whose caller splits it with a
  `switch` on the box's type. The fresh `Vector`'s arm passes the box to a call as it is,
  the view's arm reads it through the view's own layout. On Julia 1.10 this raised
  `IllegalTypeAnalysisException` until the boxed-layout repair (`boxed_union_layouts`)
  kept each layout in its own dispatch arm; Julia 1.12 and 1.13 already differentiated it.

- Ordinary Reverse through `AbstractFFTs.irfft` with FFTA no longer fails with
  `IllegalTypeAnalysisException` while constructing its scaled plan. Julia can
  box records with different inline layouts, select one through a type switch,
  and copy it into a wrapper. libEnzyme now recognizes literal type-object
  addresses and keeps each dispatch arm's layout separate, including when a
  later branch reuses the type test. The repair also applies to ordinary
  boxed records with active array and scalar fields in Forward and Reverse.
  `Enzyme.has_dogfood_repair(:boxed_union_layouts)` reports the repair.
  libEnzyme build `9d03586d` is `105f4496` plus this change. Since the previously
  declared `97e92095`, the native line gained one repair published for the C and C++
  plugin, `105f4496`: the analysis of constant-origin writes keeps up to 1024
  allocations in a points-to set and follows custom rules' shadow handles and tapes.
- Reverse mode can now differentiate `sum` and other left folds over concrete
  tuples and named tuples with more than 32 fields of different types. For
  example, summing `Float64` terms interspersed with `false` could raise
  `IllegalTypeAnalysisException`. The interpreter now reads each field at
  its own constant index, preserving the order of the fold (`long_tuple_foldl`).

- Combined Reverse now reuses a cache of Julia references when LLVM moves
  the write barrier's null check into each branch before a store. Previously
  the compiler missed the match between the stored value and the guarded
  reference, allocating a fresh cache on each gradient (`guarded_tape_children`).

- In static Reverse, a custom rule now receives a read-only record as `Const`
  when it is rebuilt from constant data and passed through a vararg call beside
  an active array. On Julia 1.10, copying integer fields or including a literal
  dictionary could make the rule receive `Duplicated` instead.

  Repair `constant_rule_metadata`.

- When a method called by the differentiated function changes, an older caller can
  use `Base.invokelatest` to differentiate the new method. Previously, inference
  before the method was defined could leave a wrapper that trapped on the first
  gradient. If both methods existed, a later call could use the older derivative.
  Repair `thunk_inference_worlds`.

- A test now checks that byte-identical functions compiled one after the other in one
  Julia session get the same Reverse derivative (`test/deterministic_derivative_ir.jl`,
  registered as the test of repair `deterministic_derivative_ir`). Each derivative is
  built from objects at new heap addresses, and with `Enzyme_jll`'s library libEnzyme
  numbered a branch cache's targets by those addresses: on Julia 1.10.12, 8 copies of a
  loop whose four arms meet in one block gave 6 and 7 different derivatives in two runs,
  which differed in
  their `store i8` cache tags and reverse `switch` layouts right after Enzyme, and in
  their optimized code. Their gradients were the same, but ReactiveKernels measured
  identical copies of a generated kernel up to 6% apart in speed. The dogfood build gives
  one derivative for all copies, also with `-enzyme-recompute-branch-predicates=0`, which
  makes the reverse pass read the branch cache instead of recomputing the conditions.
  Nothing changes in Enzyme itself.

- `exp10` of a `Float32` differentiates in Forward and Reverse on Julia 1.10, and with it
  `exp10` of a `ComplexF32`, which calls the real method. Enzyme.jl hands Julia's
  `exp10(::Float32)` to libEnzyme as the libm call `exp10f`. libEnzyme's derivative rule
  for `exp10` named only the `double` function, and before LLVM 18 there is no
  `llvm.exp10` intrinsic to fall back on. So libEnzyme differentiated Base's
  implementation, which builds `2^N` by shifting an integer into a float's exponent bits
  (`reinterpret(Float32, power << 23)`); type analysis typed that value as an integer and
  the multiplication as a float, and compilation raised `IllegalTypeAnalysisException`.
  The rule now also names `exp10f` and `exp10l`, as upstream EnzymeAD/Enzyme#3675 does.
  Julia 1.12 and 1.13, whose LLVM maps `exp10f` to `llvm.exp10`, were not affected; nor were
  `exp`, `exp2` or `exp10` of a `Float64`.

  libEnzyme build `ccf38e61` is `f54bb665` plus the fix; the declared build `53a4fcd8`
  contains it.
  Repair `exp10_single_precision`.
- Reverse through a recursive quicksort shaped like `std::sort`'s no longer crashes or
  returns wrong gradients once the input is long enough to recurse. Such a sort moves a
  median of three to the front, runs an unguarded Hoare partition, and recurses on the
  right part inside a loop over the left part. The reverse pass rebuilds each recursive
  call's first argument from the trip count of the partition's left scan at the
  partition's last round. Both loops' trip counts are known only when they exit, and
  libEnzyme read the scan's at the round named by the partition's reverse counter, which
  is not set until that loop's reverse runs. On the first reverse the counter held
  nothing, a segfault (`diffe_ZSt16__introsort_loop` for C++ `std::sort` through the
  `opt` plugin). Later reverses read the zero the previous one left there, which passed
  wrong pointers to the recursive reverse calls and gave silently wrong derivatives.
  Every enclosing loop that has also ended is now read at its own last iteration,
  outermost first, as libEnzyme already did for the loops a branch exits. An index sort
  whose keys are only compared leaves the partition wholly inactive, and there libEnzyme
  read the scan's trip count at the partition's first round instead. Julia's reverse then
  crashed once a call ran four rounds of its outer loop. That loop is read at its last
  iteration too.

  Repair `exited_dynamic_loop_limit`. libEnzyme build `97e92095` is `cdada2f7` plus this
  fix. Since the previously declared `80686675`, the native line gained three repairs
  published for the C and C++ plugin. Julia now gets two of them: type analysis leaves an
  integer operation on the bits of two floats untyped instead of refusing it (`14d6f49a`),
  and a call's borrowed input views are kept apart from the fresh outputs it writes, so
  Reverse no longer caches such an input as if those writes overwrote it (`14e3ea99`).
  The third, `cdada2f7`, follows constant pointer fields through indexed record copies in
  the `opt` plugin's handling of `__enzyme_autodiff` calls, which Julia does not use.
- A Reverse derivative that reads several fields of a `NamedTuple` or struct by a name
  known only at run time (`getfield(nt, name::Symbol)`) no longer corrupts the heap when a
  collection runs while it executes, for example one that another thread starts. The
  process died with `GC error (probable corruption)` or a segmentation fault in
  `ijl_apply_generic` / `jl_inst_arg_tuple_type`, typically on the next dynamic call that
  received the corrupted values. Enzyme marks the runtime functions `jl_f_getfield`,
  `jl_get_nth_field_checked` and `jl_types_equal` as only reading memory, but each can
  allocate: a field stored inline, such as a `Float64`, is boxed. GC lowering therefore
  kept nothing alive across their calls, including the `Ref` shadow that the derivative of
  the previous field read had just returned, and the allocation's collection freed it.
  `restore_safepoint_effects!` now gives these functions and their calls, direct or
  through `julia.call`, the effects of a GC safepoint before GC lowering, as it already
  did for functions defined in the module. Repair `allocating_runtime_safepoints`, with a
  testset in `test/gc_safepoints.jl`.

- A branch that reuses a `Const` buffer or allocates fresh storage can now
  raise `EnzymeRuntimeActivityError` when it reuses the buffer. If the call
  writes differentiated values and reads them back, separate zero shadows
  could silently lose part or all of the derivative in Forward and Reverse.
  The check also covers visible helper calls and can reject code that happened
  to share one shadow and give the right answer. Pass the buffer owner as
  `Duplicated(x, make_zero(x))`. The check runs at mixed-activity sites only.
  A function that always uses the same `Const` buffer can still give a wrong
  derivative. See the FAQ on temporary storage and repair `const_storage_error`.

- A derivative that calls a custom rule in two activities, where the rule's partials come
  from a nested `autodiff` call, links again. An example is `logbeta(x[1], 20.0) +
  logbeta(x[2], x[3] + 10)`: for `b > 8` the `logabsbeta` rule takes its partials from a
  nested Forward derivative of `loggammadiv`, and a beta-binomial log density calls
  `logbeta` in two activities. Reverse and Forward failed with `JIT session error: Symbols
  not found: [ fwddiffe2julia_loggammadiv_..._wrap_... ]`, then `Failed to materialize
  symbols`. Each rule body is emitted in a module of its own, and the first one that calls
  the nested derivative imports its code while later ones declare its entry. Since the
  JITDylib change (`46452949`), `nested_codegen!` made everything but a module's own entry
  local to it, including that imported entry, so the declarations linked against nothing.
  It now keeps the imported entry visible, and `internalize_imported_thunks!` makes it
  local once every module is linked, as before. Repair `imported_thunk_linkage`, with
  `test/rule_nested_thunk.jl` and a testset in `test/ext/logbeta.jl`.

- With Enzyme loaded from source instead of its package image (`--compiled-modules=no`,
  or `--compiled-modules=existing` with no cache for Enzyme), a Reverse derivative whose
  disjointness check follows a planned read into a `Const` argument no longer fails.
  On Julia 1.10 it raised `MethodError: no method matching isghostty(::Type{Vector{Float64}})`
  (method too new), and on Julia 1.12 and later ``UndefVarError: `isghostty` not defined
  in `Enzyme.Compiler` ``. The field walkers `visit_planned_field_at!` and
  `walk_planned_all_fields!` are generated functions that call `isghostty` while
  generating code, and a generator runs in the world where its method was defined.
  `compiler/const_args_disjoint.jl` is now included after `typeutils/jltypes.jl`, which
  defines `isghostty`. `test/source_loaded.jl` now runs on Julia 1.10 too, and checks
  planned reads of one field and of all fields with shared and independent vectors.
  Repair `source_loaded_const_reads`.

- On Julia 1.10, Forward over Reverse through `push!` or `append!` again computes
  correct Hessian-vector products in combined and split mode at batch widths 1 and 2.
  Since the grow-storage repair (`array_grow_storage_adjoints`), the outer Forward
  derivative could fail to compile with `AssertionError: length(parmsRemoved) == 0`,
  `IllegalTypeAnalysisException` or `cannot handle unknown binary operator: sub`.
  In split mode, a successful call could silently lose the second derivatives of
  elements read before the vector grew.

  The new forward rules move each tangent vector with its shadow and restore each
  vector to its own storage. In split mode, libEnzyme saves the shadow's data pointer
  before the resize and casts it back in the reverse pass. Forward repeats the cast
  for each tangent. Reusing the shadow's byte offset could point outside the tangent's
  storage because the two buffers can move independently.

  Repair `array_grow_forward_over_reverse`. libEnzyme build `80686675` is `33918224` plus
  the split-mode pointer fix. The base includes the extended `enzyme_const` analysis
  from `f9225657` and reports which operands come from constant arguments and which
  later writes affect only differentiable data.

- On Julia 1.10, a Reverse derivative that grows a vector with `push!` or `append!` no
  longer dispatches at run time or boxes an integer for the grow, so ReactiveKernels'
  `type_stability = :error` accepts such a derivative again, also with the grow in a loop.
  The grow-storage repair (`array_grow_storage_adjoints`) had made the augmented forward
  pass of every grow of an active vector call its helper through `jl_apply_generic`, with
  the grown length boxed, and the grow's reverse call its other helper the same way. A
  vector whose element type is known and is not a bits type, such as a vector of arrays,
  is never moved by those helpers, so its grow now calls neither. One whose element type is
  a known bits type calls them compiled for that type, directly. They are still called
  through `jl_apply_generic` where the type is not known, and in a derivative that an
  outer one may differentiate (Forward over Reverse), so that it differentiates them only
  where they run. One tape value serves every batch lane: the record of each lane the grow
  moved, linked to those of the lanes before it.

  Repair `array_grow_dispatch_free`.

- Reverse through `collect` of a comprehension with two `for` clauses whose inner range
  starts at a literal, such as `sum([u[i] * u[j] for i in 1:n for j in 1:i])` or its typed
  form `Float64[...]`, no longer stops with `EnzymeNoTypeError` ("Cannot deduce type of
  phi") on Julia 1.10. Such a `collect` carries the inner generator from one outer step to
  the next as one record, `{ { i64, {} addrspace(10)* }, [2 x i64] }`: the closure over
  `i` and the captured array, then the inner range. Type analysis types the range's
  literal start `Anything`, and the reverse pass counted a byte typed `Anything` as a
  possible float, found no float type, and stopped. The fix is native commit `36e4c343`
  (`TypeResults::anyFloat` tested `Integer` twice where the second test was meant for
  `Anything`; upstream EnzymeAD/Enzyme#3851, open, changes the same line), the second part
  of the padding-lane repair for C/C++ records. It reaches Julia in libEnzyme build
  `2011d7dd`, declared since dogfood `96b0c15d`, and every build this line declared after
  it carries it too, `53a4fcd8` included. Dogfood `8d569e33` with build `9b12ed29` still
  raised the error. `Enzyme.has_dogfood_repair(:reverse_phi_anything_bytes)` reports the
  fix, and `test/flatten_collect.jl` checks the untyped, typed and run-time-length forms
  against the same terms written as a filtered product.

- libEnzyme's type analysis no longer aborts the Julia process in `TypeTree::Lookup`
  (`Assertion pair.second == ConcreteType(BaseType::Pointer) || ... failed`) after a type
  conflict that it leaves to its next memory retry step. When a load or store gave its
  address a type that conflicts with what the address already had, the query was due to
  start again at the next step, but the load or store went on to read the type of what
  the address points to. Where the address held a `Float64`'s type rather than a
  pointer's, that read aborted. One Julia value of a union type is such an address: a
  boxed `Float64` on one path and an `Array` on another, whose data pointer, loaded from
  the same place, takes the `Float64`'s type. Loads, stores, `cmpxchg`, `nvvm` `ldu` and
  the `__atomic_*` calls now stop there, as the interprocedural calls already did, so the
  query starts again and, if the conflict remains at the last step, raises
  `IllegalTypeAnalysisException`. Nothing changes where no conflict is left to a later
  step.

  libEnzyme build `53a4fcd8` is `ccf38e61`, the native dogfood tip, plus the fix.
  Repair `deferred_type_conflicts`.

- On Julia 1.13, a static Reverse gradient through Enzyme's rule for
  `mul!(C, A::SparseMatrixCSC, B)`, with a `Const` matrix put in one tuple with active
  arrays, no longer writes the matrix's derivative into the `Const` matrix. The gradient
  came out 26.6 times too large for a 170 x 295 band matrix, and the matrix's stored
  entries, all 1.0 before, grew with every call. Julia 1.12+ passes such an argument to
  the rule in two operands, its data and an array of its inline roots (its array
  pointers), and Julia 1.13 passes a pointer into the tuple's own roots, which also hold
  the active arrays, where 1.12 passes a copy. The constant-field proof showed the
  matrix's arrays constant through that roots array and kept them as their own shadow,
  but the rule's argument setup read the proof's tag only at the data operand, so libEnzyme
  found the roots active and the rule received `Duplicated` with the primal arrays as the
  shadow. The tag at the roots operand now gives the rule the whole argument as `Const`.
  The proof takes the roots array as a read only when the argument's other fields can
  hold no derivative, as the integer sizes of a `SparseMatrixCSC` cannot. A `Const` array
  beside an active number in such an immutable, which on Julia 1.13 also received the
  array itself as its shadow and gave a wrong derivative for the number, again gets a
  shadow apart from the array, as before `constant_rule_arguments`. The same tag lets a
  `Forward` custom rule on Julia 1.13 receive a `Const` immutable of integers and an
  array, passed through varargs beside an active number, as `Const` without runtime
  activity, where it raised `EnzymeRuntimeActivityError` (`test/rules/rules.jl`,
  "Rooted constant with active non-rooted arg"); Julia 1.12 still needs runtime
  activity there. Julia 1.10 and 1.11 pass no argument in two operands and are
  unchanged.
  Repair `constant_rule_split_arguments`; the tests are `test/constant_rule_arguments.jl`
  and `test/rules/rules.jl`.
- Reverse again preserves the correct immutable value at each call when a loop
  constructs successive values in the same stack storage. The tagged-argument
  reread optimization treated Julia's `jtbaa_const` load tag as proof that a
  caller's later stores could not overwrite a callee's input. That tag only
  describes memory that is constant during the callee. It is now excluded from
  cross-call read summaries in Julia mode, so overwritten values remain cached.
  This repairs wrong gradients through three-element `SVector` recurrences with
  non-inlined helper calls. Ordinary C/C++ tagged-argument rereads are unchanged.

  libEnzyme build `f54bb665` is `6029aad9`, the native dogfood line, plus the fix.
  Repair `immutable_argument_cache`.

- Reverse mode no longer crashes with a segmentation fault in the first derivative of a
  function that is not inlined into a loop and calls a function returning an array and
  an active number, such as `Tuple{Vector{Float64}, Float64}`. The caller's buffer for
  that record is moved to the garbage-collected heap, and libEnzyme creates its shadow in
  the reverse pass only. In the forward pass the shadow is libEnzyme's undefined value,
  `nothing`, which the augmented call receives as the buffer of its shadow return.
  `fix_decayaddr!` copied that buffer in before the call and back after it: it read
  sixteen bytes of the system image after `nothing` and ran a write barrier with the
  first word as the object. Such a call now gets a zeroed buffer of its own, and nothing
  is copied back. Repair `undefined_shadow_sret`.
- A custom rule that takes an immutable holding `Const` arrays, such as Enzyme's own
  rule for `mul!(C, A::SparseMatrixCSC, B)`, now receives it as `Const` when the
  immutable sits inline in a tuple beside active arrays, as it does when passed on its
  own. Julia passes such an argument to the rule by reference: a pointer into the
  tuple's stack slot, `nocapture` `readonly`, with the argument's size
  (`enzyme_pointee_size`). The constant-field proof took that call for an escape of the
  whole slot. So every `Const` array stored into the slot got a zero-filled copy
  (`make_zero`) as its shadow, and the rule received `Duplicated` and computed a
  derivative into the copy that nobody reads. The proof now takes the call as a read of
  the argument's bytes. When every one of them holds constant data, it tags the call
  (`enzymejl_constant_rule_args`) and the rule receives that argument as `Const`; a
  callee carrying the tag is not shared with other derivatives. A field holding active
  data, or a merge of constant and active data, keeps its shadow, and the rule then
  receives the argument with one. For a `Const` 170 x 295 band `SparseMatrixCSC` put in
  one tuple with a `Duplicated` buffer and passed to a non-inlined step that calls
  `mul!`, a static Reverse gradient took 15.7 us and 38,656 bytes on Julia 1.10.12. It
  now takes 1.0 us and allocates nothing, as with plain arguments, and gives the same
  gradient. Julia 1.12 passes the matrix's array pointers to the rule in a separate
  array of roots, which the proof reads the same way: on 1.12.7 the gradient took
  17.0 us and 38,432 bytes and now takes 1.2 us and 32 bytes, as with plain arguments.
  A rule on an immutable of a `Const` array and a number, built in such a tuple, still
  raises `CallingConventionMismatchError` on 1.12, as before: its data and its roots get
  different activities. When later writes may reach the matrix, the rule's
  `overwritten` flag for it stays set and `augmented_primal` still copies it, as for a
  plain `Const` argument. Repair `constant_rule_arguments`; the test is
  `test/constant_rule_arguments.jl`.
- libEnzyme's type analysis no longer aborts the Julia process (`Performed illegal
  ConcreteType::orIn`) when a `getelementptr` whose index takes several constant values,
  such as a `phi` of `0` and `1`, reaches offsets that put different types at one place of
  its pointer operand. Two neighbouring slots of an array that hold a `Float64` box and a
  `Float32` box do. The offsets' layouts were merged with a union that aborts on a
  conflict. They are now merged with a checked union, and the first layout that does not
  merge goes through the same update as any other conflicting type: type analysis starts
  again with relaxed memory types, and only if the conflict remains at the last step does
  it raise `IllegalTypeAnalysisException`. On Julia 1.10 without `boxed_array_elements`,
  the dynamic `collect` of a generator of `Float64` and `Float32` values that aborted now
  raises a Julia exception and the process lives: Reverse raises `EnzymeNoTypeError` and
  Forward `EnzymeNoDerivativeError`, both at the `Float64` that LLVM stores as two integer
  halves. With that repair, as on this line, it gives the derivative as before.

  libEnzyme build `67292cb8` is `8c0a239e`, the native dogfood tip, plus the fix.
  Repair `gep_offset_conflicts`.
- First-order Forward and Reverse derivatives of complex elementary functions
  use analytic partials at Base's exact-zero shortcuts. This repairs `exp`,
  `expm1`, `sin`, `cos`, `sinh`, `cosh`, `asin`, `acos`, `asinh`, `atan` and
  `atanh` on the axes, and `sinpi`, `cospi` and `sincospi` at integer and
  half-integer real parts. Base still computes the primal, preserving its
  values and signed zeros. Repair `complex_elementary_axes`.
- Complex{Float32} `inv`, `1/z` and `sqrt` pass their complex arguments by
  value to the native math rules even when their return value needs no sret.
  This carries the compiler repair from EnzymeAD/Enzyme.jl#4150, preventing
  uninitialized primals, zero derivatives and a Forward compiler abort in
  a conditional complex inverse. Repair `complex_math_lowering`.
- Caller-owned allocation pools (`-enzyme-pool-allocations=caller`) now work on
  32-bit targets, including wasm32. libEnzyme build `9dcddc17` is `dc3b7ec8` plus
  target-width allocator signatures, size arithmetic, headers and overflow checks,
  and WebAssembly-compatible linkage for the shared thread-local pool binding.
  `__enzyme_pool_create` and `__enzyme_pool_destroy` are defined on 32-bit targets
  even with pooling off. The padded 16-byte block header preserves alignment;
  the Linux-only per-thread mode keeps its existing 64-bit target scope.
  `Enzyme.has_dogfood_repair(:caller_pool_32bit)` reports the build. With the LLVM 21
  plugin, the reported EpiNow2 wasm32 module now links and its values and gradients
  equal the pooling-off build bit for bit at t=100, 230 and 761. Julia's allocator
  configuration is unchanged.

- Forward and Reverse derivatives of complex powers now retain both input
  derivatives on the real axis, including integral floating-point exponents.
  Base's signed-zero primal values are preserved; real/complex input promotion,
  batched seeds and strong zero are supported. For example, the derivative of
  `imag(cis(h)^k)` at `h = 0` is `k`, rather than `1`, for nonzero floating-point
  `k`. `Enzyme.has_dogfood_repair(:complex_power_derivatives)` reports the repair.

- The `SpecialFunctions.gamma_inc` rules keep finite first-order shape and argument
  derivatives at huge finite shapes. Near the transition, a differentiated uniform
  expansion replaces a series whose work grew with the square root of the shape.
  The argument partial uses a Stirling-scaled density, also improving its accuracy
  at moderate shapes. The inverse incomplete-gamma rule shares these partials.
  `Enzyme.has_dogfood_repair(:gamma_inc_large_shape)` reports the repair; it changes
  derivative evaluation, leaving the SpecialFunctions primal unchanged.

- FFTW complex discrete Fourier transforms now support ordinary Forward and Reverse
  differentiation, including planning inside the differentiated function, precomputed
  plans, real-input conversion, inverse scaling, in-place transforms and `mul!`.
  The optional FFTW extension handles plan metadata and the opaque execution call;
  derivative buffers may use different layouts from the primal buffers.
  `Enzyme.has_dogfood_repair(:fftw_complex_transforms)` reports this Julia-source repair.

- Static Reverse through the clang or `opt` plugin of C or C++ no longer copies into the
  tape an array that a callee reads, in two shapes where nothing can overwrite it; the
  reverse pass reads the array again. Both occur in the delay convolution of
  ReactiveKernels' emitted EpiNow2 gradient (`rk_epinow2_lp_reports`), whose two operands
  went into a ragged cache of 16 bytes per step.
  - A view received by value. clang passes a C++ struct such as an `array<double>` view as
    a read-only `byval` copy once the arguments no longer fit in registers, and loads its
    data pointer without a TBAA tag. Linking the callee's new output block into the
    context's owner list then counted as possibly overwriting what the callee read through
    that pointer. Nothing writes such a copy during the call (`readonly`, and either
    `noalias`, or `byval` and not captured), so its data pointer now counts as one the
    callee received.
  - An array passed straight to a callee as a pointer argument, followed by a store of a
    number with a TBAA tag, such as the `int` status a wrapper stores through an output
    pointer. The TBAA rule of `view_data_reread` covered only reads through loaded
    pointers. libEnzyme now collects the tags with which the callee reads through the
    argument: loads of numbers only, also through direct calls whose bodies it can read.
    The store overwrites the array only if one of those tags may alias its own. Julia
    code goes through the same analysis.

  In ReactiveKernels 0.1.598's EpiNow2 module, the augmented `rk_epinow2_lp_reports` now
  makes 6 pool allocations and 5 stores of a `double` instead of 7 and 7. Those are the
  counts of a version of it that links its output block only after its loops. A minimal
  reproducer of the convolution keeps no copy and gives the same gradient bitwise. Its
  variant with later calls (`-DRK_CALLS`) still keeps its copies: a later call there writes
  through the constant address `inttoptr (i64 -8 to ptr)` on a path that neither a
  `noundef` length nor the branches the rule reads rule out, and that still counts as a
  write to any memory.

  libEnzyme build `31b523ad` is `96c870b1`, the native dogfood tip, plus the fix.
  `Enzyme.has_dogfood_repair(:byval_view_reread)` and
  `Enzyme.has_dogfood_repair(:tagged_argument_reread)` report it. The libEnzyme tests
  `test/Enzyme/ReverseMode/cache-fresh-array-byval-view.ll`,
  `cache-fresh-array-byval-view-captured.ll`, `cache-tbaa-later-store-callee-argument.ll`,
  `cache-tbaa-later-store-callee-untagged.ll`, `cache-tbaa-later-store-after-callee.ll` and
  `cache-tbaa-later-store-after-callee-char.ll` cover it.
- Reverse through `push!`, `append!` or `sizehint!` on Julia 1.10 no longer loses the
  gradients of a vector's original elements when the call moves the vector to new storage.
  Julia 1.10 grows a `Vector` through the runtime's `jl_array_grow_end`, which moves it once
  its capacity runs out, and the rule grew the shadow the same way. The reverse code of what
  ran before the grow, such as the copy that made `v = x[1:k]` (whose `memmove` keeps the
  shadow's data pointer on its tape) or a load of `v[1]`, then added into the shadow's old
  storage, while the code after the grow, the grow's own reverse and every later read of the
  shadow's header used the new one, so the retained elements' adjoints never reached `x`, and
  no error was raised: `v = x[1:3]; push!(v, v[1]); sum(abs2, v)` gave `[2x₁, 0, 0]` for
  `[4x₁, 2x₂, 2x₃]`, `append!(v, v...)` gave `0`, and `copy(x)` in place of `x[1:3]` gave
  `[2x₁, 2x₂, 2x₃]`. The rule for `sizehint!` resized the shadow too, which on 1.10 can move
  it as well: `v = x[1:3]; sizehint!(v, 100); sum(abs2, v)` gave `0`. The augmented forward
  of a grow now moves a shadow that has to move into a buffer of its own and keeps its old
  storage alive; the reverse of the grow copies the retained adjoints back, frees that buffer
  and puts the shadow back on its old storage, as `array_storage_adjoints` does for
  `_deleteend!` and `sizehint!` on Julia 1.11 and later, where these programs were already
  right. In reverse mode `sizehint!` leaves the shadow's storage alone, since a hint changes
  no element. In split mode (`ReverseSplitWithPrimal`, or a call the derivative splits) the
  reverse function reloaded the shadow's data pointers from its header after the grow, and so
  added into the buffer the grow's reverse frees; libEnzyme now keeps the address a shadow
  load read when a later resize may reach its array, and rebuilds the pointer from it.
  libEnzyme build `6029aad9` is `aab4671e`, the native dogfood tip, plus that change.
  `test/array_grow_storage.jl`; `Enzyme.has_dogfood_repair(:array_grow_storage_adjoints)`
  reports it.

- Reverse through repeated run-time splats of mixed-activity elements now adds every
  scalar contribution instead of keeping only the last reverse write-back. This covers
  separate calls and repeated arguments in one call, preserves nonzero input shadows,
  and applies to batched derivatives. Mutable fields continue accumulating in place.
  The repair is reported as `splat_mixed_accumulation`.

- Under static activity with checked disjoint `Const` arguments (`const_origin_writes`),
  a later zero-fill (`fill!(z, 0.0)`, lowered to `memset`), constant store, `memcpy`, or
  `memmove` through a differentiable pointer no longer forces an earlier BLAS product or
  read of `Const` memory to copy its matrix into the reverse tape. Under the disjointness
  check, activity analysis holds every pointer derived from a `Const` argument constant,
  so any non-volatile write through an active pointer cannot overwrite `Const`-origin
  memory regardless of what value it writes. libEnzyme build `9c334988` is `31b523ad` plus this 5-commit patch (the same patch as `90c49e24` on `528cc75e`, GO `1ojdcra`). It also
  tracks `Const` pointers read back from stack-slot fields, classifies recursive writers
  of fresh argument-owned storage (such as `Base.copyto!` unaliasing its source), and
  treats an unexposed bodyless allocation where branches join as new to calls in those
  branches while keeping storage a helper function may have exposed cached. On the Julia
  side, Enzyme.jl now rejects mixed-activity sites only where they can expose written
  `Const` memory (allowing read-only merges, merges with newly allocated arrays,
  non-returning paths, and runtime copies of `Const` arrays), gives up once per
  derivative if a disjointness walk exceeds 1,024 objects, and builds a compile-time read
  plan from the LLVM IR so each call's disjointness check walks only the `Const` fields
  and array elements the compiled code actually reads instead of traversing unread
  metadata attached to a `Const` callable. Declared in `deps/dogfood_libenzyme.toml` and
  registered as repair `const_origin_pointer_writes`.
- The first Reverse gradient of a function whose argument, passed by value, is a large
  tuple or struct with fields of several types no longer grows to tens of gigabytes while
  libEnzyme analyses its types. Enzyme copies such an argument into a stack slot with its
  full type layout, and the optimizer splits the copy into one store per field, each
  through its own `getelementptr`. Dogfood keeps type layouts past libEnzyme's 500-byte
  inference limit (`explicit_type_layouts`), and each of those `getelementptr`s took a
  copy of the rest of the layout, so memory grew with the square of the argument's size:
  a 28.8 KB tuple stored as 3,601 fields (a layout of 85,252 entries) reached a 12 GiB
  limit after 22 minutes on Julia 1.13.1, where registered Enzyme 0.13.221 runs the same
  tests at 3.0 GB. libEnzyme build `84ead717` is `49e1ca7a` plus the change: a
  `getelementptr` into a layout that runs past 500 bytes takes only the bytes its loads,
  stores and constant-length memory copies reach, and any other use keeps the rest of the
  layout. The same tests then pass at 3.8 GB.
  `Enzyme.has_dogfood_repair(:field_gep_extent)` reports it. `49e1ca7a` is `528cc75e`, the
  build of the `view_data_reread_sret` entry below, plus a native repair for static Reverse
  through the C++ plugin, which types copies of records at a run-time offset and a `memset`
  past a declared record pointer; that repair reaches Julia with this build.
- Reverse with an `Active` return through a function whose result inference can only
  narrow to a small union with a float, made by a splat or a dynamic call, now compiles.
  `f(x, k) = (u = [1.0]; vs = [x[1:k]]; sc(u..., vs...))` returns `Union{Float64,
  Vector{Float64}}`, since inference cannot tell which splatted elements reach which
  argument of `sc`, and Reverse raised `Enzyme Internal Error
  (rewrite_union_returns_as_ref[2])`. Reverse runs such a function split and boxes a
  float shadow return as a `Ref`, finding the allocation each shadow return came from. A
  shadow that the run-time rule of a splat or dynamic call returns is loaded from the
  array the rule returns, and the search did not know that load; that shadow is already
  the rule's `Ref` box, so it now needs no rewrite. Forward mode was not affected.
  Repair `splat_union_return_shadow`.
- On Julia 1.12 and later, Reverse through a splat of a tuple whose elements hold a float
  and an array, beside an array, `f(ts..., us...)` with `us = ((a, v), (b, w))`, now gives
  the gradient instead of raising `MethodError: no method matching
  setindex!(::Core.SimpleVector, ...)`. Since Julia 1.12 the optimizer passes each tuple
  argument of `Core._apply_iterate` as a `Core.SimpleVector` of its elements. Each element's
  shadow there is a `Ref` box that the callee accumulates into, and the reverse pass then
  stored the box's value back into the `Core.SimpleVector`, which cannot be written. It
  now leaves a shadow box in place wherever the container holds it, which also stops it
  replacing such a box in a `Vector{Any}` with an unboxed copy. Julia 1.10 keeps the tuple
  and was not affected, nor was Forward mode. Repair `splat_svec_element_shadows`.
- On Julia 1.10, Reverse through an immutable element with a float field of an array
  whose element type is abstract, such as a `(Float64, Vector{Float64})` read from a
  `Vector{Any}`, now gives the gradient when the element is passed to a call that
  inference does not see through, or into a tuple built at run time, as a splat
  `f(ts..., (v[1], v[2])...)` builds it. Before, it raised `MethodError: no method
  matching getindex(::Tuple{Float64, Vector{Float64}})` or `MixedDuplicated(::Tuple...,
  ::Tuple...)`. Such a callee takes the element's shadow as a `Ref` it accumulates into,
  while the shadow array holds a plain record. Since repair `boxed_memory_read`, Julia
  1.11 and later read such an element through a runtime call whose rules hand out its
  shadow as a `Ref` and add the `Ref`'s value back into the shadow array's slot in the
  reverse pass; Julia 1.10 now does the same through `jl_arrayref`. Repair
  `boxed_array_read_julia110`.
- Static Reverse through the clang or `opt` plugin on a 32-bit target such as wasm32 no
  longer copies a constant matrix that x86-64 rereads under the `view_data_reread` rules
  below, when the later writes go into arrays that calls return through a stack slot. clang
  returns a C++ `{ ptr, i64 }` array by value on x86-64, but on wasm32 through an `sret` slot
  that the caller then loads the data pointer from, and those rules counted a later call's
  array as new memory only when it came back by value. A pointer loaded from a stack slot now
  counts as new memory when the slot's field only ever holds null or memory allocated during
  its function's call: every write into it is a call returning such memory through the slot
  as its `sret` result, a store of such a pointer, a zero `memset` or a copy of another such
  field, and the slot's address goes nowhere else. That suffices inside a later call's body;
  in the caller after the call, every call that puts memory into the slot must also come
  after it, and the call must be outside loops. A slot Enzyme moved to the heap, as it does
  in a function it differentiates as a callee, still counts as a slot. In ReactiveKernels'
  EpiNow2 sampler gradient (0.1.598, `__restrict` outputs) exported to wasm32-wasip1, the
  augmented `rk_cpp::matrix_vector` calls `malloc` once and makes 4 cache stores of a
  `double`, as on x86-64, instead of 18 and 17, and the module allocates 8 caches instead
  of 25. Its gradients at the reporter's three points (t = 100, 230 and 761) are
  bit-identical to those of `2011d7dd`, and in Node the gradient at t = 761 takes 14.7 ms
  instead of 30.0 ms. The change leaves x86-64 output unchanged. Julia returns structs
  through `sret` slots too, so Julia modules go through the same rule; Julia's cache,
  struct-return and registry tests and the canaries give the same results as with
  `2011d7dd` on Julia 1.10, 1.12 and 1.13.
  `Enzyme.has_dogfood_repair(:view_data_reread_sret)` reports the build. libEnzyme build
  `528cc75e` is `9423ee9f`, the native dogfood tip, plus the change. `9423ee9f` is
  `2011d7dd` plus a native-only repair without a Julia name, which checks a packed ragged
  cache's old capacity on its own before growing it; it reaches Julia with this build. The
  libEnzyme tests
  `test/Enzyme/ReverseMode/cache-fresh-array-later-helper-sret.ll`,
  `cache-fresh-array-later-sret-slot.ll` and `cache-fresh-array-later-sret-slot-callee.ll`
  cover it; in `cache-fresh-array-later-helper-sret-view.ll` (a helper fills the slot with a
  pointer it received) and `cache-fresh-array-earlier-sret-slot-view.ll` and its `-callee`
  variant (the slot was filled before the call) the copy stays.
- Forward over Reverse through `logbeta` or `logabsbeta` with an integer argument, such
  as `logbeta(x, n::Int)`, or with arguments of two floating-point types, no longer
  raises `IllegalTypeAnalysisException`. This is the second derivative of a negative
  binomial log density at an integer count, `logpdf(NegativeBinomial(r, p), k)`. The
  scalar partials of the `logabsbeta` rule (repair `logbeta_partials`) had a type that
  depended on which argument was larger, `(Float64, Int64)`, `(Int64, Float64)` or
  `(Float64, Float64)`, and Forward mode differentiates the rule's reverse pass, where
  it cannot differentiate that union. The partials are now computed at the
  floating-point type of the promoted arguments, the type SpecialFunctions evaluates
  `logabsbeta` at, and first derivatives are unchanged up to rounding in that type.
  Repair `logbeta_mixed_type_partials`.
- Reverse through a splat of an array into a call, `f(v...)` where inference does not know
  the length of `v`, now gives the right gradient when the primal changes `v` after the
  call. Before, it gave a wrong gradient without an error: `r = *(v...); v .= 0` gave zero,
  and so did a callee that writes `v` during the call.
  Such a splat runs as `Core._apply_iterate`, which Enzyme differentiates at run time. Its
  reverse pass calls the callee's adjoint with the splatted elements again, and it read
  them from `v` as it found `v` then. The augmented forward pass now keeps the elements it
  passed, with their shadows, for the reverse pass, for every splatted argument but a
  tuple, a named tuple or a `Core.SimpleVector`, whose elements cannot change. It keeps
  them whatever the call's `ModifiedBetween` says, which covers only writes after the call,
  not the callee's own. The rules also gave the elements of each splatted argument the
  `ModifiedBetween` entry of the operand before it, the function's for the first argument,
  so a callee could skip caching what it reads through an element that the primal changes
  later. Forward mode was not affected. Repair `splat_overwritten_arguments`.
- On Julia 1.10, Reverse and Forward through an array whose element type has several
  layouts give the derivative instead of aborting the Julia process in libEnzyme's type
  analysis (`Performed illegal ConcreteType::orIn`). Such an array arises from a dynamic
  `collect` of a generator of `Float64` and `Float32` values, as in
  `sum(Base.inferencebarrier(collect)(isodd(j) ? w * j : Float32(w) * j for j in 1:k))`:
  `collect` widens to a `Vector{AbstractFloat}` that holds `Float64` and `Float32` boxes
  side by side. Loads and stores of the elements of an `Array` with such an element type are
  now marked as holding references with no common layout (`enzyme_opaque_element`), as they
  already were for `Memory` on Julia 1.11 and later, so type analysis no longer merges the
  layout of one element's box with the next's. And where LLVM splits a floating-point
  value into the two integer halves of its bits to store it, as Julia 1.10 does to box the
  `Float64` arm of a `Union{Float32, Float64}` value, it is stored whole again before
  differentiation: type analysis could not type the halves, and Forward mode has no
  derivative of a bit shift. A splat of such a generator, `+((isodd(j) ? w * j :
  Float32(w) * j for j in 1:k)...)`, which raised `IllegalTypeAnalysisException` on every
  Julia version, now gives the derivative too: the splat collects it with `collect`
  instead of pushing its values into a `Vector{Any}`. A `collect` that inference sees,
  `sum(collect(gen))`, still raises `IllegalTypeAnalysisException` on every Julia version.
  Repair `boxed_array_elements`.
- A splat of a generator into a call, such as
  `hcat((cos.((w * j) .* x) for j in 1:k)...)` where inference does not know `k`, is
  differentiated in Forward and Reverse mode. Such a splat runs as
  `Core._apply_iterate`, which Enzyme differentiates at run time by reading each
  splatted argument by index. A generator has no index: it raised
  `MethodError: no method matching getindex(::Base.Generator, ::Int64)`, and a generator
  whose closure captures only arrays silently got a zero Reverse gradient. Such an
  argument is now collected in a differentiated call first, so its closure is
  differentiated as the primal runs it. The same holds for the other iterables without
  an index (`Iterators.map`, `zip`, `Iterators.filter`) and for numbers splatted where
  inference does not know their type, which raised `MethodError` for `iterate(::Const)`.
  Splatted tuples, named tuples and arrays are differentiated as before. Repair
  `splat_iterables`.
- Static Reverse through the clang or `opt` plugin of C or C++ that reads an array element
  only past a loop's first iteration no longer stops with `Illegal updateAnalysis` when the
  array sits behind a header in the same allocation. For a loop index whose trip count is not
  a constant, type analysis typed an address computed from the index at the index's start
  value alone. A branch inside the loop can rule that value out: in a loop from `i = 1`,
  `if (i > 1) out[i - 2]` with `out = block + 16` folds to `block + 8 * i`, which at `i = 1`
  is `block + 8`, the header's second pointer, and that conflicted with the `double` read
  there. Type analysis now keeps only the index values the branches guarding the address
  allow. If they allow none, it takes the first later value of the induction they allow, and
  if there is none up to `-enzyme-max-int-offset` (100), it leaves the offset unknown. An
  address in its loop's header, or whose index is not an induction of a loop that contains
  it, is typed as before. A minimal program of this shape gives the exact gradient with the
  fix; before, the pass exited 1. Julia code goes through the same type analysis, in which
  only such a guarded address is typed differently.
  libEnzyme build `2011d7dd` is `36e4c343`, the native dogfood tip, plus the fix.
  `Enzyme.has_dogfood_repair(:guarded_induction_offsets)` reports it. The libEnzyme test
  `test/TypeAnalysis/guarded_induction_offset.ll` covers it.
- Static Reverse through the clang or `opt` plugin no longer copies a constant matrix
  that a callee reads through a pointer it loads from an argument after a call. An
  example is `const double* a = m.data` in a non-inlined
  `matvec(context&, const view& m, const arr& x)`, after the callee allocates its result
  with an out-of-line `filled(ctx, rows, 0)`. Any write in the caller after the call
  counted as one that may overwrite every memory the callee read through a loaded
  pointer, so the augmented callee copied each matrix element into a cache. In
  ReactiveKernels' emitted EpiNow2 sampler gradient, that was the 760 × 760 GP basis,
  written into 8 caches per gradient (35–37% of its profile). Three kinds of later
  write in the caller are now told apart, and one in the callee:
  - A call that, of the memory that existed before it, writes only what its pointer
    arguments point to is now a local write when those arguments are uncaptured local
    memory. The call qualifies by its memory attributes, or by its body, such as a
    runtime helper that allocates an array and links it into the context it receives.
    Whether a local is captured is now decided by following calls without `nocapture`
    into the callee's body, since LLVM infers no attributes for `linkonce_odr` helpers.
    A body may also write arrays that its calls to such a helper returned, and arrays
    it allocates only when they are not empty, through a pointer that is null (or,
    as clang folds a null pointer less one, a constant) on the path for length 0,
    when a branch on that length keeps the write off that path.
  - A write into memory that a later call allocated and returned counts as a write
    into new storage, as for a `malloc` result.
  - A later store of a number with a TBAA tag, such as a wrapper storing an `int`
    status through an output pointer, now overwrites only reads whose own tag may alias
    it, as LLVM's optimizer already assumes. A read without a tag, a `char` store and
    a store of a pointer still count as writes to any memory.
  - Inside the callee, a store into an array it allocated itself, such as the result
    `filled` returns (or the `calloc` an inlined `filled` makes, or a block from an
    allocator registered with `__enzyme_allocation_like`, such as ReactiveKernels'
    workspace), no longer counts as one that may overwrite the matrix. That holds when
    no pointer into the new array can have reached the view by the time the callee
    loads `m.data`: it is reachable only through other new objects, such as the owner
    node linked into the context, or through memory that the load's TBAA tag says it
    cannot read, such as the context's list head. Nothing that may run in between may
    be a call other than an allocation or a `free`, or a store of a loaded pointer or
    an integer into older memory the load may read. This needs no assumption about
    which memory the arguments share. Before, only the `Const`
    origin rule excused such stores, and since libEnzyme `f50f62ed` that rule applies
    only where Enzyme.jl checks `Const` disjointness at each call.

  The reverse pass rereads the matrix instead, under runtime activity too. In the
  reporter's reproducer, the augmented `matvec` no longer allocates a rows × cols cache.
  The EpiNow2 module also stores its result through two output parameters after the
  call, and as far as the code shows they may point into the basis. Once both are
  `noalias` (C `__restrict`, which ReactiveKernels emits since 0.1.595), the augmented
  `rk_cpp::matrix_vector` of the module ReactiveKernels `main` emits makes no cache
  store of a `double` (13 before) and calls `malloc` once instead of 12; in the module
  of ReactiveKernels before 0.1.565 it calls `malloc` 3 times instead of 14. Without
  them it still copies. Gradients are unchanged: at ReactiveKernels' 16 EpiNow2
  points they equal those of the previous build and match Stan to 8.2e-8.
  Julia modules go through the same rules with Julia's TBAA tags; Julia's cache tests
  and canaries give the same results as before. Memory that a BLAS or other foreign
  call reads carries no tag, so such calls still copy their inputs after a later store
  of a number. A callee whose callers make different later stores may now be
  differentiated once per distinct set of tags, at most 8 tags per set.
  `Enzyme.has_dogfood_repair(:view_data_reread)` reports the build. libEnzyme build
  `11a802b5` is `a7114796` plus the native change: the patch of `47126a75`, which was
  cut on `e1fb0f5d`, and the rule for the callee's own new array. It is the same patch
  as `59bb114d`, cut on `8a4cb8fc`; a measurement that names `59bb114d` ran on that
  cut. The libEnzyme tests
  `test/Enzyme/ReverseMode/cache-argmem-writer-*.ll`, `cache-tbaa-later-store*.ll` and
  `cache-fresh-array-*.ll` cover the rules, and their negatives keep the copy.
  `typedlaterwrite.ll` now expects an integer store tagged `long` to leave the doubles
  uncached, while a `double` store and an untagged integer store still copy them.
- Static Reverse through the clang or `opt` plugin of C++ that factors a matrix with
  Eigen's `LLT` (Eigen 5.0.1, `Eigen::LLT<Eigen::MatrixXd>`) now compiles, and the
  gradient of `log det(A)/2` is `inv(A)/2` (its lower triangle, off-diagonal entries
  doubled), at sizes that take the unblocked factorization and the blocked one. It
  stopped with `Cannot deduce type of integer`, and with `-enzyme-loose-types=1` the
  derivative crashed. libEnzyme had three defects there:
  - The reverse remakes, before the reverse of each iteration, a stack object that
    lives for one iteration of a loop (a C++ temporary: here the `Block` objects
    `llt_inplace::unblocked` makes for each column), and replays the stores into its
    shadow. It asked type analysis whether each store was of a float, and stopped where
    nothing typed the memory: a field written only with the constant 0. A store of zero
    is now replayed without a type, since zero is the shadow of a null pointer and of an
    integer, and a float's zero adjoint.
  - Vectorized code takes the absolute value of a double on its bits,
    `x & 0x7FFFFFFFFFFFFFFF`, as Eigen's packet `abs` does in the L1 norm
    `LLT::compute` takes. An `and` that clears only the sign bit of a float, and whose
    result is used as that float, is now typed and differentiated as `fabs`; the reverse
    stopped there with `cannot handle unknown binary operator`. A double's bits masked
    this way and used as an integer stay an integer.
  - A split reverse (the reverse of a call whose arguments are overwritten after it, or a
    `ReverseSplit` thunk) first replays the primal code to recompute the values it needs.
    It dropped from that replay the stores into an object the reverse remakes in a loop,
    also where the replay itself reads the object: Eigen's column division read the
    column pointer from an unwritten `Block`, and the derivative indexed the column's
    shadow with garbage and crashed. Upstream Enzyme had already fixed this in
    EnzymeAD/Enzyme #3969 and #3970, merged on 6 December 2026 (the dogfood line is
    based on upstream as of 4 December): where the replay reads such an object, it keeps
    the stores into it, and the object itself if it is made inside the loop. Both are
    backported unchanged.
  Julia gives Enzyme an absolute value as `llvm.fabs`, not as a mask. The other two
  defects are in code Julia derivatives share, but no Julia program was measured to
  reach them. libEnzyme build `a3d684b9` is `f413cd6f`, the native dogfood line, plus one
  commit that holds the first two changes, the two upstream commits and a test.
  `Enzyme.has_dogfood_repair(:integer_sign_mask_fabs)` and
  `Enzyme.has_dogfood_repair(:per_iteration_block_rematerialization)` report them.
- C and C++ code differentiated through libEnzyme's clang or `opt` plugin can take its
  temporary arrays from its own allocator and give each block back inside the
  differentiated code, such as a workspace with free lists that a loop takes from and
  gives back to on every iteration. `__enzyme_allocation_like` registered the allocator
  and the deallocator that frees shadows, but the program's own calls of that
  deallocator were not frees: Reverse stopped with `No augmented forward pass found`,
  Forward with `No forward mode derivative found`. Registering the deallocator as
  `"free"` as well helped only one that takes the block first, and Forward through a
  function that also called `free` aborted, a callee's augmented forward pass leaked one
  workspace block per shadow, a free list keeping size class and link in one word
  stopped with `Illegal updateAnalysis`, and an `enzyme_const` workspace kept in a
  context passed to functions with custom rules stopped with `Mismatched activity`.
  libEnzyme build `f413cd6f` is `8a4cb8fc` plus the change. It makes the registered
  deallocator the program's free whatever argument takes the block, frees every shadow
  with the same deallocator and arguments (also in a callee's augmented forward pass),
  keeps allocator and deallocator bodies out of type analysis, and follows the
  constant-data proof into a custom rule's augmented forward and reverse passes when
  they do not read the shadow of the argument. Julia code registers no such allocator;
  of these changes only the shadow freed in a callee's augmented forward pass can reach
  it, through `Libc.malloc` and `Libc.free`.
  `Enzyme.has_dogfood_repair(:allocation_like_deallocators)` reports it.
- An `InlineABI` derivative on Julia 1.13 no longer fails to link in its caller with
  `Symbols not found: [ julia.gc_alloc_bytes, julia.safepoint ]`, after which the process
  waited forever. Enzyme declares `julia.get_pgcstack` as a call that reads no memory, so the
  `InstCombine` of `fixup_callconv!` (run for `InlineABI` since the repair
  `inline_return_roots`) moved a function's getter out of its entry block, or dropped it.
  Julia's GC lowering looks for the getter only there: it left the function's GC intrinsics
  unlowered, and rooted none of its values. The thunk now gets Julia's declaration of the
  getter back, and each of its functions a getter at the start of its entry block.
  `Enzyme.has_dogfood_repair(:inline_abi_pgcstack)` reports it.
- A warm combined Reverse gradient no longer allocates a Reverse cache of Julia references
  on every call where LLVM copied the cache's allocation for each path into it and merged
  the copies again. Jump threading copies a block that allocates a cache for each of its
  predecessors, and a later SimplifyCFG hoists the two allocations back into one.
  LLVM keeps only the metadata kinds it knows on what it merges, so the allocation lost
  libEnzyme's `!enzyme_cache_alloc` tag, and the tracked-tape pool no longer recognized it
  as a cache: it dropped the cache's release and left the allocation. A gradient of a
  ReactiveKernels nested plate on Julia 1.10.12 allocated one such 24-byte cache on every
  call, which `Profile.Allocs` reports as `CorruptType` at the plate loop's `tables[index]`
  (Bruno's `joint:pkqt` model: 2,480 bytes per warm gradient, now 2,448 with the gradient
  unchanged). Right after libEnzyme makes a derivative that may use the pool, each tagged
  allocation now also gets the call-site attribute `enzymejl_tracked_tape`, which LLVM
  merges only between equal calls and keeps, and the pool takes either as the mark of a
  cache. `Enzyme.has_dogfood_repair(:merged_tracked_tapes)` reports it; the test is in
  `test/tracked_tape_pool.jl`.
- A Reverse compile no longer segfaults in `keep_unpooled_tapes!` where the release of a
  cache the pool does not take reaches the value it was looked up from on two paths: a phi
  that takes that value on two edges, or one edge passing the value and the other a pointer
  into it. `erase_unused_tape_lookup!` queued the value twice and read the operands of the
  copy it had already erased (`LLVMGetOperand` on freed memory, seen in a Julia 1.13.1
  compile of a gradient through DifferentiationInterface). Each lookup is now erased once.
  `Enzyme.has_dogfood_repair(:unpooled_release_lookups)` reports it.
- Reverse through `BLAS.symv!` and through `mul!(y, Symmetric(A), x)` with a real
  matrix now gives the diagonal of `A` its adjoint (EnzymeAD/Enzyme.jl#3586,
  "`Symmetric(A) * x` loses diagonal adjoints"). `symv` reads only one triangle of `A`,
  so a stored off-diagonal entry stands for two entries of the symmetric matrix and its
  adjoint is `α * (x[i] * ȳ[j] + ȳ[i] * x[j])`, which `syr2` adds; a diagonal entry's is
  `α * x[i] * ȳ[i]`, half of what `syr2` adds there. libEnzyme's reverse rule saved the
  diagonal of the shadow of `A`, ran `syr2`, and then copied the saved diagonal back, so
  `dA[i, i]` kept what it held before and never received its adjoint. It now keeps half
  of `syr2`'s addition on the diagonal, as its rule for `symm` already did. Off-diagonal
  entries and the adjoints of `x`, `y` and `β` were right before and are unchanged.
  libEnzyme build `4671688b` is `f50f62ed`, the native dogfood tip, plus the native change.
  `Enzyme.has_dogfood_repair(:symv_diagonal_adjoint)` reports the repair.
  `test/symv_diagonal.jl` checks every entry of the gradient of `A`, and those of `x`,
  `y` and `β`, against central differences and the closed form: both triangles, n from
  1 to 3, `Float64` and `Float32`, and a view whose leading dimension is larger than n
  with a shadow that already holds values.
- Reverse through `BLAS.symv!`, and through `mul!(y, Symmetric(A), x, α, β)` with a
  real matrix, now compiles when `α` is active. The adjoint of `α` is `dot(ȳ, A x)`,
  which libEnzyme's reverse rule computes with a second `symv` call. That call left
  out `uplo`, so each of its arguments from `n` on sat one place to the left. Through
  the Fortran ABI that Julia's BLAS calls use, the rule then took the type of the
  hidden length of `uplo` from the next parameter, `incy`, a pointer, and built an
  integer constant of that type, which is invalid. On Julia 1.10 (LLVM 15) the
  constant read an uninitialized slot of LLVM's constant table, and compiling the
  derivative crashed with a segmentation fault, in `Value::getType` called from
  `handle_symv` or later in LLVM's verifier. On Julia 1.12 and 1.13 it was an
  integer of zero bits, and compiling the derivative threw `LLVM error: Bitwidth for
  integer type out of range`. The call now passes `uplo` first, as every other `symv`
  call of the rule does. With a constant `α` nothing changes. libEnzyme build
  `96c870b1` is `84ead717`, the native dogfood tip, plus the native change.
  `Enzyme.has_dogfood_repair(:symv_active_alpha)` reports the repair.
  `test/symv_alpha.jl` checks `dα` against central differences and the closed form
  `dot(ȳ, S x)`, `S` the symmetric matrix the stored triangle describes: both
  triangles, n from 1 to 3, `Float64` and `Float32`, every argument active at once,
  `mul!` with a `Symmetric` matrix, a view whose leading dimension is larger than n,
  and `A` and `x` overwritten after the product.
- Reverse derivatives through a loop nest no longer crash in the garbage collector
  when the outer loop's trip count is known only when it exits and the cache holds
  Julia references, such as the tapes of dynamically dispatched calls. Where an inner
  loop's trip count changes from one outer iteration to the next, the cache has a level
  for each loop, and the outer level holds the inner loop's caches, one written in each
  outer iteration. libEnzyme reserves that outer level where the loop is entered and
  asks for zeroed memory only for the innermost level. It does so for the iterations
  the exits bound, such as a counted loop that can return early (since dogfood
  `be54ef98`, libEnzyme `fb66e8f3`). Since dogfood `3cf0c81e` (libEnzyme `710a638b`)
  it also does so for sixteen iterations of a loop whose exits have no computable
  bound, such as a convergence loop. A cache of Julia references is a Julia object at
  every level, so the outer level's slots for iterations not yet run held whatever the
  allocator left there. The first collection in the forward pass followed them: on
  Julia 1.10, a segmentation fault in `gc_mark_obj8` or `GC error (probable
  corruption)`. Enzyme now initializes every reference slot of a cache it allocates as
  a Julia object, whether or not libEnzyme asks for zeroed memory.
  `Enzyme.has_dogfood_repair(:cache_reference_slots_init)` reports it.
- Reverse through a loop nest whose inner trip count is read from a stack object
  that lives for one iteration of the outer loop no longer overflows a heap cache and
  aborts in `free` with `munmap_chunk(): invalid pointer`. Enzyme recreates such an
  object in each iteration of the reverse pass instead of caching its contents, and so
  it treated every load from it as one it could repeat anywhere. Where the inner loop's
  values are cached, it moved the load of the trip count to the function's entry,
  before the object is written, and sized the cache from whatever the stack held there.
  A load from such an object now stays inside the loop that recreates it, and the cache
  grows by each outer iteration's count, as for a triangular loop nest. The case arises
  in C and C++ differentiated through the clang or `opt` plugin, for example a column
  update that passes a block of pointer and length to a helper that only reads it, in
  split mode. With the libEnzyme builds Julia 1.10 and 1.13 load, a reduced program of
  that shape aborted with the default options. Julia code reaches it too: on Julia 1.12,
  registered Enzyme.jl 0.13.233 gives a wrong gradient without an error, or crashes, for a
  loop over the columns `c` of a matrix that adds `dot(c, a) + maximum(c)`.
  libEnzyme build `2433105d` is `58f5a678`, the native dogfood tip, plus the fix.
  `Enzyme.has_dogfood_repair(:rematerialized_loop_limit)` reports it.
- libEnzyme build `58f5a678` is `4671688b` plus a portable form of the allocation pool for
  the C/C++ plugin. With `-enzyme-pool-allocations=caller`, the memory a derivative owns comes
  from a pool the program owns: it creates one with `__enzyme_pool_create()`, passes it to a
  derivative call as `enzyme_pool, pool`, and releases it with `__enzyme_pool_destroy(pool)`.
  The pool the pass emits into the module needs only standard C functions (`malloc`,
  `calloc`, `realloc`, `free`, `memcpy`, `memset`), and its per-thread pointer to the running
  call's pool is one shared symbol (`common` on ELF and Mach-O, `linkonce_odr` in a comdat on
  COFF). So it builds on any 64-bit target, and C exported from the module through llvm-cbe
  compiles with gcc and clang; before, `-enzyme-pool-allocations` emitted calls of glibc's
  `malloc_usable_size` and `__cxa_thread_atexit_impl` and applied on Linux only. A call
  without `enzyme_pool` takes its memory from `malloc` and gives it back to `free`. Freed
  blocks stay in the pool, in power-of-two classes, up to `-enzyme-pool-thread-bytes` (64 MiB
  by default), so a pool reused across gradients makes no system allocator call for the
  blocks it serves after the first.
  A block the program may free itself keeps `malloc`: in a split derivative, the shadow of an
  allocation the program does not free on every path, and the tape the program receives. So
  does the shadow of an array that a called function allocates and returns, which the caller's
  reverse frees. Measured on `ee46b407`, the same patch cut on `8d0630fb`: in a static C++
  epidemic model's gradient (42 configurations and cuts), allocation calls per gradient are
  50–214 with a pool, against 31–189 with the per-thread pool and 219–829 with the option off;
  time per gradient is 0.73× of off (geometric mean), as the per-thread pool's 0.75×. In a
  Gaussian-process model the calls are 20–28, 10–14 and 94–201.
  All gradients of both models are bitwise unchanged.
  `-enzyme-pool-allocations`, `=true` and `=1` keep the per-thread Linux pool of `e1fb0f5d`
  unchanged. Enzyme.jl does not set the option, so Julia derivatives are unchanged.
  `Enzyme.has_dogfood_repair(:portable_pool_allocations)` reports the build. The libEnzyme
  tests `test/Enzyme/ReverseMode/pool-caller*.ll` cover Mach-O, mingw and MSVC triples, a split
  pair, `enzyme_nofree`, a cache that grows by realloc under a 1000-byte limit, the option off
  and bare, and a BLAS cache sized by a 32-bit integer.
- Reverse no longer stops with `EnzymeNoTypeError` ("Cannot deduce type of memset", or
  "of copy") when LLVM zeroes or copies a run of adjacent fields of a record with one
  call addressed from an earlier field's pointer. A ReactiveKernels program's context
  tuple met this on Julia 1.10: its stack copy was zeroed from field 53's pointer plus
  96 bytes, a run of eight `Float64` fields and a one-byte field. Type analysis gives a
  pointer to a field only that field's own bytes, while the record has a type for every
  byte the call writes. Where the address's own type is unknown, libEnzyme now reads the
  written bytes' types from the record the address is a constant offset into, the
  destination's and then, for a copy, the source's. A memset or copy that had a type
  before is unchanged. The fix is native commit `56290163`, `63b46833` plus the fix (the
  same patch as `79fcbd73`, which was cut on `7d840bbb`). It reaches Julia in libEnzyme
  build `f50f62ed`, which is `56290163` plus the `const_origin_writes` rule, and every
  build this line declared after it carries it too, `58f5a678` above included.
  `Enzyme.has_dogfood_repair(:memset_past_field)` reports the fix. Build `f50f62ed` also
  brought two native commits that change no Julia derivative on x86_64: `3935fd78`
  copies a type tree in a way libc++ builds compile, and `63b46833` keeps a large
  subcall tape in heap memory on WebAssembly.
- Static Reverse through the clang or `opt` plugin of C or C++ that frees a pointer merged
  from two heap allocations no longer frees, in the forward pass, memory the reverse pass
  still reads. At `-O2`, jump threading can put one `malloc` on two paths, so the function
  frees a phi of the two copies. Each copy decided on its own whether that `free` stays in
  the forward pass: the copy the reverse pass does not need kept it there, while the other
  copy was kept for the reverse pass, read after it was freed and freed again at the end.
  A function that fills two heap arrays, reads one through the other and frees both gave
  `7, 1, 1, 1` for the gradient `12, -8, 6, 2` at `-O2` and `-O3`, with nothing printed,
  and a segmentation fault with vectorization and unrolling off. An allocation whose
  `free` may also free another allocation of the same function is no longer
  rematerialized: the forward `free` is removed, and every allocation that reaches it is
  kept and freed after the reverse pass. This also applies where Enzyme used to recreate
  the merged allocations in the reverse pass, which was correct: inside a loop, every
  iteration's allocations now stay alive until the reverse pass ends. A `free` that merges
  one allocation with anything else, such as an argument, is handled as before. Julia code
  reaches the defect
  through `Libc.malloc` and `Libc.free`: on Julia 1.12 and 1.13, Reverse of a function that
  allocates its scratch array on one of two paths and frees it at the end aborted with
  `free(): double free detected in tcache 2` or a segmentation fault. On Julia 1.10 such a
  function stops earlier, with `IllegalTypeAnalysisException` (a separate defect).
  libEnzyme build `71aa0424` is `8d0630fb`, the native dogfood tip, plus the fix.
  `Enzyme.has_dogfood_repair(:free_of_merged_allocations)` reports it.
- On Julia 1.10, derivatives through code that zeroes part or all of an active array
  no longer keep the derivative of the zeroed entries. Reverse and Forward through
  `tril` and `tril!` were wrong: `sum(tril(A))` gave a gradient of all ones, and
  `sum(W .* tril(A))` gave `W`. So was Forward through a function Julia does not
  inline that zeroes an array it is passed, with `fill!(B, 0.0)`, `B .= 0.0` or an
  `@inbounds` loop. On Julia 1.10, LLVM turns such zeroing into a `memset` before
  Enzyme differentiates the code. Activity analysis skipped every `memset`, an
  inactive instruction, when it looked for stores. Where the `memset` was a function's
  only access to the array's data, it took the data pointer for constant, and neither
  pass zeroed the shadow. A `memset` now counts as a store there. Julia 1.12 and 1.13
  give Enzyme these loops as stores, and their derivatives were already right.
  Registered Enzyme has the same native defect. libEnzyme build `04014321` is
  `71aa0424` plus the fix. `Enzyme.has_dogfood_repair(:memset_zeroes_shadow)` reports
  it.
- The libEnzyme builds declared after `bdb1d436` (`d643cbf5` and the one above) also
  bring two native repairs to Julia. With `bdb1d436`, Reverse through some loops
  stopped compiling under `--check-bounds=yes`, the mode `Pkg.test` uses, with
  `EnzymeInternalError` "Illegal replace ficticious phi". On Julia 1.13 that included
  `mul!(out, x', x)` and the gradient of `tr(U' * U)`, both through
  `LinearAlgebra.generic_syrk!`, and `test/blas_overwritten_output.jl` and
  `test/forward_over_reverse_blas.jl`; on 1.10 a testset of `test/advanced.jl`, and on
  1.12 one of `test/absint.jl`. Native `65514dd4`
  guarded a hoisted inner loop's cache limit with branch conditions the reverse pass
  does not keep; `d318961e` builds the guard only in the forward pass, which allocates
  the cache. Default bounds were not affected. `9bd0b0ba` holds constant a struct passed
  by value (an LLVM `byval` argument) whose copy keeps only the caller's constant data,
  where C++ through the plugin could segfault. Julia passes no `byval` argument to the
  functions it compiles, so this does not change Julia derivatives.
- Batched Reverse (`BatchDuplicated`, width 2 or more) through a `Float32` that Julia
  boxes, such as one passed to a call Julia dispatches at run time, compiles again.
  Julia boxes a `Float32` with `jl_box_float32`, and Enzyme's rule for that call gives
  each lane a fresh zeroed box as its shadow; it built the batched shadow as an array
  of floats instead of an array of boxes. Compiling the derivative raised
  `ArgumentError` "Cannot insert a value of type {} addrspace(10)* into an element of
  type float", or aborted the process in libEnzyme's shadow-type assertion. Julia 1.10
  boxes a `Float64` without that call, and width 1 was not affected.
  `Enzyme.has_dogfood_repair(:batched_box_float_shadow)` reports it.
- Static Reverse through the clang or `opt` plugin no longer stops with
  `Illegal updateAnalysis` where one memory place holds pointers to objects of
  different layouts and the module's TBAA does not say what each pointer points to.
  Examples are a type-erased list `struct owner { void* data; owner* next; }` that
  holds a `double` array and an `int64_t` array, built by Clang 19 or earlier, with
  `-fno-pointer-tbaa` or `-fno-strict-aliasing`, or by Clang 20 or later where the
  `void *` field is the module's only pointer access; a list that reads one `void *`
  field back as `double *` and then as `int64_t *`; and a list whose nodes hold their
  arrays in the same allocation. When a type-analysis query raises such a conflict,
  libEnzyme now answers it again from the start: first with stores telling memory only
  what kind each stored byte is (a float, an integer, a pointer) and not what a stored
  pointer points to, then with loads doing the same. The conflict is reported only if
  that last step raises it too, so in Julia a derivative that stopped with
  `IllegalTypeAnalysisException` is analysed that way before the error is raised. A
  query that analyses without a conflict never retries, so every derivative that
  compiled before is unchanged (byte-identical for the 30 C and C++ programs
  measured). `-enzyme-type-analysis-retry=0` turns the retry off. libEnzyme build
  `8d0630fb` is `d643cbf5`, the native dogfood tip, plus the change.
  `Enzyme.has_dogfood_repair(:mixed_layout_pointer_fields)` reports it.
- Reverse passes through BLAS and LAPACK calls with an empty dimension no longer print
  OpenBLAS errors, crash, loop without end, or return a wrong gradient. libEnzyme's
  reverse rules had three defects there:
  - A rule that works on a dense buffer it allocates itself passed the buffer's row
    count as its leading dimension. That is 0 for an empty matrix, and BLAS refuses a
    leading dimension below 1 even then. The buffers are the scratch matrices of the
    `potrf`, `potrs`, `trtrs` and `gemm` rules, and the copy a derivative keeps of an
    overwritten matrix argument (the factor of `potrf`, `B` of `trmm`, the operands of
    `gemm`). A reverse pass through `logdet(cholesky(Symmetric(A)))` of a 0×0 `A`
    printed four OpenBLAS lines such as `** On entry to DTRMM  parameter number 11 had
    an illegal value`, eight through a Cholesky solve. The rules now pass max(1, rows),
    as Julia's own wrappers do; non-empty buffers keep the leading dimension they had.
  - The rules of `trmv` and `trmm` with a unit lower triangle loop over n - 1 columns.
    At n = 0 that count is -1, and the loop did not stop: `trmv`'s crashed the process,
    and `trmm`'s called `gemv` with an illegal size on every pass, printing an OpenBLAS
    error each time, until the process was killed. A loop of a rule now runs no
    iteration for a count below 1.
  - `gemv` returns at once when m or n is 0, so `y` keeps its value and `beta` does not
    scale it. The reverse rule still scaled `y`'s adjoint by `beta`, and read `alpha`'s
    from a scratch vector `gemv` had not written. It now leaves the adjoint of `y` as
    it is and adds nothing to those of `alpha` and `beta`. Julia's `mul!` does not call
    `gemv` then; `BLAS.gemv!` does.
- The reverse rule of `gemm` for an active `alpha` read its copy of an overwritten `B`
  with the leading dimension `n`, where `B` has `k` rows (and `k` where a transposed
  `B` has `n`). With n ≠ k, `alpha`'s gradient was wrong: silently when that leading
  dimension exceeded the row count, and with an OpenBLAS error printed when it fell
  short.

  libEnzyme build `d643cbf5` is `9bd0b0ba`, the native dogfood tip, plus these two
  changes. `Enzyme.has_dogfood_repair(:blas_empty_sizes)` reports both.
  `test/blas_empty_sizes.jl` checks that reverse passes through `cholesky`, a Cholesky
  solve, `gemm!`, `trmv!`, `trmm!` and `gemv!` at empty and non-empty sizes print
  nothing and match central differences.
- After differentiating, Enzyme now unswitches the derivative's loops on loop-invariant
  conditions (LLVM's `SimpleLoopUnswitch` with `nontrivial = true`) before it inlines the
  Julia bodies of known math functions such as `exp`. The loop passes after that already
  unswitched, but a branch such as `z = p.ok ? n * p.scale : n * exp(-u)`, with `p.ok`
  computed before the loop, had by then grown by the inlined `exp` beyond LLVM's size
  threshold for duplicating a loop. The reverse loop then branched on `p.ok` in every
  iteration and recomputed the arm it rules out, and LLVM could not vectorize it. In a
  plate of rows with a data-dependent branch around such a choice (Julia 1.13.1,
  n = 1000), Reverse with `Enzyme.API.fast_math!(true)` took 2,085 to 2,240 ns against
  174 to 179 ns for the same loop unswitched by hand (3,202 ns against 103 ns on
  registered Enzyme 0.13.221, whose default is fast math), and now takes 111 to 121 ns.
  With dogfood's default arithmetic it takes 962 to 977 ns instead of 2,061 to 2,113 ns
  (on Julia 1.12.7, 939 to 979 ns instead of 2,509 to 2,670 ns, against 140 to 153 ns for
  the loop unswitched by hand): there the nested loop does not vectorize, since libEnzyme
  does not grant its adjoint sums the `@simd` loop's permission to reassociate. On Julia
  1.10.12 the times do not change: there the old pipeline already vectorized this loop
  with fast math, unless bounds checks were forced. This earlier unswitching runs only in
  a function with a loop that both calls such a math function and branches on a condition
  computed before the loop; LLVM skips the others, which are marked `optsize` meanwhile.
  Unswitching every function made the derivative of a five-dimensional broadcast
  (`test/advanced.jl`, "Broadcast noalias") compile for more than 3,300 s instead of
  1,450 s on Julia 1.10.12, and 15% longer on 1.12.7; with this restriction it compiles in
  1,404 s against 1,414 s with the repair switched off. Only the code that runs changes; an
  outer derivative imports the code before this.
  `Enzyme.Compiler.UnswitchBeforeMathInlining[] = false` restores the old pipeline for
  derivatives compiled afterwards.
  `Enzyme.has_dogfood_repair(:invariant_branch_unswitching)` reports the repair;
  `test/invariant_branch_unswitching.jl` covers it.
- libEnzyme build `e1fb0f5d` is `221d36ac` plus a retained allocation pool for the C/C++
  plugin. With the hidden option `-enzyme-pool-allocations` (`EnzymePoolAllocations`,
  off by default), the malloc, calloc, realloc and free calls Enzyme emits for memory a
  derivative owns now go to a small per-thread pool that the pass defines in the module.
  That memory covers caches and their tables, shadows of the program's allocations, buffers
  that grow by realloc, tape arena chunks and allocas moved to the heap. A freed block
  stays with its thread in a power-of-two size class, up to `-enzyme-pool-thread-bytes`
  (64 MiB by default), and serves the next request of its class. So a gradient called
  repeatedly makes no system allocator call for its own memory once one gradient has run
  on the thread; the program's own allocations keep malloc and free. A thread's pool is
  released at thread exit. The option applies on Linux x86_64 and aarch64, and not to a
  module marked `enzyme_no_tape_arena`. Enzyme.jl does not set it, so Julia derivatives
  are unchanged. In a static C++ epidemic model's gradient (42 fixture configurations and
  cuts), allocator calls per gradient fall from 510–1,761 to 100–428, and every remaining
  call is the program's own; peak heap falls from 17,800–229,622 to 1,624–23,352 bytes,
  and thread CPU time to 0.74× (geometric mean). In a static C++ Gaussian-process model,
  calls per gradient fall from 227–395 to 40–56. All gradients of both models are bitwise
  unchanged. `Enzyme.has_dogfood_repair(:pool_allocations)` reports the build. The
  libEnzyme tests `test/Enzyme/ReverseMode/pool-*.ll` cover a loop cache, a cache that
  grows by realloc, a shadow beside the program's own allocation, an alloca a split
  derivative moves to the heap, the tape arena, a limit that is not a power of two, an
  unsupported target and a module marked `enzyme_no_tape_arena`.
  Build `e1fb0f5d` is the same patch as `e5786c3c`, which was cut on `c53a0ea0`; the counts
  and times above were measured on `e5786c3c`.
- Reverse through a complex `BLAS.symv!`, or `mul!` of a complex `Symmetric` matrix and
  a vector, raises `EnzymeNoDerivativeError` ("Complex inputs not yet supported in
  reverse mode for BLAS calls") again instead of aborting the process on the libEnzyme
  assertion `fpTy->isFloatingPointTy()`. Forward through a complex `BLAS.blascopy!` from
  a `Const` source sets the destination's tangent to zero instead of aborting the same
  way. Since libEnzyme build `5639cd2f`, the rules that scale an output's shadow by
  `beta`, or clear it, do so in an inlined helper that took only real element types. A
  complex element is the pair (re, im), and libEnzyme still emits the reverse rule of a
  complex routine after it reports the routine unsupported, so the complex `symv` rule
  reached the helper. The helper now takes complex data: a zero scale writes zero, a
  scale of one leaves the output alone, and any other scale multiplies as a complex
  number. The complex `gemv`, `gemm`, `symm`, `syrk`, `hemv` and `copy` calls of Julia's
  BLAS are differentiated through Enzyme.jl's fallback bodies, never reached the helper
  and are unchanged; a complex `?lacpy` through `ccall` still raises
  `EnzymeNoDerivativeError`. Reverse through a complex `spmv` called with `ccall` still
  fails, in older code of that rule: the process aborts on Julia 1.10, and compilation
  stops with an internal error on 1.12 and 1.13. libEnzyme build `bdb1d436` is
  `7d840bbb`, the native dogfood tip, plus the fix.
  `Enzyme.has_dogfood_repair(:complex_blas_overwritten_output)` reports it, and
  `test/complex_blas_overwritten_output.jl` runs each case in its own process.
- Static Reverse through the clang or `opt` plugin of C or C++ that owns arrays of
  different element types through one type-erased list, such as
  `struct owner { void* data; owner* next; }` holding a `double` array and an
  `int64_t` array from one context, no longer stops with `Illegal updateAnalysis` in
  the function that adds the second array. Type analysis keeps one type per place:
  storing the first node's `double` array put the `double` layout at the list head,
  and storing the next node's `int64_t` array conflicted with it there. Clang 20 and
  later name the TBAA type of a pointer after its pointee (`p1 double`, the default
  `-fpointer-tbaa`) and tag `any pointer` only a `void *`, a function pointer or a
  pointer to an unnamed record. In a module whose TBAA names pointees, storing a
  pointer through an `any pointer` access now tells the field only that it holds a
  pointer. The stored pointer still takes the field's type, and loads through the
  field are unchanged, so a generic `void *` container that a typed read types, such
  as a vector grown with `memcpy`, still differentiates. Without such names (Clang 19
  and earlier, `-fno-pointer-tbaa`) every pointer is `any pointer` and the analysis is
  unchanged, so such a list still stops there, as does a list that reads one `void *`
  field back as different types. Julia's own modules carry no such tags, so their
  derivatives are unchanged. libEnzyme build `221d36ac` is `189a238f` plus the fix.
  `Enzyme.has_dogfood_repair(:type_erased_pointer_fields)` reports it.
- In a large function, Reverse no longer copies the inputs of a call, such as the
  `Const` matrix of a `mul!` (BLAS `gemv!`), because of an array the function allocates
  after the call and zeroes or fills. libEnzyme proves that such writes cannot overwrite
  what the call read by checking that no use of the new array can run before the call.
  It asked LLVM's `isPotentiallyReachable`, which answers "reachable" once it has
  explored 32 blocks. With about 30 blocks or more after the array's last use, the
  proof failed and the reverse pass copied every pointer argument of the call, with
  `EnzymeConstOriginWrites` on or off. In ReactiveKernels' non-allocating program for
  EpiNow2's GP model, that was a 760 × 760 basis copied on every gradient. libEnzyme
  build `189a238f` is `c53a0ea0` plus the native change: the cache proofs answer that
  question exactly, finding once per block the blocks that lead to it.
  `Enzyme.has_dogfood_repair(:fresh_buffer_large_function)` reports the repair.
  `test/fresh_buffer_cache.jl` checks that the callee of a function with 40 branches
  after the array's last use keeps no tape, as one with 2 branches already did.
- The augmented pass of a split Reverse derivative (`ReverseSplit`, `autodiff_thunk`)
  now stores the packed ragged caches of one element type and loop nest as records of
  one growing buffer with one offset table, as a combined derivative has since repair
  `packed_cache_groups`. Before, it kept one table and one growing buffer per cache,
  because the reverse pass read each tape slot as a cache of its own. The augmented
  pass now tells the reverse pass, and the split forward pass, which tape slots hold
  which field of which group. They read each cache as its field of the group's records
  and free each group once. A reverse pass that caches a value itself before the tape
  supplies it, to replay a loop for its trip counts, follows the group's records too.
  In a static C++ Gaussian-process model's split gradient (100 time points, 16 basis
  functions), malloc calls per gradient fall from 143 to 103 and peak heap from
  106,496 to 102,304 bytes; all 48 fixture gradients are unchanged. libEnzyme build
  `c53a0ea0` is `3c2697e2` plus the native change; the hidden option
  `-enzyme-group-split-caches` (`EnzymeGroupSplitCaches`) turns it off.
  `Enzyme.has_dogfood_repair(:split_cache_groups)` reports the repair.
  `test/split_cache_groups.jl` compares split gradients with combined ones and with
  split grouping off, over ragged nests with empty and large events, and with tapes
  kept across a second augmented call.
- The Reverse derivative of a `@simd` sum that subtracts its terms (`s = s - t`) now
  vectorizes like an additive one. LLVM writes `s + (-c) * t` and `s + -t` in that form,
  so a sum with a negative coefficient, such as `s += -0.5 * z^2`, lands there. The
  `simd_adjoint_reduction` repair gives the independent adjoint sums of values loaded
  before the loop the primal sum's `reassoc` permission, but its proof took the
  reduction's operations from LLVM's reduction analysis, which lists only `fadd` links.
  A sum that subtracts therefore kept its adjoint sums in strict order and a scalar
  reverse loop. The proof now walks the sum itself and accepts `fsub` links that
  subtract a term; a recurrence that subtracts the running sum (`s = t - s`) stays
  conservative. libEnzyme build `3c2697e2` is `cb5597b1` plus this change.
  On Julia 1.10.12 with 2,000 rows, value and gradient of `s += -0.5 * z^2` with a
  location and a scale took 3.42 µs on `cb5597b1` and 0.66 µs with the change; the
  additive form takes 0.63 µs. Gradients agree to the last few bits, as the summation
  order changes. `Enzyme.has_dogfood_repair(:simd_subtractive_reduction)` reports the
  repair. `test/simd_adjoint_reduction.jl` covers the gradients, split Reverse, atomic
  accumulation and the emitted permission.
- The libEnzyme build declared above also brings `cb5597b1`'s repair to Julia: Reverse
  mode through a `freeze` of a value that may hold a pointer, such as a returned
  `{data, length}` pair that LLVM freezes at `-O2`, keeps the operand's shadow.
  Before, `invertPointerM` asserted (`cannot find deal with ptr that isnt arg`) or the
  generated rule reported `Shadow of instruction is not phi`. The repair was measured
  through the C and C++ plugin; no Julia case of it is known.
  `Enzyme.has_dogfood_repair(:shadow_through_pointer_freeze)` reports it.
- `vcat` and `hcat` of numbers are differentiated statically however many numbers they
  take. Base copies the arguments through a tuple, and with SparseArrays loaded (as it
  is with Enzyme) its scalar methods first splat all but one of them into `invoke`.
  Past the 512-element splat limit that splat stayed a call dispatched at run time,
  which Enzyme differentiated through a wrapper compiled at run time and specialized
  on every argument; Julia's escape analysis of that wrapper is quadratic in their
  number. The concatenation now stores each argument into the fresh output, with
  Base's result type and conversion, and calls nothing at run time that Enzyme
  differentiates. A synthetic 640-argument `vcat` of gathered array elements took
  about 1,100 s to its first gradient and now takes 81 s. An RxInfer batched
  log-density (BYM2) whose areas are joined by one `vcat` took 786 s to its first
  gradient at 641 areas and 23 ms per later gradient; it now takes 181 s and 0.43 ms.
  At its full 1,921 areas, where the earlier run was stopped after 55 minutes, the
  first gradient now completes in 3,233 s. What remains of that time is in libEnzyme's
  type and activity analyses, which still grow faster than linearly with the number
  of pointers derived from one array. `Enzyme.has_dogfood_repair(:scalar_concatenation)`
  reports the repair; the tests are in `test/scalar_concat.jl`.
- Reverse mode without runtime activity no longer writes derivatives into `Const`
  data when a call dispatched at run time receives an immutable record copied from
  inside a `Const` argument. Julia boxes such a record for the call with one `memcpy`,
  here from an element of a tuple passed by reference. The repair for boxes filled
  from a `Const` argument accepted only a copy of the whole argument, so the callee
  received the box as `Duplicated`. Its shadow came from the shadow of constant
  memory, which is that memory itself. The callee's reverse pass therefore added its
  derivatives to the arrays the record refers to. The gradient was right, but the
  constant data changed on every call. A copy from any offset in memory that only
  holds `Const` data now keeps the box `Const`. An RxInfer batched log-density with
  `C := Matrix(L)` returned the correct gradient but changed four constant columns:
  afterwards it evaluated to 9811.673 instead of -278.921. It now keeps the columns
  and returns the same gradient, -25.8469.
  `Enzyme.has_dogfood_repair(:boxed_constant_record)` reports the repair. A test in
  `test/typeunstable.jl` covers the shape without packages.
- Static Reverse no longer copies a `Const` array of arrays that travels beside active
  data in a tuple passed by reference to a non-inlined call, or that a vararg method's
  generated body forwards. The constant-field proof followed `Const` data only through
  fields at constant offsets. A callee's `for row in rows` reads each row at an index
  known only at run time, through `julia.gc_loaded` on Julia 1.11 and later, so the
  proof dropped the tuple's field. The mixed-activity handler then gave that field a
  zero-filled deep copy of `rows` on every call. The proof now also follows reads at any
  offset and through `julia.gc_loaded`, under its existing contract that memory reached
  from `Const` holds no derivatives. Warm allocation per gradient call drops to 0 B, as
  with runtime activity or the direct call: from 512 B for 2 rows, 624 B for 4 rows and
  16,744 B for 2,011 elements. Gradients are unchanged.
  `Enzyme.has_dogfood_repair(:constant_field_array_elements)` reports the repair. Tests
  cover the direct call, a `@noinline` tuple helper and a vararg wrapper in Reverse,
  Forward, batched Reverse and split Reverse, on Julia 1.10, 1.12 and 1.13.
- A convergence loop with no computable exit bound starts its standalone
  reverse caches with sixteen iterations instead of two. libEnzyme build
  `710a638b` is `dec6550f` plus this change. The initial capacity is limited by
  the existing 256-byte target, preserves the minimum of two iterations, and
  grows geometrically afterward. Bounded reservations and packed groups keep
  their existing policy. A pass that reads the tape (the reverse pass of a
  split derivative, split forward mode) computes no exit bound, so a cache it
  makes for itself, such as an inner loop's iteration counts, also takes this
  start; it reads no primal value and is freed before that pass returns.
  Ordinary static Enzyme's gamma log-CDF gradients make 5 to 16 allocator
  calls instead of 11 to 31 in the measured cases, with identical results. A
  short loop can retain up to fourteen extra iterations of storage per cache
  until its reverse runs: one million one-iteration calls with two cached
  values held 298 MB live instead of 74 MB. Zero-iteration calls reserve
  nothing. The hidden plugin option
  `-enzyme-unbounded-cache-initial-iterations=0` restores the previous
  allocation; `Enzyme.has_dogfood_repair(:unbounded_cache_start)` reports the
  repair. Tests cover zero and short loops, growth past the initial capacity,
  combined and split derivatives, and Forward over Reverse. The public
  artifact bindings and library hashes for Julia 1.10 / LLVM 15 and
  Julia 1.13 / LLVM 20 advance with the declared native build.
  Build `710a638b` carries the code change of `3bb33a8b`, cut on `fb66e8f3`;
  a measurement that names `3bb33a8b` ran on that cut.
- The Reverse derivative of a loop that calls a math function Enzyme differentiates
  itself (`exp`, `log1p`, `tanh`, ...) no longer calls that function's compiled body
  once per element. Enzyme keeps such a call through differentiation and marks the body
  `noinline`, and nothing inlined it afterwards, so the loop stayed scalar even where
  the primal inlined `exp` and vectorized. The code that runs now inlines these bodies
  after differentiation, without the GC safepoint at their entry, so the reverse loop
  can vectorize as the primal does; the bitcode kept for an outer derivative keeps the
  calls. On a `@simd` sum of `max(x, 0) + SLEEFPirates.log1p(exp(-abs(x)))` over 5,000
  rows (Julia 1.13.1, one thread), the gradient takes 4.5 ns per row instead of 46.3,
  and value and gradient 6.1 instead of 66.0 (the value takes 1.7). The same sum
  differentiated with respect to two scalars that every row uses gains little (64.9 to
  49.4 ns per row): its adjoint sums are not reassociated, so that loop stays scalar.
  The repair is available as `Enzyme.has_dogfood_repair(:known_math_inlined)`.
- Derivatives of `x^y` with a `Float64` or `Float32` exponent no longer evaluate the
  power again. The native rule took the base's partial from a second power,
  `y * x^(y - 1)`, and the exponent's from a third, `x^y * log(x)`, and a Reverse pass
  that needed the value recomputed the power instead of keeping it. Julia's power
  costs about 15 ns, so a Reverse gradient of `lambda^x[i]` summed over 20 rows took
  2.4 to 2.5 times the value (720 ns against 290 to 305 ns, Julia 1.13.1), Forward mode
  as much, and 3.2 times where the reverse pass also needs the power, as in a
  least-squares loop (1,075 ns against 335 ns). Forward and reverse rules for `^` now
  evaluate the power once, keep it for the reverse pass, and take the base's partial
  as `y * (x^y / x)`, one division, wherever the power and the quotient are normal
  numbers; elsewhere (zero, subnormal, infinite or NaN) they use the native formula,
  so those cases give what they gave before. The Reverse gradients now take 1.3 to 1.4
  times the value (390 to 415 ns), and Forward mode 1.2 times. The repair is available
  as `Enzyme.has_dogfood_repair(:pow_reuses_power)`.

- The first Reverse gradient of a function that calls a function that is not inlined
  on each element of a long tuple of immutable records no longer runs out of memory
  while compiling. Julia passes such a record by reference, as a pointer into the
  tuple, and libEnzyme gave the called function everything the caller knew about the
  bytes past that pointer: the rest of the tuple, different at every call. Each call
  therefore got its own type analysis and its own derivative of the same function.
  A log density whose code keeps a 402-element tuple of 35 KB of operation batches
  (ARMA(1,1), T = 200, Julia 1.13.1) had no first gradient after 29 minutes, and a
  reproduction was stopped at 27 GiB. It now compiles its first gradient in 161.2 s
  with a peak of 3.5 GiB, against 54.7 s and 88.7 s for registered Enzyme 0.13.221 in
  the same job, before and after it. The gradient matches registered's and central
  differences (1.7e-10); a warm gradient takes 145 µs (registered: 102 µs and 152 µs).
  Enzyme.jl now gives each argument passed by reference its size
  (`"enzyme_pointee_size"`), and libEnzyme build `dec6550f` is `bd648461` plus one
  commit that keeps only what the caller knows within that size. It is the same
  patch as `f75e3a17`, which was cut on `9b12ed29`; the times above were measured
  with `f75e3a17`. Its base `bd648461` also brings what native `dogfood` gained after
  `ae06f9b1`, the build declared before: EnzymeAD/Enzyme `main` through `00bc436d`
  (31 commits) and seven native commits of its own (repairs and test updates). The
  remaining difference is type analysis of the tuple's layout past 500 bytes, which
  dogfood keeps (`explicit_type_layouts`) and registered drops.
  `Enzyme.has_dogfood_repair(:callee_pointee_size)` reports the repair; the tests are
  `test/pointee_size.jl` (40 calls share 2 derivatives instead of getting 40) and
  libEnzyme's `ReverseMode/pointee_size.ll`.
- Overlapping `memmove` calls preserve first-order derivatives when a buffer
  shifts in place. Previously, a reverse pass could repeatedly propagate the
  same adjoint along the overlapping region: a left shift followed by a weighted
  sum returned `[0, 0, 0, 10]` instead of `[0, 1, 2, 7]`. The same defect affected
  C++ `std::vector<double>::erase`. libEnzyme build `ae06f9b1` is `9b12ed29` plus
  the repair: the float adjoint traverses the overlap in the required direction,
  and transfers split into typed regions preserve their order in forward,
  reverse and split modes. It is the same patch as `e8484da2`, which was cut on
  `640ddd66`. This incorporates EnzymeAD/Enzyme PRs #3257 and #3258
  with additional split-forward and pointer-offset corrections.
  `Enzyme.has_dogfood_repair(:memmove_overlap)` reports the repair; the Julia
  regression is `test/memmove_overlap.jl`. The exported `EnzymeMemmoveWarning`
  option remains available for frontend compatibility, but this repaired path
  no longer emits the old memcpy-fallback warning.
- A combined Reverse gradient over groups of reused buffers no longer allocates on
  every call (repair `nested_tracked_tapes`). The example is a loop over groups of
  rows, where each group fills its own preallocated buffers with the loop over rows
  that `tracked_tape_pool` made allocation-free. The derivative makes the caches of a
  group's loop over rows on every iteration of the loop over groups and keeps them in a
  cache of that loop; the reverse sweep releases each one where it loads it from there.
  Where a group is a call that is not inlined, the callee's augmented forward pass
  returns its caches in its tape, its reverse pass releases them, and a cache it never
  reads it never released. The pool took none of these caches. On Julia 1.10 the
  gradient allocated 2,544 bytes with 4 groups of 2 rows and 19,776 with 32 groups
  (2,672 and 20,800 with the pool off), for an inlined group and a call alike. It now
  allocates none, and the gradient is unchanged. Since Julia 1.12 each group is a
  call even when inlining is asked for, and its augmented forward pass also allocates
  two objects of one slot (16 bytes each) that are not Reverse caches. It returns
  them in its tape, and its reverse pass never reads them. These 32 bytes per group
  remain (128 with 4 groups on Julia 1.12.7, 6,800 with the pool off). A released cache is followed into the
  slot it is loaded from, field by field and up to 8 caches deep, and through the tape
  of a callee whose passes only this derivative calls, or that is a shared derivative
  (`shared_callee_derivatives`); the reverse pass releases an unread cache of its tape
  where it begins. A cache keeps its allocation where the slot it is loaded from may
  also hold another value, where a pointer into that slot reaches any call other than
  a write barrier or a release, and where the callee's reverse pass may be called from
  another module or through its address. An outer cache that the reverse sweep reads
  only to release the caches it holds still goes when they are unread
  (`unread_tracked_tapes`), and a cache the pool does not have no longer allocates the
  boxed size of a cache type of more than 512 bytes. Available as
  `Enzyme.has_dogfood_repair(:nested_tracked_tapes)`; the tests are
  `test/tracked_tape_pool.jl` and `test/unread_tracked_tapes.jl`.
- Forward and Reverse `autodiff` no longer stop with `EnzymeRuntimeActivityError`
  (`Mismatched activity for: … phi`) where a type that `Base._return_type` or
  `Core.Compiler.return_type` computes at run time meets, in one variable, the result of
  a dynamic call that Enzyme cannot prove inactive, and that variable then reaches
  another dynamic call. Generated code that checks argument types before an arithmetic
  arm does this, for instance over tuples whose length is known only at run time.
  `return_type` is inactive, but its shadow in that variable needs its result's type,
  which Enzyme could not tell. It now types the result of such a dynamic call (through
  `jl_apply_generic` or `invokelatest`) as a `Type`, which carries no derivative and
  serves as its own shadow. Still unsupported: the same join through an explicit
  `invoke(Core.Compiler.return_type, …)`, which stops at run time with `jl_call calling
  convention not implemented` for `jl_f_invoke`, with or without this repair.
  `Enzyme.has_dogfood_repair(:return_type_results)` reports the repair; the test is
  `test/return_type_join.jl`.
- A split derivative (an augmented forward pass, then a reverse pass that reads
  its tape) with a loop that is only bounded by its exits compiles again, and
  its reverse pass no longer reads memory the program has released. Since build
  `fb66e8f3` such a loop's caches reserve room where the loop is entered, for
  the number of iterations its exits allow. The reverse pass has caches of its
  own, such as the iteration counts of inner loops, and reserved those too. It
  keeps only the values it needs and reads the rest from the tape, so it could
  not compute the number again. Compilation stopped with "Illegal replace
  ficticious phi", or the reverse pass read the loop's length a second time from
  memory that may have changed or been freed. The reported case is a C++
  EpiNow2 model through the LLVM 21 `opt` plugin.
  libEnzyme build `9b12ed29` is `ea50a848` plus the change: only passes that
  compute the function reserve (the augmented forward pass and combined
  derivatives). It is the same patch as `124ddb22`, which was cut on
  `fb66e8f3`. Caches that a reverse pass makes for itself grow as they did
  before `fb66e8f3`. On builds `fb66e8f3` through `ea50a848`,
  `Enzyme.API.EnzymeSetCLBool(:EnzymeReserveDynamicCaches, false)` before the
  first derivative (`-enzyme-reserve-dynamic-caches=0` for the plugins) avoids
  the failure. `Enzyme.has_dogfood_repair(:dynamic_entry_reserve_split)` reports
  the repair; the tests are `test/dynamic_entry_reserve_split.jl` and
  libEnzyme's `ReverseMode/dynamic-entry-reserve-released.ll`.
- A large reverse derivative no longer crashes with SIGSEGV while it is
  optimized (in GVN or a later pass that reads the freed load, such as the
  verifier, InstCombine or SimplifyCFG). libEnzyme gives the loads and
  stores of its caches `!invariant.group`. When GVN erased such a load of a
  non-pointer type, LLVM 15 through 23 kept it cached as the value of a later
  load of the same cache slot (llvm/llvm-project#219885, fixed upstream after
  LLVM 23 branched), and GVN replaced that later load with the erased one. The
  reported case is the reverse derivative of an 80-statement broadcast chain on
  Julia 1.13.1; a plain 24-statement chain `m_k = m_{k-1} .+ q[k] .* xs[k]`
  crashed the same way. Before each GVN, Enzyme now removes the tag from loads
  of non-pointer types; loads of pointers and stores keep it. On LLVM 24 and
  later, which have the fix, it removes nothing.
  `Enzyme.has_dogfood_repair(:gvn_erased_invariant_group_load)` reports the
  repair; the test is `test/gvn_erased_invariant_group_load.jl`, with the
  reduced crash input `test/gvn_erased_invariant_group_load.ll`.
- Forward `autodiff` with a `Duplicated` or batch return of a value whose type is
  inferred only as a `UnionAll`, such as `Vector` or an opaque closure whose return
  type is unbound, no longer hands back the value in a result that declares it a
  `DataType`, where using it failed (`MethodError` on printing) or read the wrong type.
  `Enzyme.has_dogfood_repair(:unionall_return_values)` reports the repair; the test is
  `test/unionall_return.jl`.
- On Julia 1.10, Forward and Reverse `autodiff` through a `Base.Experimental.@opaque`
  closure no longer stop with `jl_call calling convention not implemented … jl_new_opaque_closure_jlcall`
  or `No derivative available for indirect call`. RuntimeGeneratedFunctions turns every
  closure, generator and comprehension of a generated body into an opaque closure (its
  default `opaque_closures = true`), so this reached any comprehension in such a body.
  A closure the runtime builds gets as shadow a closure of the same method that captures
  the shadows of the captured values, and Reverse accumulates the captured values'
  derivatives back. Julia's codegen builds a closure in place instead once the closure's
  method has inferred code: its world, method and entry-point
  fields go to the shadow unchanged, each load of the task's world age is typed as an
  integer, and GPUCompiler no longer erases the `jfptr_` wrapper the `invoke` field points
  to, which left a dangling pointer that crashed the compiler. Codegen calls a closure of
  known type through its `specptr` field, which Enzyme cannot differentiate; Enzyme calls
  it by dynamic dispatch instead, including a closure another closure captures, and its
  run-time rules differentiate the closure's own method instance with the closure as the
  annotated function. Also: under runtime activity the rule for `tuple` no longer throws
  `UndefRefError` for a tuple whose type is inferred only abstractly. Still unsupported:
  a closure with a vararg signature, and opaque closure methods on Julia 1.11 and later.
  There GPUCompiler refuses to compile a closure's method, whose `primary_world` is
  `typemax(UInt)`. On Julia 1.12, with that worked around, static Reverse returned a
  zero derivative for captured values in several tests
  (`Enzyme.Compiler.OPAQUE_CLOSURES_DIFFERENTIATED`).
  `Enzyme.has_dogfood_repair(:opaque_closures)` reports the repair; the test is
  `test/opaque_closures.jl`, which on Julia 1.11 and later checks that no case returns a
  wrong derivative.
- A Reverse derivative of a loop over buffers that the function reuses no
  longer allocates, on every gradient, the caches in which it keeps Julia
  references per iteration: the arrays an iteration reads or writes, or the
  tape of a call that is not inlined. Where the reverse pass reads such a cache
  for the last time, a combined Reverse derivative that runs on the host gives
  it back, emptied, to a process-wide pool, and the next derivative that needs a
  cache of that type takes it instead of a new one (repair `tracked_tape_pool`).
  A cache that nothing reads is no longer made at all (repair
  `unread_tracked_tapes`), and a cache of more than 64 slots no longer
  allocates its type on every call. The pool holds Julia objects, so the
  garbage collector sees what a cache holds while a gradient runs, and a cache
  is emptied as it goes back, so the pool keeps nothing alive. The example is a
  loop over rows that reads `Base.Broadcast._broadcast_getindex(rows, i)`,
  broadcasts into one scratch vector and copies it into preallocated rows. On
  Julia 1.10 its gradient allocated 480 bytes with 4 rows; after the first
  repair (dogfood `fca125e2`) it allocated 384 bytes with 4 rows and 10,880
  with 128. It now allocates none on Julia 1.10, 1.12 and 1.13; with the pool
  turned off, 1.12 and 1.13 allocate 1,424 bytes with 4 rows and 41,168 with
  128. Gradients are unchanged. On Julia 1.12 and 1.13 the first gradient after
  a new method or a new top-level global still allocates 224 bytes once, as
  Julia looks up the pool's two `@cfunction` entry points again after the world
  age changes. The pool keeps at most 4096 caches and 256 MiB by default;
  `Enzyme.Compiler.tracked_tape_pool_limit!(bytes)` changes the limit (0 turns
  the pool off) and returns the previous one, and
  `Enzyme.Compiler.tracked_tape_pool_stats()` reports what it holds. A split
  derivative, a derivative that another derivative may differentiate again, a
  GPU target, and a cache of constant size (which Julia may place on the stack)
  keep their allocations. So does a cache into which a reference is stored
  without a write barrier naming it. Available as
  `Enzyme.has_dogfood_repair(:tracked_tape_pool)` and
  `Enzyme.has_dogfood_repair(:unread_tracked_tapes)`; the tests are
  `test/tracked_tape_pool.jl` and `test/unread_tracked_tapes.jl`.
- Static Reverse of C++ stopped with `Enzyme: Cannot deduce type of copy … llvm.memcpy`
  in a function that only moves a `std::vector<double>`'s buffer, such as the copy
  constructor when clang does not inline it, if no caller types the buffer either.
  Such a function loads the begin and end pointers, allocates, and copies bytes of a
  length known at run time: it reads and writes no element, and the reverse of a copy
  has to know whether it moves floating-point values. libEnzyme build `ea50a848` is
  `8778f07b` plus one commit. Build `ea50a848` is the same patch as `c2dc27a7`, cut on
  `c1499556`. Clang 20 and later name the TBAA type of a pointer after
  what it points to (`p1 double` is a `double *`). Once type analysis of a function has
  converged, it now takes that declared type for the first element of each `memcpy` or
  `memmove` nothing else types: from the load that produced a pointer of the copy or a
  store that put it in memory, through casts, phis and selects. `p1 double`,
  `p1 float`, `p1 int`, `p1 long`, `p1 long long`, `p1 bool` and pointers to
  pointers (`p2 …` and deeper) are read; a pointer to a record, to a character type
  or to any other type declares nothing.
  A copy that any access or caller already types is analysed as before, and so is IR
  without pointer TBAA: clang 19 and earlier, and all Julia code, so Enzyme.jl compiles
  as before. `-enzyme-declared-pointee-types=0` turns the step off.
  Still refused: a copy at an offset computed at run time inside the buffer (such as
  the tail `std::vector::insert` moves) when nothing else types it, and a buffer of
  records such as `std::array<double, 2>` that only its pointer declares.
  `Enzyme.has_dogfood_repair(:declared_pointee_copies)` reports the repair; the tests
  are libEnzyme's `TypeAnalysis/declared_pointee_copy.ll` and
  `ReverseMode/declared-pointee-copy.ll`.
- A Reverse gradient no longer copies a `Const` matrix on every call when a
  later write stores differentiable data into another existing array, while
  the gradient stays right when a `Const` argument holds a reference to a
  buffer the function writes. This switches the repair `const_origin_writes`
  back on (entry below), now for calls whose `Const` arguments share no memory
  with the others: before each call of a derivative that relies on that,
  `autodiff` collects the memory reachable from the `Const` arguments and from
  the other arguments' values (fields, array elements, the bytes each array's
  data spans) and checks that the two share no byte. When they do, as with
  `Const(data)` holding a `Duplicated` scratch buffer, or with `Const(X)` and
  `Duplicated(vec(X))`, it runs the ordinary derivative, which copies. A raw
  pointer, a `Task` or a value nested more than 1000 levels deep also counts as
  shared. The check runs only for a derivative whose caching relied on it, as
  libEnzyme reports, and passes at once when no argument but the `Const` ones
  holds memory, as in `autodiff(Reverse, f, Active, Const(x), Active(m))`.
  It allocates nothing once warm: arrays of plain values are compared in code
  generated for their types, and the walk over other values keeps its state
  per task. Split mode (`autodiff_thunk`), runtime activity and
  nested derivatives keep the copy. So does a function where the mixed-activity
  handler gives `Const` data a shadow, such as `flag ? h.b : z` merging a vector
  of `Const(h)` with a `Duplicated` one: a write through the merge can land in
  `h`'s memory although the arguments are disjoint, so Enzyme.jl compiles the
  ordinary derivative in its place. The shared derivative of a `@noinline`
  callee (repair `shared_callee_derivatives`) compiled for a checked call is
  called only by derivatives compiled for checked calls, and those keep the
  check. libEnzyme build `f50f62ed` is `56290163` plus the rule, which it
  takes only in a module that carries the flag
  `enzyme_const_args_disjoint`, which Enzyme.jl sets for these derivatives;
  `Enzyme.has_dogfood_repair(:const_origin_writes)` reads `true` again.
  Build `f50f62ed` is the same patch as `ad4ffc1a`, which was cut on
  `189a238f`. To decide whether a later call writes differentiable data alone, it analyzes the
  callee's code only where the callee stores into memory it did not create and
  its derivative is made from that code, so a gradient through a function with
  a custom rule never analyzes that function's code: with the earlier cut
  `6b2d53f1`, Julia 1.10's `x^y` stopped such a gradient with an
  `IllegalTypeAnalysisException`.
- Static Reverse through output-record overlap and address-overflow checks no
  longer stops at `ptrtoint` with `Illegal updateAnalysis prev:Integer new:Pointer`.
  Type analysis can already know that an address saved in a `uintptr_t` field
  is an integer from its type-based alias metadata. When every use remains an
  integer, the cast now keeps that fact without propagating it back into the
  pointed-to record or array. Other casts keep pointer propagation, including
  comparisons with other addresses and conversion back to a pointer.
  libEnzyme build `2d4e6132` is `fb66e8f3` plus this change. The C++ output record,
  layout and safety checks need no change, and the derivative needs no custom
  rule or runtime activity. The LLVM 21 reproducer returns derivative 5 at
  input 2; 32 full aggregate cases agree with analytic and finite-difference
  derivatives. The LLVM 16 regression gate passes 1,550 tests with 11 expected
  failures. `Enzyme.has_dogfood_repair(:integer_address_checks)` reports the
  repair. Native regression tests are `TypeAnalysis/ptrtoint_address_only.ll`
  and `ReverseMode/ptrtoint_address_checks.ll`.
- On Julia 1.10 a gradient that takes a Reverse cache from the pool of large
  caches (`tape_pool`) no longer allocates 48 bytes of Julia memory per cache.
  On Julia 1.10 and 1.11 a `@cfunction` compiled into a package image calls
  its function through dynamic dispatch and boxes every argument that is not
  a Julia object, here the size and both pointers. Enzyme's JIT now makes the
  pool's entry points when Enzyme loads on these versions, from code lowered
  when the image is written, in about 10 to 20 ms (measured with Julia
  1.10.12 on a loaded host). Julia 1.11 was not measured with Enzyme. Julia
  1.12 and later are unchanged.
  `Enzyme.has_dogfood_repair(:unboxed_tape_pool_calls)` reports it; the test
  is in `test/tape_pool.jl`.
- Type analysis of a function that builds or reads a large tuple or struct no
  longer slows down with the square of the aggregate's size. A type tree has
  one entry per field, and per byte for integers; each instruction used to
  scan or copy the whole tree. Now insertion and merging seek past entries
  that cannot match, as in EnzymeAD/Enzyme#3682; an instruction's previous
  tree is copied only when an update adds something or is illegal; a
  `getelementptr` with one known offset takes only the entries it uses; and
  lookups and index shifts seek to their range. Build `8778f07b` is
  `fee7ce81` plus this repair. In the frozen RxInfer GARCH(1,1) model (Julia
  1.13.1, RxInfer `3987c0d8`) the first reverse gradient compiles in 77 s
  instead of 246 s for 33 observations and in 129 s instead of 1494 s for 65.
  For 129 it compiles in 669 s, where the parent build was still in type
  analysis when a 70-minute limit stopped it. Every gradient matches finite
  differences to 3e-9. At 129 observations the gradient's compile takes about
  as long as Julia's own compile of the model (676 s).
  `Enzyme.has_dogfood_repair(:large_aggregate_type_trees)` reports the build;
  the regression is libEnzyme's `TypeAnalysis/tree_insertion.cpp`, which
  `deps/dogfood-libenzyme/build.sh` now builds for the LLVM 16 check.
- Static C/C++ derivatives can prove constant pointers safe when the same
  function is differentiated both directly and through another function.
  The independent request no longer makes the callee appear to accept
  unknown pointers; actual function-address escapes remain conservative.
  Build `fee7ce81` is `2d4e6132` plus this repair. It fixes the compile-time
  `Mismatched activity` error in the portable ReactiveKernels ODE benchmark
  with its lambda inlining hint disabled. Static Reverse passes the same 27
  gradient checks with and without the hint; 36 repeated gradient calls in
  each build leave every input byte unchanged. The native regression checks
  both Reverse and Forward and retains refusal for an escaped callee.
  `Enzyme.has_dogfood_repair(:constant_argument_independent_requests)` reports
  the build; the regression is libEnzyme's
  `ReverseMode/constplace-independent-requests.ll`.
- Differentiate an inverse computed from a Cholesky factorization: `inv` and
  `LinearAlgebra.inv!` of a dense `Cholesky`, and anything built on them, such
  as FastCholesky's `cholinv`, which ExponentialFamily's
  `MvNormalMeanCovariance` (RxInfer's `MvNormal(mean = ..., covariance = ...)`)
  uses for its precision matrix. They call LAPACK's `potri`, which libEnzyme
  has no rule for, so Forward and Reverse raised `EnzymeNoDerivativeError`
  ("No augmented forward pass found for ejlstr$dpotri_64_$libblastrampoline.so.5"),
  also when the matrix was constant and only, for example, the mean of the
  distribution was active. Enzyme.jl now has Forward and Reverse rules for
  `LAPACK.potri!` for `Float32`, `Float64`, `ComplexF32` and `ComplexF64`,
  either storage triangle and any batch width. For the factor `F` and
  `X = (F Fᴴ)⁻¹`, the tangent is `-(W + Wᴴ)` with `W = X dF F⁻¹`, and the
  adjoint of `F` is `-X S F⁻ᴴ` with `S = X̄ + X̄ᴴ`, each restricted to the stored
  triangle; the other triangle passes through unchanged. A complex factor's
  diagonal is taken as real, as a Cholesky factor's is: the rules ignore the
  imaginary part of its tangent and give it a real adjoint, as the rule for
  complex `potrf!` does. A Reverse pass copies the factor, and the inverse too
  when a later write overwrites it. `Enzyme.has_dogfood_repair(:cholesky_inverse)`
  reports the repair; the tests are
  `test/rules/internal_rules/cholesky_inverse.jl`. Not covered: `inv` of a
  `CholeskyPivoted`, which stops earlier, at the pivoted factorization `pstrf`,
  which has no rule either.
- A constant tuple of arrays passed into a dynamically called constructor can
  supply the zero shadow of its result when Julia passes the tuple inline.
  Previously this raised `EnzymeRuntimeActivityError`, including on Julia 1.10
  for a filtered tuple captured by a differentiated closure. Enzyme copies the
  whole tuple, preserving repeated references within that copy and giving each
  batch lane its own copy. The constant input stays unchanged. Check
  `Enzyme.has_dogfood_repair(:constant_aggregate_argument)`; the tests are
  `test/constant_aggregate_argument.jl` and the source-load case in
  `test/precompile.jl`.
- Static Reverse no longer raises `EnzymeNoTypeError` ("Cannot deduce type of
  memset") for a small `Memory` that does not escape and whose elements are
  only read at a run-time index, such as a two-element buffer filled and read
  in a loop (ReactiveKernels' nested event likelihoods on Julia 1.13.1; also
  Julia 1.13.3). Julia allocates such a `Memory` with its elements inline, and
  its AllocOpt pass moves it to the stack as an untyped `alloca`, zeroing the
  elements with a `memset`. Two things left the elements' type unknown:
  - The type Enzyme gives a `GenericMemory` describes only its header (the
    length and the data pointer), so the elements were typed only through the
    data pointer stored in the header. Once the `Memory` is on the stack, the
    optimizer can remove that store, as Julia 1.13.3 does here. The type of an
    allocation of a `GenericMemory` whose size is known now includes the
    elements it holds after the header.
  - Julia 1.12.0–1.12.4 and 1.13.0–1.13.1 do not give the `alloca` the
    allocation's metadata, among it the Julia type Enzyme records for every
    allocation, as later versions do. On those versions Enzyme now records the
    type of each allocation by name right before AllocOpt and gives it to the
    `alloca` of that name right after.

  `Enzyme.has_dogfood_repair(:stack_memory_type)` reports it; the test is
  `test/stack_memory_type.jl`.
- A loop whose trip count is only known when it exits, such as a counted loop
  that can also return early or a loop with a `break`, grows its reverse caches
  while it runs: a cache of its own from two elements, reallocated at
  iterations 1, 3, 5, 9, 17, …, about log2(n) `realloc` calls per cached value
  and entry. Such a loop's exits that have a computable count still bound it.
  libEnzyme build `fb66e8f3` is `640ddd66` plus the change: where the loop is
  entered, its caches reserve room for that many iterations, at most 256 bytes
  per buffer (32 iterations of a `Float64`), and grow only past that.
  Build `fb66e8f3` is the same patch as `9e216b77`, cut on `c1499556`; a measurement that names `9e216b77` ran on that cut.
  The
  reservation is small because every entry of a loop keeps its buffers until
  the reverse pass: a capped convergence loop in a function that is called
  once per data point would pay a large one for every call. A loop that leaves
  early pays at most 256 bytes per buffer, never its counted bound, and a loop
  without such an exit (a convergence loop) is unchanged. In the C++
  Gaussian-process model of the `-enzyme-max-cache` entry a gradient makes 41
  `realloc` calls instead of 328, and in an EpiNow2 observation model 8 to 52
  instead of 234 to 402; gradients are unchanged.
  `Enzyme.API.EnzymeSetCLBool(:EnzymeReserveDynamicCaches, false)` before the
  first derivative (`-enzyme-reserve-dynamic-caches=0` for the plugins)
  restores the previous allocation for a comparison, and the plugins'
  `-enzyme-reserve-dynamic-cache-bytes` sets the size.
  `Enzyme.has_dogfood_repair(:dynamic_entry_reserve)` reports it; the tests are
  `test/dynamic_entry_reserve.jl` and libEnzyme's
  `ReverseMode/dynamic-entry-reserve.ll` and
  `ReverseMode/dynamic-entry-reserve-split.ll`.
- Filling an array held in a union reference, such as
  `Ref{Union{Nothing,Vector{Float64}}}`, preserves its element type during
  differentiation. Previously, `fill!(slot[], 1.0)` followed by
  `slot[][2] = x[1]^2` could return a Reverse gradient of `0.4` for
  `x = [0.1]`, instead of `0.2`, and leave `1.0` in the buffer's shadow.
  On Julia 1.10, `fill!(slot[], 0.0)` instead stopped with
  `EnzymeNoTypeError` ("Enzyme cannot statically prove the type of a value
  being differentiated"), which names `Cannot deduce type of memset` with
  `Enzyme.Compiler.VERBOSE_ERRORS[] = true`.
  Payload loads now ignore empty isbits union alternatives, whose objects
  have no data to load. Ambiguous nonempty layouts and type-tag loads stay
  uninferred. `Enzyme.has_dogfood_repair(:union_payload_loads)` reports the
  repair; `test/union_ref_fill.jl` covers zero and one fills, Forward and
  Reverse, absent buffers, seeded shadows, and the inference boundaries.
- `Enzyme.pmap` waits for every scheduled task before returning a body failure
  or a task-setup error. Surviving tasks finish before Julia's threaded region
  is left, and body failures retain their `TaskFailedException` type. Query
  `Enzyme.has_dogfood_repair(:pmap_task_join)` for this repair.
- Respect method-lookup world bounds in generated derivative wrappers. If the
  first derivative call runs in an older world, a later call now differentiates
  that later world's method instead of reusing the old derivative. For example,
  an older `x^2` method gives `6` at `x = 3`, while a newer `x^3` method gives
  `27`, in both Reverse and Forward mode and in either call order. Current-world
  wrappers remain eligible for package images. The capability is
  `thunk_world_bounds`; the regressions are in `test/lazy_thunk.jl` and the
  package-image coverage is in `test/precompile.jl`.
- A reverse derivative no longer ends in a segmentation fault at the first
  iteration of a loop that has no trip count at its entry (a `while` loop, a
  retry loop, a loop with a `break` or an error return), lies inside another
  loop, carries a value from one iteration to the next (a step size, a running
  state) and needs a value of another type in its reverse (an index, a count).
  Since build `6290f193` such a loop appends the values its reverse needs to the
  packed buffers of its loop nest, one buffer per element type, and each buffer
  reserves the elements of one more iteration where the loop begins one. A
  carried value is defined above those reserves. Where the loop had cached a
  value of another type between that buffer's first value and the carried one,
  the carried value was stored before its own buffer's reserve, through the
  address the buffer had before the iteration, which is null in the loop's
  first iteration. libEnzyme build `640ddd66` is `c1499556` plus the change: a
  value is stored after the reserve of the buffer it belongs to. Julia and
  static C or C++ were both affected. The reported case is C++ through the
  LLVM 21 `opt` plugin: an adaptive ODE loop whose inner loop calls
  Boost.odeint's `try_step` until the step is accepted and gives up after 500
  tries. Its derivative faulted with the builds from `6290f193` to `c1499556`
  and returns `1.0352867810538673` with `640ddd66`, as it did with `404f3acb`
  and `952fea4f` (central differences: `1.03528678108`). On the affected builds
  `-enzyme-group-packed-caches=0` or `-enzyme-pack-dynamic-caches=0`
  (`Enzyme.API.EnzymeSetCLBool(:EnzymeGroupPackedCaches, false)` or
  `:EnzymePackDynamicCaches` in Julia, before the first derivative) avoided the
  fault. `Enzyme.has_dogfood_repair(:packed_carried_values)` reports the
  repair; the tests are `test/packed_carried_values.jl`, which ended in a
  segmentation fault on Julia 1.10.12 with build `c1499556`, and libEnzyme's
  `ReverseMode/packed-dynamic-header-phi.ll`.
- libEnzyme writes the type an `enzyme_sret` or `enzyme_sret_v` attribute names as
  the type's LLVM text, such as `{ [2 x double], double, i64 }` or
  `%"struct.std::array"`, instead of the type's heap address. Before, a derivative of
  a function that returns a struct through `sret` held a different decimal number
  in those attributes on every run of the C++ plugin, and a written module named no
  type in another process. libEnzyme build `c1499556` is `b0d5e146` plus three
  commits: `convertSRetTypeToString` prints the type, and `convertSRetTypeFromString`
  reads it back with LLVM's type parser against the module, resolving each named
  struct in the module's context, so within one process it is the same type as
  before.
  Build `c1499556` is the same patch as `04f3546b`, cut on `71799732`; a measurement that names `04f3546b` ran on that cut.
  A decimal value is still read as an address, which the stock `Enzyme_jll`
  writes, and a type holding an identified struct without a name, which has no text,
  keeps that form. `EnzymeSRetTypeFromString` exposes the reader to Enzyme.jl, whose
  `sret_ty` uses it. `deps/dogfood-libenzyme/check-heap-order.sh` no longer counts
  `enzyme_sret` differences apart. `Enzyme.has_dogfood_repair(:sret_type_text)`
  reports the repair; the tests are `test/sret_type_text.jl` and libEnzyme's
  `JuliaCallingConvention/sret_type_text.ll`.
- C and C++ custom rules registered with `__enzyme_register_gradient_<f>`
  failed in four shapes the rule code is written for. libEnzyme build
  `1150858c` is `71799732` plus three commits that repair them. Enzyme.jl does
  not register custom rules this way, so Julia code compiles as before.
  `Enzyme.has_dogfood_repair(:custom_reverse_abi)` and
  `Enzyme.has_dogfood_repair(:custom_rule_split_constants)` report them; the
  tests are libEnzyme's `ReverseMode/custom-reverse-abi.ll`,
  `ReverseMode/custom-reverse-bad-return.ll` and
  `ReverseMode/custom-augment-const-split.ll`.
  - A custom reverse pass returns one gradient per active by-value argument
    as a struct, which its target's C ABI returns in its own form. libEnzyme
    accepted only a struct of exactly the gradients' types. Three doubles come
    back through an `sret` pointer on x86-64 and were refused as a bad function
    type; two floats come back as `<2 x float>` on x86-64 and aborted the
    plugin on the assertion `illegal type for reverse`. An `sret` reverse pass
    is now wrapped as an augmented forward pass already was, a return that
    holds the gradients' bytes as the C ABI lays out the struct (vectors,
    arrays, structs of other name, integers) is read back field by field, and
    one that does not is refused with an error naming both types.
  - With a constant floating-point argument, the reverse pass Enzyme builds
    from the registered one returned every argument's gradient: LLVM's verifier
    rejected the module (`Function return type does not match operand type of
    return inst!`), and where the constant came before an active argument an
    assertion fired, or, without assertions, the active argument received the
    constant's gradient. Only the active arguments' gradients are returned now,
    in order.
  - A rule called with a constant argument inside a function that Enzyme
    differentiates as an augmented forward pass and a separate reverse pass
    (one that writes through a pointer argument and whose result its caller
    reads, as a C export returning a status does) aborted on the assertion
    `argsInverted[i] == DIFFE_TYPE::DUP_NONEED`: the reverse pass compared the
    call's constant with the activity the augmented forward pass had given the
    wrapped rule. It keeps the constant now and wraps the reverse pass the same
    way, as combined mode did.
- A Reverse derivative that calls a function declared `@noinline` with an argument
  the function never reads compiles again. Since shared callee derivatives (repair
  `shared_callee_derivatives`) it failed with "Illegal replace ficticious phi", and
  where the call was in a callee that was shared itself, the process aborted on
  libEnzyme's assertion "attempted to delete value with remaining handle use":
  `test/const_element_store.jl` did on Julia 1.12 and 1.13. A view passed by
  reference is such an argument, since the callee reads its arrays through their GC
  roots.

  A shared callee keeps every parameter, because its derivative serves other callers
  too, while dead argument elimination removes an unread one from a callee that is
  not shared; LLVM marks the parameter it keeps `readnone`. libEnzyme keeps no value
  of an argument its callee only writes, `readnone` included, but passes it where it
  runs the callee in the reverse pass, and found only the placeholder of the value it
  had removed. Calls to a callee marked for sharing, also one that stays with its
  caller for the proof of constant fields, now keep the value of every argument while
  libEnzyme differentiates the module (`enzyme_preserve_primal`). libEnzyme is
  unchanged. Repair `shared_callee_unread_parameters`; tests in
  `test/shared_callee_derivatives.jl` and `test/const_element_store.jl`.
- libEnzyme writes the same derivative IR every time it differentiates the same
  input. Before, the order of a split derivative's reverse code, the numbering
  of its branch caches, the choice between caching and recomputing a value, and
  some names and metadata followed where the allocator happened to put
  instructions, blocks and types, so the C++ plugin wrote a different module on
  every run of `opt` (five runs, five hashes, for ReactiveKernels' static
  Gaussian-process model) and a package could not check a regenerated
  derivative against a committed one by its hash. libEnzyme build `71799732` is
  `a7119af7` plus six commits and a test: the reverse pass restores its caches in program
  order (`restoreCache`); a cached branch numbers its targets, picks the forward
  terminator it replays and emits its stores in block order
  (`branchToCorrespondingTarget`); `minCut` orders its graph by program
  position; the `enzyme_fromstack` marker records the moved slot's type as a
  `poison` value of that type instead of the type's address, which also no
  longer names a dead object when a written module is differentiated again; a
  custom exponential allocator is named by its type; and an erased cache's
  invariant groups are forgotten, so a later cache at the same address does not
  inherit them.
  Build `71799732` is the same patch as `f7d12dec`, cut on `6290f193`; a measurement that names `f7d12dec` ran on that cut.
  The model's derivative now hashes the same under 10 runs,
  6 stack positions and 9 heap layouts, and its library returns bit-identical
  values and gradients at all 48 fixture/cut pairs. Two kinds of difference
  remain: the `enzyme_sret` attribute still holds a type's address (derivatives
  of functions that return through `sret`), and two Julia runtime-activity
  inputs of libEnzyme's tests still depend on absolute addresses.
  `deps/dogfood-libenzyme/check-heap-order.sh` runs an input under four heap
  layouts and reports what differs. `Enzyme.has_dogfood_repair(:deterministic_derivative_ir)`
  reports the repair; the test is libEnzyme's `ReverseMode/fromstack-slot-type.ll`.
- The packed buffer of a ragged reverse cache grows only after libEnzyme has
  checked that the new capacity fits in `PTRDIFF_MAX` bytes. The growth helper
  received byte counts that its callers had formed without a check, and where
  the capacity could not be doubled nothing bounded the size of the copy. C
  lowered from a derivative showed this: GCC 15 printed two
  `-Wstringop-overflow` warnings ("'memcpy' writing between
  9223372036854775808 and 18446744073709551608 bytes") on a C++ model
  differentiated through the `opt` plugin and lowered with llvm-cbe. The helper
  now takes element counts and the element size. It traps where the new
  capacity is too large and where `malloc` fails, as the caller tape arena
  does, and only then forms the byte counts. The same model compiles with no
  GCC warnings, and its values and gradients are bit-identical at 57 of 57
  points. The checks run only when the buffer grows. Build `a7119af7` is
  `dad5cdd1` plus this change. Repair `ragged_cache_growth_bounds`; lit test
  `test/Enzyme/ReverseMode/ragged-cache-growth-bounds.ll` in libEnzyme.

- Reverse mode compiles the derivative of a function declared `@noinline` once per
  process, and no longer once for every function that calls it. A derivative used to
  hold a derivative of its own for everything its function calls, so each of several
  functions that call one expensive function paid for differentiating that function
  and for compiling the result. Now the first derivative that needs the derivative of
  such a callee compiles it with its own code, as before, and every later derivative
  calls that machine code.

  Measured on Julia 1.10.12 on gordito, three runs each, against the dogfood tip
  before it: the first gradients of eight functions that call one `@noinline` callee of
  200 statements take 2.7 to 2.8 s together instead of 4.0 to 4.5 s. The third and
  each later one takes 0.25 to 0.29 s instead of 0.46 to 0.60 s; the first two, which
  need the callee's derivative in two different forms, take what they took. Running
  a gradient costs what it cost: six kinds of callers take 0.99 to 1.03 times as long
  and allocate the same. A callee with one caller is where it costs: making a
  derivative shareable adds about 2 ms to the compile that defines it. A function
  that calls 30 two-operation callees once each takes 0.28 s instead of 0.22 s for
  its first gradient, and a second function that calls them 0.12 s instead of 0.20 s.

  libEnzyme decides call by call in which form it needs the derivative of a callee:
  one function that runs the callee and its reverse pass, or an augmented forward pass
  and a reverse pass that share a tape, each with or without the callee's value. Each
  form, with the activities of the arguments at the call, is one shared derivative.
  What cannot be shared is differentiated with its caller, as before: a callee that
  returns a struct through memory, a callee that calls itself where its tape is
  needed, a callee whose code depends on which data of this caller is constant or
  guarded by this caller's readonly check, and every callee in Forward mode, in a
  batch, in a derivative with the inline ABI, in a derivative that another derivative
  differentiates again, in one compiled inside a generator (split-mode thunks from
  `autodiff_thunk`), or while Julia writes a package image.

  `Enzyme.Compiler.SharedCalleeDerivatives[] = false` makes derivatives compiled
  afterwards hold their own again, and `Enzyme.Compiler.shared_callee_stats()` counts
  what was compiled, reused and not shared, with the reason. A shared derivative is
  dropped when its callee, a function that callee calls, or a rule is redefined.
  `Enzyme.derivative_report` lists what a shared derivative calls with each derivative
  that calls it.

  libEnzyme asks for these derivatives through two callbacks it did not have. Build
  `34ed787e` is `aca9f597` plus those callbacks (`EnzymeExternalAugmented` and
  `EnzymeExternalGradient` in `CApi.h`), which it calls for a function with the
  attribute `enzyme_external_derivative`, and without which the attribute changes
  nothing. Repair `shared_callee_derivatives`; tests in
  `test/shared_callee_derivatives.jl` and libEnzyme's
  `test/Enzyme/ReverseMode/external-derivative.ll`.

- The reverse pass reads where a packed cache's current entry starts in its
  buffer, and the buffer's address, once where the reverse of the loop around
  the entry is entered, instead of from the cache's table at every use. That
  was three or four loads per cached value and iteration, which LLVM could not
  move out of the loop: the adjoint's stores may alias the table, and a loop
  with several exits is entered in reverse at several points. libEnzyme build
  `b0d5e146` is `1150858c` plus the change.
  Build `b0d5e146` is the same patch as `ced27221`, cut on `71799732`; a measurement that names `ced27221` ran on that cut.
  Each exit of a loop reads the table
  once for the caches of that loop, and the loop then reads its values
  directly. In the C++ Gaussian-process model of the `-enzyme-max-cache` entry
  the hot reversed loop no longer reads the table (12 loads per iteration
  before), and its 48 test gradients are the same bit for bit; its gradient
  time did not change measurably (medians of 32 to 38 µs either way, in two
  runs on a shared host), so the
  table reads are not where that model's remaining gap to `-enzyme-max-cache`
  goes. `Enzyme.API.EnzymeSetCLBool(:EnzymePackedReverseEntry, false)` before
  the first derivative (`-enzyme-packed-reverse-entry=0` for the plugins)
  restores the previous reads for a comparison.
  `Enzyme.has_dogfood_repair(:packed_reverse_entry)` reports it; the tests are
  `test/packed_reverse_entry.jl` and libEnzyme's
  `ReverseMode/packed-reverse-entry.ll`.

- libEnzyme's `-enzyme-max-cache` option sizes the reverse caches of a loop
  whose exact trip count is unknown from the smallest of its exits' counts. A
  counted loop that also leaves through an error return or an index check has
  no exact count, so without the option its caches grow by `realloc` as it runs,
  on every entry of the loop: a C++ Gaussian-process model differentiated
  through the `opt` plugin made 2,370 `realloc` calls per gradient, 1,188 of
  them for three caches of a 16-term inner loop, each grown four times in each
  of 99 rows. The option sizes such caches
  once from an upper bound on the count, but took the largest of the exits'
  counts: an index check bounded a row by the whole array, and an exit that is
  never taken has a count of -1, for which the cache was allocated with
  `malloc(0)` and then overrun, so the same model segfaulted. libEnzyme build
  `62d62215` is `94b786e4` plus the fix: the bound is the sequential minimum of
  the exits' counts, as ScalarEvolution's symbolic maximum trip count is, and a
  loop with no usable bound keeps growing its caches. With the option that
  model's gradient makes 9 `realloc` and 106 `malloc` calls where it made 2,370
  and 20, and returns the same gradient bit for bit. Without the option nothing
  changes, and Enzyme.jl does not set it.
  `Enzyme.has_dogfood_repair(:max_cache_tightest_exit)` reports it; the test is
  libEnzyme's `ReverseMode/loop_max_cache_tightest_exit.ll`.
- In a loop nest, a loop whose trip count is only known when it exits appends
  its reverse caches to one growing buffer for the nest. Such a loop (a `while`,
  a loop with a `break`, a counted C or C++ loop that can also leave through an
  error return) used to grow one buffer per cached value with `realloc` as it
  ran, and again on every entry: inside another loop that is one chain of
  `realloc` calls per cached value and per outer iteration. libEnzyme build
  `6290f193` is `aca9f597` plus the change. Each entry of such a loop records
  where it starts in the nest's buffer and reserves room for one more iteration
  with a single comparison; the buffer doubles when it is full, so its size
  follows the iterations that ran, whichever exit the loop takes. When the
  outermost loop of the nest has no trip count either, the cache's table keeps a
  fixed size, so the tape of a split derivative still carries one address.
  Stores of the forward pass into the packed caches of any nest no longer read
  their position back from the table. Without any option, the C++
  Gaussian-process model of the `-enzyme-max-cache` entry makes 328 `realloc`
  and 98 `malloc` calls per gradient where it made 2,370 and 20, returns the
  same gradient bit for bit, and takes 31 µs where it took 62 µs (medians on a
  shared host; 16 µs with `-enzyme-max-cache`). The `realloc` calls that remain
  belong to caches of the outermost loop alone, which grow with the logarithm
  of its trip count. A loop over 100 rows that scans up to n entries per row
  and leaves after ten requests 18 KB per gradient where it requested 25.8 KB,
  at n = 1,000 and at n = 100,000. Nests of a single loop, caches of pointers
  and OpenMP worksharing loops are unchanged.
  `Enzyme.API.EnzymeSetCLBool(:EnzymePackDynamicCaches, false)` before the first
  derivative (`-enzyme-pack-dynamic-caches=0` for the plugins) restores the
  previous caches for a comparison.
  `Enzyme.has_dogfood_repair(:packed_dynamic_caches)` reports it; the tests are
  `test/packed_dynamic_caches.jl` and libEnzyme's
  `ReverseMode/packed-dynamic-*.ll`.
- Julia 1.10: static Reverse no longer makes a zero-filled copy of each `Const`
  operand and seed vector, on every call, where a vararg method reads them back
  from its argument tuple and hands them to BLAS. A pullback over several
  outputs, as a compiled model prepares it, takes its `Const` design matrices, a
  `Duplicated` box for the outputs and a `Const` seed tuple in one vararg tuple
  after the active argument; a wide tuple stays on the stack, and the seed is
  passed on by reference into it, so `X * u` and the seeded `dot` read the
  operands back from it. Enzyme gave each such field a zero copy, because the
  constant-field proof took three uses of the reloaded array for ones that could
  meet active data: `GC.@preserve`, `pointer_from_objref` (how `pointer(x)` reads
  an array's address on Julia 1.10), and a `nocapture` `readonly` argument of a
  BLAS routine libEnzyme differentiates itself, such as `cblas_ddot64_` or
  `dgemv_64_`. None can: preserving only roots its operands, the address is the
  same object's, and a BLAS array argument points to numbers that the routine
  only reads. With two 40,000-row matrices and a two-vector seed, a gradient
  allocated 5.1 MB, against 3.2 MB with runtime activity; it now allocates
  3.2 MB, with the same gradient. Julia 1.12 keeps the tuple's pointers in a
  separate slot and made no copy. Registered Enzyme 0.13.216 and 0.13.221 raise
  `EnzymeRuntimeActivityError` on this shape on Julia 1.10, as dogfood did
  before `078538b9` (2026-10-12), which gave such stores the zero copy this
  removes. `Enzyme.has_dogfood_repair(:constant_field_blas_reads)` reports it;
  the test is `test/const_slot_blas.jl`.
- C and C++ code differentiated through libEnzyme's clang or `opt` plugin no
  longer stops with `cannot handle unknown binary operator` at integer
  arithmetic with the length of an empty array. A container factory returns
  `{ data, length }`, and a caller that builds an empty array passes it a
  literal 0 length. Type analysis types an integer 0 `Anything`, since it may
  be a null pointer or the bits of `0.0`, and `Anything` absorbs every later
  fact, so the length came back from the call as `Anything`. Taken out of the
  active `{ data, length }`, it could then be a pointer as far as activity
  analysis could tell, and static Reverse refused the subtraction that turns
  the length into a read index, such as `sub i64 %937, %iv103`, in a log
  density written in portable C++. libEnzyme build `0b9a5f0e` is `94b786e4`
  plus the fix. An integer return or argument already becomes an integer when
  every use of it must remain one; an integer field of an aggregate that a
  call returns or an argument receives now does too, when the aggregate is
  only taken apart. For such a value that crosses a call, the index of a GEP
  without `inbounds`, which LLVM emits for a 1-based read through a hoisted
  `data - 1`, counts as such a use when the GEP's base is an object, not
  null or an integer cast to a pointer.
  Upstream libEnzyme `main` refuses the same code.
  `Enzyme.has_dogfood_repair(:aggregate_integer_fields)` reports it.
- With runtime activity (`set_runtime_activity`), Reverse mode no longer changes a
  `Const` struct that a function Julia does not inline writes into, and no longer
  reads the value stored there as a derivative. It took a struct that is `Const`
  on one path and new on another (`target = fresh ? Cell(0.0) : cell`), a callee
  that only assigns a field of it (`cell.value = x[1]^2`), and a caller that
  compares the field it reads back. On the `Const` path the gradient came out as the
  stored value times the later derivative (54 at `x[1] = 3`) and the field was
  left at zero, without an error. Runtime activity treats what is stored into
  `Const` memory as inactive, so that path now contributes no derivative and the
  field keeps the value the function stored. Static activity gave the written
  struct a zero shadow of its own and returned the whole derivative (18) before
  and after. Since repair `const_storage_error` it raises
  `EnzymeRuntimeActivityError` there instead, because the function stores a value
  that depends on `x` into the `Const` struct and reads it back; passed as
  `Duplicated(cell, make_zero(cell))`, the struct gives 18.

  Under runtime activity the reverse of a function compares a pointer argument
  with its shadow to see whether the memory is active. The caller passed no primal
  for an argument the callee only writes through, so that comparison ran against
  an undefined value: the address of `nothing` for a Julia object, which always
  compared as active. libEnzyme build `35d8eb9f` is `563f9e22` plus the fix: the
  reverse call gets the primal pointer wherever the callee may compare it, and the
  reverse pass keeps that pointer. For a buffer on the stack the undefined value
  is LLVM's `undef`. Julia's own optimization left that comparison alone, but C
  and C++ code differentiated with the same library through the clang or opt
  plugin lost the derivative of everything a callee returned through a pointer
  once the module was optimized after differentiation, and a larger program freed
  memory twice.
  `Enzyme.has_dogfood_repair(:runtime_activity_writeonly_arguments)` reports it,
  and `test/runtime_activity_writeonly_arguments.jl` is its test.
- C and C++ code differentiated through libEnzyme's clang or `opt` plugin keeps
  the data of an `enzyme_const` argument unchanged when a pointer to it sits in
  memory beside active pointers, as in a C++ lambda that captures by reference.
  Activity is decided per argument, so a function that receives such a closure
  treats every pointer in it as active, and without runtime activity libEnzyme
  used the constant data as its own derivative storage. Static Reverse returned
  the right gradient and added derivatives into the constant data: a log
  density written in portable C++ came back with a constant probability vector
  `[0, 0.2, 0.5, 0.3]` changed to `[0, 1.869, 0.624, -1.020]`, and its next
  value was `-258.17` where `-29.27` is right. Static Forward read the constant
  data as its own tangent. libEnzyme build `952fea4f` changes two things in the
  plugin. Julia code, for which Enzyme.jl handles these cases itself, is
  compiled as before.
  - A request that meets such a pointer is differentiated again from copies of
    its functions in which the slots that only ever hold data of `enzyme_const`
    arguments are proven and marked: stack and heap memory allocated in the
    differentiated code whose every read and write is seen. Loads from those
    slots are inactive and nothing is written through them. A request that
    meets no such pointer is compiled exactly as before.
  - Where that is not proven and the pointer leads to data of an
    `enzyme_const` argument of the request, the plugin stops with an error
    where it printed a warning and went on. `-enzyme-mixed-activity-error=0`
    gives the warning back. Other mismatches stay warnings. Upstream libEnzyme
    warns in every case.
  `Enzyme.has_dogfood_repair(:constant_argument_slots)` reports it.
- A local that a branch fills with a float on one side and an integer on the
  other, and that is then converted to one float type, differentiates in
  Forward and Reverse instead of raising `IllegalTypeAnalysisException`:

  ```julia
  y::Float64 = active[i] ? sqrt(xs[i]) : 0   # also convert(Float64, c ? 2 : exp(x))
  ```

  Julia keeps both values in one payload, and the conversion reads it as an
  integer and as a float, each behind a select on the branch's own condition.
  Each read now takes the payload of its own outcome before type analysis runs
  (`src/compiler/conditioned_selects.jl`):
  - A payload merged from the edges of one branch is read one outcome at a
    time. Until now only a closed diamond of two single blocks was recognized,
    and only where the selected value was still available after the merge. For
    a number that is read as both an integer and a float, one side may now jump
    straight to the merge, and an arm may hold calls, loops, branches of its
    own and exits that never return, and may reach the merge on several edges:
    the dominator tree proves that only its branch edge enters it. A selected
    value that its arm computes, such as a call's result or a loaded number, is
    read through a PHI that carries only that outcome's edges. Every other
    merge is treated as before.
  - A constant side is folded to the number it stands for. LLVM 18 and later
    (Julia 1.12 and 1.13) carry the integer as the `double` constant with its
    bits.
  - Where both sides read an array (`c ? xs[i] : counts[i]`), LLVM loads the
    payload through a select of the two addresses. That load goes back on a
    branch, one load per side, when reads prove both outcomes.
  `Enzyme.has_dogfood_repair(:branch_union_payloads)` reports it. Not covered:
  on Julia 1.12 and 1.13, a `Float32` constant beside a `Float64` inside a loop
  (`y::Float64 = c ? exp(x) : 1.5f0`) needs `mixed_float_payloads` as well;
  on Julia 1.12 under `--check-bounds=yes`, two array reads
  (`c ? xs[i] : counts[i]`) still raise `IllegalTypeAnalysisException`.
- An unannotated callable that holds a matrix and multiplies by it twice,
  as in `z = h.A * u; ...; h.A' * w`, differentiates again instead of raising
  `EnzymeMutabilityException` at LinearAlgebra's `gemv!`. Two repairs of the
  readonly check:
  - Julia's GC write barrier (`julia.write_barrier`) is no longer taken for a
    write: the store it follows is judged on its own. `gemv!` boxes the sizes it
    reports in a `DimensionMismatch` and puts a barrier after storing them, so
    the check saw a write on that error path. With two products `gemv!` has
    two call sites, and the check raised before both, also when a vector of
    the wrong length should have raised `DimensionMismatch`.
  - A function called from more than one site that may write the data it
    receives on some path no longer makes the check raise before each call.
    Each such call gets a copy of the function of its own, with the throw
    inside the copy where it may write, so it raises only when that write is
    reached, as for a function called from one site. A function that can call
    itself, one Enzyme handles by name (a custom rule), and copies past the
    module's own size (at least 10 000 instructions) keep the throw before the
    call.
  `Enzyme.has_dogfood_repair(:readonly_callee_copies)` reports both.
- Reverse gradients are right for a loop in which a later iteration overwrites
  an array element that an earlier iteration read, as in

  ```julia
  function shifted!(a, q)
      s = 0.0
      for i in 2:length(a)
          x = a[i]
          s += x * x * q
          a[i - 1] = 0.0
      end
      return s
  end
  ```

  To decide whether the reverse pass may read the array again instead of
  keeping what the forward pass read, libEnzyme compared the store's and the
  load's address within one iteration, where they never overlap. The reverse
  pass then read the elements after the loop had cleared them: with
  `a = [1.5, 0.7, -1.2, 2.0, 0.9]` and `q = 0.8`, Reverse returned
  `[0, 0, 0, 0, 1.44]` for the gradient in `a` where `[0, 1.12, -1.92, 3.2, 1.44]`
  is right, without an error. Registered Enzyme 0.13.221 returns the same on
  Julia 1.10. libEnzyme build `28b9c67f` carries upstream's pull request
  [EnzymeAD/Enzyme#3589](https://github.com/EnzymeAD/Enzyme/pull/3589), which
  asks about the whole array whenever both addresses change from one iteration
  to the next. It also takes over the check that build `563f9e22` had added for
  the entry below, so for this check the line carries upstream's code and none
  of its own.
  `Enzyme.has_dogfood_repair(:cross_iteration_overwrites)` reports it, and
  `test/cross_iteration_overwrites.jl` is the canary.
- Reverse gradients are right for a loop that fills an array from its own earlier
  elements, as in `a[i] = a[i - 1] * q`, where the array is overwritten or freed
  afterwards. To cache what such a loop reads, libEnzyme can copy the whole range
  with one `memcpy` ahead of the loop. That copy holds the array as it was before
  the loop, and libEnzyme made it although each iteration stores what the next
  one loads: its check compared the two addresses within one iteration, where
  they never overlap. Every derivative term that passed through an element the
  loop had computed was lost, without an error. On Julia 1.10, 1.12 and 1.13

  ```julia
  function running!(a, q)
      s = 0.0
      for i in 2:length(a)
          a[i] = a[i - 1] * q
          s += a[i] * a[i]
      end
      a[1] = 1.0
      return s
  end
  ```

  with `a = [1.5, 0, 0, 0]` and `q = 0.8` returned a derivative of 3.6 with
  respect to `q` where 12.63168 is right; registered Enzyme 0.13.221 returns the
  same on Julia 1.10. The same recurrence in C++ behind a bounds-checked
  accessor lost its derivatives too. libEnzyme build `563f9e22` checks the
  loop's writes against the whole array the load reads from. A loop that writes
  other arrays, or another type, keeps the single copy.
  `Enzyme.has_dogfood_repair(:memcpy_cache_recurrence)` reports it, and
  `test/memcpy_cache_recurrence.jl` is the canary.
- Reverse gradients are right again when a `Const` argument holds a reference
  to a buffer the function writes later, as when bound data and a `Duplicated`
  scratch buffer share an array. Since libEnzyme `1d733454` the reverse pass
  assumed that a write of differentiable data could not reach memory a `Const`
  argument points to, and reread values that write had overwritten:
  `test/broadcast_ragged_cache.jl` lost 6 of its checks without an error.
  Enzyme.jl now switches that libEnzyme option off. A later write after a BLAS
  product therefore copies a `Const` matrix again, as before `1d733454`
  (the large-cache pool still reuses the copy's memory), and
  `Enzyme.has_dogfood_repair(:const_origin_writes)` reads `false`.
  `Enzyme.API.EnzymeSetCLBool(:EnzymeConstOriginWrites, true)` before the
  first derivative turns it on again, for code in which no `Const` argument
  reaches memory the function writes.
- Forward over Reverse (a Hessian-vector product) no longer aborts the process
  with `double free or corruption` when the inner reverse pass keeps an integer
  cache that grows with `realloc` and hands it on in a tape. Base copies a
  column slice such as `eta[:, j]` of a reshaped view with a loop that has an
  early exit, so its reverse pass caches the loop's index in a buffer it grows
  as the loop runs, and LLVM unrolls that loop for a short column of known
  length. In the outer Forward pass the first buffer holds integers only and
  is its own shadow, while the grown buffer, which the tape returns, has a
  shadow. libEnzyme's Forward rule for `realloc` reallocated the old buffer's
  shadow, here the old buffer itself, right after the primal call had
  reallocated it, and where that call had moved the buffer the second one
  freed it again. The rule now checks for a buffer that is its own shadow, as
  the rule for `free` already did, and the grown buffer is then its own
  shadow too. A ReactiveKernels kernel whose plate cell reads `eta[:, j]` met
  it in `prepare_ad_hvp` with a Forward over Reverse backend. First-order
  derivatives were not affected. The native repair is available as
  `Enzyme.has_dogfood_repair(:forward_realloc_own_shadow)`.
- Static Reverse no longer follows the wrong arm for one iteration of a loop
  in which several paths merge and a block either jumps to the merge or goes
  on to a later arm, as in `sum` of an array whose length picks between an
  empty, a one-element and a longer sum. libEnzyme records the path each
  iteration took in a cache, and each predecessor of the merge stores its
  index before its terminator, so such an iteration stores two or three
  indices into one slot. All of them, and the load in the reverse pass,
  carried one `!invariant.group`, which tells LLVM that they hold the same
  value. Where loop unrolling peeled the first reverse iteration off, LLVM
  replaced that load by the first store, and the derivative of the last
  iteration was lost without an error. It showed for an odd number of
  iterations on CPUs for which LLVM unrolls such a loop (`znver3`, but not a
  CPU that LLVM names `generic`): a ReactiveKernels kernel with two summed
  plates lost the last cell of one plate at every odd cell count. Forward
  mode and runtime activity were right. Such a cache now carries no invariant
  group. The native repair is available as
  `Enzyme.has_dogfood_repair(:overwritten_branch_cache)`.
- On Julia 1.12 and 1.13, a Reverse gradient no longer kills the process in
  the garbage collector (`gc_mark_obj8`, or "GC error (probable corruption)")
  when a function with a custom rule, called through run-time dispatch,
  returns a record of arrays and floating-point numbers, such as `(A, 0.3)`, a
  named tuple or a struct of both, and a collection runs while that call or a
  later part of the derivative does.
  Julia returns the record's numbers in a buffer and its references in a
  separate array, libEnzyme moves the buffer to the heap, and it dropped the
  buffer's zeroing together with the zeroing of its shadow, so the collector
  followed the buffer's unwritten reference slot. The native repair is
  available as `Enzyme.has_dogfood_repair(:heap_slot_zero_init)`.
- A custom rule can take a batched argument that holds numbers beside
  references, such as a tuple of a float and an array
  (`BatchMixedDuplicated`). The rule receives one shadow box per lane, and
  what it leaves in each box goes back to that lane. Before, the code that
  calls a rule made a single box of all lanes: compiling such a call raised
  `AssertionError: n_shadow_roots == n_primal_roots + 1` on Julia 1.12 and
  later, and on Julia 1.10 the process aborted in the LLVM verifier ("Stored
  value type does not match pointer operand type!"). A single lane
  (`MixedDuplicated`) is unchanged. The repair is available as
  `Enzyme.has_dogfood_repair(:batch_mixed_rule_argument)`.
- For the same calls, a custom rule's shadow is no longer written eight bytes
  past `nothing` in the system image. The numbers of the shadow the rule
  returned were stored through the shadow of the return buffer, which exists
  only in the reverse pass. On Julia 1.13 every such gradient replaced the
  cached box of `Int32(-512)`, so boxed `Int32(-512)` read as another number
  for the rest of the process; on Julia 1.12 it overwrote the first word of
  the empty `Symbol`. Gradients were right. The repair is available as
  `Enzyme.has_dogfood_repair(:undefined_shadow_stores)`.
- A custom rule on a callable that holds data, such as a struct with fields or
  a closure that captures an array, receives the derivative of a result Julia
  returns in a buffer, such as a tuple of five numbers. The rule handler read
  that derivative from the callable's own shadow instead of the shadow of the
  return buffer. A constant callable failed an assertion while the derivative
  was compiled ("Handle constant RT, but active roots"), a mutable callable
  with a shadow raised a `MethodError` from `addrspacecast!`, and an immutable
  one with a shadow gave a wrong gradient without an error, or crashed once
  the rule used the callable's shadow, which had a zero result stored over it.
  Rules on functions that hold no data were not affected. The repair is
  available as `Enzyme.has_dogfood_repair(:callable_rule_return_buffer)`.
- A custom rule whose result holds references and numbers together, such as
  `(A, s)` with an array `A` and a number `s`, or a struct of both, can
  receive the derivatives of those numbers. A `reverse` method that takes the
  return as `dret::Active` (a batch: `dret::NTuple{N, <:Active}`) is called
  with `dret.val` of the result's type: its references are the shadows
  `augmented_primal` returned, and its numbers are their derivatives. A rule
  whose `reverse` takes the return only as a type is called as before, and
  raises `MixedReturnException` when a number of the result received a
  derivative that is not zero; on Julia 1.12 and later that derivative was
  dropped without an error. This also raises for a number that is constant
  but multiplies differentiated data, until the rule gets the method. The
  check is skipped when the function and all its arguments are constant.
  Julia 1.10 now accepts such rules instead of refusing every one of them. A
  `reverse` method that declares the return without a type receives the new
  value and is not checked. Numbers in the shadow `augmented_primal` returns
  are ignored. This works in split mode too: the augmented forward pass no
  longer stores into a shadow buffer that only the reverse pass has, a store
  through an undefined pointer that the optimizer may turn into a jump past
  the end of the function. On Julia 1.10, the field of a stack slot that
  libEnzyme moved to the heap is read through a derived pointer, not one the
  GC verifier refuses ("Illegal address space cast from tracked ptr"). The
  repair is available as `Enzyme.has_dogfood_repair(:mixed_return_active)`.
- A Reverse gradient no longer copies a `Const` matrix on every call when the
  function, after a product with it, writes differentiable values into another
  array that existed before the product, as `mul!(y, X, u)` followed by a call
  that stores `exp.(y)` into a buffer `z` does. Alias analysis cannot tell
  `z`'s data from `X`'s, so the reverse pass of the BLAS call copied `X`.
  Under static activity a `Const` argument's memory holds no differentiable
  values (Enzyme's contract for `Const` storage). So storing a value that
  activity analysis holds active, through a pointer it holds active, cannot
  reach it, and neither can a later call that only makes such stores. A later
  write of a constant or an integer, a later `mul!`, or any other call into a
  library keeps the copy. On Julia 1.11 and later, so does a broadcast into an
  existing array, such as `z .= 2.0 .* y`: Julia compiles it into a call that
  may first copy `y` into new memory, writes libEnzyme does not yet classify.
  So do runtime activity and a derivative that
  another derivative differentiates again (the inner gradient of a
  Hessian-vector product): an outer derivative cannot yet differentiate a
  tape that holds a pointer into `Const` memory. The native repair is
  available as `Enzyme.has_dogfood_repair(:const_origin_writes)`.
- A Reverse cache of at least 8 MiB that a derivative frees, such as the copy
  of a matrix that a later write of a constant may overwrite, goes to a
  process-wide pool, and the next derivative that needs a cache of a fitting
  size takes it back instead of new pages from the kernel. The pool keeps at
  most 32 blocks and 1 GiB by default; `Enzyme.Compiler.tape_pool_limit!(bytes)`
  changes the limit (0 turns the pool off) and `Enzyme.Compiler.tape_pool_stats()`
  reports what it holds. A derivative that another derivative may
  differentiate again keeps `malloc` and `free`. Linux only. Available as
  `Enzyme.has_dogfood_repair(:tape_pool)`.

- Static Forward over Reverse can differentiate a gather through a reshaped
  array when the inner reverse pass saves its computed index alongside a
  floating-point value. Previously this could raise `EnzymeRuntimeActivityError`
  while constructing the tape on Julia 1.10. The native repair is available as
  `Enzyme.has_dogfood_repair(:taped_gather_index)`.
- Reverse mode differentiates `deepcopy` of constant data and of an immutable
  value that holds numbers beside arrays, such as a tuple, named tuple or
  struct of matrices and a float. Before, the rule's reverse method raised
  `FieldError: type Const has no field dval` for a `Const` value whose copy
  is used beside active data, and `MethodError: no method matching
  accumulate_into(::Base.RefValue{...}, ...)` or `setfield!: immutable struct
  ... cannot be changed` for a value that holds differentiable numbers
  directly. On Julia 1.10 such a value raised `MixedReturnException`, and
  the copy of a single active number made by a call dispatched at run time
  raised `AssertionError: !(x isa Active)`. The copy of a `Const` value now
  takes a zero shadow of its own and nothing is written back; where Enzyme
  dispatches the call at run time it makes that copy without compiling a
  derivative. A value that holds differentiable numbers directly has a `Ref`
  box as its shadow where it is passed boxed. Where Enzyme dispatches
  `deepcopy` at run time, the rule is compiled for the value's own type, and
  its `reverse` takes the copy's derivative as `dret::Active` (the entry
  above). Either way the derivative of those numbers reaches the copied
  value, also where `deepcopy` itself is the differentiated function of a
  split-mode thunk with a `MixedDuplicated` argument, and in a batch for a
  call dispatched at run time (`batch_mixed_rule_argument` above). Copies of
  arrays and of mutable structs are unchanged, and so is Forward mode.
  Registered Enzyme has the same rule. The repair is available as
  `Enzyme.has_dogfood_repair(:deepcopy_reverse_activities)`.
- `make_zero` no longer dispatches at run time when it reads or fills its
  table of shadows. This matters where static Reverse makes a zero shadow at
  run time for constant data that a branch selects against active data, and
  the data is an array whose elements are not floating-point numbers
  themselves, such as an array of arrays or an array of tuples: the
  derivative called `make_zero` with a `jl_apply_generic` in it (and, on
  Julia 1.10, a `jl_invoke`) on every evaluation, and
  `Enzyme.derivative_report` listed both outside error paths, so a caller
  that requires a type-stable derivative refused it. Arrays of floating-point
  numbers were not affected. Shadows and derivatives are unchanged. A `seen`
  table that a caller fills itself must map each value to a shadow of the
  same type: an entry of another type now raises a `TypeError`, where it was
  converted, which made a copy that nothing else referred to. The repair is
  available as `Enzyme.has_dogfood_repair(:make_zero_seen_table)`.

- On Julia 1.10, a Reverse gradient no longer segfaults or corrupts the heap
  for a loop over groups that stores every step of a recurrence into an array
  it allocates per group, strip by strip: a buffer filled and walked once
  ahead of a `while` loop that refills and walks it for each later strip. The
  reverse pass allocates the array again per group and replays the loops that
  fill it. Reading the cached steps there, libEnzyme computed the extent of a
  strip with the reverse pass's own counter of the `while` loop, which is not
  set during the replay, and the replayed loop then tested its exit against
  the bound of another strip. From the second `while` iteration on it stored
  past the end of the array, so the failure appeared as soon as one group
  took three strips (257 steps at strips of 128). Values were right, and so
  were gradients of groups of at most two strips. Registered Enzyme has the
  same defect. The native repair is available as
  `Enzyme.has_dogfood_repair(:replayed_cache_limits)`.

- Native CPU derivatives of the visible Float64 expression `exp(-exp(x))`
  preserve representable tail derivatives, including when the value has
  rounded to zero. Forward, reverse and nested differentiation also return
  zero where the inner exponential overflows and the derivative underflows.
  The repair is available as `Enzyme.has_dogfood_repair(:expnegexp_derivatives)`.

- On Julia 1.11 and later, writes into arrays a function allocates no longer
  count as overwriting what an earlier call read, so the reverse pass rereads
  the call's inputs instead of saving them, and a custom reverse rule over a
  struct that holds an array keeps `EnzymeRules.overwritten(config)` `false`.
  This covers arrays allocated after the call (`zeros`, a broadcast, a
  reshape) and arrays allocated before a loop that stores each result into
  them, as a plate of cells does: the compiler now follows the array's
  `Memory` when it is new or merged with the empty `Memory` (with default or
  forced bounds checks), allocated inline or moved to the stack, also when
  Julia loads its data pointer back from the array header. The store Julia
  makes before each call of a struct it passes by reference, when the struct
  comes from a container, no longer counts either: it writes back the value
  the slot already holds. ReactiveKernels' rule adapter then reads the
  struct's array in place instead of copying it on every call. The native
  repairs are available as
  `Enzyme.has_dogfood_repair(:unexposed_memory_storage)` and
  `Enzyme.has_dogfood_repair(:unchanged_slot_stores)`.
- Reverse mode can build the zero shadow of an array of floating-point tuples
  without run-time dispatch when a branch selects a fresh array. For tuples
  that mix floating-point values with integers, each shadow retains the
  corresponding integer fields. The generated shadow call carries the source
  location and inlined frames of the allocation when available. Query
  `Enzyme.has_dogfood_repair(:tuple_array_zero_shadow)`.
- Forward mode through complex BLAS and LAPACK calls gives the right tangent.
  libEnzyme wrote every constant of its BLAS rules as `v + v*im` for a complex
  routine, so with two or more active arguments the Forward rules of `gemv`,
  `gemm`, `symv`, `symm` and `syrk` multiplied every tangent term but the first
  by `1 + im`: Forward of `A * x` with `A` and `x` active returned
  `dA * x + (1 + im) * A * dx`, without an error. The constants are now
  `(v, 0)`. The Forward rule of `potrf` also takes the conjugate transpose and
  conjugates the triangle it copies, and drops the imaginary part of the
  diagonal, which `zpotrf` never reads. Real routines are unchanged. The native
  repair is available as `Enzyme.has_dogfood_repair(:complex_forward_blas)`.
- Static reverse mode can differentiate a read-only use of a dense array field
  from a non-constant global `NamedTuple` without allocating a zero array for
  that field. In `data.y - data.A * q` the gradient reads the current binding
  at each access. A consumer that may write through or return the field still
  gets a writable shadow. Query this repair with
  `Enzyme.has_dogfood_repair(:readonly_global_fields)`.

- On Julia 1.10, Forward and Reverse derivatives of `copyto!(dest, Hermitian(B))`
  for a `Matrix{ComplexF32}` work. They stopped with `cannot handle unknown
  binary operator: shl` (Forward) or `Cannot deduce adding type (cast)`
  (Reverse). Julia 1.10 copies each `ComplexF32` as one `i64`, unpacking the
  upper float with a shift and packing the halves again with `zext`, `shl` and
  `or`. libEnzyme's type analysis typed the shifted half as unknown, so the
  rules for packed floats did not apply. A shift of an integer holding only
  floats by a whole number of floats, and a disjoint `or` of two such
  integers, now keep the float type. The repair is in libEnzyme (build
  `e5c08438`) and is available as
  `Enzyme.has_dogfood_repair(:packed_float_lanes)`.
- Reverse of a dense solve `A \ b` makes no call dispatched at run time. The
  rule keeps the factorization `\` picks (diagonal, triangular, LU, the matrix
  of a real rectangular system, or pivoted QR) in fields of concrete types, so
  its solve, its tape and its pullback each compile for that factorization. On
  Julia 1.10 a warm gradient of a 2×2 solve takes about half as long and
  allocates 208 bytes less. The derivative now compiles the solves the matrix
  may need, so the first such gradient of a session takes a few seconds longer.
- `ReverseWithPrimal`, and everything built on it, no longer aborts the
  process with `Instruction does not dominate all uses!` while compiling a
  function where two calls Julia does not inline, in different blocks, both
  feed the returned value. libEnzyme runs the later call's forward pass as an
  ordinary call instead of inside its reverse pass. The native repair is
  available as `Enzyme.has_dogfood_repair(:combined_moved_users)`.

- On Julia 1.10, Reverse mode keeps the derivative through a function that
  copies a whole record holding a `Float16` or `Float32` value and an array or
  other reference, such as `(r, x)` or `Base.broadcasted` holding a nested
  `Broadcasted`. It returned zero with no error, for example for
  `t -> (A .+ t .* D)[2, 1]` with `A` and `D` non-const global `Float32` or
  `ComplexF32` matrices. Before differentiating, Enzyme loads such a record
  field by field. The repair is available as
  `Enzyme.has_dogfood_repair(:mixed_record_loads)`, and
  `Enzyme.Compiler.SplitRecordLoads[] = false` turns it off.

- A custom reverse rule can reread a wrapper around numeric arrays or a
  dictionary after the caller stores its result in a separate `Ref`. The
  compiler checks where each later store writes before setting
  `EnzymeRules.overwritten(config)`. A `Ref` the wrapper itself holds can
  still be changed by that store. The native repair is available as
  `Enzyme.has_dogfood_repair(:later_store_targets)`.

- On Julia 1.10, differentiating a call that returns a union of arrays with one
  element type no longer aborts the process with `LLVM ERROR: Canonicalization
  failed` (or `illegal insertion`). Such a call is `getproperty` of a
  `NamedTuple` of a vector and a matrix read from a non-constant global, which
  every Reverse and Forward derivative of a function reading that global
  dispatches at run time. Enzyme gave the returned pointer the type of the
  array header it points to; a boxed union return now gets the pointer level a
  boxed argument gets (`Enzyme.has_dogfood_repair(:boxed_union_return)`).
- A field of a `Const` argument passed by value that a call reads at an index
  known only at run time, as `getfield(nt, s)` does with a `Symbol` `s` that is
  not a constant, counts as constant data under static activity: it gets a zero
  shadow where it meets active data instead of raising
  `EnzymeRuntimeActivityError`. Writes into the argument's stack copy on paths
  that end in `unreachable`, such as the bounds error under
  `--check-bounds=yes`, no longer keep any field of it from counting as
  constant data. A function that reads its data from a non-constant global
  `NamedTuple` of arrays raised that error on Julia 1.12 and 1.13; with both
  repairs, on Julia 1.10, 1.12 and 1.13, its gradient is the one the same
  function gives with a `const` global
  (`Enzyme.has_dogfood_repair(:dynamic_slot_field_loads)`).
- On Julia 1.10, a call that does not inline keeps the specialization
  inference already holds when Julia's compilable signature would widen an
  argument, as Julia 1.12 and later already did (repair
  `specialized_invokes_1_10`). A function argument such as `identity` passed
  to a `::Function` parameter no longer turns the call into a run-time
  dispatch: Reverse compiles the callee's derivative into the gradient instead
  of at run time, and the primal of a custom rule that reaches LinearAlgebra's
  triangular solve (`generic_trimatdiv!`) calls it directly.
- On Julia 1.12, the second derivative of a call such as
  `ccall((:cos, library()), Float64, (Float64,), x)` works on the first call
  when `library()` returns a constant library name. The first and second
  derivatives share the call site's resolved address whichever runs first, so
  taking the second derivative does not evaluate the library expression again.
- Differentiate real-valued outputs of complex Hermitian Cholesky factorizations
  in Reverse for both lower and upper storage.
- Merge upstream support for Julia 1.14 rule lookup and JIT modules, and its
  fixes for deferred derivatives and cached thunk imports. The in-tree
  EnzymeCore is now 0.8.29. Enzyme requires LLVM.jl 10.5.2 or newer on the
  10.x line, and GPUCompiler 2.23 or newer on the 2.x line.
- Reverse gradients make a few native allocations per call where they made one
  `malloc` and one `free` per cached value. The non-inlined calls a combined
  Reverse derivative makes inside loops reserve their loop caches of numbers
  and Bools from one tape arena that the derivative owns and releases when it
  returns, and so do the derivative's own bounded caches of numbers. A
  superposition sum over each subject's events, called once per observation,
  made 1203 mallocs per gradient at 600 observations and makes a handful. The
  arena holds at most one partly used 64 KiB chunk beyond what its caches store
  at scale, and up to twice what a small tape stores. A derivative that another
  derivative differentiates again (a nested derivative, an imported thunk, a
  derivative compiled while another compilation runs) keeps one allocation per
  cache. The native repair is available as
  `Enzyme.has_dogfood_repair(:tape_arena)`; libEnzyme leaves the arena off and
  Enzyme turns on `-enzyme-caller-owned-tapes` and
  `-enzyme-arena-combined-caches` when it loads.
- `Enzyme.derivative_report` names where a call comes from when the compiled
  function holding it is called from several places. The `frames` of a
  finding go up through the call of its function while that function has
  exactly one call site, and used to stop there without naming any. A finding
  now also has `call_sites`: the call sites of the function where its frames
  stop, each an `Enzyme.DerivativeCallSite` with its own frames and, where
  those stop again, its own `call_sites`. A call inside a recursion lists the
  calls that enter the recursion. Only calls the derivative can reach count, a
  call without debug information is a call site named by its compiled
  function, and an instruction without a source line gets the call sites of
  its function. Call sites are listed once per function and shared, so a
  report stays linear in the size of the module. `Enzyme.call_chains(finding)`
  lists one complete chain of source lines per call path.
  `Enzyme.has_dogfood_repair(:derivative_report_call_sites)` reports this
  repair.
- Reverse can differentiate a loop that chooses among four array views and
  bounds-checks its reads. When the pass reconstructed which arm ran, it
  could ask for a bounds-check result it had already discarded and throw
  `EnzymeInternalError`. Reaching the merge establishes that the check passed.
  The native repair is available as
  `Enzyme.has_dogfood_repair(:returning_branch_predicates)`.
- Call the helper that reuses a constant array's zero shadow in a write-only
  output, and the zero-shadow helper of a constant mutable object such as a
  `Ref` stored beside active data, as compiled functions. Reverse called both
  through `jl_apply_generic`, so `Enzyme.derivative_report` showed a dynamic
  dispatch on the returning path of such a store. The registry of zero copies
  the reuse keeps is now guarded by a spin lock. The repair is available as
  `Enzyme.has_dogfood_repair(:static_zero_shadow_calls)`.
- On Julia 1.10, keep `EnzymeRules.overwritten(config)` `false` for an
  argument that holds references when the only writes after the rule's call
  store pointers, and nothing the argument leads to outside its own storage is
  mutable memory that holds a pointer. Storing the rule's returned vector into a
  `Ref` the caller passes, as a prepared pullback keeps its outputs, set the flag,
  and a rule copied its argument's data on every call. A store of a pointer
  cannot change numeric data, the rule as libEnzyme already applies to the
  memory a differentiated call reads. From Julia 1.11 an array refers to its
  memory through a field that Julia code replaces, so there an argument that
  holds an array keeps the flag `true`. The repair is available as
  `Enzyme.has_dogfood_repair(:later_pointer_stores)`.
- On Julia 1.10, keep `EnzymeRules.overwritten(config)` `false` for an
  argument that holds references when a loop calls the rule and stores each
  result into an array the function allocated before the loop, as a plate of
  cells does. The write barrier after each store counted as exposing that array
  to the next call, so the flag was `true` and a rule copied its argument's
  data on every call. On Julia 1.11 and later the flag stays `true` in this
  case.
  The native repair is available as
  `Enzyme.has_dogfood_repair(:unexposed_storage_barriers)`.
- Keep those Reverse gradients finite also when the hoisted arithmetic feeds a
  comparison, such as an interval width `b - a` that a guard tests before it
  uses `a`. The native repair is available as
  `Enzyme.has_dogfood_repair(:compared_operand_adjoints)`.
- Keep Reverse gradients finite when the compiler hoists arithmetic on an
  infinite endpoint ahead of the branch that skips it. The native repair is
  available as `Enzyme.has_dogfood_repair(:conditional_use_adjoints)`.
- On Julia 1.12 and later, reuse the inferred specialization when widening a
  call's signature would require runtime dispatch. This lets Reverse compile
  a triangular matrix times a vector view directly.

- Make `EnzymeRules.overwritten(config)` cover data behind references that a
  custom rule's argument holds. For an immutable struct, tuple, named tuple,
  view or other wrapper around an array, and for a callable that holds one,
  the flag stayed `false` after a later write to that array. A rule that
  reread the array in its reverse pass then returned a wrong derivative
  without an error, as Enzyme's own `det` rule did for a view. The flag is now
  `true` whenever a write the rule cannot see may follow its call, also in
  split mode, and stays `false` otherwise. The repair is available when
  `Enzyme.has_dogfood_repair(:overwritten_reachable_data)` is true.

- Differentiate a broadcast writer in Reverse when a `GC.@preserve` overlap
  check selects between writing directly and copying a temporary result.

- Avoid an array-sized shadow in Forward and Reverse when an in-place broadcast
  reads a disjoint `Const` array, as in `a .+= c .* b`.

- Pack reverse caches of Booleans, fixed-size vectors and pointer-free numeric
  records across ragged loops. A three-level nest now grows one shared buffer
  per level, avoiding one allocation per inner invocation. The repair is
  available when `Enzyme.has_dogfood_repair(:ragged_cache_levels)` is true.

- Preserve the scalar result of a fused broadcast over zero-dimensional arrays
  during differentiation.
- Restore Reverse differentiation when a write-only output can reuse the
  zero shadow of a constant array. Compiling this case raised a `MethodError`.
- Preserve the activity of constant data copied into a fresh trace or passed
  through dynamic dispatch. This fixes plain Reverse through Gen's dynamic
  `update` and through static updates reached via a type-unstable caller.
- Remove native tape buffers that the optimized reverse sweep never reads.
  A guarded reduction on Julia 1.13 could allocate two such buffers, each
  as long as the input, when it took its fallback path.
- Accumulate gradients from ordinary indexing of boxed arrays and memory
  back into their elements on Julia 1.11 and later. Repeated reads of an
  immutable record now add to its existing shadow, including in batched Reverse.
- Differentiate conditionally updated records containing both array references
  and floating-point fields in ordinary Reverse, including across loop iterations.
- Preserve concrete inline field types when copying a persistent vector of
  mixed integer and floating-point records. The dogfood libEnzyme build also
  keeps the types of distinct boxed tree nodes separate across dispatch,
  branches, and heterogeneous storage. Gen's static `Map` uses both layouts.
- Differentiate array reads whose byte offset combines an index with the
  distance between an interior data pointer and its backing Memory. LLVM can
  reorder these terms or split them across two pointer calculations. Reverse
  and Reverse over Forward now recognize the displacement in both forms.

- Resolve the zero-shadow call at compile time when a branch merges a fresh
  constant array with an active array and the compiler knows the array type.
  For example, Reverse can now differentiate
  `sum(abs2, size(x, 2) == 0 ? ones(size(x, 1), 1) : x)` without dispatching
  to `make_zero` at run time.
- Keep strong zero (`Enzyme.set_strong_zero`) in every derivative rule of a
  math function. A zero derivative reaching `log` at 0, `exp` where it
  overflows, or any other function whose partial derivative is infinite there
  gave NaN (`0 / 0`, `0 * Inf`) even with strong zero on, because only the
  rules of `*`, `/`, `^` and `rem` checked for it. A mixture with a constant
  zero-mass component, whose `log(0)` sits in one vector with the active
  component, therefore had NaN Forward derivatives under strong zero; it now
  matches Reverse. Without strong zero Forward still gives NaN there, as IEEE
  arithmetic does. The same check now also guards a call that reaches the
  result only through a select arm in Reverse, as repair `select_strong_zero`
  does for `/` and `*`: `ifelse(x > t, log(x), 0.0)` at `x = 0` has derivative
  0, not NaN. Needs libEnzyme build `adc222b3`;
  `Enzyme.has_dogfood_repair(:strong_zero_rules)` reports the repair and
  `test/strong_zero_rules.jl` checks it.
- Keep nested result-type queries concrete when a higher-order helper is
  reused for a different callable. For example, a loop that seeds a sum with
  `zero(Base.promote_op(f, ...))` can now differentiate the addition
  statically when the cell itself queries another callable's result type.

- Differentiate the derivative of a function that runs part of its work in a
  task (`Threads.@spawn` ... `wait`). Forward over Reverse of such a function,
  a Hessian-vector product, raised `TaskFailedException` around
  `EnzymeNoDerivativeError` ("No derivative available for indirect call
  through an inactive function pointer") when it ran: the derivative of a task
  runs the derivative of the task's body through a closure that reaches it by
  its address, which an outer derivative cannot differentiate. As for a
  `Threads.@threads` loop, the task now runs a callable, and an outer
  derivative differentiates a variant of it that asks for the body's
  derivative by its types. Forward over Reverse, Reverse over Forward,
  Forward over Forward and Reverse over Reverse return the right values.
  Several directions at once (`BatchDuplicated`) through a task are not
  supported, nested or not. `Enzyme.has_dogfood_repair(:nested_threaded_tasks)`
  reports the repair; `test/nested_threads.jl` covers it.
- Compile Reverse over Reverse through a `Threads.@threads` loop on Julia 1.12
  and 1.13, which stopped with `EnzymeInternalError` ("Illegal address space
  propagation"). Before differentiating, libEnzyme moves to the heap a stack
  slot whose value the reverse pass may need and marks the allocation, so that
  it can move the slot back to the stack where the reverse pass turns out not
  to need it. The code Enzyme keeps of a derivative for an outer one to
  differentiate still carried that mark, although in an augmented forward pass
  the allocation can escape through the tape; the outer derivative then tried
  to move it back to the stack, which it cannot do while the loop's array of
  tapes holds its address. The kept code now carries no such marks.
  `Enzyme.has_dogfood_repair(:kept_stack_slot_markers)` reports the repair;
  `test/nested_threads.jl` covers it.
- Fix two defects in the reverse rule for `sizehint!` on a `Float32` or
  `Float64` vector, on Julia 1.11 and later. The rule repeats the call on the
  derivative vector, which allocates the new storage uninitialized, but zeroed
  only the vector's current length. Elements that `push!`, `pushfirst!`,
  `append!` or `resize!` later grew into the reserved storage started with
  whatever the allocator had left there. So a Reverse gradient or a nested
  derivative through, for example, `sizehint!(Float64[], n)` followed by `push!`
  returned `NaN` or huge values in some calls and correct values in others,
  more often after heavy allocation. The rule now zeroes all of the new storage.
  Separately, the rule moved the adjoints of the elements the vector held at
  the call back through the derivative vector's header as the reverse pass
  found it. After `pushfirst!` into storage reserved with `first = true`, or a
  `push!` past the reserved storage that reallocated, that header pointed
  elsewhere and those adjoints were lost: the gradient of the retained elements
  came back zero. The rule now reads them where the call put them.
  `Enzyme.has_dogfood_repair(:sizehint_reserved_shadow)` reports both repairs.
  `test/array_storage.jl` grows into reserved storage after leaving freed
  storage nonzero, and `test/nested_unalias_view.jl` covers the original case.
- Stop Forward over Reverse from copying a `Const` array that a struct holds
  beside active data on Julia 1.12 and later. Since the inner reverse pass
  caches the byte offsets of a `MemoryRef` (the `filter!` and `sizehint!`
  repair), the outer derivative stores integers computed from the `Const`
  array's data pointer into its caches and tape, and the constant-field proof
  took such a store as a possible pointer. It then made a zero-filled copy of
  the whole array per call, 800 KB for 100,000 `Float64` in
  `test/const_element_store.jl`. A difference of two addresses holds no
  address, so the proof now accepts it. The same caching repaired Forward over
  Reverse of that generator `sum` with runtime activity, whose
  `EnzymeNoDerivativeError` ("cannot handle unknown binary operator: sub i64")
  the test no longer marks broken.
  `Enzyme.has_dogfood_repair(:constant_field_cached_offsets)` reports the
  repair.
- Keep the type facts of a union return buffer independent of what compiled
  earlier in the process. A function returning, for example,
  `Union{Tuple{Nothing, T}, Tuple{T, T}}` with an inline floating-point struct
  `T` returns through a buffer whose type Enzyme read back from the `Ptr` type
  of that buffer. Julia can reuse an equivalent `Ptr` type cached earlier, whose
  element type spells the union as the abstract `Tuple{Union{Nothing, T}, T}`,
  and Enzyme then annotated the buffer's `Float64` fields as pointers. Plain
  Reverse raised `IllegalTypeAnalysisException` only after other code had
  compiled: DynamicPPL's `gp_pois_regr` catalogue model failed after
  `diamonds` in one process and passed alone. The buffer is now annotated from
  the inferred return type itself. Strict aliasing and static activity stay on.
  `Enzyme.has_dogfood_repair(:union_return_types)` reports the repair;
  `test/union_return_types.jl` caches the equivalent pointer type first and
  checks Reverse gradients on both return branches.
- `Enzyme.derivative_report` omits unreachable calls and marks calls inside
  recursive error-message helpers as `throw_only` when every path into the
  helper ends in an error. A helper also called on a returning path still
  reports its dispatch and allocations there.
  `Enzyme.has_dogfood_repair(:derivative_report_reachability)` reports this repair.
- Allocate the reverse caches of a ragged loop nest together. In a combined
  Reverse derivative (`autodiff(Reverse, ...)`, `gradient`, and
  DifferentiationInterface's `gradient` with
  `AutoEnzyme(; mode = Enzyme.Reverse)`), the packed caches of repair
  `packed_ragged_cache` that share an element type and a loop nest now share
  one offset table and one growing buffer of records, one slot per cached
  value. Before, every cached value had a table and a buffer of its own, so a
  gradient made a native `malloc` and `free` per cached value and per capacity
  doubling of each. Now the nest makes one table and one growth per doubling,
  however many values it caches. An event walk that caches 13 values made 39,
  91 and 117 allocations per gradient at 2, 20 and 100 groups, and makes 6,
  14 and 18 (Julia 1.10.12). Split mode (`autodiff_thunk`) keeps a table and
  a buffer per cached value. Needs libEnzyme build `15345e27`;
  `Enzyme.has_dogfood_repair(:packed_cache_groups)` reports the repair and
  `test/packed_cache_groups.jl` checks it.
- Give a fresh `Memory` a header the garbage collector can read before the
  next safepoint. Julia 1.12 and later leave part of that header to the code
  that allocates: a `Memory` of a constant length that fits a pool cell
  (`zeros(64)`, `[a, b]`) is an object allocation followed by stores of its
  data pointer and its length, and any other `Memory` comes from
  `jl_alloc_genericmemory_unchecked` without its length. Enzyme allocates the
  shadow, which is a safepoint, next to such an allocation: Forward mode right
  after the original, Reverse mode right before it. A collection that started
  there marked a `Memory` whose header held what its cell held before, and
  followed what it found: a segmentation fault in `gc_try_claim_and_push`
  under `gc_mark_outrefs`, once in many thousand calls, since a cell that last
  held a `Memory` of the same size has a valid header left. Plain Forward mode
  on one thread was affected, and so were Forward over Reverse, where it was
  first seen through a `Threads.@threads` loop, and Reverse over Forward.
  - For the object allocation, Enzyme stores the header of an empty `Memory`
    with inline data, atomically, right after it: in Forward mode into the
    allocation a shadow allocation follows, in Reverse mode into the shadow.
    These are the two commits of upstream pull request #3723 for upstream
    issue #3698, which is open.
  - For `jl_alloc_genericmemory_unchecked`, Enzyme stores a length of zero
    right after the allocation wherever a call that can collect comes before
    the store of the real length, which is the case for the original in
    Forward mode. A `Memory` whose elements hold references, such as the
    `Vector` of tapes of a `Threads.@threads` loop's derivative, had that many
    elements scanned.
  `Enzyme.has_dogfood_repair(:memory_header_init)` reports the repair;
  `test/memory_header_init.jl` checks the stores in the derivative's code and
  takes derivatives while fresh `Memory` objects land on cells without a valid
  header. The same repair was found independently from repeated batched
  Forward through `[a, b]` of structs that hold arrays, which aborted on
  Julia 1.13.1 within seconds; `test/forward_memory_shadow.jl` repeats that
  under automatic collection, and `Enzyme.has_dogfood_repair(:forward_memory_shadow_init)`
  reports the repair under that name too.
- Differentiate a `ccall` whose library Julia does not resolve while compiling
  the method. Julia 1.12 leaves a module-qualified library
  (`ccall((:f, Mod.lib), ...)`, `@ccall Mod.lib.f(...)`) to a run-time
  `getproperty` call although `Mod.lib` is a constant; a non-constant global
  and, through Julia 1.12, any other expression are read the first time the
  call runs. Such a call reached Enzyme as an indirect call through a
  looked-up address: with `Ref` arguments, as in a hand-written BLAS or LAPACK
  wrapper, compiling the derivative aborted the process
  (`Assertion '!gutils->isConstantValue(baseOp)' failed`), and with scalar
  arguments it raised "No augmented forward pass found for
  ijl_lazy_load_and_lookup". A library read from a module global is now
  resolved when the derivative is compiled. Behind any other expression the
  call is named for its symbol, so a derivative rule for a math function
  applies. A native function without a rule raises `EnzymeNoDerivativeError`.
  `Enzyme.has_dogfood_repair(:ccall_runtime_library)` reports the repair;
  `test/ccall_library.jl` covers each spelling of the library for a libm
  function and for LAPACK's `lacpy` in Reverse, Forward and Forward over
  Reverse, calls that carry no derivative, and a function without a rule.
- On Julia 1.12 and later, Forward mode differentiates `lmul!`, `rmul!` and `*`
  with a triangular matrix (BLAS `trmm` and `trmv`), `BLAS.spmv!`, and nested
  Forward derivatives through `potrf!`, instead of raising
  `EnzymeNoDerivativeError` ("cannot handle blas argument within trmm").
  Reverse over Forward through `A * transpose(B)` and `X' * X` (the `syrk`
  branch) no longer raises `EnzymeInternalError`, and Reverse through
  `BLAS.spmv!` with an active packed matrix no longer fails to compile. As on
  Julia 1.10, a BLAS routine Enzyme has no native rule for in a mode is
  differentiated through its reference implementation: Julia 1.12 names the
  call after its library, and that call now reaches the implementation too.
  The repair is available as `Enzyme.has_dogfood_repair(:blas_fallback_wrappers)`.
- Differentiate BLAS and LAPACK calls such as `ccall((:dlacpy_64_, lbt()), ...)`
  on Julia 1.10–1.12. The derivative evaluates the library expression the
  first time the call site runs and uses that library for the original routine
  and its rule's companion routines. Check
  `Enzyme.has_dogfood_repair(:ccall_computed_blas_library)`.
- Add `Enzyme.derivative_report(f)`, which runs `f()` and reports the
  derivatives Enzyme used for it: each one compiled, linked from a package
  image or asked for again meanwhile, with the calls its compiled code makes
  at run time. A finding names the kind of call (run-time dispatch, Enzyme's own
  run-time differentiation of a call it could not resolve, a box, an
  allocation on Julia's heap, a native allocation such as the tape, or any
  other call into the runtime or a library), the callee, the compiled function
  and sweep, the source lines, whether the call is in a loop or only on an
  error path, and an allocation's size when it is a constant. Until now the
  code a derivative runs could only be read from the text the `DumpPostOpt`
  debug flag prints to standard error, or by compiling it a second time with
  `enzyme_code_llvm`, which does not see a derivative compiled at run time and
  needs the job's settings repeated by hand. Enzyme now reads the optimized
  module of every derivative once, before its JIT takes it, and keeps what it
  found with the compiled code and with the machine code a package image
  keeps. A report therefore costs no second compile and covers code compiled
  earlier in the session. `ir = true` also returns the LLVM bitcode of what
  the block compiled. Where the host hands a compiled derivative to its
  caller (`autodiff`, `autodiff_thunk`, Enzyme's run-time rules), it reads one
  counter more while no report is running. The code of the call itself is
  unchanged, because kernels on a device share it; so a later call through
  `autodiff_deferred`, or of a split-mode thunk the caller kept, is not seen.
  `Enzyme.has_dogfood_repair(:derivative_report)` reports the API;
  `test/derivative_report.jl` covers the scan and the report, and
  `test/precompile.jl` a derivative linked from an image.
- Differentiate a `ccall` that names no library on Julia 1.13, such as the
  `memchr` call behind `findfirst` of a character in a `String`. Julia 1.13 no
  longer attributes a C library function to libjulia-internal while compiling,
  so the call reached Enzyme as a lookup in no library and was named
  `ejlptr$memchr$0`, which libEnzyme does not know: Reverse mode raised "No
  create nofree of empty function (ejlptr$memchr$0)", and a package image
  either failed to precompile or kept no derivative calling such a function.
  The call is now named by its symbol, which the JIT looks up in the process,
  as Julia does. `Enzyme.has_dogfood_repair(:ccall_without_library)` reports
  the repair; `test/ccall_library.jl` covers `findfirst`, `cmp` and
  `ccall(:cos, ...)`, and `test/precompile.jl` derivatives kept in an image.
- Fix a crash while compiling a static Reverse derivative whose code has a
  load through a select of pointers in a block that flows into a phi of
  pointers, where both merge constant data or data the function made with
  other data. Splitting the select rebuilt the phis after it, and the phi was
  then split from freed memory: the process segfaulted in `merge_load_tree`,
  or compiling raised `UndefRefError` from `merge_predecessors_branch`,
  depending on what reused that memory (a Gaussian-process posterior with a
  Cholesky-factored covariance hit it). Every select is now split before the
  phis are collected.
  `Enzyme.has_dogfood_repair(:constant_merge_order)` reports the repair;
  `test/constant_merge_order.jl` covers the select's block placed before and
  after the phi's block, and two selects flowing into two phis.
- Accept captured BLAS input buffers in the readonly check for an unannotated
  function argument. The proof uses per-argument readonly and nocapture
  attributes only for typed raw data pointers, and ignores uses solely in
  Julia GC-root bundles. Captured output buffers and aliases in writable
  positions still raise `EnzymeMutabilityException`.
  `Enzyme.has_dogfood_repair(:readonly_pointer_operands)` reports the repair.
- Differentiate the derivative of a `Threads.@threads` loop. Forward over
  Reverse of a function with such a loop, a Hessian-vector product, aborted the
  process while compiling: "Call parameter type does not match function
  signature!", then "LLVM ERROR: function failed verification". Two things
  stood in the way. The code Enzyme keeps of a derivative for an outer one to
  differentiate had lost the scheduling flag of its `threading_run` calls,
  which a dead-argument pass folded into the callee, so the outer rule read
  the loop body in its place. And the callable that runs the body's derivative
  on each thread reached it through an address, which an outer derivative
  cannot differentiate ("No derivative available for indirect call through an
  inactive function pointer"). Functions whose calls the thread rules
  differentiate now keep their parameters in that code, and an outer derivative
  differentiates a callable that asks for the body's derivative, as any nested
  derivative does. First-order derivatives call the body's derivative as before.
  While a package image is written, the body's derivative that an outer one
  compiles accumulates atomically, so what the image keeps is right in sessions
  with any number of threads.
  `Enzyme.has_dogfood_repair(:nested_threaded_loops)` reports the repair;
  `test/nested_threads.jl` covers Forward over Reverse (also with a batch of
  directions, runtime activity, the static schedule and an active scalar held
  by the loop body), Reverse over Forward, Forward over Forward and Reverse over
  Reverse against closed forms, with one and with two threads, and a package
  whose image keeps two of them, run with one, two and four threads. Reverse
  over Reverse works on Julia 1.10; on Julia 1.12 and 1.13 it still stops with
  an `EnzymeInternalError` ("Illegal address space propagation"), which the
  tests pin as broken.
- Keep the tangent of a tape that an outer derivative hands from one function to
  another. On Julia 1.11 and later every pointer in a tape had the type
  `Core.LLVMPtr{Cvoid}`, which Enzyme takes for constant data, so Forward over
  a split-mode Reverse returned a second derivative of zero with no error.
  Enzyme differentiates a dynamic call and the body of a `Threads.@threads`
  loop in split mode, so a Hessian-vector product lost everything that flowed
  through a dynamic call (a method with unused trailing arguments, a call
  through `Base.inferencebarrier`, type-unstable code); `autodiff_thunk` with
  the reverse pass in a function Julia does not inline showed it directly.
  On Julia 1.10 a tape named the table of a cache's chunks a pointer to
  pointers to elements, although its later slots can hold offsets, and an outer
  derivative stopped with `IllegalTypeAnalysisException` under
  `--check-bounds=yes`. Both are now pointers to `Enzyme.Compiler.TapeMemory`,
  memory of unknown layout that may carry derivatives.
  `Enzyme.has_dogfood_repair(:tape_memory_pointers)` reports the repair;
  `test/nested_threads.jl` covers Forward over a split-mode Reverse without
  threads, for a loop that reads its input and for one that overwrites it, and
  the Hessian-vector product through a dynamic call in
  `test/readonly_argument.jl` is no longer pinned as broken on Julia 1.12.
- Return zero gradients when a guard rejects a nonfinite product, including
  `isfinite(x) && 0 <= x <= 1 ? x * x : -Inf` at `NaN` and either infinity.
  The native select repair now protects products whose operands are nonfinite
  or overflowed, extending the existing guarded-division repair.
  `Enzyme.has_dogfood_repair(:select_nonfinite_products)` reports the repair;
  `test/select_strong_zero.jl` covers scalar, array, batched and split Reverse,
  Forward over Reverse, and finite inputs whose intermediate products overflow.
- Clear the adjoint of a BLAS output that the call overwrote. A routine that
  computes `out := ... + beta * out` does not read `out` when `beta == 0`, and
  a copy never reads its destination, so the adjoint of what `out` held before
  is exactly zero. The reverse rules of `gemv`, `symv`, `spmv`, `gemm`, `symm`,
  `syrk` and `lacpy` multiplied the output's shadow by `beta` instead: a `NaN`
  or an infinity in the adjoint of the result stayed there (`0 * NaN` is `NaN`),
  and a later reverse pass over the same shadow, as with a work buffer whose
  shadow is kept across calls, returned `NaN` gradients. The reverse rule of
  `copy` did not clear the destination's shadow at all, so two copies into one
  vector gave a wrong gradient within a single reverse pass, and a shadow used
  again kept growing. The forward rule of `copy` with a constant source now
  writes a zero tangent instead of `0 *` the tangent it found.
  `Enzyme.has_dogfood_repair(:blas_overwritten_output)` reports the repair;
  `test/blas_overwritten_output.jl` covers every routine with `NaN` and
  infinite output adjoints, shadows used again, `beta != 0`, the triangle
  `syrk` writes, strided and reversed copies, batches, split mode, runtime
  activity, and Forward over Reverse.
- Compile a function that a Reverse derivative reaches through dynamic dispatch
  (`Base.invokelatest`, a call Julia could not infer, a splat) with the
  caller's `set_atomic_add` setting. Such a callee used to get the
  thread-count default whatever the caller set, so `false` left atomic updates
  in it in a process with several threads, and `true` was ignored in a process
  with one. A callee reached from `false` that itself runs a threaded loop or
  tasks is compiled with the default, as before, and so are the functions it
  calls dynamically; the bodies of threaded loops and tasks keep the default.
  A derivative kept in a package image for such a callee has one variant when
  it runs no work in parallel and two otherwise.
  `Enzyme.has_dogfood_repair(:atomic_add_dynamic_callees)` reports the repair;
  `test/threads.jl` covers generic, `invokelatest` and splatted calls and
  calls of a method without a specialized entry point under each setting,
  nested callees, callees that run threaded loops or tasks, and a shared
  shadow under contention, and `test/precompile.jl` the variants an image
  keeps.
- Compile everything a derivative kept in a package image links in as a
  session with several threads compiles it, in the variant the image keeps
  for such sessions. An image is written by a process with one thread, and
  that variant held the body of a `Threads.@threads` loop, a derivative
  taken with `autodiff_deferred` inside the function and the inner
  derivative of a nested one as compiled for one thread, with plain updates
  of shadow memory. A session with several threads that linked it lost
  updates and returned wrong gradients without an error: of a function with
  a threaded loop under the default setting, under
  `set_atomic_add(mode, true)` and in split mode, and of Forward over
  Reverse called from several threads that share a shadow. A derivative
  whose own setting settles how it accumulates now has a variant for several
  threads as well when it links such a part in. The body of `Enzyme.pmap`
  and `Enzyme.@parallel` lost updates the same way. Its derivative is taken
  with the inline ABI, whose code goes wherever the rule's value goes, so
  the rules now hold a plain and an atomic derivative of the body and take
  the one for the number of threads of the process that runs the loop. Any
  other derivative with the inline ABI is compiled for several threads while
  a package image is written. The body of a threaded loop that an outer
  derivative differentiates again, as in Forward over Reverse, follows the
  same rule in place of accumulating atomically whenever an image is
  written, so a session with one thread runs the plain variant of such a
  kept derivative.
  `Enzyme.has_dogfood_repair(:retained_several_threads)` reports the repair;
  `test/precompile.jl` runs these shapes in sessions with one and with two
  threads, and `test/threads.jl` counts the atomic updates of each variant.
- Leave a `getelementptr` address that names no element of an internal
  constant global alone when loads of the global are replaced by parts of its
  initializer. An address before the first element (index `-1`) with such a
  global as its base stopped the compile of a derivative with
  `InexactError: trunc(UInt32, 18446744073709551615)`, and a smaller index past
  the end crashed the process. With opaque pointers (Julia 1.11 and later) an
  address that indexes the global through another type, such as a struct read
  as an array, replaced the load by a different element with no error.
  `Enzyme.has_dogfood_repair(:constant_global_gep_paths)` reports the repair;
  `test/constant_global_gep.jl` covers addresses before and past arrays,
  vectors and nested fields, addresses through another type, the element loads
  that are still replaced, and a table read behind a `-1` sentinel in Reverse,
  Forward, and Forward over Reverse.
- Differentiate real `logabsbeta` with scalar partials, removing the recursive
  reverse tapes reached through `logbeta` and `beta`. Large positive arguments
  retain the stable log-gamma-ratio derivative, and the sign and nonpositive
  integer branches keep their existing behavior. Regression tests cover
  Forward, Reverse, batching, split and nested modes, and loop allocations.
  `Enzyme.has_dogfood_repair(:logbeta_partials)` reports the repair.
- Retrieve cached custom-rule return values at their reverse use instead of
  reusing a forward load that may not dominate that use. A conditional
  `reshape` followed by a broadcast could otherwise abort LLVM verification
  with "Instruction does not dominate all uses!". The native repair preserves
  the separate caching of rule-return fields and is reported by
  `Enzyme.has_dogfood_repair(:conditional_rule_return)`;
  `test/conditional_rule_return.jl` covers early returns, empty arrays,
  combined and split Reverse, batched Reverse, and Forward over Reverse.
- Sync with EnzymeAD/Enzyme.jl through `1ee9a6f8`. This brings GPUArrays 12 support,
  Julia's newer write barriers and allocation intrinsic, and the LLVM.jl 10 API.
  The dogfood compiler passes, retained derivatives, reports, and regression tests
  use the new API. The minimum LLVM.jl version is 10.4.3. Enzyme_jll stays at
  0.0.301 with the native build declared in `deps/dogfood_libenzyme.toml`.
- Limit the runtime `map` wrapper to long-tuple calls. A custom collection's
  `map` with an imprecise return type could otherwise re-enter the wrapper
  indefinitely and overflow the stack during differentiation.
  `Enzyme.has_dogfood_repair(:runtime_map_collection)` reports the repair;
  `test/tuple_map.jl` checks direct and splatted calls in Reverse, Forward,
  and batched Forward, alongside the existing long-tuple checks.
- Infer the return type of `autodiff_deferred` with the compiler of the calling
  code. The previous host-side query saw only host methods: where device code
  reads an array, such as a CUDA device array or a view of one, it met a
  throwing host stub and inferred `Union{}`. A kernel differentiating such a
  function with an inferred `Active` return then failed to compile, with
  `InvalidIRError` naming a dynamic `deferred_id_codegen`. Reverse and Forward
  deferred calls now see the caller's method table. An explicit reverse return
  annotation such as `Active{Float64}`, which raised an error, is accepted too.
  `Enzyme.has_dogfood_repair(:deferred_return_inference)` reports the repair;
  `test/cuda.jl` differentiates column views of device matrices in Reverse and
  Forward for Float32 and Float64, and `test/core/deferred.jl` covers the
  explicit annotation.
- Retain package-image derivatives that call library functions whose selected
  implementation has no exported name, such as glibc's `memchr` reached through
  `findfirst`. Enzyme uses its known foreign-function names and verifies that
  each resolves to the exact address in the containing library. Fresh processes
  can then link these derivatives instead of recompiling them; unknown pointers
  still prevent retention. `test/precompile.jl` checks fresh-process reuse and
  numerical results in Forward and Reverse.
- Give constant differentiable fields separate zero shadows when runtime tuple
  and struct constructors run under static Reverse. Such fields can now be
  captured alongside active data without a runtime-activity error or writes
  into the constant input.
- Omit nonexistent element-layout facts from array allocations initialized with
  the empty Memory singleton on Julia 1.11 and later. Constructor maps whose
  empty and nonempty arrays
  meet at a return can then differentiate without conflicting pointer and
  floating-point type facts. Array and Memory header facts are preserved.
  `Enzyme.has_dogfood_repair(:empty_array_types)` reports the repair.
- Repair and preserve the `sret`/`returnRoots` calling convention for retained
  helpers under `InlineABI`. First-order Forward through a helper returning
  both an inactive integer array and scalar data could otherwise crash Julia's
  GC lowering. `Enzyme.has_dogfood_repair(:inline_return_roots)` reports the
  repair; `test/inline_return_roots.jl` checks scalar and batched Forward and
  Reverse across several aggregate layouts.
- Use Base's inherited `ndims`, `eltype` and array conversion for `TupleArray`,
  avoiding invalidation of existing abstract-array callers when Enzyme loads.
- Preserve distinct allocation instances when an array is carried from one loop
  iteration to the next. Reverse replay could substitute an uninitialized new
  array header for the previous iteration's header, causing incorrect gradients
  or memory corruption in nested scans on Julia 1.13.
  `Enzyme.has_dogfood_repair(:loop_carried_allocations)` reports the repair;
  `test/loop_carried_allocations.jl` covers changing scan lengths, empty inputs,
  repeated calls, garbage collection, and combined and split Reverse.
- Support caller-owned structured destinations in reverse-mode `gradient!`,
  including tuples and named tuples of arrays and `Ref`s. Repeated calls zero
  and refill the same storage, including through DifferentiationInterface
  without contexts. `Enzyme.has_dogfood_repair(:structured_gradient_inplace)`
  reports the repair.
- Check only file-backed allocated ELF sections for embedded process addresses
  when retaining derivatives. Relocation records and other metadata no longer
  cause layout-dependent refusals; embedded addresses in code and data are still
  checked. `Enzyme.has_dogfood_repair(:retained_object_sections)` reports the repair.
- Keep the Julia type of a pointer reloaded from a stack slot where libEnzyme
  drops its tag, on Julia 1.12. Enzyme.jl tags such reloads before
  differentiation, but libEnzyme differentiates a copy of the function in which
  it has rewritten the slot's loads without the tag, and a slot it moves to the
  heap is declared an array of `Any` there. The mixed-activity handler then
  could not see that a reloaded index vector of a `view`, a `Vector{Int}`,
  holds no derivative, and raised `EnzymeRuntimeActivityError` in two places:
  a custom rule that holds `try`/`catch` or `try`/`finally`, differentiated
  again in Forward mode as a Hessian-vector product does (Julia zero-initializes
  the roots slot of an argument that a handler may read, which keeps the slot
  on the stack); and split-mode Reverse, or a dynamic call, of a vararg method
  whose `view` merges an index vector reloaded from its argument tuple with the
  copy `unalias` makes. `abs_typeof` now reads the type of an untagged reload
  from the slot's writes, by the rule of the tagging pass and in every module
  that pass has typed. `Enzyme.has_dogfood_repair(:untagged_slot_reloads)`
  reports the repair; `test/rule_handler_slot_reloads.jl` checks gradients and
  products through rules with either handler, and the split-mode and
  dynamic-call checks of `test/const_slot_reloads.jl` and
  `test/const_element_store.jl` now run on Julia 1.12 as on 1.10 and 1.13.
- Reduce native Reverse tape allocations when a runtime row count varies by
  outer event but is shared by its inner component loop. libEnzyme groups
  those component caches into one allocation per event and recomputes identical,
  safely speculatable branch arithmetic. Values and bounds that later writes
  can change remain taped. The build also includes upstream's clamp for hoisted
  counts of skipped inner loops (libEnzyme `eea6a012`).
  `Enzyme.has_dogfood_repair(:ragged_loop_cache)` reports the repair;
  `test/broadcast_ragged_cache.jl` checks broadcast shapes, mutation and tape sites.
- Accept singleton subtypes of `AbstractFloat` with no runtime payload in
  type layouts. This fixes type-layout assertions when
  differentiating MeasureTheory `For` measures with captured active values.
  Nonempty unsupported float types still require an explicit type mapping.
  `Enzyme.has_dogfood_repair(:singleton_float_layouts)` reports the repair;
  `test/float_layouts.jl` and `test/integration/MeasureTheory/runtests.jl` cover it.
- Accept `memset` initialization of local argument and GC roots slots in the
  readonly check. This lets Soss differentiate `For` measures over captured
  vector data. Writes through captured pointers remain rejected.
  `Enzyme.has_dogfood_repair(:readonly_local_memset)` reports the repair;
  `test/readonly_memset.jl` and `test/readonly_argument.jl` cover it.
- Preserve constant-data provenance through `jl_reshape_array` and
  `ijl_reshape_array`. On Julia 1.10, storing `vec` of a constant matrix beside
  an active vector now receives independent zero derivative storage instead of
  raising `EnzymeRuntimeActivityError`; the primal keeps its original aliases.
  Enable the existing Array reshape rule on Julia 1.11 and 1.12, whose
  MemoryRef array headers need the same handling as Julia 1.13.
  `Enzyme.has_dogfood_repair(:const_array_reshape)` reports the repair;
  `test/const_reshape.jl` covers reverse, forward, batch, split and nested modes.
- Pack eligible ragged Reverse caches into geometrically growing value buffers
  with saved event offsets, reducing allocations as event counts grow. Values
  and bounds that later writes can change remain taped. Buffer growth supports
  split reverse and higher derivatives; extra capacity and copying can increase
  peak native memory. This applies to scalar numeric caches with two allocation
  levels and known chunk bounds on 64-bit integral host pointers using `malloc`.
  `Enzyme.has_dogfood_repair(:packed_ragged_cache)` reports the repair, supplied
  by libEnzyme `e316a076`. `test/broadcast_ragged_cache.jl` covers split reverse,
  empty chunks, large growth steps and nested differentiation.
- Make Reverse over Forward of a typed nested comprehension over ranges,
  `Float64[ts[i] - d[j] for j in eachindex(d) for i in eachindex(ts)]` in a
  function Julia does not inline, compile. The gradient pass of the Forward
  derivative's split reverse dropped the next outer counter inserted into the
  `Flatten` iterator's state while it still built the cached state tuple's
  shadow from it: `EnzymeInternalError`, "Illegal replace ficticious phi for …
  add i64 %value_phi21, 1". libEnzyme's `is_value_needed_in_reverse` had
  memoized the state's loop-exit phi as never needed, provisionally, inside the
  evaluation of the loop-header phi that is its only user, and kept that answer
  once the header phi turned out needed. Answers read inside a cycle now stay
  provisional and are forgotten when the key they relied on turns out needed
  (libEnzyme build `b20b9440b32133907334d6cc60c21d1880ac5eb6`). `Enzyme.has_dogfood_repair(:use_analysis_cycle_memo)`
  reports it; `test/reverse_over_forward_collect.jl` is the canary.
- Stop deferred activity analysis from repeatedly revisiting the same dependency
  when an old hypothesis refills it. This caused intermittent `StackOverflowError`
  while compiling derivatives on Julia 1.12 with forced bounds checks. A dependency
  runs at most once while the known inactivity facts are unchanged, and remains
  pending for another attempt when new facts are proved (libEnzyme build
  `1204679cc8b68fc458be9bc2359e5132e9c841e1`).
  `Enzyme.has_dogfood_repair(:activity_reevaluation)` reports the repair;
  `test/data_pointer_phi.jl` and `test/inlined_loop_nest.jl` cover the affected cases.
- Make Forward over Reverse compile when the inner reverse caches an element of
  a `Vector{Vector{Int}}` and one of a `Vector{Vector{Float64}}` in a loop it
  may skip. Enzyme.jl seeds every cache slot of a GC-tracked pointer type with
  `jl_nothing` cast to the slot's type, LLVM uniques that constant expression,
  and libEnzyme's type analysis let what it learned from one cache's phi reach
  the seed of every other: `IllegalTypeAnalysisException`, "Illegal
  updateAnalysis" on `bitcast (@ejl_jl_nothing …)` with a cache phi as origin.
  A cast of a global marked `enzyme_ta_norecur` is now as opaque to type
  analysis as the global (libEnzyme build `b20b9440b32133907334d6cc60c21d1880ac5eb6`).
  `Enzyme.has_dogfood_repair(:norecur_cast_type_seed)` reports it;
  `test/forward_over_reverse_cache_seed.jl` is the canary.
- Preserve explicit type layouts beyond libEnzyme's 500-byte inference offset
  limit. A wide tuple of broadcast operands dispatched at run time could silently
  lose derivatives of its last fields. The native repair carries a finite bound
  with each supplied layout; the process-wide inference limit remains 500.
  `test/type_offset_layouts.jl` checks large layouts and Reverse through wide tuple
  tails and broadcasts. `Enzyme.has_dogfood_repair(:explicit_type_layouts)` reports
  the repair, supplied by libEnzyme `ce4dc798`.
- Restore the shadow vector's size and storage when reversing `_deleteend!` and
  `sizehint!` on Julia 1.11 and later. Earlier reverse instructions then read the
  original storage, and contributions through aliases to that storage are added
  correctly. This repairs misplaced adjoints through `filter!` on floating-point
  vectors while keeping paired MemoryRef loads recomputable. Preserve integer
  addresses used in pointer-offset calculations, so Reverse over Forward also
  uses the original offsets under forced bounds checking without caching GC roots.
  `Enzyme.has_dogfood_repair(:array_storage_adjoints)` reports it.
- Differentiate Base's `map` over a tuple of 32 or more elements whose elements are
  of several types. Base's `map(f, t::Any32)` and its two- and many-tuple methods fill
  a `Vector{Any}` at a run-time index and splat it back into a tuple, so one value
  carries every element type, and Julia's union split stores it into boxes laid out
  for each type. Type analysis gives a value one layout, so differentiating such a
  `map` raised `IllegalTypeAnalysisException` (and its result was never typed).
  DifferentiationInterface's `Rewrap`, `make_context_shadows` and
  `translate_prepared!` reach these methods with more than 31 contexts, so a nested
  derivative (`hvp` through `SecondOrder` of two `AutoEnzyme` backends) of a function
  with 40 `Constant` contexts and one `Cache` failed in both compositions on Julia
  1.10.12, while 40 `Constant` contexts alone, or 8 plus the `Cache`, differentiated.
  Enzyme's interpreter now maps a concretely typed tuple that reaches one of those
  methods field by field (`override_map`), in Base's order and over the shortest
  tuple; a more specific user `map` method stays authoritative, and the first-order
  `map` outside the differentiated code is unchanged. `test/tuple_map.jl`;
  `Enzyme.has_dogfood_repair(:long_tuple_map)` reports it.
- Apply the long-tuple `map` repair to runtime-dispatched calls, including tuples
  hidden behind `Base.inferencebarrier` and splatted argument tuples. Runtime
  differentiation previously compiled Base's `map` directly, missing the
  interpreter's call-site rewrite and raising `IllegalTypeAnalysisException` on
  mixed tuples of 32 or more elements. A Julia wrapper exposes the concrete runtime
  types to that rewrite while preserving more specific methods and custom rules.
  `test/tuple_map.jl`; `Enzyme.has_dogfood_repair(:runtime_tuple_map)` reports it.
- Clear every restored shadow element when reversing `jl_array_del_end`, which
  shrinks vectors on Julia 1.10, and use each lane's shadow in batched reverse.
  Previously only one element was cleared, so deleting several elements could
  leave stale adjoints in the restored tail. This also affected derivatives
  through `filter!`, including nested derivatives through `sort!(filter!(...))`.
  `test/array_del_end.jl` checks nonzero shadow seeds, partial and complete
  deletion, batching and runtime activity;
  `Enzyme.has_dogfood_repair(:array_del_end_adjoints)` reports it.
- Keep wide tuple splats typed during differentiation. Raise the interpreter's
  inference and optimization splat limits from 32 to 512, following upstream
  #3994 and matching the runtime helpers' argument budget. On Julia 1.12, calls
  with 32 or 40 constant arguments beside an active `Ref` now differentiate in
  Forward and Reverse instead of reaching an unsupported C-ABI generic call.
  This also enables the long-tuple map tests and nested DifferentiationInterface
  derivatives with 40 `Constant` contexts and one `Cache`. Consumer code needs no
  change. `Enzyme.has_dogfood_repair(:wide_active_calls)` reports the repair.
- Tag a boxed `Bool`, `Char` or integer that Enzyme allocates itself the way Julia tags
  it. From Julia 1.10 such a type has a small type tag (`enum jl_small_typeof_tags`):
  an object of it carries `tag << 4` in its header word, not a pointer to its datatype,
  and the garbage collector aborts the process (`GC error (probable corruption)`,
  printing the type) when it marks a pointer-tagged object of a small-tag type.
  `emit_allocobj!` tagged every box with the datatype pointer. That box is the primal
  a derivative returns when its entry returns a small `Union` of isbits members, such
  as `Union{Missing, Bool}` or `Union{Nothing, Int}`, with `ForwardWithPrimal`,
  `ReverseWithPrimal`, split mode, or any call Enzyme dispatches at run time (whose
  thunk always returns its primal), and a custom rule's union tape. ReactiveKernels met it in ordinary Reverse of a plate cell
  whose 33-operand broadcast dispatched `_cell_array_operand`, returning
  `Union{Missing, Bool}`, at run time: the next collection aborted the process. The new
  `emit_typetag!` emits the small tag as Julia's codegen does (`emit_tagfrom`), and a
  boxed `Bool` is `jl_true` or `jl_false`, as Julia boxes it: Julia compares boxed
  `Bool`s by pointer, so a tagged box of its own was `===` to neither.
  `Enzyme.has_dogfood_repair(:small_typetag_boxes)` reports it.
- Make static Reverse of `sum` over a lazy broadcast that reads `Const` data
  beside active data, `sum(Broadcast.instantiate(Broadcast.broadcasted(f, ds,
  y)))` with `Const(y)`, allocate what runtime activity allocates. On Julia
  1.10 and 1.13 it made a zero-filled copy of `y` on every call, 8 bytes per
  element: at 5000 elements 280,544 bytes per gradient against 240,496 with
  runtime activity (Julia 1.10.12). The `Broadcasted` reaches Base's pairwise
  `mapreduce_impl`, which calls itself with the same struct, and the
  constant-field proof gave up any slot a recursive call passes back to its own
  function. `constant_field_places` now treats a slot passed on at the offset it
  was received at as adding no place; a cycle that moves the offset still gives
  the slot up. `Enzyme.has_dogfood_repair(:recursive_constant_fields)` reports
  it.
- Merge upstream through `0126567` (#4035): differentiate broadcast and `map`
  over arrays of structs with inline fields containing padding. Preserve
  dogfood's cycle-aware offset analysis and readonly argument checks. The
  package versions, Enzyme_jll 0.0.301 pin, and declared compiler build are
  unchanged.
- Merge upstream through `a154f47`, Enzyme 0.13.220: TypeTrees of arrays and
  memory with element type `Union{}`, Julia runtime singleton and exception
  globals marked inactive, mode-specific custom-rule attributes stripped from
  cached bitcode, `jl_ptr_to_array` forward with an active value,
  `MixedDuplicated` task closures, `hypot` derivatives of mixed-precision
  arguments in their argument and return types, multi-element type metadata for
  fixed-size copies, `eps`, `nextfloat` and `prevfloat` read-only through
  pointers, sparse shadows in `@import_rrule`, and `julia.get_pgcstack_or_new`
  recomputable. Keep dogfood's Enzyme_jll 0.0.301 pin, its declared compiler
  build and its in-tree EnzymeCore 0.8.28.
- Make `Enzyme.make_zero(x)` and `Enzyme.make_zero!(x)` of a point that is a
  tuple, named tuple or `Ref` of floating-point numbers, integers, and arrays or
  `Ref`s of floating-point numbers cost what building its shadow by hand costs.
  `Enzyme.gradient` calls `make_zero` on each such argument at every call. On
  Julia 1.10.12, `make_zero` of `([0.1, 0.2, 0.3], Ref(0.5), Ref(0.7))` took 66
  to 68 ns and 448 bytes, against 15 to 17 ns and 112 bytes by hand; it now takes
  15 to 16 ns and 112 bytes, and its `make_zero!` 2.2 ns instead of 83 to 86 ns
  and 400 bytes. With a vector and 11 `Ref`s, `make_zero` took 1.25 to 1.32 µs
  and now takes 34 to 36 ns. Two causes:
  - `make_zero` built an `IdDict` at every call, and `make_zero!` an `IdSet`, so
    that two references to one array get one shadow. Such a value holds no
    references among its parts, so a copy now compares its arrays and `Ref`s with
    `===` instead (up to 32 of them; `===` of values of two different types
    folds away), and zeroing it in place needs no set at all. Any other value
    keeps the table.
  - The `Tuple` method of `make_zero` read each field's type as
    `RT.parameters[i]`, which does not infer when Julia loops over a tuple of
    more than 10 fields, so each field dispatched dynamically. It now unrolls up
    to 32 fields with `fieldtype`. A tuple type with an abstract field, passed to
    the four-argument `make_zero`, now zeroes the tuple as its concrete type
    instead of raising an `AssertionError`.

  `Enzyme.has_dogfood_repair(:make_zero_tuple_points)` reports it.
- Make Reverse of a loop whose carried value is read from an array on every edge
  into the loop, such as a loop with its first step peeled (`yp = y[first]; for
  t in first+1:last; …; yp = y[t]; end`), cost close to what the same loop costs
  without the peel on Julia 1.10: inlined into an outer loop, 1.02 to 1.05 times
  it instead of 1.05 to 1.10, and in a function Julia does not inline, under
  strict derivative arithmetic, 1.04 instead of 1.13 to 1.16. LLVM folds such a
  carry into a load through a phi of element addresses. `nodecayed_phis!`
  rewrote that phi into a phi of array objects and offsets, so the reverse pass
  reloaded the array and its data pointer on every iteration.
  `unfold_field_phi_loads!` now loads in the predecessors instead, which leaves
  a phi of the values. `Enzyme.Compiler.UnfoldDataPhiLoads[] = false` restores
  the old rewrite. `Enzyme.has_dogfood_repair(:data_phi_loads)` reports it.
- Make Reverse of an inner loop that reads a value computed through a branch
  cost what the same loop costs in a function Julia does not inline (dogfood
  libEnzyme build `10018598`). In `w = l < 0.1 ? f(l) : g(l)` followed by an
  inner loop reading `w`, the reverse pass rebuilt `w` on every inner iteration:
  a branch on the same condition and the taken arm's computation, calls
  included. It is now rebuilt once per entry of the inner loop's reverse, when
  its arms and the conditions between them can be read there. An arm may read
  the result of a call that carries derivatives from its cache.
  `-enzyme-reverse-loop-entry-merges=0` restores the old placement.
  `Enzyme.has_dogfood_repair(:reverse_loop_entry_merges)` reports it.
- Let a package check, before it compiles a derivative, that this dogfood
  commit carries the repairs it needs. Every dogfood commit reports the same
  version number as a registered release, so a `[compat]` entry cannot tell
  dogfood commits apart, and a repair in libEnzyme only counts when the library
  that loaded is the build `deps/dogfood_libenzyme.toml` declares.
  `deps/dogfood_repairs/` now holds one file per repair the dogfood line
  carries, named after the repair. `Enzyme.dogfood_repairs()` lists the repairs
  this process carries, `Enzyme.has_dogfood_repair(name)` asks for one, and
  `Enzyme.require_dogfood_repairs(names...; requester)` throws
  `Enzyme.DogfoodRepairMissing`, naming each missing repair and why: this
  source predates it, or the loaded libEnzyme is not the declared build.
  `Enzyme.dogfood_libenzyme()` returns the declared build, the loaded library,
  and whether they match. Dogfood commits before this one lack these
  functions, so check `isdefined(Enzyme, :require_dogfood_repairs)` first.
- Give dogfood derivative arithmetic the fast-math flags `nsz` and `contract` by
  default (dogfood libEnzyme build `3cee1409`). Fully strict arithmetic, the default
  since build `df199913`, kept an adjoint's `+ 0.0` (strict IEEE arithmetic does not
  fold it, since `-0.0 + 0.0` is `+0.0`) and every separately rounded multiply and
  add. On Julia 1.10 that made the Reverse gradient of a plain Normal log-density loop
  2.1 times as slow as registered Enzyme, and a quadratic reduction 2.8 times as slow
  as fast math. Neither flag regroups an expression or assumes anything about NaN or
  infinity, so a representable derivative such as that of `exp(log(t * 1e-190))` still
  does not underflow. The new `Enzyme.API.fast_math_flags!` chooses the flags, and
  `fast_math_flags!()` restores fully strict arithmetic; `fast_math!(true)` still
  allows every flag.
- Make Reverse of an inner loop inlined into an outer loop cost what the same
  loop costs in a function Julia does not inline (dogfood libEnzyme build
  `576e674a`). An outer loop over paths gathers each path's slice, runs a
  recurrence over it into a fresh vector and reads that vector back, as
  ReactiveKernels lowers a scan inside a plate cell. Inlined, its gradient took
  up to twice as long on Julia 1.10, with one more trajectory-sized allocation
  per path. Three repairs remove the difference:
  - A later call that writes only memory it creates, such as the next path's
    gather, no longer makes an earlier load uncacheable, so the gathered
    elements and constant weights are reloaded rather than taped at every step.
  - Numbers read back from a fresh array no longer make it look exposed to a
    call, so storing into the output does not make the gather tape its indices.
  - On Julia 1.10, a load of the length of a vector made by
    `jl_alloc_array_1d(atype, n)` that nothing can resize reads `n`. The reverse
    pass then needs neither the vector nor a rebuilt copy of it (replaying the
    whole recurrence) to bound the loop that reads it.
- Give a guarded division its derivative where the guard is false, in Reverse
  mode (dogfood libEnzyme build `0a3566d8`). LLVM speculates guarded code into
  a select: `x > t ? 1 / x : 0.0` becomes `select(x > t, 1 / x, 0.0)`, with the
  division running on every path, and a repeated guard
  (`x > t ? 1 / (x > t ? x : 1.0) : 0.0`) or a guarded operand
  (`1 / (x > t ? x : Inf)`) compiles to the same select. Where the guard is
  false the reverse pass gives the division a zero adjoint, and its rule then
  computed `0 / 0` and `0 * Inf` at `x = 0`: the Reverse derivative was NaN.
  An unused output of the same function made the whole gradient NaN, as the
  posterior moments do that a Kalman update returns beside its log predictive
  density when its pseudo-inverse guards a zero eigenvalue. The reverse rules of
  a value that reaches the result only through select arms, and is a division,
  a remainder or a call or is computed from one, now treat a zero adjoint as
  exactly zero, as `set_strong_zero` does everywhere. Other rules are
  unchanged; libEnzyme's `-enzyme-select-strong-zero=0` restores the previous
  ones.
- Keep the elements of a fresh array that a function Julia does not inline
  fills, on Julia 1.10 (dogfood libEnzyme build `48fe7ef5`). Such a function
  receives the array's header, which it only reads: it loads the data pointer
  from the header and writes the elements through it, so LLVM marks the header
  operand `readonly`. libEnzyme took that to mean nothing wrote the array,
  recreated it uninitialized in the reverse pass, and the reverse of a later
  reader of the array read that memory. The gradient of everything upstream of
  the array came back as whatever the allocator handed out, beside a right
  primal, as for a multivariate normal log density whose
  `Matrix{Float64}(undef, k, G)` a non-inlined forward substitution fills. Such a call now counts as
  writing the array unless the callee's body shows it writes no storage the
  array owns, so the reverse pass keeps the filled array.
- Stop allocating a tape per call, on Julia 1.12 and 1.13, in Reverse of a
  recursive function Julia does not inline that reads a view or an array, such
  as Base's pairwise `sum` of a view of 16 or more elements: 48 to 64 bytes per
  node of the recursion on every warm call. The reverse pass now recomputes the
  root of a `MemoryRef` read (the array's `Memory`) together with its data
  pointer instead of taping it, and `julia.write_barrier` is declared with the
  attributes Julia's codegen gives it, so alias analysis no longer takes it for
  a write to any memory. Split-mode tapes over arrays lose that root, so
  `tape_type` on Julia 1.11+ now matches Julia 1.10. On Julia 1.12, Forward
  over Reverse of such a `sum` over 1,025 or more elements no longer raises
  `EnzymeNoDerivativeError`.
- Stop corrupting the JIT's symbol table, on Julia 1.10 and 1.12, when
  `autodiff_deferred` is called outside of a differentiated function. That call
  jumps through a lazy trampoline whose module was emitted against a
  materialization responsibility for the trampoline's target alone, while the
  module also defined other global symbols, such as the `libname_<function>_<n>`
  cache Julia 1.10 and 1.12 keep for a `ccall` whose library is a run-time value
  (SpecialFunctions' `erfcx` has one). Julia's object layer resolves such symbols without claiming
  them, and LLVM then read and wrote past the end of the dylib's symbol table:
  the first call segfaulted ("JIT session error: Failed to materialize
  symbols", then `unknown function (ip: (nil))`), or the process aborted later
  with "double free or corruption". The trampoline's module now exports its
  target only.
- Return the primal value from `ReverseWithPrimal` on every path (dogfood
  libEnzyme build `42a2ee9a`). Combined Reverse may run a call's forward pass
  inside its reverse pass, and it then moved the store of the return value
  after that call even when the returned value did not depend on it. A path
  that skipped the call (such as Base's `_copyto_impl!` behind a slice
  `u[2:n]` that is empty at run time) returned whatever the return slot held,
  beside a right gradient. The store now moves only with a returned value that
  depends on the call, and a call is not combined when what would move with it
  lies on a path that may skip it.
- Differentiate a `Const` array read back from a stack slot beside active data
  under static activity. A vararg method stores its `Const` arguments into a
  tuple, and a large function keeps that tuple on the stack, so an overlay of
  `Const` and active data is built from a reload of the tuple, not from the
  argument. Two things raised `EnzymeRuntimeActivityError` there:
  `view(overlay, rows)` reaches `objectid` of the overlay through Base's default
  `dataids`, and the constant-field proof read that call as an escape; and the
  mixed-activity handler did not recognize a reload as `Const`-argument data, so
  any read the proof does not cover raised in a large function what a small one
  answers with a zero-filled copy. The proof now knows `objectid` only reads,
  which needs no copy, and the handler accepts a reload whose field only ever
  holds such data, whether the slot is on the stack or libEnzyme moved it to the
  heap. Julia 1.12 reloads the tuple's pointers from a separate slot, which the
  proof does not reach: there such a read gets a zero-filled copy of the `Const`
  array per call, and split mode still raises where Base's `unalias` merges a
  reloaded index vector with its copy.
- Give each incoming edge of a merged value its own zero-filled shadow. The
  mixed-activity handler reused the copy it had made at the end of one incoming
  block on the merge's other edges, which that block need not dominate, and LLVM
  aborted with `Instruction does not dominate all uses!`.
- Keep the stores into a stack slot that only `objectid` reads. Enzyme declared
  the runtime call to read no memory, so LLVM could delete them, and the runtime
  then followed whatever pointers the uninitialized slot held: a segfault in any
  mode for `iseven(objectid(p))` as the last read of a struct `p`. A reverse pass
  also recomputed the call from the slot as the last loop iteration left it, so a
  derivative that depends on such a hash was silently wrong, with runtime activity
  too. It no longer assumes it can.
- Differentiate Forward over Reverse (a Hessian-vector product) through matrix
  products that reach BLAS `gemm`, `syrk` or `symm` (dogfood libEnzyme build
  `3a825a54`). Their reverse rules scale the output's shadow with LAPACK's
  `lascl`, which had no derivative in any mode, so the outer Forward pass
  raised `No forward mode derivative found for dlascl_64_`, or, for
  `A * transpose(B)`, "The original primal code hits this error condition":
  libEnzyme reported a missing forward derivative only at its first call and
  left later calls a stub ending in `unreachable`. `lascl` now has Forward and
  Reverse rules for its matrix (an active scale factor is refused), every call
  of a function without a forward derivative raises the error, and the Forward
  rules of `gemm`, `symm` and `syrk` raise their refusal of an active `beta`
  instead of crashing the compiler. A constant operand still fails in Forward
  over Reverse (todo `0mcxlsc`).
- Recompute a value of an outer loop iteration once per entry of an inner
  loop's reverse, not again in each of its arms on every inner iteration
  (dogfood libEnzyme build `7f23cb72`). Julia arrays make that value a chain of
  dependent loads (`idx.data`, `idx[j]`, `idx[j].data`), which the same loop in
  a function of its own gets as arguments. This was the remaining 6 to 7% of
  Reverse of a ragged nest over that outlined spelling on Julia 1.12 and 1.13.
- Fix an LLVM verifier abort ("Call parameter type does not match function
  signature!") on Julia 1.10 when a function differentiated as a callee, or in
  split mode, takes `view` of a `SubArray` of a custom array type it holds on
  the stack (dogfood libEnzyme build `979b679a`). `view` calls `objectid` of
  the parent through Base's aliasing check, and Julia passes that stack slot to
  the runtime as an `i8` pointer. When Enzyme moved the slot to the heap, the
  call kept the slot's own pointer type; it now gets a bitcast to `i8`.
- Do not recompute a call on a path the forward pass skipped (dogfood
  libEnzyme build `045d93e1`). When the reverse pass recomputes a value that
  three paths merge, one of which skips a call while the other two branch on
  its result, it evaluated that branch condition on all three paths, from
  values the skipping path never computed. A recomputed `sqrt` then threw a
  `DomainError` the primal never raised, for example in a loop over
  `x <= 0 ? 1.0 : (r = sqrt(x); r >= 2 ? exp(r) : r)`. The condition is now
  computed only on the two paths that ran it, unless it is safe to speculate.
- Avoid saving reader inputs for every term when results are written into a
  fresh output array that the reader cannot access (dogfood libEnzyme build
  `08f0e8d9`). The cache analysis now proves that private output storage stays
  inaccessible to the reader, including across loop iterations. Passing or
  publishing that storage to the reader still retains the required caches.
- Fix a segfault on Julia 1.13 (LLVM 20) while compiling a Reverse derivative
  (dogfood libEnzyme build `2cc9b459`). Deciding whether a split reverse pass
  replays a loop only once asked scalar evolution for the loop's trip count
  after Enzyme had inserted placeholder phis without incoming values, and
  LLVM 20's loop guards read the first incoming block of such a phi. The
  decision now takes the loop limit Enzyme already computed for that loop.
- Decide which arm of a branch a loop iteration took from the recomputed
  branch conditions, not from a cache (dogfood libEnzyme build `f57e12db`).
  When four or more paths met in one block inside a loop, as in
  `LogExpFunctions.log1pexp`, the reverse pass taped the path taken at every
  iteration. In a nested loop whose inner trip count varies, each outer
  iteration allocated its own buffer for that tape, which made Reverse of
  such a nest about 1.35 times slower than the same loop with its inner loop
  outlined. Conditions that cannot be recomputed safely keep the cache.
- Differentiate a read that picks each element from data the function made
  itself or from active data, `iszero(s) ? c[i] : active[s]` with `c` computed
  from a `Const` argument, under static activity. LLVM folds the two loads into
  one load through a merge of the two pointers, usually behind the bounds check
  of the destination, and reaching it raised `EnzymeRuntimeActivityError` on the
  path that takes `c`. Such loads are now made on each side, whichever side turns
  out to hold derivatives, by cloning the blocks up to the load where they sit
  behind a branch, and no copy of `c` is made. This also removes the copy of a
  `Const` array that remained on Julia 1.12 under `--check-bounds=yes`. An array
  a call returns as new memory, such as a `copy`, now gets a zero shadow where
  the merged array itself reaches a call, as an array the function allocates did.
- Differentiate Forward over Reverse through `append!` or `copyto!` from a
  `SubArray` on Julia 1.10. The augmented primal of `copyto!` reads a field of
  `unalias(dest, src)` through a pointer phi of the `src` argument and a copy of
  it; a nested derivative could not keep that phi rooted and threw "Enzyme could
  not determine how to keep a pointer phi in this function rooted" when it was
  reached. Such loads are now made in the phi's predecessors.
- Differentiate again, in a later session, what a package differentiated while
  its image was written: in split mode, in forward-mode `gradient` and
  `jacobian`, and in nested modes. Split-mode thunks (`autodiff_thunk`,
  reverse-mode `jacobian`, and the pullbacks of DifferentiationInterface) and
  the inner derivative of a nested one were compiled while their caller was
  inferred and kept in its code by their addresses, and the one-hot seeds of
  forward mode were built by code that named a type and a runtime function by
  their addresses; an image written with any of them segfaulted in every
  session that loaded it. While an image is written, split-mode code now
  fetches its thunks at run time, the seeds are built in plain Julia, and
  code that still holds an address is valid only in the world it was inferred
  in, which keeps it out of the image.
- Support literal constant objects captured beside active data, including a
  dictionary inside a callback that reads active views. Static differentiation
  now gives these objects a separate zero-filled shadow when one is needed,
  instead of raising `EnzymeRuntimeActivityError`.
- Differentiate a broadcast that copies an operand which may alias its
  destination, on Julia 1.13. LLVM 20 merged the data pointers of the copy's
  `Memory` and of the original `Array` into one load through a phi of their
  field addresses, which Enzyme turned into a phi of the two objects and then
  rejected with `IllegalTypeAnalysisException`. The load now stays on each
  edge. This covers broadcasting a scalar/vector union inside a loop.
- Stop copying the numbers a call read when the caller then stores only
  pointers (dogfood libEnzyme build `ece5ac54`). Any store after a call that
  Julia does not inline made Enzyme assume it may overwrite what the call
  read, so the call's reverse pass kept a copy. Storing a buffer back into
  the `Ref` it came from, as in `slot[] = mul!(slot[], X, b)`, copied all of
  `X` on every gradient, about half again the time of the same product
  without the store. A store of a pointer cannot overwrite numbers, so such
  a call now rereads them. A later store of a number still keeps the copy.
- Cache a value that does not change across the iterations of a loop once
  per entry of that loop, not once per iteration (dogfood libEnzyme build
  `f392eba5`). A load in a loop, from memory no instruction of the loop
  writes, through an address the loop does not change, was taped at every
  iteration when the reverse pass could not reload it. A `sum` over a
  generator inside a loop did so for each captured array and its shadow, at
  every term of the sum: about 150 bytes per term, now about 2.
- Preserve input shadows when a function returns newly initialized storage
  (dogfood libEnzyme build `33709d12`). Reverse differentiation through a
  non-inlined array gather could segfault because the compiler treated those
  writes as invisible outside the call and discarded the input's shadow.
  Returning a pointer loaded from a new object also retains the writes.
- Fix a deadlock when derivatives first compile on several threads at once. A
  derivative compiled at its first call held Enzyme's compile lock while it
  emitted code, which needs Julia's codegen lock (the type-inference lock on
  Julia 1.11 to 1.13). A split-mode or nested derivative compiles while Julia
  infers its caller, holding that lock, and waited for Enzyme's. It now
  compiles beside the holder instead, and what compiles share in globals is
  guarded by locks held without blocking.
- Reuse the zero shadow of constant data stored into a write-only output. When
  combined Reverse mode stores a constant array, such as the parent of a view
  that mixes it with active data, into a `Duplicated` output, a later call now
  reuses the zero copy an earlier call put there, if Enzyme allocated it and it
  is still zero, instead of allocating a new copy as long as the array. A
  reference kept to an earlier output shadow may therefore share that buffer
  with a later call's shadow (FAQ, "Reused zero shadows of constant data").
- Differentiate conditional integer/float denominators and boxed scalar/vector
  unions in ordinary Reverse mode. Uses with a proven branch condition now
  select the appropriate input before casts and loads, avoiding conflicting
  integer, floating-point and pointer types during analysis. The same proofs
  remove unreachable boxing branches before their layouts enter a pointer PHI.
  This also handles PHIs formed by branches with side effects, including
  scalar/vector broadcast preprocessing followed by a generated shape fold.
- Stop copying everything activity analysis knows into every hypothesis
  (dogfood libEnzyme build `c9796794`). Each hypothesis now shares its sets
  with the analyzer that created it, importing one walks only what it added,
  and a search of memory asks alias analysis only about the memory accesses
  whose answer can matter. On a 97,303-instruction function this cuts the time
  in activity analysis 5- to 9-fold and the first gradient by roughly 6%. Its
  verdicts and the gradients are unchanged. The alias queries that remain still
  grow quadratically with the size of the function, and so does most of the rest
  of the first gradient.
- Support custom rules that return an input or its shadow as a cached value
  (dogfood libEnzyme build `ef75bdc7`, upstream EnzymeAD/Enzyme#3206).
  Reverse differentiation through a dynamic `setproperty!` whose return is used
  now computes the gradient instead of aborting in the compiler.
- Type a stack slot that holds only floats, such as an `NTuple{N, Float64}`
  a loop reads at a runtime index. Reverse raised `EnzymeNoTypeError`
  ("Cannot deduce type of phi") where a function merged a float with a reload
  of an element of such a slot that nothing else typed.
- Release integer loop-count caches after Forward over Reverse through nested
  dynamic loops (dogfood libEnzyme build `c1743bf9`). The outer Forward pass
  removed their original deallocation because the pointer needed no shadow,
  so repeated Hessian-vector products retained native memory despite reporting
  no Julia allocations. Consumer code needs no change.
- Fix Forward over Reverse of a function with a large tape on Julia 1.10
  (dogfood libEnzyme build `048872e7`), such as a `filter!` or a few array
  operations under a function that returns several arrays. It segfaulted in
  libEnzyme on an `xor` of a length read from the tape, raised `broken gc
  calling conv fix`, segfaulted in Julia's GC lowering, or raised
  `EnzymeRuntimeActivityError`. Values read from a tape now keep their type,
  a tracked `sret` field is cast to its root slot's type, `returnRoots` stay
  beside their `sret` after the calling convention fixup, and integers and arrays
  of integers copied into a tape are their own shadows. An active `xor` of unknown
  type now raises `EnzymeNoDerivativeError` instead of crashing. This also fixes
  `EnzymeNoDerivativeError` for Forward over Reverse through `push!` in `unique` on
  Julia 1.12.
- Merge upstream through `dd86d5435`, including LLVM lifetime fixes, separate
  readonly and attribute-preserving custom-rule hooks, and the shadow of a
  type-unstable `setfield!` return. Keep dogfood's Enzyme_jll 0.0.301 pin and
  declared compiler build. Dogfood is 0.13.218 and requires its in-tree
  EnzymeCore 0.8.28, which also carries `set_atomic_add`.

- Fix `Illegal cached pointer` on the first Reverse gradient, on Julia 1.10, of a
  function that reads an array element in a loop when both the array and the
  index have to be kept for the reverse pass (dogfood libEnzyme build `fce75191`).
  The choice of what to keep could land on the array's data pointer, which cannot
  be kept. It now keeps the array and reloads the pointer. Build `1c92729e` made
  this reachable in compiled model kernels.
- Do not run LLVM's Attributor on code that has already been differentiated
  (Julia 1.10 and 1.11; later versions never run it). Seeding it walks the code
  that must execute around every pointer and every value passed to a call, so
  its time grows with the square of a straight-line region, and a batch of `W`
  tangents makes the differentiated region `W` times longer. The first call of
  a batched Forward over Reverse derivative therefore compiled in time quadratic
  in `W`. Differentiation has used what the Attributor inferred by then, and a
  nested differentiation runs it again on the code it imports.
  `Enzyme.Compiler.RunAttributorAfterAD[] = true` restores the previous behavior.
- Compute Forward-mode derivatives of a division as `(dx - (dy / y) * x) / y`
  (dogfood libEnzyme build `2b1f1cfe`). The previous rule divided by `y * y`,
  which underflows for divisors below about 1e-154 and overflows above about
  1e154, so nested derivatives through `log` of a tiny value, or through any
  division by one, came out `Inf` or `NaN` although they are representable.
- Reduce redundant reverse caches for fresh array buffers on Julia 1.10.
  Merged empty-Memory paths on later Julia versions remain conservative.
- Keep that reduction through a ReactiveKernels/BRM model kernel, which
  applies `vec` to the call's result and passes its inputs as fields of an
  aggregate argument, and after a broadcast that allocates its output on each
  branch. Writes into objects allocated after the call, writes through a
  header merged from such allocations, and calls that write only memory they
  create no longer mark the call's inputs as overwritten.
- Keep it through later calls that write only arrays created after the call:
  a function that writes the elements of an array it allocates (a broadcast
  or a readout into `similar` that Julia does not inline), a function that
  returns such an array, and a function that writes an argument which is
  such an array, as `sum(A; dims)` does through `reducedim_initarray` and
  `_mapreducedim!`. Splats of tuples or arrays into `tuple` through
  `Core._apply_iterate` count as writing only their result. Through a
  ReactiveKernels/BRM model kernel this cuts the reverse storage of a
  multi-channel field consumed that way from 113-1,003 to 7-29 bytes per
  row-feature on Julia 1.10.
- Keep it across a whole model kernel: a call's inputs no longer count as
  overwritten by later stores into the kernel's own stack slots, by later
  calls that fill only arrays they allocate through calls that write the
  arrays they are given (a matrix product through `gemm_wrapper!` and BLAS,
  `collect` of arrays it computes, `push!` onto a vector it allocates), by
  mutually recursive calls that write nothing existing, or by
  `julia.write_barrier`. A kernel evaluating two or three such fields, or
  grouping one field's result with `collect`, keeps about 5-8 instead of
  48-88 bytes per row-feature on Julia 1.10.
- Default dogfood derivative arithmetic to strict floating-point semantics.
  This prevents reassociation from underflowing representable gradients such
  as `exp(log(t * 1e-190))`. Explicit `Enzyme.API.fast_math!(true)` remains
  available before derivative compilation.
- Compile and log from generated functions without calling a logger that has
  no methods in the running world, such as Test's `TestLogger` when Test loads
  after Enzyme. On Julia 1.10 such a task logger made nested derivatives fail
  for the rest of the process, and on Julia 1.10, 1.12 and 1.13 such a global
  logger broke derivatives. Messages Enzyme logs while compiling are now written to
  `Core.stderr` by `SimpleLogger`, without color.
- Differentiate statically through the tape of an inner derivative that holds
  constant data. Forward over Reverse and Reverse over Forward of a function
  that runs `sort`, `unique` or `unique!` on `Const` data raised
  `EnzymeRuntimeActivityError`. A member of an active call's result now takes
  the shadow the callee's derivative gave it, a tape member no reverse pass
  reads needs none, and a merge of `true` and `false` is known to be a `Bool`.
- Reverse through a function that is not inlined and reads an element of a tuple, or a field of
  another object, whose type is known only at run time, as in `getindex(t::Tuple, i::Int)`, no
  longer raises `BoundsError: attempt to access Nothing`. Enzyme took the call for inactive, as it
  only reads memory, and passed its reverse `nothing` instead of the shadow of the object, unless
  the reverse ran together with the call. On Julia 1.10, whether Julia calls such a function could
  depend on what had been differentiated before, so a gradient could work alone and fail later in
  the same session. Check for `field_readers` with `Enzyme.has_dogfood_repair`.

## 0.13.248

- Merge upstream through `9b238952` with EnzymeCore 0.8.33 and Enzyme_jll 0.0.325.
  The native build is unchanged. The compiler and its JIT initialize on first use.
- Sparse `mul!` adds a forward rule and supports transposed and adjoint matrices.
  Reverse keeps the check for a constant destination and reuses a disjoint
  sparse matrix when its storage is known to be unchanged.
- `make_zero!` and `remake_zero!` accept `deduplicate = Val(false)` for cycle-only
  tracking. Keep shared ownership and runtime object checks in `make_zero`.

## 0.13.234

- Merge upstream through `f52fcc15`. CPU compilation and reflection use GPUCompiler's
  frozen world when available. Julia callbacks from libEnzyme restore the compiler's
  world while rule lookup still uses the world of the differentiated code.
- Pair with EnzymeCore 0.8.32. The Enzyme_jll dependency advances to 0.0.320.
  The declared native build stays unchanged. GPUArrays 13 and ObjectFile 0.6
  are now supported by the dependency bounds.
- Reverse through sparse `mul!` saves the dense input for the matrix gradient
  even when a later write reuses its buffer (#3725). A disjoint `Const` sparse
  matrix can still avoid a copy.

## 0.13.228

- Merge upstream through `b261dbce`, Enzyme 0.13.226 and EnzymeCore 0.8.30. The upstream
  release notes below list its changes. Upstream's 0.13.227 is not included; it only moves
  Enzyme_jll to 0.0.320. Activity results and rule lookups now hold for a
  range of worlds and are followed as such, also by the derivatives this line keeps in
  package images, compiles at their first call or shares between callers.
- BLAS `trmv`, `trmm`, `trsv` and `trsm` in Forward, `trsv` and `trsm` in Reverse, and BLAS
  in Forward with runtime activity still use the fallback implementation. Upstream turned
  it off for them in #4262, #4298 and #4292, for rules that Enzyme_jll 0.0.319 has and the
  libEnzyme build of this line does not have yet.
- With several lanes, a task made in differentiated code has one shadow task for each lane,
  each with that lane's derivative of the result. In Reverse the task of the first lane runs
  the reverse pass of all of them.
- The reverse pass of `@sync`, which upstream's rule for `Base.sync_end` starts, counts the
  waits for each task as `wait` and `fetch` do. A task that is also fetched is reversed once,
  after the last of them.
- On Julia 1.10, an `autodiff` call first compiled in a world from before a rule was added or
  deleted no longer keeps serving its callers in later worlds. The entry points now pass the
  activity of the return value as a type, not in a tuple, so inference sees the worlds the
  derivative is valid in.

## 0.13.224

- Register well-known Julia values when the JIT is created, including during Enzyme
  precompilation, so upstream's canonical value names resolve in the compiler workload.
- Merge upstream through `1c23303b`, including `EnzymeCore.TypeEgal`, rule lookup for
  signatures with `where` variables, integer load/store type annotations, and Julia 1.14
  task and return-root support. Preserve the dogfood interpreter and return-buffer repairs.
- Require the paired EnzymeCore 0.8.30, above registered 0.8.29, so resolving Enzyme
  alone cannot silently substitute a registered Core without the dogfood changes.

## 0.13.223

- Extend the public native artifact installer to official Julia 1.13 with
  LLVM 20.1.8 on Linux x86_64. The installer selects and verifies the matching
  library pair, while retaining the published Julia 1.10 / LLVM 15 bundle.

## 0.13.222

- Public Linux x86_64 consumers on official Julia 1.10 can install the declared
  LLVM 15 native repair build with `deps/dogfood-libenzyme/install.jl`.
  The installer verifies the artifact tree and both library checksums before
  setting preferences, checks that EnzymeCore comes from the same checkout,
  and fails when the declared build or platform has no published artifact.
  See `deps/dogfood-libenzyme/README.md` for the setup and provenance checks.

## 0.13.221

- Let independent Reverse adjoint sums inherit explicit reassociation permission
  from an eligible primal additive reduction, such as a Julia `@simd` sum. This
  enables vectorized coefficient gradients for row-wise residual sums without
  a mode opt-in or global fast math. Enzyme adds `reassoc` only to proven additive
  adjoint updates; the products and divisions it emits retain their configured
  flags. Strict primal reductions, dependent recurrences, aliased writes and
  atomic accumulation stay conservative. `fast_math_flags!()` clears global
  permissions; explicit primal reduction permission is handled independently.
  `Enzyme.has_dogfood_repair(:simd_adjoint_reduction)` reports the repair, and
  `test/simd_adjoint_reduction.jl` covers it.

## 0.13.217

- Add `WithGradient(primal, value_and_gradient)` for explicitly supplied
  derivatives of scalar-valued functions, including opaque native calls.
  Supports Forward and Reverse modes, batching, and reusable gradient buffers.
- Repair constant native function-pointer activity analysis and diagnose
  missing derivatives before handling indirect-call shadows. Avoid an
  out-of-bounds parameter-attribute query when optimizing an indirect call.
  Preserve inactive local buffers and symbol lookup, and report missing reverse
  derivatives outside the augmented primal's exception handlers.

# Enzyme release notes

All notable changes to Enzyme.jl are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

EnzymeCore.jl and EnzymeTestUtils.jl have their own release notes: [EnzymeCore](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeCore/CHANGELOG.md) and [EnzymeTestUtils](https://github.com/EnzymeAD/Enzyme.jl/blob/main/lib/EnzymeTestUtils/CHANGELOG.md).

For releases up to and including v0.13.221, see the [GitHub releases](https://github.com/EnzymeAD/Enzyme.jl/releases).

## Unreleased

### Changed

- On Julia 1.13.6 and later 1.13 releases, a derivative that Julia compiles into an image (a package image, or a program compiled by `juliac`) no longer stores the Julia values it refers to into globals each time it is called: Julia binds them to the code when it compiles it, and the thunk of the derivative no longer holds them. A program compiled with `--trim` is smaller, since its image no longer holds the LLVM IR of its derivatives. A thunk from `autodiff_thunk` that a package creates while it precompiles has to be called there as well: called first by a process that loads the package image, it throws an error that says so.
- Forward mode with runtime activity now uses the native BLAS derivatives from Enzyme_jll, as forward mode without runtime activity already does. Enzyme no longer replaces these calls with the fallback implementations in this mode [#4292].

### Fixed

- Differentiating device code that can throw compiles again with GPU back-ends that report exceptions by throw site, such as CUDA.jl 6.6 and AMDGPU.jl 2.13. It failed with an unsupported call to `gpu_report_exception` [#4154].


## v0.13.224 - 2026-12-16

### Added

- Native derivatives for BLAS `trmv`, `trmm` and `trsm` in forward mode (real and complex) and for `trsm` in reverse mode (real), from Enzyme_jll. Enzyme no longer replaces these calls with the fallback implementation, which gave warnings and failed in forward mode, for example for `BLAS.trmm!`, `Matrix(::Cholesky)`, `UpperTriangular(u) * x` and `c / UpperTriangular(u)` [#4262].

### Changed

- The minimum version of Enzyme_jll is 0.0.317. This adds derivatives for `trsv`, `potrs` and blocked `potrf`, and fixes the "Illegal replace ficticious phi" error on Julia 1.10 and 1.11 [#4257], [#4285].

### Fixed

- Since Enzyme_jll 0.0.315: reverse-mode `getfield` with a field name known only at run time gave "type Nothing has no field" when no field can be active. Enzyme no longer emits the reverse call in this case. Also, the gradient of an active field read from an object that is overwritten later was silently lost [#4266], [#4283].
- An `orIn` assertion failure in type analysis for containers of abstract integer types, for example `Vector{Integer}`. Only primitive `Integer` and `Enum` types now get the integer type, and Enzyme looks at the fields of other subtypes, for example `BigInt` [#4280].
- With a package loaded after Enzyme, for example CUDA, the activity analysis called `eltype` in the world that Enzyme was loaded in. `CuPtr{Nothing}` was then not constant, and `remake_zero!` replaced the device pointer of a `CuArray` [#3806], [#4265].
- Julia 1.14: "Symbols not found: [ llvm.enzyme.lifetime_start ]" when a function calls a non-inlined function that returns a struct with GC roots through an sret [#4267].
- The reverse rule for `ldiv!` with a triangular matrix cached `Y` before the primal call and checked the wrong argument for overwrites, and ignored runtime activity [#4270].
- The forward rule for `ldiv!` with a `Cholesky` factorization ignored runtime activity and used the `uplo` of the shadow instead of the primal [#4268]. It also threw a `MethodError` for the default return activity (`DuplicatedNoNeed`) [#4264].
- A spurious `EnzymeRuntimeActivityError` for `Core.apply_type` through dynamic dispatch, for example from splatting. `Core.TypeofVararg` and `TypeVar` are now inactive [#4247].
- A segmentation fault in the GC for a `Core.SimpleVector` whose allocation is differentiated: Enzyme wrote `nothing` into its length field. On Julia 1.13.4 and later its length was also left uninitialized [#4246].
- `make_zero` of a `Core.SimpleVector` returned a one-element `svec`, which gave an `AssertionError` for splatted `SimpleVector`s, for example in `hasmethod` [#4244], [#4245].


## v0.13.223 - 2026-12-14

### Changed

- The minimum version of Enzyme_jll is 0.0.315.

### Fixed

- A custom rule got a tape of a type with a small type tag, such as `Int` or `Bool`, as an object that `isa` did not recognize, if its `augmented_primal` returns a union of `AugmentedReturn` types. On Julia 1.10 the reverse rule failed with "fatal error in type inference (type bound)"; on later versions a rule that tests `tape isa Int` could return a wrong gradient [#4233].
- Julia 1.12 and later: `autodiff` returned the wrong primal for a function that returns a `Union` of singletons with a `Type{Union{}}` or `typeof(Union{})` member, for example `nothing` where the function returns `Union{}`. Julia returns such a union as a box but holds it inline in a struct [#4234].
- Julia 1.12 and later: a function that returns a `Union` with a `Type{Union{}}` member could give an `UndefRefError` or a crash, because the members after it had the wrong selector index. On Julia 1.14 this also holds for `typeof(Union{})` [#4086].
- Julia 1.13 and later: a `Base.ScopedValues.LazyScopedValue` of a constant type was not treated as constant, as a `ScopedValue` is [#4226].
- Wrong type information for the result of a Julia call that is not returned through an sret, which could give errors when reading or writing an inactive field of a struct that also holds active data [#4225].
- Forward-mode `jacobian` and `gradient` threw a `MethodError` when the function returns a GPU array, for example a `CuArray` or `JLArray` [#4221].
- Chunked forward-mode `gradient` on GPU arrays fell back to scalar indexing, because `Enzyme.onehot(x, start, endl)` was not defined for `AbstractGPUArray` [#4048], [#4220].
- Julia 1.14.0-beta2: wrong reverse-mode gradients and crashes for calls that return a small `Union`, for example `foldr`, `mapfoldl` and `sum` over a `Set`. Since JuliaLang/julia#64927, a null pointer in a split union return tells the caller that the value is not boxed [#4086].
- Julia 1.14: functions and custom rules that return a small `Union` with a member that holds GC pointers, for example `Union{Nothing, Tuple{Float64, Vector{Float64}}}`. Since JuliaLang/julia#55045 Julia returns such a member unboxed, with its pointers in a return-roots argument [#4086].
- A reverse-mode custom rule for a function that returns an isbits `Union`, for example `Union{Nothing, Float64}`, failed to compile if the augmented rule had to return the primal or the shadow [#4086].
- A forward-mode custom rule for a function that returns an isbits `Union` gave an `EnzymeNoShadowError` when `autodiff` was called on that function itself [#4232].
- Julia 1.14: differentiation of `hcat`, `vcat` and `hvcat` of more than 32 numbers when SparseArrays is loaded. An `invoke` with a `Method` target in the runtime iterate path now uses the signature type of the `Method` [#4123].
- Julia 1.14: a segmentation fault or wrong results in loops over array elements, for example `zip` of views. The offset of a `MemoryRef` got the `nuw` flag when it was negative [#4180].
- Julia 1.11 and later: no type for some loads of the elements of a `Memory` at a dynamic index. The type of the memory now gives the element type of its data pointer (`julia.gc_loaded`), and a dynamic index with trailing constant indices selects the right field of the element [#4177].
- A load and a store that replace a `memcpy` into a stack slot could get a larger alignment than the `memcpy` operands give. They now use the alignment of the source and of the destination of the `memcpy` [#4230].
- A `MixedActivityError` in forward mode for a store of a field of a constant tuple, for example a batched insertion of a constant. Enzyme now deduces the value and the type of `jl_get_nth_field_checked` of a constant immutable object [#4227].


## v0.13.222 - 2026-12-13

### Changed

- Julia 1.14: Enzyme throws a `TypeArgumentRuleError` when the custom rule for a call has a `::Const{Type{T}}` argument for a type argument `T`. The annotation of a type argument is `Const{Core.TypeEgal{T}}`, and such a rule did not apply, without a message. In the rule, write `::Const{EnzymeCore.TypeEgal{T}}` for a fixed type `T`, and `::Const{<:Type{T}}` if `T` is a type variable [#4126].
- The minimum version of EnzymeCore is 0.8.29 [#4126].
- The minimum version of Enzyme_jll is 0.0.314 [#3765], [#4144].
- The minimum version of GPUCompiler on the 2.x line is 2.23. GPUCompiler 1.x from 1.23.1 is still supported [#4105].
- The minimum version of LLVM.jl is 10.5.2 [#4077], [#4078].

### Removed

- The internal wrappers `API.SetForMemSet!` and `API.EnzymeRemoveTrivialAtomicIncrements`, whose symbols libEnzyme does not export [#4127].

### Fixed

- Julia 1.14.0-beta2: "Unreachable reached" in almost every differentiated function. `Base.@assume_effects` added its tags to the `generated_only` meta of `active_reg_nothrow`, `primal_return_type` and `rule_backedge_holder`, and Julia then compiled their empty fallback bodies. Julia 1.14 after beta2 has the fix [JuliaLang/julia#65531](https://github.com/JuliaLang/julia/pull/65531) [#4231].
- An LLVM dominance error in reverse mode for `Threads.@threads` when the trailing `Bool` argument of `Base.Threads.threading_run` is computed inside a loop [#4202].
- An `IllegalTypeAnalysisException` under strict aliasing on the error path of `@sync` (`Base.sync_end(::Channel{Any})`). `Base.CompositeException` and its `push!` and `pushfirst!` methods are now inactive [#4198].
- Batched forward and reverse differentiation (`width > 1`, including `Enzyme.gradient(Forward, ...)` and `Enzyme.jacobian`) through `Task` creation / `Threads.@spawn` (`jl_new_task`, `Core._task`, `jl_set_task_threadpoolid`, `Base.enq_work`, `Base.wait`) [#4190].
- Julia 1.14: reverse mode through `Core._task` used the wrong argument of the call as the task closure when deciding what to cache [#4200].
- The errors `schedule: Task not runnable` and a missing `jl_enq_work` in reverse mode, when the task or the call that starts it is constant [#4201].
- A `TypeError` in `ccall` when differentiating a callable object annotated with `BatchMixedDuplicated` [#4197].
- An error `LLVM.DoubleType has no property addrspace` for a reverse-mode custom rule on the constructor of a struct that Julia returns through memory. Examples are a struct with five `Float64` fields, and each struct with a `Float64` field on a 32-bit platform. Enzyme used an argument of the call as the address of the return value [#4183].
- Julia 1.14: a failure to differentiate code that starts a task (`@spawn`, `@async`, `Threads.@threads`). The inliner of Julia adds a `CodeInstance` to the `Core._task` call, which the runtime cannot invoke for a function that Enzyme made [#4118].
- Julia 1.14: an `EnzymeRuntimeActivityError` for `+` and `-` of an active `Array` and a constant `Array`. Julia 1.14 uses `map` for these operations. Enzyme now uses the broadcast implementation, as on Julia 1.13 [#4179].
- Julia 1.14: the error "Attempt to use a freed reference" or a crash if the garbage collector ran between the forward pass and the reverse pass of a custom rule. The tape that the rule returned through a stack slot was not a GC root [#4178].
- Zero derivatives and wrong primals for `inv`, `1/z` and `sqrt` of a `Complex{Float32}`, in forward and reverse mode [#4150].
- A crash during garbage collection on Julia 1.12 and later. The return roots of a thunk call were not initialized [#4069].
- Very long compile times for functions with many basic blocks, for example large KernelAbstractions kernels. SimplifyCFG now runs before each run of the always-inliner [#4050].
- Julia 1.14: custom rules were not used, because inference inlined the function into its caller. The rewrites of broadcast, FunctionWrappers, `unsafe_copyto!`, `within_autodiff` and `invoke` did not run either [#3344].
- Julia 1.14: a `CallingConventionMismatchError` for custom rules [#4080].
- Julia 1.14: the errors `duplicate definition of symbol` and `Symbols not found` from the JIT. Each thunk now has its own JITDylib [#4078].
- Julia 1.14: differentiation of `Memory` allocations (`julia.gc_alloc_memory`) [#4081].
- Julia 1.14: support for the field-aware write barriers [#3765].
- Julia 1.14: a segmentation fault in `Enzyme.Compiler.enzyme_code_llvm` [#4097].
- Julia 1.14: the lookup of the CHOLMOD struct types of SparseArrays [#4075].
- Julia 1.14: differentiation of code that makes a `Task` with the builtin `Core._task` (`jl_f__task`) [#4121].
- Julia 1.14: the rules for the `BigFloat` constructor did not apply, because the annotation of a type argument is `Const{Core.TypeEgal{T}}`. The rules now have `::Const{EnzymeCore.TypeEgal{BigFloat}}` arguments [#4126].
- Julia 1.14: `===` on a type gave `false` in a custom rule, when one type came from the differentiated code and the rule named the other [#4125].
- LLVM 21 and later: the error `Unknown attribute kind: nocapture` [#4076].
- LLVM 21 and later: an assertion failure when Enzyme imports a cached autodiff thunk [#4079].
- Julia 1.12 and later: `UndefVarError: vaEltypes not defined` when Enzyme is loaded without a package image, for example under `--compiled-modules=no` [#4151].
- LLVM 22: the new form of the lifetime intrinsics [#4077].
- `@sync` blocks (for example with `Threads.@spawn` or `@async`) took very long to compile or hung in type analysis. `Base.sync_end(::Channel{Any})` now has custom rules [#4218].
- Julia 1.12 and later: `EnzymeRules.inactive_kwarg` did not stop derivatives from flowing through keyword arguments that hold GC-tracked values next to plain bits, for example `(; vec::Vector{Float64}, flag::Bool)` [#4219].
- Wrong derivatives in forward mode for a constant stored more than 512 bytes into a stack slot, for example a large tuple built by `map`. Integer loads and stores now carry the type of the bytes they access [#4142], [#4144].
- Reverse mode dropped the derivative of the data of an inline `Union` field, for example `Union{Nothing, Float64}`, that is copied with `memcpy` [#4164].
- An `AssertionError: byref == GPUCompiler.BITS_REF || byref == GPUCompiler.MUT_REF` at compile time for a `memcpy` of at most 8 bytes through a `Ptr{T}` with a non-concrete `T`, such as `Ptr{Any}` [#4156].
- Julia 1.11 and later: a `memcpy` of the memory of an `Array` described all of it as a pointer, including the size [#4157].
- An `EnzymeRuntimeActivityError` when a `@noinline` function returns an integer array (for example from `findall` or `sortperm`) next to an active argument [#4113].
- Better type information for boxed `Float64` values and for structs passed by reference, which avoids some type analysis errors [#4210], [#4212].


<!-- Links generated by Changelog.jl -->

[#3344]: https://github.com/EnzymeAD/Enzyme.jl/issues/3344
[#3765]: https://github.com/EnzymeAD/Enzyme.jl/issues/3765
[#3806]: https://github.com/EnzymeAD/Enzyme.jl/issues/3806
[#4048]: https://github.com/EnzymeAD/Enzyme.jl/issues/4048
[#4050]: https://github.com/EnzymeAD/Enzyme.jl/issues/4050
[#4069]: https://github.com/EnzymeAD/Enzyme.jl/issues/4069
[#4075]: https://github.com/EnzymeAD/Enzyme.jl/issues/4075
[#4076]: https://github.com/EnzymeAD/Enzyme.jl/issues/4076
[#4077]: https://github.com/EnzymeAD/Enzyme.jl/issues/4077
[#4078]: https://github.com/EnzymeAD/Enzyme.jl/issues/4078
[#4079]: https://github.com/EnzymeAD/Enzyme.jl/issues/4079
[#4080]: https://github.com/EnzymeAD/Enzyme.jl/issues/4080
[#4081]: https://github.com/EnzymeAD/Enzyme.jl/issues/4081
[#4086]: https://github.com/EnzymeAD/Enzyme.jl/issues/4086
[#4097]: https://github.com/EnzymeAD/Enzyme.jl/issues/4097
[#4105]: https://github.com/EnzymeAD/Enzyme.jl/issues/4105
[#4113]: https://github.com/EnzymeAD/Enzyme.jl/issues/4113
[#4118]: https://github.com/EnzymeAD/Enzyme.jl/issues/4118
[#4121]: https://github.com/EnzymeAD/Enzyme.jl/issues/4121
[#4123]: https://github.com/EnzymeAD/Enzyme.jl/issues/4123
[#4125]: https://github.com/EnzymeAD/Enzyme.jl/issues/4125
[#4126]: https://github.com/EnzymeAD/Enzyme.jl/issues/4126
[#4127]: https://github.com/EnzymeAD/Enzyme.jl/issues/4127
[#4142]: https://github.com/EnzymeAD/Enzyme.jl/issues/4142
[#4144]: https://github.com/EnzymeAD/Enzyme.jl/issues/4144
[#4150]: https://github.com/EnzymeAD/Enzyme.jl/issues/4150
[#4151]: https://github.com/EnzymeAD/Enzyme.jl/issues/4151
[#4154]: https://github.com/EnzymeAD/Enzyme.jl/issues/4154
[#4156]: https://github.com/EnzymeAD/Enzyme.jl/issues/4156
[#4157]: https://github.com/EnzymeAD/Enzyme.jl/issues/4157
[#4164]: https://github.com/EnzymeAD/Enzyme.jl/issues/4164
[#4177]: https://github.com/EnzymeAD/Enzyme.jl/issues/4177
[#4178]: https://github.com/EnzymeAD/Enzyme.jl/issues/4178
[#4179]: https://github.com/EnzymeAD/Enzyme.jl/issues/4179
[#4180]: https://github.com/EnzymeAD/Enzyme.jl/issues/4180
[#4183]: https://github.com/EnzymeAD/Enzyme.jl/issues/4183
[#4190]: https://github.com/EnzymeAD/Enzyme.jl/issues/4190
[#4197]: https://github.com/EnzymeAD/Enzyme.jl/issues/4197
[#4198]: https://github.com/EnzymeAD/Enzyme.jl/issues/4198
[#4200]: https://github.com/EnzymeAD/Enzyme.jl/issues/4200
[#4201]: https://github.com/EnzymeAD/Enzyme.jl/issues/4201
[#4202]: https://github.com/EnzymeAD/Enzyme.jl/issues/4202
[#4210]: https://github.com/EnzymeAD/Enzyme.jl/issues/4210
[#4212]: https://github.com/EnzymeAD/Enzyme.jl/issues/4212
[#4218]: https://github.com/EnzymeAD/Enzyme.jl/issues/4218
[#4219]: https://github.com/EnzymeAD/Enzyme.jl/issues/4219
[#4220]: https://github.com/EnzymeAD/Enzyme.jl/issues/4220
[#4221]: https://github.com/EnzymeAD/Enzyme.jl/issues/4221
[#4225]: https://github.com/EnzymeAD/Enzyme.jl/issues/4225
[#4226]: https://github.com/EnzymeAD/Enzyme.jl/issues/4226
[#4227]: https://github.com/EnzymeAD/Enzyme.jl/issues/4227
[#4230]: https://github.com/EnzymeAD/Enzyme.jl/issues/4230
[#4231]: https://github.com/EnzymeAD/Enzyme.jl/issues/4231
[#4232]: https://github.com/EnzymeAD/Enzyme.jl/issues/4232
[#4233]: https://github.com/EnzymeAD/Enzyme.jl/issues/4233
[#4234]: https://github.com/EnzymeAD/Enzyme.jl/issues/4234
[#4244]: https://github.com/EnzymeAD/Enzyme.jl/issues/4244
[#4245]: https://github.com/EnzymeAD/Enzyme.jl/issues/4245
[#4246]: https://github.com/EnzymeAD/Enzyme.jl/issues/4246
[#4247]: https://github.com/EnzymeAD/Enzyme.jl/issues/4247
[#4257]: https://github.com/EnzymeAD/Enzyme.jl/issues/4257
[#4262]: https://github.com/EnzymeAD/Enzyme.jl/issues/4262
[#4264]: https://github.com/EnzymeAD/Enzyme.jl/issues/4264
[#4265]: https://github.com/EnzymeAD/Enzyme.jl/issues/4265
[#4266]: https://github.com/EnzymeAD/Enzyme.jl/issues/4266
[#4267]: https://github.com/EnzymeAD/Enzyme.jl/issues/4267
[#4268]: https://github.com/EnzymeAD/Enzyme.jl/issues/4268
[#4270]: https://github.com/EnzymeAD/Enzyme.jl/issues/4270
[#4280]: https://github.com/EnzymeAD/Enzyme.jl/issues/4280
[#4283]: https://github.com/EnzymeAD/Enzyme.jl/issues/4283
[#4285]: https://github.com/EnzymeAD/Enzyme.jl/issues/4285
[#4292]: https://github.com/EnzymeAD/Enzyme.jl/issues/4292
