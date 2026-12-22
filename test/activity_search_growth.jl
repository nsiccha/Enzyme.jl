using Enzyme, Test

# Activity analysis searches a function's memory accesses for each pointer it
# cannot decide otherwise, and repeats a search once what decided it is shown
# inactive. A pointer loaded from memory was waited for as an instruction, which
# never carries a derivative, so the search was due again after every new fact.
# On a kernel that keeps records of arrays in local slots, the searches grew with
# the square of its size (`activity_search_causes`): 40 of the blocks below took
# 777,000 searches and 37 s to differentiate, and take 1,300 and 7 s now.

mutable struct SearchedBlock
    data::Vector{Float64}
    work::Vector{Float64}
end
@noinline searched_scratch(n) = zeros(n)

# `sum(x[i] * c[i][1] * c[i][2])`, each term through a record read back from a slot.
function define_searched_kernel(N)
    body = Expr(:block)
    for i in 1:N
        push!(
            body.args, quote
                slot = Ref{SearchedBlock}()
                slot[] = SearchedBlock(c[$i], work[$i])
                block = slot[]
                scratch = searched_scratch(2)
                scratch[1] = block.data[1]
                block.work[1] = x[$i] * scratch[1]
                result = Ref{Vector{Float64}}(block.work)
                keep[$i] = slot
                acc += result[][1] * block.data[2]
            end
        )
    end
    return @eval function $(Symbol(:searched_kernel_, N))(x, c, work)
        acc = 0.0
        keep = Vector{Base.RefValue{SearchedBlock}}(undef, $N)
        @inbounds $body
        return acc
    end
end

# The gradient in `x`, how many searches of memory its compilation ran, and how
# many of those were repeated because the instruction that loads a pointer is inactive.
function searched_gradient(N)
    kernel = define_searched_kernel(N)
    x = collect(1.0:N)
    dx = zero(x)
    c = [[0.5i, 2.0] for i in 1:N]
    work = [zeros(2) for _ in 1:N]
    dwork = [zeros(2) for _ in 1:N]
    path, io = mktemp()
    try
        Enzyme.API.printactivity!(true)
        redirect_stderr(io) do
            Base.invokelatest(
                autodiff, set_runtime_activity(Reverse), Const(kernel), Active,
                Duplicated(x, dx), Const(c), Duplicated(work, dwork)
            )
        end
        flush(io)
        searches = repeats = 0
        for line in eachline(path)
            searches += startswith(line, " < MEMSEARCH")
            repeats += occursin(r"re-evaluating activity of val .* due to inst .* = load (ptr|[^,]*\*)", line)
        end
        return dx, searches, repeats
    finally
        Enzyme.API.printactivity!(false)
        close(io)
        rm(path; force = true)
    end
end

@testset "Memory searches in a kernel of local records" begin
    dx2, searches2, repeats2 = searched_gradient(2)
    dx4, searches4, repeats4 = searched_gradient(4)
    @test dx2 == 1.0:2
    @test dx4 == 1.0:4
    @test searches2 > 0
    @test repeats2 == 0
    @test repeats4 == 0
    @test searches4 < 3 * searches2
end
