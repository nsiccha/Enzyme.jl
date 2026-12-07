using Enzyme, Test
import Base.Cartesian: @nexprs

# A model holds a tuple of immutable records; a kernel that is not inlined
# reads one record. Julia passes each record by reference, as a pointer into
# the model, so the kernel's argument at call k is the model's address plus k
# records. What type analysis knows past that address is the rest of the
# tuple, different at every call. Enzyme.jl declares that the kernel reaches
# only its record (`enzyme_pointee_size`) and libEnzyme drops the rest, so all
# calls share a derivative of the kernel instead of getting one each. The model is
# 640 bytes, past the 500 bytes up to which libEnzyme infers layouts itself.
# A record mixes a Float64 and an Int64: a tuple of Float64 alone has the
# single type tree "every offset is a double", the same at every call.

struct PointeeCell
    a::Float64
    n::Int64
end

struct PointeeModel
    cells::NTuple{40, PointeeCell}
end

@noinline pointee_cell_term(c::PointeeCell, x::Vector{Float64}) = c.a * x[1] + c.n * x[2]^2

function pointee_model_sum(m::PointeeModel, x::Vector{Float64})
    s = 0.0
    @nexprs 40 i -> (s += pointee_cell_term(m.cells[i], x))
    return s
end

const POINTEE_MODEL = PointeeModel(ntuple(i -> PointeeCell(i / 7, i), Val(40)))

pointee_ir() = sprint() do io
    Enzyme.Compiler.enzyme_code_llvm(
        io, pointee_model_sum, Active, Tuple{Const{PointeeModel}, Duplicated{Vector{Float64}}};
        dump_module = true, second_stage = false, debuginfo = :none
    )
end

@testset "One derivative of a kernel called on each record of a large tuple" begin
    x = [0.3, -1.2]
    dx = zero(x)
    autodiff(Reverse, pointee_model_sum, Active, Const(POINTEE_MODEL), Duplicated(x, dx))
    cells = POINTEE_MODEL.cells
    @test dx ≈ [sum(c -> c.a, cells), 2 * x[2] * sum(c -> c.n, cells)] rtol = 1.0e-12

    ir = pointee_ir()
    # The kernel's parameter declares its record's size.
    @test occursin(r"\"enzyme_pointee_size\"=\"16\"", ir)
    kernels = count(r"(?m)^define [^@\n]*@diffe[^ (\n]*pointee_cell_term", ir)
    @test kernels >= 1
    if isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:callee_pointee_size)
        # One derivative per call site would be 40. The last call, which no
        # later call can overwrite the arguments of, may get its own: Enzyme
        # keys a derivative on that as well.
        @test kernels <= 2
    end
end
