using Enzyme, Test

function preserve_return(x, w, k)
    GC.@preserve w begin
        p = pointer(w)
        s = unsafe_load(p) * x
        k > 1 && return s * x
        s += unsafe_load(p, 2) * x
    end
    return s
end

@noinline preserve_fail(k) = k > 1 ? error("early exit") : nothing

function preserve_catch(x, w, k)
    s = 0.0
    GC.@preserve w begin
        p = pointer(w)
        try
            preserve_fail(k)
            s += unsafe_load(p) * x
        catch
            return x * x
        end
        s += unsafe_load(p, 2) * x
    end
    return s
end

function preserve_guard(x, a)
    GC.@preserve a begin
        a[1] > 0 || return 0.0
        y = unsafe_load(pointer(a)) * x[1]
    end
    return y * x[2]
end

@testset "A return can bypass the only GC preserve end" begin
    for f in (preserve_return, preserve_catch), k in (1, 5)
        dw = zeros(2)
        dx = autodiff(Reverse, f, Active, Active(0.7), Duplicated([1.7, 0.4], dw), Const(k))[1][1]
        if k == 1
            @test dx ≈ 2.1
            @test dw ≈ [0.7, 0.7]
        elseif f === preserve_return
            @test dx ≈ 2 * 1.7 * 0.7
            @test dw ≈ [0.7^2, 0.0]
        else
            @test dx ≈ 1.4
            @test dw == zeros(2)
        end
    end
    @test Enzyme.gradient(Reverse, preserve_guard, [0.5, -1.0], Const([3.0, 1.0]))[1] == [-3.0, 1.5]
    @test Enzyme.gradient(Reverse, preserve_guard, [0.5, -1.0], Const([-3.0, 1.0]))[1] == zeros(2)
end
