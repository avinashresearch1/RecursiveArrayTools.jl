using RecursiveArrayTools, Test, ArrayInterface

@testset "NamedArrayPartition tests" begin
    x = NamedArrayPartition(a = ones(10), b = rand(20))
    @test typeof(@. sin(x * x^2 / x - 1)) <: NamedArrayPartition
    @test typeof(x .^ 2) <: NamedArrayPartition
    @test typeof(similar(x)) <: NamedArrayPartition
    @test typeof(similar(x, Int)) <: NamedArrayPartition
    @test x.a ≈ ones(10)
    @test typeof(x .+ x[1:end]) <: Vector # test broadcast precedence 
    @test all(x .== x[1:end])
    @test ArrayInterface.zeromatrix(x) isa Matrix
    @test size(ArrayInterface.zeromatrix(x)) == (30,30)
    y = copy(x)
    @test zero(x, (10, 20)) == zero(x) # test that ignoring dims works
    @test typeof(zero(x)) <: NamedArrayPartition
    @test (y .*= 2).a[1] ≈ 2 # test in-place bcast
    

    @test length(Array(x)) == 30
    @test typeof(Array(x)) <: Array
    @test propertynames(x) == (:a, :b)

    x = NamedArrayPartition(a = ones(1), b = 2 * ones(1))
    @test Base.summary(x) == string(typeof(x), " with arrays:")
    io = IOBuffer()
    Base.show(io, MIME"text/plain"(), x)
    @test String(take!(io)) == "(a = [1.0], b = [2.0])"

    using StructArrays
    using StaticArrays: SVector
    x = NamedArrayPartition(a = StructArray{SVector{2, Float64}}((ones(5), 2 * ones(5))),
        b = StructArray{SVector{2, Float64}}((3 * ones(2, 2), 4 * ones(2, 2))))
    @test typeof(x.a) <: StructVector{<:SVector{2}}
    @test typeof(x.b) <: StructArray{<:SVector{2}, 2}
    @test typeof((x -> x[1]).(x)) <: NamedArrayPartition
    @test typeof(map(x -> x[1], x)) <: NamedArrayPartition
end

@testset "NamedArrayPartition broadcast across parameter types" begin
    x = NamedArrayPartition(a = [1], b = [2, 3, 4])
    y = NamedArrayPartition(b = [10.0, 20.0, 30.0], a = [40.0])

    result = @. x + 2 * y
    @test result isa NamedArrayPartition
    if result isa NamedArrayPartition
        @test propertynames(result) == (:a, :b)
        @test result.a == [21.0, 41.0, 61.0]
        @test result.b == [82.0, 83.0, 84.0]
    end

    @test_throws DimensionMismatch broadcast!(+, copy(x), x, y)

    a = [10, 20]
    b = [30, 40, 50, 60]
    views = NamedArrayPartition(b = view(a, 1:1), a = view(b, 2:4))
    result = x .+ views
    @test result isa NamedArrayPartition
    if result isa NamedArrayPartition
        @test propertynames(result) == (:a, :b)
        @test result.a == [11]
        @test result.b == [42, 53, 64]
    end

    dest = copy(x)
    @test broadcast!(+, dest, x, views) === dest
    @test dest.a == [11]
    @test dest.b == [42, 53, 64]
end
