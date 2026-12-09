using Test
using Random
using LinearAlgebra
using SparseArrays
using DifferentialGamesBase

@testset "DifferentialGamesBase" begin
    include("test_phase0.jl")
    include("test_phase1.jl")
    include("test_phase2.jl")
    include("test_phase3.jl")
    include("test_phase4.jl")
    include("test_phase5.jl")
    include("test_phase6_stochastic.jl")
    include("test_stochastic_pr1.jl")
    include("test_stochastic_pr4.jl")
    include("game_building_tests.jl")
    include("inverse_game_building_tests.jl")
    include("ltv_tests.jl")
    include("test_pomdps_ext.jl")
end