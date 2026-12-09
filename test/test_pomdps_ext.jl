# Exercises the POMDPs.jl package extension (ext/DifferentialGamesBasePOMDPsExt.jl)
# against whichever POMDPs version the resolver picks (compat allows 0.9 and 1.x).
using POMDPs

# A 1-D random walk with vector states/actions so no embeddings are needed.
struct _WalkMDP <: POMDPs.MDP{Vector{Float64}, Vector{Float64}} end
POMDPs.initialstate(::_WalkMDP) = [[0.0]]
POMDPs.actions(::_WalkMDP) = [[-1.0], [1.0]]
POMDPs.discount(::_WalkMDP) = 0.9
POMDPs.transition(::_WalkMDP, s, a) = [s .+ a]
POMDPs.reward(::_WalkMDP, s, a) = -abs(s[1])

@testset "POMDPs extension" begin
    ext = Base.get_extension(DifferentialGamesBase, :DifferentialGamesBasePOMDPsExt)
    @test ext !== nothing

    game = from_mdp(_WalkMDP(); horizon = 5)
    @test game isa StochasticGameProblem
    @test total_state_dim(game.stochastic_dynamics) == 1
    @test game.stochastic_dynamics.control_dim == 1
    # The kernel calls back into POMDPs.transition.
    @test game.stochastic_dynamics.kernel([2.0], [1.0], nothing, 0.0) == [[3.0]]

    @test_throws ErrorException from_pomdp(nothing; updater = nothing,
        initial_belief = nothing, horizon = 3)
end
