#scripts/shared_vars.jl

include("intro_funcs.jl")
include("heavy_func.jl")

function get_intro_vars()
	intro_p_experiment = let
		a_exp = 3.99048u"Å"
		c_exp = 4.02303u"Å"

		ComponentVector(
			a        = austrip(a_exp),  # We use atomic units in this notebook
			c_over_a = c_exp / a_exp,
			z_Ti     =  0.522,
			z_O1     =  0.979,
			z_O2     =  0.488,
		)
	end

	intro_params = (; Ecut=10, kgrid=MonkhorstPack(2, 2, 2), pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"), functionals = PBE())

	intro_mingeo = run_or_load(
		relax_batio3_a, 
		p_experiment; 
		Ecut = intro_params.Ecut, 
		kgrid = intro_params.kgrid, 
		pseudopotentials = intro_params.pseudopotentials, 
		functionals = intro_params.functionals,
		name="intro_mingeo"
	)

	intro_relaxed = batio3_tetragonal(; intro_mingeo.p...)

	return (; intro_p_experiment, intro_params, intro_mingeo, intro_relaxed) 
end
