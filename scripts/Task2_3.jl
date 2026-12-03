# script for task 2.3
include("intro_vars.jl")

"""
Round the occupations of an `scfres` to exactly 0 or 2 (the filled occupation).
Throws an error if the occupations deviate from these values by more than `tol`,
which indicates that the temperature is too large compared to the band gap.
"""
function round_occupation(scfres; tol=1e-10)
    f = DFTK.filled_occupation(scfres.basis.model)
    occupation = [f .* (occk .> f/2) for occk in scfres.occupation]
    deviation  = maximum(maximum(abs, o - r) for (o, r) in zip(scfres.occupation, occupation))
    deviation < tol || error("Occupations deviate by $deviation from 0 or $f. " *
                             "The temperature is too large for this band gap.")
    merge(scfres, (; occupation))
end;


params_2_3 = let

	kgrid = MonkhorstPack(2, 2, 2)
	
	Ecut_rough = 30
	Ecut_converged = 30 		# to be changed
	
	# used as a reference to get the actual error
	Ecut_reference = round(1.25 * Ecut_converged)	
		
	# the E_ref arrays are toylored to the E_cut used
	multiplicators = [1.0, 1.125, 1.25, 1.375, 1.5, 2.0, 2.5, 3.0]
	Eref_array_rough = Ecut_rough .* multiplicators
	Eref_array_converged = Ecut_converged .* multiplicators

	# we assume p to be perfect (should we use the same for all Ecuts?)
	# this needs to be replaced by the p found after geom minimization
	# for the converged paramters.
	p = intro_relaxed 	

	# PBE model
	pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
	functionals = PBE()
	
	model  = model_DFT(p; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)

	(; kgrid, Ecut_rough, Ecut_converged, Ecut_reference, Eref_array_rough, Eref_array_converged, model)
	
end

function compute_delta_e(; E_ref, scf_res)
	println("computing delta for E_ref = ", E_ref)

    basis_ref=PlaneWaveBasis(params_2_3.model; kgrid=params_2_3.kgrid, Ecut=E_ref)
    refinement_rough = refine_scfres(round_occupation(scf_res), basis_ref)

    ρ_ref = refinement_rough.ρ + refinement_rough.δρ
    
    # Build the new hamiltonian
    ham_refin = Hamiltonian(basis_ref; ρ=ρ_ref)
    # ψ_ref[1] (we take the gamma point) is of zise (n_G, n_bands), where n_G is the plane wave basis, n_bands the number of bands (depend of number of electrons we want to solve for)
    ψΓ_ref = refinement_rough.ψ[1]
    hamψ_Γ = ham_refin[1] * ψΓ_ref
    # we take the real part, hamiltonian is hermetian but because of floating-point artithmetic there can be a very small imaginary part, which we can just remove
    δϵ = [real(dot(ψΓ_ref[:, n], hamψ_Γ[:, n])) - scf_res.eigenvalues[1][n] for n in axes(ψΓ_ref, 2)] 
		
    return δϵ
end

result_2_3 = let

	# rough solution
	println("calculating solution for rough")
	basis_rough = PlaneWaveBasis(params_2_3.model; kgrid=params_2_3.kgrid, Ecut=params_2_3.Ecut_rough)
	scfres_rough = self_consistent_field(basis_rough; tol=1e-8)

	# converged solution
	println("calculating solution for converged")
	basis_converged = PlaneWaveBasis(params_2_3.model; kgrid=params_2_3.kgrid, Ecut=params_2_3.Ecut_converged)
	scfres_converged = self_consistent_field(basis_converged; tol=1e-8)

	errors_rough = Vector{Float64}[]

	for E_ref in params_2_3.Eref_array_rough
	    δϵ = run_or_load(
            compute_delta_e; 
            E_ref = E_ref,
            scf_res = scfres_rough,
            name = "task2_3_delta_e_rough",
            params=(;E_ref,)
            )
        # for the moment we only look at the first eigenvalue (of the gamma point)
	    push!(errors_rough, δϵ)
	end
	
	# Matrix of size (n_bands, n_Eref)
    reduce(hcat, errors_rough)
end

let
    n_occ = params_2_3.model.n_electrons ÷ 2
    err_mat = abs.(permutedims(result_2_3))

	p1 = plot( 
	    params_2_3.Eref_array_rough,
	    err_mat[:, 1:n_occ];
	    #yscale = :log10,
	    marker = :circle,
        color = :steelblue,
	    label = ["Occupied (n = 1..$n_occ)" fill("", 1, n_occ - 1)...],
        xlabel = "E_ref (Ha)",
        ylabel = "|δε_nΓ| (Ha)",
        alpha = 0.7,
        title = "Γ-point eigenvalue error from δρ (Ecut = $(params_2_3.Ecut_rough))"
	)

    mkpath("plots")
	savefig(p1, "plots/task2_3_error_plot.png")  # or .pdf / .svg	
end