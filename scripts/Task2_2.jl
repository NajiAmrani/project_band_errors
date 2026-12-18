include("intro_vars.jl")

function norm_l2(basis, ρ)
	@assert size(ρ)[1:3] == basis.fft_size
	integral = sum(ρ) do ρ_m
		abs(ρ_m)^2 * basis.dvol
	end
	sqrt(integral)
end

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


function run_task2_2()
	params2_2 = let
		
		# Request the data from the "converged" results from task 1
		data_conv = open("full_geom_grid_results/PBE_E60_k5.jls", "r") do io
			deserialize(io)
		end

		# Request the data from the reference configuration from task 1
		data_accurate = open("full_geom_grid_results/PBE_E60_k6.jls", "r") do io
			deserialize(io)
		end

		kgrid = MonkhorstPack(2, 2, 2)

		Ecut_rough = 30
		Ecut_converged = data_conv.Ecut  # 60
		
		# used as a reference to get the actual error
		Ecut_reference = round(1.25 * Ecut_converged)	
			
		# the E_ref arrays are toylored to the E_cut used
		multiplicators = [1.125, 1.25, 1.375, 1.5, 2.0, 2.5, 3.0]
		Eref_array_rough = Ecut_rough .* multiplicators
		Eref_array_converged = Ecut_converged .* multiplicators


		p_accurate = batio3_tetragonal(; data_accurate.p_opt...)	

		println("Params we use for this problem: Ecut_converged = $Ecut_converged; p = $(data_accurate.p_opt)")
		# PBE model
		pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
		functionals = PBE()
		
		model  = model_DFT(p_accurate; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)

		(; kgrid, Ecut_rough, Ecut_converged, Ecut_reference, Eref_array_rough, Eref_array_converged, model)
	end


	function compute_reference_solution(basis)
		scfres_reference =  self_consistent_field(basis; tol=1e-8)
		return scfres_reference.ρ
	end

	function compute_norm_delta_rho(; E_ref, scf_res)
		println("computing delta for E_ref = ", E_ref)
		basis_ref = PlaneWaveBasis(params2_2.model; kgrid=params2_2.kgrid, Ecut=E_ref)
		refinement_rough = refine_scfres(round_occupation(scf_res), basis_ref)
		return norm_l2(basis_ref, refinement_rough.δρ)
	end


	function compute_results_2_2()
		#compute reference density for actual error calculation
		basis_reference = PlaneWaveBasis(params2_2.model; kgrid=params2_2.kgrid, Ecut=params2_2.Ecut_reference)
		ρ_reference = run_or_load(
			compute_reference_solution, 
			basis_reference;
			name="task2_2_ref_for_actual_density_error"
		)

		# rough solution
		println("calculating solution for rough")
		basis_rough = PlaneWaveBasis(params2_2.model; kgrid=params2_2.kgrid, Ecut=params2_2.Ecut_rough)
		scfres_rough = self_consistent_field(basis_rough; tol=1e-8)

		# converged solution
		println("calculating solution for converged")
		basis_converged = PlaneWaveBasis(params2_2.model; kgrid=params2_2.kgrid, Ecut=params2_2.Ecut_converged)
		scfres_converged = self_consistent_field(basis_converged; tol=1e-8)


		#computing the actual errors by calculating the difference with the reference solution
		# actual rough error
		println("calculating actual rough error")
		ρ_rough_in_reference_basis = DFTK.transfer_density(scfres_rough.ρ, basis_rough, basis_reference)
		act_err_rough = norm_l2(basis_reference, ρ_rough_in_reference_basis - ρ_reference)
		#actual converged error
		println("calculating actual converged error")
		ρ_converged_in_reference_basis = DFTK.transfer_density(scfres_converged.ρ, basis_converged, basis_reference)
		act_err_converged = norm_l2(basis_reference, ρ_converged_in_reference_basis - ρ_reference)
		
		est_err_rough=Float64[]
		est_err_converged=Float64[]

		for E_ref in params2_2.Eref_array_rough
			norm_delta = run_or_load(
				compute_norm_delta_rho;
				E_ref = E_ref,
				scf_res = scfres_rough,
				name = "task2_2_compute_delta_rho_rough",
				params = (;E_ref,)
			)
			
			push!(est_err_rough, norm_delta)
		end

		for E_ref in params2_2.Eref_array_converged
			norm_delta = run_or_load(
				compute_norm_delta_rho;
				E_ref = E_ref,
				scf_res = scfres_converged,
				name = "task2_2_compute_delta_rho_converged",
				params = (;E_ref,)
			)
			
			push!(est_err_converged, norm_delta)
		end

		(;est_err_rough, est_err_converged, act_err_rough, act_err_converged)
	end


	results2_2 = compute_results_2_2()

	return (; results2_2, params2_2)
end


# ****** plotting *******
function plot_task2_2(; results2_2, params2_2)
	mkpath("plots")

	# 1. Estimated density error vs E_ref for rough Ecut + exact error lines
	p1 = plot(
		params2_2.Eref_array_rough,
		results2_2.est_err_rough;
		#yscale = :log10,
		marker = :circle,
		linewidth = 2,
		xlabel = "E_ref (Ha)",
		ylabel = "Density error (L2 norm)",
		label = "Estimated error (rough Ecut = $(params2_2.Ecut_rough))",
		title = "Density error vs E_ref (rough Ecut = $(params2_2.Ecut_rough))",
		legend = :bottomright
	)
	hline!(p1, [results2_2.act_err_rough]; label = "Actual error (rough)", linestyle = :dash, linewidth = 2)
	#hline!(p1, [results2_2.act_err_converged]; label = "Actual error (converged)", linestyle = :dot, linewidth = 2)
	savefig(p1, "plots/task2_2_error_plot_rough.png")

	# 2. Estimated density error vs E_ref for converged Ecut + exact error lines
	p2 = plot(
		params2_2.Eref_array_converged,
		results2_2.est_err_converged;
		#yscale = :log10,
		marker = :square,
		linewidth = 2,
		xlabel = "E_ref (Ha)",
		ylabel = "Density error (L2 norm)",
		label = "Estimated error (converged Ecut = $(params2_2.Ecut_converged))",
		title = "Density error vs E_ref (converged Ecut = $(params2_2.Ecut_converged))",
		legend = :bottomright
	)
	#hline!(p2, [results2_2.act_err_rough]; label = "Actual error (rough)", linestyle = :dash, linewidth = 2)
	hline!(p2, [results2_2.act_err_converged]; label = "Actual error (converged)", linestyle = :dot, linewidth = 2)
	savefig(p2, "plots/task2_2_error_plot_converged.png")

	plot(p1, p2; layout = (1, 2), size = (1100, 450))
end

	



