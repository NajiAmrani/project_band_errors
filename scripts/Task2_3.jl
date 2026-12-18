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

function run_task2_3()
	params_2_3 = let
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

		# the E_ref arrays are tailored to the E_cut used
		multiplicators = [1.0, 1.125, 1.25, 1.375, 1.5, 2.0, 2.5, 3.0]
		Eref_array_rough = Ecut_rough .* multiplicators
		Eref_array_converged = Ecut_converged .* multiplicators

		p_accurate = batio3_tetragonal(; data_accurate.p_opt...)

		println("Params we use for this problem: Ecut_converged = $Ecut_converged; p = $(data_accurate.p_opt)")
		# PBE model
		pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
		functionals = PBE()

		model = model_DFT(p_accurate; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)

		actual_eig_errors_Γ = run_or_load(
			compute_actual_eig_errors,
			data_accurate,
			data_conv;
			name="actual_eig_errors",
		)

		(;
			kgrid,
			Ecut_rough,
			Ecut_converged,
			Ecut_reference,
			Eref_array_rough,
			Eref_array_converged,
			p_accurate,
			model,
			actual_eig_errors_Γ,
		)
	end

	function compute_delta_e(; E_ref, scf_res)
		println("computing delta for E_ref = ", E_ref)

		basis_ref = PlaneWaveBasis(params_2_3.model; kgrid=params_2_3.kgrid, Ecut=E_ref)
		refinement_ref = refine_scfres(round_occupation(scf_res), basis_ref)

		ρ_ref = refinement_ref.ρ + refinement_ref.δρ

		# Build the new hamiltonian
		ham_refin = Hamiltonian(basis_ref; ρ=ρ_ref)
		# ψ_ref[1] (we take the gamma point) is of size (n_G, n_bands)
		ψΓ_ref = refinement_ref.ψ[1]
		hamψ_Γ = ham_refin[1] * ψΓ_ref
		# Hamiltonian is Hermitian, so take real part to drop tiny floating-point imaginary noise
		δϵ = [real(dot(ψΓ_ref[:, n], hamψ_Γ[:, n])) - scf_res.eigenvalues[1][n] for n in axes(ψΓ_ref, 2)]

		return δϵ
	end

	results_2_3 = let
		# Rough solution
		println("calculating solution for rough")
		basis_rough = PlaneWaveBasis(params_2_3.model; kgrid=params_2_3.kgrid, Ecut=params_2_3.Ecut_rough)
		scfres_rough = self_consistent_field(basis_rough; tol=1e-8)

		# Converged solution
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
				params = (; E_ref,)
			)
			push!(errors_rough, δϵ)
		end

		errors_converged = Vector{Float64}[]
		for E_ref in params_2_3.Eref_array_converged
			δϵ = run_or_load(
				compute_delta_e;
				E_ref = E_ref,
				scf_res = scfres_converged,
				name = "task2_3_delta_e_converged",
				params = (; E_ref,)
			)
			push!(errors_converged, δϵ)
		end

		# Matrices of size (n_bands, n_Eref)
		rough = reduce(hcat, errors_rough)
		converged = reduce(hcat, errors_converged)
		(; rough, converged)
	end

	return (; results_2_3, params_2_3)
end



function plot_1a(; results_2_3, params_2_3)
    mkpath("plots")
    act_err_1 = params_2_3.actual_eig_errors_Γ[1]

    # --- 1. ROUGH Ecut ---
    idx_rough = findall(>(params_2_3.Ecut_rough), params_2_3.Eref_array_rough)
    Erefs_rough = params_2_3.Eref_array_rough[idx_rough]
    err_rough = abs.(permutedims(results_2_3.rough[:, idx_rough]))  # (n_Eref, n_bands)
    n_bands_rough = size(err_rough, 2)

    # Plot 1a: All eigenvalues, without actual error
    p_rough_all = plot(
        Erefs_rough,
        err_rough;
        yscale = :log10,
        marker = :circle,
        alpha = 0.7,
        xlabel = "E_ref (Ha)",
        ylabel = "|δε_nΓ| (Ha)",
        title = "All Γ eigenvalue errors from δρ (rough Ecut = $(params_2_3.Ecut_rough))",
        label = permutedims(["Band $n" for n in 1:n_bands_rough]),
        legend = :outertopright
    )
    savefig(p_rough_all, "plots/task2_3_rough_all_eigs.png")
	p_rough_all
end

function plot_1b(; results_2_3, params_2_3)
	mkpath("plots")
    act_err_1 = params_2_3.actual_eig_errors_Γ[1]

	idx_rough = findall(>(params_2_3.Ecut_rough), params_2_3.Eref_array_rough)
    Erefs_rough = params_2_3.Eref_array_rough[idx_rough]
    err_rough = abs.(permutedims(results_2_3.rough[:, idx_rough]))  # (n_Eref, n_bands)
    n_bands_rough = size(err_rough, 2)

    # Plot 1b: First eigenvalue vs actual error
    p_rough_eig1 = plot(
        Erefs_rough,
        err_rough[:, 1];
        yscale = :log10,
        marker = :circle,
        linewidth = 2,
        color = :steelblue,
        xlabel = "E_ref (Ha)",
        ylabel = "Eigenvalue error (Ha)",
        title = "Band 1 Γ error vs actual error (rough Ecut = $(params_2_3.Ecut_rough))",
        label = "Estimated |δε_1Γ| (from δρ)",
        legend = :bottomright
    )
    hline!(
        p_rough_eig1,
        [act_err_1];
        linestyle = :dash,
        linewidth = 2,
        color = :firebrick,
        label = "Actual error (band 1)"
    )
    savefig(p_rough_eig1, "plots/task2_3_rough_eig1_vs_actual.png")
	p_rough_eig1
end

function plot_2a(; results_2_3, params_2_3)
	mkpath("plots")

    # --- 2. CONVERGED Ecut ---
    idx_conv = findall(>(params_2_3.Ecut_converged), params_2_3.Eref_array_converged)
    Erefs_conv = params_2_3.Eref_array_converged[idx_conv]
    err_conv = abs.(permutedims(results_2_3.converged[:, idx_conv]))  # (n_Eref, n_bands)
    n_bands_conv = size(err_conv, 2)

    # Plot 2a: All eigenvalues, without actual error
    p_conv_all = plot(
        Erefs_conv,
        err_conv;
        yscale = :log10,
        marker = :square,
        alpha = 0.7,
        xlabel = "E_ref (Ha)",
        ylabel = "|δε_nΓ| (Ha)",
        title = "All Γ eigenvalue errors from δρ (converged Ecut = $(params_2_3.Ecut_converged))",
        label = permutedims(["Band $n" for n in 1:n_bands_conv]),
        legend = :outertopright
    )
    savefig(p_conv_all, "plots/task2_3_converged_all_eigs.png")
	p_conv_all
end


function plot_2b(; results_2_3, params_2_3)
	mkpath("plots")
    act_err_1 = params_2_3.actual_eig_errors_Γ[1]

	idx_conv = findall(>(params_2_3.Ecut_converged), params_2_3.Eref_array_converged)
    Erefs_conv = params_2_3.Eref_array_converged[idx_conv]
    err_conv = abs.(permutedims(results_2_3.converged[:, idx_conv]))  # (n_Eref, n_bands)
    n_bands_conv = size(err_conv, 2)

    # Plot 2b: First eigenvalue vs actual error
    p_conv_eig1 = plot(
        Erefs_conv,
        err_conv[:, 1];
        yscale = :log10,
        marker = :square,
        linewidth = 2,
        color = :steelblue,
        xlabel = "E_ref (Ha)",
        ylabel = "Eigenvalue error (Ha)",
        title = "Band 1 Γ error vs actual error (converged Ecut = $(params_2_3.Ecut_converged))",
        label = "Estimated |δε_1Γ| (from δρ)",
        legend = :bottomright
    )
    hline!(
        p_conv_eig1,
        [act_err_1];
        linestyle = :dash,
        linewidth = 2,
        color = :firebrick,
        label = "Actual error (band 1)"
    )
    savefig(p_conv_eig1, "plots/task2_3_converged_eig1_vs_actual.png")
	p_conv_eig1
end