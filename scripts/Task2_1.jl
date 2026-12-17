include("intro_funcs.jl")
include("intro_vars.jl")



params2_1 = let
    # Request the data from the "converged" results from task 1
    data_conv = open("full_geom_grid_results/PBE_E60_k5.jls", "r") do io
        deserialize(io)
    end

    # Request the data from the reference configuration from task 1
    data_accurate = open("full_geom_grid_results/PBE_E60_k6.jls", "r") do io
        deserialize(io)
    end

    Ecut_rough = 30
    Ecut_converged = data_conv.Ecut  # 60

    kgrid = MonkhorstPack(2, 2, 2)

    # PBE model
    pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
    functionals = PBE()

    # E_ref arrays tailored to the E_cut used
    multiplicators = [1.125, 1.25, 1.375, 1.5, 2.0, 2.5, 3.0]
    Eref_array_rough = Ecut_rough .* multiplicators
    Eref_array_converged = Ecut_converged .* multiplicators

    p_accurate = batio3_tetragonal(; data_accurate.p_opt...)

    println("Params we use for this problem: Ecut_converged = $Ecut_converged; p = $(data_accurate.p_opt)")

    model = model_DFT(
        p_accurate;
        functionals,
        pseudopotentials,
        smearing=Smearing.Gaussian(),
        temperature=1e-3,
    )

    actual_eig_errors_Γ = run_or_load(
        compute_actual_eig_errors,
        data_accurate,
        data_conv;
        name="task2_1_actual_eig_errors",
    )

    (;
        kgrid,
        Ecut_rough,
        Ecut_converged,
        Eref_array_rough,
        Eref_array_converged,
        model,
        actual_eig_errors_Γ,
    )
end


results2_1 = let
    # Helper to compute residuals and Kato-Temple / Bauer-Fike eigenvalue error estimates
    # at the Gamma point across all Eref values for a given Ecut and Eref_array.
    function eval_at_ecut(label, Ecut_val, Eref_array)
        println("calculating solution for $label (Ecut = $Ecut_val)")
        basis = PlaneWaveBasis(params2_1.model; kgrid=params2_1.kgrid, Ecut=Ecut_val)
        scfres = self_consistent_field(basis)

        residual_cols = Vector{Float64}[]
        estimate_cols = Vector{Float64}[]

        for Eref in Eref_array
            basis_ref = PlaneWaveBasis(params2_1.model; kgrid=params2_1.kgrid, Ecut=Eref)
            ψ_ref = DFTK.transfer_blochwave(scfres.ψ, basis, basis_ref)
            ρ_ref = DFTK.transfer_density(scfres.ρ, basis, basis_ref)

            hamr = Hamiltonian(basis_ref; ρ=ρ_ref)
            hamψ_Γ = hamr[1] * ψ_ref[1]     # Gamma point (k-point index 1)

            band_residual = Float64[]
            estimate_in_band = Float64[]

            n_bands = size(ψ_ref[1], 2)
            for band_idx in 1:n_bands
                λ_cut = scfres.eigenvalues[1][band_idx]
                residual = hamψ_Γ[:, band_idx] - λ_cut * ψ_ref[1][:, band_idx]
                res_norm = norm(residual)
                push!(band_residual, res_norm)

                if band_idx == 1
                    λ_cut_next = scfres.eigenvalues[1][band_idx+1]
                    residual_next = hamψ_Γ[:, band_idx+1] - λ_cut_next * ψ_ref[1][:, band_idx+1]
                    gap = abs( abs(λ_cut - λ_cut_next) - norm(residual_next) ) 
                elseif band_idx == n_bands
                    λ_cut_prev = scfres.eigenvalues[1][band_idx-1]
                    residual_prev = hamψ_Γ[:, band_idx-1] - λ_cut_prev * ψ_ref[1][:, band_idx-1]
                    gap = abs( abs(λ_cut - λ_cut_prev) - norm(residual_prev) )
                else
                    λ_cut_next = scfres.eigenvalues[1][band_idx+1]
                    λ_cut_prev = scfres.eigenvalues[1][band_idx-1]
                    residual_next = hamψ_Γ[:, band_idx+1] - λ_cut_next * ψ_ref[1][:, band_idx+1]
                    residual_prev = hamψ_Γ[:, band_idx-1] - λ_cut_prev * ψ_ref[1][:, band_idx-1]
                    gap = min(
                        abs( abs(λ_cut - λ_cut_next) - norm(residual_next) ),
                        abs( abs(λ_cut - λ_cut_prev) - norm(residual_prev) )
                    )
                end

                # Guard against non-positive gaps (see earlier note on gap <= 0)
                eigen_error = gap > 0 ? (res_norm^2) / gap : NaN
                push!(estimate_in_band, eigen_error)
            end

            push!(residual_cols, band_residual)
            push!(estimate_cols, estimate_in_band)
        end

        return reduce(hcat, residual_cols), reduce(hcat, estimate_cols)
    end

    residual_rough, estimate_rough = eval_at_ecut(
        "rough", params2_1.Ecut_rough, params2_1.Eref_array_rough
    )
    residual_converged, estimate_converged = eval_at_ecut(
        "converged", params2_1.Ecut_converged, params2_1.Eref_array_converged
    )

    (;
        residual_rough,
        estimate_rough,
        residual_converged,
        estimate_converged,
    )
end

# computing the actual errors of the eigenvalues



# plotting for Ecut rough
# # plot convergence of certain bands
# let
#     n_occ = params2_1.model.n_electrons ÷ 2
#     n_bands = size(results2_1.residual_rough, 1)

#     # Pick representative bands instead of cluttering with all 23
#     selected_bands = unique([1, n_occ, n_occ + 1])
#     Erefs = params2_1.Eref_array_rough

#     p = plot(
#         #yscale = :log10,
#         xlabel = "E_ref (Ha)",
#         ylabel = "||r_{n,Γ}||_2",
#         title = "Γ-point residual norm convergence vs E_ref (Ecut = $(params2_1.Ecut_rough))",
#         legend = :bottomright
#     )

#     for b in selected_bands
#         plot!(p, Erefs, results2_1.residual_rough[b, :]; label = "band $b", markershape = :circle, markersize = 4,
#             markerstrokewidth = 1,
#             linewidth = 1.5)
#     end

#     mkpath("plots")
#     savefig(p, "plots/task2_1_residual_norms_rough.png")
#     p
# end

# plot max of resiudal for convergence
let
    # Take the maximum residual norm across all bands for each E_ref
    max_res_rough = vec(maximum(results2_1.residual_rough, dims=1))

    p = plot(
        params2_1.Eref_array_rough,
        max_res_rough;
        #yscale = :log10,
        marker = :circle,
        linewidth = 2,
        xlabel = "E_ref (Ha)",
        ylabel = "max_n ||r_{n,Γ}||_2",
        title = "Max Γ-point residual norm vs E_ref (Ecut = $(params2_1.Ecut_rough))",
        label = "Max residual (rough Ecut)",
        legend = :bottomright
    )

    mkpath("plots")
    savefig(p, "plots/task2_1_max_residual_rough.png")
    p
end

# error estimate of first eigenvalue wrt Eref rough
let
    # First eigenvalue error estimate across Eref_array_rough (row 1 = band 1)
    est_band1_rough = results2_1.estimate_rough[1, :]

    # Actual error for the first eigenvalue at the Gamma point
    # (assumes you have `actual_eig_errors_Γ` from your reference comparison, e.g. params2_1.actual_eig_errors_Γ[1])
    act_err_band1 = params2_1.actual_eig_errors_Γ[1]

    p = plot(
        params2_1.Eref_array_rough,
        est_band1_rough;
        yscale = :log10,
        marker = :circle,
        linewidth = 2,
        xlabel = "E_ref (Ha)",
        ylabel = "Eigenvalue error (Ha)",
        title = "Band 1 Γ-point error estimate vs E_ref (Ecut = $(params2_1.Ecut_rough))",
        label = "Estimated error (band 1, rough Ecut)",
        legend = :bottomright
    )

    hline!(
        p,
        [act_err_band1];
        label = "Actual error (band 1)",
        linestyle = :dash,
        linewidth = 2
    )

    mkpath("plots")
    savefig(p, "plots/task2_1_band1_error_rough.png")
    p
end

let
    # Choose the E_ref from your convergence plot (e.g., 2.0 * Ecut_rough)
    chosen_Eref = 3.0 * params2_1.Ecut_rough
    idx = findfirst(==(chosen_Eref), params2_1.Eref_array_rough)
    @assert !isnothing(idx) "chosen_Eref = $chosen_Eref not found in Eref_array_rough"

    estimates = results2_1.estimate_rough[:, idx]
    n_occ = params2_1.model.n_electrons ÷ 2

    println("=== Γ-point eigenvalue error estimates (Ecut = $(params2_1.Ecut_rough) Ha, Eref = $(chosen_Eref) Ha) ===")
    for (band_idx, est) in enumerate(estimates)
        tag = band_idx == n_occ ? " (VBM)" : (band_idx == n_occ + 1 ? " (CBM)" : "")
        @printf("Band %2d%-6s : %.6e Ha\n", band_idx, tag, est)
    end
end



# plotting for converged Ecut
# Plot convergence of representative bands (converged Ecut)
# let
#     n_occ = params2_1.model.n_electrons ÷ 2

#     selected_bands = unique([1, n_occ, n_occ + 1])
#     Erefs = params2_1.Eref_array_converged

#     p = plot(
#         #yscale = :log10,
#         xlabel = "E_ref (Ha)",
#         ylabel = "||r_{n,Γ}||_2",
#         title = "Γ-point residual norm convergence vs E_ref (Ecut = $(params2_1.Ecut_converged))",
#         legend = :bottomright
#     )

#     for b in selected_bands
#         plot!(
#             p,
#             Erefs,
#             results2_1.residual_converged[b, :];
#             label = "band $b",
#             markershape = :circle,
#             markersize = 4,
#             markerstrokewidth = 1,
#             linewidth = 1.5
#         )
#     end

#     mkpath("plots")
#     savefig(p, "plots/task2_1_residual_norms_converged.png")
#     p
# end

# Plot max residual across all bands vs E_ref (converged Ecut)
let
    max_res_conv = vec(maximum(results2_1.residual_converged, dims=1))

    p = plot(
        params2_1.Eref_array_converged,
        max_res_conv;
        #yscale = :log10,
        marker = :circle,
        linewidth = 2,
        xlabel = "E_ref (Ha)",
        ylabel = "max_n ||r_{n,Γ}||_2",
        title = "Max Γ-point residual norm vs E_ref (Ecut = $(params2_1.Ecut_converged))",
        label = "Max residual (converged Ecut)",
        legend = :bottomright
    )

    mkpath("plots")
    savefig(p, "plots/task2_1_max_residual_converged.png")
    p
end

# error estimate of first eigenvalue wrt Eref rough
let
    est_band1_conv = results2_1.estimate_converged[1, :]
    act_err_band1 = params2_1.actual_eig_errors_Γ[1]

    p = plot(
        params2_1.Eref_array_converged,
        est_band1_conv;
        yscale = :log10,
        marker = :square,
        linewidth = 2,
        xlabel = "E_ref (Ha)",
        ylabel = "Eigenvalue error (Ha)",
        title = "Band 1 Γ-point error estimate vs E_ref (Ecut = $(params2_1.Ecut_converged))",
        label = "Estimated error (band 1, converged Ecut)",
        legend = :bottomright
    )

    hline!(
        p,
        [act_err_band1];
        label = "Actual error (band 1)",
        linestyle = :dash,
        linewidth = 2
    )

    mkpath("plots")
    savefig(p, "plots/task2_1_band1_error_converged.png")
    p
end

# Print Γ-point eigenvalue error estimates across bands for a chosen Eref (converged Ecut)
let
    chosen_Eref = 3.0 * params2_1.Ecut_converged
    idx = findfirst(==(chosen_Eref), params2_1.Eref_array_converged)
    @assert !isnothing(idx) "chosen_Eref = $chosen_Eref not found in Eref_array_converged"

    estimates = results2_1.estimate_converged[:, idx]
    n_occ = params2_1.model.n_electrons ÷ 2

    println("=== Γ-point eigenvalue error estimates (Ecut = $(params2_1.Ecut_converged) Ha, Eref = $(chosen_Eref) Ha) ===")
    for (band_idx, est) in enumerate(estimates)
        tag = band_idx == n_occ ? " (VBM)" : (band_idx == n_occ + 1 ? " (CBM)" : "")
        @printf("Band %2d%-6s : %.6e Ha\n", band_idx, tag, est)
    end
end