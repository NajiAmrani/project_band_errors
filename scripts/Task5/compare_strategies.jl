using JLD2

# Plain numbers only, so the file loads later without Optim/DFTK types
function run_summary(p_opt, res_c, res_f, t_c, t_f, t_tot, p_reference)
    (; p_fine         = collect(p_opt),
       p_coarse       = collect(res_c.p),
       iters_coarse   = Optim.iterations(res_c.optim_result),
       iters_fine     = Optim.iterations(res_f.optim_result),
       f_calls_fine   = Optim.f_calls(res_f.optim_result),
       converged_fine = Optim.converged(res_f.optim_result),
       t_coarse = t_c, t_fine = t_f, t_total = t_tot,
       err_ref  = isnothing(p_reference) ? NaN : maximum(abs, p_opt - p_reference))
end

function compare_strategies(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        optim_tol_fine=1e-4,
        ratios=[100.0, 30.0, 10.0, 3.0, 1.0],
        p_reference=nothing,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        perovskite=:BaTiO3)
	
    mkpath(joinpath(@__DIR__, "..", "..", "results", "task5"))
    save_file = joinpath(@__DIR__, "..", "..", "results", "task5",
                         "compare_$(perovskite)_E$(Ecut_fine)_k$(kgrid_fine[1]).jld2")
    rows = NamedTuple[]

    has_ref = (perovskite == :BaTiO3) && !isnothing(p_reference)

    # Execution times
    p1 = plot(xaxis=:log, xlabel="Ratio R (tol_coarse / tol_fine)",
              ylabel="Total Time (s)", title="Execution Time ($perovskite)", legend=:top)

    # Number of L-BFGS steps in Stage 2 (fine)
    p2 = plot(xaxis=:log, xlabel="Ratio R (tol_coarse / tol_fine)",
              ylabel="Stage 2 (Fine) iterations", title="Expensive L-BFGS Steps", legend=:top)

    # Error relative to the reference p from task 1 (only for BaTiO3)
    p3 = plot(xaxis=:log, yaxis=:log, xlabel="Ratio R (tol_coarse / tol_fine)",
              ylabel="max |p - p_ref|", title="Final Accuracy ($perovskite)", legend=:bottomright)

    # 1 = Only Ecut, 2 = Only kgrid, 3 = Both
    for case in 1:3
        if case == 1
            base_label   = "Only Ecut"
            stage1_Ecut  = Ecut_coarse
            stage1_kgrid = kgrid_fine
        elseif case == 2
            base_label   = "Only kgrid"
            stage1_Ecut  = Ecut_fine
            stage1_kgrid = kgrid_coarse
        else
            base_label   = "Both Ecut & kgrid"
            stage1_Ecut  = Ecut_coarse
            stage1_kgrid = kgrid_coarse
        end

        # Lists for Standard DFT
        times_std = Float64[]
        iters_std = Int[]
        err_std   = Float64[]

        # Lists for Adaptive SCF DFT
        times_adp = Float64[]
        iters_adp = Int[]
        err_adp   = Float64[]

        # Lists for Adaptive SCF + Hessian Preconditioning
        times_prec = Float64[]
        iters_prec = Int[]
        err_prec   = Float64[]

        for ratio in ratios
            tol_coarse = ratio * optim_tol_fine

            # 1. Coarse-to-Fine (Standard)
            p_opt1, res_c1, res_f1, t_c1, t_f1, t_tot1 = relax_strategy1(p0;
                Ecut_fine=Ecut_fine,
                kgrid_fine=kgrid_fine,
                Ecut_coarse=stage1_Ecut,
                kgrid_coarse=stage1_kgrid,
                optim_tol_coarse=tol_coarse,
                optim_tol_fine=optim_tol_fine,
                functionals=functionals,
                pseudopotentials=pseudopotentials,
                optim_verbose=false,
                perovskite=perovskite)

            push!(times_std, t_tot1)
            push!(iters_std, res_f1.optim_result.iterations)

            # 2. Adaptive SCF Coarse-to-Fine
            p_opt2, res_c2, res_f2, t_c2, t_f2, t_tot2 = relax_strategy1_adaptive(p0;
                Ecut_fine=Ecut_fine,
                kgrid_fine=kgrid_fine,
                Ecut_coarse=stage1_Ecut,
                kgrid_coarse=stage1_kgrid,
                optim_tol_coarse=tol_coarse,
                optim_tol_fine=optim_tol_fine,
                functionals=functionals,
                pseudopotentials=pseudopotentials,
                optim_verbose=false,
                perovskite=perovskite)

            push!(times_adp, t_tot2)
            push!(iters_adp, res_f2.optim_result.iterations)

            # 3. Adaptive SCF + Coarse Hessian Preconditioning (All 3 combined)
            p_opt3, res_c3, res_f3, t_c3, t_f3, t_tot3 = relax_strategy1_adaptive_preconditioned(p0;
                Ecut_fine=Ecut_fine,
                kgrid_fine=kgrid_fine,
                Ecut_coarse=stage1_Ecut,
                kgrid_coarse=stage1_kgrid,
                Ecut_hess=Ecut_hess,
                kgrid_hess=kgrid_hess,
                optim_tol_coarse=tol_coarse,
                optim_tol_fine=optim_tol_fine,
                functionals=functionals,
                pseudopotentials=pseudopotentials,
                optim_verbose=false,
                perovskite=perovskite)

            push!(times_prec, t_tot3)
            push!(iters_prec, res_f3.optim_result.iterations)

	    push!(rows, (; perovskite, case = base_label, ratio, tol_coarse,
            stage1_Ecut, stage1_kgrid, Ecut_fine, kgrid_fine,
            standard  = run_summary(p_opt1, res_c1, res_f1, t_c1, t_f1, t_tot1, p_reference),
            adaptive  = run_summary(p_opt2, res_c2, res_f2, t_c2, t_f2, t_tot2, p_reference),
            adp_prec  = run_summary(p_opt3, res_c3, res_f3, t_c3, t_f3, t_tot3, p_reference),
            p0 = collect(p0),
            p_reference = isnothing(p_reference) ? nothing : collect(p_reference)))
            jldsave(save_file; rows)
            @info "Saved $(length(rows)) rows to $save_file"

            # Errors relative to p_reference (only when perovskite == :BaTiO3)
            if has_ref
                push!(err_std,  maximum(abs, p_opt1 - p_reference))
                push!(err_adp,  maximum(abs, p_opt2 - p_reference))
                push!(err_prec, maximum(abs, p_opt3 - p_reference))
            else
                push!(err_std, NaN)
                push!(err_adp, NaN)
                push!(err_prec, NaN)
            end
        end

        # Plot Standard DFT curves (solid lines)
        plot!(p1, ratios, times_std,  marker=:circle,  ls=:solid, lw=2, color=case, label="$base_label (Standard)")
        plot!(p2, ratios, iters_std,  marker=:square,  ls=:solid, lw=2, color=case, label="$base_label (Standard)")

        # Plot Adaptive SCF curves (dashed lines)
        plot!(p1, ratios, times_adp,  marker=:circle,  ls=:dash,  lw=2, color=case, label="$base_label (Adaptive)")
        plot!(p2, ratios, iters_adp,  marker=:square,  ls=:dash,  lw=2, color=case, label="$base_label (Adaptive)")

        # Plot Adaptive + Preconditioned curves (dotted lines)
        plot!(p1, ratios, times_prec, marker=:utriangle, ls=:dot, lw=2, color=case, label="$base_label (Adp + Precond)")
        plot!(p2, ratios, iters_prec, marker=:utriangle, ls=:dot, lw=2, color=case, label="$base_label (Adp + Precond)")

        if has_ref
            plot!(p3, ratios, err_std,  marker=:diamond,   ls=:solid, lw=2, color=case, label="$base_label (Standard)")
            plot!(p3, ratios, err_adp,  marker=:diamond,   ls=:dash,  lw=2, color=case, label="$base_label (Adaptive)")
            plot!(p3, ratios, err_prec, marker=:utriangle, ls=:dot,   lw=2, color=case, label="$base_label (Adp + Precond)")
        end
    end

    if perovskite == :BaTiO3
        return plot(p1, p2, p3, layout=(1, 3), size=(1250, 420))
    else
        return plot(p1, p2, layout=(1, 2), size=(900, 400))
    end
end