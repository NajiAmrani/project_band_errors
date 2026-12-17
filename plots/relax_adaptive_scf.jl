function relax_adaptive_scf(p0::ComponentVector;
        Ecut, kgrid,
        scf_tol_max=1e-4,
        scf_tol_min=1e-8,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_tol=1e-4,
        optim_verbose=false,perovskite=:BaTiO3)

    a0 = p0.a

    # Store the latest gradient norm from Optim (starts at Inf)
    gnorm = Ref(Inf)

    # Update gnorm at each step of L-BFGS
    function callback(state)
        gnorm[] = state.g_norm
        return false
    end

    # Objective function and gradient
    function fg!(F, G, x)
        # Convert x back to physical parameters p
        p = copy(x)
        p.a = x.a * a0

        # Choose SCF tolerance bounded between scf_tol_min and scf_tol_max
        tol = 1e-2 * gnorm[]
        if tol > scf_tol_max
            tol = scf_tol_max
        elseif tol < scf_tol_min
            tol = scf_tol_min
        end

        # Run DFT with adaptive SCF tolerance
        E, dE = perovskite_energy_and_gradient(p;
            Ecut=Ecut,
            kgrid=kgrid,
            functionals=functionals,
            pseudopotentials=pseudopotentials,
            tol=tol,
            verbose=false,
            perovskite=perovskite)

        # Save rescaled gradient if requested by Optim
        if G !== nothing
            copyto!(G, dE)
            G.a = dE.a * a0
        end

        return E
    end

    # Initial normalized vector
    x0 = copy(p0)
    x0.a = p0.a / a0

    # Run L-BFGS optimization
    method = LBFGS(; alphaguess=InitialStatic(; alpha=0.05, scaled=true),
                     linesearch=BackTracking(; order=3))
    options = Optim.Options(; g_tol=optim_tol, iterations=50,
                              show_trace=optim_verbose, callback=callback)

    t0 = time()
    optim_result = optimize(Optim.only_fg!(fg!), x0, method, options)
    t_total = time() - t0

    # Convert final result back to physical units
    p_opt = copy(Optim.minimizer(optim_result))
    p_opt.a = p_opt.a * a0

    return p_opt, optim_result, t_total
end