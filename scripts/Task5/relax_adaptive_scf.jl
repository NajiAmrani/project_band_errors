function relax_adaptive_scf(p0::ComponentVector;
        Ecut, kgrid,
        scf_tol_max=1e-4,
        scf_tol_min=1e-8,
        P=nothing,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_tol=1e-4,
        optim_verbose=false,
        perovskite=:BaTiO3)

    a0 = p0.a

    gnorm = Ref(Inf)

    function callback(state)
        gnorm[] = state.g_norm
        return false
    end

    function fg!(F, G, x)
        p = copy(x)
        p.a = x.a * a0

        tol = 1e-2 * gnorm[]
        if tol > scf_tol_max
            tol = scf_tol_max
        elseif tol < scf_tol_min
            tol = scf_tol_min
        end

        E, dE = perovskite_energy_and_gradient(p;
            Ecut=Ecut,
            kgrid=kgrid,
            functionals=functionals,
            pseudopotentials=pseudopotentials,
            tol=tol,
            verbose=false,
            perovskite=perovskite)

        if G !== nothing
            copyto!(G, dE)
            G.a = dE.a * a0
        end

        return E
    end

    x0 = copy(p0)
    x0.a = p0.a / a0

    method = LBFGS(; P=P,
                     alphaguess=InitialStatic(; alpha=0.05, scaled=true),
                     linesearch=BackTracking(; order=3))
    options = Optim.Options(; g_tol=optim_tol, iterations=50,
                              show_trace=optim_verbose, callback=callback)

    t0 = time()
    optim_result = optimize(Optim.only_fg!(fg!), x0, method, options)
    t_total = time() - t0

    p_opt = copy(Optim.minimizer(optim_result))
    p_opt.a = p_opt.a * a0

    return p_opt, optim_result, t_total
end