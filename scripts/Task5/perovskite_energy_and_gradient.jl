function perovskite_energy_and_gradient(p::ComponentVector;
                    Ecut, kgrid, functionals, pseudopotentials, tol=1e-8, verbose=true,
                    kinetic_blowup=BlowupCHV(), perovskite=:BaTiO3)
    system = if perovskite == :BaTiO3
        batio3_tetragonal(p)
    elseif perovskite == :PbTiO3
        pbtio3_tetragonal(p)
    elseif perovskite == :KNbO3
        knbo3_tetragonal(p)
    else
        error("Unknown perovskite: $perovskite")
    end

    model  = model_DFT(system; functionals, pseudopotentials,
                       smearing=Smearing.Gaussian(), temperature=1e-3, kinetic_blowup)
    basis  = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    response = ResponseOptions(; verbose)
    scfres = self_consistent_field(basis; tol, callback, response)
    scfres.converged || error("SCF not converged (Ecut=$Ecut, kgrid=$kgrid)")

    #this function doesn't need to be changed, since the geometry of the different peroskites is the same, so there are the same forces acting
    batio3_energy_and_gradient_from_scfres(scfres, p)
end

function relax_perovskite_full(p0::ComponentVector;
                    Ecut, kgrid, functionals, pseudopotentials,
                    kinetic_blowup=BlowupCHV(),
                    scf_tol=1e-8, scf_verbose=false,
                    optim_tol=1e-4, optim_verbose=true,
                    iterations=50, maxstepsize=0.05,
                    perovskite=:BaTiO3)
    # Apart from p0.a all parameters are unitless. To improve conditioning
    # of the minimisation problem we therefore also express the lattice constant
    # a relative to the initial lattice constant.
    a0 = p0.a

    # This converts between the two parametrisations
    to_relative(p)   = (x = copy(p); x.a = p.a / a0; x)
    from_relative(x) = (p = copy(x); p.a = x.a * a0; p)

    function fg!(F, G, x)    
        E, dE = perovskite_energy_and_gradient(from_relative(x);
                    Ecut, kgrid, functionals, pseudopotentials, kinetic_blowup,
                    tol=scf_tol, verbose=scf_verbose, perovskite=perovskite)
        if !isnothing(G)
            copyto!(G, dE)
            G.a = dE.a * a0  # ∂E/∂(a/a0) = a0 ∂E/∂a
        end
        E
    end

    method = LBFGS(; alphaguess=InitialStatic(; alpha=maxstepsize, scaled=true),
                     linesearch=BackTracking(; order=3))
    options = Optim.Options(; g_tol=optim_tol, iterations, show_trace=optim_verbose)
    optim_result = optimize(Optim.only_fg!(fg!), to_relative(p0), method, options)
    (; p=from_relative(Optim.minimizer(optim_result)), optim_result)
end