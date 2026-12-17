"""
Until now we were using, to find the parameter that minimize the energy,
the L-BFGS (that creates an estimate for H^-1 by using x_k-x_k-1 and gradient(x_k-x_k-1)).
until now the L-BFGS was starting with Id as preconditioner and getting a better estimate later

we want now to have a better starrting point (at the fixed cost of 10 DFT evaluation )

As seen in sheet2, the energy at low Ecut is shifted up by a Constant (w.r.t. real Energy)
That means that the gradient and the hessian dont see a big change 

"""

function relax_perovskite_preconditioned(p0::ComponentVector;
        Ecut, kgrid,
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        kinetic_blowup=BlowupCHV(),
        scf_tol=1e-8, scf_verbose=false,
        optim_tol=1e-4, optim_verbose=false,
        iterations=50,
        perovskite=:BaTiO3)

    a0 = p0.a
    to_relative(p)   = (x = copy(p); x.a = p.a / a0; x)
    from_relative(x) = (p = copy(x); p.a = x.a * a0; p)

    # Computing initial preconditioning
    t0 = time()
    P_mat = compute_Hessian_preconditioner(p0;
        Ecut_hess=Ecut_hess, kgrid_hess=kgrid_hess,
        functionals=functionals, pseudopotentials=pseudopotentials,
        perovskite=perovskite)
    t_hess = time() - t0

    # Setting the function to minimize
    function fg!(F, G, x)
        E, dE = perovskite_energy_and_gradient(from_relative(x);
            Ecut=Ecut, kgrid=kgrid,
            functionals=functionals, pseudopotentials=pseudopotentials,
            kinetic_blowup=kinetic_blowup,
            tol=scf_tol, verbose=scf_verbose, perovskite=perovskite)
        if !isnothing(G)
            copyto!(G, dE)
            G.a = dE.a * a0
        end
        return E
    end

    #Now we do LBFGS with preconditioner
    #We dont need to put alfa=maxstepsize anymore (was done beacuse a priori we didnt know the dimensions of the crystal and didnt wanna go too far)
    #the preconditioner has intrisecally the crystal dimensions
    method = LBFGS(; P = P_mat,
                     alphaguess = InitialStatic(; alpha=1.0, scaled=false),
                     linesearch = BackTracking(; order=3))
    options = Optim.Options(; g_tol=optim_tol, iterations=iterations, show_trace=optim_verbose)

    t1 = time()
    optim_result = optimize(Optim.only_fg!(fg!), to_relative(p0), method, options)
    t_opt = time() - t1

    p_opt = from_relative(Optim.minimizer(optim_result))
    t_total = t_hess + t_opt

    return p_opt, optim_result, P_mat, t_hess, t_opt, t_total
end