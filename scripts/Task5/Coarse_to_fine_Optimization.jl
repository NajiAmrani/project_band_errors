
 


function relax_strategy1(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false, perovskite=:BaTiO3)

    t0 = time()
    res_coarse = relax_perovskite_full(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose, perovskite=perovskite)
    t_coarse = time() - t0

    t1 = time()
    res_fine = relax_perovskite_full(res_coarse.p;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose, perovskite=perovskite)
    t_fine = time() - t1

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false, perovskite=:BaTiO3)

    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose, perovskite=perovskite)

    p_fine, optim_fine, t_fine = relax_adaptive_scf(p_coarse;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        scf_tol_max=1e-5, scf_tol_min=1e-8,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose, perovskite=perovskite)

    res_coarse = (; p = p_coarse, optim_result = optim_coarse)
    res_fine   = (; p = p_fine,   optim_result = optim_fine)

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive_preconditioned(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=30, kgrid_coarse=(2, 2, 2),
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false,
        perovskite=:BaTiO3)

    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        P=nothing,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose,
        perovskite=perovskite)

    t0 = time()
    P_mat = compute_Hessian_preconditioner(p_coarse;
        Ecut_hess=Ecut_hess, kgrid_hess=kgrid_hess,
        functionals=functionals, pseudopotentials=pseudopotentials,
        perovskite=perovskite)
    t_hess = time() - t0

    p_fine, optim_fine, t_f = relax_adaptive_scf(p_coarse;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        scf_tol_max=1e-5, scf_tol_min=1e-8,
        P=P_mat,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose,
        perovskite=perovskite)
    t_fine = t_hess + t_f

    res_coarse = (; p = p_coarse, optim_result = optim_coarse)
    res_fine   = (; p = p_fine,   optim_result = optim_fine)

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end