"""
Two-stage (Coarse-to-Fine) geometry relaxation for tetragonal perovskites.

### Theoretical Basis (from Sheet 3, Sheet 4 & Project Notes):
1. **Error Cancellation (Sheet 3, Part 2):** Discretisation error at low `Ecut` is dominated by
   the core regions near the nuclei, which remain almost unchanged under small structural
   deformations. Thus, the error shifts (E_coarse(p) ≈ E_exact(p) + C),
   meaning equilibrium parameters converge much faster than total energies (because the gradient
   of the energy does not see a constant shift in the energy).
2. **Brillouin-Zone Sampling (Sheet 4, Part 2):** For insulators, the k-point integrand is
   smooth and periodic, so errors decay exponentially with grid density, and runtime scales
   roughly linearly with the number of irreducible k-points.
3. **Basis Regularization (Project Notes & Sheet 3 Ex. 2c):** At low `Ecut`, changing cell
   parameters causes discrete jumps in the number of plane waves inside |k + G|²/2 ≤ Ecut.
   `BlowupCHV()` (default in `relax_batio3_full`) smooths the kinetic energy near `Ecut`,
   regularizing the PES across discontinuities at the cost of a small systematic bias at low
   `Ecut`, which is removed in Stage 2.
4. **Switching Tolerance (`optim_tol_coarse`):** Converging Stage 1 beyond the coarse-grid
   bias wastes steps on a slightly shifted minimum, whereas stopping too early leaves too
   many expensive iterations for Stage 2.
"""

function relax_strategy1(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=25, kgrid_coarse=(4, 4, 4),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false,perovskite=:BaTiO3)

    # Fast relaxation on coarse grid
    t0 = time()
    res_coarse = relax_perovskite_full(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose,perovskite=perovskite)
    t_coarse = time() - t0

    # Now use the coarse-grid result as the starting point for a fine-grid relaxation
    t1 = time()
    res_fine = relax_perovskite_full(res_coarse.p;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose,perovskite=perovskite)
    t_fine = time() - t1

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=25, kgrid_coarse=(4, 4, 4),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false,perovskite=:BaTiO3)

    # Coarse  -> looser SCF bounds (1e-4 down to 1e-6)
    # Since we do the first, less precise step, we lower the tolerance
    # We want this step to be fast, so that we can refine the precision later
    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose,perovskite=perovskite)

    # Fine  -> tighter SCF bounds (1e-5 down to 1e-8)
    p_fine, optim_fine, t_fine = relax_adaptive_scf(p_coarse;
        Ecut=Ecut_fine, kgrid=kgrid_fine,
        scf_tol_max=1e-5, scf_tol_min=1e-8,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_fine, optim_verbose=optim_verbose,perovskite=perovskite)

    res_coarse = (; p = p_coarse, optim_result = optim_coarse)
    res_fine   = (; p = p_fine,   optim_result = optim_fine)

    t_total = t_coarse + t_fine
    return res_fine.p, res_coarse, res_fine, t_coarse, t_fine, t_total
end

function relax_strategy1_adaptive_preconditioned(p0::ComponentVector;
        Ecut_fine, kgrid_fine,
        Ecut_coarse=25, kgrid_coarse=(4, 4, 4),
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        optim_tol_coarse=1e-3, optim_tol_fine=1e-4,
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        optim_verbose=false,
        perovskite=:BaTiO3)

    # Coarse + Adaptive SCF (with bigger tollerance) (no preconditioner needed here)
    p_coarse, optim_coarse, t_coarse = relax_adaptive_scf(p0;
        Ecut=Ecut_coarse, kgrid=kgrid_coarse,
        scf_tol_max=1e-4, scf_tol_min=1e-6,
        P=nothing,
        functionals=functionals, pseudopotentials=pseudopotentials,
        optim_tol=optim_tol_coarse, optim_verbose=optim_verbose,
        perovskite=perovskite)

    # Compute coarse Hessian preconditioner at p_coarse (close to the minimum)
    t0 = time()
    P_mat = compute_hessian_preconditioner(p_coarse;
        Ecut_hess=Ecut_hess, kgrid_hess=kgrid_hess,
        functionals=functionals, pseudopotentials=pseudopotentials,
        perovskite=perovskite)
    t_hess = time() - t0

    # Fine + Adaptive SCF + Preconditioner P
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
