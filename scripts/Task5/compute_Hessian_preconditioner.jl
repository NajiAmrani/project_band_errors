"""
the key Idea is that, since the perovskite geometry is already visible at low Ecut and Kgrid,
we can already see which directions are stiff (dE bigger) or soft (smalle dE)
by using this matrix as preconditioner, if we imagine the energy as a canyon,
we can start going through the canyon end, and not try to climb the walls 
(as without precconditioner the steeepest desccent would start doing)

"""
function compute_Hessian_preconditioner(p0::ComponentVector;
        Ecut_hess=15, kgrid_hess=(2, 2, 2),
        functionals=PBE(),
        pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
        perovskite=:BaTiO3,
        δ=1e-3, eig_floor=1e-2)

    a0 = p0.a

    # Normalized starting point x0 = (a/a0, c_over_a, z_Ti, z_O1, z_O2)
    x0 = collect(copy(p0))
    x0[1] = p0.a / a0

    # computes the gradient with respect to x
    function grad_x(x_vec)
        p = ComponentVector(
            a        = x_vec[1] * a0,
            c_over_a = x_vec[2],
            z_Ti     = x_vec[3],
            z_O1     = x_vec[4],
            z_O2     = x_vec[5]
        )
        #dE is already the gradient of the energy
        _, dE = perovskite_energy_and_gradient(p;
            Ecut=Ecut_hess, kgrid=kgrid_hess,
            functionals=functionals, pseudopotentials=pseudopotentials,
            tol=1e-6, verbose=false, perovskite=perovskite)

        g = collect(dE)
        g[1] = dE.a * a0  # ∂E/∂(a/a0) = a0 * ∂E/∂a
        return g
    end

    # computing the 5x5 Hessian via forward differences
    H = zeros(5, 5)
    for j in 1:5
        dx = zeros(5)
        dx[j] = δ
        g_plus  = grad_x(x0 .+ dx)
        g_minus = grad_x(x0 .- dx)
        H[:, j] = (g_plus .- g_minus) ./ (2 * δ)
    end
    
    #We make sure that H is symmetric
    H_sym = 0.5 .* (H .+ H')
    F = eigen(Symmetric(H_sym))
    #we make sure that the eigenvalues are positive and not too little (to actually have a descent)
    pos_eigs = max.(abs.(F.values), eig_floor)
    P_mat = F.vectors * Diagonal(pos_eigs) * F.vectors'

    return P_mat
end