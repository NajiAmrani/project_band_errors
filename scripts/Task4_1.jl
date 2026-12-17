include("intro_vars.jl")


function compute_batio3_bandstructure(p; kgrid, Ecut, kgrid_bands, functionals, pseudopotentials, tol=1e-8, verbose=false)
    system = batio3_tetragonal(p)

    # Define model and run SCF
    model  = model_DFT(system; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)
    basis  = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    response = ResponseOptions(; verbose)
    scfres = self_consistent_field(basis; tol, callback, response)

    # Compute bands at the k-points kgrid_bands
	bands = compute_bands(basis, kgrid_bands; scfres.ρ, tol=1e-6)

    # Give bands relative to the valence band maximum
    n_occ = model.n_electrons ÷ 2
    vbm = maximum(εk[n_occ] for εk in bands.eigenvalues)
    reduce(hcat, bands.eigenvalues) .- vbm
end



params_2_3_a = let

	kgrid = MonkhorstPack(4,4,4)
	E_cut = 30
	
    # PBE model
	pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
	functionals = PBE()

	# as explained in task 3, to compute the structural geom, we use a rough comput params (Ecut=30)
    # we saw that it was enough, and computationaly cheaper
    mingeo = run_or_load(
        relax_batio3_full, 
        p_experiment; 
        Ecut = E_cut, 
        kgrid = kgrid, 
        pseudopotentials = pseudopotentials, 
        functionals = functionals,
        name="task4_1_mingeo"
    )

    p = batio3_tetragonal(; mingeo.p...)
	
	model  = model_DFT(p; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)
    basis  = PlaneWaveBasis(model; Ecut, kgrid)
    kgrid_bands = band_data.basis.kgrid

	(; kgrid, E_cut, pseudopotentials, functionals, p, basis, kgrid_bands)
	
end



# Single-argument wrapper in p
compute_gradients_bandstructure_a(p) = compute_batio3_bandstructure(
    p;
    kgrid = params_2_3_a.kgrid,               
    Ecut = params_2_3_a.Ecut,                 
    kgrid_bands = params_2_3_a.kgrid_bands,
    functionals = params_2_3_a.functionals,
    pseudopotentials = params_2_3_a.pseudopotentials,
    tol = 1e-8,
    verbose = false
)



let
    # Compute the Jacobian evaluated at your relaxed structure p_opt from Task 3.2
    J = ForwardDiff.jacobian(compute_gradients_bandstructure, params_2_3_a.p)

    δε_flat = abs.(J * δp)

    scfres = self_consistent_field(params_2_3_a.basis; tol=1e-8)

	band_data = compute_bands(scfres, kline_density=15)

    n_bands = length(band_data.eigenvalues[1])
    n_k = length(band_data.eigenvalues)

    δε_mat = reshape(δε_flat, n_bands, n_k)
    eigenvalues_error = [δε_mat[:, ik] for ik in 1:n_k]

    data_with_errors = merge(band_data, (; eigenvalues_error))
    plot_bandstructure(data_with_errors)

end