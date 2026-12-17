include("intro_vars.jl")

params_4_1 = let
    # Rough numerical parameters (Task 4.1a)
    Ecut_rough = 30
    kgrid_rough = MonkhorstPack(4, 4, 4)

    # Request the data from the "converged" results from task 1
    data_conv = open("full_geom_grid_results/PBE_E60_k5.jls", "r") do io
        deserialize(io)
    end

    # Request the data from the coarse configuration from task 3.2
    data_struct = open("struct_corr_results/PBE_E30_Eref170_k4.jls", "r") do io
        deserialize(io)
    end

    Ecut_converged = data_conv.Ecut
    kgrid_converged = data_conv.kgrid

    # PBE model
    pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
    functionals = PBE()

    δp = data_struct.δp
    p_opt = data_struct.p_corrected

    kline_density = 15

    (;
        Ecut_rough,
        kgrid_rough,
        Ecut_converged,
        kgrid_converged,
        pseudopotentials,
        functionals,
        p_opt,
        δp,
        kline_density,
    )
end

function compute_batio3_bandstructure(
    p;
    kgrid,
    Ecut,
    kgrid_bands,
    functionals,
    pseudopotentials,
    tol = 1e-8,
    verbose = false,
)
    system = batio3_tetragonal(p)

    # Define model and run SCF
    model = model_DFT(
        system;
        functionals,
        pseudopotentials,
        smearing = Smearing.Gaussian(),
        temperature = 1e-3,
    )
    basis = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    response = ResponseOptions(; verbose)
    scfres = self_consistent_field(basis; tol, callback, response)

    # Compute bands at the k-points kgrid_bands
    bands = compute_bands(basis, kgrid_bands; scfres.ρ, tol = 1e-6)

    # Give bands relative to the valence band maximum
    n_occ = model.n_electrons ÷ 2
    vbm = maximum(εk[n_occ] for εk in bands.eigenvalues)
    vec(reduce(hcat, bands.eigenvalues) .- vbm)
end

function compute_band_error_case(; p_opt, δp, Ecut, kgrid, functionals, pseudopotentials, kline_density)
    system_opt = batio3_tetragonal(p_opt)
    model_opt = model_DFT(
        system_opt;
        functionals,
        pseudopotentials,
        smearing = Smearing.Gaussian(),
        temperature = 1e-3,
    )
    basis_opt = PlaneWaveBasis(model_opt; Ecut, kgrid)
    scfres_opt = self_consistent_field(basis_opt; tol = 1e-8)

    band_data = compute_bands(scfres_opt; kline_density)
    kgrid_bands = band_data.basis.kgrid

    f_bands(p) = compute_batio3_bandstructure(
        p;
        kgrid = kgrid,
        Ecut = Ecut,
        kgrid_bands = kgrid_bands,
        functionals = functionals,
        pseudopotentials = pseudopotentials,
        tol = 1e-8,
        verbose = false,
    )

    J = ForwardDiff.jacobian(f_bands, p_opt)
    δε_flat = abs.(J * δp)

    n_bands = length(band_data.eigenvalues[1])
    n_k = length(band_data.eigenvalues)
    δε_mat = reshape(δε_flat, n_bands, n_k)
    eigenvalues_error = [δε_mat[:, ik] for ik in 1:n_k]

    (; band_data, J, eigenvalues_error)
end

result_4_1 = let
    println("computing task 4.1a (rough parameters)")
    res_a = run_or_load(
        compute_band_error_case;
        p_opt = params_4_1.p_opt,
        δp = params_4_1.δp,
        Ecut = params_4_1.Ecut_rough,
        kgrid = params_4_1.kgrid_rough,
        functionals = params_4_1.functionals,
        pseudopotentials = params_4_1.pseudopotentials,
        kline_density = params_4_1.kline_density,
        name = "task4_1_a_rough",
        params = (; Ecut = params_4_1.Ecut_rough),
    )

    println("computing task 4.1b (converged parameters)")
    res_b = run_or_load(
        compute_band_error_case;
        p_opt = params_4_1.p_opt,
        δp = params_4_1.δp,
        Ecut = params_4_1.Ecut_converged,
        kgrid = params_4_1.kgrid_converged,
        functionals = params_4_1.functionals,
        pseudopotentials = params_4_1.pseudopotentials,
        kline_density = params_4_1.kline_density,
        name = "task4_1_b_converged",
        params = (; Ecut = params_4_1.Ecut_converged),
    )

    (; res_a, res_b)
end

# ****** plotting *******
let
    mkpath("plots")

    data_with_errors_a = merge(result_4_1.res_a.band_data, (; eigenvalues_error = result_4_1.res_a.eigenvalues_error))
    p_a = plot_bandstructure(data_with_errors_a)
    savefig(p_a, "plots/task4_1_a_bandstructure_error.png")

    data_with_errors_b = merge(result_4_1.res_b.band_data, (; eigenvalues_error = result_4_1.res_b.eigenvalues_error))
    p_b = plot_bandstructure(data_with_errors_b)
    savefig(p_b, "plots/task4_1_b_bandstructure_error.png")

    plot(p_a, p_b; layout = (1, 2), size = (1100, 450))
end