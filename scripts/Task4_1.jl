include("intro_vars.jl")
using Serialization
using ForwardDiff
using ComponentArrays
using Printf

function run_task4_1()
    params_4_1 = let
        # Rough numerical parameters (Task 4.1a)
        Ecut_rough = 30
        kgrid_rough = MonkhorstPack(4, 4, 4)

        # Converged numerical parameters from Task 1.1
        data_conv = open("full_geom_grid_results/PBE_E60_k5.jls", "r") do io
            deserialize(io)
        end

        # Structural error and corrected parameters from Task 3.2
        data_struct = open("struct_corr_results/PBE_E30_Eref170_k4.jls", "r") do io
            deserialize(io)
        end

        #Ecut_converged = data_conv.Ecut
        #kgrid_converged = data_conv.kgrid
        Ecut_converged = 30
        kgrid_converged = MonkhorstPack(4, 4, 4)

        # PBE model
        pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
        functionals = PBE()

        # Ensure p_opt and δp are numeric ComponentVectors with matching structure
        p_opt = ComponentVector(data_struct.p_corrected)
        δp = ComponentVector(data_struct.δp)

        # Set to e.g. 5 or 8 while testing, then 15 for final plots
        kline_density = 5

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
        n_bands,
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

        print("  [SCF] starting bandstructure SCF (Ecut=$Ecut)\n")
        flush(stdout)
        scfres = self_consistent_field(basis; tol, callback, response)

        print("[SCF] finished\n")

        print("[] computing bands\n")
        # Compute bands at the k-points kgrid_bands
        bands = compute_bands(basis, kgrid_bands; scfres.ρ, n_bands, tol = 1e-6)
        print("kgrid_bands: $kgrid_bands\n")
        print("bands: $(bands.basis.kgrid)\n")

        print("[] returning\n")
        # Give bands relative to the valence band maximum
        n_occ = model.n_electrons ÷ 2
        vbm = maximum(εk[n_occ] for εk in bands.eigenvalues)
        vec(reduce(hcat, bands.eigenvalues) .- vbm)
    end

    function compute_band_error_case(;
        p_opt,
        δp,
        Ecut,
        kgrid,
        functionals,
        pseudopotentials,
        kline_density,

        tol = 1e-8,
        scf_verbose = false,
    )
        println("  [1/3] Running baseline SCF for p_opt (Ecut=$Ecut)...")
        flush(stdout)
        system_opt = batio3_tetragonal(p_opt)
        model_opt = model_DFT(
            system_opt;
            functionals,
            pseudopotentials,
            smearing = Smearing.Gaussian(),
            temperature = 1e-3,
        )
        basis_opt = PlaneWaveBasis(model_opt; Ecut, kgrid)
        callback = scf_verbose ? ScfDefaultCallback() : identity
        response = ResponseOptions(; verbose = scf_verbose)
        scfres_opt = self_consistent_field(basis_opt; tol, callback, response)
        println("  [1/3] Converged SCF for p_opt.")
        flush(stdout)

        println("  [2/3] Computing band structure along k-path (kline_density=$kline_density)...")
        flush(stdout)
        band_data = compute_bands(scfres_opt; kline_density)
        kgrid_bands = band_data.basis.kgrid
        n_bands = length(band_data.eigenvalues[1])
        print("n_bands: $n_bands\n")

        f_bands(p) = compute_batio3_bandstructure(
            p;
            kgrid = kgrid,
            Ecut = Ecut,
            n_bands = n_bands,
            kgrid_bands = kgrid_bands,
            functionals = functionals,
            pseudopotentials = pseudopotentials,
            tol = tol,
            verbose = scf_verbose,
        )

        println("  [3/3] Computing Jacobian via ForwardDiff across $(length(p_opt)) parameters...")
        flush(stdout)
        J = ForwardDiff.jacobian(f_bands, p_opt)
        print("  [3/3] Jacobian computed\n")

        δε_flat = abs.(J * δp)

        n_bands = length(band_data.eigenvalues[1])
        n_k = length(band_data.eigenvalues)
        δε_mat = reshape(δε_flat, n_bands, n_k)
        eigenvalues_error = [δε_mat[:, ik] for ik in 1:n_k]

        print("returning results\n")
        (; band_data, J, eigenvalues_error)
    end

    result_4_1 = let
        println("Computing Task 4.1a (rough parameters)")
        flush(stdout)
        res_a = compute_band_error_case(;
            p_opt = params_4_1.p_opt,
            δp = params_4_1.δp,
            Ecut = params_4_1.Ecut_rough,
            kgrid = params_4_1.kgrid_rough,
            functionals = params_4_1.functionals,
            pseudopotentials = params_4_1.pseudopotentials,
            kline_density = params_4_1.kline_density,
            tol = 1e-8,
            scf_verbose = false,
        )

        println("Computing Task 4.1b (converged parameters)")
        flush(stdout)
        res_b = compute_band_error_case(;
            p_opt = params_4_1.p_opt,
            δp = params_4_1.δp,
            Ecut = params_4_1.Ecut_converged,
            kgrid = params_4_1.kgrid_converged,
            functionals = params_4_1.functionals,
            pseudopotentials = params_4_1.pseudopotentials,
            kline_density = params_4_1.kline_density,
            tol = 1e-8,
            scf_verbose = false,
        )

        (; res_a, res_b)
    end
    return (; result_4_1, params_4_1)
end

# ****** plotting *******
function plot_task4_1_rough(; result_4_1, params_4_1)
    mkpath("plots")

    data_with_errors_a = merge(
        result_4_1.res_a.band_data,
        (; eigenvalues_error = result_4_1.res_a.eigenvalues_error),
    )
    p_a = plot_bandstructure(data_with_errors_a)
    savefig(p_a, "plots/task4_1_rough_bandstructure_error.png")
    p_a
end

function plot_task4_1_conv(; result_4_1, params_4_1)
    mkpath("plots")

    data_with_errors_b = merge(
        result_4_1.res_b.band_data,
        (; eigenvalues_error = result_4_1.res_b.eigenvalues_error),
    )
    p_b = plot_bandstructure(data_with_errors_b)
    savefig(p_b, "plots/task4_1_conv_bandstructure_error.png")
    p_b
end