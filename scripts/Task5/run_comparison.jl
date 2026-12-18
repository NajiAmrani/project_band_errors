using DFTK
using PseudoPotentialData
using LinearAlgebra
using ComponentArrays
using StaticArrays
using Optim
using LineSearches
using Plots
using Unitful
using UnitfulAtomic
using JLD2

include("BaTiO3_tetragonal.jl")
include("KnBO3_tetragonal.jl")
include("PbTiO3_tetragonal.jl")
include("perovskite_energy_and_gradient.jl")
include("relax_adaptive_scf.jl")
include("compute_Hessian_preconditioner.jl")
include("Coarse_to_fine_Optimization.jl")
include("compare_strategies.jl")

function main()
    p_exp = let a_exp = 3.99048u"Å", c_exp = 4.02303u"Å"
        ComponentVector(a=austrip(a_exp), c_over_a=c_exp/a_exp,
                        z_Ti=0.522, z_O1=0.979, z_O2=0.488)
    end
    p_pb = ComponentVector(a=7.379, c_over_a=1.063, z_Ti=0.540, z_O1=0.112, z_O2=0.611)
    p_kn = ComponentVector(a=7.551, c_over_a=1.017, z_Ti=0.482, z_O1=0.022, z_O2=0.526)

    # Inserisci qui i parametri convergenti trovati nella Task 1.1
    Ecut_fine  = 60
    kgrid_fine = (4, 4, 4)

    # Inserisci qui la geometria di riferimento rilassata dalla Task 1.2 solo per BaTiO3
    p_ref_batio3 = ComponentVector(a=7.53211, c_over_a=1.05686, z_Ti=0.517951, z_O1=0.947548, 		z_O2=0.469399)


    common_kw = (;
        Ecut_fine,
        kgrid_fine,
        Ecut_coarse      = 30,
        kgrid_coarse     = (2, 2, 2),
        Ecut_hess        = 15,
        kgrid_hess       = (2, 2, 2),
        optim_tol_fine   = 1e-4,
        ratios           = [10.0, 3.0, 1.0],
        functionals      = PBE(),
        pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"),
    )

    outdir = joinpath(@__DIR__, "..", "..", "results", "task5")
    mkpath(outdir)

    # BaTiO3: include anche il confronto con p_ref_batio3 nel terzo pannello
    fig_batio3 = compare_strategies(p_exp; p_reference=p_ref_batio3, perovskite=:BaTiO3, common_kw...)
    savefig(fig_batio3, joinpath(outdir, "compare_BaTiO3.png"))

    # PbTiO3 e KNbO3: niente p_reference, viene stampato solo il layout a 2 pannelli
    fig_pbtio3 = compare_strategies(p_pb; perovskite=:PbTiO3, common_kw...)
    savefig(fig_pbtio3, joinpath(outdir, "compare_PbTiO3.png"))

    fig_knbo3  = compare_strategies(p_kn; perovskite=:KNbO3, common_kw...)
    savefig(fig_knbo3,  joinpath(outdir, "compare_KNbO3.png"))

    return (; fig_batio3, fig_pbtio3, fig_knbo3)
end

main()