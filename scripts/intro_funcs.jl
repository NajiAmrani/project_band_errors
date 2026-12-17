#scripts/intro_funcs.jl

println("adding dependencies")
using AtomsView
using AtomsBase
using Brillouin
using Unitful
using UnitfulAtomic
using DFTK
using PseudoPotentialData
using Printf
using LinearAlgebra
using ComponentArrays
using StaticArrays
using Optim
using LineSearches
using PlutoTeachingTools
using PlutoUI
using Plots
using ForwardDiff

using Serialization


println("dependencies added")


# functions from introduction

batio3_tetragonal(a::ComponentArray) = batio3_tetragonal(; a...)

"""
    batio3_tetragonal(; a, c_over_a, z_Ti, z_O1, z_O2) -> FlexibleSystem

Build tetragonal BaTiO₃ (space group P4mm, No. 99) from its free structural
parameters. All quantities in atomic units:

  - `a`        : in-plane lattice constant (Bohr)
  - `c_over_a` : tetragonality ratio c/a (dimensionless)
  - `z_Ti`     : z of Ti
  - `z_O1`     : z of apical O
  - `z_O2`     : z of equatorial O
"""
function batio3_tetragonal(; a, c_over_a, z_Ti, z_O1, z_O2)
    T = promote_type(typeof(a), typeof(c_over_a),
                     typeof(z_Ti), typeof(z_O1), typeof(z_O2))
    c = c_over_a * a
    
    box = (SVector{3}(T[a, 0, 0] .* u"bohr"),
           SVector{3}(T[0, a, 0] .* u"bohr"),
           SVector{3}(T[0, 0, c] .* u"bohr"))
    atoms = [
        :Ba => SVector{3,T}(0.0, 0.0, 0   ),
        :Ti => SVector{3,T}(0.5, 0.5, z_Ti),
        :O  => SVector{3,T}(0.5, 0.5, z_O1),     # apical O1)
        :O  => SVector{3,T}(0.5, 0.0, z_O2),     # equatorial O2a
        :O  => SVector{3,T}(0.0, 0.5, z_O2),     # equatorial O2b
    ]

    periodic_system(atoms, box; fractional=true)
end

function batio3_energy_and_gradient(p::ComponentVector;
                    Ecut, kgrid, functionals, pseudopotentials, tol=1e-8, verbose=true,
                    kinetic_blowup=BlowupCHV())
    system = batio3_tetragonal(p)

    model  = model_DFT(system; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3, kinetic_blowup)
    basis  = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    response = ResponseOptions(; verbose)
    scfres = self_consistent_field(basis; tol, callback, response)
    scfres.converged || error("SCF not converged (Ecut=$Ecut, kgrid=$kgrid)")

    batio3_energy_and_gradient_from_scfres(scfres, p)
end


function batio3_energy_and_gradient_from_scfres(scfres, p)
    E = scfres.energies.total
    F_Ba, F_Ti, F_O1, F_O2a, F_O2b = compute_forces_cart(scfres)
    σ = compute_stresses_cart(scfres)  # σ = (1/V) ∂E/∂ε

    # From the computed force and stress, get to the required energy derivatives
    # wrt. the parameters of the structure. This is done using the chain rule.    
    a = p.a
    η = p.c_over_a
    c = η * a
    Ω = scfres.basis.model.unit_cell_volume

    # Atomic coordinates: r_z = c * z_frac at fixed lattice
    #   ∂E/∂z_frac = (∂E/∂r_z) * c = -F_z * c
    dE_zTi = -F_Ti[3] * c
    dE_zO1 = -F_O1[3] * c
    dE_zO2 = -(F_O2a[3] + F_O2b[3]) * c   # both equatorial sites share z_O2

    # Lattice parameters at fixed fractional coordinates: dE = V tr(σ ε)
    #   a → a + da at fixed c/a  ⇒  ε = (da/a) I       ⇒ ∂E/∂a = V tr(σ) / a
    #   η → η + dη at fixed a    ⇒  ε_zz = dη/η        ⇒ ∂E/∂η = V σ_zz / η
    dE_a = Ω * tr(σ) / a
    dE_η = Ω * σ[3, 3] / η

    dE = ComponentVector(a=dE_a, c_over_a=dE_η,
                         z_Ti=dE_zTi, z_O1=dE_zO1, z_O2=dE_zO2)
    (; E, dE)
end


function relax_batio3_a(p0::ComponentVector;
					Ecut, kgrid, functionals, pseudopotentials,
					kinetic_blowup=BlowupCHV(),
					scf_tol=1e-8, scf_verbose=false,
					optim_tol=1e-4, optim_verbose=true,
                    iterations=50, maxstepsize=0.05)
    to_full_params(x) = (p = copy(p0); p.a = x.a; p)
    
    function fg!(F, G, x)
        E, dE = batio3_energy_and_gradient(to_full_params(x);
                    Ecut, kgrid, functionals, pseudopotentials, kinetic_blowup,
                    tol=scf_tol, verbose=scf_verbose)
        if !isnothing(G)
            G.a = dE.a
        end
        E
    end

    method = LBFGS(; alphaguess=InitialStatic(; alpha=maxstepsize, scaled=true),
                     linesearch=BackTracking(; order=3))
    options = Optim.Options(; g_tol=optim_tol, iterations, show_trace=optim_verbose)
    optim_result = optimize(Optim.only_fg!(fg!), ComponentVector(; p0.a), method, options)
    (; p=to_full_params(Optim.minimizer(optim_result)), optim_result)
end

function relax_batio3_full(p0::ComponentVector;
					Ecut, kgrid, functionals, pseudopotentials,
					kinetic_blowup=BlowupCHV(),
					scf_tol=1e-8, scf_verbose=false,
					optim_tol=1e-4, optim_verbose=true,
                    iterations=50, maxstepsize=0.05)
	# Apart from p0.a all parameters are unitless. To improve conditioning
    # of the minimisation problem we therefore also express the lattice constant
    # a relative to the initial lattice constant.
	a0 = p0.a

    # This converts between the two parametrisations
    to_relative(p)   = (x = copy(p); x.a = p.a / a0; x)
    from_relative(x) = (p = copy(x); p.a = x.a * a0; p)

    function fg!(F, G, x)    
        E, dE = batio3_energy_and_gradient(from_relative(x);
                    Ecut, kgrid, functionals, pseudopotentials, kinetic_blowup,
                    tol=scf_tol, verbose=scf_verbose)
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

function compute_actual_eig_errors(data_accurate, data_conv)
    Ecut_acc = data_accurate.Ecut
    Ecut_conv = data_conv.Ecut

    p_accurate = batio3_tetragonal(; data_accurate.p_opt...)
    p_converged = batio3_tetragonal(; data_conv.p_opt...)

    kgrid_acc = if data_accurate.kgrid isa MonkhorstPack
        data_accurate.kgrid
    elseif data_accurate.kgrid isa Tuple && length(data_accurate.kgrid) == 3
        MonkhorstPack(data_accurate.kgrid...)
    else
        data_accurate.kgrid
    end

    kgrid_conv = if data_conv.kgrid isa MonkhorstPack
        data_conv.kgrid
    elseif data_conv.kgrid isa Tuple && length(data_conv.kgrid) == 3
        MonkhorstPack(data_conv.kgrid...)
    else
        data_conv.kgrid
    end

    functionals = PBE()
    pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
    smearing = Smearing.Gaussian()
    temperature = 1e-3
    tol = 1e-8

    model_acc = model_DFT(p_accurate; functionals, pseudopotentials, smearing, temperature)
    basis_acc = PlaneWaveBasis(model_acc; kgrid=kgrid_acc, Ecut=Ecut_acc)
    scfres_acc = self_consistent_field(basis_acc; tol)

    model_conv = model_DFT(p_converged; functionals, pseudopotentials, smearing, temperature)
    basis_conv = PlaneWaveBasis(model_conv; kgrid=kgrid_conv, Ecut=Ecut_conv)
    scfres_converged = self_consistent_field(basis_conv; tol)

    eig_conv_Γ = scfres_converged.eigenvalues[1]
    eig_acc_Γ  = scfres_acc.eigenvalues[1]
    n_compare  = min(length(eig_conv_Γ), length(eig_acc_Γ))

    return abs.(eig_conv_Γ[1:n_compare] .- eig_acc_Γ[1:n_compare])
end