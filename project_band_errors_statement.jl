### A Pluto.jl notebook ###
# v1.0.3

using Markdown
using InteractiveUtils

# ╔═╡ 86889076-cc43-11f1-b8e1-b1c256252262
begin
	# https://plutojl.org/en/docs/packages-advanced/#shared-environment
    import Pkg
    # activate the shared project environment
    Pkg.activate(Base.current_project())
    # instantiate, i.e. make sure that all packages are downloaded
    Pkg.instantiate()
	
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
end

# ╔═╡ f4c6046e-a366-409a-abeb-02522ea51347
include("scripts/Task2_1.jl")

# ╔═╡ 055d2b4e-6bea-41ee-a9b7-1c5e1eea6587
include("scripts/Task2_2.jl")

# ╔═╡ e221fb8e-dcf0-405a-9723-ce1ff95a8306
include("scripts/Task2_3.jl")

# ╔═╡ 8c578435-69aa-4026-bee3-9fb8c300314e
include("scripts/Task4_1.jl")

# ╔═╡ e662733e-6232-4326-8d27-e247b882dfb7
task5_code = begin
    include("scripts/Task5/perovskite_energy_and_gradient.jl")
    include("scripts/Task5/relax_adaptive_scf.jl")
    include("scripts/Task5/compute_Hessian_preconditioner.jl")
    include("scripts/Task5/Coarse_to_fine_Optimization.jl")
end

# ╔═╡ 436c0704-0cb9-444b-918f-4d26fc05268a
md"""
# Errors of band structure calculations
"""

# ╔═╡ 0d3f3fb2-68f1-4a3f-9e1b-4c61114a09cd
md"""
!!! note "Expect long runtime"
	Because of various larger-ish computations running in this notebook, expect
	a larger runtime on startup.
"""

# ╔═╡ a9740f44-86b4-4c7c-84ef-ba065e2be93e
TableOfContents()

# ╔═╡ 9a721598-bcec-4071-a774-3b2d9dd77eb7
md"""
## Introduction
"""

# ╔═╡ c83b7e77-28a3-4d1f-a315-2c59eee5134e
md"""
In this project we will consider BaTiO3, a prototypical [ferroelectric material](https://en.wikipedia.org/wiki/Ferroelectricity), i.e. a material that can exhibit a spontaneous electric polarisation.
At high temperatures, it has a cubic perovskite structure,
but as the temperature is lowered
it undergoes a series of phase transitions that lower its symmetry
to a tetragonal, then orthorhombic and then finally rhombohedral structure.
We are considering in this work the tetragonal phase of BaTiO3.

Our goal will be to understand the errors involved in computing a BaTiO3 band structure.
"""

# ╔═╡ c93bab99-81f2-4e28-adb6-33c890644ac7
md"""
!!! important "Open questions and course-wide discussion needed"
	The questions in this project are deliberately formulated very open and leave you a lot of choice. In fact some of them are actual research tasks (in the sense that we genuinely don't know the answer).

	As a result some tasks ask a lot from you and can be time consuming. Coordinate within your group, but also speak with your other classmates and exchange ideas.

	Furthermore, we will not penalise you on making "wrong choices" if you provide a rationale for your decisions and if your rationale is reasonable. Some techniques required go  beyond what we discussed in class. This is what the exercises sessions are for. Feel free to make use of the TA to give you tips and help you explore the project.
"""

# ╔═╡ 9c630c72-27fb-4d46-a1fa-44802f12553d
begin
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
end

# ╔═╡ 4bd0d4f5-de56-4a8e-9c4d-36004073c411
md"""
Let's look first at the experimental structure. As the experimental values
we take the parameters from [Aimi et al., J. Ceram. Soc. Jpn. **129**, 73 (2021)](https://doi.org/10.2109/jcersj2.20147), which can be found in the [Crystallography Open Database](https://www.crystallography.net/cod/1559964.html). We collect these into a `ComponentVector`. For the sake of this notebook you can assume that the absolute error in these experimental values is `0.005` for each parameter[^1]
"""

# ╔═╡ a48ace23-d7e9-416d-bfac-ab3f636e0cd8
p_experiment = let
	a_exp = 3.99048u"Å"
	c_exp = 4.02303u"Å"

	ComponentVector(
		a        = austrip(a_exp),  # We use atomic units in this notebook
		c_over_a = c_exp / a_exp,
		z_Ti     =  0.522,
		z_O1     =  0.979,
		z_O2     =  0.488,
	)
end

# ╔═╡ 9e431fe5-7b7c-4217-bbf3-861f3f6a0a2a
md"""
[^1]: In reality it's a little less and the dependency of the errors is more involved, but we ignore this here.
"""

# ╔═╡ a78e1830-f205-4f7b-9d68-3d183af311ae
batio3_tetragonal(p_experiment)

# ╔═╡ 52f0babb-6ed4-4687-a2ed-27cb777a9482
md"""
We want to proceed to compute the band structure of BaTiO3. In typical calculations this proceeds in two steps as outlined below.
"""

# ╔═╡ 490f6e59-e04a-44a1-9625-520a3929d57e
md"""
### Step 1: Relax the geometry

Depending on the DFT functional chosen, the minimal geometry will be different to the experimental parameters. Using the experimental parameters directly for the band structure computation can sometimes lead to artifacts in the predicted properties. 
Before we can actually compute the band structure we therefore need to relax the geometry.
"""

# ╔═╡ d3ec45b6-c8bf-4d40-9131-84d9a9653601
md"""
#### Numerical parameters
We first choose a set of model and numerical parameters for this notebook:
"""

# ╔═╡ 849bc196-89e0-4cf8-856d-a0943792657c
begin
	# Model choice
	pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")

	functionals = PBE()
end;

# ╔═╡ e11b06bb-0c75-49df-9985-1c555d771946
begin 
	# Numerical parameters choice
	Ecut  = 10
	kgrid = MonkhorstPack(2, 2, 2)
end;

# ╔═╡ c089aa93-91ab-41fe-84d9-759222d12cb3
md"""
#### Geometry relaxation function

The below defines a function, that given some numerical and modelling parameters as well as BaTiO3 structure parameters runs a DFT computation and returns both the total energy and the gradient of the energy with respect to the structural parameters.

Notice, that we use some temperature even though BaTiO3 is an insulator. This often helps during geometry optimisation to avoid numerical issues in the SCF, which is why it is done.

Furthermore, by default for lattice optimization we use a [modified kinetic energy](https://docs.dftk.org/stable/examples/energy_cutoff_smearing/) (`kinetic_blowup=BlowupCHV()`), which smoothly increases the kinetic energy of plane waves close to `Ecut` and regularizes the energy across discontinuities coming from basis size changes during lattice optimization. This helps the optimizer especially at low Ecut, but also changes the bias of the result at low Ecut.
"""

# ╔═╡ e9a5d384-7e2d-45a2-ac08-a34eaae18078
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

# ╔═╡ d531968e-04a2-4f9b-a1c8-1be62018bf30
function batio3_energy_and_gradient(p::ComponentVector;
        Ecut, kgrid, functionals, pseudopotentials, tol=1e-8,                     verbose=true, kinetic_blowup=BlowupCHV(), return_scfres=false)
    
    system = batio3_tetragonal(p)

    model  = model_DFT(system; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3, kinetic_blowup)
    basis  = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    response = ResponseOptions(; verbose)
    scfres = self_consistent_field(basis; tol, callback, response)
    scfres.converged || error("SCF not converged (Ecut=$Ecut, kgrid=$kgrid)")

    result = batio3_energy_and_gradient_from_scfres(scfres, p)
    return return_scfres ? (; result..., scfres) : result
end

# ╔═╡ a578c81c-8e47-4b25-8017-ef694cd1b13d
md"""
Finally we need an algorithm to relax the geometry of the system. We provide two algorithms based on `Optim`. `relax_batio3_a` relaxing only the `a` parameter, keeping all others fixed and `relax_batio3_full` doing the full relaxation in all five parameters. The latter is numerically more involved.
"""

# ╔═╡ 4376cf04-2c93-4f3f-a89f-2defe163078a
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

# ╔═╡ 15e29343-30f6-4d68-bfa3-d14283985a25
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

# ╔═╡ 283a97c9-8975-4807-9b5c-c303f4a830b8
md"""
#### Minimal-energy geometry

In an actual application we would now run `relax_batio3_full` to relax the full geometry. Here, we will stick to only running `relax_batio3_a` to save computational cost.
"""

# ╔═╡ e06f1089-56fe-409d-bd87-beb9895add85
mingeo = relax_batio3_a(p_experiment; Ecut, kgrid, pseudopotentials, functionals)

# ╔═╡ f724b839-2d27-45aa-a251-27462124de7f
relaxed = batio3_tetragonal(; mingeo.p...)

# ╔═╡ 6a8103d6-e38b-4fe1-91bf-9b312c848ccd
md"""
### Step 2: Compute the band structure

Based on the relaxed geometry, we now compute the band structure. As in the geometry optimisation we use a small temperature. This makes the SCF robust.
"""

# ╔═╡ 2376a93f-1472-41ca-a867-6e3c52f653a0
model  = model_DFT(relaxed; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3);

# ╔═╡ 09740792-4a26-4743-9215-c3ec0fea0dd8
basis  = PlaneWaveBasis(model; Ecut, kgrid)

# ╔═╡ 9bffe37b-6322-475e-87ba-f9a7a58adeb3
scfres = self_consistent_field(basis; tol=1e-8);

# ╔═╡ d9f5b2cd-056d-44ce-9d06-e1a3a408258c
begin
	# Decrease kline_density to 15 to speed up computations
	bands = compute_bands(scfres, kline_density=25)
	plot_bandstructure(bands)
end

# ╔═╡ 2bc36bfb-1b8e-402a-b6a4-93adf89cdc15
md"""
## Part 1: Parameter choices and their impact

The above band structure looks very rough and much less smooth than most of the band structures we have seen before. The reason for this is that the employed numerical parameters `Ecut` and `kgrid` are very rough and far from numerically converged.
"""

# ╔═╡ 8020dfc7-c8dd-43d1-8f4c-09a3515b5036
md"""
!!! warning "Task 1.1: Numerical parameters for the SCF"
	In this first task you investigate the impact of the chosen cutoff `Ecut` and the chosen k-point grid `kgrid` on the result. As you vary these parameters investigate the convergence of:
	- the **total energy per atom**,
	- the band **eigenvalues at the $Γ$ point**, which can be read out already from `scfres.eigenvalues[1]` as the $Γ$ point is at the first index of the k-grid and `compute_bands` can be skipped here. Since band energies may include an arbitrary shift, consider the convergence of the differences `scfres.eigenvalues[1] .- scfres.eigenvalues[1][n_occ]`, where `n_occ = model.n_electrons ÷ 2` is the index of the highest occupied eigenvalue.
	Investigate the behaviour of these quantities for multiple DFT functional choices (**LDA**, **PBE** and **r2SCAN**, see details below). Comment on the behaviour.

	Typical accuracy requirements are a total energy converged to about **$10^{-5}$ Hartree per atom** and band eigenvalues converged to about **$10^{-4}$ Hartree**. For each functional suggest values that achieve this. We use these as the **converged numerical parameters** throughout this project.

	Furthermore consider `Ecut=30` and `kgrid=(4, 4, 4)` to be the **rough numerical parameters**. What is the error at this level for each of the functionals ?
"""

# ╔═╡ 2ad7eceb-052b-4d2c-b6b5-9a6ab92b0d79
begin
    # create hyperparameter grid for the functionals
    functional_grid = (
        LDA = (functionals = LDA(),
               pseudopotentials = PseudoFamily("dojo.nc.sr.lda.v0_4_1.standard.upf")),
        PBE = (functionals = PBE(),
               pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")),
        r2SCAN = (functionals = r2SCAN(),
                  pseudopotentials = Dict(
                        :Ba => "pseudos/Ba_v1.upf",
                        :Ti => "pseudos/Ti_v1.upf",
                        :O  => "pseudos/O_v2.upf")))
    
    Ecut_grid = [10, 20, 30, 40, 50, 60, 70]
    
    kpoints_param_grid = [MonkhorstPack(i, i, i) for i in 2:8]
end

# ╔═╡ bb946a3d-be84-4fbd-8b96-30cd51f937e6
begin
	E_per_atom_tol = 1e-5
	band_eigenv_tol = 1e-4
	scf_tol = 1e-8
	
	structure_exp = batio3_tetragonal(p_experiment)
end

# ╔═╡ 4c69cc97-8393-4e92-967c-a1d2b7b789a4
# function that runs one SCF calculation for a given set of parameters
# ; separates positional args from keyword args
function run_param_case(; structure, Ecut, kgrid, functionals, pseudopotential, scf_tol, verbose=true)
    
	model = model_DFT(structure; functionals, pseudopotentials=pseudopotential,
                      smearing=Smearing.Gaussian(), temperature=1e-3)

	basis = PlaneWaveBasis(model; Ecut, kgrid)
    callback = verbose ? ScfDefaultCallback() : identity
    scfres = self_consistent_field(basis; tol=scf_tol, callback)
    scfres.converged || error("SCF not converged: Ecut=$Ecut, kgrid=$kgrid")

    # number of occupied bands
    n_occ = model.n_electrons ÷ 2
    λΓ = scfres.eigenvalues[1]

    # 5 atmos per cell
    E_per_atom = scfres.energies.total / 5
    norm_band_e= λΓ .- λΓ[n_occ]

    (; Ecut, kgrid, E_per_atom, norm_band_e)
end

# ╔═╡ e76c03eb-5790-4846-9ed5-ee03785e7763
begin
    results_dir = "scf_grid_results"
    mkpath(results_dir)
    grid_results = NamedTuple[]

    for (name, config) in pairs(functional_grid)
        # compact syntax for two nested loops
        for Ecut in Ecut_grid, (i, kgrid) in enumerate(kpoints_param_grid)
            # create a separate file for each config
            nk = i + 1
            path = joinpath(results_dir, "$(name)_E$(Ecut)_k$(nk).jls")

            # check if calculation already exists (in case of rerunning)
            if isfile(path)
                result = deserialize(path)
            else
                @info "Running SCF" name Ecut nk

                # try catch structure allows calculations to continue even if one of them fails
                try
                    case = run_param_case(;
                        structure=structure_exp,
                        Ecut,
                        kgrid,
                        config.functionals,
                        pseudopotential=config.pseudopotentials,
                        scf_tol,
                        verbose=true
                    )

                    result = (; functional=String(name), nk, case...)

                    # save after each successful calculation
                    serialize(path * ".tmp", result)
                    mv(path * ".tmp", path; force=true)
                
                catch err
                    if err isa ErrorException && startswith(err.msg, "SCF not converged")
                        @warn "SCF not converged" name Ecut nk
                        continue
                    else
                        rethrow()
                    end
                end
            end

            push!(grid_results, result)
        end
    end

    grid_results
end

# ╔═╡ 61c333b4-891c-4716-a814-9ea3be4d1f08
begin
    PBE_results = filter(r -> r.functional == "PBE", grid_results)
    LDA_results = filter(r -> r.functional == "LDA", grid_results)
    r2SCAN_results = filter(r -> r.functional == "r2SCAN", grid_results)

    function plot_convergence(results, name)
    
        tol_E = 1e-5
    
        # reference energy at the finest grid
        E_ref = only(filter(r -> r.Ecut == 70 && r.nk == 8, results)).E_per_atom
    
        # compute energy errors
        errors = fill(NaN, length(kpoints_param_grid), length(Ecut_grid))
    
        for r in results
            i = r.nk - 1
            j = Int(r.Ecut / 10)
            errors[i, j] = abs(r.E_per_atom - E_ref)
        end
    
        log_errors = log10.(max.(errors, 1e-12))
    
        p = heatmap(
            Ecut_grid, 2:8, log_errors,
            c = :inferno,
            clims = (-12, 0),
            xlabel = "Ecut (Ha)",
            ylabel = "k-point grid",
            title = name,
            xticks = Ecut_grid,
            yticks = 2:8,
            colorbar_title = "\nlog₁₀(error [Ha/atom])",
            size = (900, 600),
    
            # fonts
            titlefont = font(18, :bold),
            guidefontsize = 14,
            tickfontsize = 12,
            colorbar_titlefontsize = 15,
            colorbar_tickfontsize = 12,
    
            # spacing
            top_margin = 0Plots.mm,
            bottom_margin = 10Plots.mm,
            left_margin = 10Plots.mm,
            right_margin = 10Plots.mm
        )
    
        # black outlines for converged cells
        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            if !isnan(errors[i, j]) && errors[i, j] <= tol_E
                x = Ecut_grid[j]
                y = i + 1
    
                plot!(
                    p,
                    [x - 5, x + 5, x + 5, x - 5, x - 5],
                    [y - 0.5, y - 0.5, y + 0.5, y + 0.5, y - 0.5],
                    color = :black,
                    lw = 2,
                    label = false
                )
            end
        end

        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            isnan(errors[i, j]) && continue
            txtcol = log_errors[i, j] < -6 ? :white : :black
            annotate!(p, Ecut_grid[j], i + 1, text(@sprintf("%.0e", errors[i, j]),         11, txtcol))
        end
    
        return p
    end
end

# ╔═╡ 5d7a742b-a14c-4966-b4b9-e069214ea95b
begin
	plot_convergence(PBE_results, "PBE")
end

# ╔═╡ aaf5a095-d6fd-43c1-a598-8153b27e7296
begin
	plot_convergence(LDA_results, "LDA")
end

# ╔═╡ 4eb9a4d8-060d-4f76-8a15-7f5bba172d87
begin
	plot_convergence(r2SCAN_results, "r2SCAN")
end

# ╔═╡ 97552ab6-d967-48c6-94eb-09d5ebc5e4fa
begin
    function plot_band_convergence(results, name)

        tol_band = 1e-4

        # get reference at the finest grid
        band_ref = only(filter(r -> r.Ecut == 70 && r.nk == 8, results)).norm_band_e

        # compute band-energy norm errors
        errors = fill(NaN, length(kpoints_param_grid), length(Ecut_grid))

        for r in results
            i = r.nk - 1
            j = Int(r.Ecut / 10)
            errors[i, j] = norm(r.norm_band_e - band_ref)
        end

        log_errors = log10.(max.(errors, 1e-12))

        p = heatmap(
            Ecut_grid, 2:8, log_errors,
            c = :inferno,
            clims = (-12, 0),
            xlabel = "Ecut (Ha)",
            ylabel = "k-point grid",
            title = name,
            xticks = Ecut_grid,
            yticks = 2:8,
            colorbar_title = "\nlog₁₀(error [Ha])",
            size = (900, 600),

            # fonts
            titlefont = font(18, :bold),
            guidefontsize = 14,
            tickfontsize = 12,
            colorbar_titlefontsize = 15,
            colorbar_tickfontsize = 12,

            # spacing
            top_margin = 0Plots.mm,
            bottom_margin = 10Plots.mm,
            left_margin = 10Plots.mm,
            right_margin = 10Plots.mm
        )

        # black outlines for converged cells
        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            if !isnan(errors[i, j]) && errors[i, j] <= tol_band
                x = Ecut_grid[j]
                y = i + 1

                plot!(
                    p,
                    [x-5, x+5, x+5, x-5, x-5],
                    [y-0.5, y-0.5, y+0.5, y+0.5, y-0.5],
                    color = :black,
                    lw = 2,
                    label = false
                )
            end
        end

        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            isnan(errors[i, j]) && continue
            txtcol = log_errors[i, j] < -6 ? :white : :black
            annotate!(p, Ecut_grid[j], i + 1, text(@sprintf("%.0e", errors[i, j]),         11, txtcol))
        end

        return p
    end
end

# ╔═╡ a42f15be-25cc-41fa-9e4b-0742ff27eb40
begin
	plot_band_convergence(PBE_results, "PBE")
end

# ╔═╡ 29f72418-3b3b-4aea-bbc5-d8c17b9c47b5
begin
	plot_band_convergence(LDA_results, "LDA")
end

# ╔═╡ dc502e74-54ea-4259-a3af-3f3d05dc3e6f
begin
	plot_band_convergence(r2SCAN_results, "r2SCAN")
end

# ╔═╡ 6ff6066c-54a2-41b7-8e09-d80f81c7a522
md"""
!!! tip "Answer: Taks 1.1"
    **Setup**

    We ran SCF calculations for BaTiO₃ at the experimental geometry with LDA, PBE and r2SCAN, for cutoffs from 10 to 70 Ha and k-grids from 2×2×2 to 8×8×8. Errors are measured against the finest calculation (Ecut = 70 Ha, 8×8×8), for both the total energy per atom, and for the band energies at Γ measured relative to the highest occupied band.


    **How do the energy and band energies converge?**

    Up to 30 Ha the cutoff error dominates, a k-grid finer than 3×3×3 does not reduce the error. From 40 Ha on, the k-grid becomes the limit, and a fine k-grid is needed to go below 1e-5 Ha/atom. The band energies are more sensitive to the k-grid than the total energy. LDA and PBE behave almost identically. r2SCAN converges more slowly and less smoothly with the cutoff, and its band energies need at least 60 Ha.


    **How do the energy and band energies converge for different functionals?**

    The functionals are approximations of the exchange-correlation term ``E_{\text{xc}}`` in the Kohn-Sham equations. They account for the quantum many-body effects, namely exchange, which accounts for the Pauli exclusion keeping same-spin electrons apart (and removes the spurious self-repulsion of each electron), correlation, which accounts for the correlated electron motion, as the position of one electron affects the positions of the others, and the kinetic energy correction, which accounts for the difference in kinetic energy of interacting electrons compared to independent ones.

    LDA (local density approximation), at each point it takes the electronic density ρ(r) and approximates ``E_{\text{xc}}`` as if the system was a uniform electron gas with exactly this density The total ``E_{\text{xc}}`` is then the integral over all r. However, since real materials are non-uniform, it systematically overbinds, giving lattice constants that are slightly too small.

    PBE (Perdew–Burke–Ernzerhof), a GGA (generalised gradient approximation), uses ∇ρ(r) in addition to ρ(r), so it can account for changes in the electronic density. It is slightly more expensive (and usually more accurate) than LDA, but in our experiments the run times of the two were comparable. PBE tends to overcorrect LDA's overbinding, giving slightly too large lattice constants, which for BaTiO₃ exaggerates the tetragonal distortion (along the vertical axis, c).

    r2SCAN, a meta-GGA, additionally uses the kinetic energy density, built from the gradients of the orbitals themselves. This typically achieves higher accuracy, yet needs a substantially higher Ecut, since derivatives amplify the short-wavelength (high-frequency) components of the orbitals, which require more plane waves to represent. Its energy is also more sensitive to small errors in these quantities, which might explain its slower and less smooth convergence in our results.


    **Converged parameters**

    For all three functionals we set the converged parameters as Ecut = 60 Ha with a 5×5×5 k-grid:

    | Functional | Energy error (Ha/atom) | Band error (Ha) |
    |:--|:--:|:--:|
    | LDA    | 8.1e-6 | 8.5e-5 |
    | PBE    | 8.3e-6 | 8.7e-5 |
    | r2SCAN | 8.8e-6 | 8.5e-5 |

    The band errors are close to the 1e-4 target. A 6×6×6 k-grid would bring them down to about 2e-5 Ha in case more margin was needed.


    **Error at the rough parameters**

    For the sake of comparison, we take coarse parameters to be Ecut = 30 Ha, and k-points 4×4×4. With these settings, for all three functionals the error is about 3e-3 Ha/atom in the energy and 4e-3 Ha in the band energies. That is two orders of magnitude above the targets, and it comes almost entirely from the low cutoff.


    **Limitations**

    The reference (70 Ha, 8×8×8) calculation is not exact, so errors close to it look smaller than they really are. The differences between the reference and its neighbouring calculations are a few 1e-6, below both targets, so the suggested parameters still hold. A stricter check would require a larger reference calculation.


    **References**

    [1] Y. Zhang, J. Sun, J. P. Perdew, X. Wu, *Comparative first-principles studies of prototypical ferroelectric materials by LDA, GGA, and SCAN meta-GGA*, Phys. Rev. B **96**, 035143 (2017). [doi:10.1103/PhysRevB.96.035143](https://doi.org/10.1103/PhysRevB.96.035143)
"""

# ╔═╡ 7653c7b4-3dd4-4c04-82e1-b31a684e78d0
md"""
!!! warning "Task 1.2: Numerical parameters for the geometry optimisation"
	Consider the geometry optimisation step 1.

	By optimising the geometry using different parameters (different functionals, cutoffs, $k$-point grids), starting each time from the experimental structure, investigate the numerical parameters required to converge the minimal geometry for each functional to experimental accuracy, i.e. absolute error in the structural parameters less than `0.005` in the units we use (atomic units or dimensionless).

	What is the error against experiment? What error dominates? How do your obtained cutoffs and kgrid parameters compare to the converged and rough numerical parameters found in Task 1.1 ?
"""

# ╔═╡ d2f38c77-8125-4174-ac01-6285ccc29873
function run_geom_case(; Ecut, kgrid, functionals, pseudopotential,
                       scf_tol, verbose=true)

    result = relax_batio3_a(
        copy(p_experiment);
        Ecut, kgrid, functionals,
        pseudopotentials=pseudopotential,
        scf_tol,
        scf_verbose=false,
        optim_tol=1e-4,
        optim_verbose=verbose
    )

    (; Ecut, kgrid,
       a_opt=result.p.a,
       converged=Optim.converged(result.optim_result),
       iterations=Optim.iterations(result.optim_result))
end

# ╔═╡ 0674b590-e0b2-4aeb-839d-c45efb38f6fb
begin
    geom_tol = 0.005
    results_dir_geo = "geom_grid_results"
    mkpath(results_dir_geo)
    geom_results = NamedTuple[]
    
    for (name, config) in pairs(functional_grid)
        for Ecut in Ecut_grid, (i, kgrid) in enumerate(kpoints_param_grid)
    
            nk = i + 1
            path = joinpath(results_dir_geo, "$(name)_E$(Ecut)_k$(nk).jls")
    
            if isfile(path)
                result = deserialize(path)
            else
                @info "Running geometry optimisation" name Ecut nk
    
                try
                    case = run_geom_case(;
                        Ecut,
                        kgrid,
                        functionals=config.functionals,
                        pseudopotential=config.pseudopotentials,
                        scf_tol,
                        verbose=true
                    )
                    
                    result = (; functional=String(name), nk, case...,
                    status=case.converged ? "converged" : "optim_failed")
    
                    serialize(path * ".tmp", result)
                    mv(path * ".tmp", path; force=true)
    
                catch err
                    @warn "Geometry optimisation failed" name Ecut nk exception=(err, catch_backtrace())
                    continue
                end
            end
    
            push!(geom_results, result)
        end
    end
    
    geom_results
end

# ╔═╡ c9756bba-9838-4d4a-9d60-0a8bead8d19d
begin
PBE_results_geo = filter(r -> r.functional == "PBE", geom_results)
LDA_results_geo = filter(r -> r.functional == "LDA", geom_results)
r2SCAN_results_geo = filter(r -> r.functional == "r2SCAN", geom_results)

function plot_geom_convergence(results, name)

    # reference geometry at the finest grid
    a_ref = only(filter(r -> r.Ecut == 70 && r.nk == 8, results)).a_opt

    # compute geometry errors
    errors = fill(NaN, length(kpoints_param_grid), length(Ecut_grid))

    for r in results
        if r.converged && !ismissing(r.a_opt)
            i = r.nk - 1
            j = Int(r.Ecut / 10)
            errors[i, j] = abs(r.a_opt - a_ref)
        end
    end

    log_errors = log10.(max.(errors, 1e-12))

    p = heatmap(
        Ecut_grid, 2:8, log_errors,
        c = :inferno,
        clims = (-12, 0),
        xlabel = "Ecut (Ha)",
        ylabel = "k-point grid",
        title = name,
        xticks = Ecut_grid,
        yticks = 2:8,
        colorbar_title = "\nlog₁₀(error in a)",
        size = (900, 600),
        grid = false,

        titlefont = font(18, :bold),
        guidefontsize = 14,
        tickfontsize = 12,
        colorbar_titlefontsize = 15,
        colorbar_tickfontsize = 12,

        top_margin = 0Plots.mm,
        bottom_margin = 10Plots.mm,
        left_margin = 10Plots.mm,
        right_margin = 10Plots.mm
    )

    # black outlines for converged cells
    for i in 1:size(errors, 1), j in 1:size(errors, 2)
        if !isnan(errors[i, j]) && errors[i, j] < geom_tol
            x = Ecut_grid[j]
            y = i + 1

            plot!(
                p,
                [x - 5, x + 5, x + 5, x - 5, x - 5],
                [y - 0.5, y - 0.5, y + 0.5, y + 0.5, y - 0.5],
                color = :black,
                lw = 2,
                label = false
            )
        end
    end

    for i in 1:size(errors, 1), j in 1:size(errors, 2)
        isnan(errors[i, j]) && continue
        txtcol = log_errors[i, j] < -6 ? :white : :black
        annotate!(p, Ecut_grid[j], i + 1, text(@sprintf("%.0e", errors[i, j]),         11, txtcol))
    end

    return p
end
end

# ╔═╡ 0f6a7c8c-353d-455c-8e5c-e5c9751b36f9
p_LDA = plot_geom_convergence(LDA_results_geo, "LDA")

# ╔═╡ bc6e8cf1-7616-4fc5-95d9-15d03728f08f
p_PBE = plot_geom_convergence(PBE_results_geo, "PBE")

# ╔═╡ f2da724c-9a35-4845-8873-b9f8eaab33f7
p_r2SCAN = plot_geom_convergence(r2SCAN_results_geo, "r2SCAN")

# ╔═╡ c552431d-73ce-4e22-ac83-ff0b599b5c10
function run_full_geom_case(; Ecut, kgrid, functionals, pseudopotential, scf_tol, verbose=true)

    t0 = time()

    result = relax_batio3_full(
        copy(p_experiment);
        Ecut, kgrid, functionals,
        pseudopotentials=pseudopotential,
        scf_tol,
        scf_verbose=false,
        optim_tol=1e-4,
        optim_verbose=verbose
    )

    elapsed_time = time() - t0

    (; Ecut, kgrid,
       p_opt=result.p,
       energy=Optim.minimum(result.optim_result),
       converged=Optim.converged(result.optim_result),
       iterations=Optim.iterations(result.optim_result),
       elapsed_time)
end

# ╔═╡ 37a8f564-1d7f-4b31-a8da-1dbaa84daf36
begin
    run_missing_full = false
    results_dir_full = "full_geom_grid_results"
    mkpath(results_dir_full)
    full_geom_results = NamedTuple[]

    for (name, config) in pairs(functional_grid)
        for (i, kgrid) in enumerate(kpoints_param_grid)

            nk = i + 1
            nk < 3 && continue
            nk > 6 && continue

            recent = NamedTuple[]

            for Ecut in Ecut_grid
                Ecut < 20 && continue

                path = joinpath(results_dir_full, "$(name)_E$(Ecut)_k$(nk).jls")

                if isfile(path)
                    result = deserialize(path)
                elseif !run_missing_full
                    continue
                    
                else
                    @info "Running full geometry optimisation" name Ecut nk

                    t0 = time()

                    result = try
                    case = run_full_geom_case(;
                    Ecut,
                    kgrid,
                    functionals=config.functionals,
                    pseudopotential=config.pseudopotentials,
                    scf_tol,
                    verbose=true)

                    (; functional=String(name), nk, case...,
                       status=case.converged ? "converged" : "optim_failed")

                    catch err
                        err isa InterruptException && rethrow()

                        @warn "Geometry optimisation failed" name Ecut nk exception=(err, catch_backtrace())

                    (; functional=String(name), Ecut, kgrid, nk,
                       p_opt=missing,
                       energy=missing,
                       converged=false,
                       iterations=missing,
                       elapsed_time=time()-t0,
                       status="exception",
                       error=sprint(showerror, err))
                    end

                    serialize(path * ".tmp", result)
                    mv(path * ".tmp", path; force=true)
                end

                push!(full_geom_results, result)
                push!(recent, result)
                length(recent) > 4 && popfirst!(recent)

                # Three consecutive geometries compared to the fourth
                if length(recent) == 4 &&
                   all(r -> r.converged && !ismissing(r.p_opt), recent) &&
                   all(maximum(abs.(r.p_opt - recent[end].p_opt)) < geom_tol
                       for r in recent[1:3])

                    @info "Cutoff convergence reached" name nk Ecut
                    break
                end
            end
        end
    end

    full_geom_results
end

# ╔═╡ 1eb0dc48-fec8-4431-a4f6-a35b929e9ff9
begin
    PBE_results_full = filter(r -> r.functional == "PBE", full_geom_results)
    LDA_results_full = filter(r -> r.functional == "LDA", full_geom_results)
    r2SCAN_results_full = filter(r -> r.functional == "r2SCAN", full_geom_results)
    
    function plot_full_geom_convergence(results, name)
        ok = filter(r -> r.converged && !ismissing(r.p_opt), results)
    
        # reference: finest converged point available (largest k, then Ecut)
        p_ref = argmax(r -> (r.nk, r.Ecut), ok).p_opt
    
        errors = fill(NaN, length(kpoints_param_grid), length(Ecut_grid))
        for r in ok
            i = r.nk - 1
            j = Int(r.Ecut / 10)
            errors[i, j] = maximum(abs.(r.p_opt - p_ref))
        end
    
        log_errors = log10.(max.(errors, 1e-12))
    
        p = heatmap(
            Ecut_grid, 2:8, log_errors,
            c = :inferno, clims = (-12, 0),
            xlabel = "Ecut (Ha)", ylabel = "k-point grid", title = name,
            xticks = Ecut_grid, yticks = 2:8,
            colorbar_title = "\nlog₁₀(max error in p)",
            size = (900, 600), grid = false,
            titlefont = font(18, :bold), guidefontsize = 14, tickfontsize = 12,
            colorbar_titlefontsize = 15, colorbar_tickfontsize = 12,
            top_margin = 0Plots.mm, bottom_margin = 10Plots.mm,
            left_margin = 10Plots.mm, right_margin = 10Plots.mm
        )
    
        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            if !isnan(errors[i, j]) && errors[i, j] < geom_tol
                x = Ecut_grid[j]; y = i + 1
                plot!(p, [x-5, x+5, x+5, x-5, x-5], [y-0.5, y-0.5, y+0.5, y+0.5, y-0.5],
                      color = :black, lw = 2, label = false)
            end
        end

        for i in 1:size(errors, 1), j in 1:size(errors, 2)
            isnan(errors[i, j]) && continue
            txtcol = log_errors[i, j] < -6 ? :white : :black
            annotate!(p, Ecut_grid[j], i + 1, text(@sprintf("%.0e", errors[i, j]),         11, txtcol))
        end
        
        return p
    end
end

# ╔═╡ cca24193-78d3-47df-a6a0-a3498f2e886e
p_LDA_full = plot_full_geom_convergence(LDA_results_full, "LDA")

# ╔═╡ 38b11217-8d64-43bb-bf48-ce25a1c3f175
p_PBE_full = plot_full_geom_convergence(PBE_results_full, "PBE")

# ╔═╡ 5d3e7e23-429b-46ad-84cf-4b6ab5302298
p_r2SCAN_full = plot_full_geom_convergence(r2SCAN_results_full, "r2SCAN")

# ╔═╡ 92e02be6-19dd-4c33-982d-cf353a2552b1
only(filter(r -> r.Ecut == 60 && r.nk == 5, PBE_results_full)).p_opt

# ╔═╡ 0fef2253-5875-4294-b717-484725e13baa
md"""
!!! tip "Answer: Task 1.2"
    **Setup**

    We relaxed the geometry of BaTiO₃ with LDA, PBE and r2SCAN, starting each relaxation from the experimental structure. First only the lattice constant a was optimised (Ecut 10–70 Ha, k-grids 2×2×2 to 8×8×8, reference at 70 Ha and 8×8×8). Then all five parameters were optimised (a, c/a, zTi, zO1, zO2) for k-grids 3×3×3 to 6×6×6, increasing Ecut from 20 Ha in steps of 10 Ha until the structure stopped changing (until the three previous geometries all differed from the current one by less than 0.005 in every parameter). The geometry counts as converged when the largest change in any parameter is below 0.005. As is the notebook default for lattice optimisation, the modified kinetic energy (BlowupCHV) was switched on.


    **How does the geometry converge with Ecut and k-grid?**

    For the lattice constant (a) only, the cutoff error dominates up to 30 Ha (at 20 Ha the error is still about 0.01 bohr for PBE and r2SCAN). The 2×2×2 grid never converges (error about 0.027 bohr at any cutoff), but from 3×3×3 on the k-grid barely makes a difference. The error drops below 0.005 from 30 Ha (for LDA with at least 4×4×4), so the rough setting (30 Ha, 4×4×4) is already sufficient for a only. Seven r2SCAN runs failed, all at 10 Ha or with a 2×2×2 grid.

    For the full relaxation the k-grid becomes the limiting factor, while the cutoff converges already at 40 Ha (LDA) and 30 Ha (PBE). Compared to 6×6×6, the 3×3×3 and 4×4×4 grids are above the tolerance, and 5×5×5 is the smallest grid that works (difference about 0.0015). For r2SCAN only a few points are available, due to long computation time.


    **Which parameters are needed for a converged geometry?**

    The cheapest settings for which the geometry is within the 0.005 tolerance:

    | Functional | Lattice constant (a) | Full relaxation |
    |:--|:--:|:--:|
    | LDA    | 30 Ha, 4×4×4 | 40 Ha, 5×5×5  |
    | PBE    | 30 Ha, 3×3×3 | 30 Ha, 5×5×5  |
    | r2SCAN | 30 Ha, 3×3×3 | not completed |

    For r2SCAN, the full relaxations on the 5×5×5 and 6×6×6 grids are still running on the cluster, and only the 3×3×3 grid and two 4×4×4 points are available so far.


      **How do these compare with the SCF parameters from Task 1.1?**

    The geometry needs a lower cutoff than the energies (30–40 Ha instead of 60 Ha), since the 0.005 tolerance on the geometry is less strict than 1e-5 Ha/atom on the energy, but it needs the same k-grid (5×5×5). The rough setting (30 Ha, 4×4×4) is therefore sufficient for the lattice constant alone, but not for the full relaxation, where the 4×4×4 grid is too coarse.


    **How do the functionals compare with experiment?**

    | Functional | a     | c/a |
    |:--|:--:|:--:|
    | Experiment | 7.541 | 1.008 |
    | LDA        | 7.426 | 1.012 |
    | PBE        | 7.533 | 1.056 |

    LDA underestimates the lattice constant by about 1.5%, which is expected from its tendency to overbind, but it still gives a c/a close to experiment. PBE gives a lattice constant close to experiment, but overestimates the elongation along c, and its atomic positions also deviate more, which is in agreement with the characteristics of the functionals.

    **Which error dominates?**

    The error coming from the functional is much larger than the discretisation error. LDA's lattice constant is off by 0.115 bohr and PBE's c/a by 0.048, which is 10–25 times the 0.005 tolerance we converged to. Refining Ecut or the k-grid further would therefore not bring the results closer to experiment, and the choice of functional matters far more than the numerical parameters.

    **Limitations**

    For the full relaxation there is no calculation at (70 Ha, 8×8×8), so each functional is compared only with its finest converged point (6×6×6), which is itself not exact. Moreover, the r2SCAN full relaxations are incomplete due to time constraints.
"""

# ╔═╡ 0628298f-2755-4be3-9d80-10ffd862f4c6
md"""
#### Details on the DFT functional choices

In this part we ask you to investigate three DFT functional choices, characterised by the following three settings of pseudopotentials and functional. To use them set the respective keyword arguments in a call `model_DFT(system; functionals, pseudopotentials, smearing=Smearing.Gaussian(), temperature=1e-3)` where `system` is the result of calling `batio3_tetragonal`
"""

# ╔═╡ bd40d8f5-4376-4c55-a6a0-5ba87a42518a
let
	# LDA model
	
	pseudopotentials = PseudoFamily("dojo.nc.sr.lda.v0_4_1.standard.upf")
	functionals = LDA()
end;

# ╔═╡ 551581a6-1e93-4e7b-9dd9-097aa753d702
let
	# PBE model
	
	pseudopotentials = PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf")
	functionals = PBE()
end;

# ╔═╡ e431bf8e-7cde-4a09-8e4a-089d635bfea4
let
	# r2SCAN model
	
	# This uses pseudopotentials that are not yet part of any PseudoFamily.
	# When running this notebook for the first time on your computer they are
	# automatically downloaded to the `pseudos` subfolder.
	pseudopotentials = Dict(
	    :Ba => "pseudos/Ba_v1.upf",
	    :Ti => "pseudos/Ti_v1.upf",
	    :O => "pseudos/O_v2.upf",
	)
	functionals = r2SCAN()
end;

# ╔═╡ 6d7c5cb5-8951-4148-854c-23a68a565fe9
begin
	# Download the pseudopotentials we require for r2SCAN
	
	RobustLocalResource("https://raw.githubusercontent.com/epfl-matmat/supporting-mgga-addfpt/245826609147e4e605e9dc9166ae892edba71c9d/scripts/results2_response_properties/BaTiO3_r2scan01/pseudos/Ba_v1.upf", "pseudos/Ba_v1.upf")
	RobustLocalResource("https://raw.githubusercontent.com/epfl-matmat/supporting-mgga-addfpt/245826609147e4e605e9dc9166ae892edba71c9d/scripts/results2_response_properties/BaTiO3_r2scan01/pseudos/Ti_v1.upf", "pseudos/Ti_v1.upf")
	RobustLocalResource("https://raw.githubusercontent.com/epfl-matmat/supporting-mgga-addfpt/245826609147e4e605e9dc9166ae892edba71c9d/scripts/results2_response_properties/BaTiO3_r2scan01/pseudos/O_v2.upf", "pseudos/O_v2.upf")
end

# ╔═╡ 82f11096-2fff-4ecf-b8fd-b514474c793c
md"""
#### Further tips
- Use `relax_batio3_a` for testing as it converges much faster. Only when you have a rough idea of the range of numerical parameters consider `relax_batio3_full`.
- For most of this notebook we will not consider the dependency of results on the SCF tolerance (i.e. the `scf_tol` parameter of `relax_batio3_full` or the `tol` parameter of `self_consistent_field`). However, when considering convergence with respect to `Ecut` and `kgrid` one needs to make sure that these tolerances are sufficiently small. Otherwise for fine numerical convergence parameters the error is dominated by the finite SCF tolerance.
- **Long-running calculations** (geometry optimisations, convergence studies) quickly become impractical in a single reactive notebook. A better option is to use standalone Julia scripts and save results to JLD2 files for running geometry optimisations. Afterwards, you can load the results in this notebook for plotting. Optionally, there are also strategies to dynamically [cache results of DFTK as shown in this tutorial](https://teaching.matmat.org/math-materials/95_dftk_cache.html). For other results, such as the output of `relax_batio3_full`, use `jldsave` and `load` from JLD2 directly. *Important:* Make sure that every parameter that changes the result (functional, Ecut, kgrid, tolerances) enters the file name, otherwise you may silently load stale results.
- **Scripts and project environment**. If you move parts of your runs into scripts, make sure to run them from the current directory with specifying the current project with
```bash
julia --project=. myscript.jl
```
 This ensures that the consistent package versions and environment specified in `Project.toml` and `Manifest.toml` are used across scripts and this notebook.
"""

# ╔═╡ 2469deb7-c537-47cd-9430-ff7643c9e279
md"""
## Part 2: Discretisation error in band computation
"""

# ╔═╡ 77289233-8009-4e39-b91c-f3ac94a65086
md"""
One usually finds for insulators like BaTiO3 that the error converges fast with respect to increasing $k$-point sampling, while the plane-wave cutoff has a larger influence on the error. In parts 2-4 we will thus focus on techniques to estimate the discretisation error in various aspects of the band computation of BaTiO3.
"""

# ╔═╡ fc4995d7-b5b7-4c7b-a67a-99a5e4889f04
md"""
### Discretisation error due to the band computation

To get us warmed up we compute the error in the band structure computations using the **Bauer-Fike** and **Kato-Temple approaches** discussed in class. Since these approaches (as we presented them) work for linear eigenvalue problems, we ignore in this part the non-linearity of the problem and any error in the structural parameters $\mathbf{p}$. In other words we assume we know the structural parameters $\mathbf{p}$ of BaTiO3 exactly and similarly that we have the self-consistent density $\rho$ to infinite accuracy, such that the only error contribution is due to diagonalising the operator $\mathcal{H}_{k}(\rho)$ for a finite `Ecut`.

To estimate the residual we follow the idea discussed in the lecture on  perturbative error estimates, namely we employ a
secondary, larger grid (using cutoff `Eref`) to estimate the residual of a DFT
computation performed in a smaller basis (with cutoff `Ecut`). If `Eref` is
large enough, then the residual computed using the `Eref`-basis is close to the true
residual, which we can use for *a posteriori* error estimation.

To simplify the setting in this part, we again only consider the case of computing the eigenvalues at the $Γ$ point. That is having converged the SCF using `self_consistent_field` (using possibly a larger `kgrid`), the eigenvalues of the $Γ$ point can be obtained as :
"""

# ╔═╡ f86b7848-100c-4560-a1af-f75809d72272
scfres.eigenvalues[1]

# ╔═╡ ec8b593f-5c6e-4a8a-bcf8-4e6475582e8d
md"""
To compute the eigenvalue residual we want to employ an `Eref`-basis.

For this purpose `DFTK` features the functions `transfer_blochwave` and `transfer_density` to move data to a larger basis. For example, the code block below transfers wave functions and density to a basis with cutoff `Eref=30` and computes the Hamiltonian-vector product $H_k \psi_{nk}$ for all bands $n$ and for $k = (0, 0, 0)$. Since we have $23$ bands in this problem, the result is a matrix of $23$ columns.
"""

# ╔═╡ 7a025b59-c8fc-4028-aa47-a9c297c4a7ac
let
	# Construct Eref basis
	Eref = 30
	basis_ref = PlaneWaveBasis(model; basis.kgrid, Ecut=Eref)

	# Transfer to Eref basis
	ψ_ref = DFTK.transfer_blochwave(scfres.ψ, basis, basis_ref)
	ρ_ref = DFTK.transfer_density(scfres.ρ, basis, basis_ref)

	# Build new Hamiltonian and compute matrix-vector product
	hamr = Hamiltonian(basis_ref; ρ=ρ_ref)
	hamψ_Γ = hamr[1] * ψ_ref[1]

	# Also note that there is scfres.eigenvalues[1]
end

# ╔═╡ 067523fc-c17d-4f80-9b6b-e31eaac7ef60
md"""
!!! warning "Task 2.1: Bauer-Fike and Kato-Temple"
    As discussed above we assume `ρ` and $\mathbf{p}$ are known exactly and
    focus on estimating the discretisation error within the eigenvalue problem $\mathcal{H}_{k}(\mathbf{p}, \rho) \psi_{nk} = ε_{nk} \psi_{nk}$ itself. Consider the setting `kgrid=(2, 2, 2)` (to save computational cost) coupled with the `Ecut` from (a) the  rough and (b) the converged numerical parameters from Part 1. Use the PBE functional for this task.

    For both `Ecut` values first experiment with your choice of `Eref` to ensure the residual is computed reasonably exactly using the `transfer_blochwave` and `transfer_density` techniques mentioned above. Typically `Eref` is at least twice as large as `Ecut`. Report some convergence plot and rationalise your choice of `Eref`.

    Next, use your residual in combination with a suitable gap estimate to estimate the discretisation error in the eigenvalue computation using [Kato-Temple or Bauer-Fike techniques](https://teaching.matmat.org/math-materials/06_Error_bounds_eigenpairs.html) as discussed in the lecture.

    Compare the errors you estimate against the actual errors you obtained in the numerical investigation in Part 1. What do you observe ? Are the discretisation errors we estimate here reasonable for the (a) rough and (b) converged numerical parameters ?
"""

# ╔═╡ c0ca46ae-5262-4ad8-9f02-aa8c9c1370f2
(; results2_1, params2_1) = run_task2_1()

# ╔═╡ 9dcc65bf-1f6c-410e-a933-68d227bd2c9e
plot_max_res_rough(; results2_1, params2_1)

# ╔═╡ cd8fabce-c728-4fb2-bc92-59f22c972c54
plot_max_res_conv(; results2_1, params2_1)

# ╔═╡ 261a6e9a-c8b1-4976-9bc1-b463e5c811de
plot_err_eig_1_rough(; results2_1, params2_1)

# ╔═╡ 1ecb7a8b-10e2-4da9-b60d-0e54a9dbd607
plot_err_eig_1_conv(; results2_1, params2_1)

# ╔═╡ 8294484b-f11f-40e4-9506-37c9b4c2e5e3
md"""
!!! tip "Answer 2.1:"

    To choose `Eref` reliably, we examined the $\Gamma$-point residual norm $\max_n \|r_{n,\Gamma}\|_2$ as a function of `Eref`: for `Ecut = 30 Ha` (rough) it reaches a plateau around `0.255` already at `Eref = 60 Ha` (`2 * Ecut`), whereas for `Ecut = 60 Ha` (converged) the residual is over an order of magnitude smaller (`~0.02`) and settles into a plateau around `Eref = 150–180 Ha` (`2.5–3 * Ecut`). This justifies using a higher relative `Eref` factor in the converged case.

    For the eigenvalue error estimates, we combined Bauer-Fike and Kato-Temple bounds using a lower-bound estimate of the spectral gap from neighbouring levels and their residuals. Whenever nearby eigenvalues and non-negligible residuals yielded a non-positive gap bound—making Kato-Temple inapplicable—we used Bauer-Fike alone.

    Compared to the actual $\Gamma$-point eigenvalue error on band 1, the estimate acts as a valid upper bound in both regimes: at `Ecut = 30 Ha` it plateaus around $\sim 10^{-2}\,\text{Ha}$ (overestimating the actual error of $\sim 3\times 10^{-5}\,\text{Ha}$ by roughly 2.5–3 orders of magnitude, as expected in a rougher regime, where the residual norm is bigger), while at `Ecut = 60 Ha` it goes down to $\sim 3\times 10^{-4}\,\text{Ha}$ (about one order of magnitude above the actual error), giving a much tighter and more reasonable bound.
"""

# ╔═╡ a4371699-019a-484e-a9b9-e5a0bf761dcf
md"""
### Discretisation error due to the SCF step

Next we ask the question on the sensitivity of the band structure to changes in the self-consistent density $\rho$, sticking to the assumption that $\mathbf{p}$ is known exactly.

If run at cutoff `Ecut` the self-consistent density `scfres.ρ` carries an error due to the finite sized `Ecut`-basis we employ for computing it.

Let $\delta\rho$ denote the error of the self-consistent density $\rho$ obtained in the `Ecut`-basis. Then $\rho_\text{ref} = \rho + \delta\rho$ is the *exact* density, which is out of reach for us. By using the perturbative techniques discussed in the lecture $\delta\rho$ can be estimated, namely by considering the first-order change of the density when solving the DFT problem in an `Eref`-basis rather than the `Ecut`-basis. Similar to $\delta\rho$ we also obtain an estimate $δψ_{nk}$ for the discretisation error in the orbitals.

DFTK features a function `refine_scfres`, which estimates the error in an `Ecut`-basis by this perturbation-based strategy (following  [DOI 10.1137/21m1456224](http://doi.org/10.1137/21m1456224)).

The theory behind `refine_scfres` assumes an insulator, i.e. occupations which are exactly 0 or 2. Since we use a small temperature in our SCFs, we first explicitly round the occupations using the function `round_occupation` below, which also checks that this rounding is justified.
"""

# ╔═╡ e2d80859-b26e-42e0-bbfc-5eaef7fb0467
"""
Round the occupations of an `scfres` to exactly 0 or 2 (the filled occupation).
Throws an error if the occupations deviate from these values by more than `tol`,
which indicates that the temperature is too large compared to the band gap.
"""
function round_occupation(scfres; tol=1e-10)
    f = DFTK.filled_occupation(scfres.basis.model)
    occupation = [f .* (occk .> f/2) for occk in scfres.occupation]
    deviation  = maximum(maximum(abs, o - r) for (o, r) in zip(scfres.occupation, occupation))
    deviation < tol || error("Occupations deviate by $deviation from 0 or $f. " *
                             "The temperature is too large for this band gap.")
    merge(scfres, (; occupation))
end;

# ╔═╡ 4df01373-0858-44b6-9ea6-4ff1d5b344b0
begin
	Eref = 30
	basis_ref  = PlaneWaveBasis(model; kgrid, Ecut=Eref)
	scfres_ref = refine_scfres(round_occupation(scfres), basis_ref)
	
	scfres_ref.δρ  # Estimated density error
end;

# ╔═╡ 36f9e1da-9677-476c-8516-b321762e9719
md"""
Here is a function to compute the $l_2$-norm of the density error. Notice the additional factor `basis.dvol`, which comes from the fact that in DFTK the density is expressed on a real-space grid as grid points $\rho(\mathbf{r}_p)$.
We can therefore obtain the integral $\int |\rho|^2$ approximately as a trapezoidal rule:
```math
\int |\rho(\mathbf{r})|^2 d\mathbf{r} ≈ \sum_{m\in\text{grid}} w_m \, |\rho(\mathbf{r}_m)|^2 
```
where $w_m$ is an appropriate integration weight, which in this case (regular Cartesian grid) is just a single constant `basis.dvol`.
"""

# ╔═╡ 1b6bc6c4-d62d-4f81-bbb5-948d6be1bd39
function norm_l2(basis, ρ)
	@assert size(ρ)[1:3] == basis.fft_size
	integral = sum(ρ) do ρ_m
		abs(ρ_m)^2 * basis.dvol
	end
	sqrt(integral)
end

# ╔═╡ c2942550-427f-4c71-af72-f468d7d4bb26
norm_l2(basis_ref, scfres_ref.δρ)

# ╔═╡ eba3e75e-ba36-4d26-9399-07f681e6e4d1
md"""
!!! warning "Task 2.2: Investigate convergence of the error wrt. Eref"
	Investigate the convergence of the estimated density error
    with respect to `Eref`. Stick to the PBE functional and consider (a) `Ecut=30` (rough parameters from Task 1.1) and (b) your converged `Ecut`. Stick to a small `kgrid`, e.g. `kgrid=(2,2,2)` (as discussed the actual `kgrid` should have little influence here). Plot the convergence of the estimated density $l_2$-norm error with respect to `Eref` and compare it against the *actual error*.

    For computing this $l_2$ error a challenge is that the density grids between different cutoffs do not agree. Assume `basis_small` is the basis using a small `Ecut` and `ρ_small` the corresponding self-consistent density, while using `basis_large` (with larger `Ecut`) leads to `ρ_large`. Then simply taking `norm_l2(basis_large, ρ_large - ρ_small)` will not work as the array sizes mismatch. Instead you need to use `DFTK.transfer_density`, i.e. do
    ```julia
    ρ_small_in_large_basis = DFTK.transfer_density(ρ_small, basis_small, basis_large)
    norm_l2(basis_large, ρ_small_in_large_basis - ρ_large)
    ```

    To obtain the *actual error*, compute a *reference density* at about 1.25 times the cutoff you used as your converged parameter in (b), using the same `kgrid`. Note that this is a more expensive calculation, so it is advisable to store this result as a JLD2.

    How do your `Eref` values from this task compare to Task 2.1? Rationalise this outcome.
"""

# ╔═╡ 07abf477-595f-4939-8217-3a83cb24c24d
(; results2_2, params2_2) = run_task2_2()

# ╔═╡ af9660d4-d88c-4d8c-b7f2-ba4c207d9367
plot_task2_2(; results2_2, params2_2)

# ╔═╡ 98069eca-c0cc-4a3c-b000-e7e6854790f2
md"""
!!! tip "Answer: Task 2.2"
	To investigate the convergence of the perturbative density error $|\delta\rho|_{L^2}$ with respect to `Eref`, we evaluated `norm_l2(basis_ref, scfres_ref.δρ)` (after `round_occupation`) at `kgrid = (2, 2, 2)` for both `Ecut = 30 Ha` (rough) and `Ecut = 60 Ha` (converged), comparing against the actual $l_2$ error measured relative to a reference density at `1.25 * Ecut_converged`.
	In both cases the estimate converges to a plateau as `Eref` increases: for `Ecut = 30 Ha` it grows steeply and flattens already around `Eref = 45–60 Ha` ($\sim 1.5\text{–}2 \times E_{\text{cut}}$) at $\sim 0.0168$, slightly below the actual error of $\sim 0.0198$; for `Ecut = 60 Ha` it increases more gradually and reaches a plateau around `Eref = 150–180 Ha` ($\sim 2.5\text{–}3 \times E_{\text{cut}}$) at $\sim 0.00070$, slightly above the actual error of $\sim 0.00036$. Unlike the spectral bounds in Task 2.1, `δρ` from `refine_scfres` is a first-order perturbative estimate rather than a strict upper bound, so it can stay slightly below or above the actual error while still getting the right order of magnitude and changing by more than an order of magnitude from rough to converged parameters.
	Comparison with Task 2.1:
	The `Eref` values needed for a plateau here are very similar to those in Task 2.1 (`~60 Ha` for `Ecut = 30 Ha` and `~150–180 Ha` for `Ecut = 60 Ha`). This makes sense because in both tasks `basis_ref` must be large enough to resolve the high-frequency components of the residual missing from the smaller `Ecut` basis, even though Task 2.1 evaluates a linear eigenproblem residual at fixed density whereas Task 2.2 computes a perturbative density correction across occupied states.
"""

# ╔═╡ 4ed1f9ed-d404-4a1c-8613-652d1cdf9af5
md"""
With such a $\delta \rho$ at hand we are able to compute a new Hamiltonian $\mathcal{H}_k(\rho_\text{ref}) = \mathcal{H}_k(\rho + \delta\rho)$,
inducing a perturbation $\delta \mathcal{H}_{k} = \mathcal{H}_k(\rho_\text{ref}) - \mathcal{H}_k(\rho)$ to our reference eigenproblem $\mathcal{H}_{k}(\rho) \psi_{nk} = ε_{nk} \psi_{nk}$.

By first order perturbation theory, the first-order change of the eigenvalue $δε_{nk}$ due to this change in Hamiltonian is given by
```math
δε_{nk} = \langle \psi_{nk}, \delta\mathcal{H}_{k} \psi_{nk}\rangle.
```
Therefore
```math
ε_{nk} + δε_{nk} = \langle\psi_{nk}, \mathcal{H}_k(\rho_\text{ref}) \psi_{nk}\rangle,
```
i.e. evaluating the Rayleigh quotient of the new Hamiltonian at the unperturbed eigenvectors.
"""

# ╔═╡ 8ec195ed-3d64-4260-bfd3-94b6c985db7d
md"""
As part of the computation of $\delta\rho$ the `refine_scfres` already executes `transfer_density` and `transfer_blochwave`, such that the original density (`scfres.ρ`) and the original orbitals (`scfres.ψ`) are now available in the `Eref`-basis as part of `scfres_ref`:
"""

# ╔═╡ 2d2375bd-7575-48b9-86ba-6960c0954915
propertynames(scfres_ref)

# ╔═╡ 6ff5fa3c-136c-4f6b-a56c-29dea1b09262
md"""
Note further that `scfres_ref.δρ` is the $δρ$ we are after and that `scfres_ref.basis` is equal to `basis_ref`.
"""

# ╔═╡ 0cf5d9e3-e13e-4e4b-8660-14d4c7670fdc
md"""
!!! warning "Task 2.3: Discretisation error estimation for bands"
	Based on `refine_scfres` and the above procedure estimate the error contribution in the band structures arising from the discretisation error in the self-consistent density.
	Only consider the error in the eigenvalues at the $Γ$ point such that again no call to `compute_bands` is needed here. Use `kgrid=(2,2,2)` with the `Ecut` from (a) the rough and (b) the converged numerical parameters from Part 1 in combination with the `Eref` values from Task 2.2. Use the PBE functional for this task.

	How does the estimate compare in size to the estimates from Task 2.1? How does it compare to the actual error, which you can estimate from your numerical experiments in Task 1.1.

	You should overall find that band structure errors are small when you use the converged cutoff. What is the situation for the reduced cutoff ? How does this estimate perform ?
"""

# ╔═╡ 8293b54b-d119-4fba-a337-b69efadf0ea6
(; results_2_3, params_2_3) = run_task2_3()

# ╔═╡ 2c7fc9a6-9ff0-47ba-9731-19c63f47d5dc
plot_1a(; results_2_3, params_2_3)

# ╔═╡ 09d97b29-1ecb-4d7a-b6d6-e0244650b9ea
plot_1b(; results_2_3, params_2_3)

# ╔═╡ 47bd9a5b-4c71-4bc0-9f5c-11168e3e6316
plot_2a(; results_2_3, params_2_3)

# ╔═╡ 46882b9d-2a53-4281-9924-00c57583fc13
plot_2b(; results_2_3, params_2_3)

# ╔═╡ 1bd53d50-438c-464c-8873-b91667487a59
md"""
!!! tip "Answer: Task 2.3"
	Using `refine_scfres` (after rounding occupations to `0` or filled occupation via `round_occupation`) and evaluating the first-order eigenvalue shift $\delta\epsilon_{n\Gamma}$ from the refined Hamiltonian $\mathcal{H}_\Gamma(\rho + \delta\rho)$ relative to `scf_res.eigenvalues[1][n]` at fixed `kgrid = (2, 2, 2)` with PBE, we estimate the contribution of the density error $\delta\rho$ to the $\Gamma$-point eigenvalues for both the rough (`Ecut = 30` Ha) and converged (`Ecut = 60` Ha) cutoffs.
	Convergence with $E_{\text{ref}}$: For both `Ecut = 30` Ha and `Ecut = 60` Ha, $|\delta\epsilon_{n\Gamma}|$ quickly reaches a plateau as $E_{\text{ref}}$ increases above `Ecut`, consistent with the density convergence observed in Task 2.2. Selecting $E_{\text{ref}}$ well above `Ecut` (e.g. at least $1.5\text{–}2\times E_{\text{cut}}$) ensures the perturbative estimate is insensitive to the auxiliary basis.
	Magnitude vs. Task 2.1 and Task 1.1:
	At the rough cutoff (`Ecut = 30` Ha), the $\delta\rho$ error estimate is around $10^{-4}\text{–}10^{-3}\text{ Ha}$ ($\approx 1.5\times 10^{-3}\text{ Ha}$ for band 1), well above the $10^{-4}\text{ Ha}$ eigenvalue accuracy target from Task 1.1, showing that an unrefined density at low `Ecut` introduces a non-negligible error on the bands.
	At the converged cutoff (`Ecut = 60` Ha), the estimate goes down to roughly $10^{-7}\text{–}10^{-6}\text{ Ha}$, well below the $10^{-4}\text{ Ha}$ threshold.
	Comparison with actual error (`actual_eig_errors_Γ`): For `Ecut = 30` Ha, the $\delta\rho$ estimate of the error lies above/comparable to the reference error shown for band 1. For `Ecut = 60` Ha, the $\delta\rho$-only estimate ($\sim 10^{-6}\text{ Ha}$) is smaller than the reference error ($\sim 3\times 10^{-5}\text{ Ha}$), because it isolates only the first-order effect of $\delta\rho$ at fixed `kgrid` rather than the total error against the reference calculation.
	Performance: At `Ecut = 60` Ha the estimation confirms that the density-related band error is already negligible ($\lesssim 10^{-6}\text{ Ha}$), whereas at `Ecut = 30` Ha is significant ($\sim 10^{-3}\text{ Ha}$) while remaining a partial error indicator since it does not include other discretisation or `kgrid` error contributions.
"""

# ╔═╡ aa80aa2c-f97f-4a9c-b294-c4698e8fb1eb
md"""
## Part 3: Discretisation error estimation for structure optimisation

As you saw in Part 1, performing a structure optimisation (Step 1) can be rather costly,
especially if performed at converged numerical parameters (`Ecut` and `kgrid`)
and with an accurate DFT functional.
Furthermore we saw in Part 2 the error of the actual band structure computation itself (Step 2) can be kept small if we use converged numerical parameters for both the `self_consistent_field` and the `compute_bands` call of this step.

A typical technique is therefore to use *different* computational parameters
for the geometry optimisation (Step 1) and for the actual band structure
computation (Step 2).

For example, one may perform the geometry optimisation with rough cutoff `Ecut = 30`,
resulting in a set of optimal structural parameters $p^{E_\text{cut}=30}$.
The band structure is then done at a converged cutoff (`Ecut=80`, say) but still using
the structure $p^{E_\text{cut}=30}$. This is technically inconsistent,
but typically fine.

In this part we will develop techniques to estimate the error in the structural
parameters from running the optimisation at reduced `Ecut`.
"""

# ╔═╡ b0b544c6-9538-4608-a322-f11fe5175c7d
md"""
The crucial component here is again to consider the discretisation procedure in the SCF, estimated using `refine_scfres` (see [procedure outlined above](#Discretisation-error-due-to-the-SCF-step)). This time this concerns the SCF hidden inside `batio3_energy_and_gradient`, i.e. the SCF whose forces and stresses are used to obtain the derivatives `dE`.

As we already saw above, `scfres_ref` (the result of calling `refine_scfres`) contains both `δρ` and `δψ`, i.e. the errors in the density and the errors in the orbitals $\psi_{nk}$:
"""

# ╔═╡ 4c96c0c3-7e5f-45fa-87d4-d2d09a8473ed
propertynames(scfres_ref)

# ╔═╡ c4138d41-06fa-4864-9f72-e7dc50ec258d
md"""
Based on these errors in $\rho$ and $\psi_{nk}$ one can also obtain
estimates for the error in the force and the error in the stress,
by simply re-evaluating forces and stresses at the corrected density $ρ+δρ$
and corrected orbitals $ψ_{nk} + δψ_{nk}$. This can be achieved by re-using the function `batio3_energy_and_gradient_from_scfres` defined above.
The following function uses this idea to compute improved gradients $\mathbf{G} + \mathbf{\delta G}$, i.e. which are the sum of the gradient $\mathbf{G}$ at `Ecut` *plus* an error estimate $\mathbf{\delta G}$ of its discretisation error.
"""

# ╔═╡ f73a742f-51f2-4cef-a8f1-b4f1ead0d03b
function batio3_energy_and_gradient_with_correction(scfres_ref::DFTK.RefinementResult, p)

    # Compute energy and derivatives including the correction    
    ψ_ref = [DFTK.ortho_qr(ψk + δψk)
             for (ψk, δψk) in zip(scfres_ref.ψ, scfres_ref.δψ)]
    ρ_ref = compute_density(scfres_ref.basis, ψ_ref, scfres_ref.occupation)
    energies = DFTK.energy(scfres_ref.basis, ψ_ref, scfres_ref.occupation; ρ=ρ_ref).energies
    scfres_custom = (; scfres_ref.basis, ψ=ψ_ref, scfres_ref.occupation,
                     ρ=ρ_ref, τ=nothing, eigenvalues=nothing, εF=nothing, energies)

    (; E, dE) = batio3_energy_and_gradient_from_scfres(scfres_custom, p)
end

# ╔═╡ 74dee5ee-0def-4e64-bde2-7b899be4307e
batio3_energy_and_gradient_with_correction(scfres_ref, mingeo.p)

# ╔═╡ c7caf91b-6d1d-4f56-9a79-62be2bc507b3
md"""
!!! warning "Task 3.1: Estimate δG"
	Use your `Eref` from Task 2.2 and `batio3_energy_and_gradient_with_correction` to estimate the error $\mathbf{\delta G}$ in the energy gradient at the relaxed structure when using `Ecut=30` for PBE.
	This requires you to run `relax_batio3_full` first using a particular cutoff `Ecut`, then an SCF at the relaxed parameters `mingeo.p` (with the same model settings as inside `batio3_energy_and_gradient`), then `refine_scfres` using `Eref` (after `round_occupation`), and finally `batio3_energy_and_gradient_with_correction` at `mingeo.p`.

	*Important:* For all of Part 3 turn off the modified kinetic energy, i.e. pass `kinetic_blowup=BlowupIdentity()` to `relax_batio3_full` and use the same setting in the SCF you refine. The blowup depends on `Ecut` itself, such that the `Ecut`- and the `Eref`-discretisations no longer describe the same problem and `refine_scfres` gives meaningless results. Without the blowup, however, the geometry optimisation may stall if `Ecut` is too low (see the [note on the geometry relaxation function](#Geometry-relaxation-function)). If you encounter such problems, please let us know.

	As forces and stresses are more sensitive to the employed `kgrid` this time make sure that you use `kgrid=(4, 4, 4)` (the rough numerical parameter of Part 1).

	Also investigate the error for other cutoffs to understand how it varies. As our procedure cannot estimate the error due to the chosen `kgrid` keep this one fixed throughout. Keep in mind that `batio3_energy_and_gradient_with_correction` returns the sum $\mathbf{\mathbf G} + \mathbf{\delta G}$ as its `dE` parameter. So to get $\mathbf{\delta G}$ you need to again *subtract* $\mathbf{G}$, i.e. the `dE` returned by `batio3_energy_and_gradient_from_scfres(scfres, mingeo.p)` for the SCF result `scfres` you refined.
"""

# ╔═╡ 7a271fe4-e596-4a85-87c4-52e40752fba9
begin
    function compute_gradient_error(; Ecut, Eref)
        params_grad_corr = (;
            Ecut = Ecut, # coarse cutoff
            Eref = Eref, # cutoff energy used in Task 2.2 as reference
            kgrid = MonkhorstPack(4, 4, 4), # fix k-grid
            functionals = functional_grid.PBE.functionals,
            pseudopotentials = functional_grid.PBE.pseudopotentials,
            kinetic_blowup = BlowupIdentity(), # no KineticBlowUp
            scf_tol = scf_tol)

        # get optimised structural parameters at the coarse cutoff
        mingeo_grad_corr = relax_batio3_full(
            copy(p_experiment);
            Ecut = params_grad_corr.Ecut,
            kgrid = params_grad_corr.kgrid,
            functionals = params_grad_corr.functionals,
            pseudopotentials = params_grad_corr.pseudopotentials,
            scf_tol = params_grad_corr.scf_tol,
            kinetic_blowup = params_grad_corr.kinetic_blowup)

        p_coarse = mingeo_grad_corr.p
        
        # get energy and its gradient with respect to the optimised p_coarse
        coarse = batio3_energy_and_gradient(p_coarse;
            Ecut = params_grad_corr.Ecut,
            kgrid = params_grad_corr.kgrid,
            functionals = params_grad_corr.functionals,
            pseudopotentials = params_grad_corr.pseudopotentials,
            tol = params_grad_corr.scf_tol,
            kinetic_blowup = params_grad_corr.kinetic_blowup,
            return_scfres = true)

        G = coarse.dE
        # get the electronic state at the coarse parameters
        scfres_grad_corr = coarse.scfres

        # construct plane wave basis with E_ref
        basis_ref = PlaneWaveBasis(scfres_grad_corr.basis.model;
        Ecut = params_grad_corr.Eref, kgrid = params_grad_corr.kgrid)
        
        # compute the errors in ψ and ρ
        scfres_ref = DFTK.refine_scfres(round_occupation(scfres_grad_corr),           basis_ref)

        # compute the corrected gradient
        G_corr = batio3_energy_and_gradient_with_correction(scfres_ref, p_coarse).dE
        δG = G_corr - G
        return (; Ecut, Eref, p_coarse, G, G_corr, δG)
    end
end

# ╔═╡ 85c743a6-3b7b-4c7b-985e-f7ae23124406
begin
    results_dir_grad = "grad_corr_results"
    mkpath(results_dir_grad)
    grad_corr_results = NamedTuple[]
    Ecut_grid_red = [30, 40, 50, 60, 70]

    for Ecut in Ecut_grid_red
        E_ref = 170
        path = joinpath(results_dir_grad, "PBE_E$(Ecut)_Eref$(E_ref)_k4.jls")

        if isfile(path)
            result = deserialize(path)
        else
            @info "Computing gradient correction" Ecut E_ref
            result = compute_gradient_error(; Ecut, Eref = E_ref)
            serialize(path * ".tmp", result)
            mv(path * ".tmp", path; force=true)
        end

        push!(grad_corr_results, result)
    end

    grad_corr_results
end

# ╔═╡ 66c698ff-01f0-42af-92ad-c239b7724b29
begin
plabels = permutedims(collect(string.(propertynames(grad_corr_results[1].p_coarse))))
E3  = [g.Ecut for g in grad_corr_results]
δG3 = [collect(g.δG)[k] for g in grad_corr_results, k in 1:5]
end

# ╔═╡ ac392c67-9400-4cd1-98ec-cf98a4f8d938
plot(E3, abs.(δG3); yscale=:log10, marker=:o, label=plabels,
     xlabel="Ecut (Ha)", ylabel="|δG|", title="|δG(p)|")

# ╔═╡ 0fff299f-66e9-41f4-8b45-553be06f0dd5
md"""
!!! tip "Answer: Task 3.1"
    **Setup**

    We relaxed BaTiO₃ with PBE at cutoffs from 30 to 70 Ha on a fixed 4×4×4 k-grid, with the modified kinetic BlowupCHV turned off. At each relaxed geometry we ran an SCF with the same settings, refined it at Eref = 170 Ha (converged for all Ecuts), and took δG as the corrected gradient minus the gradient at the cutoff.


    **How large is δG at Ecut = 30 Ha?**

    The error is largest in the lattice parameters: about 4e-2 for a and 1e-1 for c/a. The atomic positions are less affected. Hence, at 30 Ha the stress is clearly not converged, even though the forces on the atoms are already fairly accurate.


    **How does δG change with the cutoff?**

    It drops quickly, by about three orders of magnitude between 30 and 50 Ha, to between 1e-5 and 1e-4. Beyond 50 Ha it stops decreasing. The likely reason for this behaviour is the SCF and relaxation tolerances rather than the cutoff, since in theory the dicretisation error should keep shrinking.


    **Limitations**

    The estimate only covers the error from the cutoff, not from the k-grid, which is why we kept the k-grid fixed.
"""

# ╔═╡ 8e1288c0-8fea-4200-a2b3-c9012586e982
md"""
Knowing $\mathbf{\delta G}$, we can ask how to propagate this error forward towards the structural parameters
`a`, `c_over_a`, `z_Ti` and so on. To see that, collect all these structural
parameters in the column vector $\mathbf{p}$ and denote
by $\mathbf{G}(\mathbf{p})$ the
column vector collecting the derivatives `dE` computed at cutoff `Ecut`,
which depend on the parameters $\mathbf{p}$.
Same as $\mathbf{G}(\mathbf{p})$ also the error estimate $\mathbf{\delta G}(\mathbf{p})$
depends on the parameters $\mathbf{p}$.

We define the auxiliary function
```math
\mathbf{f}(\mathbf{p}, ε) = \mathbf{G}(\mathbf{p}) + ε \mathbf{\delta G}(\mathbf{p}).
```
The idea is that $\mathbf{f}(\mathbf{p}, 0)$ is the gradient
at `Ecut` returned by `batio3_energy_and_gradient` while
$\mathbf{f}(\mathbf{p}, 1)$ is the gradient *plus* the error estimate
as returned by `batio3_energy_and_gradient_with_correction`,
which we assume to be close to the true gradient.

The optimal structure $\mathbf{p}_∗$ is obtained if
```math
\tag{1}
\mathbf{0} = \mathbf{f}(\mathbf{p}_\ast, \varepsilon),
```
which defines an implicit function $\mathbf{p}_∗(ε)$.
Since we know $\mathbf{f}(\mathbf{p}, 0)$ at all $\mathbf{p}$
(this is `batio3_energy_and_gradient`), we are able to compute $\mathbf{p}_∗(0)$.
This is what the function `relax_batio3_full` does.

We could re-run the optimisation with $\mathbf{f}(\mathbf{p}, 1)$,
i.e. using `batio3_energy_and_gradient_with_correction` inside the geometry relaxation
and use the difference $\mathbf{p}_∗(1) - \mathbf{p}_∗(0)$ as our estimate
to the discretisation error in the relaxed parameters.
However, what is more efficient is to consider a first-order development, namely
```math
\mathbf{p}_∗(1) - \mathbf{p}_∗(0) \simeq \mathbf{p}'_∗(0).
```
Computing $\mathbf{p}'_∗$ can be achieved using the implicit function theorem
based on the equation (1) above.
"""

# ╔═╡ a2468c41-f331-42a9-a3ce-7efdccb826d3
md"""
!!! warning "Task 3.2: Derive and implement p'"
	Using the implicit function theorem derive an expression for $p'$
	and implement a routine for computing it.
	For computing the required derivatives it is very useful to employ algorithmic differentiation via the `ForwardDiff` package, e.g.
	```julia 
	using ForwardDiff

	function compute_gradient(p)
		batio3_energy_and_gradient(p; Ecut, kgrid, functionals, pseudopotentials, 
									verbose=true, tol=1e-10,
		                            kinetic_blowup=BlowupIdentity()).dE
	end
	ForwardDiff.jacobian(compute_gradient, mingeo.p)
	```
	where `mingeo` is the result of running your actual structure relaxation
	with `relax_batio3_full`.

	Combine this with your procedure from Task 3.1 to estimate the error in the relaxed parameters of PBE when using `Ecut=30` and `kgrid=(4,4,4)`.
	Compare your findings of the estimated error to your experience of the error behaviour from the convergence study Task 1.2. How well is the error behaviour estimated by the error estimation procedure ? Compare the computational cost of running a convergence study to the computational cost of the error estimate. To what extent is it worth it to consider the error estimate in practice ?

	Since the theory is based on the assumption that $\mathbf{G}(\mathbf{p}_∗, ε) = 0$ it is important to make sure that the relaxation is sufficiently converged. This is the reason the numerical parameters were considerably tightened in the above example compared to the defaults of `batio3_energy_and_gradient`.
"""

# ╔═╡ b47f2384-95b0-478d-b056-e82ee4d13aca
md"""
!!! tip "Derivation of the structural correction"

	For a small increase ``h`` in the amount of gradient correction,
	
	```math
	p_*(\varepsilon+h)-p_*(\varepsilon) \approx h\,p_*'(\varepsilon).
	```
	
	Thus ``p_*'(0)`` gives the initial rate of change of the equilibrium geometry as we turn on the correction. Since the change in ``\varepsilon`` from no correction to the full correction is one, the first-order estimate of the change in geometry is ``p_*'(0)``.
	
	Along the equilibrium path, ``f(p_*(\varepsilon),\varepsilon)=0``. Differentiating with respect to ``\varepsilon`` gives
	
	```math
	\frac{\mathrm{d}}{\mathrm{d}\varepsilon} f(p_*(\varepsilon),\varepsilon)
	= D_p f(p_*(\varepsilon),\varepsilon)\,p_*'(\varepsilon)
	+ \partial_\varepsilon f(p_*(\varepsilon),\varepsilon)
	= 0.
	```
	
	Here ``D_p`` means differentiation with respect to the structural parameters ``p``, holding ``\varepsilon`` fixed. Since ``f`` has five components and ``p`` has five parameters, ``D_p f`` is a ``5\times5`` Jacobian.
	
	The first term therefore accounts for the change in geometry, and the second for the change in the amount of gradient correction at fixed geometry. Their sum is zero because ``f`` stays zero along the equilibrium path. Since ``\partial_\varepsilon f(p,\varepsilon)=\delta G(p)``, assuming
	``D_p f(p_*(\varepsilon),\varepsilon)`` is invertible, we obtain
	
	```math
	p_*'(\varepsilon)
	= -\bigl[D_p f(p_*(\varepsilon),\varepsilon)\bigr]^{-1}
	  \delta G(p_*(\varepsilon)).
	```
	
	Finally, evaluate at ``\varepsilon=0``. Since
	
	```math
	D_p f(p,\varepsilon) = D_p G(p) + \varepsilon\,D_p(\delta G)(p),
	```
	
	the second term vanishes and ``D_p f(p_*(0),0)=D_p G(p_*(0))``. Since ``G`` is the coarse energy gradient, ``D_p G`` is the Hessian of the coarse energy. Therefore,
	
	```math
	\boxed{p_*'(0) = -\bigl[D_p G(p_*(0))\bigr]^{-1}\delta G(p_*(0)).}
	```
"""

# ╔═╡ 481c325f-6fe2-45dc-a7cf-0f011fec4269
begin
    function compute_structural_correction(Ecut, p_coarse, δG)
        
        # ForwardDiff.jacobian needs a function that computes the gradient as input
        function compute_gradient(p)
            return batio3_energy_and_gradient(p;
                Ecut = Ecut,
                kgrid = MonkhorstPack(4, 4, 4),
                functionals = functional_grid.PBE.functionals,
                pseudopotentials = functional_grid.PBE.pseudopotentials,
                tol = 1e-10,
                kinetic_blowup = BlowupIdentity()).dE
        end

        # compute the Jacobian of dE with respect to coarse parameters
        H = ForwardDiff.jacobian(compute_gradient, p_coarse)
        δp = H \ (-δG)
        return (; Ecut, H, δp, p_corrected = p_coarse + δp)
    end
end

# ╔═╡ 4b6d54d2-008c-4dcd-b93c-388438ffe892
begin
    results_dir_struct = "struct_corr_results"
    mkpath(results_dir_struct)
    struct_corr_results = NamedTuple[]

    for grad in grad_corr_results
        path = joinpath(results_dir_struct, "PBE_E$(grad.Ecut)_Eref$(grad.Eref)_k4.jls")

        if isfile(path)
            result = deserialize(path)
        else
            @info "Computing structural correction" Ecut=grad.Ecut
            t0 = time()
            correction = compute_structural_correction(grad.Ecut, grad.p_coarse,       grad.δG)
            result = (; correction..., elapsed_time=time() - t0)

            serialize(path * ".tmp", result)
            mv(path * ".tmp", path; force=true)
        end

        push!(struct_corr_results, result)
    end

    struct_corr_results
end

# ╔═╡ aa258a14-ecee-4c61-adfa-6f9b3bd9a11a
begin
    δp3 = [collect(s.δp)[k] for s in struct_corr_results, k in 1:5]
    plot(E3, abs.(δp3); yscale=:log10, marker=:o, label=plabels,
         xlabel="Ecut (Ha)", ylabel="|δp|", title="|δp| = |p*'(0)|")
    hline!([0.005]; ls=:dash, color=:black, label="tolerance")
end

# ╔═╡ ad1fe8a6-320c-4fde-b2a2-e9137dc43754
md"""
!!! tip "Answer: Task 3.2"
    **Setup**

    Using the expression derived above, we computed the Jacobian of the gradient at the relaxed geometry with the numerical forward difference scheme, and solved for the parameter error δp using δG from Task 3.1. We did this for every cutoff from 30 to 70 Ha, and compared δp with the actual error, taken as the difference between the relaxed parameters at each cutoff and at 70 Ha.


    **Estimated error at Ecut = 30 Ha and 4×4×4**

    For Ecut = 30 three parameters have the estimated error above the 0.005 tolerance: a (about 0.07), z_O1 (about 0.008) and c/a (about 0.006). So 30 Ha is not enough, which is also what we found in Task 1.2. From 40 Ha on, all parameters are below 1e-3, and from 50 Ha they level off around 1e-5.


    **How well does the estimate match the convergence study?**

    At 30 and 40 Ha, the estimated errors agree well with the errors from the Task 1.2 convergence study in terms of magnitude, and they point to the same parameters as the worst ones. At 50 and 60 Ha the comparison carries little information, because the Task 1.2 error is measured against the 70 Ha geometry, so it goes to zero as we approach that reference. At 30 Ha, adding δp moves a and zTi away from the converged values. We think this is because δp comes from a linear step, δp = −J⁻¹δG, and at 30 Ha the conditions for that step are weakest. δG is large (about 1e-1 for c/a), so higher-order terms are not negligible, and the Jacobian itself is computed at the under-converged cutoff. Since the parameters are coupled, the large error in c/a also feeds into the smaller corrections for a and zTi. The estimate still gives the right size of the error, but should not be used as a correction at this cutoff


    **Is it worth it in practice?**

    The Jacobian took about 0.6 h, against about 9 h for the full cutoff study, so even with the coarse relaxation and refinement (not timed separately) the estimate is much computationally cheaper. It is therefore worth it as one relaxation at a low cutoff plus the estimate tells us whether the cutoff is good enough and which parameters limit it. When the estimated error is large, as at 30 Ha, it seems safer to raise the cutoff than to trust the corrected values.


    **Limitations**

    The method only covers the cutoff error, not the k-grid error. It is a first-order estimate, so it becomes unreliable when the error is large, and it assumes the gradient is zero at the relaxed geometry, so it needs a well-converged relaxation. Our reference for the actual error is 70 Ha, so the comparison is only meaningful at the lower cutoffs.
"""

# ╔═╡ f5a5651c-5fc7-4a6c-a051-823a4d2db05e
md"""
## Part 4: Propagate structure error to error in bands

In Part 3 we discussed the ability to compute errors in the structural parameters $\mathbf{p}$ originating from an erroneous structure optimisation. 
The goal of this part is to consider the propagation of this error to band structure computations.
"""

# ╔═╡ 2cff4248-4425-4d88-a52a-cb8e6db6e042
md"""
A band structure computation in a given `Ecut`-basis solves a series of eigenvalue problems $\mathcal{H}_{k}(\mathbf{p}, \rho(\mathbf{p})) \psi_{nk} = ε_{nk} \psi_{nk}$. Notably the Hamiltonian $\mathcal{H}_{k}$ depends both directly on $\mathbf{p}$ (via the electron-nuclear interaction) and indirectly, via the self-consistent density $\rho(\mathbf{p})$. Therefore the first-order change of the Hamiltonian contains the two contributions
```math
\begin{align*}
\mathbf{\delta \rho} &= \frac{\partial \rho}{\partial \mathbf{p}} \cdot \mathbf{\delta p} &&\text{(Derivative of SCF)}\\
δ\mathcal{H}_k &= \frac{\partial \mathcal{H}_{k}}{\partial \mathbf{p}} \cdot \mathbf{\delta p} + \frac{\partial \mathcal{H}_{k}}{\partial \rho} \cdot \mathbf{\delta \rho}.&&\text{(Derivative of Hamiltonian)}
\end{align*}
```
By first order perturbation theory, the first-order change of the eigenvalue $δε_{nk}$ due to this change in Hamiltonian is in turn given by
```math
δε_{nk} = \langle \psi_{nk}, \delta\mathcal{H}_{k} \psi_{nk}\rangle.
\qquad \text{(Derivative of band computation)}
```
"""

# ╔═╡ b92cb13e-564c-47c0-9ef9-8ead35870f0d
md"""
Consider the following function
"""

# ╔═╡ c1b0ab62-480f-4d0a-bdb2-bbe458ffadfa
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

# ╔═╡ e2dba945-1b50-430b-9f73-54a9eb6723e9
md"""
It is exactly a chain of the above three steps: Solve the SCF, build a new Hamiltonian from the self-consistent density `ρ` (happens inside `compute_bands`) then followed by computing the band eigenvalues themselves.

To select the `kgrid_bands` parameter above, it can be useful to re-use the value from a prior band structure computation, which can be obtained using the following. Using the k-points of the band structure you want to plot ensures that the computed eigenvalue errors line up with the plotted bands.
"""

# ╔═╡ 7b8d75e3-68b8-48be-b5c4-9007e2fa2824
bands.basis.kgrid

# ╔═╡ 17c0def2-1ae5-490a-82dc-911b45fb4bd8
md"""
!!! warning "Task 4.1: Differentiate the band structure function"
	We want to understand the error in the band structure caused by
	errors in the structure parameters. 
	In Task 3.2 we used the rough numerical parameters `Ecut=30` and `kgrid=(4,4,4)` 
	to obtain minimal-energy structural parameters $\mathcal{p}$ and associated error estimates $\mathbf{\delta p}$.

	**(a)** Use the same numerical parameters to compute the Jacobian of the function `compute_batio3_bandstructure`. This Jacobian translates $\mathbf{\delta p}$ to an associated error in the band structure. Plot this error as part of the bands plot. See the details below.

	**(b)** Repeat the band computation and the computation of the Jacobian for your converged parameters from Task 1.1. Again use this Jacobian to translate the error to the bands plot. This setting corresponds to the case where a geometry optimisation is run at a lower `Ecut` (here our rough parameters) than the actual band structure computations.

	Comment on your results.
"""

# ╔═╡ b1e79523-277c-41c4-8725-2eda63c53553
# ╠═╡ disabled = true
# ╠═╡ skip_as_script = true
#=╠═╡
(; result_4_1, params_4_1) = run_task4_1()
  ╠═╡ =#

# ╔═╡ df146204-f9db-4151-8f98-5e4dab189757
# ╠═╡ disabled = true
# ╠═╡ skip_as_script = true
#=╠═╡
plot_task4_1_rough(; result_4_1, params_4_1)
  ╠═╡ =#

# ╔═╡ 5f1c27ca-fdbc-4fa9-9fc4-a5627938d18b
# ╠═╡ disabled = true
# ╠═╡ skip_as_script = true
#=╠═╡
plot_task4_1_conv(; result_4_1, params_4_1)
  ╠═╡ =#

# ╔═╡ 7a48c506-5739-40e2-9192-0b50ec99d6c4
LocalResource(joinpath(@__DIR__, "plots", "task4_1_rough_bandstructure_error.png"))

# ╔═╡ fff233e9-99a0-41e3-a64c-39e100519618
LocalResource(joinpath(@__DIR__, "plots", "task4_1_conv_bandstructure_error.png"))

# ╔═╡ f0ad0fb2-7ca3-41aa-92b8-541e868859e9
md"""
!!! tip "Answer task 4.1"
	Unfortunately due to a lack of time, we have not been able to compute and plot the errors in the band structure for the converged parameters as it asked signification computations and ressources. The second plot is thus performed with the same rough parameters as the first one and has the same result. We can, however, still draw several conclusion from the rough parameters alone.
	We can see that solely from the error in the geometric structure an error is created in the eigenbands . Even if the error induced by the finitness of the  cutoff or k-grid is small (using converged parameters), there might still be an error induced by the use of an unaccurate geometry.
	When comparing the scale of the error induced by the geometry to the errors studied in task 2, the geometry erroris multiple orders of magnitude bigger.

"""

# ╔═╡ 0121df85-b82c-431e-a8de-9de6cdeffe0b
md"""
#### Plotting errors in bands
To plot a band structure with error bars notice the following:
"""

# ╔═╡ 3ae82066-3da1-4838-b43b-773c1576af93
let
	band_data = compute_bands(scfres, kline_density=15)
	
	eigenvalues_error = [0.01 * abs.(randn(size(λk)))
						 for λk in band_data.eigenvalues]  # dummy errors
	data_with_errors = merge(band_data, (; eigenvalues_error))
	plot_bandstructure(data_with_errors)
end

# ╔═╡ 9c0b2f1d-d2a7-45a5-bbb5-f487bb2cf248
md"""
Since `compute_batio3_bandstructure` flattens the eigenvalue data (this is the `reduce(hcat, bands.eigenvalues)` call), its output cannot be directly used as the input to `eigenvalues_error`, one first needs to properly reshape the data. See the example on XC error propagation we discussed in the lecture to see how this can be achieved.
"""

# ╔═╡ 79edbec0-9bc6-47b2-8d3a-eb66aad796b3
md"""
### Band structure cutoff recommendation

!!! warning "Task 4.2: Concluding remarks"
	Using the techniques you developed and the results you have obtained,
	conclude how one should select the cutoff in the geometry optimisation step (Step 1) compared to the cutoff employed for the band computation itself (Step 2). Consider the cases where one wants to target an accuracy in the band structure eigenvalues to $10^{-2}$, $10^{-3}$ or $10^{-4}$ Hartree.

	How would you suggest to run band structure computations in practice ?
"""

# ╔═╡ d155ee6d-ed4d-4f62-b096-8ae2b0e41dfc
md"""
!!! tip "Concluding remarks"
	In practice, the cutoff for geometry optimisation (Step 1) should generally be chosen as coarse as possible, while keeping the error in band eigenvalues induced by $\delta\mathbf{p}$ stays below a target tolerance. We let the band structure step (Step 2) user the higher cutoff needed for more precise fine tuning. For a loose $10^{-2}\text{ Ha}$ target, a rough relaxation cutoff (such as Ecut = 30 if verified to keep propagated shifts small) paired with a modest band cutoff is usually sufficient; at $10^{-3}\text{ Ha}$, Step 2 will need a converged cutoff while Step 1 can remain rough, only if the structural sensitivity is small; and at $10^{-4}\text{ Ha}$, both steps would require converged parameters. To run band structure computations efficiently in practice, use a two-step workflow with a fixed `kgrid_bands` path so error estimates align with plotted bands, cache converged SCF densities and reference runs on disk (e.g., via our `run_or_load` function).
"""

# ╔═╡ 09e2cb0b-af42-43a5-93ec-561ea8f6ec50
md"""
## Part 5: Suggesting a faster geometry optimisation

In this part we want to improve the geometry optimisation algorithm
underlying `relax_batio3_full`.

!!! warning "Task 5: Geometry optimisation for perovskites"
    Based on your experience with the geometry optimisation of BaTiO3
    and the ideas suggested below experiment with providing an improved geometry
    optimisation algorithm. Your goal should be to achieve fast structure optimisation
    of BaTiO3 using PBE for the converged
    `kgrid` and `Ecut` parameters obtained in Task 1.1.

    Once you are done, stress-test your algorithm for two related perovskites,
    namely PbTiO₃ and KNbO₃. These follow the same structure as BaTiO3, just with
    different `atoms` arrays in `batio3_tetragonal`, namely
    ```julia
    :Pb => SVector{3,T}(0.0, 0.0, 0   ),
    :Ti => SVector{3,T}(0.5, 0.5, z_Ti),
    :O  => SVector{3,T}(0.5, 0.5, z_O1),     # apical O1)
    :O  => SVector{3,T}(0.5, 0.0, z_O2),     # equatorial O2a
    :O  => SVector{3,T}(0.0, 0.5, z_O2),     # equatorial O2b
    ```
    and
    ```julia
    :K  => SVector{3,T}(0.0, 0.0, 0   ),
    :Nb => SVector{3,T}(0.5, 0.5, z_Ti),
    :O  => SVector{3,T}(0.5, 0.5, z_O1),     # apical O1)
    :O  => SVector{3,T}(0.5, 0.0, z_O2),     # equatorial O2a
    :O  => SVector{3,T}(0.0, 0.5, z_O2),     # equatorial O2b
    ```

    Rough starting points for the initial structures of PbTiO₃ and KNbO₃ are given below.
"""

# ╔═╡ c07725a8-53cc-4248-b924-d2b8996f9634
p_PbTiO3 = ComponentVector(
    a        = 7.379,
    c_over_a = 1.063,
    z_Ti     = 0.540,
    z_O1     = 0.112,
    z_O2     = 0.611,
);

# ╔═╡ 582659bd-5f25-4020-bd29-0f01bfa137a4
p_KNbO3 = ComponentVector(
    a        = 7.551,
    c_over_a = 1.017,
    z_Ti     = 0.482,
    z_O1     = 0.022,
    z_O2     = 0.526,
);

# ╔═╡ 17c0bce3-4004-4545-b038-d9d939695ed0
function run_task5_strategy(relax, p0; kw...)
    p, res_c, res_f, _, _, t_total = relax(p0; kw...)
    (; p = collect(p), t_total, iters_coarse = Optim.iterations(res_c.optim_result),
    iters_fine = Optim.iterations(res_f.optim_result))
end

# ╔═╡ 474e85b0-30a0-4949-bda6-1d80992a271d
# ╠═╡ disabled = true
# ╠═╡ skip_as_script = true
#=╠═╡
# runs a small experiment
task5 = let
    task5_code
    kw = (; Ecut_fine=30, kgrid_fine=(3, 3, 3), Ecut_coarse=20, kgrid_coarse=(2, 2, 2))
    [name => run_or_load(run_task5_strategy, relax, p_experiment; name="task5_$name", kw...)
     for (name, relax) in ["standard" => relax_strategy1,
        "adaptive" => relax_strategy1_adaptive,
        "adaptive_hessian" => relax_strategy1_adaptive_preconditioned]]
end
  ╠═╡ =#

# ╔═╡ 9e5ef5c5-d205-4b18-ad75-e9a7ac58ef93
md"""
!!! tip "Answer: Task 5"
	To accelerate the geometry optimisation of `relax_batio3_full`, we implemented three stategies. In order to be able to work with $\text{BaTiO}_3$, $\text{PbTiO}_3$ and $\text{KNbO}_3$ we created `relax_perovskite_full`, that generalizes 'relax_batio3_full' .
	Here are the stategies:
	Two-stage (Coarse-to-Fine) relaxation (`relax_strategy1`):
	Instead of running all L-BFGS iterations at the expensive converged `(Ecut_fine, kgrid_fine)` parameters, Stage 1 relaxes the structure on a cheaper grid (`Ecut_coarse = 30`, `kgrid_coarse = (4, 4, 4)`) up to a switching tolerance `optim_tol_coarse = ratio * optim_tol_fine`, and Stage 2 refines the result `res_coarse.p` at the target parameters. Because discretisation errors at low `Ecut` mainly shift the potential energy surface by a constant, the equilibrium geometry converges faster than total energies, while `BlowupCHV()` regularises basis-size discontinuities in Stage 1. We then change the ratio `R = tol_coarse / tol_fine` and across three variants (Only Ecut, Only kgrid, and Both Ecut & kgrid) to study the trade-off between stopping too early (too many expensive Stage 2 steps) and converging too tightly on the coarse stage.
	Adaptive SCF tolerance (`relax_adaptive_scf`, `relax_strategy1_adaptive`):
	Rather than forcing a fixed `scf_tol = 1e-8` at every L-BFGS step, we track the latest gradient norm `gnorm` via an `Optim.jl` callback and adapt the inner SCF tolerance dynamically (`tol = clamp(1e-2 * gnorm[], scf_tol_min, scf_tol_max)`). Far from the minimum, loose SCF tolerances (`1e-4` in Stage 1, `1e-5` in Stage 2) reduce the cost of early DFT evaluations, while near convergence the tolerance tightens down to `1e-6` / `1e-8` to keep forces and stresses accurate enough for L-BFGS.
	Coarse Hessian preconditioning (`compute_Hessian_preconditioner`, `relax_strategy1_adaptive_preconditioned`):
	In the fine stage, we compute a cheap $5\times 5$ Hessian matrix at `p_coarse` using finite differences on the normalised gradient (`Ecut_hess = 15`, `kgrid_hess = (2, 2, 2)`), symmetrise it, and regularise its eigenvalues with `pos_eigs = max.(abs.(F.values), eig_floor)` to ensure a positive-definite preconditioner `P_mat`. Passing `P = P_mat` to `LBFGS` captures the stiff and soft directions of the perovskite from the first fine-stage step, trying to reduce the number of expensive iterations.
	Generalisation and stress-testing:
	Since $\text{BaTiO}_3$, $\text{PbTiO}_3$ and $\text{KNbO}_3$ share the same tetragonal $P4mm$ symmetry and atom ordering (`A`, `B`, `O1`, `O2a`, `O2b`), `batio3_energy_and_gradient_from_scfres` can be reused directly without modification, allowing `compare_strategies` to stress-test all three strategies on `p_PbTiO3` and `p_KNbO3` by simply switching the `perovskite` keyword argument.
"""

# ╔═╡ 6f376d11-8781-4815-8c4d-7c7576b23492
md"""
#### Some ideas to consider
Here are some ideas for you to try; not all are equally useful and not all of
them are equally easy to do. You are not expected to try all of them, but you
should experiment and report on your findings. Give some reasoning why you
eventually settle on a particular choice.

- Use an optimisation based on a small `Ecut` as an initial guess for an optimisation
  at the `Ecut` of interest. Question is how accurate the first optimisation should
  be converged before switching to the second.
- The same idea also works with `kgrid`.
- The quadratically convergent Newton algorithm can be seen as a steepest descent algorithm
  with the Hessian of the energy (Jacobian of the derivative `dE`) as the preconditioner.
  This suggests preconditioning the LBFGS inside `relax_batio3_full` by such a Hessian,
  see the [Optim documentation](https://julianlsolvers.github.io/Optim.jl/dev/algo/precondition/)
  for more details how to achieve this. Notice that computing the full Hessian is expensive
  and can only be done for very small `Ecut` and `kgrid` values.
- Adapt the tolerances of the SCF along the convergence of the geometry optimisation
  (see `tol` keyword argument in `batio3_energy_and_gradient`).

  This is unfortunately
  a bit annoying to do in Optim. Here is a code snippet, which uses a callback function
  to extract the most recent gradient norm as a measure for the convergence of the
  optimisation:
  ```julia
  function myoptimiser(....)
    gnorm = Ref(Inf)

    callback = state -> begin
        gnorm[] = state.g_norm   # also state.value, state.iteration
        false                    # return true to stop early
    end

    function make_fg(gnorm)
        function fg!(F, G, x)
            # gnorm[] is the gradient norm from the last accepted iteration
            # e.g. adaptive inner tolerance (capped, since gnorm[] = Inf initially)
            tol = min(1e-6, 1e-3 * gnorm[])
            # ... compute F and/or G using tol ...
        end
    end

    res = optimize(Optim.only_fg!(make_fg(gnorm)), x0, LBFGS(),
                   Optim.Options(; callback))
  end
  ```
- Some other idea you can think of ? For example, can the error estimates you developed be used in a creative way to inform your choices for `Ecut` already in the optimisation stage ?
"""

# ╔═╡ 1e5fb45d-4ad0-4d65-9791-281474645317
md"""
## Part 6: Conclusion

To conclude the project, we will zoom out a little from the concrete tasks.

"""

# ╔═╡ 0a667e3e-1b04-4d22-a3f3-f8d0a9df43bd
md"""
!!! warning "Task 6.1: Summary and takeaways from the project"

	Write a short summary of the main outcomes of your project (about one A4 page, can be submitted as a separate PDF).
	
	In your summary you should answer the following questions, making reference to the ideas and examples you explored in this project:
	
	- Provide the key ingredients to efficiently find the band structure of a material. How can error estimation help ? How can thinking about errors help ?
	- Why can it be useful to introduce certain errors (model, discretisation, floating-point) *on purpose* ?
	- Given the effort required to arrive at these results, are you satisfied with the outcome (think about efficiency improvements, sharpness of estimates, usefulness for the geometry optimisation algorithm obtained in Part 5, etc.)
	- Overall, what are your three key achievements in the project. Describe some ideas you could envision testing in follow up work. How could the ideas discussed here be connected to other parts of the class, e.g. the discussion on model error estimation or MLIPs.
"""

# ╔═╡ 9602aa11-8061-4820-ae4f-8b5985863fb8
md"""
!!! warning "Task 6.2: AI declaration"
    For working on this project you have the choice to use LLMs / AI tools (such as Claude or ChatGPT). Please truthfully declare your usage and answer the following questions. The questions and procedures are inspired from the [APS Journal's responsible AI usage website](https://journals.aps.org/authors/appropriate-use-ai-tools).

    - While working on the project you must keep a record for which parts use LLM tools. Any substantive use in the project must be declared.
    - Students should state:
      * LLM tool name and version
      * How the LLM assisted
      * How the students directed (prompting techniques) and verified the LLM output
      * If you used multiple tools all of them have to be declared with a separate answer to the above points for each of the tool.
    - This statement includes the use of LLMs to polish, condense, or otherwise lightly edit code or submitted text.

    - The long-term plan for the evolution of the course is to write a book about its contents. Please therefore do not blindly upload this exercise sheet or the course material to an LLM. Let me also remind you that both the online lecture notes as well as this document are in principle copyrighted material, where you do not own the copyright.
"""

# ╔═╡ 4f14ccfe-7162-4654-89f0-56ae6252a975
md"""
!!! tip "AI Declaration"
	
	LLM's (Gemini) have been used during the project, to help with debugging, edit the code to improve readability, or to quickly produce plots. They have also been used as aid for understanding/researching core concepts and to polish and structure text. 

"""

# ╔═╡ e589d763-216e-4d07-8c42-201cf7020c93
md"""
!!! warning "Task 6.3: Group atmosphere and distribution of work"
	Each team member individually should provide 4-5 sentences on their role in the project and the overall experience of working on the project as a group. We will open a separate task on moodle for you to return this feedback there, if you prefer.

	Some questions you should address:
	- Which tasks of the project did you mostly work on ?
	- How did you decide within the group to distribute the workload as such ?
	- In your opinion did each group member contribute equally to the project ?
	- Where could your specific expertise and background from your prior studies contribute most to the project and the exercises we did earlier in the semester?
	- Can you pinpoint aspects about your team members' study subject, which are relevant to the course (either the exercises or this project), which you learned from them in your discussions ?
"""

# ╔═╡ 05da115b-35c9-4919-bdbf-eaacf5df7e96
md"""
!!! tip "Group "
	Naji: I mostly worked on part 2 and part 4. We divided tasks based on personal preferences, while trying to keep the workload even. Each group member contributed equally. 

"""

# ╔═╡ Cell order:
# ╟─436c0704-0cb9-444b-918f-4d26fc05268a
# ╠═86889076-cc43-11f1-b8e1-b1c256252262
# ╟─0d3f3fb2-68f1-4a3f-9e1b-4c61114a09cd
# ╟─a9740f44-86b4-4c7c-84ef-ba065e2be93e
# ╟─9a721598-bcec-4071-a774-3b2d9dd77eb7
# ╟─c83b7e77-28a3-4d1f-a315-2c59eee5134e
# ╟─c93bab99-81f2-4e28-adb6-33c890644ac7
# ╠═9c630c72-27fb-4d46-a1fa-44802f12553d
# ╟─4bd0d4f5-de56-4a8e-9c4d-36004073c411
# ╟─a48ace23-d7e9-416d-bfac-ab3f636e0cd8
# ╟─9e431fe5-7b7c-4217-bbf3-861f3f6a0a2a
# ╠═a78e1830-f205-4f7b-9d68-3d183af311ae
# ╟─52f0babb-6ed4-4687-a2ed-27cb777a9482
# ╟─490f6e59-e04a-44a1-9625-520a3929d57e
# ╟─d3ec45b6-c8bf-4d40-9131-84d9a9653601
# ╠═849bc196-89e0-4cf8-856d-a0943792657c
# ╠═e11b06bb-0c75-49df-9985-1c555d771946
# ╟─c089aa93-91ab-41fe-84d9-759222d12cb3
# ╠═d531968e-04a2-4f9b-a1c8-1be62018bf30
# ╠═e9a5d384-7e2d-45a2-ac08-a34eaae18078
# ╟─a578c81c-8e47-4b25-8017-ef694cd1b13d
# ╠═4376cf04-2c93-4f3f-a89f-2defe163078a
# ╠═15e29343-30f6-4d68-bfa3-d14283985a25
# ╟─283a97c9-8975-4807-9b5c-c303f4a830b8
# ╠═e06f1089-56fe-409d-bd87-beb9895add85
# ╠═f724b839-2d27-45aa-a251-27462124de7f
# ╟─6a8103d6-e38b-4fe1-91bf-9b312c848ccd
# ╠═2376a93f-1472-41ca-a867-6e3c52f653a0
# ╠═09740792-4a26-4743-9215-c3ec0fea0dd8
# ╠═9bffe37b-6322-475e-87ba-f9a7a58adeb3
# ╠═d9f5b2cd-056d-44ce-9d06-e1a3a408258c
# ╟─2bc36bfb-1b8e-402a-b6a4-93adf89cdc15
# ╟─8020dfc7-c8dd-43d1-8f4c-09a3515b5036
# ╠═2ad7eceb-052b-4d2c-b6b5-9a6ab92b0d79
# ╠═bb946a3d-be84-4fbd-8b96-30cd51f937e6
# ╠═4c69cc97-8393-4e92-967c-a1d2b7b789a4
# ╠═e76c03eb-5790-4846-9ed5-ee03785e7763
# ╟─61c333b4-891c-4716-a814-9ea3be4d1f08
# ╠═5d7a742b-a14c-4966-b4b9-e069214ea95b
# ╠═aaf5a095-d6fd-43c1-a598-8153b27e7296
# ╠═4eb9a4d8-060d-4f76-8a15-7f5bba172d87
# ╟─97552ab6-d967-48c6-94eb-09d5ebc5e4fa
# ╠═a42f15be-25cc-41fa-9e4b-0742ff27eb40
# ╠═29f72418-3b3b-4aea-bbc5-d8c17b9c47b5
# ╠═dc502e74-54ea-4259-a3af-3f3d05dc3e6f
# ╟─6ff6066c-54a2-41b7-8e09-d80f81c7a522
# ╟─7653c7b4-3dd4-4c04-82e1-b31a684e78d0
# ╠═d2f38c77-8125-4174-ac01-6285ccc29873
# ╠═0674b590-e0b2-4aeb-839d-c45efb38f6fb
# ╟─c9756bba-9838-4d4a-9d60-0a8bead8d19d
# ╠═0f6a7c8c-353d-455c-8e5c-e5c9751b36f9
# ╠═bc6e8cf1-7616-4fc5-95d9-15d03728f08f
# ╠═f2da724c-9a35-4845-8873-b9f8eaab33f7
# ╠═c552431d-73ce-4e22-ac83-ff0b599b5c10
# ╠═37a8f564-1d7f-4b31-a8da-1dbaa84daf36
# ╟─1eb0dc48-fec8-4431-a4f6-a35b929e9ff9
# ╠═cca24193-78d3-47df-a6a0-a3498f2e886e
# ╠═38b11217-8d64-43bb-bf48-ce25a1c3f175
# ╠═5d3e7e23-429b-46ad-84cf-4b6ab5302298
# ╠═92e02be6-19dd-4c33-982d-cf353a2552b1
# ╟─0fef2253-5875-4294-b717-484725e13baa
# ╟─0628298f-2755-4be3-9d80-10ffd862f4c6
# ╟─bd40d8f5-4376-4c55-a6a0-5ba87a42518a
# ╟─551581a6-1e93-4e7b-9dd9-097aa753d702
# ╟─e431bf8e-7cde-4a09-8e4a-089d635bfea4
# ╟─6d7c5cb5-8951-4148-854c-23a68a565fe9
# ╟─82f11096-2fff-4ecf-b8fd-b514474c793c
# ╟─2469deb7-c537-47cd-9430-ff7643c9e279
# ╟─77289233-8009-4e39-b91c-f3ac94a65086
# ╟─fc4995d7-b5b7-4c7b-a67a-99a5e4889f04
# ╠═f86b7848-100c-4560-a1af-f75809d72272
# ╟─ec8b593f-5c6e-4a8a-bcf8-4e6475582e8d
# ╠═7a025b59-c8fc-4028-aa47-a9c297c4a7ac
# ╟─067523fc-c17d-4f80-9b6b-e31eaac7ef60
# ╠═f4c6046e-a366-409a-abeb-02522ea51347
# ╠═c0ca46ae-5262-4ad8-9f02-aa8c9c1370f2
# ╠═9dcc65bf-1f6c-410e-a933-68d227bd2c9e
# ╠═cd8fabce-c728-4fb2-bc92-59f22c972c54
# ╠═261a6e9a-c8b1-4976-9bc1-b463e5c811de
# ╠═1ecb7a8b-10e2-4da9-b60d-0e54a9dbd607
# ╟─8294484b-f11f-40e4-9506-37c9b4c2e5e3
# ╟─a4371699-019a-484e-a9b9-e5a0bf761dcf
# ╠═e2d80859-b26e-42e0-bbfc-5eaef7fb0467
# ╠═4df01373-0858-44b6-9ea6-4ff1d5b344b0
# ╟─36f9e1da-9677-476c-8516-b321762e9719
# ╠═1b6bc6c4-d62d-4f81-bbb5-948d6be1bd39
# ╠═c2942550-427f-4c71-af72-f468d7d4bb26
# ╟─eba3e75e-ba36-4d26-9399-07f681e6e4d1
# ╠═07abf477-595f-4939-8217-3a83cb24c24d
# ╠═af9660d4-d88c-4d8c-b7f2-ba4c207d9367
# ╟─98069eca-c0cc-4a3c-b000-e7e6854790f2
# ╟─4ed1f9ed-d404-4a1c-8613-652d1cdf9af5
# ╟─8ec195ed-3d64-4260-bfd3-94b6c985db7d
# ╠═2d2375bd-7575-48b9-86ba-6960c0954915
# ╟─6ff5fa3c-136c-4f6b-a56c-29dea1b09262
# ╟─0cf5d9e3-e13e-4e4b-8660-14d4c7670fdc
# ╠═055d2b4e-6bea-41ee-a9b7-1c5e1eea6587
# ╠═e221fb8e-dcf0-405a-9723-ce1ff95a8306
# ╠═8293b54b-d119-4fba-a337-b69efadf0ea6
# ╠═2c7fc9a6-9ff0-47ba-9731-19c63f47d5dc
# ╠═09d97b29-1ecb-4d7a-b6d6-e0244650b9ea
# ╠═47bd9a5b-4c71-4bc0-9f5c-11168e3e6316
# ╠═46882b9d-2a53-4281-9924-00c57583fc13
# ╟─1bd53d50-438c-464c-8873-b91667487a59
# ╟─aa80aa2c-f97f-4a9c-b294-c4698e8fb1eb
# ╟─b0b544c6-9538-4608-a322-f11fe5175c7d
# ╠═4c96c0c3-7e5f-45fa-87d4-d2d09a8473ed
# ╟─c4138d41-06fa-4864-9f72-e7dc50ec258d
# ╠═f73a742f-51f2-4cef-a8f1-b4f1ead0d03b
# ╠═74dee5ee-0def-4e64-bde2-7b899be4307e
# ╟─c7caf91b-6d1d-4f56-9a79-62be2bc507b3
# ╠═7a271fe4-e596-4a85-87c4-52e40752fba9
# ╠═85c743a6-3b7b-4c7b-985e-f7ae23124406
# ╠═66c698ff-01f0-42af-92ad-c239b7724b29
# ╠═ac392c67-9400-4cd1-98ec-cf98a4f8d938
# ╟─0fff299f-66e9-41f4-8b45-553be06f0dd5
# ╟─8e1288c0-8fea-4200-a2b3-c9012586e982
# ╟─a2468c41-f331-42a9-a3ce-7efdccb826d3
# ╟─b47f2384-95b0-478d-b056-e82ee4d13aca
# ╠═481c325f-6fe2-45dc-a7cf-0f011fec4269
# ╠═4b6d54d2-008c-4dcd-b93c-388438ffe892
# ╠═aa258a14-ecee-4c61-adfa-6f9b3bd9a11a
# ╟─ad1fe8a6-320c-4fde-b2a2-e9137dc43754
# ╟─f5a5651c-5fc7-4a6c-a051-823a4d2db05e
# ╟─2cff4248-4425-4d88-a52a-cb8e6db6e042
# ╟─b92cb13e-564c-47c0-9ef9-8ead35870f0d
# ╠═c1b0ab62-480f-4d0a-bdb2-bbe458ffadfa
# ╟─e2dba945-1b50-430b-9f73-54a9eb6723e9
# ╠═7b8d75e3-68b8-48be-b5c4-9007e2fa2824
# ╟─17c0def2-1ae5-490a-82dc-911b45fb4bd8
# ╠═8c578435-69aa-4026-bee3-9fb8c300314e
# ╠═b1e79523-277c-41c4-8725-2eda63c53553
# ╠═df146204-f9db-4151-8f98-5e4dab189757
# ╠═5f1c27ca-fdbc-4fa9-9fc4-a5627938d18b
# ╠═7a48c506-5739-40e2-9192-0b50ec99d6c4
# ╠═fff233e9-99a0-41e3-a64c-39e100519618
# ╟─f0ad0fb2-7ca3-41aa-92b8-541e868859e9
# ╟─0121df85-b82c-431e-a8de-9de6cdeffe0b
# ╠═3ae82066-3da1-4838-b43b-773c1576af93
# ╟─9c0b2f1d-d2a7-45a5-bbb5-f487bb2cf248
# ╟─79edbec0-9bc6-47b2-8d3a-eb66aad796b3
# ╟─d155ee6d-ed4d-4f62-b096-8ae2b0e41dfc
# ╟─09e2cb0b-af42-43a5-93ec-561ea8f6ec50
# ╠═c07725a8-53cc-4248-b924-d2b8996f9634
# ╠═582659bd-5f25-4020-bd29-0f01bfa137a4
# ╠═e662733e-6232-4326-8d27-e247b882dfb7
# ╠═17c0bce3-4004-4545-b038-d9d939695ed0
# ╠═474e85b0-30a0-4949-bda6-1d80992a271d
# ╟─9e5ef5c5-d205-4b18-ad75-e9a7ac58ef93
# ╟─6f376d11-8781-4815-8c4d-7c7576b23492
# ╟─1e5fb45d-4ad0-4d65-9791-281474645317
# ╟─0a667e3e-1b04-4d22-a3f3-f8d0a9df43bd
# ╟─9602aa11-8061-4820-ae4f-8b5985863fb8
# ╠═4f14ccfe-7162-4654-89f0-56ae6252a975
# ╟─e589d763-216e-4d07-8c42-201cf7020c93
# ╠═05da115b-35c9-4919-bdbf-eaacf5df7e96
