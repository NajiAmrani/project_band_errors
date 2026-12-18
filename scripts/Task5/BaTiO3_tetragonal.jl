batio3_tetragonal(p::ComponentArray) = batio3_tetragonal(; p...)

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
        :O  => SVector{3,T}(0.5, 0.5, z_O1),
        :O  => SVector{3,T}(0.5, 0.0, z_O2),
        :O  => SVector{3,T}(0.0, 0.5, z_O2),
    ]
    periodic_system(atoms, box; fractional=true)
end

function batio3_energy_and_gradient_from_scfres(scfres, p)
    E = scfres.energies.total
    F_Ba, F_Ti, F_O1, F_O2a, F_O2b = compute_forces_cart(scfres)
    σ = compute_stresses_cart(scfres)
    a = p.a
    η = p.c_over_a
    c = η * a
    Ω = scfres.basis.model.unit_cell_volume
    dE_zTi = -F_Ti[3] * c
    dE_zO1 = -F_O1[3] * c
    dE_zO2 = -(F_O2a[3] + F_O2b[3]) * c
    dE_a = Ω * tr(σ) / a
    dE_η = Ω * σ[3, 3] / η
    dE = ComponentVector(a=dE_a, c_over_a=dE_η,
                         z_Ti=dE_zTi, z_O1=dE_zO1, z_O2=dE_zO2)
    (; E, dE)
end
