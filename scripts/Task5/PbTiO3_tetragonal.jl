pbtio3_tetragonal(p::ComponentArray) = pbtio3_tetragonal(; p...)

function pbtio3_tetragonal(; a, c_over_a, z_Ti, z_O1, z_O2)
    T = promote_type(typeof(a), typeof(c_over_a),
                     typeof(z_Ti), typeof(z_O1), typeof(z_O2))
    c = c_over_a * a
    
    box = (SVector{3}(T[a, 0, 0] .* u"bohr"),
           SVector{3}(T[0, a, 0] .* u"bohr"),
           SVector{3}(T[0, 0, c] .* u"bohr"))
    atoms = [
        :Pb => SVector{3,T}(0.0, 0.0, 0   ),
        :Ti => SVector{3,T}(0.5, 0.5, z_Ti),
        :O  => SVector{3,T}(0.5, 0.5, z_O1),     # apical O1
        :O  => SVector{3,T}(0.5, 0.0, z_O2),     # equatorial O2a
        :O  => SVector{3,T}(0.0, 0.5, z_O2),     # equatorial O2b
    ]

    periodic_system(atoms, box; fractional=true)
end
