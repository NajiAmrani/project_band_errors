
Ecut_rough = ...    
Ecut_converged = ...
kgrid = (2, 2, 2)


basis_rough = PlaneWaveBasis(model; kgrid=kgrid, Ecut=Ecut_rough)
scfres_rough = self_consistent_field(basis_rough)

basis_converged = PlaneWaveBasis(model; kgrid=kgrid, Ecut=Ecut_converged)
scfres_converged = self_consistent_field(basis_converged)


moltiplicators = [ 2.0,2.1,2.2,2.3,2.5, 3.0, 3.5]
Eref_array_rough = Ecut_rough .* moltiplicators
Eref_array_converged = Ecut_converged .* moltiplicators

norme_rough = Float64[]
Gap_estimate_rough = Float64[]

norme_converged = Float64[]
Gap_estimate_converged= Float64[]
estimate_in_band_rough = Float64[]
estimate_in_band_converged= Float64[]


# Now I am analyzing only the first band (later we can take the mean over all bands)
band_idx = 1

# Rough parameter residual computation
for Eref in Eref_array_rough
    basis_ref = PlaneWaveBasis(model; kgrid=kgrid, Ecut=Eref)
    #we are not changing the ψ, only embedding them  in a bigger vector space 
    ψ_ref = DFTK.transfer_blochwave(scfres_rough.ψ, basis_rough, basis_ref)
    ρ_ref = DFTK.transfer_density(scfres_rough.ρ, basis_rough, basis_ref)

    hamr = Hamiltonian(basis_ref; ρ=ρ_ref)
    hamψ_Γ = hamr[1] * ψ_ref[1]
    
    for band_idx in 1:23
        

        if band_idx==1
            λ_cut = scfres_rough.eigenvalues[1][band_idx]
            λ_cut_next = scfres_rough.eigenvalues[1][band_idx+1]

            residuo = hamψ_Γ[:, band_idx] - λ_cut * ψ_ref[1][:, band_idx]
            residuo_next = hamψ_Γ[:, band_idx+1] - λ_cut_next * ψ_ref[1][:, band_idx+1]
            
            estimate=abs(λ_cut-λ_cut_next)-norm(residuo_next)
        elseif band_idx==23
            λ_cut = scfres_rough.eigenvalues[1][band_idx]
            λ_cut_prev= scfres_rough.eigenvalues[1][band_idx-1]
            
            residuo = hamψ_Γ[:, band_idx] - λ_cut * ψ_ref[1][:, band_idx]
            residuo_prev = hamψ_Γ[:, band_idx-1] - λ_cut_prev * ψ_ref[1][:, band_idx-1]
            
            estimate=abs(λ_cut-λ_cut_prev)-norm(residuo_prev)

        else
            λ_cut = scfres_rough.eigenvalues[1][band_idx]
            λ_cut_next = scfres_rough.eigenvalues[1][band_idx+1]
            λ_cut_prev= scfres_rough.eigenvalues[1][band_idx-1]

            residuo = hamψ_Γ[:, band_idx] - λ_cut * ψ_ref[1][:, band_idx]
            residuo_next = hamψ_Γ[:, band_idx] - λ_cut_next * ψ_ref[1][:, band_idx+1]
            residuo_prev = hamψ_Γ[:, band_idx-1] - λ_cut_prev * ψ_ref[1][:, band_idx-1]

            estimate=min(abs(λ_cut-λ_cut_next)-norm(residuo_next),abs(λ_cut-λ_cut_prev)-norm(residuo_prev))

        end
        estimate=(norm(residuo)^2)/estimate
        push!(estimate_in_band_rough,estimate)
        push!(residual_in_band_rough,norm(residuo))
        
    end   


    push!(norme_rough, max(residual_in_band_rough))
    push!(Gap_estimate_rough,max(estimate_in_band_rough))
    
end

#  Converged parameter residual computation
for Eref in Eref_array_converged
    basis_ref = PlaneWaveBasis(model; kgrid=kgrid, Ecut=Eref)
    
    ψ_ref = DFTK.transfer_blochwave(scfres_converged.ψ, basis_converged, basis_ref)
    ρ_ref = DFTK.transfer_density(scfres_converged.ρ, basis_converged, basis_ref)

    hamr = Hamiltonian(basis_ref; ρ=ρ_ref)
    hamψ_Γ = hamr[1] * ψ_ref[1]
    

    λ_cut = scfres_converged.eigenvalues[1][band_idx]
    λ_cut_2 = scfres_converged.eigenvalues[2][band_idx]

    residuo = hamψ_Γ[:, band_idx] - λ_cut * ψ_ref[1][:, band_idx]
    residuo_2 = hamψ_Γ[:, band_idx] - λ_cut_2 * ψ_ref[1][:, band_idx]
    
    #We now compute a  gap estimate by combining Kato-Temple and Bauer-Fike
    estimate=abs(λ_cut-λ_cut_2)-norm(residuo_2)

    push!(norme_converged, norm(residuo))
    push!(Gap_estimate_converged, estimate)

end

#Logaritmic scale Plots
p1 = plot(moltiplicators, norme_rough, 
          marker=:circle, linewidth=2, color=:red,
          label="Rough Ecut",
          xlabel="Eref / Ecut", 
          ylabel="Norma del residuo ||r||",
          yaxis=:log10,
          title="Convergenza del Residuo (Bauer-Fike)")

plot!(p1, moltiplicators, norme_converged, 
      marker=:square, linewidth=2, color=:blue,
      label="Converged Ecut")

# Normalized Plots (we divide by the first residual)
p2 = plot(moltiplicators, norme_rough ./ norme_rough[1], 
          marker=:circle, linewidth=2, color=:darkorange,
          label="Rough (Normalizzato)",
          xlabel="Eref / Ecut", 
          ylabel="||r|| / ||r||_iniziale",
          title="Dinamica di stabilizzazione del Plateau")

plot!(p2, moltiplicators, norme_converged ./ norme_converged[1], 
      marker=:square, linewidth=2, color=:cyan,
      label="Converged (Normalizzato)")


plot(p1, p2, layout=(1, 2), size=(950, 450), margin=5Plots.mm)

#Now, we want to have an estimate to the  Kato-Temple delta
#To do so, we use Bauer-Fike estimate
