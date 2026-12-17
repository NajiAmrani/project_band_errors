using Serialization
using DFTK # helpful so types referenced inside the saved NamedTuple are defined

data = open("full_geom_grid_results/PBE_E60_k5.jls", "r") do io
    deserialize(io)
end

println("Type: ", typeof(data))
println("Fields: ", propertynames(data)) # or keys(data) if it's a Dict