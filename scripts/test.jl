using Serialization
using DFTK # helpful so types referenced inside the saved NamedTuple are defined

data = open("struct_corr_results/PBE_E30_Eref170_k4.jls", "r") do io
    deserialize(io)
end

println("Type: ", typeof(data))
println("Fields: ", propertynames(data)) # or keys(data) if it's a Dict
print(data)