using JLD2

function _build_filename(results_dir::AbstractString, name::AbstractString, params::Union{Nothing, NamedTuple})

    # make sure the we dont write .jld2 twice in the name
    base = endswith(name, ".jld2") ? name[1:end-5] : String(name)
    isnothing(params) && return joinpath(results_dir, "$(base).jld2")

    parts = [
        "$(k)_$(v isa Tuple ? join(string.(v), "x") : replace(string(v), " " => "_"))"
        for (k, v) in pairs(params)
    ]
    return joinpath(results_dir, "$(base)_$(join(parts, "_")).jld2")
end

function run_or_load(
    heavy_func::Function,
    args...;
    name::AbstractString,
    params::Union{Nothing, NamedTuple} = nothing,
    kwargs...
)
    project_root = dirname(@__DIR__)
    results_dir = joinpath(project_root, "results")
    mkpath(results_dir)

    filename = _build_filename(results_dir, name, params)

    if isfile(filename)
        println("")
        println("***************************************************")
        println("Loading cached result from: $filename")
        println("***************************************************")
        println("")
        return JLD2.load(filename, "result")
    else
        println("")
        println("***************************************************")
        println("Cache not found in results/. Running calculation...")
        println("***************************************************")
        println("")
        result = heavy_func(args...; kwargs...)
        JLD2.jldsave(filename; result)
        println("")
        println("***************************************************")
        println("Saved new result to: $filename")
        println("***************************************************")
        println("")
        return result
    end
end




























