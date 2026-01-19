module MiniHydra

using Configurations
using TOML

export run, parse_overrides

# ------------------------------------------------------------
# CLI override parsing
# ------------------------------------------------------------

"""
    parse_overrides(args) -> Dict{String,String}

Extract Hydra-style overrides: `a.b.c=value`
Other arguments are ignored.
"""
function parse_overrides(::Type{T}, args) where T
    overrides = Dict{String,Any}()
    for arg in args
        occursin('=', arg) || continue
        k, v = split(arg, "=", limit = 2)

        field_type = T
        for subkey in split(k, ".")
            hasfield(field_type, Symbol(subkey)) ||
                error("Unknown config field in override: $k")
            field_type = fieldtype(field_type, Symbol(subkey))
        end
        v = field_type === String ? String(v) : parse(field_type, v)
        k = replace(k, "." => "_")
        overrides[k] = v
    end

    kwargs = Dict(Symbol(k) => v for (k, v) in overrides)
    return kwargs
end


# ------------------------------------------------------------
# Entry point (Hydra-style)
# ------------------------------------------------------------

"""
    run(::Type{T}; args=ARGS) where T

Hydra-style config loader:
- Optional config file as first argument
- Overrides via `a.b.c=value`
- `--print-config` prints final config and exits
"""
function run(::Type{T}; args=ARGS) where T
    args = copy(args)

    # Handle --print-config
    print_config = "--print-config" in args
    filter!(a -> a != "--print-config", args)


    # Optional config file
    config_path = nothing
    if !isempty(args) && !occursin('=', args[1])
        config_path = popfirst!(args)
    end

    # cfg = load_config(T, config_path)
    overrides = parse_overrides(T, args)

    println("[MiniHydra] Applying overrides: ", overrides)
    cfg = nothing
    if config_path === nothing
        cfg = Configurations.from_kwargs(T; overrides...)
    else
        cfg = Configurations.from_toml(T, config_path; overrides...)
    end

    if print_config
        println(cfg)
        exit()
    end

    return cfg
end

end # module
