using StaticArrays, Base.Threads

mutable struct RobotState
    # Data fields
    q::Vector{Float64}          # Joint positions
    dq::Vector{Float64}         # Joint velocities
    ordered_joint_names::Vector{String}  # Joint names in order
    
    # Thread safety
    lock::ReentrantLock
    new_data_available::Bool    # Flag to signal fresh data

    function RobotState(ndof::Int, names::Vector{String}=String[])
        new(zeros(ndof), zeros(ndof), names, ReentrantLock(), false)
    end
end

mutable struct ROSMessageData{T}
    data::T
    lock::ReentrantLock
    new_data_available::Bool

    function ROSMessageData(val::T) where T
        new{T}(val, ReentrantLock(), false)
    end
end

struct DataFromROS{T}
    fields::T
end

function create_ros_data(user_config::NamedTuple)
    # Here we create the structs from the user input
    wrapped_fields = map(x -> ROSMessageData(x), user_config)
    return DataFromROS(wrapped_fields)
end