###################################################
## By Omar Faris
## This code is a working example of an impedance controller using ROS2
## The code is self-contained in Julia and uses PythonCall.jl to communicate with ROS2
## The code subscribes to the topic /NS_1/franka/joint_states to get the Franka joint states
## The code publishes the desired external torques to the topic /NS_1/julia_torque_controller/external_torques
## Publisher topic is defined in a custom franka_ros2 example controlle
## Use franka joint states to initialize the Julia VMC, then run the loop to calculate the torques
## Publish your desired target end-effector position from ROS to the topic /target_from_ros
###################################################
## I will add more details about how it works and make it more readable later
###################################################
## Always run ros2 launch franka_bringup example.launch.py controller_name:=julia_torque_controller
## The custom julia_torque_controller executes published torques from Julia
## If the topic is empty, it executes zero torques (gravity compensation only)
###################################################
ENV["JULIA_PYTHONCALL_EXE"] = "/usr/bin/python3"

# --- Julia Imports ---
using PythonCall
using StaticArrays
using LinearAlgebra
using VMRobotControl
using VMRobotControl: _generalized_force!, virtual_mechanism_cache
using Base.Threads
using FileIO, UUIDs
using MeshIO
using Configurations

include("robot_ros_states.jl")
include("vmc_functions.jl")
include("ros2_functions.jl")

include("MiniHydra.jl")

@option struct SpringConfig
    stiffness::Float64 = 1000.0
    max_force::Float64 = 50.0
end

@option struct DamperConfig
    damping_factor::Float64 = 60.0
end

@option struct VMConfig
    tether_spring::SpringConfig = SpringConfig()
    tether_damper::DamperConfig = DamperConfig()
    max_stored_energy::Float64 = 2000.0
end

@option struct ROSConfig
    node_name::String = "virtual_model_controller_node"
    joint_state_topic::String = "/NS_1/franka/joint_states"
    torque_command_topic::String = "/NS_1/julia_torque_controller/external_torques"
    joint_state_command_topic::String = "/NS_1/julia_torque_controller/joint_states"
    robot_tether_points_topic::String = "/NS_1/franka/robot_tether_points"
    target_position_topic::String = "/target_from_ros"
end

@option struct ControllerConfig
    urdf_path::String = "URDFs/franka_description/urdfs/fr3.urdf"
    vm::VMConfig = VMConfig()
    ros::ROSConfig = ROSConfig()
    use_position_control::Bool = false
end

cfg = MiniHydra.run(ControllerConfig)
@info "Final config" cfg

# --- ROS 2 Python Modules ---
const rclpy = pyimport("rclpy")
const Node = pyimport("rclpy.node").Node

# --- ROS 2 Message Types ---
const JointState = pyimport("sensor_msgs.msg").JointState
const Float64MultiArray = pyimport("std_msgs.msg").Float64MultiArray
const MarkerArray = pyimport("visualization_msgs.msg").MarkerArray

const DESIRED_JOINT_ORDER = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7"
] # This is because the Franka joint order in ROS is different from the URDF order

robot_ndof = 7

robot_state = RobotState(robot_ndof, DESIRED_JOINT_ORDER)

# By default, the setup_ros() function contains joint states and torque publishers. An optional robot state publisher
# is also available in case torque control is not possible.

# To add more subscribers, define the data type you want to eventually use in the VMC control loop:

subscribers_data = (targets=Vector{Float64}(),
    tether_points=Vector{Tuple{String,SVector{3,Float64}}}()
)

# Then create thread-safe containers for each subscriber data:

data_from_ros = create_ros_data(subscribers_data)
# Now you can access the relevant data of ::ROSMessageData type to read and write as follows:
# data_from_ros.fields.(field_name).data > gives you the data of the field (e.g., targets, tether_points)
# You can also create custom structs if this doesn't fulfil your needs

# Then create your subscriber callback to write data into a struct:

mutable struct PointIntegralState
    accumulated_error::SVector{3,Float64}
    prev_pos::SVector{3,Float64}
    energy_tank::Float64
    is_initialized::Bool
end

# Initialize with zeroed values
function init_integral_state()
    return PointIntegralState(
        SVector(0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0),
        0.0,
        false
    )
end

function compute_integral_force!(
    state::PointIntegralState,
    current_pos::SVector{3,Float64},
    target_pos::SVector{3,Float64},
    dt::Float64;
    K_i_max::Float64=500.0,
    max_force::Float64=20.0,
    activation_radius::Float64=0.2,  # Starts accumulating at 10cm
    deadband_radius::Float64=0.002,  # Stops accumulating at 5mm
    tank_max_capacity::Float64=100.0
)
    if !state.is_initialized
        state.prev_pos = current_pos
        state.is_initialized = true
        return SVector(0.0, 0.0, 0.0)
    end

    error = target_pos - current_pos
    error_mag = norm(error)
    current_vel = (current_pos - state.prev_pos) / dt
    state.prev_pos = current_pos

    # 1. Deadband & Activation Logic
    if error_mag < deadband_radius
        # Inside the deadband: We are "close enough".
        # Set multiplier to 0 so we stop adding to the accumulator.
        activation_multiplier = 0.0
    else
        # Outside the deadband: Ramp up the gain as we get closer to the activation radius.
        # This uses a smooth linear falloff.
        activation_multiplier = clamp(1.0 - (error_mag / activation_radius), 0.0, 1.0)
    end

    current_Ki = K_i_max * activation_multiplier

    # 2. Update Accumulated Error
    if activation_multiplier > 0.0
        state.accumulated_error += error * dt
    else
        # When inside the deadband (or far outside the activation radius),
        # let the accumulated force "leak" very slowly.
        # This prevents the robot from holding unnecessary tension forever once settled.
        state.accumulated_error *= 0.99
    end

    raw_integral_force = current_Ki * state.accumulated_error

    # 3. Clamping / Anti-Windup
    force_mag = norm(raw_integral_force)
    if force_mag > max_force
        raw_integral_force = raw_integral_force * (max_force / force_mag)
        if current_Ki > 0.0
            state.accumulated_error = raw_integral_force / current_Ki
        end
    end

    # 4. Energy Tank (Passivity Check)
    power_injected = dot(raw_integral_force, current_vel)
    energy_change = power_injected * dt

    if energy_change > 0
        if state.energy_tank >= energy_change
            state.energy_tank -= energy_change
        else
            scaling = state.energy_tank / energy_change
            raw_integral_force *= scaling
            state.energy_tank = 0.0
        end
    else
        state.energy_tank = min(state.energy_tank - energy_change, tank_max_capacity)
    end

    return raw_integral_force
end

function robot_tether_points_callback(pymsg, tether_points::ROSMessageData)

    yield()

    local_tether_points = Vector{Tuple{String,SVector{3,Float64}}}()
    for marker in pymsg.markers
        x = pyconvert(Float64, marker.pose.position.x)
        y = pyconvert(Float64, marker.pose.position.y)
        z = pyconvert(Float64, marker.pose.position.z)
        frame_id = pyconvert(String, marker.header.frame_id)

        push!(local_tether_points, (frame_id, SVector(x, y, z)))
    end
    update_ros_data!(tether_points, local_tether_points)
end

function target_callback(pymsg, targets::ROSMessageData)

    yield()

    local_targets = pyconvert(Vector{Float64}, pymsg.data)
    update_ros_data!(targets, local_targets)
end

# Then define the extra subscribers by their topics, ROS message types, and the callback function:
extra_subs = [
    (
        topic=cfg.ros.robot_tether_points_topic,
        msg_type=MarkerArray,
        callback=(msg) -> robot_tether_points_callback(msg, data_from_ros.fields.tether_points),
        qos_depth=1
    ),
    (
        topic=cfg.ros.target_position_topic,
        msg_type=Float64MultiArray,
        callback=(msg) -> target_callback(msg, data_from_ros.fields.targets),
        qos_depth=1
    )
]

ros_task, publishers, node = setup_ros(cfg, extra_subs)

# # --- VMRobotControl Setup ---
# Define your VMC
try
    FileIO.add_format(format"DAE", (), ".dae", [:DigitalAssetExchangeFormatIO => UUID("43182933-f65b-495a-9e05-4d939cea427d")])
catch
end
cfg_urdf = URDFParserConfig(; suppress_warnings=true, parse_visuals=false) # This is just to hide warnings about unsupported URDF features
module_path = joinpath(splitpath(splitdir(pathof(VMRobotControl))[1])[1:end-1])


if !isfile(cfg.urdf_path)
    urdf_path = joinpath(module_path, cfg.urdf_path)
else
    urdf_path = cfg.urdf_path
end
robot = parseURDF(urdf_path, cfg_urdf)

add_gravity_compensation!(robot, VMRobotControl.DEFAULT_GRAVITY)

upper_L = Float64[]
lower_L = Float64[]
stiffness_limits = [150.0, 150.0, 150.0, 250.0, 30.0, 50.0, 30.0]
offset = [0.4, 0.2, 0.4, 0.2, 0.4, 0.2, 0.4]
joint_limits = cfg_urdf.joint_limits
for i in 1:7
    limits = joint_limits["fr3_joint$i"]
    push!(upper_L, limits.upper - offset[i])
    push!(lower_L, limits.lower + offset[i])
    add_coordinate!(robot, JointSubspace("fr3_joint$i"); id="J$i")
    add_component!(robot, TanhDamper(0.5, 0.5, "J$i"); id="Joint damper $i")
end

tether_points = wait_for_message_data(data_from_ros.fields.tether_points, 300.0) # This function blocks until data is received
# For convenience, it also returns the latest data received

# NOTE: There is also a wait_for_ros_state function in ros2_function.jl, if needed
# It can be used to block until the first robot state message is received

println("Tether points received: ", length(tether_points))

i = 1
for (frame_id, position) in tether_points
    # remove the namespace and change panda to fr3
    frame_id = split(frame_id, "/")[end]
    println("Adding tether point $i at frame $frame_id at position $position")
    add_coordinate!(robot, FramePoint(frame_id, position); id="Tether point $i")
    global i += 1
end

add_coordinate!(robot, FramePoint("fr3_link8", SVector(0.0, 0.0, 0.1034)); id="TCP position")
add_coordinate!(robot, FramePoint("fr3_link8", SVector(0., 0.08, 0.0)); id="L TCP")
add_coordinate!(robot, FramePoint("fr3_link8", SVector(0., -0.08, 0.0)); id="R TCP")

vm_robot = deepcopy(robot)

vms = VirtualMechanismSystem("franka_impedance_control", robot, vm_robot)
vm = vms.virtual_mechanism
root = root_frame(vms.robot)

num_tether_points = i - 1

# set target position
# add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.4, 0.0, 0.4))); id="Target position")
for i in 1:num_tether_points
    add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.4 + 0.01 * i, 0.0, 0.4))); id="Target position $i")
end

offset_repulsion = 0.01
add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.2, 0.2, offset_repulsion))); id="TCP repulsion point 1")
add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.2, 0.2, offset_repulsion))); id="TCP repulsion point 2")

# --- Virtual Mechanism Setup ---
for robot_type in ["robot", "virtual_mechanism"]
    for i in 1:num_tether_points
        # define positional error
        add_coordinate!(vms, CoordDifference(".$robot_type.Tether point $i", "Target position $i"); id="$robot_type Position error $i")

        # attach virtual components to positional error

        max_force = cfg.vm.tether_spring.max_force
        if i > 10
            max_force *= 1.8
        end
        stiffness = cfg.vm.tether_spring.stiffness
        add_component!(vms, TanhSpring("$robot_type Position error $i"; max_force=max_force, stiffness=stiffness); id="$robot_type Spring $i")
        D = cfg.vm.tether_damper.damping_factor
        add_component!(vms, LinearDamper(D, "$robot_type Position error $i"); id="$robot_type Linear Damper $i")
    end
    println("Added tether point virtual components to $robot_type")
end

max_force_repulsion = 0.001
add_coordinate!(vms, CoordDifference(".robot.TCP position", "TCP repulsion point 1"); id="robot repulsion error")
add_component!(vms, GaussianSpring("robot repulsion error"; max_force=-max_force_repulsion, width=0.01); id="robot repulsion spring")

add_coordinate!(vms, CoordDifference(".virtual_mechanism.TCP position", "TCP repulsion point 2"); id="virtual robot repulsion error")
add_component!(vms, GaussianSpring("virtual robot repulsion error"; max_force=-max_force_repulsion, width=0.01); id="virtual robot repulsion spring")

# --- Control Logic Functions ---
# These functions now read from/write to the shared control_args dictionary

# Now use f_setup and f_control for any additional subscriber data you want to use in the control loop
function f_setup(cache)

    wait_for_targets = wait_for_message_data(data_from_ros.fields.targets, 300.0) # Wait for target positions to be received

    virtual_joints_ids = Any[]
    for i in 1:7
        push!(virtual_joints_ids, get_compiled_coordID(cache, ".virtual_mechanism.J$i"))
    end

    joints_ids = [get_compiled_coordID(cache, ".robot.J$i") for i in 1:7]

    robot_points_ids = [get_compiled_coordID(cache, ".robot.Tether point $i") for i in 1:num_tether_points]


    # This function populates the shared dictionary with initial values
    target_positions = [get_compiled_coordID(cache, "Target position $i") for i in 1:num_tether_points]

    # for i in 1:num_tether_points
    #     target_coord_id = get_compiled_coordID(cache, "Target position $i")
    #     push!(target_positions, target_coord_id)
    # end

    # target_position = get_compiled_coordID(cache, "Target position")
    tcp_position = get_compiled_coordID(cache, ".robot.TCP position")
    tcp_position_virtual = get_compiled_coordID(cache, ".virtual_mechanism.TCP position")
    repulsion_position = get_compiled_coordID(cache, "TCP repulsion point 1")
    repulsion_position_virtual = get_compiled_coordID(cache, "TCP repulsion point 2")

    # Create an array of independent integral states, one for each tether point
    integral_states = [init_integral_state() for _ in 1:num_tether_points]

    # Pre-fill their individual energy tanks
    for state in integral_states
        state.energy_tank = 50.0
    end

    return virtual_joints_ids, target_positions, tcp_position, tcp_position_virtual, repulsion_position, repulsion_position_virtual, joints_ids, data_from_ros, robot_points_ids, integral_states
    # NOTE: apparently adding data_from_ros to the returned args helps with speed inside f_control
end
global counter = 0

function f_control(cache, t, args, dt)
    virtual_joints_ids, target_positions, tcp_position, tcp_position_virtual, repulsion_position, repulsion_position_virtual, joints_ids, data_from_ros_fcontrol, robot_points_ids, integral_states = args
    global counter

    new_target = read_ros_message_data(data_from_ros_fcontrol.fields.targets)
    l = length(new_target)

    # print("Received new target from ROS: ", new_target, "\n")
    for i in 1:Int(l / 3)
        idx = (i - 1) * 3 + 1
        cache[target_positions[i]].coord_data.val[] = SVector(new_target[idx], new_target[idx+1], new_target[idx+2])
        # print("Updated target position $i to ", cache[target_positions[i]].coord_data.val[], "\n")
    end

    tcp_pos = configuration(cache, tcp_position)
    tcp_pos_virtual = configuration(cache, tcp_position_virtual)
    cache[repulsion_position].coord_data.val[] = SVector(tcp_pos[1], tcp_pos[2], offset_repulsion)
    cache[repulsion_position_virtual].coord_data.val[] = SVector(tcp_pos_virtual[1], tcp_pos_virtual[2], offset_repulsion)
    if counter % 20 == 0
        # println("Time: ", t)
        # println("Virtual robot tcp position: ", tcp_pos_virtual, "\n")
        counter = 0
    end
    counter += 1

    uᵣ, uᵥ = get_u(cache)
    current_joint_vals = [configuration(cache, id) for id in joints_ids]

    for i in 1:7
        val = current_joint_vals[i][1]
        if val < lower_L[i]
            force_lower = stiffness_limits[i] * (lower_L[i] - val)
            uᵣ[i] += force_lower
        elseif val > upper_L[i]
            force_upper = stiffness_limits[i] * (upper_L[i] - val)
            uᵣ[i] += force_upper
        end
    end

    for i in 1:num_tether_points
        current_pos = configuration(cache, robot_points_ids[i])
        target_pos = cache[target_positions[i]].coord_data.val[]

        # Pass the specific state for point 'i'
        integral_force_i = compute_integral_force!(
            integral_states[i],
            current_pos,
            target_pos,
            dt;
            K_i_max=300.0,
            max_force=15.0,
            activation_radius=0.08,
            deadband_radius=0.005
        )

        J = jacobian(cache, robot_points_ids[i])
        mul!(uᵣ, J', integral_force_i, 1.0, 1.0)
    end

    # print("Current TCP position: ", configuration(cache, tcp_position), "\n")
    # println(_generalized_force!(virtual_mechanism_cache(cache)))
end

cvms = compile(vms)
qᵛ = Float64[]

if cfg.use_position_control
    qᵛ = [0.0, pi / 4, 0.0, -pi / 4, 0.0, 0.0, 0.0]
end

ros_vm_controller(cvms, qᵛ, publishers; f_control, f_setup)
