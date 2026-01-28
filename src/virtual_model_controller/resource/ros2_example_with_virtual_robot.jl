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
using VMRobotControl: robot_ndof, _generalized_force!, virtual_mechanism_cache
using Base.Threads
using FileIO, UUIDs
using MeshIO
using Configurations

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
    dt::Float64 = 0.005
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
    vm::VMConfig = VMConfig()
    ros::ROSConfig = ROSConfig()
end

controller_cfg = MiniHydra.run(ControllerConfig)
@info "Final config" controller_cfg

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
    ]

# The Channel is typed to our custom struct
state_channel = Channel{Vector{Float64}}(1)
target_channel = Channel{Vector{Float64}}(1)
tether_points_channel = Channel{Vector{Tuple{String, SVector{3, Float64}}}}(1)

# --- 3. The Callback (Producer) ---
# KEEPS IT SIMPLE! Just convert and send.
function joint_state_callback(pymsg, state_channel::Channel{Vector{Float64}})

    local names::Vector{String}
    local positions::Vector{Float64}
    local velocities::Vector{Float64}

    # 1. Convert ALL required data from Python types
    names = pyconvert(Vector{String}, pymsg.name)
    positions = pyconvert(Vector{Float64}, pymsg.position)
    velocities = pyconvert(Vector{Float64}, pymsg.velocity)

    try
        # 2. Create lookup maps (Dictionaries)
        #    This maps each joint name to its current position and velocity
        pos_map = Dict(zip(names, positions))
        vel_map = Dict(zip(names, velocities))

        # 3. Pre-allocate the 14-element array
        state_array = Vector{Float64}(undef, 14)

        # 4. Fill the array in the correct order
        for (i, joint_name) in enumerate(DESIRED_JOINT_ORDER)
            # Check if the joint exists in our map (prevents KeyErrors)
            if !haskey(pos_map, joint_name) || !haskey(vel_map, joint_name)
                @warn "Joint '$joint_name' not found in received message. Skipping."
                return
            end

            # Assign position
            state_array[i] = pos_map[joint_name]

            # Assign velocity (offset by 7)
            state_array[i + 7] = vel_map[joint_name]
        end
        put!(state_channel, state_array)

    catch e
        println("Error in callback while creating array:")
        showerror(stdout, e)
    end
end


function target_callback(pymsg, target_channel::Channel{Vector{Float64}})

    local target::Vector{Float64}

    target = pyconvert(Vector{Float64}, pymsg.data)

    try
        # 3. Pre-allocate the 14-element array
        target_array = Vector{Float64}(undef, length(target))
        target_array .= target
        if isready(target_channel)
            take!(target_channel)
        end
        # println("Received target position with ", length(target_array), " elements.")
        put!(target_channel, target_array)
    catch e
        println("Error in callback while creating array:")
        showerror(stdout, e)
    end
end

function robot_tether_points_callback(pymsg, tether_points_channel::Channel{Vector{Tuple{String, SVector{3, Float64}}}})

    # println("Received tether points message with ", pymsg.markers.__len__(), " markers.")
    # local points::Vector{Float64}

    # num_markers = Int(pymsg.markers.__len__())
    # points = Float64[]
    tether_points = Vector{Tuple{String, SVector{3, Float64}}}()
    for marker in pymsg.markers
        x = pyconvert(Float64, marker.pose.position.x)
        y = pyconvert(Float64, marker.pose.position.y)
        z = pyconvert(Float64, marker.pose.position.z)
        frame_id = pyconvert(String, marker.header.frame_id)

        push!(tether_points, (frame_id, SVector(x, y, z)))
    #     push!(points, marker.pose.position.x)
    #     push!(points, marker.pose.position.y)
    #     push!(points, marker.pose.position.z)
        # println("frame $frame_id at position: (", marker.pose.position.x, ", ", marker.pose.position.y, ", ", marker.pose.position.z, ")")
    end

    try
        if isready(tether_points_channel)
            take!(tether_points_channel)
        end
        # println("Putting tether points dictionary with ", length(tether_points), " entries into channel.")
        put!(tether_points_channel, tether_points)
    catch e
        println("Error in callback while creating dictionary:")
        showerror(stdout, e)
    end

    # try
    #     # 3. Pre-allocate the array
    #     points_array = Vector{Float64}(undef, length(points))
    #     points_array .= points
    #     if isready(tether_points_channel)
    #         take!(tether_points_channel)
    #     end
    #     put!(tether_points_channel, points_array)
    # catch e
    #     println("Error in callback while creating array:")
    #     showerror(stdout, e)
    # end
end


function setup_ros()
    rclpy.init()
    node = nothing

    try
        node = Node(controller_cfg.ros.node_name)

        torque_topic = controller_cfg.ros.torque_command_topic
        torque_publisher = node.create_publisher(
            Float64MultiArray,
            torque_topic,
            10  # QoS profile depth
        )
        println("Publisher created for topic: $torque_topic")

        joint_state_command_topic = controller_cfg.ros.joint_state_command_topic
        joint_state_publisher = node.create_publisher(
            JointState,
            joint_state_command_topic,
            10  # QoS profile depth
        )
        println("Publisher created for topic: $joint_state_command_topic")

        py_callback_wrapper = (pymsg) -> joint_state_callback(pymsg, state_channel)

        sub = node.create_subscription(
            JointState,
            controller_cfg.ros.joint_state_topic,
            py_callback_wrapper,
            10
        )

        tether_points_callback_wrapper = (tether_msg) -> robot_tether_points_callback(tether_msg, tether_points_channel)
        tether_points_sub = node.create_subscription(
            MarkerArray,
            controller_cfg.ros.robot_tether_points_topic,
            tether_points_callback_wrapper,
            10
        )

        target_callback_wrapper = (target_msg) -> target_callback(target_msg, target_channel)

        sub_target = node.create_subscription(
            Float64MultiArray,
            controller_cfg.ros.target_position_topic,
            target_callback_wrapper,
            10
        )

        println("Starting ROS 2 spin in a background task...")
        ros_task = Threads.@spawn begin
            try
                @info "ros thread" Threads.threadid()
                while true
                    rclpy.spin_once(node, timeout_sec=0)
                    sleep(0)  # Yield to allow other tasks to run
                end
            catch e
                println("Exception caught in ROS spin task:")
                showerror(stdout, e)
            end
        end
        println("Main Julia loop is running. Waiting for data...")

        return ros_task, joint_state_publisher, torque_publisher, node
    catch e
        println("Exception caught during ROS setup:")
        showerror(stdout, e)
        if !isnothing(node)
            node.destroy_node()
        end
        rclpy.shutdown()
        rethrow(e)
    end
end


ros_task, joint_state_publisher, torque_publisher, node = setup_ros()

# # --- VMRobotControl Setup ---

@info "Loadings robot URDF"
try
    FileIO.add_format(format"DAE", (), ".dae", [:DigitalAssetExchangeFormatIO => UUID("43182933-f65b-495a-9e05-4d939cea427d")])
catch
end
cfg = URDFParserConfig(;suppress_warnings=true) # This is just to hide warnings about unsupported URDF features
module_path = joinpath(splitpath(splitdir(pathof(VMRobotControl))[1])[1:end-1])
robot = parseURDF(joinpath(module_path, "URDFs/franka_description/urdfs/fr3.urdf"), cfg)
@info "Loaded robot URDF"

add_gravity_compensation!(robot, VMRobotControl.DEFAULT_GRAVITY)

joint_limits = cfg.joint_limits
for i in 1:7
    limits = joint_limits["fr3_joint$i"]
    add_coordinate!(robot, JointSubspace("fr3_joint$i"); id="J$i")
    add_component!(robot, TanhDamper(0.5, 0.5, "J$i"); id="Joint damper $i")
    add_deadzone_springs!(robot, 20.0, (limits.lower + 0.1, limits.upper - 0.1), "J$i")
end

tether_points = take!(tether_points_channel)
println("Tether points received: ", length(tether_points))

i = 1
for (frame_id, position) in tether_points
    # remove the namespace and change panda to fr3
    frame_id = replace(split(frame_id, "/")[end], "panda" => "fr3")
    println("Adding tether point $i at frame $frame_id at position $position")
    add_coordinate!(robot, FramePoint(frame_id, position); id="Tether point $i")
    global i += 1
end

add_coordinate!(robot, FramePoint("fr3_link8", SVector(0.0, 0.0, 0.1034)); id="TCP position")
add_coordinate!(robot, FramePoint("fr3_link8", SVector(0.,  0.08, 0.0)); id="L TCP")
add_coordinate!(robot, FramePoint("fr3_link8", SVector(0., -0.08, 0.0)); id="R TCP")

vm_robot = deepcopy(robot)

vms = VirtualMechanismSystem("franka_impedance_control", robot, vm_robot)
vm = vms.virtual_mechanism
root = root_frame(vms.robot)

num_tether_points = i - 1

# set target position
# add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.4, 0.0, 0.4))); id="Target position")
for i in 1:num_tether_points
    add_coordinate!(vms, ReferenceCoord(Ref(SVector(0.4 + 0.01*i, 0.0, 0.4))); id="Target position $i")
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
        max_force = controller_cfg.vm.tether_spring.max_force
        stiffness = controller_cfg.vm.tether_spring.stiffness
        add_component!(vms, TanhSpring("$robot_type Position error $i"; max_force=max_force, stiffness=stiffness); id="$robot_type Spring $i")
        D = controller_cfg.vm.tether_damper.damping_factor
        add_component!(vms, LinearDamper(D, "$robot_type Position error $i"); id="$robot_type Linear Damper $i")
    end
    println("Added tether point virtual components to $robot_type")
end

max_force_repulsion = 50.0
add_coordinate!(vms, CoordDifference(".robot.TCP position", "TCP repulsion point 1"); id="robot repulsion error")
add_component!(vms, GaussianSpring("robot repulsion error"; max_force=-max_force_repulsion, width=0.01); id="robot repulsion spring")

add_coordinate!(vms, CoordDifference(".virtual_mechanism.TCP position", "TCP repulsion point 2"); id="virtual robot repulsion error")
add_component!(vms, GaussianSpring("virtual robot repulsion error"; max_force=-max_force_repulsion, width=0.01); id="virtual robot repulsion spring")

# --- Control Logic Functions ---
# These functions now read from/write to the shared control_args dictionary

function f_setup(cache)
    fr3_coords_ids = Any[]
    for i in 1:7
        push!(fr3_coords_ids, get_compiled_coordID(cache, ".virtual_mechanism.J$i"))
    end

    # This function populates the shared dictionary with initial values
    target_positions = Any[]
    for i in 1:num_tether_points
        target_coord_id = get_compiled_coordID(cache, "Target position $i")
        push!(target_positions, target_coord_id)
    end

    # target_position = get_compiled_coordID(cache, "Target position")
    tcp_position = get_compiled_coordID(cache, ".robot.TCP position")
    tcp_position_virtual = get_compiled_coordID(cache, ".virtual_mechanism.TCP position")
    repulsion_position = get_compiled_coordID(cache, "TCP repulsion point 1")
    repulsion_position_virtual = get_compiled_coordID(cache, "TCP repulsion point 2")
    return fr3_coords_ids, target_positions, tcp_position, tcp_position_virtual, repulsion_position, repulsion_position_virtual
end
global counter = 0

function f_control(cache, t, args, dt)
    fr3_coords_ids, target_positions, tcp_position , tcp_position_virtual, repulsion_position, repulsion_position_virtual = args
    global counter
    # println("channel ready status: ", isready(target_channel))
    if isready(target_channel)
        # println("Updating target positions at time ", t)
        new_target = take!(target_channel)
        l = length(new_target)

        for i in 1:Int(l/3)
            idx = (i-1)*3 + 1
            cache[target_positions[i]].coord_data.val[] = SVector(new_target[idx], new_target[idx+1], new_target[idx+2])
        end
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
    # print("Current TCP position: ", configuration(cache, tcp_position), "\n")
    # println(_generalized_force!(virtual_mechanism_cache(cache)))
end


function ros_vm_controller(
        vms,
        qᵛ;
        gravity=VMRobotControl.DEFAULT_GRAVITY,
        f_setup=VMRobotControl.DEFAULT_F_SETUP,
        f_control=VMRobotControl.DEFAULT_F_CONTROL,
        E_max=controller_cfg.vm.max_stored_energy,
    )

    try
        control_cache = new_control_cache(vms, qᵛ, gravity)

        let # Set initial joint state in cache
            # Create cache
            NDOF = robot_ndof(control_cache)
            # Get the initial state for virtual robot as well
            latest_state_array = take!(state_channel)
            qʳ = latest_state_array[1:NDOF]
            q̇ʳ = latest_state_array[NDOF+1:2*NDOF]
            q̇ʳ = zeros(eltype(control_cache), NDOF)
            qᵛ = copy(qʳ)
            print("Initial joint positions from ROS: ", qʳ, "\n")
            print("Initial virtual robot position: ", qᵛ, "\n")
            control_cache = new_control_cache(vms, qᵛ, gravity)
            control_step!(control_cache, 0.0, qʳ, q̇ʳ) # Step at t=0 to set initial state
            @info "Initial joint state set in control cache."
        end

        args = f_setup(control_cache) # Call user setup function

        # Create control callback
        control_func! = let control_cache=control_cache, args=args
            function control_func!(t, dt)
                NDOF = robot_ndof(control_cache)
                # @show NDOF, desired_states
                #@assert length(state) == 2*NDOF
                latest_state_array = take!(state_channel)
                qʳ = latest_state_array[1:NDOF]
                q̇ʳ = latest_state_array[NDOF+1:2*NDOF]
                # Main control step
                # control_cache = new_control_cache(vms, qʳ, VMRobotControl.DEFAULT_GRAVITY)
                f_control(control_cache, t, args, dt) # Call user control function

                vm_coords_ids = args[1]
                # println("before")
                # println(configuration(control_cache, vm_coords_ids[2]))
                desired_torques = control_step!(control_cache, t, qʳ, q̇ʳ) # Get desired_torques
                # println("after")
                # println(configuration(control_cache, vm_coords_ids[2]))

                # Publish joint states
                desired_states = zeros(Float64, 2*NDOF)
                for i in 1:NDOF
                    # println("i=", i)
                    # println("whole vector", configuration(control_cache, vm_coords_ids[i]))
                    # println("element", configuration(control_cache, vm_coords_ids[i])[1])
                    desired_states[i] = configuration(control_cache, vm_coords_ids[i])[1]
                    desired_states[i+NDOF] = velocity(control_cache, vm_coords_ids[i])[1]
                end
                # println("At time $t, desired states: ", desired_states, "\n")

                joint_state_msg = JointState()

                # 1. Convert ALL required data to Python types
                joint_state_msg.name = pylist(DESIRED_JOINT_ORDER)
                joint_state_msg.position = pylist(desired_states[1:NDOF])
                joint_state_msg.velocity = pylist(desired_states[NDOF+1:2*NDOF])
                joint_state_publisher.publish(joint_state_msg)

                pymsg = Float64MultiArray()
                pymsg.data = pylist(desired_torques)
                torque_publisher.publish(pymsg)
                #print("Published torques at time $t\n")
                return false
            end
        end

        (E = stored_energy(control_cache)) > E_max && error("Initial stored energy exceeds $(E_max)J, was $(E)J")

        t = 0.0
        dt = controller_cfg.vm.dt # Control loop time step
        print("Starting main control loop...\n")
        # --- YOUR MAIN CONTROLLER LOOP (Consumer) ---
        @info "main thread" Threads.threadid()
        while true
            control_func!(t, dt)
            t = t + dt
            sleep(0)  # Yield to allow ros tasks to run
        end
        print("ending main control loop...\n")
    catch e
        println("Exception caught in main loop:")
        showerror(stdout, e)
        # if e isa InterruptException
        #     println("\nCaught Interrupt. Shutting down...")
        # else
        #     rethrow(e)
        # end
    finally
        # Cleanup
        # println("Destroying node and shutting down rclpy.")
        # if !isnothing(node)
        #     node.destroy_node()
        # end
        rclpy.shutdown()
    end
end


cvms = compile(vms)
qᵛ = [0.0, pi/4, 0.0, -pi/4, 0.0, 0.0, 0.0]
ros_vm_controller(cvms, qᵛ; f_control, f_setup)
