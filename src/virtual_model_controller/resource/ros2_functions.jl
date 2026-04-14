# Inside RobotLib.jl

"""
    update!(destination::ROSMessageData, new_value)

Thread-safe update helper. Use this inside your callbacks.
"""

function wait_for_message_data(ros_data::ROSMessageData{T}, timeout_sec::Float64=10.0) where T
    println("⏳ Waiting for initial data (Type: $T)...")

    start_time = time()

    # Block until data arrives
    while !ros_data.new_data_available
        if (time() - start_time) > timeout_sec
            error("Timed out waiting for data after $timeout_sec seconds.")
        end
        println("...still waiting for data of type $T...")
        sleep(0.5)
        yield()
    end

    println("Data of $T received!")

    return read_ros_message_data(ros_data)
end

function wait_for_ros_state(state::RobotState, timeout_sec::Float64=10.0)

    start_time = time()

    # Block until data arrives
    while !state.new_data_available
        if (time() - start_time) > timeout_sec
            error("❌ Timed out waiting for data after $timeout_sec seconds.")
        end
        sleep(0.1)
        yield()
    end

    println("Robot state received!")
end

function update_ros_data!(ros_data::ROSMessageData{T}, new_value::T, use_once::Bool=false) where T
    lock(ros_data.lock) do
        ros_data.data = new_value
        ros_data.new_data_available = true
    end
end

function update_state!(state::RobotState, q::Vector{Float64}, dq::Vector{Float64})
    lock(state.lock) do
        copyto!(state.q, q)
        copyto!(state.dq, dq)
    end
end

function robot_state_callback(pymsg, state::RobotState)

    yield()

    msg_names::Vector{String}  = pyconvert(Vector{String}, pymsg.name)
    msg_pos::Vector{Float64}   = pyconvert(Vector{Float64}, pymsg.position)
    msg_vel::Vector{Float64}   = pyconvert(Vector{Float64}, pymsg.velocity)

    q_final  = msg_pos
    dq_final = msg_vel

    # println("Robot state callback received data for joints: ", msg_names)

    if !isempty(state.ordered_joint_names)
        p = indexin(state.ordered_joint_names, msg_names)
        q_final  = msg_pos[p]
        dq_final = msg_vel[p]
    end

    update_state!(state, q_final, dq_final)
end


function setup_ros(cfg, additional_subscribers=nothing)
    rclpy.init()
    node = nothing

    try
        node = Node(cfg.ros.node_name)

        torque_topic = cfg.ros.torque_command_topic
        torque_publisher = node.create_publisher(
            Float64MultiArray,
            torque_topic,
            1  # QoS profile depth
        )
        println("Publisher created for topic: $torque_topic")

        joint_state_publisher = nothing
        if cfg.use_position_control
            joint_state_command_topic = cfg.ros.joint_state_command_topic
            joint_state_publisher = node.create_publisher(
                JointState,
                joint_state_command_topic,
                1  # QoS profile depth
            )
            println("Publisher created for topic: $joint_state_command_topic")
        end

        publishers = (
        torque = torque_publisher,
        joint_state = joint_state_publisher
        )

        robot_state_callback_wrapper = (pymsg) -> robot_state_callback(pymsg, robot_state)

        robot_state_sub = node.create_subscription(
            JointState,
            cfg.ros.joint_state_topic,
            robot_state_callback_wrapper,
            1
        )

        if !isnothing(additional_subscribers)
            for (i, sub_spec) in enumerate(additional_subscribers)
                # sub_spec should be: (topic="name", msg_type=Type, callback=func)
                node.create_subscription(
                    sub_spec.msg_type,
                    sub_spec.topic,
                    sub_spec.callback,
                    sub_spec.qos_depth
                )
                println("➕ Added extra subscriber: $(sub_spec.topic)")
            end
        end

        println("Starting ROS 2 spin in a background task...")
        ros_task = Threads.@spawn begin
            try
                rclpy.spin(node)
            catch e
                println("Exception caught in ROS spin task:")
                showerror(stdout, e)
            end
        end
        println("Main Julia loop is running. Waiting for data...")

        return ros_task, publishers, node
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
