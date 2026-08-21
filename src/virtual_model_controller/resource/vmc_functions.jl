function read_state(state::RobotState)
    lock(state.lock) do
        state.new_data_available = false
        return copy(state.q), copy(state.dq)
    end
end

function read_ros_message_data(ros_data::ROSMessageData)
    lock(ros_data.lock) do
        ros_data.new_data_available = false
        return deepcopy(ros_data.data)
    end
end

function ros_vm_controller(
    vms,
    qᵛ,
    publishers;
    gravity=VMRobotControl.DEFAULT_GRAVITY,
    f_setup=VMRobotControl.DEFAULT_F_SETUP,
    f_control=VMRobotControl.DEFAULT_F_CONTROL,
    E_max=cfg.vm.max_stored_energy,
)

try
    control_cache = new_control_cache(vms, qᵛ, gravity)

    pymsg = Float64MultiArray()
    joint_state_msg = JointState()
    joint_state_msg.name = pylist(cfg.desired_joint_order)
    println("Created ROS message templates.")

    let # Set initial joint state in cache
        NDOF = robot_ndof

        qʳ, q̇ʳ = read_state(robot_state)
        q̇ʳ = zeros(eltype(control_cache), NDOF)
        if cfg.use_position_control
            qᵛ = copy(qʳ)
        end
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
            NDOF = robot_ndof
            qʳ, q̇ʳ = read_state(robot_state)
            f_control(control_cache, t, args, dt)
            desired_torques = control_step!(control_cache, t, qʳ, q̇ʳ) # Get desired_torques

            #println("desired_torques at time ", t, ": ", desired_torques)
            pymsg.data = pylist(desired_torques)
            publishers.torque.publish(pymsg)
            #println("Published torques at time ", t, ": ", desired_torques)

            if cfg.use_position_control
                desired_states = zeros(Float64, 2*NDOF)
                vm_coords_ids = args[1]
                for i in 1:NDOF
                    desired_states[i] = configuration(control_cache, vm_coords_ids[i])[1]
                    desired_states[i+NDOF] = velocity(control_cache, vm_coords_ids[i])[1]
                end
                joint_state_msg.position = pylist(desired_states[1:NDOF])
                joint_state_msg.velocity = pylist(desired_states[NDOF+1:2*NDOF])
                publishers.joint_state.publish(joint_state_msg)
            end
            return false
        end
    end

    (E = stored_energy(control_cache)) > E_max && error("Initial stored energy exceeds $(E_max)J, was $(E)J")

    t = 0.0
    dt = 0.001 # Control loop time step
    print("Starting main control loop...\n")
    # --- YOUR MAIN CONTROLLER LOOP (Consumer) ---
    while !istaskdone(ros_task)
        control_func!(t, dt)
        t = t + dt
        yield()  # Yield to allow other tasks (like ROS spin) to run
    end
    print("ending main control loop...\n")
catch e
    println("Exception caught in main loop:")
    showerror(stdout, e, catch_backtrace())
    flush(stdout)
finally
    rclpy.shutdown()
end
end
