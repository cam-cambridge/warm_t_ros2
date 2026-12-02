# WARM-T

### A Whole Arm Teleoperation Framework for Dexterous Manipulation and Robot Learning

![WARM-T whole-arm manipulation demonstrations across robot platforms](https://cam-cambridge.github.io/warm-t-website/media/warmt-tasks.png)

This repository contains the ROS 2 code for **WARM-T**, a framework for
teleoperating the full articulation of a robot arm from human motion. Rather
than mapping only the hand to the robot's end effector, WARM-T uses virtual
springs and dampers to connect corresponding points on the human and robot
arms. Virtual model control converts these interactions into robot commands,
providing compliant whole-arm motion and control of the arm's redundant
degrees of freedom. The paper demonstrates the approach on Franka FR3,
OpenArm 2.0 and Sciurus17, and uses collected demonstrations to train
manipulation policies.

**[Project website](https://cam-cambridge.github.io/warm-t-website/)** |
**[Watch the video](https://youtu.be/SSM7DM2-s4Y)** |
**[Citation](#citation)**

## Getting started

### Prerequisites

- [Docker](https://docs.docker.com/engine/install/), [VS Code](https://code.visualstudio.com/),
  and the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers).
- The supplied dev container uses ROS 2 Humble and includes the Julia and
  Python dependencies used by the controller and simulation. The container
  configuration assumes specific device and host paths, including
  `/dev/ttyUSB0`; adjust [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json)
  for your machine before opening it.
- Running a live workflow additionally requires the appropriate robot, motion
  capture system, network setup and calibration. GPU and display access may
  require additional host configuration.

### Set up and build

1. Clone the repository and open it in VS Code:

   ```bash
   git clone https://github.com/cam-cambridge/phantom_ops_ros2.git
   cd phantom_ops_ros2
   code .
   ```

2. Select **Dev Containers: Reopen in Container**. In a Bash terminal inside
   the container, import the external repositories and install ROS
   dependencies:

   ```bash
   source /opt/ros/humble/setup.bash
   ./setup.sh
   ```

   `setup.sh` imports the repositories listed in [`src/ros2.repos`](src/ros2.repos)
   and runs `rosdep`; it requires network access and uses `sudo`.

3. Build and source the workspace:

   ```bash
   ./build.sh
   source install/setup.bash
   ```

   Source `install/setup.bash` in each new Bash terminal before running ROS
   commands. `build.sh` disables build-time tests; enable them in a separate
   build if you intend to run the test suite.

### Run a workflow

For example, replay a compatible landmark rosbag through the MuJoCo retargeting
workflow:

```bash
ros2 launch phantom_ops_bringup workflows/rosbag_mujoco.launch.py bag:=/path/to/landmark_bag
```

The MuJoCo launch currently hard-codes its model path in
[`mujoco_sim_franka_launch.py`](src/mujoco_sim/launch/mujoco_sim_franka_launch.py);
adjust it to your checkout's `src/mujoco_menagerie/franka_fr3/scene.xml` before
running. The bag must contain the landmark data expected by the retargeting
pipeline.

For live OptiTrack or FreeMoCap workflows, robot-specific launch files and
additional options, see the [bringup guide](src/phantom_ops_bringup/README.md).
Review the robot addresses, controller settings, tracking configuration and
safety procedures for your setup before enabling physical hardware.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`src/phantom_ops_bringup/`](src/phantom_ops_bringup/) | Composable launch components and workflows for pose sources, robots, retargeting and simulation. |
| [`src/phantom_ops_retarget/`](src/phantom_ops_retarget/) | Landmark filtering and human-to-robot retargeting. |
| [`src/virtual_model_controller/`](src/virtual_model_controller/) | Julia virtual model controllers and robot-specific configurations. |
| [`src/example_pubsub/`](src/example_pubsub/) | Pose acquisition and adapters, recording utilities and legacy launch files. |
| [`src/example_msgs/`](src/example_msgs/) | Custom ROS messages and services. |
| [`src/gripper_closure/`](src/gripper_closure/) | Hand tracking and gripper control. |
| [`src/mujoco_sim/`](src/mujoco_sim/) and [`src/maniskill_sim/`](src/maniskill_sim/) | Simulation integrations. |
| [`src/ros2.repos`](src/ros2.repos) | External robot, motion-capture and simulation repositories imported during setup. |
| [`data/`](data/) | Example recorded ROS bags. |
| [`.devcontainer/`](.devcontainer/) | Container environment and development configuration. |

## Citation

If you use this work, please cite **WARM-T: A Whole Arm Teleoperation Framework
for Dexterous Manipulation and Robot Learning**, by Liyou Zhou, Omar Faris,
Sebastian Pattinson and Fulvio Forni. Citation information is available on the
[project website](https://cam-cambridge.github.io/warm-t-website/#citation).

## License

This repository is distributed under the [Apache 2.0 License](LICENSE).
