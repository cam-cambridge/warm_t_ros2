# Copilot Instructions

## Repository Overview

This is a **VSCode + Docker + ROS2 workspace** for robotics research, focused on Franka/Panda robot manipulation, motion capture (mocap), and computer vision-based control. The default ROS2 distribution is **Jazzy**, configured via `.devcontainer/Dockerfile`.

## Build, Test, and Lint

```bash
# Initial setup: import external repos and install rosdeps
./setup.sh

# Build all packages
./build.sh
# Equivalent to:
colcon build --merge-install --symlink-install \
  --cmake-args "-DCMAKE_BUILD_TYPE=RelWithDebInfo" "-DCMAKE_EXPORT_COMPILE_COMMANDS=On" \
  -Wall -Wextra -Wpedantic
source install/local_setup.bash

# Run all tests
./test.sh
# Equivalent to:
colcon test --merge-install
colcon test-result --all --verbose

# Run tests for a single package
colcon test --merge-install --packages-select <package_name>
colcon test-result --all --verbose

# Build a single package
colcon build --merge-install --symlink-install --packages-select <package_name>
```

CI runs linters separately: `cppcheck`, `cpplint`, `uncrustify` (C++), `lint_cmake`, `xmllint`, `flake8`, `pep257` (Python).

## Architecture

```
src/
├── example_msgs/           # Custom msg/srv: Landmark, LandmarkArray, SetRotation
├── example_pubsub/         # MediaPipe pose estimation pub/sub nodes
├── fr3_description/        # Franka FR3 URDF, meshes, visualize launch files
├── franka_msgs/            # Franka-specific msgs/srvs/actions (FrankaRobotState, Grasp, etc.)
├── gripper_closure/        # Hand tracking → gripper control
├── maniskill_sim/          # ROS2 bridge for ManiSkill simulation environments
├── mocap_msgs/             # Motion capture message definitions
├── mocap4r2/               # External: mocap framework (control, CLI, visualization, dummy driver)
├── mocap4ros2_optitrack/   # External: Optitrack mocap driver
├── panda_description/      # Panda robot ROS2 control + Gazebo simulation launch
├── phantom_ops_retarget/   # Converts pose landmarks → 3D point clouds
├── rtmlib/                 # External: RTMPose-based real-time pose estimation (no mmcv/mmpose)
└── virtual_model_controller/ # Virtual robot controller (WIP)
```

External dependencies are managed via `src/ros2.repos` (vcstool). Run `./setup.sh` to import them.

## Package Conventions

**Two package types:**
- **Python** (ament_python): `setup.py` + `setup.cfg`, node entry points in `console_scripts`
- **C++** (ament_cmake): `CMakeLists.txt`, message/service/action definitions in `msg/`, `srv/`, `action/`

**Standard Python package layout:**
```
package_name/
├── package.xml
├── setup.py
├── setup.cfg
├── resource/package_name
├── package_name/
│   ├── __init__.py
│   └── node_file.py        # Node class + main() entry point
├── launch/*.launch.py
└── test/
    ├── test_copyright.py
    ├── test_flake8.py
    └── test_pep257.py
```

**Node pattern** — all nodes inherit from `rclpy.node.Node` with a `main()` function:
```python
class MyNode(Node):
    def __init__(self):
        super().__init__('my_node')

def main(args=None):
    rclpy.init(args=args)
    node = MyNode()
    rclpy.spin(node)
    rclpy.shutdown()
```

## Code Style

- **Python**: Black (line length 88, target py310), isort with `profile = "black"` — configured in `pyproject.toml`
- **C++**: uncrustify with ament config
- VSCode formats on save; rulers at column 100
- Trailing whitespace trimmed, final newline required
- Pre-commit hooks enforce black + isort (see `.pre-commit-config.yaml`)

## Key Notes

- Use `--merge-install` and `--symlink-install` with all `colcon` commands to match the workspace setup
- Launch files are all Python format (`*.launch.py`), not XML
- Message packages are C++ (`ament_cmake`) even when used primarily from Python nodes
- The `ros2.repos` file uses environment variable substitution — `./setup.sh` handles this with `envsubst`
- GPU/NVIDIA support is pre-configured in `.devcontainer/devcontainer.json` — no changes needed for CUDA workloads
