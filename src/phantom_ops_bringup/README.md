# Phantom OPS Bringup

`phantom_ops_bringup` composes the existing pose, robot, retargeting, sensor,
and teleoperation launch files without changing the legacy launch entry points.

## Layout

- `launch/components/human_pose`: normalized pose sources. Each publishes
  `/landmark_array`.
- `launch/components/robot`: Franka hardware, rosbag playback, and simulation
  robot sources.
- `launch/components/retargeting`: source-independent retargeting and VMC
  controller processes.
- `launch/components/sensors`: camera, RealSense hand-tracking, and recording /
  visualization utilities.
- `launch/components/teleop`: autonomy and hand-tether teleoperation wrappers.
- `launch/workflows`: supported, named combinations of the components.
- `launch/legacy`: retained MediaPipe and ManiSkill experiment entry points.

## Supported Workflows

```bash
ros2 launch phantom_ops_bringup workflows/phantom_ops_franka.launch.py mocap_source:=optitrack
ros2 launch phantom_ops_bringup workflows/phantom_ops_franka.launch.py mocap_source:=freemocap
ros2 launch phantom_ops_bringup workflows/phantom_ops_openarm.launch.py mocap_source:=optitrack
ros2 launch phantom_ops_bringup workflows/freemocap_franka.launch.py
ros2 launch phantom_ops_bringup workflows/optitrack_mujoco.launch.py
ros2 launch phantom_ops_bringup workflows/rosbag_mujoco.launch.py bag:=/path/to/bag
```

## Standalone Components

```bash
ros2 launch phantom_ops_bringup components/sensors/cameras.launch.py
ros2 launch phantom_ops_bringup components/sensors/realsense_hand_tracking.launch.py
ros2 launch phantom_ops_bringup components/sensors/visualization.launch.py
ros2 launch phantom_ops_bringup components/teleop/autonomy.launch.py bag:=/path/to/bag.mcap
ros2 launch phantom_ops_bringup components/teleop/hand_tether.launch.py bag:=/path/to/bag
```

All nested launch files are installed recursively by `setup.py`; rebuild the
package after adding or moving launch files.
