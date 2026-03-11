from setuptools import find_packages, setup

package_name = "mujoco_sim"
launch_files = ["launch/mujoco_sim.launch.py", "launch/mujoco_sim_franka_launch.py"]

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", launch_files),
    ],
    install_requires=["setuptools", "mujoco", "numpy"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="ROS2 MuJoCo simulation node.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mujoco_sim_node = mujoco_sim.mujoco_sim_node:main",
        ],
    },
)
