from glob import glob

from setuptools import setup

package_name = "phantom_ops_retarget"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="Retarget landmarks into 3D point series",
    license="Apache License 2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "phantom_ops_retarget_node = phantom_ops_retarget.phantom_ops_retarget_node:main",
            "ee_motion_controller = phantom_ops_retarget.ee_motion_controller:main",
            "hand_tether_motion_controller = phantom_ops_retarget.hand_tether_motion_controller:main",
            "landmark_filtering_node = phantom_ops_retarget.landmark_filtering_node:main",
            "joint_state_spoofer = phantom_ops_retarget.joint_state_spoofer:main",
            "joint_state_reverse_spoofer = phantom_ops_retarget.joint_state_reverse_spoofer:main",
            "lerobot_rollout_node = phantom_ops_retarget.lerobot_rollout_node:main",
        ],
    },
)
