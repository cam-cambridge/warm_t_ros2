from glob import glob

from setuptools import setup

package_name = "potential_field_policy_node"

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
    maintainer="Phantom Ops",
    maintainer_email="you@example.com",
    description="Two-rate direct-torque ROS 2 inference node for Tether Potential Field policy",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "potential_field_policy_node = potential_field_policy_node.policy_node:main",
        ],
    },
)
