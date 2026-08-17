import os
from glob import glob
from pathlib import Path

from setuptools import setup

package_name = "example_pubsub"

data_files = [
    # explicit ament resource marker (avoid relying on colcon fallback)
    (
        "share/ament_index/resource_index/packages",
        [os.path.join("resource", package_name)],
    ),
    ("share/" + package_name, ["package.xml"]),
]

# include launch files if present
launch_files = glob(os.path.join("launch", "*.py"))
if launch_files:
    data_files.append((f"share/{package_name}/launch", launch_files))

# include resource files (preserve directory structure under share/<pkg>/resource)
resource_dir = Path("resource")
if resource_dir.is_dir():
    for path in resource_dir.rglob("*"):
        if path.is_file():
            relative_path = path.relative_to(resource_dir)
            data_files.append(
                (f"share/{package_name}/resource/{relative_path.parent}", [str(path)])
            )

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=data_files,
    install_requires=["setuptools", "fastapi", "uvicorn", "websockets>=11.0"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="Simple example publisher and subscriber nodes (Python)",
    license="Apache License 2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "broadcaster = example_pubsub.broadcaster:main",
            "receiver = example_pubsub.receiver:main",
            "opti_track_adaptor = example_pubsub.opti_track_adaptor:main",
            "freemocap_adaptor = example_pubsub.freemocap_adaptor:main",
            "mediapipe_pose_landmarker = example_pubsub.mediapipe_pose_landmarker:main",
            "dynamic_static_transform_publisher = example_pubsub.dynamic_static_transform_publisher:main",
            "rosbag_recorder = example_pubsub.rosbag_recorder:main",
            "sciurus17_gripper_mapper = example_pubsub.sciurus17_gripper_mapper:main",
        ],
    },
)
