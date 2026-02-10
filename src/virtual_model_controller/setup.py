import os

from setuptools import find_packages, setup

package_name = "virtual_model_controller"

# data_files to include resource files
data_files = [
    ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
]

# collect all files under the resource/ directory
resource_files = []
for root, _, files in os.walk("resource"):
    for f in files:
        resource_files.append(os.path.join(root, f))

        install_dir = os.path.join(
            "share", package_name, root  # preserves resource/... subdirs
        )

        file_paths = [os.path.join(root, f) for f in files]
        data_files.append((install_dir, file_paths))


setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ros",
    maintainer_email="liyou.zhou@outlook.com",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [],
    },
)
