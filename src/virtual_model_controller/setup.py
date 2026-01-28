import os

from setuptools import find_packages, setup

package_name = "virtual_model_controller"

# collect all files under the resource/ directory
resource_files = []
for root, _, files in os.walk("resource"):
    for f in files:
        resource_files.append(os.path.join(root, f))

# data_files to include resource files
data_files = [
    ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
    ("share/" + package_name + "/resource", resource_files),
]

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
