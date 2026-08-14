from pathlib import Path

from setuptools import setup

package_name = "phantom_ops_bringup"

data_files = [
    ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
    (f"share/{package_name}", ["package.xml"]),
]

for launch_file in Path("launch").rglob("*.launch.py"):
    destination = Path("share") / package_name / launch_file.parent
    data_files.append((str(destination), [str(launch_file)]))

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="Composable launch files for Phantom OPS workflows.",
    license="Apache License 2.0",
    tests_require=["pytest"],
)