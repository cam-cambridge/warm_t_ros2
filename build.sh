#!/bin/bash
set -e

# Set the default build type
BUILD_TYPE=RelWithDebInfo
colcon build \
        --merge-install \
        --symlink-install \
        --cmake-args "-DCMAKE_BUILD_TYPE=$BUILD_TYPE" "-DCMAKE_EXPORT_COMPILE_COMMANDS=On" \
        -Wall -Wextra -Wpedantic \
        --cmake-args "-DBUILD_TESTING=OFF" "-DBUILD_TESTS=OFF"

source install/local_setup.bash

(
        cd mujoco-vmc
        python3 -m pip install -e ".[dev,docs]"
)
