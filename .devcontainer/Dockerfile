# syntax=docker/dockerfile:1
FROM osrf/ros:humble-desktop-full

ENV ROS_DISTRO=humble

RUN sed -i "s|archive.ubuntu.com|azure.archive.ubuntu.com|g" /etc/apt/sources.list \
    && sed -i "s|security.ubuntu.com|azure.archive.ubuntu.com|g" /etc/apt/sources.list

# Set up dev packages
ENV DEBIAN_FRONTEND=noninteractive
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get -y install --no-install-recommends \
    bash-completion \
    gdb \
    gettext-base \
    git-core \
    openssh-client \
    python3-argcomplete \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcs2l \
    python3-pip \
    sudo \
    zsh \
    npm \
    tmux \
    # For GUI
    libx11-xcb1 libxcb1 libxcb-render0 libxcb-shm0 libxcb-xfixes0 libxcb-shape0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-util1 \
    libxcb-xinerama0 libxcb-xkb1 libxkbcommon0 libxkbcommon-x11-0 \
    libglu1-mesa libxi6 libsm6 libxrender1 libfontconfig1
ENV DEBIAN_FRONTEND=dialog

### For Windows, uncomment the following lines to install WSLg dependencies and utilize vGPU acceleration
# ENV DEBIAN_FRONTEND=noninteractive
# RUN apt-get update \
#    && apt-get -y install \
#           vainfo \
#           mesa-va-drivers \
#           mesa-utils \
#    # Clean up
#         && apt-get autoremove -y \
#         && apt-get clean -y \
#         && rm -rf /var/lib/apt/lists/*
# ENV LIBVA_DRIVER_NAME=d3d12
# ENV LD_LIBRARY_PATH=/usr/lib/wsl/lib
# CMD vainfo --display drm --device /dev/dri/card0
# ENV DEBIAN_FRONTEND=dialog

################
# uncomment below for nvidia support
# Expose the nvidia driver to allow opengl
# Dependencies for glvnd and X11.
################
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get install -y -qq --no-install-recommends \
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libxext6 \
    libx11-6

# Env vars for the nvidia-container-runtime.
ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES graphics,utility,compute

ENV QT_X11_NO_MITSHM=1

# ** [Optional] Uncomment this section to install additional packages. **
#
ENV DEBIAN_FRONTEND=noninteractive
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get -y install --no-install-recommends \
    ros-${ROS_DISTRO}-foxglove-bridge \
    ros-${ROS_DISTRO}-ros-gz \
    ros-${ROS_DISTRO}-urdfdom-py \
    ros-${ROS_DISTRO}-rosbag2-storage-mcap \
    ros-${ROS_DISTRO}-control-msgs \
    ros-${ROS_DISTRO}-realsense2-camera \
    ros-${ROS_DISTRO}-cv-bridge \
    ros-${ROS_DISTRO}-vision-opencv \
    ros-${ROS_DISTRO}-image-transport \
    ros-${ROS_DISTRO}-compressed-image-transport \
    ros-${ROS_DISTRO}-image-common \
    ros-${ROS_DISTRO}-diagnostic-updater \
    ros-${ROS_DISTRO}-usb-cam \
    tightvncserver \
    xfce4 \
    xfce4-goodies \
    wget \
    git-lfs \
    nano \
    vim \
    libeigen3-dev \
    libpoco-dev \
    python3-dev \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libx264-dev \
    libcli11-dev
ENV DEBIAN_FRONTEND=dialog

# install pip packages
RUN python3 -m pip install --no-cache-dir --upgrade pip

RUN pip3 install --no-cache-dir --ignore-installed "sympy==1.13.1"

RUN pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cu124 \
    torch \
    torchvision

RUN pip3 install --no-cache-dir \
    ipython \
    ipykernel \
    numpy==1.25.0 \
    mani_skill \
    "timm>=1.0.20" \
    fastapi \
    uvicorn \
    plotly \
    nbformat \
    black \
    isort \
    pre-commit \
    mujoco \
    pyserial \
    pymodbus \
    mediapipe==0.10.35 \
    websockets \
    pybullet \
    pupil-apriltags

RUN pip uninstall -y \
    opencv-python \
    opencv-contrib-python \
    opencv-python-headless \
    opencv-contrib-python-headless

RUN cd /tmp && \
    wget https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-1.11.0-linux-x86_64.tar.gz && \
    tar -xvf julia-1.11.0-linux-x86_64.tar.gz && \
    mv julia-1.11.0 /opt/ && \
    ln -s /opt/julia-1.11.0/bin/julia /usr/local/bin/julia
ENV JULIA_DEPOT_PATH=/usr/local/julia_depot
RUN mkdir -p $JULIA_DEPOT_PATH && chmod -R 777 $JULIA_DEPOT_PATH
RUN julia -e 'using Pkg; Pkg.add(["PythonCall","StaticArrays","VMRobotControl","FileIO","MeshIO", "Configurations"])'

# Set up auto-source of workspace for ros
ARG USERNAME=ros
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Find and replace any user with matching UID
RUN set -eux; \
    existing_user=$(getent passwd "$USER_UID" | cut -d: -f1 || true); \
    if [ -n "$existing_user" ]; then \
    usermod -l $USERNAME -d /home/$USERNAME -m $existing_user && \
    groupmod -n $USERNAME $existing_user && \
    echo "Renamed $existing_user to $USERNAME"; \
    else \
    groupadd --gid $USER_GID $USERNAME && \
    useradd -s /bin/bash --uid $USER_UID --gid $USER_GID -m $USERNAME && \
    echo "Created new user $USERNAME"; \
    fi
# Ensure necessary directories and permissions
RUN mkdir -p /home/$USERNAME /run/user/$USER_UID && \
    chown -R $USER_UID:$USER_GID /home/$USERNAME /run/user/$USER_UID

# Add sudo support for the non-root user
RUN echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME \
    && touch /home/$USERNAME/.sudo_as_admin_successful

# Set up autocompletion for user
RUN  echo "if [ -f /opt/ros/${ROS_DISTRO}/setup.bash ]; then source /opt/ros/${ROS_DISTRO}/setup.bash; fi" >> /home/$USERNAME/.bashrc \
    && echo "if [ -f /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash ]; then source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash; fi" >> /home/$USERNAME/.bashrc \
    && echo "if [ -f /usr/share/vcs2l-completion/vcs.bash ]; then source /usr/share/vcs2l-completion/vcs.bash; fi" >> /home/$USERNAME/.bashrc \
    # Set up auto-source of workspace for user
    && echo "if [ -f ${WORKSPACE}/install/setup.bash ]; then source ${WORKSPACE}/install/setup.bash; fi" >> /home/$USERNAME/.bashrc

# Set up python symlinks for vscode paths
RUN PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')") \
    && tgt="/opt/ros/${ROS_DISTRO}/lib/python${PYTHON_VERSION}/site-packages" \
    && [ -d "$tgt" ] && ln -s "$tgt" "/opt/ros/${ROS_DISTRO}/lib/ros_site_packages"

ENV AMENT_CPPCHECK_ALLOW_SLOW_VERSIONS=1
ENV USER=ros

# Install oh-my-zsh for the non-root user and set zsh as default shell
RUN git clone https://github.com/ohmyzsh/ohmyzsh.git /home/$USERNAME/.oh-my-zsh \
    && chown -R $USER_UID:$USER_GID /home/$USERNAME/.oh-my-zsh /home/$USERNAME/.zshrc \
    && usermod -s /usr/bin/zsh $USERNAME || true \
    && npm install --global pure-prompt

RUN curl -fsSL https://gh.io/copilot-install | bash

# Install rosdeps for franka, sciurus17 and openarm (merged into one apt update/rosdep pass)
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    mkdir -p /franka_ros2_ws/src && \
    cd /franka_ros2_ws && \
    git clone https://github.com/omaar97/franka_ros2.git src/franka_ros2 && \
    vcs import src < src/franka_ros2/dependency.repos --recursive --skip-existing && \
    mkdir -p /sciurus_ros2_ws/src && \
    cd /sciurus_ros2_ws/src && \
    git clone https://github.com/omaar97/sciurus17_ros.git && \
    cd /sciurus_ros2_ws/src/sciurus17_ros && git checkout humble && cd - && \
    git clone https://github.com/omaar97/sciurus17_description.git && \
    cd /sciurus_ros2_ws/src/sciurus17_description && git checkout humble && cd - && \
    mkdir -p /openarm_ros2_ws/src && \
    cd /openarm_ros2_ws/src && \
    git clone https://github.com/enactic/openarm_ros2.git && \
    git clone https://github.com/enactic/openarm_description.git && \
    git clone https://github.com/enactic/openarm_can.git && \
    apt update && \
    python3 -m pip install --no-cache-dir "setuptools<81" && \
    python3 -c "import pkg_resources" && \
    rosdep install --from-paths /franka_ros2_ws/src /sciurus_ros2_ws/src /openarm_ros2_ws/src --ignore-src --rosdistro humble -y && \
    rm -rf /franka_ros2_ws /sciurus_ros2_ws /openarm_ros2_ws
