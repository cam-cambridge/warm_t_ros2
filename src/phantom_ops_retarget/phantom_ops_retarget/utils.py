#!/usr/bin/env python3
import numpy as np
from urdf_parser_py.urdf import URDF     # pip install urdf_parser_py
from scipy.spatial.transform import Rotation

# ===========================================================
#  Transform Utilities (NumPy + SciPy)
# ===========================================================

def T_identity():
    return np.eye(4)

def T_translate(vec):
    T = np.eye(4)
    T[:3, 3] = vec
    return T

def T_from_rot(R: Rotation):
    """Convert scipy Rotation to 4×4 homogeneous matrix."""
    T = np.eye(4)
    T[:3, :3] = R.as_matrix()
    return T

# ===========================================================
#  Origin Transform (URDF)
# ===========================================================

def origin_matrix(origin):
    """origin: URDF Pose (with xyz, rpy)"""
    xyz = np.array(origin.xyz)

    if origin.rpy is None:
        rpy = [0, 0, 0]
    else:
        rpy = origin.rpy

    R = Rotation.from_euler("xyz", rpy)
    return T_translate(xyz) @ T_from_rot(R)

# ===========================================================
#  Joint Motion Transform
# ===========================================================

def joint_motion_matrix(joint, q):
    t = joint.joint_type

    if t in ("revolute", "continuous"):
        axis = np.array(joint.axis)
        R = Rotation.from_rotvec(axis * q)   # axis-angle rotation
        return T_from_rot(R)

    elif t == "prismatic":
        return T_translate(np.array(joint.axis) * q)

    else:
        return np.eye(4)   # fixed

# ===========================================================
#  Forward Kinematics
# ===========================================================

def fk(robot: URDF, qdict: dict, base_link: str, target_link: str):
    """
    Compute FK using:
       T = T * origin * motion
    """

    chain = robot.get_chain(base_link, target_link, links=False)
    T = np.eye(4)

    for jname in chain:
        joint = robot.joint_map[jname]

        # origin transform
        T_origin = origin_matrix(joint.origin)

        # joint value
        q = qdict.get(jname, 0.0)

        # mimic joints
        if joint.mimic is not None:
            src = joint.mimic.joint
            src_q = qdict.get(src, 0.0)
            q = src_q * joint.mimic.multiplier + joint.mimic.offset

        T_motion = joint_motion_matrix(joint, q)

        T = T @ T_origin @ T_motion

    return T

# ===========================================================
#  Demo
# ===========================================================

if __name__ == "__main__":
    urdf_str = """
    <robot name="two_link">
      <link name="base_link"/>
      <link name="link1"/>
      <link name="link2"/>

      <joint name="joint1" type="revolute">
        <parent link="base_link"/>
        <child link="link1"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
      </joint>

      <joint name="joint2" type="revolute">
        <parent link="link1"/>
        <child link="link2"/>
        <origin xyz="0.5 0 0" rpy="0 0 0"/>
        <axis xyz="0 1 0"/>
      </joint>
    </robot>
    """


    urdf_path = "./src/panda_description/description/models/panda/panda.urdf"
    with open(urdf_path, 'br') as f:
        urdf_str = f.read()
    robot = URDF.from_xml_string(urdf_str)

    q = {
        "joint1": np.deg2rad(30),
        "joint2": np.deg2rad(45)
    }

    T = fk(robot, q, "world", "panda_link2")
    print("\nT(world → link2) =\n", T)
