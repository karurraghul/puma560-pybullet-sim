"""
manual_fk_check.py
-------------------
Proves that PyBullet's forward kinematics is doing the same thing as your
DH chain multiplication, just reading the fixed part of each transform from
the URDF's <origin>/<axis> instead of from (a, alpha, d).

For each joint i:
    T_i = FixedTransform(origin_xyz, origin_rpy)  x  Rot(axis_i, theta_i)

Then, exactly like DH:
    T_total = T_1 . T_2 . T_3 . T_4 . T_5 . T_6

This script builds T_total by hand and compares it against PyBullet's own
p.getLinkState(...) result for the same joint angles. They should match to
numerical precision - that agreement IS the proof that "URDF origin + axis"
and "DH a, alpha, d, theta" are two descriptions of the same underlying chain.
"""

import numpy as np
import pybullet as p


def quat_to_matrix(quat):
    """PyBullet quaternion (x,y,z,w) -> 3x3 rotation matrix."""
    x, y, z, w = quat
    return np.array([
        [1 - 2*(y*y+z*z),   2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x+z*z),   2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x+y*y)],
    ])


def axis_angle_matrix(axis, theta):
    """Rodrigues' formula: rotation matrix for angle theta about unit axis."""
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def homogeneous(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def quat_multiply(q1, q2):
    """
    Standard Hamilton quaternion product, (x,y,z,w) format.
    Verified by hand against PyBullet's own ground-truth FK output for
    joint 0 of this robot - this is the formula that actually matches.
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return (x, y, z, w)


def quat_conjugate(q):
    """Inverse of a unit quaternion: negate the vector part, keep w."""
    x, y, z, w = q
    return (-x, -y, -z, w)


def compose_transform(posA, ornA, posB, ornB):
    """
    Combine 'frame A relative to world' with 'frame B relative to A' to get
    'frame B relative to world', using rotateVector + quat_multiply.
    """
    rotated_posB = p.rotateVector(ornA, posB)
    new_pos = tuple(a + b for a, b in zip(posA, rotated_posB))
    new_orn = quat_multiply(ornA, ornB)
    return new_pos, new_orn


def manual_forward_kinematics(robot, q, verbose=False):
    """
    Chain each joint's fixed <origin> transform with its variable
    axis-rotation, exactly mirroring T = T1 . T2 . ... . Tn from DH.

    IMPORTANT FIX: empirically, PyBullet's getJointInfo reports
    parentFrameOrn in the CHILD-to-PARENT direction (verified by hand:
    joint j1's URDF says +90 deg about x, but PyBullet reports the
    quaternion for -90 deg - exactly the inverse). We must conjugate it
    to get the parent-to-child orientation the chain actually needs.
    """
    running_pos = (0.0, 0.0, 0.0)
    running_orn = (0.0, 0.0, 0.0, 1.0)   # identity quaternion (x,y,z,w)

    per_link_pose = []

    for idx, joint in enumerate(robot.movable_joints):
        info = p.getJointInfo(robot.gui_id, joint, physicsClientId=robot.gui_cid)
        axis = info[13]
        origin_pos = info[14]
        origin_orn = quat_conjugate(info[15])   # <-- the fix

        # Step 1: apply the joint's fixed <origin> transform
        running_pos, running_orn = compose_transform(
            running_pos, running_orn, origin_pos, origin_orn)

        # Step 2: apply the variable rotation about <axis> by q[idx]
        var_orn = p.getQuaternionFromAxisAngle(axis, q[idx])
        running_pos, running_orn = compose_transform(
            running_pos, running_orn, (0.0, 0.0, 0.0), var_orn)

        per_link_pose.append((np.array(running_pos), running_orn))

    return per_link_pose


def compare_with_pybullet(robot, q):
    """Set the hidden robot to q, then compare manual FK vs PyBullet's own."""
    robot.set_joint_positions_direct(q)

    per_link_pose = manual_forward_kinematics(robot, q)
    manual_pos = per_link_pose[-1][0]

    state = p.getLinkState(robot.chk_id, robot.ee_link,
                           computeForwardKinematics=True,
                           physicsClientId=robot.chk_cid)
    bullet_pos = np.array(state[4])

    print(f"Manual (DH-style chain) FK position : {manual_pos}")
    print(f"PyBullet's own FK position           : {bullet_pos}")
    print(f"Difference                           : "
          f"{np.linalg.norm(manual_pos - bullet_pos):.8f} m")


def diagnose_link_by_link(robot, q):
    """
    Walk the chain one joint at a time, comparing BOTH position and
    orientation against PyBullet's getLinkState for that same link.
    Position alone can miss an orientation bug if a joint's own offset
    happens to be zero or aligned with its rotation axis (as with our
    joints 0 and 1) - orientation catches it immediately.
    """
    print("\n--- Link-by-link diagnostic (position + orientation) ---")
    per_link_pose = manual_forward_kinematics(robot, q)

    for idx, joint in enumerate(robot.movable_joints):
        info = p.getJointInfo(robot.gui_id, joint, physicsClientId=robot.gui_cid)
        axis = info[13]
        child_link_name = info[12].decode("utf-8")

        manual_link_pos, manual_link_orn = per_link_pose[idx]

        bullet_state = p.getLinkState(robot.chk_id, joint,
                                      computeForwardKinematics=True,
                                      physicsClientId=robot.chk_cid)
        bullet_link_pos = np.array(bullet_state[4])
        bullet_link_orn = bullet_state[5]

        pos_diff = np.linalg.norm(manual_link_pos - bullet_link_pos)

        # Compare orientations via the angle between them (quaternion
        # distance), not raw component subtraction, since q and -q
        # represent the same rotation.
        dot = abs(sum(a * b for a, b in zip(manual_link_orn, bullet_link_orn)))
        dot = min(1.0, dot)
        orn_angle_deg = np.degrees(2 * np.arccos(dot))

        flag = "  <-- DIVERGES HERE" if pos_diff > 1e-4 or orn_angle_deg > 0.01 else ""

        print(f"joint {idx} ({child_link_name:<8}) axis={tuple(round(a,2) for a in axis)}")
        print(f"    pos    manual={np.round(manual_link_pos, 4)}  "
              f"bullet={np.round(bullet_link_pos, 4)}  diff={pos_diff:.6f}")
        print(f"    orn    manual={np.round(manual_link_orn, 4)}  "
              f"bullet={np.round(bullet_link_orn, 4)}  "
              f"angle_diff={orn_angle_deg:.4f} deg{flag}")


def dump_raw_joint_data(robot):
    """
    Print exactly what PyBullet reports for each joint's fixed origin and
    axis, straight from getJointInfo, with no assumptions. Compare these
    numbers directly against the URDF's <origin> and <axis> tags.
    """
    print("\n--- Raw joint data from PyBullet (ground truth) ---")
    for idx, joint in enumerate(robot.movable_joints):
        info = p.getJointInfo(robot.gui_id, joint, physicsClientId=robot.gui_cid)
        name = info[1].decode("utf-8")
        axis = info[13]
        origin_pos = info[14]
        origin_orn = info[15]   # (x, y, z, w)
        euler = p.getEulerFromQuaternion(origin_orn)  # (roll, pitch, yaw) rad

        print(f"joint '{name}' (index {idx}):")
        print(f"    axis        = {tuple(round(a, 4) for a in axis)}")
        print(f"    origin_pos  = {tuple(round(a, 4) for a in origin_pos)}")
        print(f"    origin_orn  = {tuple(round(a, 4) for a in origin_orn)}  (x,y,z,w)")
        print(f"    origin_rpy  = {tuple(round(np.degrees(a), 2) for a in euler)} deg "
              f"(roll,pitch,yaw)")


if __name__ == "__main__":
    import os
    import pybullet_data
    from puma_robot import PumaRobot

    here = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.join(here, "puma560_description", "urdf",
                             "puma560_robot.urdf")

    gui_cid = p.connect(p.DIRECT)
    chk_cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=gui_cid)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=chk_cid)

    robot = PumaRobot(urdf_path, gui_cid, chk_cid)

    dump_raw_joint_data(robot)

    test_q = [0.3, -0.5, 0.8, 0.2, -0.4, 0.1][:robot.dof]
    compare_with_pybullet(robot, test_q)
    diagnose_link_by_link(robot, test_q)
