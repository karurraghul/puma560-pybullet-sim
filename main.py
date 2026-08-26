"""
main.py
-------
PUMA 560 motion simulation in PyBullet.

Pipeline for every target the user enters:

    user types X, Y, Z
            |
            v
    [ 1 ] workspace envelope check      -> reachable at all?
    [ 2 ] numerical IK + FK verification-> did it actually converge?
    [ 3 ] joint limit check on solution -> within operating range?
    [ 4 ] self-collision check at goal  -> arm doesn't hit itself?
            |
            v
    [ 5 ] generate quintic joint-space trajectory
    [ 6 ] validate EVERY waypoint on the path (safe trajectory)
            |
            v
    [ 7 ] execute under position control, stepping the physics,
          while monitoring for self-collision in real time

If any check fails, nothing moves and the reason is printed.

Run:  python main.py
"""

import os
import time
import numpy as np
import pybullet as p
import pybullet_data

from puma_robot import PumaRobot
from ik_solver import solve_ik
from trajectory import generate_trajectory, validate_trajectory


# ---------------------------------------------------------------------- #
# Configuration
# ---------------------------------------------------------------------- #
URDF_RELATIVE_PATH = os.path.join("puma560_description", "urdf",
                                  "puma560_robot.urdf")

SIM_TIMESTEP = 1.0 / 240.0     # physics step (240 Hz, PyBullet's default)
STEPS_PER_WAYPOINT = 2         # how long the controller chases each waypoint
NUM_WAYPOINTS = 240            # path resolution -> ~2 s of motion
POSITION_GAIN = 0.3            # PD position gain for the joint motors
MAX_JOINT_FORCE = 500.0        # N*m ceiling so motors behave like real actuators


# ---------------------------------------------------------------------- #
# Scene setup
# ---------------------------------------------------------------------- #
def setup_simulation():
    """Create the visible GUI client and the hidden validation client."""
    gui_cid = p.connect(p.GUI)
    chk_cid = p.connect(p.DIRECT)          # headless, used only for checking

    # The built-in debug side panels render badly on some Windows GPU drivers
    # and we don't need them - our status output goes to the terminal.
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=gui_cid)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=gui_cid)

    for cid in (gui_cid, chk_cid):
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(SIM_TIMESTEP, physicsClientId=cid)

    p.loadURDF("plane.urdf", physicsClientId=gui_cid)

    p.resetDebugVisualizerCamera(cameraDistance=2.2,
                                 cameraYaw=50,
                                 cameraPitch=-30,
                                 cameraTargetPosition=[0, 0, 0.4],
                                 physicsClientId=gui_cid)
    return gui_cid, chk_cid


def draw_target_marker(gui_cid, position, colour=(0, 1, 0)):
    """Small translucent sphere showing where the user asked the tool to go."""
    visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.03,
                                 rgbaColor=[colour[0], colour[1], colour[2], 0.6],
                                 physicsClientId=gui_cid)
    return p.createMultiBody(baseMass=0,
                             baseVisualShapeIndex=visual,
                             basePosition=list(position),
                             physicsClientId=gui_cid)


# ---------------------------------------------------------------------- #
# Motion execution (requirements 5, 6, 8, 10)
# ---------------------------------------------------------------------- #
def execute_trajectory(robot, waypoints, gui_cid, trace=True):
    """
    Drive the VISIBLE robot along the pre-validated waypoint list.

    Crucially this uses setJointMotorControl2 in POSITION_CONTROL and steps the
    physics engine between waypoints. The motors chase each successive target,
    so the arm is actually *driven* through the path by simulated actuators -
    it does not teleport (requirement 6). resetJointState would teleport, which
    is exactly what we are avoiding here.

    We also re-check self-collision on the real robot as it moves, because the
    executed motion can differ slightly from the planned one (the controller
    lags, gravity acts on the links).
    """
    prev_ee = robot.get_ee_position() if trace else None

    for i, q in enumerate(waypoints):
        p.setJointMotorControlArray(
            bodyUniqueId=robot.gui_id,
            jointIndices=robot.movable_joints,
            controlMode=p.POSITION_CONTROL,
            targetPositions=list(q),
            forces=[MAX_JOINT_FORCE] * robot.dof,
            positionGains=[POSITION_GAIN] * robot.dof,
            physicsClientId=gui_cid,
        )

        for _ in range(STEPS_PER_WAYPOINT):
            p.stepSimulation(physicsClientId=gui_cid)
            time.sleep(SIM_TIMESTEP)

        # ---- runtime self-collision monitoring on the real robot ----------
        contacts = p.getContactPoints(bodyA=robot.gui_id, bodyB=robot.gui_id,
                                      physicsClientId=gui_cid)
        real_hits = []
        for c in contacts:
            a, b = c[3], c[4]
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key in robot._adjacent_pairs:
                continue
            real_hits.append(key)

        if real_hits:
            print("\n  !! SELF-COLLISION DETECTED DURING MOTION - stopping.")
            for a, b in set(real_hits):
                print(f"     '{robot.link_name(a)}' touching "
                      f"'{robot.link_name(b)}'")
            # Freeze the arm exactly where it is rather than continuing.
            hold = robot.get_joint_positions()
            p.setJointMotorControlArray(
                bodyUniqueId=robot.gui_id,
                jointIndices=robot.movable_joints,
                controlMode=p.POSITION_CONTROL,
                targetPositions=hold,
                forces=[MAX_JOINT_FORCE] * robot.dof,
                physicsClientId=gui_cid,
            )
            return False

        # ---- draw the tool path so the motion is visible after the fact ---
        if trace:
            now_ee = robot.get_ee_position()
            if np.linalg.norm(now_ee - prev_ee) > 1e-4:
                p.addUserDebugLine(prev_ee.tolist(), now_ee.tolist(),
                                   lineColorRGB=[1, 0.4, 0],
                                   lineWidth=2.0,
                                   lifeTime=25.0,
                                   physicsClientId=gui_cid)
                prev_ee = now_ee

    # Let the controller settle onto the final target
    for _ in range(120):
        p.stepSimulation(physicsClientId=gui_cid)
        time.sleep(SIM_TIMESTEP)

    return True


# ---------------------------------------------------------------------- #
# One full request cycle
# ---------------------------------------------------------------------- #
def handle_target(robot, target, gui_cid):
    print("\n" + "-" * 62)
    print(f"TARGET REQUESTED : X={target[0]:+.3f}  Y={target[1]:+.3f}  "
          f"Z={target[2]:+.3f}")
    print("-" * 62)

    # ---- Checks 1-4: reachability, convergence, limits, collision --------
    print("[1/3] Validating target ...")
    result = solve_ik(robot, target)

    if not result.success:
        print(f"\n  REJECTED: {result.reason}")
        for line in result.detail:
            print(f"  {line}")
        print("\n  The robot will not move.")
        draw_target_marker(gui_cid, target, colour=(1, 0, 0))
        return

    print(f"      OK - IK converged (position error "
          f"{result.position_error * 1000:.2f} mm)")
    print("      OK - all joints within limits")
    print("      OK - no self-collision at target pose")
    print("      Joint solution (deg): " +
          ", ".join(f"{np.degrees(a):+.1f}" for a in result.joint_config))

    # ---- Check 5-6: build and validate the path --------------------------
    print("[2/3] Generating quintic trajectory and validating the path ...")
    q_start = robot.get_joint_positions()
    waypoints = generate_trajectory(q_start, result.joint_config,
                                    num_waypoints=NUM_WAYPOINTS)

    safe, report = validate_trajectory(robot, waypoints)
    if not safe:
        print("\n  REJECTED: UNSAFE TRAJECTORY")
        for line in report:
            print(f"  {line}")
        draw_target_marker(gui_cid, target, colour=(1, 0.5, 0))
        return

    print(f"      OK - all {len(waypoints)} waypoints are collision-free "
          f"and within limits")

    # ---- Check 7: execute ------------------------------------------------
    print("[3/3] Executing motion ...")
    draw_target_marker(gui_cid, target, colour=(0, 1, 0))
    completed = execute_trajectory(robot, waypoints, gui_cid)

    if completed:
        final_ee = robot.get_ee_position()
        err = np.linalg.norm(final_ee - np.array(target))
        print(f"      Motion complete.")
        print(f"      Tool landed at ({final_ee[0]:+.3f}, {final_ee[1]:+.3f}, "
              f"{final_ee[2]:+.3f}) - {err * 1000:.1f} mm from target.")
    else:
        print("      Motion aborted mid-path for safety.")


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.join(here, URDF_RELATIVE_PATH)

    if not os.path.exists(urdf_path):
        print(f"URDF not found at:\n  {urdf_path}")
        print("Check the puma560_description folder location.")
        return

    gui_cid, chk_cid = setup_simulation()
    robot = PumaRobot(urdf_path, gui_cid, chk_cid)
    robot.print_summary()

    print("\nEstimating reachable workspace (sampling random valid poses) ...")
    w_min, w_max = robot.estimate_workspace(samples=3000)
    print(f"  Reachable radius from base: {w_min:.3f} m to {w_max:.3f} m")

    # Move to a sensible starting pose so the arm doesn't begin folded up.
    home = list(robot.rest_poses)
    for idx, joint in enumerate(robot.movable_joints):
        p.resetJointState(robot.gui_id, joint, home[idx], physicsClientId=gui_cid)
    for _ in range(60):
        p.stepSimulation(physicsClientId=gui_cid)

    ee = robot.get_ee_position()
    print(f"  Starting tool position: ({ee[0]:+.3f}, {ee[1]:+.3f}, {ee[2]:+.3f})")

    print("\n" + "=" * 62)
    print("Enter target coordinates in metres, e.g.:  0.4 0.1 0.6")
    print("Type 'q' to quit.")
    print("=" * 62)

    while True:
        try:
            raw = input("\nTarget X Y Z > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if raw.lower() in ("q", "quit", "exit"):
            break
        if not raw:
            continue

        parts = raw.replace(",", " ").split()
        if len(parts) != 3:
            print("  Please enter exactly three numbers, e.g. 0.4 0.1 0.6")
            continue

        try:
            target = [float(v) for v in parts]
        except ValueError:
            print("  Could not parse those as numbers. Try again.")
            continue

        handle_target(robot, target, gui_cid)

    print("\nShutting down.")
    p.disconnect(physicsClientId=gui_cid)
    p.disconnect(physicsClientId=chk_cid)


if __name__ == "__main__":
    main()