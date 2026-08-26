"""
main_sliders.py
---------------
Same pipeline as main.py, but the X/Y/Z target is entered via PyBullet's
built-in debug-parameter sliders instead of the terminal, plus a "Go" button
to trigger the motion (so dragging a slider doesn't fire a request on every
tiny mouse movement).

p.addUserDebugParameter(name, lower, upper, start) creates a slider in the
GUI's side panel and returns an integer ID.
p.readUserDebugParameter(id) reads its current numeric value at any time.

A "button" in this API is just a slider with rangeMin == rangeMax; PyBullet
treats each click as incrementing its value by 1, so watching for the value
to change is how you detect a click.
"""

import os
import time
import numpy as np
import pybullet as p
import pybullet_data

from puma_robot import PumaRobot
from ik_solver import solve_ik
from trajectory import generate_trajectory, validate_trajectory

URDF_RELATIVE_PATH = os.path.join("puma560_description", "urdf", "puma560_robot.urdf")
SIM_TIMESTEP = 1.0 / 240.0
NUM_WAYPOINTS = 240
STEPS_PER_WAYPOINT = 2
POSITION_GAIN = 0.3
MAX_JOINT_FORCE = 500.0

# Slider ranges in metres - adjust once you know your model's actual workspace
X_RANGE = (-1.0, 1.0, 0.4)   # (min, max, start)
Y_RANGE = (-1.0, 1.0, 0.1)
Z_RANGE = (0.0, 1.5, 0.6)


def setup_simulation():
    gui_cid = p.connect(p.GUI)
    chk_cid = p.connect(p.DIRECT)

    # Keep the GUI panel ON this time -- that's where the sliders live.
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=gui_cid)

    for cid in (gui_cid, chk_cid):
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(SIM_TIMESTEP, physicsClientId=cid)

    p.loadURDF("plane.urdf", physicsClientId=gui_cid)
    p.resetDebugVisualizerCamera(cameraDistance=2.2, cameraYaw=50, cameraPitch=-30,
                                 cameraTargetPosition=[0, 0, 0.4], physicsClientId=gui_cid)
    return gui_cid, chk_cid


def draw_target_marker(gui_cid, position, colour=(0, 1, 0)):
    visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.03,
                                 rgbaColor=[*colour, 0.6], physicsClientId=gui_cid)
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual,
                             basePosition=list(position), physicsClientId=gui_cid)


def execute_trajectory(robot, waypoints, gui_cid):
    prev_ee = robot.get_ee_position()
    for q in waypoints:
        p.setJointMotorControlArray(
            bodyUniqueId=robot.gui_id, jointIndices=robot.movable_joints,
            controlMode=p.POSITION_CONTROL, targetPositions=list(q),
            forces=[MAX_JOINT_FORCE] * robot.dof,
            positionGains=[POSITION_GAIN] * robot.dof, physicsClientId=gui_cid)

        for _ in range(STEPS_PER_WAYPOINT):
            p.stepSimulation(physicsClientId=gui_cid)
            time.sleep(SIM_TIMESTEP)

        contacts = p.getContactPoints(bodyA=robot.gui_id, bodyB=robot.gui_id,
                                      physicsClientId=gui_cid)
        for c in contacts:
            a, b = c[3], c[4]
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key not in robot._adjacent_pairs:
                print("  !! SELF-COLLISION DURING MOTION - stopping.")
                hold = robot.get_joint_positions()
                p.setJointMotorControlArray(
                    bodyUniqueId=robot.gui_id, jointIndices=robot.movable_joints,
                    controlMode=p.POSITION_CONTROL, targetPositions=hold,
                    forces=[MAX_JOINT_FORCE] * robot.dof, physicsClientId=gui_cid)
                return False

        now_ee = robot.get_ee_position()
        if np.linalg.norm(now_ee - prev_ee) > 1e-4:
            p.addUserDebugLine(prev_ee.tolist(), now_ee.tolist(),
                               lineColorRGB=[1, 0.4, 0], lineWidth=2.0,
                               lifeTime=25.0, physicsClientId=gui_cid)
            prev_ee = now_ee

    for _ in range(120):
        p.stepSimulation(physicsClientId=gui_cid)
        time.sleep(SIM_TIMESTEP)
    return True


def handle_target(robot, target, gui_cid):
    print("\n" + "-" * 62)
    print(f"TARGET: X={target[0]:+.3f} Y={target[1]:+.3f} Z={target[2]:+.3f}")

    result = solve_ik(robot, target)
    if not result.success:
        print(f"REJECTED: {result.reason}")
        for line in result.detail:
            print(f"  {line}")
        draw_target_marker(gui_cid, target, colour=(1, 0, 0))
        return

    print(f"IK OK (error {result.position_error*1000:.2f} mm), checking path...")
    q_start = robot.get_joint_positions()
    waypoints = generate_trajectory(q_start, result.joint_config, NUM_WAYPOINTS)

    safe, report = validate_trajectory(robot, waypoints)
    if not safe:
        print("REJECTED: unsafe trajectory")
        for line in report:
            print(f"  {line}")
        draw_target_marker(gui_cid, target, colour=(1, 0.5, 0))
        return

    print("Path validated. Executing...")
    draw_target_marker(gui_cid, target, colour=(0, 1, 0))
    execute_trajectory(robot, waypoints, gui_cid)
    print("Done.")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.join(here, URDF_RELATIVE_PATH)

    gui_cid, chk_cid = setup_simulation()
    robot = PumaRobot(urdf_path, gui_cid, chk_cid)
    robot.print_summary()

    print("Estimating workspace...")
    robot.estimate_workspace(samples=3000)

    home = list(robot.rest_poses)
    for idx, joint in enumerate(robot.movable_joints):
        p.resetJointState(robot.gui_id, joint, home[idx], physicsClientId=gui_cid)
    for _ in range(60):
        p.stepSimulation(physicsClientId=gui_cid)

    # ---- Create the sliders -------------------------------------------
    x_slider = p.addUserDebugParameter("Target X", *X_RANGE, physicsClientId=gui_cid)
    y_slider = p.addUserDebugParameter("Target Y", *Y_RANGE, physicsClientId=gui_cid)
    z_slider = p.addUserDebugParameter("Target Z", *Z_RANGE, physicsClientId=gui_cid)
    # A "button" is a zero-range slider: each click bumps its value by 1.
    go_button = p.addUserDebugParameter("Send to Target", 1, 0, 0, physicsClientId=gui_cid)

    last_button_value = p.readUserDebugParameter(go_button, physicsClientId=gui_cid)

    print("\nUse the sliders in the GUI panel to set X, Y, Z, then click "
          "'Send to Target'.")
    print("Close the window to quit.")

    try:
        while True:
            button_value = p.readUserDebugParameter(go_button, physicsClientId=gui_cid)

            if button_value != last_button_value:
                last_button_value = button_value
                target = [
                    p.readUserDebugParameter(x_slider, physicsClientId=gui_cid),
                    p.readUserDebugParameter(y_slider, physicsClientId=gui_cid),
                    p.readUserDebugParameter(z_slider, physicsClientId=gui_cid),
                ]
                handle_target(robot, target, gui_cid)

            p.stepSimulation(physicsClientId=gui_cid)
            time.sleep(SIM_TIMESTEP)
    except KeyboardInterrupt:
        pass

    p.disconnect(physicsClientId=gui_cid)
    p.disconnect(physicsClientId=chk_cid)


if __name__ == "__main__":
    main()