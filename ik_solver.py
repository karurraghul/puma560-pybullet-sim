"""
ik_solver.py
------------
Inverse kinematics + reachability diagnosis.

Forward kinematics (joint angles -> end-effector pose) is a single matrix
product and always has exactly one answer. Inverse kinematics is the hard
direction: given a target (x, y, z), find joint angles that put the tool there.
It may have many solutions, or none at all.

PyBullet solves it NUMERICALLY (damped-least-squares on the Jacobian, iterated).
That solver always returns *something* — even for an impossible target it hands
back the closest configuration it could converge to. So the returned angles are
a HYPOTHESIS, not a guarantee.

The critical step is therefore verification: we push the returned angles back
through forward kinematics and measure how far the tool actually lands from the
requested point. If that error is large, the target genuinely isn't reachable,
and we then work out *why* so we can tell the user (assignment requirement 7).
"""

import numpy as np
import pybullet as p


class IKResult:
    """Small container so main.py can branch cleanly on the outcome."""

    def __init__(self, success, joint_config=None, reason="", detail=None,
                 position_error=None, achieved_position=None):
        self.success = success
        self.joint_config = joint_config
        self.reason = reason
        self.detail = detail or []
        self.position_error = position_error
        self.achieved_position = achieved_position


def solve_ik(robot, target_xyz,
             position_tolerance=0.01,
             max_iterations=200,
             residual_threshold=1e-5):
    """
    Attempt to find a valid joint configuration that places the end-effector
    at target_xyz, and fully validate it.

    Validation order (cheapest / most informative first):
      1. Is the point even inside the arm's workspace envelope?
      2. Did the numerical IK actually converge to the point?
      3. Does the solution respect every joint limit?
      4. Is the solution free of self-collision?

    Returns an IKResult.
    """
    target = np.array(target_xyz, dtype=float)
    base = np.array(robot.base_position, dtype=float)
    reach = np.linalg.norm(target - base)

    # ---------------------------------------------------------------- #
    # 1. Workspace envelope pre-check
    # ---------------------------------------------------------------- #
    # This is a geometric argument, independent of the solver: the arm has
    # fixed link lengths, so there is a maximum distance the tool can ever be
    # from the base, and (because of the shoulder/elbow geometry) a small
    # region close in that it cannot fold into either.
    if robot.workspace_max is not None:
        if reach > robot.workspace_max:
            return IKResult(
                False,
                reason="TARGET OUTSIDE WORKSPACE (too far)",
                detail=[
                    f"Requested point is {reach:.3f} m from the robot base.",
                    f"Maximum reachable radius is about "
                    f"{robot.workspace_max:.3f} m.",
                    "The arm's link lengths are fixed, so no combination of "
                    "joint angles can extend the tool that far.",
                ],
            )
        if reach < robot.workspace_min:
            return IKResult(
                False,
                reason="TARGET OUTSIDE WORKSPACE (too close to base)",
                detail=[
                    f"Requested point is only {reach:.3f} m from the base.",
                    f"Minimum reachable radius is about "
                    f"{robot.workspace_min:.3f} m.",
                    "This point lies inside the arm's inner dead zone - the "
                    "links cannot fold tightly enough to reach back into it.",
                ],
            )

    # ---------------------------------------------------------------- #
    # 2. Run the numerical solver
    # ---------------------------------------------------------------- #
    # We pass the joint limits, ranges and rest poses so PyBullet uses its
    # null-space variant: among the infinitely many solutions of a redundant
    # pose, it prefers ones near the middle of each joint's travel, which
    # naturally avoids limit violations and awkward configurations.
    solution = p.calculateInverseKinematics(
        robot.chk_id,
        robot.ee_link,
        targetPosition=list(target),
        lowerLimits=robot.lower_limits,
        upperLimits=robot.upper_limits,
        jointRanges=robot.joint_ranges,
        restPoses=robot.rest_poses,
        maxNumIterations=max_iterations,
        residualThreshold=residual_threshold,
        physicsClientId=robot.chk_cid,
    )
    q = list(solution)[:robot.dof]

    # ---------------------------------------------------------------- #
    # 3. Verify the solution with forward kinematics
    # ---------------------------------------------------------------- #
    achieved, _ = robot.forward_kinematics(q)
    error = float(np.linalg.norm(achieved - target))

    if error > position_tolerance:
        return IKResult(
            False,
            joint_config=q,
            reason="IK DID NOT CONVERGE",
            detail=[
                f"Best configuration the solver found lands the tool at "
                f"({achieved[0]:+.3f}, {achieved[1]:+.3f}, {achieved[2]:+.3f}).",
                f"That is {error:.3f} m away from the requested point "
                f"(tolerance {position_tolerance:.3f} m).",
                "The point is inside the overall workspace envelope, but no "
                "joint configuration within the limits reaches it - typically "
                "a shadowed region, a joint-limit-blocked pocket, or a "
                "kinematic singularity where the Jacobian loses rank.",
            ],
            position_error=error,
            achieved_position=achieved,
        )

    # ---------------------------------------------------------------- #
    # 4. Joint limits (requirement 9)
    # ---------------------------------------------------------------- #
    limits_ok, limit_violations = robot.check_joint_limits(q)
    if not limits_ok:
        return IKResult(
            False,
            joint_config=q,
            reason="JOINT LIMIT VIOLATION",
            detail=["The IK solution requires joints outside their range:"]
                   + ["  - " + v for v in limit_violations],
            position_error=error,
            achieved_position=achieved,
        )

    # ---------------------------------------------------------------- #
    # 5. Self-collision (requirement 8)
    # ---------------------------------------------------------------- #
    colliding, pairs = robot.check_self_collision(q)
    if colliding:
        detail = ["The target pose makes the arm collide with itself:"]
        for a, b, dist in pairs:
            detail.append(f"  - '{robot.link_name(a)}' and "
                          f"'{robot.link_name(b)}' (separation {dist:.4f} m)")
        return IKResult(
            False,
            joint_config=q,
            reason="SELF-COLLISION AT TARGET POSE",
            detail=detail,
            position_error=error,
            achieved_position=achieved,
        )

    # ---------------------------------------------------------------- #
    # All checks passed
    # ---------------------------------------------------------------- #
    return IKResult(
        True,
        joint_config=q,
        reason="Target is reachable and the configuration is valid.",
        position_error=error,
        achieved_position=achieved,
    )