"""
trajectory.py
-------------
Trajectory generation in JOINT space, plus validation of the whole path.

Why joint space and not Cartesian space?
Because we already have a validated start configuration and a validated goal
configuration. Interpolating between them in joint space guarantees every
intermediate configuration is a genuine, achievable robot pose. (Interpolating
the *tool position* in a straight line instead can force the arm through a
singularity mid-path, which is a classic failure mode.)

Why a quintic (5th-order) polynomial and not a straight linear ramp?
A linear interpolation q(t) = q0 + t*(qf - q0) has constant velocity, which
means velocity jumps from 0 to a finite value at t=0 and back to 0 at t=1.
An instantaneous velocity change is infinite acceleration, i.e. infinite
torque - physically impossible and visibly jerky.

A quintic time-scaling s(t) = 10t^3 - 15t^4 + 6t^5 satisfies six boundary
conditions:
    s(0)=0      s(1)=1        (start at q0, end at qf)
    s'(0)=0     s'(1)=0       (start and end at rest)
    s''(0)=0    s''(1)=0      (no acceleration jump at either end)
That gives smooth, controlled, jerk-limited motion - which is exactly what
assignment requirements 5 and 6 are asking for.
"""

import numpy as np


def quintic_scaling(t):
    """
    Normalised time-scaling s in [0,1] for normalised time t in [0,1].
    s(0)=0, s(1)=1, with zero first and second derivatives at both ends.
    """
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def generate_trajectory(q_start, q_goal, num_waypoints=240):
    """
    Build a list of joint configurations from q_start to q_goal.

    Each waypoint is q0 + s(t) * (qf - q0), where s is the quintic scaling.
    Because s starts and ends flat, the arm eases out of rest and eases back
    into rest rather than snapping between poses.
    """
    q0 = np.array(q_start, dtype=float)
    qf = np.array(q_goal, dtype=float)
    delta = qf - q0

    waypoints = []
    for i in range(num_waypoints + 1):
        t = i / float(num_waypoints)          # normalised time 0 -> 1
        s = quintic_scaling(t)
        waypoints.append(q0 + s * delta)

    return waypoints


def validate_trajectory(robot, waypoints, check_every=4):
    """
    Requirement 10, 'safe trajectory': check the whole PATH, not just the
    endpoints. A start pose and a goal pose can both be perfectly valid while
    the motion between them sweeps the arm through itself.

    We replay every (check_every-th) waypoint on the hidden validation robot
    and test joint limits and self-collision at each one.

    Returns (is_safe, failure_report_lines).
    """
    for i, q in enumerate(waypoints):
        if i % check_every != 0 and i != len(waypoints) - 1:
            continue

        limits_ok, limit_violations = robot.check_joint_limits(q)
        if not limits_ok:
            report = [
                f"Unsafe trajectory: joint limit violated at waypoint "
                f"{i}/{len(waypoints) - 1} "
                f"({100.0 * i / (len(waypoints) - 1):.0f}% along the path)."
            ]
            report += ["  - " + v for v in limit_violations]
            return False, report

        colliding, pairs = robot.check_self_collision(q)
        if colliding:
            report = [
                f"Unsafe trajectory: self-collision would occur at waypoint "
                f"{i}/{len(waypoints) - 1} "
                f"({100.0 * i / (len(waypoints) - 1):.0f}% along the path)."
            ]
            for a, b, dist in pairs:
                report.append(f"  - '{robot.link_name(a)}' and "
                              f"'{robot.link_name(b)}' "
                              f"(separation {dist:.4f} m)")
            report.append("  The start and goal poses are individually valid, "
                          "but the straight joint-space path between them is "
                          "not. Motion aborted before execution.")
            return False, report

    return True, []