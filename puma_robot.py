"""
puma_robot.py
-------------
Wrapper around the PUMA 560 URDF in PyBullet.

Design note (worth being able to explain):
We load the robot TWICE:
  * once into the GUI client  -> the visible simulation the user watches
  * once into a DIRECT client -> a hidden "scratch pad" used only for validation

Why? Because to test whether a candidate joint configuration is self-colliding
or out of limits, we have to actually PUT the robot into that configuration.
If we did that in the visible sim, the robot would visibly teleport around
while we're only "thinking". The DIRECT client lets us test poses invisibly,
so the visible robot only ever executes motion that has already been validated.
"""

import os
import numpy as np
import pybullet as p


class PumaRobot:

    def __init__(self, urdf_path, gui_client, check_client, base_position=(0, 0, 0)):
        self.urdf_path = urdf_path
        self.gui_cid = gui_client
        self.chk_cid = check_client
        self.base_position = list(base_position)

        # Mesh paths inside the URDF are relative, so PyBullet needs to know
        # which folder to resolve them from.
        urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
        p.setAdditionalSearchPath(urdf_dir, physicsClientId=self.gui_cid)
        p.setAdditionalSearchPath(urdf_dir, physicsClientId=self.chk_cid)

        load_flags = (p.URDF_USE_SELF_COLLISION |
                      p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT)

        self.gui_id = p.loadURDF(urdf_path,
                                 basePosition=self.base_position,
                                 useFixedBase=True,
                                 flags=load_flags,
                                 physicsClientId=self.gui_cid)

        self.chk_id = p.loadURDF(urdf_path,
                                 basePosition=self.base_position,
                                 useFixedBase=True,
                                 flags=load_flags,
                                 physicsClientId=self.chk_cid)

        if self.gui_id < 0 or self.chk_id < 0:
            raise RuntimeError("Failed to load PUMA 560 URDF: " + urdf_path)

        self.num_joints = p.getNumJoints(self.gui_id, physicsClientId=self.gui_cid)

        # ---- Catalogue the movable (revolute/prismatic) joints -------------
        self.movable_joints = []      # PyBullet joint indices we can actually drive
        self.joint_names = []
        self.lower_limits = []
        self.upper_limits = []
        self.joint_ranges = []
        self.parent_of = {}           # link index -> parent link index

        for j in range(self.num_joints):
            info = p.getJointInfo(self.gui_id, j, physicsClientId=self.gui_cid)
            j_name = info[1].decode("utf-8")
            j_type = info[2]
            lower, upper = info[8], info[9]
            parent_link = info[16]

            self.parent_of[j] = parent_link

            if j_type in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                # A URDF "continuous" joint has upper <= lower (no limit given).
                # We clamp it to +/- pi so the IK null-space arguments stay valid.
                if upper <= lower:
                    lower, upper = -np.pi, np.pi

                self.movable_joints.append(j)
                self.joint_names.append(j_name)
                self.lower_limits.append(lower)
                self.upper_limits.append(upper)
                self.joint_ranges.append(upper - lower)

        self.dof = len(self.movable_joints)

        # End-effector link = last link in the chain (may be a fixed tool link).
        self.ee_link = self.num_joints - 1

        # "Rest pose" = mid-point of every joint's range. PyBullet's IK uses this
        # as a null-space bias, which keeps solutions away from the limits.
        self.rest_poses = [(l + u) / 2.0
                           for l, u in zip(self.lower_limits, self.upper_limits)]

        # Link pairs that are directly connected — they always touch, so a
        # contact between them is NOT a real self-collision.
        self._adjacent_pairs = set()
        for j in range(self.num_joints):
            parent = self.parent_of[j]
            self._adjacent_pairs.add((min(j, parent), max(j, parent)))

        self.workspace_min = None
        self.workspace_max = None

    # ------------------------------------------------------------------ #
    # Basic state access
    # ------------------------------------------------------------------ #

    def get_joint_positions(self, client=None):
        """Current angles of all movable joints (visible robot by default)."""
        cid = self.gui_cid if client is None else client
        body = self.gui_id if client is None else self.chk_id
        states = p.getJointStates(body, self.movable_joints, physicsClientId=cid)
        return [s[0] for s in states]

    def set_joint_positions_direct(self, q):
        """
        Hard-set the HIDDEN robot's joints (no physics, instant).
        Used only for validation, never for the visible motion.
        """
        for idx, joint in enumerate(self.movable_joints):
            p.resetJointState(self.chk_id, joint, q[idx],
                              targetVelocity=0.0, physicsClientId=self.chk_cid)

    def forward_kinematics(self, q):
        """
        Where does the end-effector end up for joint configuration q?
        We let Bullet do the DH chain multiplication for us by setting the
        hidden robot to q and reading the link's world transform.
        """
        self.set_joint_positions_direct(q)
        state = p.getLinkState(self.chk_id, self.ee_link,
                               computeForwardKinematics=True,
                               physicsClientId=self.chk_cid)
        position = np.array(state[4])   # world position of the link frame
        orientation = state[5]          # world orientation (quaternion)
        return position, orientation

    def get_ee_position(self):
        """End-effector position of the VISIBLE robot right now."""
        state = p.getLinkState(self.gui_id, self.ee_link,
                               computeForwardKinematics=True,
                               physicsClientId=self.gui_cid)
        return np.array(state[4])

    # ------------------------------------------------------------------ #
    # Requirement 9: joint limit validation
    # ------------------------------------------------------------------ #

    def check_joint_limits(self, q, tol=1e-6):
        """
        Returns (ok, list_of_violation_strings).
        A configuration is only valid if EVERY joint sits inside its
        URDF-declared operating range.
        """
        violations = []
        for i, angle in enumerate(q):
            lo, hi = self.lower_limits[i], self.upper_limits[i]
            if angle < lo - tol or angle > hi + tol:
                violations.append(
                    f"{self.joint_names[i]} = {np.degrees(angle):+.1f} deg "
                    f"is outside its range [{np.degrees(lo):+.1f}, "
                    f"{np.degrees(hi):+.1f}] deg"
                )
        return (len(violations) == 0), violations

    # ------------------------------------------------------------------ #
    # Requirement 8: self-collision validation
    # ------------------------------------------------------------------ #

    def check_self_collision(self, q, safety_margin=0.001):
        """
        Put the hidden robot into configuration q and ask Bullet which of its
        own links are touching (or within safety_margin of touching).

        Directly-connected links are ignored: a joint's two links are always
        in contact at the joint itself, which is not a collision.

        Returns (is_colliding, list_of_colliding_link_pairs).
        """
        self.set_joint_positions_direct(q)
        p.performCollisionDetection(physicsClientId=self.chk_cid)

        pairs = []
        contacts = p.getClosestPoints(bodyA=self.chk_id, bodyB=self.chk_id,
                                      distance=safety_margin,
                                      physicsClientId=self.chk_cid)
        for c in contacts:
            link_a, link_b = c[3], c[4]
            if link_a == link_b:
                continue
            key = (min(link_a, link_b), max(link_a, link_b))
            if key in self._adjacent_pairs:
                continue
            if key not in [(pa, pb) for pa, pb, _ in pairs]:
                pairs.append((key[0], key[1], c[8]))   # c[8] = contact distance

        return (len(pairs) > 0), pairs

    def link_name(self, link_index):
        if link_index < 0:
            return "base_link"
        info = p.getJointInfo(self.gui_id, link_index, physicsClientId=self.gui_cid)
        return info[12].decode("utf-8")

    # ------------------------------------------------------------------ #
    # Workspace envelope estimate (used to explain WHY a target is unreachable)
    # ------------------------------------------------------------------ #

    def estimate_workspace(self, samples=4000, seed=0):
        """
        Monte-Carlo estimate of the reachable radius around the base.

        We sample random valid joint configurations, run FK on each, and record
        how far the end-effector lands from the base. The min/max of that gives
        a practical inner/outer boundary of the reachable workspace.

        This is what lets us tell the user "that point is beyond the arm's
        reach" instead of just "IK failed".
        """
        rng = np.random.default_rng(seed)
        base = np.array(self.base_position, dtype=float)
        distances = []

        for _ in range(samples):
            q = [rng.uniform(lo, hi)
                 for lo, hi in zip(self.lower_limits, self.upper_limits)]
            pos, _ = self.forward_kinematics(q)
            distances.append(np.linalg.norm(pos - base))

        self.workspace_min = float(np.min(distances))
        self.workspace_max = float(np.max(distances))

        # Restore the hidden robot to a neutral pose after sampling
        self.set_joint_positions_direct(self.rest_poses)
        return self.workspace_min, self.workspace_max

    # ------------------------------------------------------------------ #
    # Console summary
    # ------------------------------------------------------------------ #

    def print_summary(self):
        print("\n" + "=" * 62)
        print("PUMA 560 model loaded")
        print("=" * 62)
        print(f"Total links/joints in URDF : {self.num_joints}")
        print(f"Controllable DOF           : {self.dof}")
        print(f"End-effector link          : {self.link_name(self.ee_link)} "
              f"(index {self.ee_link})")
        print("-" * 62)
        print(f"{'idx':>3}  {'joint name':<24} {'lower':>9} {'upper':>9}  (deg)")
        print("-" * 62)
        for i, j in enumerate(self.movable_joints):
            print(f"{j:>3}  {self.joint_names[i]:<24} "
                  f"{np.degrees(self.lower_limits[i]):>9.1f} "
                  f"{np.degrees(self.upper_limits[i]):>9.1f}")
        print("=" * 62)