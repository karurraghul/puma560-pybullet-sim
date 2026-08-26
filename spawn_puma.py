import pybullet as p
import pybullet_data
import time
import os

# --- Connect to GUI ---
physics_client = p.connect(p.GUI)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)  # hide the cluttered side panels

# --- Basic world setup ---
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
plane_id = p.loadURDF("plane.urdf")

# --- Load PUMA 560 ---
# Path to the urdf folder we copied into the project
urdf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "puma560_description", "urdf")
urdf_path = os.path.join(urdf_dir, "puma560_robot.urdf")

# setAdditionalSearchPath so relative "meshes/..." resolves correctly
p.setAdditionalSearchPath(urdf_dir)

puma_id = p.loadURDF(
    urdf_path,
    basePosition=[0, 0, 0],
    useFixedBase=True,          # bolt the base to the ground, like a real PUMA 560
    flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
)

if puma_id < 0:
    print("Failed to load PUMA 560 URDF. Check the file path and mesh paths.")
else:
    print(f"PUMA 560 loaded successfully. Body ID: {puma_id}")

    num_joints = p.getNumJoints(puma_id)
    print(f"Number of joints: {num_joints}")
    for i in range(num_joints):
        info = p.getJointInfo(puma_id, i)
        joint_name = info[1].decode("utf-8")
        joint_type = info[2]
        lower_limit = info[8]
        upper_limit = info[9]
        print(f"  Joint {i}: {joint_name} | type={joint_type} | "
              f"limits=({lower_limit:.2f}, {upper_limit:.2f})")

# --- Keep the window open ---
print("\nClose the window or press Ctrl+C in the terminal to exit.")
p.resetJointState(puma_id, 1, 1.0)  # move joint index 1 to 1.0 radians
while True:
    p.stepSimulation()
    time.sleep(1.0 / 240.0)