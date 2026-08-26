import pybullet as p
import pybullet_data
import time

# Connect to the PyBullet GUI
physics_client = p.connect(p.GUI)

# Let PyBullet find its built-in assets (ground plane, etc.)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# Basic scene setup
p.setGravity(0, 0, -9.8)
plane_id = p.loadURDF("plane.urdf")

# A simple built-in robot (R2D2) just to confirm loading + rendering works
r2d2_id = p.loadURDF("r2d2.urdf", basePosition=[0, 0, 0.5])

print("Connected. Plane ID:", plane_id, "| R2D2 ID:", r2d2_id)
print("Close the window or press Ctrl+C in the terminal to exit.")

# Keep stepping the simulation so the window stays open
while True:
    p.stepSimulation()
    time.sleep(1.0 / 240.0)