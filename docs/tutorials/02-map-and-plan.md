# Lesson 2. Build a map and find a path

The controller from lesson 1 reacts only to what it sees right now. To reach a goal in a
maze, the robot needs a map and a planner.

## An occupancy map

The map is a grid of cells. A ray that passes through a cell is evidence that it is free; a
ray that ends in it is evidence that it is occupied. Take one scan from a known pose:

```python
import numpy as np

import roversim as rs
from roversim import nav

world = rs.make_world("maze", seed=1)
sim = rs.Simulator(rs.make_config({"task.max_steps": 4000}), world)
sim.reset(seed=7)

grid = nav.OccupancyGrid(nav.MapConfig(), center=tuple(sim.pose[:2]))
scan = nav.scan_geometry(sim)
for _ in range(5):
    grid.integrate_scan(sim.pose, sim.lidar, scan)

states = grid.states()
unknown, free, occupied = (int((states == code).sum()) for code in (2, 0, 1))
print("free cells:", free, "occupied:", occupied, "unknown:", unknown)
```

Most of the map is still unknown: from one place, the robot sees only the nearby corridors.

## Global planning

Suppose for now that the whole map is known. The planner keeps the path away from walls, so
the robot, which is not a point, can follow it. Theta\* allows any direction, while plain A\*
moves along the grid in eight directions:

```python
def length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

theta = nav.GridPlanner()
theta.set_map(world)
theta_path = theta.plan(sim.pose[:2], sim.goal)

config = nav.PlannerConfig()
config.algorithm = nav.Algorithm.ASTAR
config.smooth = False
astar = nav.GridPlanner(config)
astar.set_map(world)
astar_path = astar.plan(sim.pose[:2], sim.goal)

print(f"Theta*: {length(theta_path):.2f} m in {len(theta_path) - 1} segments")
print(f"A*:     {length(astar_path):.2f} m in {len(astar_path) - 1} segments")
```

## Everything together

`NavigationAgent` does not know the map or its true pose. In every step it corrects its pose
by matching the scan to the map (SLAM), updates the map, replans if needed, and chooses a
safe velocity with the dynamic window approach (DWA):

```python
agent = rs.NavigationAgent(sim)                # create it after reset()
agent.set_goal(*sim.goal)
while True:
    result = sim.step(*agent.act())
    if result.terminated or result.truncated:
        break

error = np.linalg.norm(np.array(agent.navigator.pose[:2]) - np.array(sim.pose[:2]))
print("goal reached:", result.success, f"in {sim.time:.1f} s")
print(f"SLAM position error: {100 * error:.1f} cm, replans: {agent.navigator.replans}")

picture = rs.render_navigation(agent.navigator, truth_pose=sim.pose)   # uint8 [H, W, 3]
print("picture:", picture.shape)
```

Show `picture` with `matplotlib.pyplot.imshow(picture)`. White is free, black is occupied, gray
is unknown. The blue circle is where the robot thinks it is; the red ring is where it really is.

## Exercises

1. Turn off scan matching: build a config with
   `nav.navigator_config(rs.RobotParams(), sim.control_dt)`, set
   `config.slam.scan_matching = False` and pass it to `NavigationAgent`. How does the map change?
2. Add moving obstacles with `{"obstacles.count": 3}` and count the contacts over ten episodes.
3. Change `config.planner.safety_margin`. At what value do the corridors close?

The algorithms are described in sections 7 and 8 of the
[technical description](../TECHNICAL.md).

Next: [set up a reinforcement learning task](03-reinforcement-learning.md).
