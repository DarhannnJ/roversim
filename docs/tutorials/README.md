# Tutorials

Three short lessons for students who know basic Python. Each one takes a robot from
raw sensor data to a working behavior, and every code block runs as written.

1. [Drive the robot and read its sensors](01-drive-and-sense.md): the control loop,
   odometry drift, and a simple wall-avoiding controller.
2. [Build a map and find a path](02-map-and-plan.md): occupancy grids, global planning,
   and full navigation with SLAM.
3. [Set up a reinforcement learning task](03-reinforcement-learning.md): the Gymnasium
   environment, a baseline policy, and batched environments.

## Before you start

Install the package from the repository root (you need a C++20 compiler and CMake):

```bash
pip install ".[gym]"
```

Run the blocks of a lesson in order, for example in a Jupyter notebook: later blocks use
variables from earlier ones. The simulator is deterministic, so with the same seeds you
get the same episode every time.
