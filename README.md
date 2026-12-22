# roversim

**English** | [Русский](README.ru.md)

[![CI](https://github.com/DarhannnJ/roversim/actions/workflows/ci.yml/badge.svg)](https://github.com/DarhannnJ/roversim/actions/workflows/ci.yml)

A lightweight, deterministic simulator of a differential-drive wheeled rover for
developing autonomous navigation and reinforcement learning. The core is written
in C++20, is driven from Python (pybind11) and has no external dependencies.

The project has two parts:

1. **Simulation core**: drive dynamics with friction and inertia, collisions,
   2D lidar, IMU, odometry, moving obstacles, shared-memory communication and
   visualization.
2. **Autonomy**: grid-based SLAM, a global planner (A* / Theta*), a DWA local
   planner that predicts obstacle motion, and policy training with PPO.

The mathematics behind all models and algorithms is in
[docs/TECHNICAL.md](docs/TECHNICAL.md). For a map of the code (which file, class
and parameter does what, what happens during one step, and where to go to change
a behavior), see [docs/GUIDE.md](docs/GUIDE.md).

![The robot crosses an unknown maze with moving obstacles while building a map](docs/img/demo.gif)

*Left: the real world, which the robot cannot see. Right: the map it builds from lidar and
odometry on the way to the goal. Sped up 3×; a successful run, see the benchmarks for averages.*

![Live view in the browser](docs/img/web_viewer.png)

## Results in numbers

Measured on 4 x86-64 cores with the programs in this repository: `roversim_bench`
(core), `roversim_nav_bench` (navigation) and `rl/evaluate.py` (policy). The
simulation is deterministic, so the quality metrics are reproduced to the last
digit on a rerun; only the timings depend on the machine.

| Metric | Value |
| --- | --- |
| Simulation step, 360 lidar rays, 10 physics substeps | 51 µs (19.6k steps/s, 980× real time) |
| Same, 90 rays | 21 µs (46.8k steps/s) |
| Batch of 256 environments, 4 threads | 56.9k steps/s |
| Shared-memory overhead per step (continuous exchange) | 0.5 µs |
| Navigation in an unknown maze (SLAM + Theta* + DWA), 200 episodes | 200/200 goals, no contacts, SPL 0.94 |
| Pose error: SLAM vs. raw odometry | 2.2 cm vs. 18.8 cm |
| Navigation with moving obstacles, 800 episodes across four scenes | 796/800 goals; 89% of episodes contact-free (from 98% in the arena down to 73% in a tight maze) |
| PPO policy over 1000 episodes in unseen mazes | 99.9% goals, 0.0% collisions |
| PPO training to that level | 4M steps, 9 minutes on CPU |
| Tests | 40 in C++ and 22 in Python |

## Installation

```bash
pip install "roversim-nav[gym]"
```

The package is called `roversim-nav` on PyPI and is imported as `roversim`. Prebuilt
packages are available for Linux (x86-64 and ARM64). To get the server, benchmarks and
tests, or to change the code, build from source.

## Building

You need a compiler with C++20 support (GCC ≥ 11 or Clang ≥ 14), CMake ≥ 3.20
and, for the Python module, Python ≥ 3.9 with NumPy and pybind11. The target
platform is Linux (on macOS, shared-memory waits use polling instead of futex).

```bash
pip install numpy pybind11 gymnasium pytest pillow      # torch is needed for PPO training
```

```bash
cmake -S . -B build -G Ninja
```

```bash
cmake --build build
```

```bash
ctest --test-dir build --output-on-failure
```

After the build, `build/` contains `roversim_server`, `roversim_bench`,
`roversim_nav_bench` and `roversim_tests`, and `build/python` contains a package
that is ready to import:

```bash
PYTHONPATH=build/python python examples/01_quickstart.py
```

Alternatively, install the package (built with scikit-build-core):

```bash
pip install .
```

CMake options: `ROVERSIM_BUILD_PYTHON`, `ROVERSIM_BUILD_APPS` and
`ROVERSIM_BUILD_TESTS` (all on), and `ROVERSIM_NATIVE` (`-march=native`, off).

## Quick start

```python
import roversim as rs

world = rs.World.maze(cols=5, rows=5, corridor=1.2, seed=1, loop_prob=0.15)
config = rs.make_config({"lidar.num_rays": 360, "obstacles.count": 2})
sim = rs.Simulator(config, world)

sim.reset(seed=42)                    # random start and goal, determined by the seed
result = sim.step(10.0, 12.0)         # wheel angular velocity setpoints, rad/s
scan = sim.lidar                      # numpy float32 [360], a zero-copy view
imu_odom_goal = sim.proprio           # float32 [15], indices in rs.obs.*
truth = sim.state                     # float64 [12], indices in rs.gt.*
print(result.reward, result.collision, scan.min(), truth[rs.gt.X])
```

`sim.lidar`, `sim.proprio` and `sim.state` are NumPy arrays that look directly
into the simulator's memory: they are not copied, they are write-protected, and
their contents are updated on every `reset()` and `step()`.

### Gymnasium environment

```python
import numpy as np
import roversim as rs

env = rs.RoverEnv("maze", {"lidar.num_rays": 180}, render_mode="rgb_array")
observation, info = env.reset(seed=0)
for _ in range(200):
    action = np.array([0.5, 0.0], dtype=np.float32)   # (linear, angular) velocity as a fraction of the maximum
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        observation, info = env.reset()
frame = env.render()                                   # uint8 [512, 512, 3]
```

The environment is registered as `roversim/Nav-v0` and passes
`gymnasium.utils.env_checker.check_env`. By default, observations are independent
copies; `zero_copy=True` returns views into the simulator's memory.

### Batched environments for training

```python
import torch
import roversim as rs

env = rs.RoverVecEnv(256, world="maze", num_worlds=64, config={"lidar.num_rays": 90})
obs, _ = env.reset(seed=0)
lidar = torch.from_numpy(obs["lidar"])        # [256, 90] tensor on top of the simulator's memory
obs, reward, terminated, truncated, info = env.step(torch.zeros(256, 2).numpy())
```

Environments step in parallel on the core's threads, and finished episodes restart
automatically. The result does not depend on the number of threads. Observation
arrays are write-protected, so `torch.from_numpy` warns once about a read-only
tensor. This is intentional: the memory belongs to the simulator.

### Simulator in a separate process

```bash
./build/roversim_server --shm /roversim --world maze --viz web
```

```python
import roversim as rs

client = rs.ShmClient("/roversim")
client.reset(7)
result = client.step(10.0, 10.0)      # request and response through shared memory
scan = client.lidar                   # NumPy array directly on top of the segment
```

`rs.RoverEnv(shm_name="/roversim")` uses the same connection. The segment layout is
described in [core/include/roversim/shm.hpp](core/include/roversim/shm.hpp); with
it, you can connect to the simulator from any language.

Each side busy-waits for the other for 200 µs before going to sleep, so under
continuous exchange the transport adds 0.5 µs per step. If the client is busy for
longer between steps (running a neural network, for example), the server falls
asleep, and waking it costs about 40 µs. When this matters, increase the busy-wait
time with `roversim_server --spin-us 5000` or `server.spin_time = 5e-3`, at the
cost of a fully occupied CPU core.

## Autonomous navigation and SLAM

```python
import roversim as rs

sim = rs.Simulator(rs.make_config({"task.max_steps": 4000, "obstacles.count": 3}), rs.make_world("maze", 101))
sim.reset(seed=1)

agent = rs.NavigationAgent(sim)       # SLAM + Theta* + DWA; does not use the true pose or map
agent.set_goal(*sim.goal)
while True:
    result = sim.step(*agent.act())
    if result.terminated or result.truncated:
        break

navigator = agent.navigator
print(navigator.pose, sim.pose)                       # SLAM estimate and true pose
picture = rs.render_navigation(navigator, truth_pose=sim.pose)   # map, route, objects
```

![The true world and the map built by the robot](docs/img/slam_navigation.png)

*Left: the true world. Right: the map the robot built from lidar and odometry.
Gray is unexplored, the blue circle is the estimated pose, the red ring is the true
pose, and the purple circle with an arrow is a tracked moving obstacle and its
velocity.*

The navigator needs only the lidar scan and odometry, so it works the same way
in-process and through shared memory (`examples/02_shm_client.py`). Its parts are
also available separately: `rs.nav.OccupancyGrid`, `rs.nav.GridSlam`,
`rs.nav.GridPlanner` and `rs.nav.DwaPlanner`.

| Scenario (200 episodes, map not known in advance) | Goal reached | Contact-free | SPL |
| --- | --- | --- | --- |
| Maze, 1.2 m corridors | 200/200 | 200/200 | 0.94 |
| Same, A* with path smoothing instead of Theta* | 200/200 | 200/200 | 0.95 |
| Same, without scan matching (map from odometry) | 155/200 | 155/200 | 0.74 |
| Arena with obstacles + 5 moving | 200/200 | 196/200 | — |
| Maze, 1.8 m corridors + 4 moving | 200/200 | 190/200 | — |
| Maze, 1.2 m corridors + 2 moving | 199/200 | 179/200 | — |
| Maze, 1.2 m corridors + 4 moving | 197/200 | 146/200 | — |

In a 1.2 m corridor, the robot and an obstacle (both 0.4 m in diameter) have
0.2 m of clearance to share, and obstacles do not give way, so they cannot always
pass each other. The global route avoids the predicted paths of
obstacles when there is another way around. In all 150 recorded contacts, the robot
was standing still or backing away and was hit by an obstacle that it saw and was
tracking. The robot
never touched a wall.

To reproduce the table, run the command below (it uses all cores by default; without the flag,
it runs the first 50 episodes of each scenario):

```bash
./build/roversim_nav_bench --episodes 200
```

The same program compares variants of the stack (`--moving-weight`, `--hit-memory`,
`--confirm-travel`, `--startup-time`); the results and conclusions are in section 10.2 of the technical
description.

## Reinforcement learning

```bash
PYTHONPATH=build/python python rl/train_ppo.py --total-steps 4000000 --save models/ppo_rover.pt
```

```bash
PYTHONPATH=build/python python rl/evaluate.py models/ppo_rover.pt --episodes 1000
```

```bash
PYTHONPATH=build/python python rl/evaluate.py models/ppo_rover.pt --web
```

The agent observes a lidar scan (90 rays), velocities from odometry, the direction
to the goal, and the direction in which the shortest path leads to the goal. It
controls linear and angular velocity. Training runs on 256 parallel environments in
64 random mazes; evaluation uses mazes that were not seen in training.

| Model | Evaluation conditions (1000 episodes, unseen mazes) | Goal | Collision | Timeout |
| --- | --- | --- | --- | --- |
| `models/ppo_rover.pt` | static mazes | 99.9% | 0.0% | 0.1% |
| `models/ppo_rover.pt` | + 2 moving obstacles (not present in training) | 71.6% | 28.3% | 0.1% |
| `models/ppo_rover_dynamic.pt` | + 2 moving obstacles (trained with them) | 78.9% | 19.6% | 1.5% |
| `models/ppo_rover_dynamic.pt` | static mazes | 97.7% | 0.0% | 2.3% |

The first model solves the original task: random mazes without collisions. The
second shows the limit of the chosen architecture: a memoryless policy sees a single
scan and cannot estimate an object's velocity, so training with moving obstacles
only reduces the collision rate from 28% to 20% (analyzed in section 9.3 of the
technical description).

Both models are in `models/`. The task formulation, network architecture and
hyperparameters are detailed in section 9 of the technical description.

## Visualization

By default, the simulator runs headless. For debugging, there are three ways to see
what is happening:

* **Browser.** `rs.WebViewer(8765)` with `viewer.publish(sim)` after each step,
  `RoverEnv(render_mode="web")`, or `roversim_server --viz web`. The server is built
  into the core (HTTP + WebSocket, no dependencies) and listens only on
  `127.0.0.1`. Use W/A/S/D or the arrow keys for manual control.
* **Terminal.** `roversim_server --viz tui` or `RoverEnv(render_mode="ansi")`:
  a frame made of colored half-blocks that works over SSH.
* **Frame to array.** `rs.Renderer(w, h).render(sim)` or
  `RoverEnv(render_mode="rgb_array")`, for recording video and saving images.

A demo without a client, in which the robot drives itself to random goals in real time:

```bash
./build/roversim_server --demo --driver nav --obstacles 3 --viz web
```

`--driver nav` is the full autonomous loop based on lidar and odometry;
`--driver pursuit` (the default) follows the true shortest path.

## Tutorials

Three lessons for students, from the first drive to a reinforcement learning task, are in
[docs/tutorials](docs/tutorials/README.md). Their code is run by the tests.

## Examples

| File | What it shows |
| --- | --- |
| `examples/01_quickstart.py` | Gymnasium environment, reading the lidar, a simple reactive controller |
| `examples/02_shm_client.py` | launching `roversim_server` and controlling it through shared memory |
| `examples/03_vec_rollout.py` | a batch of hundreds of environments, zero-copy PyTorch tensors, throughput |
| `examples/04_slam_navigation.py` | SLAM and navigation in an unknown maze with moving obstacles |
| `rl/train_ppo.py`, `rl/evaluate.py` | training and evaluating the PPO policy |

## Project layout

```
core/include/roversim/        core headers
    math.hpp  rng.hpp         vectors, poses; deterministic RNG
    world.hpp                 occupancy grid, obstacles, ray casting, collisions
    navgrid.hpp               traversability and shortest paths on the true map (reward, SPL)
    robot.hpp                 differential-drive dynamics
    sensors.hpp               lidar, IMU, odometry
    simulator.hpp             simulator: reset / step / observations, moving obstacles
    vec_simulator.hpp         batch of environments in a thread pool
    shm.hpp                   shared-memory server and client
    viz.hpp                   rasterizer, terminal, web viewer
    nav/occupancy_grid.hpp    occupancy map: log-odds, Bresenham's algorithm
    nav/slam.hpp              scan matching and grid-based SLAM
    nav/planner.hpp           cost map, A*, Theta*
    nav/tracker.hpp           moving-object tracking
    nav/dwa.hpp               DWA local planner
    nav/navigator.hpp         the complete navigation loop
core/src/                     implementation
python/bindings.cpp           pybind11 bindings (module roversim._core)
python/roversim/              Python package: RoverEnv, RoverVecEnv, NavigationAgent
apps/                         roversim_server, roversim_bench, roversim_nav_bench
rl/                           model, PPO training, evaluation
examples/                     examples
tests/                        tests for the core (C++) and the Python interface
web/viewer.html               web viewer page (embedded in the binary)
docs/TECHNICAL.md             technical description and mathematics
docs/GUIDE.md                 code guide: what is responsible for what
docs/tutorials/               lessons for students
models/                       trained policies
```

## Configuration

All parameters live in `SimConfig`, and any field can be set by its dotted path:
`rs.make_config({"robot.mass": 8.0, "lidar.noise_std": 0.02})`. A typo in a field
name is an error, not a silently ignored setting.

| Section | What it sets |
| --- | --- |
| `physics_dt`, `substeps` | physics step (5 ms) and number of substeps per `step()` (10) → 50 ms control period |
| `robot.*` | radius, mass, moments of inertia, drive stiffness and torque limit, friction coefficients |
| `lidar.*` | number of rays, field of view, range, noise, dropouts, quantization, mounting position |
| `imu.*` | spectral densities of the noise and bias random walk for the gyroscope and accelerometer |
| `odom.*` | encoder resolution, noise, wheel-radius and track-width calibration errors |
| `task.*` | goal radius, step limit, termination on collision, reward weights, path hint |
| `obstacles.*` | number, radius and speed range of moving obstacles |

## Determinism

With the same configuration, world, seed and actions, the trajectory and sensor
readings match bit for bit: in a single process, through shared memory, and in a
batch of environments with any number of threads (all of this is covered by tests).
This is achieved with a fixed time step, a custom RNG with a separate stream for
each noise source, no fusing of operations into FMA (`-ffp-contract=off`), no
`-ffast-math`, and no clock access. Across platforms, results may differ in the last
digit because of the `sin`, `cos` and `log` implementations in libm.

## Limitations

* The robot is a circle with its center of mass at the midpoint of the drive axle;
  the world is flat.
* Walls are frictionless; the weight distribution across the wheels is constant.
* SLAM has no loop closure: on long routes through new territory, the error grows
  slowly (in explored areas, the pose is anchored to the map). The map has a fixed
  size, by default 20 × 20 m centered on the starting point; `set_goal` rejects
  goals outside it.
* The moving-object tracker is designed for compact objects (up to 1 m) in already
  explored free space. For the first second after startup, it cannot tell an
  oncoming object from a wall.
* Moving obstacles do not give way; in a tight maze with four obstacles, 73% of
  episodes are completely contact-free.
* The PPO policy is reactive (memoryless) and relies on the path hint; without it
  (`task.path_hint = false`), the maze task requires memory.
* Shared memory: one controlling client per segment; Linux and macOS.

## License

[MIT](LICENSE)
