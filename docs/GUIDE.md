# roversim guide: what does what

**English** | [Русский](GUIDE.ru.md)

This document is a map of the project. It answers three questions: where things
are, what happens during one step, and where to go to change a particular behavior.
Formulas and their justification are in [TECHNICAL.md](TECHNICAL.md); the quick
start is in the [README](../README.md).

Contents:

1. [The project from above](#1-the-project-from-above)
2. [Simulation core, file by file](#2-simulation-core-file-by-file)
3. [What happens during one simulator step](#3-what-happens-during-one-simulator-step)
4. [Navigation and SLAM, file by file](#4-navigation-and-slam-file-by-file)
5. [What happens during one navigator cycle](#5-what-happens-during-one-navigator-cycle)
6. [The Python layer](#6-the-python-layer)
7. [Reinforcement learning](#7-reinforcement-learning)
8. [Programs](#8-programs)
9. [Parameters: what to tune](#9-parameters-what-to-tune)
10. [Tests: what checks what](#10-tests-what-checks-what)
11. [Recipes: how to…](#11-recipes-how-to)
12. [Troubleshooting: symptoms and where to look](#12-troubleshooting-symptoms-and-where-to-look)

---

## 1. The project from above

The project consists of five layers. Each layer knows only about the ones before it.

| Layer | Location | Responsibility |
| --- | --- | --- |
| Simulation core | `core/include/roversim/*.hpp`, `core/src/*.cpp` | world, robot physics, sensors, task (goal, reward), environment batch, shared memory, visualization |
| Navigation | `core/include/roversim/nav/`, `core/src/nav/` | occupancy map, SLAM, planners, moving-object tracker, DWA, navigator |
| Bindings | `python/bindings.cpp` | one file: the whole core and navigation as the Python module `roversim._core` |
| Python package | `python/roversim/` | Gymnasium environment, batched environment, navigation agent, convenience constructors |
| Applications | `apps/`, `rl/`, `examples/`, `tests/` | server, benchmarks, PPO training, examples, tests |

The main rule of separation: **the simulation core knows nothing about navigation**,
and **navigation knows nothing about the true state of the world**. The navigator
receives only what a real robot would: the lidar scan and odometry. The true pose
and the true map are used only for the reward, metrics and rendering.

All quantities are in SI units: meters, seconds, radians, and rad/s for the wheels.
The robot's $x$ axis points forward and its $y$ axis points left; angles are measured
counterclockwise.

---

## 2. Simulation core, file by file

### `math.hpp`: geometry

`Vec2`, `Pose2` (x, y, theta), the rotations `rotate` / `rotate_inv`, angle wrapping
with `wrap_angle`, and distances. There is no logic here, only types and operations
on them.

### `rng.hpp`: random numbers

The `Rng` class is an xoshiro256++ generator with its own distributions (uniform and
normal). It is custom because the standard C++ distributions produce different
numbers in different libraries, and the simulator must be reproducible.
`Rng::stream(seed, id)` returns an independent stream for each source of randomness:
start and goal selection, lidar noise, IMU noise, odometry noise, and moving
obstacles. This is why changing the number of lidar rays does not shift the IMU noise.

### `world.hpp`, `world.cpp`: the world

The `World` class is an occupancy grid plus analytic obstacles (`Aabb` rectangles and
`Circle` circles). It is responsible for three things:

| What | Function | Used by |
| --- | --- | --- |
| Building the world | `set_cell`, `fill_box`, `add_box`, `add_circle`, `finalize`; the factories `World::arena`, `World::maze`, `World::cluttered`, `World::from_ascii` | the user |
| Ray casting | `raycast`, `raycast_scan` | the lidar |
| Collisions | `collide_circle` (contacts of the robot's circle: normal and gap), `is_free` | physics, start and goal selection |

The edge of the grid counts as a wall. After changing cells, call `finalize()`: it
builds the distance field that speeds up both ray casting and collisions.

### `robot.hpp`, `robot.cpp`: drive dynamics

`RobotParams` holds the geometry, masses, and motor and friction parameters.
`RobotState` holds the pose and the body and wheel velocities. `DiffDrive::step`
performs one physics step: wheel setpoints → motor torques → tire friction forces →
wall contacts → new velocities and pose. `DiffDrive::twist_to_wheels` converts a
linear and angular velocity pair into wheel setpoints. All of the robot's physics is
in this file.

### `sensors.hpp`, `sensors.cpp`: sensors

| Class | What it models | Settings |
| --- | --- | --- |
| `Lidar2D` | a range scan with noise, dropouts and quantization; also sees moving obstacles | `LidarConfig` |
| `Imu` | a gyroscope and accelerometer averaged over the control period, with white noise and bias drift | `ImuConfig` |
| `WheelOdometry` | encoders (quantization, noise) and dead reckoning with calibration errors | `OdomConfig` |

Sensors do not store the state of the world: the world and the robot's pose are
passed to them every time.

### `navgrid.hpp`, `navgrid.cpp`: true shortest paths

`NavGrid` uses the **true** map to compute traversable cells, the distance field to
the goal (`distance_field`) and the path hint (`lookahead`). Only the "referee" uses
it: for the reward, the hint in the observation, the SPL metric, and the selection of
a reachable start and goal. The navigator does not use it.

### `simulator.hpp`, `simulator.cpp`: the simulator

The `Simulator` class brings everything together and provides a Gym-style interface:

| Method | What it does |
| --- | --- |
| `reset(seed)` | new episode: start, goal, moving obstacles, sensor reset |
| `reset(seed, start, goal)` | the same with a given start and goal |
| `step(command)` | one control step (10 physics steps); returns a `StepResult` |
| `lidar()`, `proprio()`, `state()` | observations: zero-copy views of internal buffers |

This is also where you will find the task settings (`TaskConfig`: goal radius, step
limit, reward weights), the moving obstacles (`ObstacleConfig`, `move_obstacles`) and
the observation layout: the `obs` enumeration contains the indices of the `proprio`
vector, and the `gt` enumeration contains the indices of the true state vector `state`.

### `vec_simulator.hpp`, `vec_simulator.cpp`: environment batch

`VecSimulator` holds many independent simulators and steps them in a thread pool. The
observations of all environments are stored in shared arrays of shape
`[number of environments × size]`. Finished episodes restart automatically. The result
does not depend on the number of threads. It is meant for reinforcement learning.

### `shm.hpp`, `shm.cpp`: shared memory

`ShmServer` creates a POSIX segment and executes the client's commands; `ShmClient`
connects to the segment from another process. The `ShmHeader` structure defines the
segment layout; with it, you can connect to the simulator from any language. The
simulator writes observations directly into the segment, and the client reads them
through a pointer.

### `viz.hpp`, `viz_raster.cpp`, `viz_web.cpp`, `web/viewer.html`: visualization

`viz::Renderer` draws a top-down frame into an RGB array; `viz::to_ansi` turns a frame
into colored text for the terminal; `viz::WebViewer` is a built-in HTTP/WebSocket
server that serves the `web/viewer.html` page and sends frames to it. The page is
embedded in the binary at build time (`cmake/viewer_html.hpp.in`). If you do not call
the visualization, the simulator does not know about it; that is headless mode.

---

## 3. What happens during one simulator step

`Simulator::step(command)` receives wheel angular velocity setpoints and performs:

1. **10 physics steps** of 5 ms each. In each one:
   - `move_obstacles` moves the moving obstacles and bounces them off walls, each
     other and the robot;
   - `World::collide_circle` finds the contacts between the body and the walls;
     contacts with moving obstacles are added;
   - `DiffDrive::step` handles motors, friction, contacts and the new pose;
   - `resolve_penetration` removes micron-scale penetration into the wall;
   - `Imu::accumulate` accumulates the IMU readings.
2. **Sensors** (`sense`): the lidar scan, IMU sample, odometry, direction to the goal
   and path hint are all written to the observation buffers.
3. **Task**: the reward (progress toward the goal minus penalties) and the termination
   flags.

The outcome is a `StepResult`: `reward`, `terminated` (goal or collision), `truncated`
(step limit), `collision` and `success`.

The control period is 50 ms (`physics_dt * substeps`). The sensors are updated once per
control period.

---

## 4. Navigation and SLAM, file by file

Everything is in the `roversim::nav` namespace, in the directories
`core/include/roversim/nav/` and `core/src/nav/`.

| File | Class | Responsibility | What it does NOT do |
| --- | --- | --- | --- |
| `occupancy_grid` | `OccupancyGrid` | the map: "free / occupied / unexplored" cells, scan integration, ray tracing with Bresenham's algorithm, "floor" memory and hit memory | does not know where the robot is: the pose is passed to it |
| `slam` | `GridSlam` | pose estimation: prediction from odometry, refinement by matching the scan to the map, calling the mapping | does not plan |
| `planner` | `GridPlanner` | cost map (obstacle inflation), global A* or Theta* route | does not track moving objects: `Navigator` passes them to it |
| `tracker` | `ObstacleTracker` | finding moving objects by comparing the scan with the map, estimating their velocity | does not control the robot |
| `dwa` | `DwaPlanner` | choosing velocities for the next 1.6 s: arc enumeration, clearance checks, object motion prediction | does not know the global route, only the local goal |
| `navigator` | `Navigator` | ties everything together: calls the parts in the right order, decides when to replan and how to get unstuck | does not compute anything itself |

Each part can be used separately: they do not depend on one another except through
`Navigator`.

---

## 5. What happens during one navigator cycle

`Navigator::update(ranges, odom, odom_v, odom_w)` receives the scan and odometry and
returns wheel setpoints. The sequence is:

1. **Where am I?** `GridSlam::localize` predicts the pose from the odometry increment
   and refines it against the map.
2. **What is moving?** `OccupancyGrid::find_transient_hits` marks the rays whose
   reflection came from the "floor" (a place that the map has seen as free);
   `ObstacleTracker::update` groups them into objects and estimates their velocities.
3. **Update the map.** `GridSlam::integrate` integrates the scan without adding the
   rays of moving objects to the map.
4. **Route.** When it is time (every 2 s, or when the route is blocked or missing),
   `GridPlanner::set_map` and `GridPlanner::plan` are called.
5. **Local goal.** A point on the route 0.7 m ahead of the robot.
6. **Velocities.** If the goal is to the side or behind, turn in place; otherwise,
   `DwaPlanner::compute`. If the robot is stuck, back up.
7. **Wheels.** The linear and angular velocity pair is converted into wheel setpoints.

The state of the navigator is `NavStatus`: `Idle` (no goal), `Driving` (on the way),
`Reached` (arrived), `NoPath` (no route on the current map, waiting), `Recovering`
(getting unstuck).

---

## 6. The Python layer

### `python/bindings.cpp`

The only C++ file that knows about Python. It exposes the classes of the core and
navigation (the `roversim.nav` submodule), and exposes the observation buffers as NumPy
arrays on top of the simulator's memory: zero-copy and write-protected. It releases the
interpreter lock during `reset` and `step`.

### `python/roversim/`

| File | Contents | Responsibility |
| --- | --- | --- |
| `__init__.py` | name exports, registration of the `roversim/Nav-v0` environment | what is visible after `import roversim` |
| `config.py` | `make_config`, `make_world` | one-line configuration: `make_config({"lidar.num_rays": 180})`; a typo in a field name is an error |
| `env.py` | `RoverEnv` | Gymnasium environment: "velocity" or "wheel" actions, dictionary or vector observations, rendering, operation through shared memory |
| `vec_env.py` | `RoverVecEnv` | environment batch for training: observations for all environments at once |
| `navigation.py` | `NavigationAgent`, `make_navigator`, `render_navigation` | a turnkey navigator for the simulator or a shared-memory client; a "map, route, objects" picture |

`RoverEnv` and `NavigationAgent` work the same way with a simulator in the same process
and with `ShmClient`: they need only the observations.

---

## 7. Reinforcement learning

| File | Contents | Responsibility |
| --- | --- | --- |
| `rl/model.py` | `ActorCritic`, `encode_observation`, `to_env_action`, `evaluate_policy`, `save_checkpoint`, `load_checkpoint`, `make_mazes`, `DEFAULT_SIM` | everything shared by training and evaluation: the network, conversion of observations into features and of network actions into commands, policy evaluation |
| `rl/train_ppo.py` | the PPO loop | trajectory collection in `RoverVecEnv`, advantage computation, network updates, evaluation on new mazes, saving the best weights |
| `rl/evaluate.py` | evaluation | metrics of a trained policy on mazes not seen in training; showing the drive in the browser |
| `models/*.pt` | weights | `ppo_rover.pt`: static mazes; `ppo_rover_dynamic.pt`: trained with two moving obstacles |

A single function, `encode_observation`, defines what the network sees. What the network
can do is defined by `to_env_action`. The environment settings for training are in the
`DEFAULT_SIM` dictionary.

---

## 8. Programs

They are built into `build/`.

| Program | Source | What it does | Main options |
| --- | --- | --- | --- |
| `roversim_server` | `apps/server.cpp` | the simulator as a separate process: a shared-memory server or a demo | `--shm`, `--world`, `--rays`, `--obstacles`, `--viz none\|tui\|web`, `--demo`, `--driver pursuit\|nav`, `--spin-us` |
| `roversim_bench` | `apps/bench.cpp` | core speed: a single simulator, an environment batch, shared-memory exchange latency | none |
| `roversim_nav_bench` | `apps/nav_bench.cpp` | navigation quality: success, contacts, SPL, map quality, cycle time | `--episodes`, `--only static\|dynamic\|timing`, `--moving-weight`, `--hit-memory`, `--confirm-travel`, `--startup-time` |
| `roversim_tests` | `tests/test_core.cpp` | tests of the core and navigation | a test name or part of one |

`apps/autopilot.hpp` is a simple driver that follows the true shortest path, used for the
demo and tests; it is not related to the navigation stack.

---

## 9. Parameters: what to tune

All simulator parameters are in `SimConfig`. From Python, any field can be set by its
dotted path: `rs.make_config({"robot.mass": 8.0})`.

### Simulator

| I want to change | Parameter | Default |
| --- | --- | --- |
| Physics accuracy and speed | `physics_dt`, `substeps` | 5 ms, 10 steps → 50 ms control period |
| Robot size | `robot.radius`, `robot.wheel_radius`, `robot.track_width` | 0.20, 0.05, 0.30 m |
| Mass and inertia | `robot.mass`, `robot.inertia_z`, `robot.wheel_inertia` | 10 kg, 0.20 and 0.002 kg·m² |
| Motor power | `robot.motor_gain`, `robot.motor_max_torque`, `robot.max_wheel_speed` | 0.5 N·m·s/rad, 0.6 N·m, 20 rad/s |
| Traction (ice, sand) | `robot.mu_long`, `robot.mu_lat`, `robot.rolling_resistance` | 0.8, 0.9, 0.015 |
| Number of lidar rays and field of view | `lidar.num_rays`, `lidar.fov`, `lidar.range_max` | 360, 2π, 10 m |
| Lidar noise | `lidar.noise_std`, `lidar.noise_std_rel`, `lidar.dropout_prob`, `lidar.resolution` | 1 cm, 0, 0, 1 mm |
| IMU noise | `imu.gyro_noise_density`, `imu.gyro_bias_walk`, `imu.accel_noise_density`, `imu.accel_bias_walk` | see `sensors.hpp` |
| Odometry quality | `odom.ticks_per_rev`, `odom.slip_noise`, `odom.wheel_radius_error`, `odom.track_width_error` | 4096, 0.002, 0.003, 0.005 |
| Success condition and episode length | `task.goal_radius`, `task.max_steps`, `task.terminate_on_collision` | 0.30 m, 600, yes |
| Reward | `task.progress_weight`, `task.step_penalty`, `task.collision_penalty`, `task.success_reward` | 1, 0.01, 5, 10 |
| Path hint in the observation | `task.path_hint`, `task.lookahead` | yes, 0.8 m |
| Moving obstacles | `obstacles.count`, `obstacles.radius`, `obstacles.speed_min`, `obstacles.speed_max` | 0, 0.20 m, 0.2–0.5 m/s |

### Navigator

The settings are in `NavigatorConfig`; `nav::navigator_config(robot, control_dt)` returns
a preset that matches the robot's parameters.

| I want to change | Parameter | Default |
| --- | --- | --- |
| Map size and resolution | `slam.map.size_x`, `slam.map.size_y`, `slam.map.resolution` | 20 × 20 m, 5 cm |
| How quickly the map believes and forgets | `slam.map.log_odds_hit`, `slam.map.log_odds_miss`, `slam.map.hit_memory` | 0.85, 0.40, 200 |
| Protection of walls from grazing rays | `slam.map.surface_clearance` | 1.5 cells |
| Scan matching (on/off, accuracy) | `slam.scan_matching`, `slam.linear_step`, `slam.angular_step`, `slam.refinements` | yes, 2 cm, 0.01 rad, 4 |
| How much SLAM trusts odometry | `slam.prior_linear`, `slam.prior_angular` | 30, 60 |
| Global planner algorithm | `planner.algorithm` | Theta* |
| Route clearance from walls | `planner.safety_margin`, `planner.soft_radius`, `planner.soft_weight` | 6 cm, 0.5 m, 4 |
| Avoiding the paths of moving objects | `planner.moving_weight`, `planner.moving_horizon`, `planner.moving_margin` | 20, 3 s, 0.10 m |
| Treatment of unexplored space | `planner.allow_unknown`, `planner.unknown_penalty` | allowed, 0.5 |
| Driving speed and sharpness | `dwa.max_speed`, `dwa.max_yaw_rate`, `dwa.max_accel`, `dwa.max_yaw_accel` | 0.8 m/s, 2.5 rad/s, 1.5 m/s², 6 rad/s² |
| Caution near obstacles | `dwa.safety_margin`, `dwa.moving_margin`, `dwa.weight_clearance`, `dwa.weight_survival` | 5 cm, 10 cm, 0.25, 1.5 |
| DWA foresight | `dwa.horizon`, `dwa.speed_samples`, `dwa.yaw_samples` | 1.6 s, 9, 21 |
| Tracker sensitivity | `tracker.min_points`, `tracker.gate`, `tracker.alpha`, `tracker.beta`, `tracker.confirm_travel` | 2, 0.5 m, 0.35, 0.075, 0 |
| When to consider an object stationary | `tracker.park_time`, `tracker.park_travel` | 2.5 s, 0.15 m |
| Replanning frequency | `replan_period`, `replan_min_period`, `path_check_distance` | 2 s, 0.25 s, 3 m |
| Goal-reaching accuracy | `goal_tolerance`, `lookahead` | 0.20 m, 0.7 m |
| Getting unstuck | `stuck_time`, `backup_time`, `backup_speed` | 2.5 s, 1 s, 0.12 m/s |
| Pause at startup | `startup_time` | 0 |

---

## 10. Tests: what checks what

`tests/test_core.cpp` contains the C++ tests of the core and navigation (with a minimal
custom framework: the macros `TEST`, `CHECK`, `CHECK_NEAR`). `tests/test_python.py`
contains the pytest tests of the Python interface.

| Group | Example tests | What it guarantees |
| --- | --- | --- |
| Physics | `kinematics_follows_exact_arc`, `acceleration_matches_newton`, `wheels_slip_when_traction_is_low`, `wall_stops_robot_without_penetration` | motion follows the equations; the robot does not pass through walls |
| World | `raycast_matches_brute_force`, `collision_contacts_have_no_ghost_edges` | rays and collisions are accurate |
| Sensors | `lidar_noise_statistics`, `odometry_tracks_truth_and_drifts_with_noise` | noise has the specified statistics |
| Reproducibility | `simulation_is_deterministic`, `vec_simulator_is_independent_of_thread_count`, `shared_memory_matches_in_process_simulation` | identical inputs give bit-identical results |
| Map and SLAM | `occupancy_grid_traces_rays_with_bresenham`, `occupancy_grid_remembers_hits_against_misses`, `slam_corrects_odometry_drift` | the map is built correctly, SLAM corrects drift |
| Planning | `distance_transform_is_exact`, `planners_find_short_safe_paths`, `dwa_respects_dynamics_and_obstacles`, `dwa_keeps_wall_margin_when_touched_by_moving_obstacle` | routes are safe, DWA keeps its margin |
| Moving objects | `tracker_estimates_obstacle_velocity`, `tracker_tells_moving_objects_from_new_static_ones`, `navigator_avoids_moving_obstacles` | objects are found and their velocity is estimated |
| Navigation as a whole | `navigator_reaches_goals_in_unknown_maze`, `navigator_rejects_goal_outside_map` | the robot reaches its goal on an unknown map |

To run a single test, pass its name or part of it:

```bash
./build/roversim_tests dwa
```

---

## 11. Recipes: how to…

**…make your own world.** From Python, use `rs.World.from_ascii([...], cell_size)` (the
`#` character is a wall), or `rs.World(width, height, cell_size)` with `add_box` /
`add_circle`. Add a new C++ factory in `world.cpp` next to `World::maze`.

**…use a different robot.** Change the `robot.*` fields in the configuration. If the
radius changes, the navigator adapts by itself when it is created through
`navigator_config`.

**…get noisier sensors.** Use the `lidar.*`, `imu.*` and `odom.*` fields. The lidar noise
model is the `Lidar2D::scan` function in `sensors.cpp`.

**…add a new sensor.** Add a class to `sensors.hpp` / `sensors.cpp`, its own random number
stream, and a call in `Simulator::sense`; add new observation components to the `obs`
enumeration in `simulator.hpp` (and to `python/bindings.cpp`, submodule `obs`).

**…change the reward.** The weights are the `task.*` fields. The formula is at the end of
the `Simulator::step` function in `simulator.cpp`.

**…use a different global planner.** `planner.algorithm` switches between A* and Theta*.
Add a new algorithm in `GridPlanner::plan` (`planner.cpp`): the cost map and
line-of-sight checks are already there.

**…change the behavior near obstacles.** The DWA objective function and the trajectory
admissibility condition are in the `DwaPlanner::compute` function in `dwa.cpp`.
Higher-level decisions (when to turn in place, when to back up) are in
`Navigator::update` in `navigator.cpp`.

**…train a policy.** Use `rl/train_ppo.py`; for moving obstacles, add the `--obstacles N`
option. To change the network input, edit `encode_observation` and `ActorCritic` in
`rl/model.py`.

**…see what is happening.** In the browser: `roversim_server --demo --viz web` or
`RoverEnv(render_mode="web")`. For the navigator's map: `rs.render_navigation`.

**…connect from another language.** Start `roversim_server`, open the shared-memory
segment and read it according to the `ShmHeader` layout in `shm.hpp`.

**…measure whether things got better.** Run `roversim_nav_bench --episodes 200` before and
after the change. Differences of less than 3–4 episodes out of 200 are noise.

---

## 12. Troubleshooting: symptoms and where to look

| Symptom | Likely cause | Where to look |
| --- | --- | --- |
| The robot does not move, status `NoPath` | there is no route on the current map: the passage is blocked or too narrow for the margin | `planner.safety_margin`, `GridPlanner::set_map`; the `rs.render_navigation` picture |
| `set_goal` raises an error | the goal is outside the map | `slam.map.size_x`, `slam.map.size_y` |
| The map drifts, walls are doubled | scan matching is not working or is turned off | `slam.scan_matching`, `GridSlam::match_score` |
| The robot spins next to a wall | it is stuck and trying to recover | `stuck_time`, section 4 of the `Navigator::update` function |
| The robot avoids passages | the margin is too large | `planner.soft_radius`, `dwa.safety_margin` |
| The robot brushes against obstacles | the margin or the DWA horizon is too small | `dwa.safety_margin`, `dwa.moving_margin`, `dwa.horizon` |
| Moving objects are not noticed | they are outside the explored "floor" or farther than 6 m | `tracker.max_range`, `OccupancyGrid::find_transient_hits` |
| "Ghosts" appear on the map | an object got into the map before the tracker noticed it | `slam.map.hit_memory`, `tracker.park_time` |
| Training does not converge | the reward or the observation | `task.*`, `encode_observation`, the `train_ppo.py` log |
| Two runs give different numbers | reproducibility is broken | the `simulation_is_deterministic` test; the compiler flags in `CMakeLists.txt` |
| The shared-memory client waits too long | the server fell asleep between commands | `--spin-us`, `ShmServer::set_spin_time` |
