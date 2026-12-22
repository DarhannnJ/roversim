# Lesson 1. Drive the robot and read its sensors

You will send commands to the wheels, compare odometry with the truth, and write a
controller that drives around without hitting walls.

## The control loop

```python
import math

import numpy as np

import roversim as rs
from roversim import gt, obs

world = rs.make_world("arena")                 # an empty 8 × 8 m room
config = rs.make_config({"task.max_steps": 2000})
sim = rs.Simulator(config, world)
sim.reset(seed=1)

print("control period:", sim.control_dt, "s")
print("lidar rays:", len(sim.lidar), "nearest obstacle:", round(float(sim.lidar.min()), 2), "m")
```

`step(left, right)` takes the target angular velocities of the two wheels in rad/s and
advances the simulation by one control period. Equal speeds drive straight; different
speeds make the robot turn. For wheel radius $r$ and track width $b$:

$$
v = \frac{r(\omega_R + \omega_L)}{2}, \qquad \omega = \frac{r(\omega_R - \omega_L)}{b}.
$$

It is easier to think in terms of $v$ and $\omega$, so write the inverse:

```python
def wheels(v, w):
    """Wheel speeds (rad/s) for linear speed v (m/s) and angular speed w (rad/s)."""
    left = (v - 0.5 * w * sim.track_width) / sim.wheel_radius
    right = (v + 0.5 * w * sim.track_width) / sim.wheel_radius
    return left, right

for _ in range(20):                            # one second of turning in place
    sim.step(*wheels(0.0, 1.0))
print("measured yaw rate:", round(float(sim.proprio[obs.ODOM_W]), 2), "rad/s")
```

## Odometry drifts

The robot estimates its pose by counting wheel turns. Small errors in the wheel radius and
track width accumulate. Drive in circles and compare the estimate with the truth, which
only the simulator knows:

```python
sim.reset(seed=1)
errors = []
for _ in range(600):                           # 30 seconds
    sim.step(*wheels(0.4, 0.8))                # a circle with a radius of 0.5 m
    dx = sim.proprio[obs.ODOM_X] - sim.state[gt.X]
    dy = sim.proprio[obs.ODOM_Y] - sim.state[gt.Y]
    errors.append(math.hypot(dx, dy))
print(f"odometry error after 30 s: {100 * errors[-1]:.1f} cm")
```

## Avoid walls with the lidar

`sim.lidar_angles` gives the direction of each ray: 0 is straight ahead, positive angles are
to the left. The controller below slows down as the space ahead shrinks and turns toward the
freer side:

```python
angles = sim.lidar_angles

def avoid_walls(scan):
    front = scan[np.abs(angles) < 0.4].min()
    left = scan[(angles > 0.4) & (angles < 1.4)].min()
    right = scan[(angles < -0.4) & (angles > -1.4)].min()
    v = float(np.clip((front - 0.4) / 1.0, 0.0, 0.6))
    turn = 1.0 if left > right else -1.0
    return v, 0.0 if front > 1.2 else 1.5 * turn

sim = rs.Simulator(config, rs.make_world("clutter", seed=4))
sim.reset(seed=2)
contacts, distance = 0, 0.0
previous = np.array(sim.pose[:2])
for _ in range(1200):
    result = sim.step(*wheels(*avoid_walls(sim.lidar)))
    position = np.array(sim.pose[:2])
    distance += float(np.linalg.norm(position - previous))
    previous = position
    contacts += result.collision
    if result.terminated or result.truncated:
        break
print(f"drove {distance:.1f} m, contacts: {contacts}")
```

`sim.lidar` is a view of the simulator's memory that changes on every step. Call
`sim.lidar.copy()` if you want to keep a scan.

## Exercises

1. Plot `errors` over time. Does the drift grow steadily? Try
   `rs.make_config({"odom.wheel_radius_error": 0.0, "odom.track_width_error": 0.0})`.
2. Make the floor slippery with `{"robot.mu_long": 0.05}` and accelerate hard. What happens
   to the odometry, and why?
3. The controller can get stuck turning left and right in a corner. How would you detect and
   fix that?

Next: [build a map and find a path](02-map-and-plan.md).
