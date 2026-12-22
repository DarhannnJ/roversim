# roversim: technical description and mathematical foundations

**English** | [Русский](TECHNICAL.ru.md)

This document describes the simulator's models and algorithms as they are implemented
in the code and presents the experimental results. It is intended to serve as the basis
for a project report: each formula comes with a reference to the file that implements it,
and each numerical claim with the test or script that produced it.

Contents:

1. [Purpose and structure of the system](#1-purpose-and-structure-of-the-system)
2. [Notation and parameters](#2-notation-and-parameters)
3. [Robot motion model](#3-robot-motion-model)
4. [Sensor models](#4-sensor-models)
5. [Navigation task and reward](#5-navigation-task-and-reward)
6. [System layer: buffers, IPC, bindings](#6-system-layer-buffers-ipc-bindings)
7. [SLAM: occupancy map and localization](#7-slam-occupancy-map-and-localization)
8. [Motion planning](#8-motion-planning)
9. [Reinforcement learning](#9-reinforcement-learning)
10. [Experimental evaluation](#10-experimental-evaluation)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [References](#12-references)

---

## 1. Purpose and structure of the system

roversim is a software testbed for developing and evaluating autonomous navigation
algorithms for a differential-drive wheeled robot. It serves three purposes:

* to simulate the robot's motion and sensor readings reproducibly and three orders of
  magnitude faster than real time, for large-scale reinforcement learning;
* to act as the "hardware" for a classical navigation stack (SLAM, global and local
  planners) that has access only to sensor readings;
* to provide quantitative navigation metrics: the share of goals reached, the number of
  collisions, SPL, and the localization error.

Data flow:

```
            wheel setpoints (left, right), rad/s
   ┌──────────────────────────────────────────────────────────┐
   │                                                          ▼
┌──┴───────────────┐    ┌─────────────────────────────────────────────────┐
│  control         │    │ Simulator                                       │
│                  │    │   World ── occupancy grid, obstacles            │
│  NavigationAgent │    │   DiffDrive ── drive dynamics, contacts         │
│  (SLAM, Theta*,  │    │   moving obstacles                              │
│   DWA)           │    │   Lidar2D, Imu, WheelOdometry ── noisy sensors  │
│  or a PPO        │    │   task: goal, reward, termination               │
│  policy          │    └───────────────┬─────────────────────────────────┘
└──▲───────────────┘                    │ observation buffers (zero-copy):
   │                                    │   lidar  f32[num_rays]
   │   in-process (pybind11) or         │   proprio f32[15]  IMU, odometry, goal
   │   through shared memory            │   state  f64[12]   true state
   └────────────────────────────────────┘
```

The core is a C++20 static library with no external dependencies (`core/`). Built on top
of it are the Python module (`python/bindings.cpp`, pybind11), the executables
`roversim_server`, `roversim_bench` and `roversim_nav_bench` (`apps/`), and the tests
(`tests/`).

**Choice of language.** C++20 and Rust were considered for the core; both produce
equivalent machine code and predictable execution times. C++20 was chosen for two
reasons. First, the project's central mechanisms, namely observation buffers that the
simulator writes and external code reads without copying, and memory shared between
processes, are inherently outside Rust's borrowing model and would require `unsafe` in
the most heavily used places; in C++ they are expressed directly. Second, the robotics
ecosystem (ROS 2, Eigen, MuJoCo, pybind11) is oriented toward C++. Rust's advantage,
strict floating-point semantics by default, is achieved in C++ with a compiler flag
(section 6.5).

---

## 2. Notation and parameters

**Coordinate frames.** The world frame $W$ is right-handed with the $z$ axis pointing up.
The robot's body frame $B$ has its origin at the midpoint of the drive axle, its $x$ axis
pointing forward and its $y$ axis pointing left. The sensor frame $S$ is given by its
mounting pose relative to $B$. The robot's pose is $(x, y, \theta)$; the angle $\theta$ is
measured counterclockwise from the $x_W$ axis.

**State.** The body velocity is expressed in the body frame: longitudinal $v_x$, lateral
$v_y$, angular $\omega$. The wheels have angular velocities $\omega_L$,
$\omega_R$ and accumulated angles $\varphi_L$, $\varphi_R$.

| Symbol | Meaning | Default value | Configuration field |
| --- | --- | --- | --- |
| $R$ | body radius (collision circle) | 0.20 m | `robot.radius` |
| $r$ | wheel radius | 0.05 m | `robot.wheel_radius` |
| $b$ | track width | 0.30 m | `robot.track_width` |
| $m$ | mass | 10 kg | `robot.mass` |
| $I_z$ | moment of inertia of the body | 0.20 kg·m² | `robot.inertia_z` |
| $I_w$ | moment of inertia of a wheel including the reflected rotor inertia | 2·10⁻³ kg·m² | `robot.wheel_inertia` |
| $K$ | velocity drive stiffness | 0.5 N·m·s/rad | `robot.motor_gain` |
| $\tau_{\max}$ | wheel torque limit | 0.6 N·m | `robot.motor_max_torque` |
| $\omega_{\max}$ | wheel velocity setpoint limit | 20 rad/s | `robot.max_wheel_speed` |
| $\mu_\parallel$, $\mu_\perp$ | longitudinal and lateral tire friction | 0.8, 0.9 | `robot.mu_long`, `robot.mu_lat` |
| $C_{rr}$ | rolling resistance coefficient | 0.015 | `robot.rolling_resistance` |
| $c_v$, $c_\omega$ | viscous drag | 0.4 N·s/m, 0.02 N·m·s/rad | `robot.linear_drag`, `robot.angular_drag` |
| $\Delta t$ | physics step | 5 ms | `physics_dt` |
| $T$ | control and sensor sampling period | 50 ms (10 physics steps) | `physics_dt * substeps` |

This gives the maximum velocities when rolling without slip:
$v_{\max} = r\,\omega_{\max} = 1.0$ m/s, $\;\Omega_{\max} = 2 v_{\max} / b = 6.67$ rad/s.

---

## 3. Robot motion model

Implementation: `core/src/robot.cpp` (dynamics and solver), `core/src/world.cpp`
(collision detection), `core/src/simulator.cpp` (time stepping).

### 3.1. Differential-drive kinematics

When rolling without slip, the velocities of the wheel contact points equal the
circumferential velocities of the rims: $v_x \mp \omega b/2 = r\,\omega_{L,R}$. This gives
the forward and inverse kinematics:

$$
v_x = \frac{r(\omega_R + \omega_L)}{2}, \qquad
\omega = \frac{r(\omega_R - \omega_L)}{b};
\qquad\qquad
\omega_L = \frac{v_x - \omega b/2}{r}, \qquad
\omega_R = \frac{v_x + \omega b/2}{r}.
$$

The robot moves along an arc around the instantaneous center of rotation, which lies on
the wheel axis at a distance

$$
\rho = \frac{v_x}{\omega} = \frac{b}{2}\cdot\frac{\omega_R + \omega_L}{\omega_R - \omega_L}
$$

from the midpoint of the axle. The pose obeys the equations

$$
\dot x = v_x\cos\theta - v_y\sin\theta,\qquad
\dot y = v_x\sin\theta + v_y\cos\theta,\qquad
\dot\theta = \omega,
$$

and the nonholonomic constraint "the wheel does not slide sideways" is written as
$v_y = 0$, that is, $-\dot x\sin\theta + \dot y\cos\theta = 0$.

**Saturation.** The inverse kinematics function `DiffDrive::twist_to_wheels` limits the
setpoints to $\omega_{\max}$ by multiplying both by a common factor: the ratio
$\omega_R/\omega_L$, and with it the arc radius $\rho$, is preserved.

**Exact pose integration.** If the body-frame velocities $(v_x, v_y, \omega)$ are constant
over a step $\Delta t$, the motion is a planar screw motion (the exponential map of the
group $SE(2)$). With $\phi = \omega\Delta t$

$$
\begin{pmatrix}\Delta x_B\\ \Delta y_B\end{pmatrix}
= \Delta t
\begin{pmatrix}
\dfrac{\sin\phi}{\phi} & -\dfrac{1-\cos\phi}{\phi}\\[2mm]
\dfrac{1-\cos\phi}{\phi} & \dfrac{\sin\phi}{\phi}
\end{pmatrix}
\begin{pmatrix}v_x\\ v_y\end{pmatrix},
\qquad
\begin{pmatrix}x\\ y\end{pmatrix} \leftarrow
\begin{pmatrix}x\\ y\end{pmatrix} + \mathbf R(\theta)\begin{pmatrix}\Delta x_B\\ \Delta y_B\end{pmatrix},
\qquad \theta \leftarrow \theta + \phi.
$$

For $|\phi| < 10^{-4}$, the series $\sin\phi/\phi \approx 1 - \phi^2/6$ and
$(1-\cos\phi)/\phi \approx \phi/2 - \phi^3/24$ are used. The robot follows the arc rather
than the chord, so at constant wheel velocities the trajectory matches the analytic one
up to rounding (test `kinematics_follows_exact_arc`: a discrepancy of less than
$10^{-9}$ m over 3 s of motion).

### 3.2. Dynamics

The body and wheels are coupled not kinematically but through friction forces at the
contact patches. This makes it possible to model wheel spin, skidding and pushing against
an obstacle with the same equations.

The body equations in the (rotating) body frame are:

$$
\begin{aligned}
m(\dot v_x - \omega v_y) &= F_L + F_R - C_{rr}\,m g\,\operatorname{sign}(v_x) - c_v v_x + \textstyle\sum_k \lambda_k n_{k,x},\\
m(\dot v_y + \omega v_x) &= F_\perp - c_v v_y + \textstyle\sum_k \lambda_k n_{k,y},\\
I_z\,\dot\omega &= \tfrac{b}{2}(F_R - F_L) - c_\omega\,\omega,
\end{aligned}
$$

where $F_{L,R}$ are the longitudinal tire traction forces, $F_\perp$ is the total lateral
friction force of the axle, and $\lambda_k \ge 0$ are the normal reactions of walls with
normals $\mathbf n_k$ (the body is a circle centered at the origin of $B$, so the
reactions produce no torque).

The rotation equation of wheel $i \in \{L, R\}$ and the drive law are:

$$
I_w\,\dot\omega_i = \tau_i - r F_i,\qquad
\tau_i = \operatorname{clamp}\bigl(K(\omega_i^{*} - \omega_i),\ -\tau_{\max},\ \tau_{\max}\bigr),
$$

where $\omega_i^{*}$ is the setpoint (the control input). This is a velocity servo with a
torque limit; when $K = \tau_{\text{stall}}/\omega_{\text{noload}}$, it coincides with the
linear torque-speed curve of a current-limited brushed DC motor.

Tire friction follows Coulomb's law. The wheel slip is
$s_i = r\omega_i - v_i^{c}$, where $v_L^{c} = v_x - \omega b/2$ and
$v_R^{c} = v_x + \omega b/2$ are the body velocities at the contact points:

$$
|F_i| \le \mu_\parallel N_i,\quad N_i = \tfrac{1}{2} m g;\qquad
s_i = 0 \ \text{if}\ |F_i| < \mu_\parallel N_i,\qquad
F_i = \mu_\parallel N_i \operatorname{sign}(s_i)\ \text{otherwise}.
$$

The lateral direction is analogous: $|F_\perp| \le \mu_\perp m g$, with $v_y = 0$ until the
limit is reached.

**Consequence: the no-slip model.** While both tires grip, substituting
$F_i = (\tau_i - I_w\dot\omega_i)/r$ gives

$$
\Bigl(m + \frac{2 I_w}{r^2}\Bigr)\dot v_x = \frac{\tau_L + \tau_R}{r} - C_{rr} m g - c_v v_x,
\qquad
\Bigl(I_z + \frac{I_w b^2}{2 r^2}\Bigr)\dot\omega = \frac{b(\tau_R - \tau_L)}{2r} - c_\omega\omega .
$$

With the default parameters, the acceleration from standstill with saturated drives is
$(2\tau_{\max}/r - C_{rr} m g)/(m + 2I_w/r^2) = (24 - 1.47)/11.6 = 1.94$ m/s².
The simulation reproduces this value (test `acceleration_matches_newton`). The required
traction of $12$ N per wheel is below the grip limit $\mu_\parallel N = 39$ N, so the robot
does not spin its wheels on an ordinary surface; with $\mu_\parallel = 0.05$ ("ice"), the
body accelerates at $(\mu_\parallel - C_{rr})g$ while the wheels spin up to the setpoint
(test `wheels_slip_when_traction_is_low`).

### 3.3. Discretization: stepping at the level of velocities and impulses

The system is stiff: the drive time constant $I_w/K = 4$ ms is comparable to the physics
step, and Coulomb's law is discontinuous. Explicit schemes are unstable here, and
regularizing the friction introduces spurious "creeping" slip. The Stewart–Trinkle scheme
[1, 2] is therefore used: the unknowns are the velocities at the end of the step and the
impulses of the forces over the step, and friction and contacts are written as inequality
constraints. One `DiffDrive::step` consists of three parts.

**1. Predictor (explicit forces).**

$$
v_x \leftarrow v_x + \Delta t\,\omega v_y,\qquad
v_y \leftarrow v_y - \Delta t\,\omega v_x
$$

are the Coriolis terms of the rotating frame; then come the rolling resistance
$v_x \leftarrow \operatorname{sign}(v_x)\max(0, |v_x| - C_{rr} g\,\Delta t)$
(it brakes but does not change the sign of the velocity) and viscous drag in implicit form
$v \leftarrow v/(1 + \Delta t\,c_v/m)$, $\omega \leftarrow \omega/(1 + \Delta t\,c_\omega/I_z)$.

**2. Constraints.** Let $J_i$ be the traction impulse of tire $i$ over the step (applied to
the body; the opposite impulse is applied to the rim). The wheel rotation is integrated
with the implicit Euler method:

$$
I_w(\omega_i^{+} - \omega_i) = \Delta t\,\operatorname{clamp}\bigl(K(\omega_i^{*} - \omega_i^{+}),\ \pm\tau_{\max}\bigr) - r J_i .
$$

The right-hand side is monotonic in $\omega_i^{+}$, so the solution is unique and has a
closed form. First, the linear regime:

$$
\omega_i^{\text{lin}}(J_i) = \frac{I_w\omega_i + \Delta t K\,\omega_i^{*} - r J_i}{I_w + \Delta t K},
$$

and if the corresponding torque $K(\omega_i^{*} - \omega_i^{\text{lin}})$ goes beyond
$\pm\tau_{\max}$, then $\omega_i^{+} = \omega_i + (\pm\Delta t\,\tau_{\max} - rJ_i)/I_w$.
The function $\omega_i^{+}(J_i)$ is continuous, piecewise linear and strictly decreasing;
its breakpoints are at

$$
J_i^{\pm} = \frac{1}{r}\Bigl[\pm\,\Delta t\,\tau_{\max}\,\frac{I_w + \Delta t K}{\Delta t K} - I_w(\omega_i^{*} - \omega_i)\Bigr].
$$

The impulse $J_i$ changes the body velocity at the contact point by $a\,J_i$, where
$a = 1/m + (b/2)^2/I_z$ is the compliance of the body. Coulomb's law for a contact patch
amounts to finding $J_i \in [-J_{\max}, J_{\max}]$, $J_{\max} = \mu_\parallel N_i \Delta t$,
that zeroes the slip at the end of the step

$$
s_i(J_i) = r\,\omega_i^{+}(J_i) - \bigl(u_i + a\,(J_i - J_i^{0})\bigr),
$$

where $u_i$ is the current body velocity at the contact point and $J_i^{0}$ is the impulse
already applied. The function $s_i$ is strictly decreasing and piecewise linear, so its
root (or the interval endpoint, if the interval contains no root) is found **exactly**,
without iterations or regularization parameters (`Wheel::solve`).

The other constraints are standard projections:

$$
J_\perp \leftarrow \operatorname{clamp}\bigl(J_\perp - m v_y,\ \pm\mu_\perp m g\,\Delta t\bigr),
\qquad
\lambda_k \leftarrow \max\Bigl(0,\ \lambda_k + m\bigl(-\tfrac{g_k}{\Delta t} - \mathbf n_k\!\cdot\!\mathbf v\bigr)\Bigr).
$$

The second expression is a "speculative" contact: with a gap $g_k \ge 0$, the robot may
approach the wall no faster than $g_k/\Delta t$, so the gap will not become negative by the
end of the step.

The constraints are processed in turn (the projected Gauss–Seidel method) until the largest
velocity change in a sweep falls below $10^{-13}$ m/s (at most 32 sweeps). The two wheel
constraints interact only through the body, and the contraction factor per sweep is
$\bigl(a_{LR}/d\bigr)^2$, where
$a_{LR} = 1/m - (b/2)^2/I_z$, $d = r^2/(I_w + \Delta t K) + a$. With the default parameters
this is $(0.0125/0.768)^2 \approx 2.6\cdot10^{-4}$: in free motion the solver converges in
4–5 sweeps (≈ 0.28 µs per physics step).

Properties of the scheme that are covered by tests:

* in the grip regime the constraints hold exactly: the path computed from the wheel angles
  matches the path of the contact points to within $10^{-9}$ m;
* the scheme is stable for any $\Delta t$ and needs no smoothing parameters;
* when traction is insufficient, the impulse hits its bound and the wheel spins; when the
  robot is pressed against a wall, the wheels stop and the wall reaction equals the full
  traction $2\tau_{\max}/r = 24$ N (test `wall_stops_robot_without_penetration`).

**3. Pose integration** using the formulas in section 3.1 with the computed velocities (the
semi-implicit Euler scheme: the new velocities are used to update the pose).

**Position correction.** The non-penetration condition is linear in velocity, while the
pose is integrated along an arc, so when moving with a turn right next to a wall, the body
can enter it by an amount of the order of $v\,\omega\,\Delta t^2/2$ (at
$v = 0.5$ m/s and $\omega = 2.3$ rad/s this is $1.4\cdot10^{-5}$ m; the measured value
matched the estimate). After the step, if there were walls nearby, the position is
projected onto the admissible set (`Simulator::resolve_penetration`); the test
`robot_stays_inside_free_space_under_random_driving` confirms that penetration does not
exceed $10^{-9}$ m.

### 3.4. Collision detection

The world is a uniform occupancy grid plus analytic obstacles (rectangles, circles); the
edge of the grid counts as a wall. The `World::collide_circle` query returns the contacts
of the robot's circle: the unit normal and the gap.

For an occupied cell, the Voronoi region containing the center of the circle is determined:
a face (the closest point is on a cell edge) or a vertex. A wall made of several cells must
behave as a single body, so contacts with hidden features are discarded: with a face that
has an occupied neighboring cell behind it, and with a vertex for which at least one of the
two face-adjacent cells is occupied. Without this rule, a circle sliding along a flat wall
would receive false bumps at the cell boundaries (test
`collision_contacts_have_no_ghost_edges`: exactly one contact along the wall, with a
strictly perpendicular normal).

The broad phase uses the distance field (section 4.1): if the nearest occupied cell is
certain to be farther than $R$ plus a margin, the neighbor search is skipped.

### 3.5. Moving obstacles

Moving obstacles (`Simulator::move_obstacles`) are circles with constant speed. At each
physics step, an obstacle is shifted by $\mathbf u\,\Delta t$; if the new position
intersects a wall, the velocity is mirrored about the total contact normal,
$\mathbf u \leftarrow \mathbf u - 2(\mathbf u\cdot\mathbf n)\mathbf n$,
and rotated by a small random angle (so that trajectories do not close into short cycles).
Obstacles bounce off each other in the same way.

The interaction with the robot is asymmetric. The scheme is split: the obstacles move
first, then the robot. To the robot, an obstacle is an ordinary contact with a gap computed
after the obstacle has moved; the robot cannot drive into an obstacle, but it is not
obliged to back away either. An obstacle that runs into the robot bounces off and stays in
place: it does not push the robot (otherwise it could press the robot into a wall). Any
such contact is recorded as a collision.

Moving obstacles are not in the static map of the world: the robot sees them only with the
lidar.

---

## 4. Sensor models

Implementation: `core/src/sensors.cpp`; ray casting is in `core/src/world.cpp`.

### 4.1. Lidar

**Geometry.** A scan consists of $N$ rays with angles
$\alpha_i = \alpha_{\min} + i\,\Delta\alpha$ in the sensor frame,
$\alpha_{\min} = -\mathrm{fov}/2$. For a full revolution, $\Delta\alpha = 2\pi/N$;
for a partial one, $\Delta\alpha = \mathrm{fov}/(N-1)$, so the outermost rays run along the
sector boundaries. The ray directions in the robot frame are computed once; in each scan
they are rotated by the heading (four multiplications per ray instead of two trigonometric
calls).

**Grid traversal.** The Amanatides–Woo algorithm [3] is used: the ray
$\mathbf p(t) = \mathbf o + t\,\mathbf d$, in cell units, moves from cell to cell, each
time choosing the nearest crossing with a vertical or horizontal boundary:

$$
t_x^{\text{next}} = \frac{(i_x + [d_x > 0]) - o_x}{d_x},\qquad
t_x^{\text{next}} \mathrel{+}= \frac{1}{|d_x|}\ \text{after a step in } x
$$

(and similarly for $y$). The range to the obstacle is obtained from the crossing point with
the cell boundary, without discretization error.

**Acceleration with a distance field.** For each free cell, the Chebyshev distance $k$ to
the nearest occupied cell is computed in advance (a two-pass transform, exact for this
metric; the edge of the grid counts as occupied).

*Claim.* From any point of a cell with distance $k$, a ray can travel a Euclidean distance
of $k - 1$ cells without entering an occupied cell.

*Proof.* Over a Euclidean displacement $s$, each coordinate of the point changes by at most
$s$, so the cell index along each axis changes by at most $\lceil s\rceil$. For
$s = k - 1$, the point stays in a cell at a Chebyshev distance of at most $k-1 < k$ from the
original one, and all such cells are free by the definition of $k$. ∎

Therefore, when $k \ge 2$, the ray "jumps" $(k-1) - 10^{-6}$ cells (the margin guards
against rounding errors) and recomputes the traversal parameters; near walls the algorithm
returns to exact steps. The measured speedup over plain traversal is 1.5× in a maze with
1.2 m corridors and 3.4× in an empty arena (78 ns per ray in the maze). Agreement with a
brute-force check of all cells and primitives was verified on 6400 random rays (test
`raycast_matches_brute_force`, discrepancy below $10^{-9}$ m).

**Analytic and moving obstacles.** Rectangles are tested with the slab method and circles by
solving the quadratic equation
$t = \mathbf m\cdot\mathbf d - \sqrt{(\mathbf m\cdot\mathbf d)^2 - (|\mathbf m|^2 - R_o^2)}$,
$\mathbf m = \mathbf c - \mathbf o$. A moving circle of radius $R_o$ at a distance
$d$ covers a sector of the scan with half-width $\arcsin(R_o/d)$; only the rays in that
sector are tested.

**Measurement model.** For a ray with true range $\rho < \rho_{\max}$:

$$
z = \operatorname{clamp}\Bigl(Q\bigl(\rho + (\sigma_0 + \sigma_1\rho)\,\varepsilon\bigr),\ \rho_{\min},\ \rho_{\max}\Bigr),
\qquad \varepsilon \sim \mathcal N(0, 1),
$$

where $Q$ is quantization with step `lidar.resolution`. With probability
`lidar.dropout_prob` the reflection is lost, and then, as when there is no obstacle within
range, $z = \rho_{\max}$. By default,
$\sigma_0 = 1$ cm, $\sigma_1 = 0$, and the quantization step is 1 mm. The test
`lidar_noise_statistics` checks for zero mean and the specified standard deviation and
dropout rate.

### 4.2. Inertial measurement unit

The accelerometer measures the proper acceleration in the body frame
$\mathbf f_B = \dot{\mathbf v}_B + \omega\,\mathbf J\,\mathbf v_B$, where
$\mathbf J\mathbf v = (-v_y, v_x)^{\mathsf T}$ (in a steady turn
$\mathbf f_B = (0, \omega v_x)$ is the centripetal acceleration). The sensor is sampled
once per control period $T$ and outputs the average over the interval (a preintegrated
measurement):

$$
\bar{\mathbf f} = \frac{\mathbf v_B(T) - \mathbf v_B(0)}{T} + \frac{1}{T}\sum_{k}\omega_k\,\mathbf J\,\mathbf v_{B,k}\,\Delta t,
\qquad
\bar\omega = \frac{1}{T}\sum_k \omega_k\,\Delta t .
$$

The noise is specified by spectral densities, so its statistics do not depend on the
sampling period:

$$
z = \bar x + \beta + n,\qquad n \sim \mathcal N\bigl(0,\ N^2/T\bigr),\qquad
\beta_{k+1} = \beta_k + K_b\sqrt{T}\,\varepsilon_k,\qquad \beta_0 \sim \mathcal N(0, \sigma_{\beta 0}^2),
$$

where $N$ is the white noise density and $K_b$ is the intensity of the bias random walk. By
default, $N = 2\cdot10^{-4}$ rad/s/√Hz for the gyroscope (a sample standard deviation of
$8.9\cdot10^{-4}$ rad/s at $T = 50$ ms), and
$N = 2\cdot10^{-3}$ m/s²/√Hz for the accelerometer.

### 4.3. Wheel odometry

The model reproduces what the robot's firmware does, along with the sources of its errors.

1. Encoder. The wheel angle increment over the period receives a random error whose variance
   is proportional to the angle traveled, and is quantized:
   $$\tilde\varphi \leftarrow \tilde\varphi + \Delta\varphi + k\sqrt{|\Delta\varphi|}\,\varepsilon,\qquad
   q = \Bigl\lfloor \tilde\varphi\,\frac{n}{2\pi} \Bigr\rfloor,\qquad
   \Delta\varphi^{\text{meas}} = \frac{2\pi}{n}\,\Delta q ,$$
   where $n$ is the number of ticks per revolution (4096). The fractional remainder is not
   lost: it stays in $\tilde\varphi$ until the next step.
2. Dead reckoning. The firmware "knows" the wheel radii and track width with calibration
   errors that are constant within an episode: $\hat r_i = r(1 + e_i)$, $\hat b = b(1 + e_b)$,
   $e_i \sim \mathcal N(0, 0.003^2)$, $e_b \sim \mathcal N(0, 0.005^2)$:
   $$\Delta s = \frac{\hat r_R\Delta\varphi_R + \hat r_L\Delta\varphi_L}{2},\qquad
   \Delta\theta = \frac{\hat r_R\Delta\varphi_R - \hat r_L\Delta\varphi_L}{\hat b},$$
   $$x \leftarrow x + \Delta s\cos\bigl(\theta + \tfrac{\Delta\theta}{2}\bigr),\quad
   y \leftarrow y + \Delta s\sin\bigl(\theta + \tfrac{\Delta\theta}{2}\bigr),\quad
   \theta \leftarrow \theta + \Delta\theta .$$

| Error source | Nature | Where it comes from in the model |
| --- | --- | --- |
| Encoder quantization | bounded, does not accumulate | integer tick counter |
| Angle measurement noise | random walk | the term $k\sqrt{\lvert\Delta\varphi\rvert}\,\varepsilon$ |
| Calibration error | systematic drift | $e_L$, $e_R$, $e_b$ per episode |
| Wheel slip | depends on the maneuver | from the physics: the wheel angle grows while the body stands still |

Without noise, dead reckoning deviates from the truth by less than 2 mm over 20 s of motion;
with the default parameters, the drift in a maze averages 18 cm per episode (section 10).

### 4.4. Observations

The `proprio` vector (float32, 15 components; indices in `roversim.obs`):

| Index | Component | Source |
| --- | --- | --- |
| 0–2 | angular velocity, proper accelerations $x$, $y$ | IMU |
| 3–4 | left and right wheel velocities | encoders |
| 5–6 | linear and angular velocity | odometry |
| 7–9 | dead-reckoned pose $(x, y, \theta)$ | odometry |
| 10–12 | distance to the goal, cosine and sine of its bearing | true pose |
| 13–14 | cosine and sine of the bearing of the route point (section 5) | true pose and map |

The `state` vector (float64, 12 components; indices in `roversim.gt`) contains the true
state: the pose, body and wheel velocities, goal, average wall pressure force and remaining
path. It is intended for rewards, metrics and debugging.

### 4.5. Random number generator

The standard C++ distributions give different sequences in different libraries, so the
generator is implemented in the project (`core/include/roversim/rng.hpp`): xoshiro256++ [4]
with state expansion through SplitMix64; a uniform number on $[0,1)$ is taken from the 53
most significant bits; a normal number is generated with Marsaglia's polar method (the only
transcendental function it needs is the logarithm).

Each source of randomness has its own stream, derived from the episode seed and the stream
number: start and goal selection, lidar noise, IMU noise, odometry noise, and moving
obstacles. For each measurement, a sensor consumes a fixed amount of random numbers that
does not depend on the scene. As a result, for example, changing the number of lidar rays
does not shift the IMU noise, and runs with different controls receive the same noise, which
makes paired comparisons of algorithms possible.

---

## 5. Navigation task and reward

Implementation: `core/src/simulator.cpp`, `core/src/navgrid.cpp`.

**Episode.** `reset(seed)` selects a start and a goal. A grid cell is traversable if a circle
of radius $R$ plus the margin `task.spawn_clearance` centered at the cell center is free. Of
the 4-connected regions of traversable cells, the largest is kept, and both points are taken
from it, so the goal is always reachable. The distance between them is at least
`task.min_goal_distance`.

**Shortest paths.** A Dijkstra wavefront propagates from the goal over the traversable cells
(8 neighbors, diagonals of length $\sqrt2$, no corner cutting). Instead of a heap, "buckets"
one cell wide are used (Dial's algorithm [5]): the length of any edge is at least the bucket
width, so relaxation from bucket $b$ reaches only higher-numbered buckets, the cells of the
current bucket are final, and the complexity is linear. Building the field for a 144×144 cell
maze takes 0.25 ms.

The distance $D(\mathbf p)$ from an arbitrary point to the goal is a bilinear interpolation
of the field over the centers of the four neighboring cells, so it changes continuously.

**Reward** per control step:

$$
r_t = w_p\bigl(D(\mathbf p_{t-1}) - D(\mathbf p_t)\bigr) - c_{\text{step}}
- c_{\text{coll}}\,[\text{collision}] + r_{\text{goal}}\,[\text{goal reached}],
$$

by default $w_p = 1$ per meter, $c_{\text{step}} = 0.01$, $c_{\text{coll}} = 5$,
$r_{\text{goal}} = 10$. The progress term is a potential function [6]: its sum over an
episode equals the reduction in distance to the goal and does not change the optimal policy,
but it provides a dense signal. In a maze it is essential that $D$ is the path length, not
the straight-line distance: a straight line runs into a wall. The episode terminates when the
goal is reached ($\lVert\mathbf p - \mathbf g\rVert < 0.3$ m) or on collision (if
`task.terminate_on_collision` is set), and is truncated at the step limit.

**Path hint.** The observation includes the direction to a point on the shortest path
`task.lookahead` meters ahead. When the field is built, the next cell on the way to the goal
is stored for each cell; the hint points to the farthest point of this path (within
$3\cdot$lookahead) that is in the robot's line of sight. Along the shortest path, visibility
is lost once, around a corner, so the boundary is found by binary search. If the goal is
visible, the hint points straight at it. This is how the global planner tells the local one
where to go; for a learned policy, it makes the task Markovian (section 9).

**SPL metric** (Success weighted by Path Length [7]) over $n$ episodes:

$$
\mathrm{SPL} = \frac1n\sum_{j=1}^{n} S_j\,\frac{\ell_j}{\max(\ell_j, p_j)},
$$

where $S_j \in \{0,1\}$ is success, $\ell_j$ is the length of the shortest path from the start
(`Simulator::shortest_path_length`), and $p_j$ is the path actually traveled.

---

## 6. System layer: buffers, IPC, bindings

### 6.1. Observation buffers and bindings

The simulator writes observations to three contiguous buffers. The pointers to them either
refer to the object's own memory or are supplied from outside (`Simulator::Buffers`), so the
same code writes to a row of a batch array or directly to a shared-memory segment.

The Python module (`python/bindings.cpp`) exposes the buffers as NumPy arrays created on top
of C++ memory: an array does not own its data (`owndata = False`), refers to the owning object
(`base`) to keep it alive, and is write-protected. `torch.from_numpy` creates a tensor on top
of the same memory. There is thus not a single copy between the core and the tensor; the first
copy appears where it is actually needed (feature normalization, trajectory buffer).

The downside is that the data in such an array changes on the next step. By default, the
`RoverEnv` environment returns copies (replay buffers and standard wrappers expect them), and
the zero-copy mode is enabled explicitly.

During `reset()` and `step()`, the interpreter lock (GIL) is released.

### 6.2. Batch simulator

`VecSimulator` (`core/src/vec_simulator.cpp`) holds $N$ independent simulators that write
observations to shared arrays of shape $[N \times \text{dim}]$. A step is executed in a thread
pool: the range of environments is divided into equal contiguous chunks, and the calling
thread takes the first one. Before going to sleep, worker threads briefly busy-wait: steps
follow one another, and this removes a wake-up latency comparable to the step duration.

Environments share no mutable state, and the seed of episode number $k$ of environment $i$ is
$\operatorname{mix}(\operatorname{mix}(s + c\,(i+1)) + k)$, so the result does not depend on
the number of threads (test `vec_simulator_is_independent_of_thread_count`). Static data, the
world and the navigation grid, is shared between environments. A finished environment restarts
within the same call; its observation already belongs to the new episode.

### 6.3. Shared memory

Implementation: `core/include/roversim/shm.hpp`, `core/src/shm.cpp`.

A POSIX segment (`shm_open`) consists of a header and three data blocks aligned to 64 bytes.
The header contains only fixed-width types.

| Offset | Field | Type | Written by |
| --- | --- | --- | --- |
| 0 | `magic` ("RSIM"; written last, as a readiness flag) | u32 | server |
| 4, 8, 16 | `version`, `total_bytes`, `server_pid` | u32, u64, i64 | server |
| 24–32 | `num_rays`, `proprio_dim`, `state_dim` | u32 × 3 | server |
| 40–56 | offsets of the `state`, `proprio`, `lidar` blocks | u64 × 3 | server |
| 64–152 | control period, lidar geometry, robot dimensions and kinematics | f64 × 12 | server |
| 192 | `cmd_seq`: command number (futex word) | atomic u32 | client |
| 196–256 | command, flags, seed, action, start, goal | u32, u64, f64 | client |
| 320 | `ack_seq`: number of the executed command (futex word) | atomic u32 | server |
| 324–352 | status, reward, time, step and episode counters | u32, f64, u64 | server |
| 360 | error text (96 bytes) | char[] | server |
| 512 | `state_seq`: seqlock counter | atomic u32 | server |
| 576… | blocks: `state` f64[12], `proprio` f32[15], `lidar` f32[num_rays] | | server |

Fields written by different processes are on different cache lines.

**Request–response protocol.**

```
client                                        server
write the command and action
cmd_seq ← cmd_seq + 1; futex_wake   ───────►  wake up, execute reset/step
                                              (the simulator writes observations directly into the segment)
wake up                             ◄───────  ack_seq ← cmd_seq; futex_wake
read observations through a pointer
```

Both sides first busy-wait (up to 200 µs by default) and only then go to sleep on the futex:
under continuous exchange, the partner almost always responds during the spin, and there are
no waiting system calls. The busy-wait time is configurable (`ShmServer::set_spin_time`,
`ShmClient::set_spin_time`, the server flag `--spin-us`). The counter is written with
`release` ordering and read with `acquire`, so the command and response data are fully visible
to the other side. Since the exchange is strictly alternating, the reader and writer of the
observations never work at the same time.

**Third-party observers** (logging, visualization) connect in read-only mode and get
consistent snapshots through a seqlock: the server makes the `state_seq` counter odd before
writing and even afterward; the reader copies the data and retries if the counter was odd or
has changed.

**Failures.** A segment left behind by a crashed server is replaced (the server checks whether
the process with the recorded PID is alive). An invalid command (for example, a start inside a
wall) does not bring down the server: the client gets an exception with the error text. When
the server stops, `magic` is zeroed, and a waiting client gets an exception instead of
hanging.

**Measurements.** The transport cost is measured in pairs: for each step, the request time at
the client is compared with the time the server spent on the step itself (which it reports
through `ShmServer::last_command_seconds`); the difference is the publication of the command,
the server wake-up, the publication of the response and the client wake-up. Comparing the
medians of two separate runs (through the segment and in a single process) does not work: the
quantity of interest is two orders of magnitude smaller than a simulation step and is lost in
CPU frequency drift; such an estimate gave anywhere from −6 to +2 µs.

| Exchange mode (360 rays, step ≈ 45 µs) | Request latency, median | Transport, median | Transport, 99% |
| --- | --- | --- | --- |
| Back-to-back requests: both sides busy-wait | 45 µs | 0.5 µs | 1–6 µs |
| Client busy for 1 ms between requests: the server sleeps on the futex | 100 µs | 40–48 µs | 160–290 µs |
| Same, server busy-wait time 5 ms | 48 µs | 0.6 µs | 20–180 µs |

The ranges are the spread across six runs of `roversim_bench`; the medians are stable, while
the 99th percentile is determined by thread preemption on a shared virtual machine.

Half a microsecond is two `futex_wake` system calls with no waiters (0.18 µs each on the same
machine) and the transfer of two cache lines between cores. In the second mode, the OS
scheduler's wake-up of the sleeping thread is added, and the step itself runs slower after the
sleep (55 µs instead of 45, apparently because the cache has gone cold). This gives a
practical rule: if the client computes for longer than the busy-wait time between steps and
latency matters, increase that time, at the cost of a core occupied by waiting. The results of
the exchange match in-process simulation bit for bit (test
`shared_memory_matches_in_process_simulation`).

### 6.4. Visualization

Visualization is separate from simulation: without calls to it, the core runs headless.

* `viz::Renderer` is a software rasterizer with a top-down view; the RGB frame is used as
  `rgb_array` in Gymnasium and printed to the terminal as colored half-blocks
  (`viz::to_ansi`).
* `viz::WebViewer` is a built-in HTTP/WebSocket server (RFC 6455; SHA-1 and Base64 for the
  handshake are implemented in the project). A single background thread serves the connections
  through `poll()`. The simulation thread only puts a finished binary frame into a shared
  slot, and the server does the sending, so a slow browser does not slow down the simulation.
  With no viewers, a `publish()` call costs tens of nanoseconds. The browser can send manual
  control commands.

### 6.5. Determinism

The guarantee: with the same configuration, world, seed and sequence of actions, the trajectory
and sensor readings match bit for bit. It is provided as follows:

* a fixed time step; the simulator does not access the clock;
* a custom random number generator and distributions (section 4.5);
* the flag `-ffp-contract=off` forbids fusing $a\cdot b + c$ into a single FMA operation,
  otherwise the result would depend on the processor's instruction set; `-ffast-math` is not
  used;
* angle wrapping to $[-\pi, \pi]$ with `std::remainder` and roots with `sqrt`, which are exact
  operations under IEEE 754;
* in batch mode, environments share no mutable state.

The tests cover a repeated run (`simulation_is_deterministic`), a batch of environments with
different numbers of threads, exchange through shared memory, and a run with moving obstacles.
Across platforms, results may differ in the last digit because of the `sin`, `cos` and `log`
implementations in libm.

---

## 7. SLAM: occupancy map and localization

Implementation: `core/src/nav/occupancy_grid.cpp`, `core/src/nav/slam.cpp`.

### 7.1. Occupancy map

The map is a grid of cells $m_j$; for each one, the occupancy probability
$p(m_j \mid z_{1:t}, x_{1:t})$ is estimated from scans $z$ taken at known poses $x$. Under the
usual assumptions (cells are independent, observations are conditionally independent), the
Bayesian update in log-odds $l = \ln\frac{p}{1-p}$ reduces to addition [8]:

$$
l_t(m_j) = l_{t-1}(m_j) + \ln\frac{p(m_j \mid z_t, x_t)}{1 - p(m_j \mid z_t, x_t)} - l_0 ,
$$

where $l_0 = 0$ (a prior probability of 0.5). The inverse sensor model for the lidar is:

$$
\Delta l(m_j) =
\begin{cases}
+\,l_{\text{hit}} = 0.85 & \text{the ray ended in the cell } (p \approx 0.70),\\
-\,l_{\text{miss}} = 0.40 & \text{the ray passed through the cell } (p \approx 0.40),\\
0 & \text{the ray did not touch the cell.}
\end{cases}
$$

The values are clamped to the interval $[l_{\min}, l_{\max}] = [-2.0,\ 3.5]$. The clamping
keeps the map from becoming "overconfident" and lets it forget: a cell that an object has left
becomes free within a few scans. A cell is considered occupied when $l > 0.6$
($p > 0.65$), free when $l < -0.6$, and unexplored otherwise.

Each cell is updated at most once per scan, and "occupied" takes priority over "free": the
reflection cells are marked first, then free space is traced, skipping the cells already
marked. This matches the assumption that scans, rather than individual rays, are independent.

**Hit memory.** The two kinds of observation are not equal. A reflection is direct evidence of
an obstacle. The conclusion "the ray passed through the cell" is indirect: it is only correct
up to the pose error, which (≈ 2 cm) is comparable to half a cell. Walls with rays running
along their face suffer the most: as the robot rounds the end of a wall, the rays graze its
face almost flush, the tracing passes through the cells of the wall itself, and within half a
second (about ten scans) the wall disappears from the map. The planner lays a route "through"
it, the robot goes there, sees the wall again, returns, and so on in a loop until the episode
time runs out.

A cell therefore remembers up to 200 hits, and a "free" observation first cancels one of them
and only then starts to lower the estimate:

$$
\text{“free”:}\quad
\begin{cases}
h \leftarrow h - 1, & h > 0,\\
l \leftarrow \max(l - l_{\text{miss}},\ l_{\min}), & h = 0,
\end{cases}
\qquad
\text{“occupied”:}\quad h \leftarrow \min(h + 1,\ 200)\ \text{if } l = l_{\max}.
$$

Only hits that confirm a cell that is already confidently occupied ($l = l_{\max}$) are
remembered. A wall has hundreds of these; an object that passes through a cell in a few scans
has none, and its trace on the map is erased as quickly as before. Forgetting is preserved, but
its time is proportional to how long the cell was observed as occupied (at most 10 s of
continuous "free" observations). The measured effect (section 10.2): the share of wall cells
wrongly marked as free drops from 2.8% to 1.6%, and the number of episodes in which the robot
did not reach the goal, across three stack configurations, from 7 out of 600 to 2 out of 600.

### 7.2. Bresenham's algorithm

The cells along a ray are enumerated with Bresenham's algorithm [9]. Its idea is to move one
cell at a time along the "long" axis and accumulate the deviation of the ideal line along the
"short" axis in an integer variable; when a whole cell has accumulated, a step is made along
that axis too. In its classical form, for a segment between cell centers
$(x_0, y_0) \to (x_1, y_1)$ with $\Delta x \ge \Delta y \ge 0$:

```
err ← 2·Δy − Δx
for x from x0 to x1:
    mark (x, y)
    if err > 0:  y ← y + 1;  err ← err − 2·Δx
    err ← err + 2·Δy
```

The project uses a variant with **exact error initialization**. The ends of a ray are given not
by cell centers but by real coordinates, stored in fixed point with a step of $1/256$ of a
cell: $(X_0, Y_0)$, $(X_1, Y_1)$. For a column with center $x_c$, the ordinate of the line is

$$
y(x_c) = Y_0 + \frac{\Delta Y}{|\Delta X|}\,|x_c - X_0| = \frac{A}{|\Delta X|},\qquad
A = Y_0\,|\Delta X| + \Delta Y\,|x_c - X_0| .
$$

The row of the cell is $\lfloor A / (256\,|\Delta X|) \rfloor$, and the remainder of the
division is the error accumulator. When moving to the next column, $A$ increases by
$256\,\Delta Y$, and since $|\Delta Y| \le |\Delta X|$, the row changes by at most one. This is
the same integer "add and compare" scheme as in the classical algorithm, but the line passes
through the cells in which the ray actually lies at the middle of each column. The test
`occupancy_grid_traces_rays_with_bresenham` checks the set of cells for horizontal and diagonal
rays.

### 7.3. Accounting for the angle of incidence

Over its last few meters, a ray running almost along a wall is only centimeters away from it.
The pose estimate has an error of the same order (centimeters, fractions of a degree), so
during mapping such a ray easily "misses" and is drawn over the cells of the wall itself,
marking them as free.

For this reason, only the part of the ray that is farther than $c = 1.5$ cells from the surface
is marked as free: a tail of length $c/\sin\gamma$ is skipped, where $\gamma$ is the angle
between the ray and the surface. The tangent to the surface is estimated from neighboring scan
points if their ranges are close:

$$
\sin\gamma_i = \frac{\lvert \mathbf d_i \times (\mathbf p_{i+1} - \mathbf p_{i-1})\rvert}{\lVert \mathbf p_{i+1} - \mathbf p_{i-1}\rVert}.
$$

For a ray along the normal, one and a half cells before the wall are skipped; for a ray grazing
at 10°, about nine.

The effect is measured as follows: after an episode, for each true wall surface cell that the
robot observed, the state of the map cell containing its center is checked. Over 200 navigation
episodes (158 thousand such cells), 3.4% of wall cells turn out to be free without the
correction (`surface_clearance = 0`) and 1.6% with it (without hit memory, 6.5% and 2.8%). The
remaining share is mostly not erased walls but a shift of the map by the pose error (2 cm with a
5 cm cell): the center of a wall cell lies only 2.5 cm behind its surface. The correction has
little effect on the navigation outcome: without it, the goal is reached in 198 episodes out of
200 instead of 200, and the route is rebuilt 9% more often.

### 7.4. Matching the scan to the map

Odometry drifts, and a map built from it alone becomes distorted. The pose is therefore refined
by matching the current scan to the map built so far (scan-to-map matching). Let
$M(\mathbf q) \in [-1, 1]$ be the map value at a point, obtained by bilinear interpolation over
the cell centers ($+1$ is confidently occupied, $-1$ is confidently free, $0$ is unexplored),
and let $\mathbf p_i$ be the scan points in the robot frame. The following is maximized:

$$
J(\boldsymbol\xi) = \frac1n\sum_{i=1}^{n} M\bigl(\mathbf T(\boldsymbol\xi)\,\mathbf p_i\bigr)
- k_t\,\lVert \mathbf t - \mathbf t_0\rVert^2 - k_r\,(\theta - \theta_0)^2,
\qquad \boldsymbol\xi = (\mathbf t, \theta),
$$

where $\boldsymbol\xi_0$ is the odometry prediction. The first term is large when the scan points
fall on occupied cells and negative when they fall into space known to be free. The second and
third are a prior around the prediction
($k_t = 30$ m⁻², $k_r = 60$ rad⁻²): it holds the solution in place where the geometry does not
determine it, for example along a long corridor, where shifting the scan along the walls does
not change the first term.

The search is a coordinate ascent with step halving (as in GMapping [10]): from the current pose,
six neighbors are tried ($\pm$ a step in $x$, in $y$ and in angle), and the best one is chosen;
when there is no improvement, the step is halved. The initial steps are 2 cm and 0.01 rad, with
four levels, giving a final resolution of 2.5 mm and 0.07°. 120 rays of the scan are used; the
matching time is about 0.1 ms.

The result is accepted if the average "occupancy" under the scan points is at least 0.25;
otherwise (too little in common with the map), the pose is taken from the prediction. The first
five scans only build the map.

### 7.5. The SLAM loop

For each scan, `GridSlam` performs:

1. **Prediction.** The odometry increment between scans, expressed in the previous robot frame,
   is applied to the previous estimate:
   $\boldsymbol\xi_0 = \boldsymbol\xi_{t-1} \oplus \bigl(\ominus\,\mathbf o_{t-1} \oplus \mathbf o_t\bigr)$.
   Only the increment is used, so the accumulated odometry drift does not matter.
2. **Correction**: matching the scan to the map (section 7.4).
3. **Mapping**: integrating the scan into the map from the refined pose
   (sections 7.1–7.3). Rays that hit moving objects do not mark cells as occupied
   (section 8.4).

This is a SLAM front end: there is no loop closure. The error accumulates only while exploring
new areas; in territory that has already been mapped, the pose is anchored to the map.

**Result.** Over 200 navigation episodes in unknown mazes, the mean position error at the end of
an episode is 2.2 cm for SLAM versus 18.8 cm for raw odometry. Without scan matching (a map from
odometry alone), the error is 18.9 cm, and the share of goals reached drops from 200/200 to
156/200: the distorted map blocks passages (19% of wall cells in it are marked as free, and
walls that have "moved" along with the drift are taken for moving objects by the tracker in 27%
of cycles).

---

## 8. Motion planning

Implementation: `core/src/nav/planner.cpp`, `tracker.cpp`, `dwa.cpp`, `navigator.cpp`.

### 8.1. Cost map

The distance from each cell to the nearest occupied one is computed from the occupancy map with
the exact Euclidean distance transform of Felzenszwalb and Huttenlocher [11]. It decomposes into
one-dimensional problems $D(q) = \min_p\bigl((q-p)^2 + f(p)\bigr)$, each solved in linear time by
constructing the lower envelope of parabolas: first along columns, then along rows. The test
`distance_transform_is_exact` checks agreement with brute force.

Let $c$ be the distance from a cell to the boundary of the nearest occupied cell. The motion cost
multiplier is:

$$
w(c) =
\begin{cases}
\infty\ (\text{cell is forbidden}) & c < r_{\text{let}} = R + 0.06\ \text{m},\\[1mm]
1 + w_s\Bigl(\dfrac{r_s - c}{r_s - r_{\text{let}}}\Bigr)^{2} & r_{\text{let}} \le c < r_s = 0.5\ \text{m},\\[2mm]
1 & c \ge r_s,
\end{cases}
\qquad w_s = 4 .
$$

The forbidden zone guarantees that the body does not touch a wall; the "soft" zone keeps the route
in the middle of passages. Unexplored cells are traversable with 0.5 added to the multiplier
(optimistic planning): the robot goes to the goal through the unknown and replans when the lidar
reveals new walls. The cost map is built only over a window that covers the explored area, the
start and the goal.

### 8.2. A*

A search over the 8-connected grid minimizes $f(n) = g(n) + h(n)$, where $g$ is the cost of the
path from the start and $h$ is the estimate of the remainder. The cost of a transition between
neighboring cells equals its length times the mean of the multipliers $w$ of those cells. The
heuristic is the octile distance

$$
h(n) = \bigl(\max(\Delta x, \Delta y) + (\sqrt2 - 1)\min(\Delta x, \Delta y)\bigr)\,\delta ,
$$

where $\delta$ is the cell size. It is admissible and consistent (the cost multiplier is at least
one), so A* finds a cost-optimal path and does not re-expand cells. A diagonal transition is
forbidden if at least one of the two cells it "cuts" is forbidden.

### 8.3. Theta*

An A* path is tied to eight directions and comes out as a "staircase". Theta* [12] builds a path at
any angle: the parent of a cell can be any cell in its line of sight. When relaxing a neighbor $s'$
of a vertex $s$ with parent $p$:

$$
g(s') \leftarrow \min\bigl(g(s'),\ g(p) + c(p, s')\bigr)\ \text{if } s' \text{ is visible from } p;
\qquad \text{otherwise}\quad g(s') \leftarrow \min\bigl(g(s'),\ g(s) + c(s, s')\bigr).
$$

Visibility is checked with a Bresenham line over the forbidden cells; at the same time, the mean
cost multiplier is accumulated along the line, so a direct transition accounts for the proximity of
walls in the same way as grid steps:
$c(p, s') = \lVert p - s'\rVert\cdot\overline{w}$. The heuristic is the straight-line distance.

Comparison (test `planners_find_short_safe_paths`): the Theta* path is no longer than the A* grid
path and consists of fewer segments; neither ever comes closer to a wall than the robot's radius. In
the navigation task (section 10), both variants, Theta* and A* with subsequent smoothing, bring the
robot to the goal in all 200 episodes, and the difference in SPL (0.938 and 0.948) is within
statistical variation: the standard error of SPL over 200 episodes is about 0.01. The search time
does differ: 3.2 ms versus 0.7 ms on the same cost maps (3900 and 3100 expanded vertices; for Theta*,
each vertex also requires a visibility check). When replanning once every one and a half seconds,
this is 0.1 ms per control cycle, so Theta* remains the default: it builds a cost-aware path in one
pass, whereas smoothing after A* does not take the cost into account.

### 8.4. Tracking moving objects

To pass a moving obstacle, its velocity is needed. The tracker (`ObstacleTracker`) obtains it from
scans in three steps.

**Detection by comparison with the map.** For each cell, the map remembers how many times it was
observed as free. A cell confirmed at least three times is "floor". A lidar reflection is considered
to belong to a moving object if it came from the floor: both the reflection cell and all eight of its
neighbors are floor.

Both details matter. Checking the neighbors excludes walls: next to a wall there are always cells that
have never been free, so the range noise and pose error that shift a wall reflection into a
neighboring cell do not cause false detections. Using memory instead of the current cell state is
needed for objects moving toward the sensor: such an object manages to mark the cells in front of it
as occupied, but they do not stop being floor because of that. The first version, which relied on the
current state, tracked an approaching obstacle only 5% of the time; with memory, it is 100%.

**Segmentation.** Neighboring candidate rays with a range difference of at most 0.25 m are merged into
a segment. A segment is described by a circle: its radius is half the chord between the outermost
points, and its center is on the ray through the middle of the segment at a distance of
$\rho_{\min} + R_{\text{obj}}$.

**Tracking.** Measurements are associated with tracks by the nearest prediction within 0.5 m. The track
state is updated by an alpha-beta filter, a steady-state Kalman filter for the constant-velocity model:

$$
\hat{\mathbf p}^{-} = \hat{\mathbf p} + \hat{\mathbf u}\,T,\qquad
\boldsymbol\nu = \mathbf z - \hat{\mathbf p}^{-},\qquad
\hat{\mathbf p} = \hat{\mathbf p}^{-} + \alpha\,\boldsymbol\nu,\qquad
\hat{\mathbf u} \leftarrow \hat{\mathbf u} + \frac{\beta}{T}\,\boldsymbol\nu .
$$

The coefficients are linked by the critical damping condition
$\beta = \alpha^2/(2-\alpha)$; the values $\alpha = 0.35$ and $\beta = 0.075$ were chosen from
measurements as a compromise between estimation noise (the center of the circle is determined only up
to the ray spacing) and the lag after an obstacle bounces.

**Moving or merely new.** A reflection from the floor means "something has appeared here", but not yet
"it is moving". Such reflections also occur in a static world. Their source is the ends of walls: a
0.2 m thick wall that ends in a passage has an end only four cells wide, and with a centimeter-scale
pose error, rays passing right next to it toward distant walls touch its cells. If the map has had time
to "erase" the end of the wall, then seen head-on it looks like an object that has appeared on the
floor. The track states are:

* the rays of a track do not mark map cells as occupied (the `Dynamic` label) until it is recognized as
  stationary;
* a track is considered **moving** from its second observation; such tracks are passed to DWA with a
  motion prediction;
* a track that has not left a 0.15 m neighborhood for 2.5 s is recognized as **stationary** ("parked"):
  its rays are added to the map with the `Settled` label, which also erases the "floor" memory in the
  reflection cells, so the object is not detected again.

A consequence of this scheme is occasional false moving objects: an erased end of a wall counts as
moving until it is "parked". In static mazes, a false object is present in 0.03% of cycles (without hit
memory, section 7.1, in 0.19%).

They can be eliminated entirely: the `tracker.confirm_travel` parameter requires the position estimate to
first move away from the place of first detection by a given distance. At 0.15 m, there are no false
objects in static mazes, and with a distorted map (without scan matching) their share drops from 27% to
13% of cycles. The price is a delay of 0.3–0.75 s in recognizing real obstacles (a path of 0.15 m at
speeds of 0.5–0.2 m/s). Over 800 episodes with moving obstacles, the rule gave no benefit: 670 episodes
were contact-free versus 678 without it, and there were 7 contacts in the first seconds of an episode
instead of 5 (section 10.2). The difference is within statistical variation, but even so it does not
favor the rule, so it is off by default: a fast reaction to a real obstacle matters more than a rare
false object at the end of a wall.

**Accuracy.** For a stationary robot (an empty 7 × 7 m arena, two obstacles), the mean velocity
estimation error is 0.06 m/s and the mean position error is 6 cm; the obstacles are listed as moving 86%
of the time. The rest of the time, the object has not been acquired yet, is occluded, or is right next
to a wall, where its reflections do not lie on the "floor". In navigation runs, where the robot itself is
also moving, the velocity error is 0.10–0.12 m/s at obstacle speeds of 0.2–0.5 m/s.

### 8.5. Dynamic window approach

The local planner is the dynamic window approach (DWA) [13], extended with obstacle motion prediction. In
each cycle:

**1. Dynamic window.** The velocities reachable from the current $(v, \omega)$ within
$T_w = 0.2$ s under limited accelerations are intersected with those admissible for the robot:

$$
V_d = \bigl\{(v', \omega') : |v' - v| \le a_{\max}T_w,\ |\omega' - \omega| \le \varepsilon_{\max}T_w\bigr\}
\cap \bigl\{0 \le v' \le v_{\lim},\ |\omega'| \le \omega_{\lim}\bigr\}.
$$

The window is discretized with a $9 \times 21$ grid.

**2. Simulation.** For each pair $(v', \omega')$, an arc is built over the horizon
$T_h = 1.6$ s with a step of 0.1 s (formulas in section 3.1). At each point
$\mathbf q_k = \mathbf q(t_k)$, the clearance to obstacles is computed:

$$
c_k = \min\Bigl(D_{\text{loc}}(\mathbf q_k) - R,\ \ \min_j\ \bigl\lVert \mathbf q_k - (\mathbf o_j + \mathbf u_j t_k)\bigr\rVert - R_j - R - \delta_m\Bigr).
$$

The first term is for static obstacles: $D_{\text{loc}}$ is the Euclidean distance field to the points of
the current scan on a local $\pm 2$ m grid (one table lookup instead of iterating over the scan points).
The second is for moving objects from the tracker, shifted by the time $t_k$ with their velocity
$\mathbf u_j$; $\delta_m = 0.1$ m is a margin for prediction inaccuracy. Scan points that lie on a tracked
object itself (closer than $R_j + \delta_m$ to its center) are not included in the static field: the
object is already accounted for by the second term.

**3. Admissibility.** If the clearance first falls below the threshold at step $k_c$, the trajectory is
admissible only if the robot can stop before that:
$v'^2/(2a_{\max}) \le v'\,t_{k_c - 1}$. The threshold equals the 5 cm safety margin; if the robot is
already closer than that, the current clearance becomes the threshold: it may stand still, turn and move
away, but not approach.

There are two thresholds: the clearance to static obstacles and the clearance to moving ones are each
checked against their own. This is not a formality. With a shared threshold, a robot touched by a moving
obstacle (zero current clearance) lost its margin to everything at once: any trajectory with a
non-negative clearance became admissible, and while backing away from the obstacle the robot could run
into a wall; such wall contacts were observed in the experiment. With separate thresholds, proximity to a
moving object does not cancel the margin to walls (test
`dwa_keeps_wall_margin_when_touched_by_moving_obstacle`).

**4. Selection.** Among the admissible trajectories, the following is maximized:

$$
G = w_g\,\frac{d_{\max} - d}{d_{\max} - d_{\min}}
  + w_h\Bigl(1 - \frac{|\Delta\psi|}{\pi}\Bigr)
  + w_c\,\frac{\min(c, c_{\text{cap}})}{c_{\text{cap}}}
  + w_v\,\frac{v'}{v_{\lim}}
  + w_s\,\frac{t_c}{T_h},
$$

where $d$ is the distance from the end of the trajectory to the local goal (normalized over the set of
admissible trajectories, as in the original paper), $\Delta\psi$ is the heading error to the goal at the
end of the trajectory, $c$ is the minimum clearance, and $t_c$ is the time to the first predicted
collision ($T_h$ if there is none). The weights are:
$w_g = 1$, $w_h = 0.3$, $w_c = 0.25$, $w_v = 0.15$, $w_s = 1.5$.

The last term was introduced because of moving obstacles. In classical DWA, stopping is always safe; it
does not help against an object that is itself driving at the robot, and among the "bad" options, the one
where the collision comes later or not at all must be chosen. When a moving object is close and
approaching, the window is extended with reverse motion (down to $-0.5$ m/s). In normal operation,
reversing is forbidden: the experiment showed that otherwise, with the goal behind it, the robot backs all
the way there instead of turning around.

### 8.6. Navigator

`Navigator` connects the components into a control loop with period $T$:

1. SLAM: pose prediction and correction.
2. Tracker: detection and tracking of moving objects.
3. Mapping (without the rays of moving objects).
4. Global route. Replanning is event-driven: at least once every 2 s (in case a shorter path has opened
   up), and also as soon as an obstacle appears in the updated map on the nearest 3 m of the route (but no
   more often than every 0.25 s). Compared with timer-based replanning every 0.5 s, the number of planner
   calls dropped from 43 to 16 per episode at the same quality. The route is also rebuilt when the predicted
   path of a moving object crosses its nearest 3 m (section 10.2).
5. The local goal is a point on the route 0.7 m ahead of the robot's projection onto the route.
6. If the local goal is to the side or behind (a bearing of more than 1 rad), turn in place; otherwise,
   DWA.
7. Recovery: if the robot has not advanced 15 cm in 2.5 s, it backs up for 1 s (or turns, if the space
   behind is occupied) and replans. If there is no route on the current map, it waits and retries.

The navigator needs only the lidar scan and odometry; the true pose and map are not used.

The map has a fixed size (20 × 20 m by default) centered on the starting point. A goal outside it is
unreachable in principle, so in that case `set_goal` reports an error instead of leaving the navigator to
wait for a route.

An optional startup pause (`startup_time`, 0 by default) makes the navigator stand still and only observe
after it is turned on. The reason is that during the first second there is no surrounding map yet, and the
tracker has nothing to compare the scan with: an obstacle that has been driving toward the robot from the
very start is indistinguishable from a wall. A 1 s pause reduces the number of contacts in the first three
seconds of an episode from 5 to 2 per 800 episodes but does not affect the overall result (682
contact-free episodes versus 678), so it is off by default.

---

## 9. Reinforcement learning

Implementation: `rl/model.py`, `rl/train_ppo.py`, `rl/evaluate.py`.

### 9.1. Problem statement

The task is a Markov decision process; an episode is a drive from a random start to a random goal in a
random maze.

**Observation.** A lidar scan of 90 rays (4° spacing), clipped at 4 m and normalized to $[0, 1]$, and seven
scalar features: linear and angular velocity from odometry (as a fraction of the maximum), distance to the
goal, cosine and sine of the goal bearing, and cosine and sine of the path hint bearing (section 5).

The hint is essential. In a maze, the straight-line direction to the goal does not say where to go, and
without memory the task is not Markovian. The hint is the output of the global planner; the policy acts as a
learned local planner, that is, a replacement for DWA rather than for the whole navigation stack.

**Action** $\mathbf a \in [-1, 1]^2$ is converted into a velocity command:
$v = \tfrac12(a_1 + 1)\,v_{\max}$ (forward only), $\omega = 0.45\,a_2\,\Omega_{\max}$.

**Reward** follows the formula in section 5, multiplied by 0.2 to scale the value function. An episode
terminates on reaching the goal or on collision and is truncated after 600 steps (30 s).

### 9.2. Algorithm

PPO [14] is used with generalized advantage estimation (GAE) [15]. The advantage is computed recursively
over the collected trajectory:

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),\qquad
\hat A_t = \delta_t + \gamma\lambda\,\hat A_{t+1},
$$

and the chain is cut at the episode boundary. The policy is updated with the clipped surrogate objective

$$
L^{\text{clip}}(\vartheta) = \mathbb E_t\Bigl[\min\bigl(\rho_t\hat A_t,\ \operatorname{clip}(\rho_t,\,1-\epsilon,\,1+\epsilon)\,\hat A_t\bigr)\Bigr],
\qquad \rho_t = \frac{\pi_\vartheta(a_t \mid s_t)}{\pi_{\vartheta_{\text{old}}}(a_t \mid s_t)},
$$

and the full loss function is

$$
L = -L^{\text{clip}} + c_v\,\tfrac12\,\mathbb E_t\bigl[(V_\vartheta(s_t) - \hat R_t)^2\bigr] - c_e\,\mathbb E_t\bigl[\mathcal H(\pi_\vartheta(\cdot \mid s_t))\bigr],
\qquad \hat R_t = \hat A_t + V(s_t).
$$

| Hyperparameter | Value |
| --- | --- |
| Parallel environments × steps per update | 256 × 64 = 16,384 transitions |
| Epochs, minibatches | 4, 8 (of 2048) |
| Optimizer, learning rate | Adam, $3\cdot10^{-4}$, decays linearly to zero |
| $\gamma$, $\lambda$, $\epsilon$ | 0.99, 0.95, 0.2 |
| $c_v$, $c_e$, gradient norm limit | 0.5, 0.003, 0.5 |
| Training mazes | 64 (5 × 5 cells, 1.2 m corridors, 15% of walls knocked out) |

**Network.** The scan is a circular signal (the last ray is adjacent to the first), so it is processed by
one-dimensional convolutions with circular padding: 1→16 channels (kernel 5, stride 2), 16→32 (kernel 5,
stride 2), 32→32 (kernel 3, stride 2), ReLU. The output (384 features) is concatenated with the seven scalars
and passes through two fully connected layers of 128 neurons (tanh). The mean of the Gaussian policy
(2 values) and the value estimate are produced from the shared representation; the log standard deviation is
a learned parameter independent of the state. There are 72,869 parameters in total.

**Data flow.** Environments step on the core's threads; observations reach PyTorch without copying
(section 6.1). The training speed is about 7.4 thousand environment steps per second on four cores, with most
of the time taken by updating the network on the CPU.

**Model selection.** The maze sets do not overlap: 64 for training (generator seeds 0…63), 32 for validation
(from 1,000,000) and 64 for testing (from 3,000,000). Every 20 updates, the deterministic policy runs 300
episodes on the validation mazes; the weights with the best success rate are written to the file. The final
metrics are computed on the test set, which was not involved in the selection.

### 9.3. Results

Training for 4 million steps took 9 minutes. The share of successful episodes on the training mazes was 70%
after 0.57 million steps and 99.9% after 1.23 million.

Evaluation uses 64 mazes that were not in training (different generator seeds), 1000 episodes, and a
deterministic policy (the mean of the distribution):

| Model | Conditions | Goal | Collision | Timeout | SPL |
| --- | --- | --- | --- | --- | --- |
| `ppo_rover.pt` | static mazes | 99.9% | 0.0% | 0.1% | 0.998 |
| `ppo_rover.pt` | + 2 moving obstacles (not present in training) | 71.6% | 28.3% | 0.1% | 0.715 |
| `ppo_rover_dynamic.pt` | + 2 moving obstacles (trained with them) | 78.9% | 19.6% | 1.5% | 0.775 |
| `ppo_rover_dynamic.pt` | static mazes | 97.7% | 0.0% | 2.3% | 0.961 |

Each of the 64 environments plays the same number of episodes. Counting "the first $N$ to finish" would be
wrong: episodes with a collision are shorter than successful ones and would enter the sample more often,
understating the success rate. The standard error of a proportion over 1000 episodes does not exceed 1.6
percentage points.

The policy generalizes to new mazes without loss of quality: the original task, driving through random mazes
without collisions, is solved (one failure in 1000 episodes, and that one by the time limit).

Moving obstacles are a different class of problem. Without further training, the policy collides with them in
28% of episodes: nothing in the training data moved on its own. Training with obstacles (`--obstacles 2`, the
same 4 million steps) reduces this share to 20% but does not eliminate it. The observations are consistent with
two causes.

1. **The policy has no memory.** It receives a single scan, and an object's velocity cannot be estimated from
   one scan: an approaching disk is indistinguishable from a receding one. The learned strategy comes down to
   caution: drive slower and stay farther from anything that looks like a disk. Hence the price in static mazes
   (2.3% of episodes do not fit within the step limit, and the mean episode length is 199 steps versus 160). On
   the validation mazes, the success rate reaches 75–80% by 0.7 million steps and does not grow over the
   remaining 3.3 million (the saved weights are in fact from the 0.66 million mark), a sign that the limit is
   the observation, not the optimization.
2. **Obstacles do not give way.** In a 1.2 m corridor, the robot and a disk (both 0.4 m in diameter) have 0.2 m
   of clearance to share, and some of the collisions are an obstacle running into a robot that has nowhere to
   go. The classical stack with explicit velocity estimation is not free of them either (section 10.2): in the
   same mazes with two obstacles, 168 episodes out of 200 are contact-free.

The first cause can be removed, and this is a natural continuation of the work: give the policy information about
motion, either as several scans spaced out in time (in one 0.05 s cycle an obstacle moves by at most 2.5 cm, which
is comparable to the lidar noise, so consecutive scans are not enough) together with the robot's displacement
between them from odometry, or with a recurrent layer. The simulator core does not need to change for this: it is
enough to keep an observation history in the training script. The second cause is a property of the problem
statement itself and limits any method.

---

## 10. Experimental evaluation

All measurements were made on 4 x86-64 cores (GCC 13, `-O3`) with programs from the repository:

| Section | Command |
| --- | --- |
| 10.1. Core performance | `build/roversim_bench` |
| 10.2. Navigation stack | `build/roversim_nav_bench --episodes 200` (about 10 minutes) |
| 10.3. Correctness checks | `build/roversim_tests`, `pytest tests/test_python.py` |
| 9.3. Reinforcement learning | `rl/train_ppo.py`, `rl/evaluate.py` |

The simulation is deterministic, so on a rerun all quality metrics (success rates, SPL, errors, number of contacts)
match those given here to the last digit; only the timings depend on the machine (the variation between runs is about
10%).

On the accuracy of proportions: episodes are independent, so a proportion $p$ measured over $n$ episodes has a
standard error of $\sqrt{p(1-p)/n}$. For 170 episodes out of 200 this is 2.5 percentage points; for the total over
four scenes (800 episodes), 1.3 percentage points. Differences of less than two standard errors are called
insignificant below, and no conclusions are drawn from them. A run of 50 episodes (the default value of `--episodes`)
gives the same episodes numbered 1–50; it is not enough for comparing variants.

### 10.1. Core performance

| Configuration | Steps per second | Step time | Speedup over real time |
| --- | --- | --- | --- |
| 1 environment, 90 rays | 46,800 | 21 µs | ×2340 |
| 1 environment, 360 rays | 19,600 | 51 µs | ×980 |
| 1 environment, 1080 rays | 8,200 | 122 µs | ×410 |
| 256 environments, 360 rays, 1 thread | 18,000 | | |
| 256 environments, 360 rays, 2 threads | 30,900 | | |
| 256 environments, 360 rays, 4 threads | 56,900 | | ×2840 |

A step includes 10 physics steps, a lidar scan with noise, the IMU, odometry and the reward computation. The cost
breakdown of a step with 360 rays: ray casting ≈ 28 µs, noise generation ≈ 7 µs, physics ≈ 3 µs (up to 13 µs in
contact with a wall). `reset()` costs 0.3 ms (the distance field to the goal).

### 10.2. Navigation stack

The map is not known in advance, the sensors have default noise, there are 200 episodes per row (each with its own
world), and the limit is 4000 steps (200 s). A contact does not end the episode. "Contact-free" means that the goal was
reached and the robot touched nothing during the whole episode; the pose error is the distance between the estimated and
true positions at the end of an episode, averaged over episodes.

**Static mazes** of 5 × 5 cells (7.2 × 7.2 m), 1.2 m corridors:

| Configuration | Goal reached | Contact-free | SPL | Pose error | Replans per episode |
| --- | --- | --- | --- | --- | --- |
| SLAM + Theta* + DWA (default) | 200/200 | 200/200 | 0.938 | 2.2 cm | 16.1 |
| A* with smoothing instead of Theta* | 200/200 | 200/200 | 0.948 | 2.2 cm | 14.8 |
| without the angle-of-incidence correction (section 7.3) | 198/200 | 198/200 | 0.930 | 2.1 cm | 17.6 |
| without scan matching | 156/200 | 156/200 | 0.742 | 18.9 cm | 25.8 |
| raw odometry (for comparison) | | | | 18.8 cm | |

Perception quality in the same runs. For each true wall surface cell that the robot observed (158 thousand cells per row),
the state of the map cell containing its center is checked. The world is static, so any object that the tracker considers
moving is false.

| Configuration | Wall cells occupied on the map | free (error) | Cycles with a false moving object |
| --- | --- | --- | --- |
| SLAM + Theta* + DWA (default) | 69.6% | 1.6% | 0.03% |
| A* with smoothing | 69.3% | 1.6% | 0.03% |
| without the angle-of-incidence correction | 66.6% | 3.4% | 0.16% |
| without scan matching | 60.9% | 19.1% | 26.7% |

The remaining wall cells are listed as unexplored on the map: the map grid is shifted relative to the world grid, and
reflections from a wall surface often fall into the neighboring map cell rather than the one containing the center of the
wall cell.

**With moving obstacles** (radius 0.2 m, speeds 0.2–0.5 m/s; they do not give way and do not push the robot). This table is for a
route that ignores moving objects (`--moving-weight 0`); the default route, which takes them into account, is covered below:

| World | Obstacles | Goal reached | Contact-free | Total contacts |
| --- | --- | --- | --- | --- |
| 9 × 9 m arena with stationary obstacles | 5 | 200/200 | 193/200 | 8 |
| Maze, 1.8 m corridors | 4 | 200/200 | 184/200 | 19 |
| Maze, 1.2 m corridors | 2 | 200/200 | 168/200 | 52 |
| Maze, 1.2 m corridors | 4 | 198/200 | 133/200 | 137 |
| Total | | 798/800 | 678/800 (84.8%) | 216 |

For each of the 216 contacts, it was recorded who was approaching and what the robot knew about the obstacle:

* in 214 cases, the robot's speed toward the obstacle was below 0.1 m/s (the mean robot speed at the moment of contact is
  0.02 m/s): the robot was standing still or backing away, and the obstacle drove into it;
* in all 216 cases, the obstacle had been in direct view for more than a second and was being tracked as moving;
* 5 contacts happened in the first three seconds of an episode, when the surrounding map has not been built yet and the
  tracker cannot distinguish an oncoming object from a wall;
* there were no wall contacts.

The cause of the contacts is therefore not perception but the geometry and the rules of the scene. In a 1.2 m corridor, the
robot and a disk (both 0.4 m in diameter) have 0.2 m of clearance to share, and an obstacle that does not give way cannot be
bypassed in a dead end or a narrow spot: the tight maze with four obstacles accounts for 137 of the 216 contacts, and they are
unevenly distributed, as a robot trapped in a dead end receives several contacts in a row. When the corridor is widened to
1.8 m, 92% of episodes are contact-free; in the open arena, 96.5%.

**Comparison of variants.** Three mechanisms were tested by turning them on and off on the same 800 episodes with moving
obstacles and on 600 episodes in static mazes (three stack configurations with scan matching). Each row is reproduced with the
given `roversim_nav_bench` option.

| Variant | Static: goal reached | Wall cells wrongly free | False moving object, cycles | With obstacles: contact-free | of these, contacts in the first 3 s |
| --- | --- | --- | --- | --- | --- |
| default | 598/600 | 1.6% | 0.03% | 678/800 | 5 |
| without hit memory (`--hit-memory 0`) | 593/600 | 2.8% | 0.19% | 690/800 | 5 |
| with the displacement rule (`--confirm-travel 0.15`) | 598/600 | 1.6% | 0.00% | 670/800 | 7 |
| with a startup pause (`--startup-time 1`) | | | | 682/800 | 2 |

What follows from this:

* Hit memory (section 7.1) does what it was introduced for: the map loses walls almost half as often (and this is visible in each
  of the three configurations), and there are 2 failures in static mazes instead of 7, or 0.3% versus 1.2%, a difference of 1.7
  standard errors, that is, on the edge of significance. In scenes with obstacles, there are 12 fewer contact-free episodes (1.5
  percentage points with a standard error of the difference of 1.8 percentage points). The difference is insignificant, but the
  direction is worth keeping in mind: a possible reason is that an obstacle seen in an area that has not been explored yet is
  indistinguishable from a wall and stays on the map longer.
* The displacement rule (section 8.4) removes false moving objects but does not help avoid real obstacles; it is off by default.
* The startup pause (section 8.6) reduces contacts in the first seconds of an episode but does not change the overall result; it is
  off by default.

**What did not help in tight passages.** In 44 contacts out of 51 (a sample of 60 episodes), the robot is standing still at the
moment of contact: DWA rejects escape trajectories because it "cannot stop in time" before the predicted contact, and only turning in
place remains. Three fixes were tested (they were not included in the code; the same 800 episodes):

| Fix | Contact-free | Contacts | Side effect |
| --- | --- | --- | --- |
| original variant | 678/800 | 216 | |
| consider a trajectory admissible if it is no worse than stopping (contact no earlier than for a stationary robot) | 682/800 | 234 | in 138 contacts the robot itself was approaching, the mean robot speed at contact is 0.38 m/s instead of 0.02; 20 wall contacts |
| under threat, call DWA instead of waiting for a route or backing up when stuck | 679/800 | 196 | none |
| "escape mode": if even the best trajectory has a contact, take the rejected trajectory with the latest contact | 687/800 | 213 | in 68 contacts the robot itself was approaching, the mean robot speed at contact is 0.24 m/s; 797/800 goals instead of 798 |

The share of contact-free episodes did not change in any of the cases: the best fix gives +9 episodes out of 800 with a standard error
of the difference of about 14. The first and third fixes merely turn "an obstacle drove into a stationary robot" into "a moving robot
ran into an obstacle", which is worse. The conclusion: in a passage where the obstacle takes up all the free space and does not give way,
the result is determined by the geometry, not by the local planner. Only the level above can improve it: a global route that takes moving
objects into account and moves into a side passage in advance or does not enter a dead end toward them.

**A route that takes moving objects into account.** Such a route is implemented in `GridPlanner::add_moving`. After the
cost map is built, the cells that a tracked moving object will occupy within the next 3 s (straight-line prediction, cut off at
a wall, radius $R_j + R + 0.1$ m) receive an addition to the cost multiplier: 20 at the object's current position, decreasing
linearly to 10 at the end of the prediction. The penalty is soft: it makes a detour preferable if there is one but never makes
the goal unreachable. A route whose nearest 3 m cross such a prediction is rebuilt at most every 0.25 s.

The setting was chosen on episodes 1001–1200 out of 10 variants (every one of them gave more contact-free episodes than the baseline there). The table
gives the result on episodes that were not used for the choice; episodes 1–200 are the ones used in the tables above.

| Episodes (four scenes × 200) | Contact-free without → with | Contacts without → with | Goals without → with |
| --- | --- | --- | --- |
| 1–200 | 678 → 711 | 216 → 150 | 798 → 796 |
| 2001–2200 | 679 → 704 | 221 → 169 | 795 → 793 |
| 3001–3200 | 689 → 696 | 214 → 186 | 793 → 794 |
| 4001–4200 | 704 → 719 | 166 → 127 | 794 → 794 |
| Total of 3200 | 2750 (85.9%) → 2830 (88.4%) | 817 → 632 | 3180 → 3177 |

The share of contact-free episodes grew by 2.5 percentage points with a standard error of the difference of about 0.8, and the
number of contacts dropped by 23%; the difference in goals reached is insignificant. By scene, on episodes 1–200, contact-free
episodes are 196/200 in the arena, 190/200 with 1.8 m corridors, and 179/200 and 146/200 in the tight maze with two and four
obstacles. In static mazes the default stack gives the same result as before; without scan matching, where the tracker sees many
false moving objects, the number of replans grows from 26 to 39 per episode and 155 goals are reached instead of 156. The
mechanism is on by default (`planner.moving_weight = 20`). All other measurements in this section, including the timing below,
were made without it and are reproduced with `--moving-weight 0`.

**Timing.** A navigator cycle takes 0.5 ms on average with a control period of 50 ms, a hundredfold time margin. Together with the
simulator step, the closed loop runs in 0.57 ms, almost 90 times faster than real time. Cost breakdown (mazes without moving obstacles,
24 thousand cycles):

| Component | Per call | Average per cycle |
| --- | --- | --- |
| Matching the scan to the map | 115 µs | 115 µs |
| Moving-object tracker (including the comparison of the scan with the map) | 7 µs | 7 µs |
| Integrating the scan into the map | 96 µs | 96 µs |
| DWA (distance field and 189 trajectories); called in 93% of cycles | 177 µs | 164 µs |
| Cost map; replanning once every 31 cycles on average | 0.67 ms | 22 µs |
| Theta*, 3900 expanded vertices on average | 3.2 ms | 104 µs |
| Sum of components | | 509 µs |

The remaining 11 µs are checking the route against the fresh map, choosing the local goal and preparing the local picture of obstacles.
The navigator contains no timing code of its own: `roversim_nav_bench` measures the stages on a "shadow" pipeline, separate instances of
SLAM, the tracker, the planner and DWA that receive the same inputs as the navigator.

### 10.3. Correctness checks

The tests of the core (40, `tests/test_core.cpp`) and the Python interface (19, `tests/test_python.py`) cover the items
below; `tests/test_tutorials.py` also runs the code of the three lessons:

| What is checked | Criterion |
| --- | --- |
| Kinematics | the trajectory matches the analytic arc to within $10^{-9}$ m |
| Dynamics | acceleration and top speed match the equations in section 3.2 |
| Wheel spin | on a slippery surface, the acceleration equals $(\mu - C_{rr})g$ and odometry overestimates the path |
| Collisions | wall penetration of at most $10^{-9}$ m during random driving; no false contacts at cell boundaries |
| Ray casting | agreement with brute force on 6400 random rays to within $10^{-9}$ m |
| Sensor noise | mean, standard deviation, dropout rate and quantization match the parameters |
| Determinism | bit-identical runs, including in a batch of environments and through shared memory |
| Occupancy map | the set of cells along a ray; agreement of the built map with the world (99.5% of free cells are correct); hit memory: a wall survives "free" observations, the trace of a passing object does not |
| Planners | paths are safe and close to the shortest; an unreachable goal is recognized |
| SLAM | a pose error below 6 cm after a long route with odometry drift above 10 cm |
| Tracker | objects are tracked more than 70% of the time, velocity error below 0.1 m/s; a stationary object returns to the map after 2.5 s |
| DWA | respect for the dynamic window, stopping before a wall, backing away from an oncoming obstacle; the margin to a wall is kept when a moving obstacle has touched the robot |
| Navigation as a whole | 8 out of 8 goals in unknown mazes without collisions; a goal outside the map is rejected |
| Interfaces | environment check with Gymnasium's tools; zero-copy views; exchange with a separate server process |

---

## 11. Limitations and future work

**Robot model.** The body is a circle, the center of mass is at the midpoint of the drive axle, and the weight is distributed equally between
the wheels and does not shift during acceleration. Walls are frictionless. Natural extensions: an offset center of mass and a caster wheel, a
rectangular body, friction against walls.

**Sensors.** The lidar takes a scan instantaneously; the distortion of a scan caused by the robot's motion during a revolution is not modeled.
Noise does not depend on the angle of incidence or reflectivity.

**SLAM.** There is no loop closure or global optimization; on long routes through new territory, the error grows slowly. Matching is local: if
the prediction error exceeds a few centimeters, it may not converge. The map has a fixed size (20 × 20 m by default, centered on the starting
point) and does not grow. A 5 cm cell is comparable to the pose error, so the map reproduces thin elements, the ends of 0.2 m thick walls, worst
of all: 1.6% of wall surface cells are wrongly listed as free. Extensions: correlative matching in a window, a pose graph, a scrolling map.

**Moving obstacles.** The tracker separates moving objects by comparing the scan with the map, so it needs "floor" that has already been explored:
in the first second after startup and in areas that have just opened up, a moving object is indistinguishable from a wall. Objects are assumed to
be compact (up to 1 m) and their motion to be in a straight line. The global planner only avoids their
predicted paths for the next 3 s and does not plan in time. Obstacles in the simulator do not give way, and in a passage where an obstacle takes up all the free space, contacts cannot be avoided: in a maze with 1.2 m
corridors and four obstacles, 73% of episodes are contact-free.

**Learning.** The policy has no memory and relies on the path hint; working without it requires a recurrent policy or a map in the observation. An
obstacle's velocity cannot be determined from a single scan; to avoid moving objects reliably, the previous scan should be added to the observation.

**Platform.** Shared memory uses POSIX and futex (Linux; polling on macOS). There is one controlling client per segment.

---

## 12. References

1. Stewart D. E., Trinkle J. C. An implicit time-stepping scheme for rigid body dynamics with inelastic collisions and Coulomb friction // International Journal for Numerical Methods in Engineering. 1996. Vol. 39. P. 2673–2691.
2. Catto E. Iterative dynamics with temporal coherence // Game Developers Conference. 2005.
3. Amanatides J., Woo A. A fast voxel traversal algorithm for ray tracing // Eurographics. 1987. P. 3–10.
4. Blackman D., Vigna S. Scrambled linear pseudorandom number generators // ACM Transactions on Mathematical Software. 2021. Vol. 47, no. 4.
5. Dial R. B. Algorithm 360: Shortest-path forest with topological ordering // Communications of the ACM. 1969. Vol. 12, no. 11. P. 632–633.
6. Ng A. Y., Harada D., Russell S. Policy invariance under reward transformations: theory and application to reward shaping // ICML. 1999. P. 278–287.
7. Anderson P. et al. On evaluation of embodied navigation agents // arXiv:1807.06757. 2018.
8. Thrun S., Burgard W., Fox D. Probabilistic Robotics. MIT Press, 2005.
9. Bresenham J. E. Algorithm for computer control of a digital plotter // IBM Systems Journal. 1965. Vol. 4, no. 1. P. 25–30.
10. Grisetti G., Stachniss C., Burgard W. Improved techniques for grid mapping with Rao-Blackwellized particle filters // IEEE Transactions on Robotics. 2007. Vol. 23, no. 1. P. 34–46.
11. Felzenszwalb P. F., Huttenlocher D. P. Distance transforms of sampled functions // Theory of Computing. 2012. Vol. 8. P. 415–428.
12. Nash A., Daniel K., Koenig S., Felner A. Theta*: any-angle path planning on grids // AAAI. 2007. P. 1177–1183.
13. Fox D., Burgard W., Thrun S. The dynamic window approach to collision avoidance // IEEE Robotics & Automation Magazine. 1997. Vol. 4, no. 1. P. 23–33.
14. Schulman J., Wolski F., Dhariwal P., Radford A., Klimov O. Proximal policy optimization algorithms // arXiv:1707.06347. 2017.
15. Schulman J., Moritz P., Levine S., Jordan M., Abbeel P. High-dimensional continuous control using generalized advantage estimation // ICLR. 2016.
16. Kohlbrecher S., von Stryk O., Meyer J., Klingauf U. A flexible and scalable SLAM system with full 3D motion estimation // IEEE SSRR. 2011.
17. Hart P. E., Nilsson N. J., Raphael B. A formal basis for the heuristic determination of minimum cost paths // IEEE Transactions on Systems Science and Cybernetics. 1968. Vol. 4, no. 2. P. 100–107.
