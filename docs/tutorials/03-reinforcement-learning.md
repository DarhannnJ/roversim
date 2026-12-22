# Lesson 3. Set up a reinforcement learning task

Instead of writing the controller by hand, you can train it. This lesson shows the environment,
measures two baseline policies and prepares fast batched simulation.

## The environment

```python
import math

import numpy as np

import roversim as rs
from roversim import obs

env = rs.RoverEnv("maze", {"lidar.num_rays": 90})
observation, info = env.reset(seed=0)
print("lidar:", observation["lidar"].shape, "proprio:", observation["proprio"].shape)
print("actions:", env.action_space)
```

An action is a pair of numbers in $[-1, 1]$: linear and angular velocity as a fraction of the
maximum. The reward is the progress along the shortest path to the goal, minus a small penalty
per step and a large one for a collision, plus a bonus at the goal.

## Baselines

Always measure simple policies first: a trained one is only good if it beats them. The random
policy ignores the observation. The second one follows the path hint, the direction of the
shortest path, which is part of `proprio`:

```python
rng = np.random.default_rng(0)

def random_policy(observation):
    return rng.uniform(-1.0, 1.0, size=2)

def follow_hint(observation):
    proprio = observation["proprio"]
    bearing = math.atan2(proprio[obs.PATH_SIN], proprio[obs.PATH_COS])
    speed = 0.4 * max(0.0, math.cos(bearing)) if abs(bearing) < 0.7 else 0.0
    return np.array([speed, np.clip(0.4 * bearing, -0.4, 0.4)])

def evaluate(policy, episodes=10):
    successes, returns = 0, []
    for episode in range(episodes):
        observation, info = env.reset(seed=episode)
        total, done = 0.0, False
        while not done:
            observation, reward, terminated, truncated, info = env.step(policy(observation))
            total += reward
            done = terminated or truncated
        successes += info["is_success"]
        returns.append(total)
    return successes / episodes, float(np.mean(returns))

random_score = evaluate(random_policy)
hint_score = evaluate(follow_hint)
print(f"random:      success {random_score[0]:.0%}, mean return {random_score[1]:.1f}")
print(f"follow hint: success {hint_score[0]:.0%}, mean return {hint_score[1]:.1f}")
```

## Many environments at once

Policy gradient methods need millions of steps. `RoverVecEnv` steps many environments in
parallel and restarts finished episodes by itself:

```python
batch = rs.RoverVecEnv(64, world="maze", num_worlds=8, config={"lidar.num_rays": 90})
observation, _ = batch.reset(seed=0)
finished = 0
for _ in range(100):
    actions = rng.uniform(-1.0, 1.0, size=(64, 2))
    observation, reward, terminated, truncated, info = batch.step(actions)
    finished += int((terminated | truncated).sum())
print("batch observation:", observation["lidar"].shape, "episodes finished:", finished)
```

The arrays are views of the simulator's memory. Copy them before storing them in a replay or
rollout buffer.

## Train a policy

The repository contains a complete PPO implementation in [`rl/`](../../rl). A short run shows
whether learning works; the full one takes 4 million steps:

```bash
python rl/train_ppo.py --total-steps 500000 --save my_policy.pt
```

```bash
python rl/evaluate.py my_policy.pt --episodes 200
```

## Exercises

1. Remove the hint with `{"task.path_hint": False}`. Why does `follow_hint` now fail in mazes?
2. Increase `task.collision_penalty` and train again. Does the policy become safer or just slower?
3. Give the policy two scans taken some time apart, so that it can see motion, and train it with
   `--obstacles 2`. Section 9.3 of the [technical description](../TECHNICAL.md) explains why one
   scan is not enough.
