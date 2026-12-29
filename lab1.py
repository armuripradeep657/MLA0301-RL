import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque
import random

class CleaningRobotEnv(gym.Env):

    def __init__(self):
        super(CleaningRobotEnv, self).__init__()

        self.size = 5

        self.dirt = [(0, 3), (1, 4), (2, 1),
                     (3, 3), (4, 0)]

        self.obstacles = [(1, 1), (2, 3), (3, 1)]

        self.start = (0, 0)

        self.actions = {
            0: (-1, 0),  
            1: (1, 0),   
            2: (0, -1), 
            3: (0, 1)    
        }

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Discrete(
            25 * (2 ** len(self.dirt))
        )

        self.reset()

    def encode_state(self):
        position = self.robot[0] * 5 + self.robot[1]
        return position * (2 ** len(self.dirt)) + self.cleaned

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.robot = self.start
        self.cleaned = 0
        self.steps = 0

        return self.encode_state(), {}

    def step(self, action):

        dr, dc = self.actions[action]

        new_pos = (
            self.robot[0] + dr,
            self.robot[1] + dc
        )

        reward = -0.04

        if not (0 <= new_pos[0] < 5 and
                0 <= new_pos[1] < 5):
            reward = -1

        elif new_pos in self.obstacles:
            reward = -1

        else:
            self.robot = new_pos

            if self.robot in self.dirt:
                index = self.dirt.index(self.robot)
                bit = 1 << index

                if not (self.cleaned & bit):
                    self.cleaned |= bit
                    reward = 1

        self.steps += 1
        terminated = (
            self.cleaned == (1 << len(self.dirt)) - 1
        )

        if terminated:
            reward += 5

        truncated = self.steps >= 200

        return (
            self.encode_state(),
            reward,
            terminated,
            truncated,
            {}
        )

    def render(self):

        grid = [["." for _ in range(5)] for _ in range(5)]

        for r, c in self.obstacles:
            grid[r][c] = "#"

        for i, (r, c) in enumerate(self.dirt):
            if not (self.cleaned & (1 << i)):
                grid[r][c] = "D"

        r, c = self.robot
        grid[r][c] = "R"

        print("\nGrid:")

        for row in grid:
            print(" ".join(row))

        print()
def optimal_policy(env):

    initial = (0, 0, 0)
    queue = deque([(initial, [])])
    visited = {initial}

    goal = (1 << len(env.dirt)) - 1

    while queue:

        (r, c, mask), path = queue.popleft()

        if mask == goal:
            return path

        for action, (dr, dc) in env.actions.items():

            nr, nc = r + dr, c + dc

            if not (0 <= nr < 5 and 0 <= nc < 5):
                continue

            if (nr, nc) in env.obstacles:
                continue

            new_mask = mask

            if (nr, nc) in env.dirt:
                index = env.dirt.index((nr, nc))
                new_mask |= (1 << index)

            state = (nr, nc, new_mask)

            if state not in visited:
                visited.add(state)
                queue.append((state, path + [action]))

    return []
def greedy_policy(env):

    r, c = env.robot
    remaining = [
        pos for i, pos in enumerate(env.dirt)
        if not (env.cleaned & (1 << i))
    ]

    if not remaining:
        return None
    queue = deque([((r, c), [])])
    visited = {(r, c)}

    while queue:

        pos, path = queue.popleft()

        if pos in remaining and path:
            return path[0]

        for action, (dr, dc) in env.actions.items():

            nr = pos[0] + dr
            nc = pos[1] + dc
            new_pos = (nr, nc)

            if not (0 <= nr < 5 and 0 <= nc < 5):
                continue

            if new_pos in env.obstacles or new_pos in visited:
                continue

            visited.add(new_pos)
            queue.append((new_pos, path + [action]))

    return None
def simulate(policy_name):

    env = CleaningRobotEnv()

    state, _ = env.reset()

    total_reward = 0
    terminated = False
    truncated = False

    print("\nPolicy:", policy_name)
    env.render()

    if policy_name == "Optimal":
        actions = optimal_policy(env)
        action_queue = deque(actions)

    while not terminated and not truncated:

        if policy_name == "Random":
            action = random.randint(0, 3)

        elif policy_name == "Greedy":
            action = greedy_policy(env)

            if action is None:
                break

        else:
            if not action_queue:
                break

            action = action_queue.popleft()

        state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward

        env.render()

    print("Total Steps:", env.steps)
    print("Total Reward:", round(total_reward, 2))
    print("Dirt Cleaned:",
          bin(env.cleaned).count("1"), "/", len(env.dirt))

    if terminated:
        print("Result: All dirt cleaned successfully!")
    else:
        print("Result: Cleaning incomplete.")
if __name__ == "__main__":

    print("AUTONOMOUS CLEANING ROBOT")
    print("5 x 5 Grid Environment")

    simulate("Random")
    simulate("Greedy")
    simulate("Optimal")
