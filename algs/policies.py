"""
basline policies & any policy can be plugged into the experiement runner (same interface)

T and R are passed in as args (currently using made up vals but got shape from doc / msgs)
"""

import numpy as np

# ignores feedback & j loops through deep condtion, protien, deep condition, clarify (hardcoded & random, can be changed to whatever)
class FixedRoutine:
    def __init__(self, cycle=(0, 1, 0, 2)):
        self.cycle = list(cycle)
        self.t = 0

    # call policy.reset() at start of simulated run   
    def reset(self):
        self.t = 0
        
    # policy.choose_action(belief) returns an action index 
    def choose_action(self, belief=None):
        action = self.cycle[self.t % len(self.cycle)]
        self.t += 1
        return action

# picks action w best reward for the next wash day 
class Greedy:
    def __init__(self, T, R):
        # expected_reward[a, s] = sum_s2 T[a, s, s2] * R[s2, a]
        n_actions = T.shape[0]
        self.expected_reward = np.stack(
            [T[a] @ R[:, a] for a in range(n_actions)]
        )

    def reset(self):
        pass

    def choose_action(self, belief):
        values = self.expected_reward @ belief  # one val per action
        return int(np.argmax(values))

# literally j random 
class RandomPolicy:
    def __init__(self, n_actions, seed=0):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def choose_action(self, belief=None):
        return int(self.rng.integers(self.n_actions))