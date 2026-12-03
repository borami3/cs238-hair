"""
mcts (POMCP style)

for each wash day, choose_action(belief) builds a fresh search tree :
1. sample a hidden hair state from the curr belief
2. pick actions down the tree with UCB1
3. expand new node when the simulation leaves tree
4. roll out w random policy
5. go back up w discount 

T, O, and R are passed in as args (currently using made up vals but got shape from doc / msgs)
"""

import math

import numpy as np

# node = state in search tree 
# keeps track of how many times it was visited, how many times each action was tried, & expected reward for each a 
class _Node:
    __slots__ = ("n", "n_a", "q_a", "children")

    def __init__(self, n_actions):
        self.n = 0
        self.n_a = np.zeros(n_actions, dtype=np.int64)
        self.q_a = np.zeros(n_actions)
        self.children = {} # (action, observation) -> next node 


class MCTS:
    def __init__(self, T, O, R, n_sims=500, c=2.0, depth=8, gamma=0.95,
                 horizon=26, seed=0):
        self.n_actions, self.n_states, _ = T.shape
        self.R = R
        self.n_sims = n_sims
        self.c = c                # exploration constant
        self.depth = depth        # planning depth in wash days
        self.gamma = gamma        # discount
        self.horizon = horizon    # total wash days 
        self.rng = np.random.default_rng(seed)
        self.t = 0                # wash days taken so far 
        # for fast sampling
        self._cum_T = np.cumsum(T, axis=2)
        self._cum_O = np.cumsum(O, axis=2)

    def reset(self):
        self.t = 0

    # returns weighted random sample 
    def _sample(self, cum_row):
        i = int(np.searchsorted(cum_row, self.rng.random(), side="right"))
        return min(i, len(cum_row) - 1)

    # given s & a, simulates next s, obs, and r
    def _generate(self, s, a):
        s2 = self._sample(self._cum_T[a, s])
        o = self._sample(self._cum_O[a, s2])
        return s2, o, self.R[s2, a]

    # random a every time 
    def _rollout(self, s, depth):
        total, discount = 0.0, 1.0
        for _ in range(depth):
            a = int(self.rng.integers(self.n_actions))
            s, _, r = self._generate(s, a)
            total += discount * r
            discount *= self.gamma
        return total

    # choose a, simulate, expand, go back up & learn 
    def _simulate(self, s, node, depth):
        if depth == 0:
            return 0.0

        untried = np.flatnonzero(node.n_a == 0)
        if len(untried) > 0:
            a = int(self.rng.choice(untried))
        else:
            bonus = self.c * np.sqrt(math.log(node.n) / node.n_a)
            a = int(np.argmax(node.q_a + bonus))

        s2, o, r = self._generate(s, a)
        child = node.children.get((a, o))
        if child is None:
            node.children[(a, o)] = _Node(self.n_actions) # expand
            ret = r + self.gamma * self._rollout(s2, depth - 1) # roll out
        else:
            ret = r + self.gamma * self._simulate(s2, child, depth - 1)

        node.n += 1 # back up
        node.n_a[a] += 1
        node.q_a[a] += (ret - node.q_a[a]) / node.n_a[a]
        return ret

    # actual a choice, not simulation 
    def choose_action(self, belief):
        remaining = max(1, self.horizon - self.t)
        depth = min(self.depth, remaining)
        self.t += 1

        root = _Node(self.n_actions)
        cum_belief = np.cumsum(belief)
        for _ in range(self.n_sims):
            s = self._sample(cum_belief) # sample a hidden state from the belief
            self._simulate(s, root, depth)
        return int(np.argmax(root.q_a))