import numpy as np
from itertools import product

# hidden states + order: moisture, protein, damage, buildup, porosity = y
# M: 0 = dehydrated, 1 = hydrated
# P: 0 = weak, 1 = strong
# D: 0 = low damage, 1 = high damage
# B: 0 = low buildup, 1 = high buildup
# Y: 0 = low porosity, 1 = high porosity
states = list(product([0, 1], repeat=5))

# wash day actions
actions = [
    "deep conditioning",
    "protein treatment",
    "clarifying treatment",
    "strand stretch test"
]

# observations: texture, breakage, definition
# hair texture: 0 = dry, 1 = smooth
# breakage: 0 = low, 1 = high
# definition: 0 = low, 1 = high
observations = list(product([0, 1], repeat=3))

n_states = len(states)
n_actions = len(actions)
n_obs = len(observations)

# we can change these if needed ? for pomdp struct
gamma = 0.95
horizon = 26  ## wash days

# uniform - initial belief
def initial_belief():
    return np.ones(n_states) / n_states

# structure
class POMDP:
    def __init__(self, T, O, R, gamma=gamma, horizon=horizon):
        self.S = states
        self.A = actions
        self.observations = observations

        self.T = np.asarray(T, dtype=float)
        self.O = np.asarray(O, dtype=float)
        self.R = np.asarray(R, dtype=float)

        self.gamma = gamma
        self.horizon = horizon