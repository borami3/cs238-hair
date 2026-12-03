"""
the belief is a vector w len = 32 : belief[s] = probability the hair is in hidden state s.

each wash day predict & correct : 
1. push the belief through the transition table for the action taken.
   ex : predicted[s2] = sum_s  T[a, s, s2] * belief[s]
2. weight by how likely the reported observation is in each state.
   ex : new[s2] = O[a, s2, o] * predicted[s2], then divide by the total (normalize)

T and O are passed in as args (currently using made up vals but got shape from doc / msgs)
"""
import numpy as np

# give new belief after taking action and seeing observation 
def update_belief(belief, action, obs, T, O):
    predicted = belief @ T[action] # sum over s of belief[s] * T[a, s, s2]
    new_belief = O[action, :, obs] * predicted # weight by observation likelihood
    total = new_belief.sum()
    if total == 0:
        return predicted # fallback to avoid div by 0
    return new_belief / total

# var_index : 0 = M, 1 = P, 2 = D, 3 = B, 4 = Y (got from the doc) -> marginal(belief, 4) is the belief that porosity is high
def marginal(belief, var_index, n_vars=5):
    n_states = len(belief)
    shift = n_vars - 1 - var_index
    states = np.arange(n_states)
    bit_is_one = ((states >> shift) & 1) == 1
    return float(belief[bit_is_one].sum())