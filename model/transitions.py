"""
builds the POMDP model arrays that belief.py, policies.py and mcts.py expect:

  T[a, s, s2]  shape (4, 32, 32)  P(next state s2 | state s, action a)
  O[a, s2, o]  shape (4, 32, 8)   P(observation o | new state s2, action a)
  R[s2, a]     shape (32, 4)      reward for landing in s2 after action a

state encoding (same bit order as marginal() in belief.py, moisture = highest bit):
  s = 16*M + 8*P + 4*D + 2*B + Y
  M moisture  0 = dehydrated, 1 = hydrated
  P protein   0 = weak,       1 = strong
  D damage    0 = low,        1 = high
  B buildup   0 = low,        1 = high
  Y porosity  0 = low,        1 = high   (never changes)

actions: 0 deep condition, 1 protein treatment, 2 clarify, 3 strand stretch test

observation encoding (8 outcomes):
  o = 4*texture + 2*breakage + definition
  texture     0 = not smooth (dry, stiff or coated),  1 = smooth
  breakage    0 = low,  1 = high
  definition  0 = low,  1 = high

humidity is fixed (65%) so it does not appear here.
every number lives in PARAMS so it is easy to change and to sweep in the sensitivity analysis.
directions come from the literature, exact values are ASSUMED.
"""

import numpy as np

N_VARS = 5
N_STATES = 2 ** N_VARS
N_ACTIONS = 4
N_OBS = 8

DEEP_CONDITION, PROTEIN, CLARIFY, STRETCH_TEST = 0, 1, 2, 3
ACTION_NAMES = ["deep condition", "protein treatment", "clarify", "stretch test"]
HAIR_TYPES = ["4A", "4B", "4C"]

PARAMS = {
    # ---------- transitions ----------
    # moisture: chance hydrated hair dries out by next wash day (high porosity loses water faster)
    "dry_rate": {0: 0.20, 1: 0.40},          # by porosity
    "clarify_extra_dry": 0.20,                # clarifying strips moisture
    # deep conditioning: chance dehydrated hair becomes hydrated (low porosity absorbs less)
    "dc_gain": {0: 0.55, 1: 0.85},            # by porosity
    "buildup_blocks": 0.60,                   # multiplier on dc_gain when buildup is high
    "natural_hydrate": 0.05,                  # dehydrated hair recovering with no deep condition
    # protein
    "protein_decay": 0.15,                    # strong protein weakening between wash days
    "protein_gain": 0.80,                     # weak -> strong after a protein treatment
    # damage (does not heal easily)
    "damage_base": 0.05,
    "damage_dry": 0.15,                       # added if hair is dehydrated
    "damage_weak": 0.10,                      # added if protein is weak
    "damage_overload": 0.25,                  # added if protein treatment on already-strong hair
    "damage_recover": 0.10,                   # high -> low only when hair is hydrated AND strong
    # buildup
    "buildup_add": {DEEP_CONDITION: 0.40, PROTEIN: 0.30, CLARIFY: 0.0, STRETCH_TEST: 0.15},
    "buildup_stay": 0.95,                     # high buildup stays high unless clarified
    "clarify_remove": 0.90,                   # high -> low after clarifying

    # ---------- observations ----------
    # P(texture = smooth | M, B). buildup coats hair: it can feel stiff when hydrated
    # or slick/"moisturized" when dry, so texture is close to a coin flip when buildup is high
    "p_smooth": {(1, 0): 0.80, (1, 1): 0.55, (0, 0): 0.25, (0, 1): 0.45},
    # P(breakage = high | D, P) for normal wash days and for the stretch test (more accurate)
    "p_break": {(1, 0): 0.80, (1, 1): 0.70, (0, 0): 0.45, (0, 1): 0.15},
    "p_break_stretch": {(1, 0): 0.95, (1, 1): 0.90, (0, 0): 0.75, (0, 1): 0.05},
    # tighter coils are more fragile -> more breakage reported
    "break_shift": {"4A": 0.00, "4B": 0.05, "4C": 0.10},
    # shrinkage hides definition -> definition reports are less reliable for tighter coils
    "def_accuracy": {"4A": 0.80, "4B": 0.70, "4C": 0.60},

    # ---------- rewards ----------
    "r_hydrated": 1.0,
    "r_strong": 1.0,
    "r_damage": -2.0,
    "r_buildup": -0.5,
    "action_cost": {DEEP_CONDITION: 0.10, PROTEIN: 0.15, CLARIFY: 0.10, STRETCH_TEST: 0.05},
}


def encode(M, P, D, B, Y):
    return 16 * M + 8 * P + 4 * D + 2 * B + Y


def decode(s):
    return (s >> 4) & 1, (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1


def _bern(p1):
    """[P(var = 0), P(var = 1)]"""
    p1 = min(max(p1, 0.0), 1.0)
    return np.array([1.0 - p1, p1])


def build_T(params=PARAMS):
    p = params
    T = np.zeros((N_ACTIONS, N_STATES, N_STATES))
    for a in range(N_ACTIONS):
        for s in range(N_STATES):
            M, P, D, B, Y = decode(s)

            # moisture
            dry = p["dry_rate"][Y] + (p["clarify_extra_dry"] if a == CLARIFY else 0.0)
            if a == DEEP_CONDITION:
                gain = p["dc_gain"][Y] * (p["buildup_blocks"] if B == 1 else 1.0)
            else:
                gain = p["natural_hydrate"]
            # hydrated hair stays hydrated unless it dries out and isn't re-hydrated
            pM = 1 - dry * (1 - gain) if M == 1 else gain

            # protein
            if a == PROTEIN:
                pP = 1.0 if P == 1 else p["protein_gain"]
            else:
                pP = (1 - p["protein_decay"]) if P == 1 else 0.0

            # damage
            if D == 1:
                pD = 1 - (p["damage_recover"] if (M == 1 and P == 1) else 0.0)
            else:
                pD = p["damage_base"]
                pD += p["damage_dry"] if M == 0 else 0.0
                pD += p["damage_weak"] if P == 0 else 0.0
                pD += p["damage_overload"] if (a == PROTEIN and P == 1) else 0.0

            # buildup
            if a == CLARIFY:
                pB = (1 - p["clarify_remove"]) if B == 1 else 0.0
            else:
                pB = p["buildup_stay"] if B == 1 else p["buildup_add"][a]

            # factored: next state is product of independent per-variable distributions
            dist = np.einsum("i,j,k,l->ijkl", _bern(pM), _bern(pP), _bern(pD), _bern(pB))
            for M2 in (0, 1):
                for P2 in (0, 1):
                    for D2 in (0, 1):
                        for B2 in (0, 1):
                            T[a, s, encode(M2, P2, D2, B2, Y)] = dist[M2, P2, D2, B2]
    return T


def build_O(hair_type="4B", params=PARAMS):
    p = params
    O = np.zeros((N_ACTIONS, N_STATES, N_OBS))
    acc = p["def_accuracy"][hair_type]
    for a in range(N_ACTIONS):
        for s2 in range(N_STATES):
            M, P, D, B, Y = decode(s2)
            texture = _bern(p["p_smooth"][(M, B)])
            table = p["p_break_stretch"] if a == STRETCH_TEST else p["p_break"]
            breakage = _bern(table[(D, P)] + p["break_shift"][hair_type])
            if M == 1 and B == 0:
                p_def = acc
            elif M == 1 and B == 1:
                p_def = 0.5          # buildup weighs curls down, definition is a coin flip
            else:
                p_def = 1 - acc
            definition = _bern(p_def)
            dist = np.einsum("i,j,k->ijk", texture, breakage, definition)
            for t in (0, 1):
                for b in (0, 1):
                    for d in (0, 1):
                        O[a, s2, 4 * t + 2 * b + d] = dist[t, b, d]
    return O


def build_R(params=PARAMS):
    p = params
    R = np.zeros((N_STATES, N_ACTIONS))
    for s2 in range(N_STATES):
        M, P, D, B, Y = decode(s2)
        base = (p["r_hydrated"] * M + p["r_strong"] * P
                + p["r_damage"] * D + p["r_buildup"] * B)
        for a in range(N_ACTIONS):
            R[s2, a] = base - p["action_cost"][a]
    return R


def build_model(hair_type="4B", params=PARAMS):
    T, O, R = build_T(params), build_O(hair_type, params), build_R(params)
    assert np.allclose(T.sum(axis=2), 1.0), "every T row must sum to 1"
    assert np.allclose(O.sum(axis=2), 1.0), "every O row must sum to 1"
    return T, O, R


if __name__ == "__main__":
    for ht in HAIR_TYPES:
        T, O, R = build_model(ht)
    print("T", T.shape, "O", O.shape, "R", R.shape, "- all rows sum to 1")
