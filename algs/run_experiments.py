"""
runs every policy on every persona and saves results.

  python3 run_experiments.py --horizon 26 --seeds 30

per episode: the simulator holds the TRUE hidden state, the policy only sees the belief.
each wash day: policy picks action -> true state transitions (T) -> observation sampled (O)
-> reward (R) -> belief updated with Bayes rule (belief.py).
"""

import argparse
import csv
import os
import time

import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from belief import update_belief, marginal
from transitions import build_model, encode, decode, N_STATES, ACTION_NAMES
from personas import personas as PERSONA_TABLE   # Angela's persona table
from model import horizon as DEFAULT_HORIZON      # Angela's shared horizon
from policies import FixedRoutine, Greedy, RandomPolicy
from mcts import MCTS

# build persona list from Angela's table (everyone starts M=1, P=1, D=0, B=1; hair type + porosity vary)
PERSONAS = [
    {"name": f"P{r.persona} {r.hair_type} {'high' if r.Y else 'low'}", "hair_type": r.hair_type,
     "start": (int(r.M), int(r.P), int(r.D), int(r.B), int(r.Y)), "Y": int(r.Y)}
    for r in PERSONA_TABLE.itertuples()
]


def make_policies(T, O, R, horizon, seed, n_sims):
    return {
        "MCTS": MCTS(T, O, R, n_sims=n_sims, horizon=horizon, seed=seed),
        "Greedy": Greedy(T, R),
        "FixedRoutine": FixedRoutine(),
        "Random": RandomPolicy(T.shape[0], seed=seed),
    }


def run_episode(policy, persona, T, O, R, horizon, rng):
    s = encode(*persona["start"])
    belief = np.full(N_STATES, 1.0 / N_STATES)
    policy.reset()
    total, actions, por_belief, damage = 0.0, [], [marginal(belief, 4)], []
    for _ in range(horizon):
        a = policy.choose_action(belief)
        s = int(rng.choice(N_STATES, p=T[a, s]))
        o = int(rng.choice(O.shape[2], p=O[a, s]))
        total += R[s, a]
        belief = update_belief(belief, a, o, T, O)
        actions.append(a)
        por_belief.append(marginal(belief, 4))
        damage.append(decode(s)[2])
    return total, actions, por_belief, damage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n_sims", type=int, default=500)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, traj = [], {}
    start = time.time()
    for persona in PERSONAS:
        T, O, R = build_model(persona["hair_type"])
        for seed in range(args.seeds):
            policies = make_policies(T, O, R, args.horizon, seed, args.n_sims)
            for pname, policy in policies.items():
                rng = np.random.default_rng(1000 * seed + 7)  # same hair randomness for every policy
                total, actions, por, dmg = run_episode(policy, persona, T, O, R, args.horizon, rng)
                truth = persona["Y"]
                rows.append({
                    "persona": persona["name"], "hair_type": persona["hair_type"],
                    "porosity": truth, "policy": pname, "seed": seed,
                    "total_reward": round(total, 3),
                    "final_porosity_error": round(abs(por[-1] - truth), 3),
                    "frac_high_damage": round(float(np.mean(dmg)), 3),
                    **{f"n_{n.replace(' ', '_')}": actions.count(i) for i, n in enumerate(ACTION_NAMES)},
                })
                traj.setdefault((persona["name"], pname), []).append([abs(p - truth) for p in por])
        print(f"done {persona['name']}  ({time.time() - start:.0f}s)")

    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    np.save(os.path.join(args.out, "porosity_error_traj.npy"),
            {k: np.array(v) for k, v in traj.items()}, allow_pickle=True)
    print(f"saved {len(rows)} episodes to {args.out}/")


if __name__ == "__main__":
    main()
