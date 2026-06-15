"""Evaluate the DETERMINISTIC MEAN policy of a drone_race checkpoint.

Training logs gates_passed from SAMPLED actions (sigma~0.2 motor noise);
deployment uses the mean. This measures the mean-policy gates_passed, which is
the number that actually matters. Forces eval_deterministic by setting
total_timesteps=0 (eval_deterministic = global_step >= total_timesteps).
"""
import glob
import sys
import pufferlib.pufferl as P
from pufferlib import _C

env = "drone_race"
ckpt_glob = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/drone_race/mzpdxtxr/*105119744.bin"
n_roll = int(sys.argv[2]) if len(sys.argv) > 2 else 30
sys.argv = [sys.argv[0]]  # load_config parses argv; clear our positional args first

args = P.load_config(env)
args["train"]["total_timesteps"] = 0  # force eval_deterministic (mean, no sampling)
pf = _C.create_pufferl(args)

ckpt = sorted(glob.glob(ckpt_glob))[-1]
_C.load_weights(pf, ckpt)
print(f"loaded {ckpt}")

for _ in range(n_roll):
    _C.rollouts(pf)

log = _C.eval_log(pf)
envd = log.get("env", {})
keys = ["gates_passed", "episode_length", "ground_collisions", "gate_collisions", "oob", "score", "episode_return"]
print(f"DETERMINISTIC MEAN eval ({n_roll} rollouts):")
for k in keys:
    if k in envd:
        print(f"  {k:18s} {envd[k]:.4f}")
_C.close(pf)
