"""Roll out the DETERMINISTIC MEAN drone_race policy and log env-0 trajectory.

c_render(env0) sets g_log_env + opens DR_TRAJ_LOG; c_step then writes per-step
rows for env 0 (forced pad-start, full-scale track). total_timesteps=0 forces
eval_deterministic (mean action, no sampling).
"""
import glob
import sys
import pufferlib.pufferl as P
from pufferlib import _C

ckpt_glob = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/drone_race/u8t560us/*299892736.bin"
n_roll = int(sys.argv[2]) if len(sys.argv) > 2 else 40
sys.argv = [sys.argv[0]]

args = P.load_config("drone_race")
args["train"]["total_timesteps"] = 0
pf = _C.create_pufferl(args)

ckpt = sorted(glob.glob(ckpt_glob))[-1]
_C.load_weights(pf, ckpt)
print(f"loaded {ckpt}", flush=True)

for i in range(n_roll):
    _C.render(pf, 0)      # sets g_log_env + opens log file (env 0)
    _C.rollouts(pf)       # steps; c_step writes trajectory rows for env 0

log = _C.eval_log(pf)
envd = log.get("env", {})
for k in ["gates_passed", "episode_length", "ground_collisions", "gate_collisions", "oob"]:
    if k in envd:
        print(f"  {k:18s} {envd[k]:.4f}", flush=True)
_C.close(pf)
