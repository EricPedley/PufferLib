"""One training run from random weights, on the instance; its checkpoints flown on the lattice as they come.
    exp.py NAME STEPS [exe=puffer_scratch] [init=FILE.bin] [evals=8] [warm=STEPS] [x.ENVVAR=value ...] [section.key=value ...]
The defaults are the recipe of 12-30 (run YR1a): exp.py NAME 1.8e9, about 18 minutes on an RTX 4070 (not an RTX 50: setup.sh); at 9e8 the
laps are slower, the rest nearly as good. Over the first 60 % the gate narrows from 3 m to 0.85 m and the costs of a crash, of turning and of moving the motors grow to their full size; the
noise shrinks on a schedule and the learning rate falls 20 times. Seeds differ: train a few (base.seed=N), keep the best on ev.py.
More precise laps and yaw, a less quiet hover (run YT1b): x.TS_HOLD=4 x.TS_HOLD_OM=0.3 x.TS_MAN_YL=1 x.PUF_TV=0.3 env.gate_soft_end=0.8 base.seed=2
The best so far (run ZL1, 12-31; 1000M steps, 17 minutes; one seed): the recipe below with exe=puffer_sep, a critic of its own a task: 2 x 256, on the simulator's true state,
    nothing of it in the policy's network.  On the firmware it beats fm4 on every score.
The recipe of 12-31, 1000M steps, 10 minutes (run ZI1; what each part does: LAB.md): exp.py NAME 1e9 warm=2.5e8 exe=puffer_late x.TS_GATE_FLOOR=-3
    env.crash_penalty=32 env.gate_soft_end=0.6 x.TS_MAN_YS_END=0.04      (run ZH1, better laps, but the yaw may shake at the FC's delay: without exe=puffer_late)
-> /root/out/NAME/: config.json, train.jsonl (each update), evals.jsonl, policies, trajectory of the last evaluation, train.log"""
import glob, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ev import ev, R
os.chdir(R)
name, steps = sys.argv[1], int(float(sys.argv[2])); kv = dict(a.split("=", 1) for a in sys.argv[3:])
X = {"PUF_REWARD_CLIP": "50",       # the trainer clips rewards to +-1 without it
     "PUF_STD": "0.2:0.1", "PUF_LR_GEO": "1",      # the exploration noise's schedule (no entropy bonus); the learning rate falls geometrically
     "TS_GATE_FLOOR": "-1", "TS_COST_FROM": "0.19", "TS_W_TIME": "1", "TS_HOLD": "3", "TS_HOLD_SHARP": "0.25", "TS_HOLD_OM": "1", "TS_MAN_RP": "3", "TS_MAN_YS": "0.1",      # see tailsitter.cu
     "PUF_TV": "0.4"}               # the motors' smoothness: a cost on the mean action's steps, in the loss (algo.cu)
X.update({k[2:]: kv.pop(k) for k in list(kv) if k.startswith("x.")})      # x.NAME=value: the trainer's environment
warm = float(kv.pop("warm", 0)); X["TS_WARM"] = f"{warm:.0f}"          # every schedule stands at its start for this many steps, then runs over the rest
exe, init, ne = kv.pop("exe", "puffer_scratch"), kv.pop("init", None), int(kv.pop("evals", 8))
P = {"vec.total_agents": 4096, "vec.num_buffers": 1, "train.horizon": 128, "train.minibatch_size": 32768, "policy.hidden_size": 96, "policy.num_layers": 2,
     # the task: fm4's
     "env.course_mode": 0, "env.p_start_zero": 1, "env.ins": 1, "env.ins_scale": 2, "env.oracle": 0, "env.wind_est": 1, "env.wind_model": 1, "env.w20_max": 8,
     "env.wind_pow": 1, "env.ground": 1.5, "env.ground_max": 8, "env.ref_sync": 0, "env.max_steps": 5000, "env.dr_start": 1, "env.w_vel": 0, "env.w_att": 0, "env.w_act": 0, "env.w_rate": 0.0002,
     "env.w_alive": 3, "env.w_pos": 0.2, "env.crash_penalty": 16, "env.gate_soft_m": 3, "env.gate_soft_p": 0, "env.gate_soft_end": 0.85, "env.p_poly": 0.2, "env.p_dense": 0.8, "env.fin_v": 18, "env.w_da": 0.015, "env.w_da_pwm": 0, "env.w_dz_pwm": 0,
     "env.man_scale": 0.065, "env.man_w_du": 0.0381, "env.man_w_dd": 0,
     # PPO
     "train.learning_rate": 0.003, "train.min_lr_ratio": 0.05, "train.ent_coef": 0, "train.clip_coef": 0.2, "train.gamma": 0.9772, "train.gae_lambda": 0.9, "train.vf_coef": 0.2, "train.replay_ratio": 3.0}
P["env.gate_soft_ramp"] = int(0.6 * (steps - warm) * 2 / float(kv.get("vec.total_agents", P["vec.total_agents"])))      # (control steps: two to a policy step)
P.update({k: float(v) if v.replace(".", "").replace("e-", "").isdigit() else v for k, v in kv.items()})
O, CK = f"/root/out/{name}", f"/root/ck/{name}"; os.makedirs(O + "/policies")
B = int(P["vec.total_agents"] * P["train.horizon"]); every = max(1, int(steps / B / ne))
json.dump(dict(steps=steps, **{"x." + k: v for k, v in X.items()}, exe=exe, init=init, start=time.time(), **P), open(O + "/config.json", "w"), indent=1)
a = ["./" + exe, "train", f"--train.total_timesteps={steps // B * B}", f"--base.checkpoint_dir={CK}", f"--base.checkpoint_interval={every}", "--base.eval_episodes=0",
     *([f"--base.load_model_path={init}"] if init else []), *[f"--{k}={v:g}" if isinstance(v, float) else f"--{k}={v}" for k, v in P.items()]]
NO, H = 71, 96                                             # the policy's observation and width


def export(c, dst):
    """The checkpoint as the policy alone: without the critic (the file's end) and its columns of the encoder."""
    w = np.fromfile(c, "f4"); n = 62596
    if len(w) > n:
        no = NO + 40; w = np.concatenate([w[:H * no].reshape(H, no)[:, :NO].ravel(), w[H * no:]])
    w[:n].tofile(dst)


pr = subprocess.Popen(a, stdout=open(O + "/train.log", "w"), stderr=subprocess.STDOUT, env={**os.environ, "PUF_JSONL": O + "/train.jsonl", **X})
done = set()
while True:
    end = pr.poll() is not None
    cs = sorted((c for c in glob.glob(CK + "/**/*.bin", recursive=True) if c not in done), key=lambda c: int(os.path.basename(c)[:-4]))
    for c in cs:
        time.sleep(0.5); s = int(os.path.basename(c)[:-4]); dst = f"{O}/policies/{s // 10**6:05d}M.bin"; export(c, dst)
        t = time.time(); m = ev(dst, O + "/traj.txt")
        open(O + "/evals.jsonl", "a").write(json.dumps(dict(agent_steps=s, **{k: round(v, 4) for k, v in m.items()}, eval_s=round(time.time() - t, 1))) + "\n"); done.add(c)
    if end and not cs: break
    time.sleep(2)
open(O + "/END", "w").write(str(pr.returncode))
