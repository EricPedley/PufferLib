"""Which hover does the reward prefer?  The same training-noise evaluation of fm1 and of fm1 with its motor outputs
halved (a calm hover), under the old action-rate cost and the new one."""
import os, subprocess, sys
sys.argv = ["run.py", "0", "1e9", "1e9", "0", "1"]; os.environ["JOINT_OUT"] = "/root/tout"; os.makedirs("/root/tout", exist_ok=True)
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint"); import run as J
for lab, exe, kw in (("old cost 0.0056", "puffer_joint", dict(w_da=.00556, w_da_pwm=-1)), ("tanh cost 0.1", "puffer_hold", dict(w_da=.01, w_da_pwm=.1)),
                     ("raw 0", "puffer_raw", dict(w_da=.01, w_da_pwm=0)), ("raw 0.3", "puffer_raw", dict(w_da=.01, w_da_pwm=0, w_dz_pwm=.3)),
                     ("raw 0.1", "puffer_raw", dict(w_da=.01, w_da_pwm=0, w_dz_pwm=.1))):
    for ck in ("policy_fm1", "policy_fm1_half"):
        r = subprocess.run(["./" + exe, "eval", f"{J.R}/ts_logs/joint/{ck}.bin", "--headless", *J.COMMON, "--vec.total_agents=4096", "--base.eval_agents=4096",
                            "--base.eval_episodes=4096", *[f"--env.{k}={v}" for k, v in kw.items()]], capture_output=True, text=True)
        m = {l.split("=")[0][5:]: float(l.split("=")[1]) for l in r.stdout.splitlines() if l.startswith("EVAL ")}
        print(f"{lab:16s} {ck:16s}", {k: round(m[k], 3) for k in ("episode_return", "gate_score", "acro_score", "hold_full", "hold_dist", "hold_dz2")} if m else r.stderr[-300:], flush=True)
