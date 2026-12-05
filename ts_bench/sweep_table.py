"""Summarize tailsitter runs: final C-env eval score, crash, rms, and the swept params.
    python ts_bench/sweep_table.py [--since RUN_ID]"""
import glob, json, os, sys
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
since = sys.argv[sys.argv.index("--since") + 1] if "--since" in sys.argv else "0"
rows = []
for f in sorted(glob.glob(f"{P}/logs/tailsitter/*.json")):
    rid = os.path.basename(f)[:-5]
    if rid < since:
        continue
    d = json.load(open(f))
    m = d["metrics"]
    g = lambda k: m.get(k, [float("nan")])[-1]
    t, e, p = d["train"], d["env"], d["policy"]
    rows.append((g("env/score"), rid, g("env/crash"), g("env/rms_err_survived"), g("agent_steps") / 1e6,
                 t["learning_rate"], t["gamma"], t["gae_lambda"], t["replay_ratio"], t["clip_coef"], t["ent_coef"],
                 t["horizon"], t["minibatch_size"], p["hidden_size"], p["num_layers"], e["w_alive"], e["pos_scale"],
                 e["w_da"], e["act_el"], e["act_pwm"], e["reward_scale"], e["dr_ramp_steps"]))
hdr = "score  run            crash rms_s  Msteps  lr      gamma  lam   rr   clip ent     hor  mb    hid L w_al  pos  w_da a_el a_pw rsc    ramp"
print(hdr)
for r in sorted(rows, reverse=True):
    print(f"{r[0]:6.3f} {r[1]} {r[2]:.3f} {r[3]:.3f} {r[4]:6.0f}  {r[5]:.4f} {r[6]:.4f} {r[7]:.3f} {r[8]:.2f} {r[9]:.2f} {r[10]:.1e} {r[11]:4d} {r[12]:5d} {r[13]:3d} {r[14]} "
          f"{r[15]:.2f} {r[16]:.2f} {r[17]:.2f} {r[18]:4.1f} {r[19]:.2f} {r[20]:.4f} {r[21]:.0f}")
