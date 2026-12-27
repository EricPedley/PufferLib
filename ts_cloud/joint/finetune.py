"""The fine-tune of fm1 against its bang-bang hover, on the instance: an action-rate cost of the motors' own, with a
hover score on the finish that pays for being close and slow (GATE_HOLD_SHARP, off in fm1's recipe) and starts at the
finish; short runs from fm1, scored noise-free with the hover's quality; the best continued.
Tried first (2026-12-26), the cost on the action, the sample's tanh (env.w_da_pwm 0.1): full throttle 92 % of the
hold; with the hover score 74-81 %; with hardly any entropy bonus 55-59 %, the noise collapsed.  Why: the exploration
noise itself then cost 7.2 a second at mid throttle and 0.13 at full (noise 0.44) against at most 1 a second for
hovering: PPO was paid to saturate.  Now on the raw output (env.w_dz_pwm), where the noise costs the same everywhere,
and the noise is fixed (PUF_FIXED_LOGSTD).
    python3 finetune.py 0 STEPS_EACH FINAL_STEPS 0 HOURS      (job.sh with JOB_PY=finetune.py)"""
import os, shutil, sys
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint")
import run as J
EACH, FINAL = int(float(sys.argv[2])), int(float(sys.argv[3]))
FM1 = J.R + "/ts_logs/joint/policy_fm1.bin"
TRAIN, EVAL = "puffer_raw", "puffer_hold"            # (the evaluation sets the noise to 0, which puffer_raw ignores)
RUNS = {"r10": 0.1, "r30": 0.3}                      # the motors' weight on the raw output
# fm1's own settings (trial 71) otherwise; the elevons' action-rate cost about twice it
P = {"train.learning_rate": 0.0015, "train.ent_coef": 0.0, "train.clip_coef": 0.239, "train.gamma": 0.9772, "train.replay_ratio": 3.72,
     "env.man_w_bc": 0.003, "env.man_w_du": 0.0381, "env.w_da": 0.01, "env.w_da_pwm": 0.0, "env.man_scale": 0.00829, **J.FIXED}
S = J.S
# the task, less the hover's motor activity and distance
total = lambda m: m["total"] - 0.5 * m["hold_full"] - 0.1 * m["hold_dpwm"] - 0.2 * min(m["hold_dist"], 5.0)


def fmt(m):
    return (f"sel {total(m):.3f} | hold: full throttle {m['hold_full']:.0%}, |dPWM| {m['hold_dpwm']:.2f}/s, {m['hold_dist']:.2f} m off | " + J.fmt(m))


def ev(name, ck):
    if name not in S["evals"]:
        S["evals"][name] = J.evaluate(ck, exe=EVAL); J.save(); J.say(f"{name}: {fmt(S['evals'][name])}")
    return S["evals"][name]


def main():
    os.makedirs(J.OUT + "/policies", exist_ok=True)
    ev("jF3", J.INIT); ev("fm1", FM1); ev("fm1_half", J.R + "/ts_logs/joint/policy_fm1_half.bin")
    c = []
    for tag, w in RUNS.items():
        dst = f"{J.OUT}/policies/{tag}.bin"
        if tag not in S["evals"]:
            J.train(tag, {**P, "env.w_dz_pwm": w}, FM1, EACH, exe=TRAIN)
        c.append((total(ev(tag, dst)), tag, dst))
    _, tag, ck = max(c)
    if not S["final"]:
        n = int(min(FINAL, max(J.LEFT() - 600, 0) * 0.95e6))
        cand = [(t, d) for t, _, d in c]
        if n > 1e8:
            J.say(f"final run: {n / 1e9:.2f}B steps from {tag}")
            J.train("final", {**P, "env.w_dz_pwm": RUNS[tag], "train.learning_rate": 0.001}, ck, n, exe=TRAIN)
            mid = sorted(os.path.join(d, x) for d, _, fs in os.walk(J.CK + "/final") for x in fs)
            for q in (0.5, 0.75, 1.0):
                name = f"final_{int(q * 100)}pct"; dst = f"{J.OUT}/policies/{name}.bin"; shutil.copy(mid[int(q * (len(mid) - 1))], dst)
                cand.append((total(ev(name, dst)), dst))
        best = [(J.evaluate(d, agents=8192, episodes=12288, exe=EVAL), d) for _, d in sorted(cand)[-2:]]
        m, d = max(best, key=lambda x: total(x[0]))
        shutil.copy(d, J.OUT + "/best.bin"); S["final"] = dict(m=m, ck=d); J.save(); J.say(f"BEST {os.path.basename(d)}: {fmt(m)}")
    J.say("done")


main()
