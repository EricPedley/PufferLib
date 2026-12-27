"""fm2 (finetune.py's r10: a smooth hover, but slow and loose through the gates) trained on courses like the flown
missions': gates 4-12 m apart (GATE_P_DENSE) and more standing starts.  fm2 took 14.3 s for the mission's course and
10.1 s with every other gate left out; longer training on the old courses stalled at the first gate.
Scored on that course, from a standing hover (gate_cpu), besides the trainer's own numbers.
    python3 finetune2.py 0 STEPS_EACH FINAL_STEPS 0 HOURS      (job.sh with JOB_PY=finetune2.py)"""
import os, re, shutil, subprocess, sys
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint")
import run as J
from concurrent.futures import ThreadPoolExecutor
EACH, FINAL = int(float(sys.argv[2])), int(float(sys.argv[3]))
L = J.R + "/ts_logs/joint/"; FM1, FM2 = L + "policy_fm1.bin", L + "policy_fm2.bin"
TRAIN, EVAL = "puffer_raw", "puffer_hold"
RUNS = {"d10": 0.1, "d05": 0.05}                     # the motors' weight on the raw output, both from fm2
P = {"train.learning_rate": 0.0015, "train.ent_coef": 0.0, "train.clip_coef": 0.239, "train.gamma": 0.9772, "train.replay_ratio": 3.72,
     "env.man_w_bc": 0.003, "env.man_w_du": 0.0381, "env.w_da": 0.01, "env.w_da_pwm": 0.0, "env.man_scale": 0.00829, **J.FIXED}
S = J.S


def lap(ck, ne=40, jobs=8):
    """The mission's course from a hover: half on the nominal airframe, half randomized."""
    def one(k):
        o = subprocess.run(["/root/gate_cpu", ck, J.R + "/ts_cloud/joint/course_lap.f64", "19", "1", str(ne), "4", str(k % 2), "1"],
                           env={**os.environ, "SEED": str(100 + k)}, capture_output=True, text=True).stdout
        m = re.search(r"finished +(\d+)/\d+ in +([\d.]+) s \| crashed (\d+) \| gates/ep ([\d.]+), good (\d+)%, mean miss ([\d.]+) \| hold: at full (\d+)%, ([\d.]+) m", o)
        return [float(x) for x in m.groups()]
    with ThreadPoolExecutor(jobs) as ex:
        r = list(ex.map(one, range(jobs)))
    n = len(r); a = [sum(x[i] for x in r) / n for i in range(8)]
    return dict(fin=a[0] / ne, t=a[1], crash=a[2] / ne, good=a[4] / 100, miss=a[5], full=a[6] / 100, off=a[7])


def total(m):
    c = m["lap"]
    return 2 * c["fin"] - c["crash"] - 0.08 * c["t"] - 0.6 * c["miss"] - 0.5 * c["full"] - 0.1 * c["off"] \
        - m["acro_err_dps"] / 100 - 0.3 * m["acro_crash_min"] - 0.05 * m["hold_dpwm"]


def ev(name, ck):
    if name not in S["evals"]:
        m = J.evaluate(ck, exe=EVAL); m["lap"] = c = lap(ck); S["evals"][name] = m; J.save()
        J.say(f"{name}: sel {total(m):.3f} | mission: finished {c['fin']:.0%} in {c['t']:.1f} s, crashed {c['crash']:.0%}, miss {c['miss']:.2f}, "
              f"full {c['full']:.0%}, {c['off']:.1f} m | hold |dPWM| {m['hold_dpwm']:.2f}/s | " + J.fmt(m))
    return S["evals"][name]


def main():
    os.makedirs(J.OUT + "/policies", exist_ok=True)
    ev("fm1", FM1); ev("fm2", FM2)
    c = []
    for tag, w in RUNS.items():
        dst = f"{J.OUT}/policies/{tag}.bin"
        if tag not in S["evals"]:
            J.train(tag, {**P, "env.w_dz_pwm": w}, FM2, EACH, exe=TRAIN)
        c.append((total(ev(tag, dst)), tag, dst))
    _, tag, ck = max(c)
    if not S["final"]:
        n = int(min(FINAL, max(J.LEFT() - 420, 0) * 0.95e6))
        cand = [(t, d) for t, _, d in c]
        if n > 1e8:
            J.say(f"final run: {n / 1e9:.2f}B steps from {tag}")
            J.train("final", {**P, "env.w_dz_pwm": RUNS[tag], "train.learning_rate": 0.001}, ck, n, exe=TRAIN)
            mid = sorted(os.path.join(d, x) for d, _, fs in os.walk(J.CK + "/final") for x in fs)
            for q in (0.25, 0.5, 0.75, 1.0):
                name = f"final_{int(q * 100)}pct"; dst = f"{J.OUT}/policies/{name}.bin"; shutil.copy(mid[int(q * (len(mid) - 1))], dst)
                cand.append((total(ev(name, dst)), dst))
        t, d = max(cand)
        shutil.copy(d, J.OUT + "/best.bin"); S["final"] = dict(ck=d, sel=t); J.save(); J.say(f"BEST {os.path.basename(d)}: sel {t:.3f}")
    J.say("done")


main()
