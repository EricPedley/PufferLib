"""fm3 trained to fly low and tight: thrust 0.68-1.5x (TS_DR_THRUST: fm3 settled up to 1-2 m low or high when the hover
throttle was not the model's), the ground 2.5-12 m below the lowest gate instead of 6-50 (GATE_GROUND_LOW), a sharper
hold, and gates that earn only within gate_bonus_m of the centre.  Scored on the mission's course with the ground 4 m
below it, on weak, nominal and strong thrust and on randomized airframes.
    python3 finetune3.py 0 STEPS_EACH FINAL_STEPS 0 HOURS      (job.sh with JOB_PY=finetune3.py; setup.sh with LOW=1 SHARP=0.5f)"""
import os, re, shutil, subprocess, sys
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint")
import run as J
from concurrent.futures import ThreadPoolExecutor
EACH, FINAL = int(float(sys.argv[2])), int(float(sys.argv[3]))
L = J.R + "/ts_logs/joint/"; FM1, FM3 = L + "policy_fm1.bin", L + "policy_fm3.bin"
TRAIN, EVAL = "puffer_raw", "puffer_hold"
J.COMMON = [x for x in J.COMMON if not x.startswith("--env.ground")] + ["--env.ground=2.5", "--env.ground_max=12.0"]
RUNS = {"b20": 2.0, "b12": 1.2, "b08": 0.8}          # gate_bonus_m, all from fm3
P = {"train.learning_rate": 0.0015, "train.ent_coef": 0.0, "train.clip_coef": 0.239, "train.gamma": 0.9772, "train.replay_ratio": 3.72,
     "env.man_w_bc": 0.003, "env.man_w_du": 0.0381, "env.w_da": 0.01, "env.w_da_pwm": 0.0, "env.w_dz_pwm": 0.1, "env.man_scale": 0.00829, **J.FIXED}
S = J.S
CASES = [("0", "0.7"), ("0", "1"), ("0", "1.4"), ("1", "1"), ("1", "1"), ("1", "1")]       # randomized?, thrust


def lap(ck, ne=40):
    """The mission's course from a hover, 4 m above the ground."""
    def one(k):
        dr, th = CASES[k % len(CASES)]
        o = subprocess.run(["/root/gate_cpu", ck, J.R + "/ts_cloud/joint/course_lap.f64", "19", "1", str(ne), "4", dr, "1"],
                           env={**os.environ, "SEED": str(100 + k), "GROUND": "4", "THRUST": th}, capture_output=True, text=True).stdout
        n = "([-0-9.]+)"
        a = re.search(rf"finished +(\d+)/\d+ in +{n} s \| crashed (\d+) .*mean miss {n} \| hold: at full (\d+)%, {n} m", o)
        b = re.search(rf"height off finish {n}", o)
        c = re.search(rf"p50 {n} p90 {n} p99 {n} \| vertical p5 {n} .*racing p50 {n} p10 {n}.*holding p50 {n} p10 {n}", o)
        return [float(x) for x in a.groups()] + [float(b[1])] + [float(x) for x in c.groups()]
    n = 2 * len(CASES)
    with ThreadPoolExecutor(min(n, os.cpu_count() or 8)) as ex:
        r = list(ex.map(one, range(n)))
    m = lambda i: sum(x[i] for x in r) / n
    return dict(fin=m(0) / ne, t=m(1), crash=m(2) / ne, miss=m(3), full=m(4) / 100, off=m(5), bias=sum(abs(x[6]) for x in r) / n,
                p50=m(7), p90=m(8), p99=m(9), low=m(12), hlow=m(14))


def total(m):
    c = m["lap"]
    return 2 * c["fin"] - 2 * c["crash"] - 0.05 * c["t"] - c["p50"] - 0.6 * c["p90"] - 0.4 * c["bias"] + 0.1 * c["low"] - 0.5 * c["full"] \
        - 0.2 * c["off"] - m["acro_err_dps"] / 100 - 0.3 * m["acro_crash_min"] - 0.05 * m["hold_dpwm"]


def ev(name, ck):
    if name not in S["evals"]:
        m = J.evaluate(ck, exe=EVAL); m["lap"] = c = lap(ck); S["evals"][name] = m; J.save()
        J.say(f"{name}: sel {total(m):.3f} | 4 m up: finished {c['fin']:.0%} in {c['t']:.1f} s, crashed {c['crash']:.0%}, miss p50 {c['p50']:.2f} p90 {c['p90']:.2f} "
              f"p99 {c['p99']:.2f}, lowest p10 {c['low']:.1f}, hold: height err {c['bias']:.2f}, full {c['full']:.0%}, {c['off']:.1f} m | hold |dPWM| {m['hold_dpwm']:.2f}/s | " + J.fmt(m))
    return S["evals"][name]


def main():
    os.makedirs(J.OUT + "/policies", exist_ok=True)
    ev("fm1", FM1); ev("fm3", FM3)
    c = []
    for tag, w in RUNS.items():
        dst = f"{J.OUT}/policies/{tag}.bin"
        if tag not in S["evals"]:
            J.train(tag, {**P, "env.gate_bonus_m": w}, FM3, EACH, exe=TRAIN)
        c.append((total(ev(tag, dst)), tag, dst))
    top = sorted(c)[::-1][:2]
    if not S["final"]:
        cand = [(t, d) for t, _, d in c]
        for k, (_, tag, ck) in enumerate(top):                       # the better two run on, half the time each
            n = int(min(FINAL, max(J.LEFT() - 600, 0) / (2 - k) * 0.93e6))
            if n < 1e8:
                break
            J.say(f"{tag} runs on: {n / 1e9:.2f}B steps")
            J.train(tag + "_long", {**P, "env.gate_bonus_m": RUNS[tag], "train.learning_rate": 0.001}, ck, n, exe=TRAIN)
            mid = sorted(os.path.join(d, x) for d, _, fs in os.walk(f"{J.CK}/{tag}_long") for x in fs)
            for q in (0.33, 0.67, 1.0):
                name = f"{tag}_{int(q * 100)}pct"; dst = f"{J.OUT}/policies/{name}.bin"; shutil.copy(mid[int(q * (len(mid) - 1))], dst)
                cand.append((total(ev(name, dst)), dst))
        t, d = max(cand)
        shutil.copy(d, J.OUT + "/best.bin"); S["final"] = dict(ck=d, sel=t); J.save(); J.say(f"BEST {os.path.basename(d)}: sel {t:.3f}")
    J.say("done")


main()
