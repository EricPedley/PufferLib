"""finetune3.py's b12 trained on with the gates, the progress and the hold judged in the policy's own frame (GATE_EST: the
GPS's error is not its to correct), the true ground 1.5-8 m below the lowest gate, and a crash costing 1 or 3 instead of 0.55
(about one gate): what keeps it from dipping between low gates is the ground itself.
    python3 finetune4.py 0 STEPS_EACH FINAL_STEPS 0 HOURS      (job.sh with JOB_PY=finetune4.py; setup.sh with LOW=1 EST=1 SHARP=0.5f)"""
import os, re, shutil, subprocess, sys
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint")
import run as J
from concurrent.futures import ThreadPoolExecutor
EACH, FINAL = int(float(sys.argv[2])), int(float(sys.argv[3]))
L = J.R + "/ts_logs/joint/"; FM3, B12 = L + "policy_fm3.bin", L + "policy_b12.bin"
TRAIN, EVAL = "puffer_raw", "puffer_hold"
J.COMMON = [x for x in J.COMMON if not x.startswith("--env.ground")] + ["--env.ground=1.5", "--env.ground_max=8.0"]
RUNS = {"c1": 1.0, "c3": 3.0}                        # crash_penalty, both from b12
P = {"train.learning_rate": 0.0015, "train.ent_coef": 0.0, "train.clip_coef": 0.239, "train.gamma": 0.9772, "train.replay_ratio": 3.72,
     "env.man_w_bc": 0.003, "env.man_w_du": 0.0381, "env.w_da": 0.01, "env.w_da_pwm": 0.0, "env.w_dz_pwm": 0.1, "env.man_scale": 0.00829, "env.gate_bonus_m": 1.2, **J.FIXED}
S = J.S
CASES = [("0", "0.7"), ("0", "1"), ("0", "1.4"), ("1", "1"), ("1", "1"), ("1", "1")]       # randomized?, thrust


def lap(ck, ne=40):
    """The mission's course from a hover, 4 m above the ground."""
    def one(k):
        dr, th = CASES[k % len(CASES)]
        o = subprocess.run(["/root/gate_cpu", ck, J.R + "/ts_cloud/joint/course_lap.f64", "19", "1", str(ne), "4", dr, "1"],
                           env={**os.environ, "SEED": str(100 + k), "GROUND": "4", "THRUST": th, "EST": "1"}, capture_output=True, text=True).stdout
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
    return 2 * c["fin"] - 4 * c["crash"] - 0.05 * c["t"] - c["p50"] - 0.6 * c["p90"] - 0.4 * c["bias"] + 0.25 * c["low"] - 0.5 * c["full"] \
        - 0.2 * c["off"] - m["acro_err_dps"] / 100 - 0.3 * m["acro_crash_min"] - 0.05 * m["hold_dpwm"]


def ev(name, ck):
    if name not in S["evals"]:
        m = J.evaluate(ck, exe=EVAL); m["lap"] = c = lap(ck); S["evals"][name] = m; J.save()
        J.say(f"{name}: sel {total(m):.3f} | 4 m up: finished {c['fin']:.0%} in {c['t']:.1f} s, crashed {c['crash']:.0%}, miss p50 {c['p50']:.2f} p90 {c['p90']:.2f} "
              f"p99 {c['p99']:.2f}, lowest p10 {c['low']:.1f}, hold: height err {c['bias']:.2f}, full {c['full']:.0%}, {c['off']:.1f} m | hold |dPWM| {m['hold_dpwm']:.2f}/s | " + J.fmt(m))
    return S["evals"][name]


def main():
    os.makedirs(J.OUT + "/policies", exist_ok=True)
    ev("fm3", FM3); ev("b12", B12)
    c = []
    for tag, w in RUNS.items():
        dst = f"{J.OUT}/policies/{tag}.bin"
        if tag not in S["evals"]:
            J.train(tag, {**P, "env.crash_penalty": w}, B12, EACH, exe=TRAIN)
        c.append((total(ev(tag, dst)), tag, dst))
    top = sorted(c)[::-1][:1]
    if not S["final"]:
        cand = [(t, d) for t, _, d in c]
        for k, (_, tag, ck) in enumerate(top):                       # the better one runs on
            n = int(min(FINAL, max(J.LEFT() - 600, 0) * 1.0e6))
            if n < 1e8:
                break
            J.say(f"{tag} runs on: {n / 1e9:.2f}B steps")
            J.train(tag + "_long", {**P, "env.crash_penalty": RUNS[tag], "train.learning_rate": 0.001}, ck, n, exe=TRAIN)
            mid = sorted(os.path.join(d, x) for d, _, fs in os.walk(f"{J.CK}/{tag}_long") for x in fs)
            for q in (0.25, 0.5, 0.75, 1.0):
                name = f"{tag}_{int(q * 100)}pct"; dst = f"{J.OUT}/policies/{name}.bin"; shutil.copy(mid[int(q * (len(mid) - 1))], dst)
                cand.append((total(ev(name, dst)), dst))
        t, d = max(cand)
        shutil.copy(d, J.OUT + "/best.bin"); S["final"] = dict(ck=d, sel=t); J.save(); J.say(f"BEST {os.path.basename(d)}: sel {t:.3f}")
    J.say("done")


main()
