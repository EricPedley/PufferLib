"""The unattended joint retrain, on the instance: reference scores, PufferLib's Protein sweep of fine-tunes from
jF3 on the task score, the best 8 trials scored noise-free (as on the flight controller), the best of those
continued to a long run.  Finished stages are in out/state.json.  Results in /root/out (the laptop copies it).
    python3 run.py MAX_TRIALS TRIAL_STEPS(start; min and max: / 3, x 2) FINAL_STEPS SWEEP_HOURS DEADLINE_HOURS"""
import json, os, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/root/PufferLib5/ts_cloud/joint")
from osc import osc

R = "/root/PufferLib5"; OUT = os.environ.get("JOINT_OUT", "/root/out"); os.chdir(R)
NT, STEPS, FINAL, SWEEP_H, HOURS = int(sys.argv[1]), int(float(sys.argv[2])), int(float(sys.argv[3])), float(sys.argv[4]), float(sys.argv[5])
MINS, MAXS = STEPS // 3, STEPS * 2
CK = os.environ.get("JOINT_CK", "/root/ck")
INIT, TEACH = R + "/ts_jF3_int8_bc5.bin", R + "/ts_jF3_int8.bin"
os.environ["TS_TEACHER"] = TEACH
SP = OUT + "/state.json"
S = json.load(open(SP)) if os.path.exists(SP) else dict(t0=time.time(), evals={}, trials={}, final=None)
LEFT = lambda: HOURS * 3600 - (time.time() - S["t0"])
COMMON = ("--vec.num_buffers=1 --policy.hidden_size=96 --policy.num_layers=2 --env.course_mode=0 --env.p_start_zero=1.0 "
          "--env.ins=1 --env.ins_scale=2.0 --env.oracle=0 --env.wind_est=1 --env.wind_model=1 --env.w20_max=8.0 --env.wind_pow=1.0 "
          "--env.ground=6.0 --env.ground_max=50.0 --env.ref_sync=0 --env.max_steps=5000 --env.dr_start=1.0 --env.w_vel=0.0 "
          "--env.w_att=0.0 --env.w_act=0.0 --env.w_rate=0 --env.w_alive=0.48 --env.w_pos=0.0453 --env.crash_penalty=0.55").split()


def save():
    json.dump(S, open(SP + ".tmp", "w"), indent=1); os.replace(SP + ".tmp", SP)


def say(s):
    line = time.strftime("%m-%d %H:%M ") + s
    print(line, flush=True)
    open(OUT + "/progress.txt", "a").write(line + "\n")


def score(m):
    """The task only, as the sweep's metric (tailsitter.cu puf_log): gates and crashes, acro tracking and crashes.
    The oscillation numbers are reported beside it, not scored."""
    return (m["good_gates_per_10s"] - 10 * m["crashes_per_10s"]) / 4 + 1 - m["acro_err_dps"] / 100 - 0.3 * m["acro_crash_min"]


def evaluate(ck, exe="puffer_joint", cpu="jc", agents=4096, episodes=4096):
    w = np.fromfile(ck, np.float32)
    o = 96 * 76 + 5 * 96                         # the encoder, the decoder, then the log standard deviations
    assert len(w) == 63076
    w[o:o + 4] = -20.0
    det = OUT + "/_det.bin"; w.tofile(det)
    r = subprocess.run(["./" + exe, "eval", det, "--headless", *COMMON, f"--vec.total_agents={agents}", f"--base.eval_agents={agents}",
                        f"--base.eval_episodes={episodes}"], capture_output=True, text=True, timeout=900)
    m = {l.split("=")[0][5:]: float(l.split("=")[1]) for l in r.stdout.splitlines() if l.startswith("EVAL ")}
    if "acro_err_dps" not in m:
        raise RuntimeError("eval failed: " + (r.stderr + r.stdout)[-600:])
    m.update(osc("/root/" + cpu, det))
    os.remove(det)
    m["total"] = score(m)
    return m


def fmt(m):
    return (f"score {m['total']:.3f} | gates {m['good_gates_per_10s']:.2f}/10s crash {m['crashes_per_10s']:.4f} | acro {m['acro_err_dps']:.1f} deg/s "
            f"crash {m['acro_crash_min']:.3f}/min | roll 5-12Hz med {m['roll_osc']:.1f} p90 {m['roll_osc90']:.1f} pitch 15-20Hz {m['pitch_chat']:.1f} "
            f"elev chatter {m['acro_el_chatter']:.2f}")


def train(tag, p, init, steps, agents=16384, exe="puffer_joint"):
    """-> the last checkpoint, its log in out/logs."""
    os.makedirs(OUT + "/logs", exist_ok=True); os.makedirs(OUT + "/policies", exist_ok=True)
    ckd = f"{CK}/{tag}"
    log = open(f"/root/{tag}.log", "a")
    subprocess.run(["./" + exe, "train", *COMMON, f"--base.load_model_path={init}", f"--base.checkpoint_dir={ckd}", "--base.eval_episodes=0",
                    f"--vec.total_agents={agents}", f"--train.total_timesteps={steps}", "--base.checkpoint_interval=100",
                    *[f"--{k}={v:.6g}" for k, v in p.items()]], stdout=log, stderr=subprocess.STDOUT)
    log.close()
    cs = sorted((os.path.join(d, f) for d, _, fs in os.walk(ckd) for f in fs if f.endswith(".bin")), key=os.path.getmtime)
    if not cs:
        raise RuntimeError(f"{tag}: no checkpoint: " + open(f"/root/{tag}.log", errors="replace").read()[-400:])
    w = np.fromfile(cs[-1], np.float32)
    assert np.isfinite(w).all() and np.abs(w[:96 * 76].reshape(96, 76)[:, 71:]).max() == 0, "teacher columns leaked"
    dst = f"{OUT}/policies/{tag}.bin"; shutil.copy(cs[-1], dst)
    return dst


# PufferLib's Protein sweep: name -> (distribution, low, high, start); trial length is Protein's too
SPACE = {"train.total_timesteps": ("log_normal", MINS, MAXS, STEPS), "train.learning_rate": ("log_normal", 1e-4, 2e-3, 5e-4),
         "train.ent_coef": ("log_normal", 1e-6, 1e-3, 3e-5), "train.clip_coef": ("uniform", 0.03, 0.25, 0.068),
         "train.gamma": ("logit_normal", 0.96, 0.995, 0.98), "train.replay_ratio": ("uniform", 1.0, 4.0, 3.05),
         "env.man_w_bc": ("log_normal", 0.003, 2.0, 0.1), "env.man_w_du": ("log_normal", 0.002, 0.2, 0.02),
         "env.w_da": ("uniform", 0.0, 0.03, 0.00265), "env.man_scale": ("log_normal", 0.005, 0.05, 0.02)}
FIXED = {"train.gae_lambda": 0.9, "train.vf_coef": 0.51, "env.man_w_dd": 0.0}
SCK, SLOG = CK + "/sweep", OUT + "/sweep.log"


def sweep(seconds):
    a = [f"--base.load_model_path={INIT}", f"--base.checkpoint_dir={SCK}", "--base.checkpoint_interval=100", "--base.eval_episodes=0",
         "--vec.total_agents=16384", "--sweep.metric=perf", "--sweep.goal=maximize", f"--sweep.max_runs={NT}",
         "--sweep.only=" + ",".join(SPACE), *[f"--{k}={v}" for k, v in FIXED.items()]]
    for k, (d, lo, hi, x) in SPACE.items():
        a += [f"--{k}={x}", f"--sweep.{k}.distribution={d}", f"--sweep.{k}.min={lo}", f"--sweep.{k}.max={hi}",
              f"--sweep.{k}.scale={'time' if k == 'train.total_timesteps' else 'auto'}"]
    pr = subprocess.Popen(["./puffer_joint", "sweep", *COMMON, *a], stdout=open(SLOG, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    t0, shown = time.time(), 0
    while pr.poll() is None:
        for p in filter(str.isdigit, os.listdir("/proc")):          # each trial's settings, from its command line
            try:
                c = open(f"/proc/{p}/cmdline").read().split("\0")
            except OSError:
                continue
            if len(c) > 2 and c[0].endswith("puffer_joint") and c[1] == "train":
                kv = dict(x[2:].split("=", 1) for x in c[2:] if "=" in x)
                if kv.get("base.run_id", "").startswith("sweep_"):
                    n = str(int(kv["base.run_id"].rsplit("_", 1)[1]))
                    if n not in S["trials"]:
                        S["trials"][n] = {k: float(kv[k]) for k in SPACE}; save()
        r = results()
        for n in list(r)[shown:]:
            q = S["trials"].get(n, {})
            say(f"trial {n}: task score (with exploration noise) {r[n]:.3f}  " + " ".join(f"{k.split('.')[1]} {v:.3g}" for k, v in q.items()))
        shown = len(r)
        if time.time() - t0 > seconds:
            os.killpg(pr.pid, 15); time.sleep(5)
            if pr.poll() is None: os.killpg(pr.pid, 9)
            say(f"sweep stopped at its time limit, {len(r)} trials"); break
        time.sleep(10)
    pr.wait()


def results():
    import re
    try:
        return {m[0]: float(m[1]) for m in re.findall(r"sweep run=(\d+) score=([-0-9.einf]+)", open(SLOG).read())}
    except OSError:
        return {}


def last_ck(n):
    cs = sorted(os.path.join(d, f) for d, _, fs in os.walk(SCK) for f in fs if d.endswith(f"_{int(n):04d}") and f.endswith(".bin"))
    return cs[-1] if cs else None


def main():
    os.makedirs(OUT + "/policies", exist_ok=True)
    for name, a in (("jF3 as flown, old randomization", dict(exe="puffer_joint_old", cpu="jco")), ("jF3 as flown, flight randomization", {})):
        if name not in S["evals"]:
            S["evals"][name] = evaluate(INIT, **a); save(); say(f"{name}: {fmt(S['evals'][name])}")
    if not S.get("swept"):
        if not results():                       # (Protein cannot resume: after a crash, go on with the trials there are)
            sweep(min(SWEEP_H * 3600, LEFT()))
        S["swept"] = True; save()
    r = results()
    if not r:
        raise RuntimeError("no sweep trial finished: " + open(SLOG).read()[-400:])
    if not S.get("top"):
        S["top"] = []
        for n in sorted(r, key=lambda n: -r[n])[:8]:
            c = last_ck(n)
            if not c: continue
            dst = f"{OUT}/policies/trial{int(n):02d}.bin"; shutil.copy(c, dst)
            m = evaluate(dst); S["top"].append(dict(n=n, m=m, ck=dst)); say(f"trial {n} noise-free: {fmt(m)}")
        S["top"].sort(key=lambda t: -t["m"]["total"]); save()
    if not S["final"]:
        b = S["top"][0]; p = dict(S["trials"][b["n"]]); p.pop("train.total_timesteps")
        n = int(min(FINAL, max(LEFT() - 900, 0) * 0.95e6))
        cand = [(t["m"]["total"], t["ck"]) for t in S["top"][:3]]
        if n > 1e8:
            say(f"final run: {n / 1e9:.2f}B steps from trial {b['n']}")
            p["train.learning_rate"] *= 0.6
            train("final", {**p, **FIXED}, b["ck"], n)
            mid = sorted(os.path.join(d, x) for d, _, fs in os.walk(CK + "/final") for x in fs)
            for q in (0.25, 0.5, 0.75, 1.0):
                c = mid[int(q * (len(mid) - 1))]; dst = f"{OUT}/policies/final_{int(q * 100)}pct.bin"; shutil.copy(c, dst)
                m = evaluate(dst); say(f"final at {q:.0%}: {fmt(m)}"); cand.append((m["total"], dst))
        best = [(evaluate(c, agents=8192, episodes=12288), c) for _, c in sorted(cand)[-3:]]      # again, more episodes
        m, c = max(best, key=lambda x: x[0]["total"])
        shutil.copy(c, OUT + "/best.bin"); S["final"] = dict(m=m, ck=c); save()
        say(f"BEST {os.path.basename(c)}: {fmt(m)}")
    say("done")


if __name__ == "__main__":
    try:
        main()
    finally:
        for f in os.listdir("/root"):
            if f.endswith(".log"): shutil.copy("/root/" + f, OUT + "/logs/") if os.path.isdir(OUT + "/logs") else None
