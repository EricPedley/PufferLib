"""The laptop side of a night of short runs on several rented machines (a user service).  Everything is in ts_logs/joint/fleet/:
  NAME.id     a rented instance (this file ends only those)      NAME.ssh  its address (written here)
  queue       one run a line, "RUN STEPS key=value ..." (exp.py); each idle machine takes the first one ("@NAME ..." only that machine)
  STOP        end the rentals once the queue is empty and the runs have ended and are fetched
Every 20 s, a machine each: set it up (setup.sh), fetch its results, give it a run.  Ends every rental at the cap, or at the hour given.
    python3 ts_cloud/scratch/fleet.py CAP_DOLLARS END_HOUR(epoch s)"""
import json, os, subprocess, sys, threading, time
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); L = R + "/ts_logs/joint"; F = L + "/fleet"; D = L + "/scratch"
CAP, END = float(sys.argv[1]), float(sys.argv[2]); VAST = os.path.expanduser(os.environ["VASTAI"]); KEY = os.path.expanduser("~/.ssh/id_rsa")
os.makedirs(D, exist_ok=True); qlock = threading.Lock(); idle, state, spent = {}, {}, 0.0


def note(s):
    with open(F + "/log", "a") as f: f.write(time.strftime("%T ") + s + "\n")


def run(a, t=60, **k):
    try: return subprocess.run(a, capture_output=True, text=True, timeout=t, **k)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(a, 124, "", "timed out")


def js(*a):
    try: return json.loads(run([VAST, *a, "--raw"]).stdout)
    except ValueError: return None


def opt(port): return ["-i", KEY, "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={F}/known_hosts"]
def names(): return sorted(f[:-3] for f in os.listdir(F) if f.endswith(".id"))


def destroy(n, why):
    i = open(f"{F}/{n}.id").read().strip(); note(f"{n}: ending instance {i}: {why}")
    for _ in range(6):
        run([VAST, "destroy", "instance", i, "-y"]); time.sleep(12); left = js("show", "instances")
        if left is not None and not any(str(x["id"]) == i for x in left): note(f"{n}: confirmed gone"); os.rename(f"{F}/{n}.id", f"{F}/{n}.ended"); return
    note(f"{n}: NOT CONFIRMED GONE, trying again")


def take(n):
    with qlock:
        q = [l for l in open(F + "/queue").read().splitlines() if l.strip()] if os.path.exists(F + "/queue") else []
        for k, l in enumerate(q):
            if not l.startswith("@") or l.split()[0] == "@" + n:
                open(F + "/queue", "w").write("\n".join(q[:k] + q[k + 1:]) + "\n"); l = l.split(" ", 1)[1] if l.startswith("@") else l
                if not os.path.exists(D + "/" + l.split()[0]): return l
                note(f"NOT RUN, the name is taken: {l}")
    return None


def step(n):
    i = open(f"{F}/{n}.id").read().strip(); x = js("show", "instance", i) if not os.path.exists(f"{F}/{n}.ssh") else {}
    if x is None: return
    if x:
        p = (x.get("ports") or {}).get("22/tcp"); state[n] = x.get("actual_status")
        if x.get("actual_status") != "running": return
        open(f"{F}/{n}.ssh", "w").write("%s %s" % ((x["public_ipaddr"].strip(), p[0]["HostPort"]) if p else (x["ssh_host"], x["ssh_port"])))
    if not os.path.exists(f"{F}/{n}.ssh"): return
    h, p = open(f"{F}/{n}.ssh").read().split(); ssh = lambda c, t=60, **k: run(["ssh", *opt(p), "root@" + h, c], t, **k); rs = "ssh " + " ".join(opt(p))
    if not os.path.exists(f"{F}/{n}.ready") and not ssh("pgrep -f 'exp[.]py' > /dev/null && echo busy").stdout.startswith("busy"):     # (remove NAME.ready: the code sent and built again, after its run)
        run(["rsync", "-az", "-e", rs, f"root@{h}:/root/out/", D + "/"], 300)      # (the last run's end, before its results wait for the build)
        state[n] = "setting up"; r = run(["rsync", "-az", "--exclude", ".git", "--exclude", "ts_logs", "--exclude", "__pycache__", "--exclude", "*.gif", "--exclude", "*.mp4", "-e", rs, R + "/", f"root@{h}:/root/PufferLib5/"], 900)
        if r.returncode: state[n] = "no contact"; os.remove(f"{F}/{n}.ssh"); return
        r = ssh("bash /root/PufferLib5/ts_cloud/scratch/setup.sh; ls -la /root/PufferLib5/puffer_scratch /root/gate_fit /root/jc_fit && nvidia-smi --query-gpu=name --format=csv,noheader", 1500)
        open(f"{F}/{n}.setup", "w").write(r.stdout + r.stderr); note(f"{n}: setup {'ok' if r.returncode == 0 else 'FAILED'}: {r.stdout.strip().splitlines()[-1:]}")
        if r.returncode: state[n] = "setup failed"; time.sleep(120); return
        open(f"{F}/{n}.ready", "w").write("")
    r = ssh("pgrep -f 'exp[.]py' > /dev/null && echo busy; ls /root/out")
    if r.returncode: state[n] = "no contact"; os.remove(f"{F}/{n}.ssh"); return
    busy = r.stdout.startswith("busy"); r = run(["rsync", "-az", "-e", rs, f"root@{h}:/root/out/", D + "/"], 300)
    if r.returncode: note(f"{n}: fetch: {r.stderr.strip()[-150:]}"); return
    if busy or not os.path.exists(f"{F}/{n}.ready"): idle.pop(n, None); return
    l = take(n)
    if l:
        ssh(f"cd /root/PufferLib5; source local/env.sh; EVJOBS=$(( $(nproc) > 10 ? 10 : $(nproc) )) setsid nohup python3 ts_cloud/scratch/exp.py {l} > /root/{l.split()[0]}.out 2>&1 < /dev/null &")
        note(f"{n}: {l}"); state[n] = l.split()[0]; idle.pop(n, None); time.sleep(5)
    else: state[n] = "idle"; idle.setdefault(n, time.time())


def loop(n):
    while os.path.exists(f"{F}/{n}.id"):
        try: step(n)
        except Exception as e: note(f"{n}: {type(e).__name__} {e}")
        q = os.path.exists(F + "/queue") and open(F + "/queue").read().strip()
        if (os.path.exists(F + "/STOP") and n in idle and not q) or time.time() - idle.get(n, time.time()) > 2700: destroy(n, "no more runs")       # (idle for 45 min: nobody is feeding it)
        time.sleep(20)


def credit():
    u = js("show", "user"); return float(u["credit"]) + float(u.get("balance") or 0) if u else None


if not os.path.exists(F + "/credit0"): open(F + "/credit0", "w").write(str(credit()))
c0, th = float(open(F + "/credit0").read()), {}; note(f"started, cap {CAP}, ends by {time.strftime('%T', time.localtime(END))}")
while True:
    for n in names():
        if n not in th or not th[n].is_alive(): th[n] = threading.Thread(target=loop, args=(n,), daemon=True); th[n].start()
    c = credit(); spent = c0 - c if c is not None else spent
    if spent >= CAP or time.time() > END:
        for n in names(): destroy(n, f"spent {spent:.2f}" if spent >= CAP else "time")
    open(F + "/STATUS", "w").write(f"{time.strftime('%T')} spent ${spent:.2f} of ${CAP:.2f} | " + ", ".join(f"{n}: {state.get(n)}" for n in names()) + "\n")
    time.sleep(60)
