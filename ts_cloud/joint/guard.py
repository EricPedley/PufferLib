"""The laptop side of a joint retrain on vast.ai (run as a user service): every 2 min copies the results
back, writes ts_logs/joint/STATUS.txt, and ends the rental -- only the one whose id is in
ts_logs/joint/instance -- once the job is done and fetched, or once the account's credit has fallen
CAP dollars below its start.
    python3 ts_cloud/joint/guard.py CAP [RESULTS_FOLDER]"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L = os.path.join(ROOT, "ts_logs/joint")
CAP = float(sys.argv[1])
RES = sys.argv[2] if len(sys.argv) > 2 else "out"        # the results' folder in ts_logs/joint
VAST = os.path.expanduser(os.environ.get("VASTAI", "vastai"))


def note(s):
    with open(L + "/guard.log", "a") as f:
        f.write(time.strftime("%F %T ") + s + "\n")


def vast(*a):
    try:
        r = subprocess.run([VAST, *a], capture_output=True, text=True, timeout=60)
        return r.stdout
    except Exception as e:
        note(f"vastai {a[0]} {a[1]}: {e}")
        return ""


def js(*a):
    try:
        return json.loads(vast(*a, "--raw"))
    except ValueError:
        return None


def credit():
    u = js("show", "user")
    return float(u["credit"]) + float(u.get("balance") or 0) if u else None


def read(p):
    try:
        return open(p).read().strip()
    except OSError:
        return ""


def end_rental(iid, why):
    note(f"ending instance {iid}: {why}")
    for _ in range(5):
        vast("destroy", "instance", iid, "-y")
        time.sleep(15)
        left = js("show", "instances")
        if left is not None and not any(str(i["id"]) == iid for i in left):
            note("confirmed gone")
            os.rename(L + "/instance", L + "/instance.ended")
            return
    note("NOT CONFIRMED GONE, will retry")


def main():
    if not read(L + "/credit0"):
        c = credit()
        assert c is not None, "no credit reading"
        open(L + "/credit0", "w").write(str(c))
    c0 = float(read(L + "/credit0"))
    note(f"guard started, cap {CAP}, credit at start {c0}")
    spent = 0.0
    while True:
        iid = read(L + "/instance")
        if iid:
            c = credit()
            if c is not None:
                spent = c0 - c
            i = js("show", "instance", iid) or {}
            st, fetched = i.get("actual_status"), False
            if st == "running":
                p = (i.get("ports") or {}).get("22/tcp")
                host, port = (i["public_ipaddr"].strip(), p[0]["HostPort"]) if p else (i["ssh_host"], i["ssh_port"])
                open(L + "/ssh", "w").write(f"{host} {port}\n")
                ssh = (f"ssh -i {os.path.expanduser('~/.ssh/id_rsa')} -p {port} -o BatchMode=yes -o ConnectTimeout=15 "
                       f"-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile={L}/known_hosts")
                try:
                    r = subprocess.run(["rsync", "-az", "-e", ssh, f"root@{host}:/root/out/", f"{L}/{RES}/"],
                                       capture_output=True, text=True, timeout=400)
                    fetched = r.returncode == 0
                    if not fetched:
                        note("rsync: " + r.stderr.strip()[-200:])
                except subprocess.TimeoutExpired:
                    note("rsync timed out")
            with open(L + "/STATUS.txt", "w") as f:
                f.write(f"{time.strftime('%F %T')}  instance {iid} ({st})  spent ${spent:.2f} of ${CAP:.2f}\n")
                f.write("\n".join(read(f"{L}/{RES}/progress.txt").splitlines()[-15:]) + "\n")
            if spent >= CAP:
                end_rental(iid, f"spent {spent:.2f}")
            elif fetched and os.path.exists(f"{L}/{RES}/DONE"):
                end_rental(iid, f"job done and fetched, spent {spent:.2f}")
        time.sleep(120)


if __name__ == "__main__":
    main()
