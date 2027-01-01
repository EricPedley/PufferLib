"""A policy flown without exploration noise, int8-rounded: the mission's laps from a hover, 4 m up, randomized airframes; and acro.
clean: no crash in 26 s, and the last gate crossed or being held at (a hover just short of its plane is a finished mission).
On the fitted aerodynamics (EVX=gate_fit, quick, as in training) or the lattice (EVX=gate_cpu).
    ev.py POLICY.bin [TRAJ_FILE] [laps]"""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); B = os.environ.get("EVBIN", "/root")
J = int(os.environ.get("EVJOBS", "2")); X = os.environ.get("EVX", "gate_fit")


def ev(ck, traj=None, laps=480, per=20, seed0=101, exe=X):
    def lap(s):
        env = {**os.environ, "SEED": str(s), "GROUND": "4", "EST": "1", "PER": "1"}
        if traj and s == seed0: env["TRAJ"] = traj
        o = subprocess.run(["nice", "-n", "15", f"{B}/{exe}", ck, R + "/ts_cloud/joint/course_lap.f64", "19", "1", str(per), "4", "1", "1"], env=env, capture_output=True, text=True).stdout
        n = "([-0-9.naninf]+)"
        a = re.search(rf"hold: at full {n}%, {n} m", o); b = re.search(rf"p50 {n} p90 {n} p99", o)
        L = [(int(d), int(c), int(g), float(t)) for d, c, g, t in re.findall(r"^LAP \d+ done (\d) crashed (\d) gate (\d+) t (\S+)", o, re.M)]
        assert len(L) == per, o[-300:]
        return L, [float(x) for x in a.groups() + b.groups()]

    def acro(s):          # (each flight from its own seed: the same airframes and commands for any policy)
        f = tempfile.mktemp(); subprocess.run(["nice", "-n", "15", B + ("/jc_fit" if exe == "gate_fit" else "/jc"), ck, f, "48", "1", "0", "10"], check=True, env={**os.environ, "SEED": str(s), "MOT": "1"})
        d = np.fromfile(f, "f4").reshape(48, -1, 13); os.unlink(f)
        ok = d[..., 10] < .5; e = np.degrees(np.abs(d[..., 1:4] - d[..., 4:7]))
        # smoothness, the flights that last: how far a motor's duty moves in a second; the elevons together (deg rms, faster than 0.1 s: the chatter)
        k = d[d[:, -1, 10] < .5][:, 250:]; p = (k[..., 7] + k[..., 8]) / 2; w = np.ones(25) / 25; fast = np.array([(x - np.convolve(x, w, "same"))[13:-13] for x in p])
        return dict(acro_mot=float(np.abs(np.diff(k[..., 11:13], axis=1)).mean() * 250), acro_chat=float(np.median(fast.std(1))), acro_chat90=float(np.percentile(fast.std(1), 90)), acro_err=float(e[ok].mean()), acro_lost=float(1 - ok[:, -1].mean()), acro_roll=float(e[..., 0][ok].mean()), acro_pitch=float(e[..., 1][ok].mean()), acro_yaw=float(e[..., 2][ok].mean()))
    with ThreadPoolExecutor(J) as ex:
        FA = [ex.submit(acro, s) for s in range(1, 5)]; O = list(ex.map(lap, range(seed0, seed0 + laps // per))); A = [f.result() for f in FA]; A = {k: float(np.mean([a[k] for a in A])) for k in A[0]}
    L = np.array([x for l, _ in O for x in l]); h = np.array([x for _, x in O]); d, c, g, t = L.T; cg = g[c > 0]
    return dict(clean=float((((d > 0) | (g == 18)) & (c == 0)).mean()), stuck1=float(((g == 1) & (c == 0)).mean()), crashed=float(c.mean()), lap_s=float(t[d > 0].mean()) if d.any() else 0.0,
                miss_p50=float(np.nanmean(h[:, 2])), miss_p90=float(np.nanmean(h[:, 3])), finished=float(d.mean()),
                crash_start=float((cg <= 5).sum() / len(L)), crash_mid=float(((cg > 5) & (cg < 17)).sum() / len(L)), crash_end=float((cg >= 17).sum() / len(L)),
                hold_full=float(np.nanmean(h[:, 0]) / 100), hold_m=float(np.nanmean(h[:, 1])), **A)


if __name__ == "__main__":
    print(json.dumps({k: round(v, 4) for k, v in ev(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else 480).items()}))
