"""Roll oscillation of a policy on the flight-matched CPU plant: deg/s rms in 5.5-12 Hz in a near-level cruise
with the sticks at rest (median, 90th percentile over episodes; the 2026-12-25 flight: ~15 with jF3), and the
pitch chatter in 15-20 Hz.    osc.py EXE POLICY.bin [episodes]"""
import subprocess, sys, tempfile, os
import numpy as np


def osc(exe, policy, ne=96, jobs=8):
    t = tempfile.mkdtemp()
    f = t + "/o.f32"
    subprocess.check_call([exe, policy, f, str(ne), "1", "1", "8"])
    d = np.fromfile(f, "f4").reshape(ne, -1, 11).astype(float)[:, 500:]
    os.unlink(f); os.rmdir(t)
    g = np.degrees(d[..., 1:4]); n = g.shape[1]
    w = np.hanning(n)[:, None]; w = w / np.sqrt((w ** 2).mean())
    G = np.fft.rfft((g - g.mean(1, keepdims=True)) * w, axis=1); fr = np.fft.rfftfreq(n, 0.004)
    band = lambda ax, a, b: np.sqrt(2 * (np.abs(G[:, (fr >= a) & (fr < b), ax]) ** 2).sum(1)) / n
    r, p = band(0, 5.5, 12), band(1, 15, 20)
    alive = d[:, -1, 10] < 0.5
    return dict(roll_osc=float(np.median(r)), roll_osc90=float(np.percentile(r, 90)), pitch_chat=float(np.median(p)),
                lost=float(1 - alive.mean()))


if __name__ == "__main__":
    print(osc(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 96))
