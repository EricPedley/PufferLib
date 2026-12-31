"""finish.py RUN [n]: n laps of a run that crash at the finish: the last 2.4 s (height over the start's level, speed, down speed, distance to the last gate, tilt of the nose from up, throttle, elevons), and one that does not"""
import os, re, subprocess, sys, numpy as np
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
r = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 2; f = '/tmp/claude-1000/s/183054271043/scratchpad/tr.txt'; W = np.fromfile(R + '/ts_cloud/joint/course_lap.f64').reshape(-1, 3); W = W - W[0]
o = subprocess.run([f'{B}/gate_fit', path(r), R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': '9001', 'GROUND': '4', 'EST': '1', 'PER': '1', 'TRAJ': f}, capture_output=True, text=True).stdout
L = [(int(a), int(d), int(c), int(g)) for a, d, c, g in re.findall(r'^LAP (\d+) done (\d) crashed (\d) gate (\d+)', o, re.M)]; T = np.loadtxt(f)
bad = [a for a, d, c, g in L if c and g >= 17 and not d][:n]; ok = [a for a, d, c, g in L if d][:1]; print(r, 'crashed at the finish', [a for a, d, c, g in L if c and g >= 17 and not d], 'of 20')
for e in bad + ok:
    t = T[T[:, 0] == e]; k = len(t) if e in bad else np.flatnonzero(t[:, 20] > 0)[0] + 50; s = t[max(0, k - 120):k:12]
    q = s[:, 8:12]; nose = 2 * (q[:, 1] * q[:, 2] + q[:, 0] * q[:, 3])        # the nose's height component
    print(f'  lap {e}', 'CRASH' if e in bad else 'fine'); [print(f'    t {x[1]:6.2f} gate {int(x[19]):2d} height {x[3]:+5.2f} speed {np.linalg.norm(x[5:8]):4.1f} climb {x[6]:+5.1f} to finish {np.linalg.norm(x[2:5] - W[-1]):5.1f} m | nose {np.degrees(np.arcsin(np.clip(z, -1, 1))):+4.0f} deg up | throttle {x[17]:.2f} {x[18]:.2f} elevons {x[15]:+4.0f} {x[16]:+4.0f}') for x, z in zip(s, nose)]
