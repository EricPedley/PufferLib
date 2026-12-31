"""crash_at.py RUN...: crashes by gate in the training simulator (240 laps): the start (1-3), the course, the finish (17-18: arriving; held: after it), and the speed / height over the ground 1 s before"""
import collections, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
def one(a):
    o = subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'LEN': '40'}, capture_output=True, text=True).stdout
    return re.findall(r'done (\d) crashed (\d) gate (\d+) t \S+ tw (\S+) servo (\S+) delay (\d+) kroll (\S+) kpitch (\S+)', o)
for r in sys.argv[1:]:
    with ThreadPoolExecutor(2) as ex: L = sum(ex.map(one, [(path(r), s) for s in range(9001, 9013)]), [])
    c = [x for x in L if x[1] == '1']; k = collections.Counter('start' if int(g) <= 3 else 'held' if d == '1' else 'finish' if int(g) >= 17 else 'course' for d, _, g, *_ in c); m = lambda i, s: sorted(float(x[i]) for x in s)[len(s) // 2] if s else 0
    print(f'{r:6s} {len(c)} of {len(L)}: ' + ', '.join(f'{n} {k[n]}' for n in ('start', 'course', 'finish', 'held')) + f' | median of the crashed / all: thrust/weight {m(3, c):.2f} / {m(3, L):.2f}, pitch power {m(7, c):.2f} / {m(7, L):.2f}, servo {m(4, c):.3f} / {m(4, L):.3f}, delay {m(5, c):.0f} / {m(5, L):.0f}')
