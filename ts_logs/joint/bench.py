"""bench.py [--n LAPS] POLICY|RUN[@M]...: the firmware card's scores (card.py) out of the training simulator, in seconds: LAPS (240) randomized laps of
48 s in the policy's own frame, and 192 acro flights, on draws no run was chosen on.  '+' better than fm4, '-' not; the number after is the gap in standard errors (paired laps).
The evaluators are looked for in $EVBIN: gate_late, jc_late (setup.sh's gate_fit, jc_fit with -DTS_DR_COMPUTE: the FC's 5-9 ms from the inputs to the outputs; EVX=fit without)."""
import glob, json, os, re, subprocess, sys, tempfile, numpy as np
from concurrent.futures import ThreadPoolExecutor
import warnings; warnings.simplefilter('ignore')
L = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(L)); B = os.environ.get('EVBIN', '/tmp/claude-1000/s/183054271043/scratchpad/evb'); X = os.environ.get('EVX', 'late')
os.environ['PWD'] = R; CWD = os.getcwd(); os.chdir(R)
def path(r):
    r, _, m = r.partition('@')
    if r.endswith('.bin'): return os.path.join(CWD, r)
    for p in (f'{L}/policy_{r}.bin', f'{L}/policy_scratch_{r.lower()}.bin'):
        if os.path.exists(p) and not m: return p
    c = sorted(glob.glob(f'{L}/scratch/{r}/policies/*.bin')); return min(c, key=lambda f: abs(int(os.path.basename(f)[:5]) - int(m))) if m else c[-1]
C = ('t', 'hold', 'steady', 'wander', 'up', 'hover_turn', 'hover_mot', 'lap_turn', 'lap_mot')
def laps(a):
    p, s, n = a; o = subprocess.run(['nice', '-n', '15', f'{B}/gate_{X}', p, R + '/ts_cloud/joint/course_lap.f64', '19', '1', str(n), '4', '1', '1'], env={**os.environ, 'SEED': str(s), 'GROUND': '4', 'EST': '1', 'PER': '1', 'CARD': '1', 'LEN': '48'}, capture_output=True, text=True).stdout
    l = np.full((n, 5 + len(C)), np.nan)
    for e, d, c, g, t, m in re.findall(r'^LAP (\d+) done (\d) crashed (\d) gate (\d+) t (\S+) .*?miss (\S+)', o, re.M): l[int(e), :5] = int(d), int(c), int(g), float(t), float(m)
    for e, r in re.findall(r'^CARD (\d+) (.*)$', o, re.M): l[int(e), 5:] = [float(x) for x in r.split()[1::2]]
    q = re.search(r'\| miss p50 (\S+) p90 (\S+)', o); return l, float(q[1]), float(q[2])
def acro(a):
    p, s = a; f = tempfile.mktemp(); subprocess.run(['nice', '-n', '15', f'{B}/jc_{X}', p, f, '48', '1', '0', '10'], check=True, env={**os.environ, 'SEED': str(s)})
    d = np.fromfile(f, 'f4').reshape(48, -1, 11); os.unlink(f); ok = d[..., 10] < .5; e = np.where(ok[..., None], np.degrees(np.abs(d[..., 1:4] - d[..., 4:7])), np.nan); return np.nanmean(e, 1), np.nanmedian(e[..., 2], 1)
def bench(p, n=240, J=2):
    import hashlib, pickle; h = hashlib.md5(open(p, 'rb').read() + open(f'{B}/gate_{X}', 'rb').read() + open(f'{B}/jc_{X}', 'rb').read() + str(n).encode() + open(__file__, 'rb').read()).hexdigest(); c = f'{B}/cache_{h}'
    if not os.path.exists(c): pickle.dump(_bench(p, n, J), open(c, 'wb'))
    return pickle.load(open(c, 'rb'))
def _bench(p, n, J):
    with ThreadPoolExecutor(J) as ex: A = list(ex.map(laps, [(p, s, 20) for s in range(9001, 9001 + n // 20)])); M = list(ex.map(acro, [(p, s) for s in range(901, 905)]))
    l = np.concatenate([a[0] for a in A]); e = np.concatenate([m[0] for m in M]); ym = np.concatenate([m[1] for m in M]); c = l[:, 1] > 0; h = l[:, 5:]; k = {x: i for i, x in enumerate(C)}
    v = {'crashed %': (100 * c, np.mean), 'not finished %': (100. * ((l[:, 0] == 0) & (l[:, 2] < 18) & ~c), np.mean), 'miss m': (l[:, 4], None), 'hold m': (h[:, k['hold']], np.nanmedian), '(steady offset)': (h[:, k['steady']], np.nanmedian), '(wander)': (h[:, k['wander']], np.nanmedian), '(height off)': (h[:, k['up']], np.nanmedian),
         'hover restless %': (np.where(np.isfinite(h[:, k['hover_turn']]), 100. * (h[:, k['hover_turn']] > 1), np.nan), np.nanmean), 'hover turning': (h[:, k['hover_turn']], np.nanmedian), 'hover motors': (h[:, k['hover_mot']], np.nanmedian), 'lap turning': (h[:, k['lap_turn']], np.nanmedian), 'lap motors': (h[:, k['lap_mot']], np.nanmedian), 'acro roll': (e[:, 0], np.nanmean), 'acro pitch': (e[:, 1], np.nanmean), 'acro yaw': (e[:, 2], np.nanmean), 'yaw median': (ym, np.nanmean), 'yaw shaking %': (100. * (ym > 4), np.mean), '(lap time s)': (h[:, k['t']], np.nanmedian)}
    s = {a: (float(np.mean([a_[1] for a_ in A])) if a == 'miss m' else float(f(x))) for a, (x, f) in v.items()}; s['miss worst tenth'] = float(np.mean([a_[2] for a_ in A])); return s, {a: x for a, (x, _) in v.items()}
if __name__ == '__main__':
    a = sys.argv[1:]; n = 240
    if a[0] == '--n': n = int(a[1]); a = a[2:]
    a = ['fm4'] + [x for x in a if x != 'fm4']; S = [bench(path(x), n) for x in a]; K = list(S[0][0]); K.insert(3, K.pop())
    print(f"{'':18s}" + ''.join(f'{x[-13:]:>15s}' for x in a))
    for k in K:
        o = f'{k:18s}{S[0][0][k]:15.2f}'
        for s, raw in S[1:]:
            z = ''
            if k in raw: d = raw[k] - S[0][1][k]; d = d[np.isfinite(d)]; z = f'{d.mean() / (d.std(ddof=1) / len(d) ** .5 + 1e-9):+5.1f}' if k != 'miss m' else ''
            o += f"{s[k]:8.2f}{' ' if k[0] == '(' else '+' if s[k] < S[0][0][k] else '-'}{z:>6s}"
        print(o)
