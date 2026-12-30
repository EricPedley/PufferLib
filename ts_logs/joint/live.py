"""live.py [REF] [RUN...]: the running runs' curves beside REF's at the same steps (default L3a); without RUNs, those in fleet/STATUS"""
import json, os, re, sys, time, numpy as np
L = os.path.dirname(os.path.abspath(__file__)); D = L + '/scratch/'
ref = sys.argv[1] if len(sys.argv) > 1 else 'L3a'; st = open(L + '/fleet/STATUS').read(); print(st.strip())
runs = sys.argv[2:] or [r for r in re.findall(r': (\w+)', st.split('|')[1]) if os.path.exists(D + r + '/train.jsonl')]
K = (('gates', 'env/good_gates_per_10s', 2), ('miss', 'env/gate_miss_m', 2), ('crash', 'env/crashes_per_10s', 2), ('acro', 'env/acro_err_dps', 1), ('kl', 'loss/kl', 3), ('vloss', 'loss/value', 3), ('hold m', 'env/hold_dist', 2), ('hold pwm', 'env/hold_dpwm', 2), ('full %', 'env/hold_full', 3))
def load(r):
    T = [json.loads(l) for l in open(D + r + '/train.jsonl') if l.endswith('}\n')]; return np.array([t['agent_steps'] for t in T]) / 1e6, T
S0, T0 = load(ref); B = [0, 30, 60, 90, 120, 180, 240, 300, 400, 500, 600, 700, 800, 900, 1200, 1500, 1800]
for r in runs:
    s, T = load(r); print(f'{r}: {s[-1]:.0f}M, last line {time.time() - os.path.getmtime(D + r + "/train.jsonl"):.0f} s ago   (second row: {ref})')
    b = [(a, c) for a, c in zip(B, B[1:]) if ((s > a) & (s <= c)).any()]; print('   up to M  ' + ' '.join(f'{min(c, s[-1]):7.0f}' for a, c in b))
    for n, k, p in K:
        for ss, TT, t in ((s, T, n), (S0, T0, '')):
            v = np.array([x.get(k, np.nan) for x in TT], float)
            if np.isnan(v).all(): continue
            print(f'   {t:8s} ' + ' '.join(f'{np.nanmean(v[(ss > a) & (ss <= min(c, s[-1]))]):7.{p}f}' if ((ss > a) & (ss <= min(c, s[-1]))).any() else '      -' for a, c in b))
