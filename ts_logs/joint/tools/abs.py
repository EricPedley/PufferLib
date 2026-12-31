"""abs.py RUN...: training curves side by side at the same absolute steps (M)"""
import json, os, sys, numpy as np
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/scratch/'; B = [0, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 400]
for n, k, p in (('gates /10 s', 'env/good_gates_per_10s', 2), ('miss m', 'env/gate_miss_m', 2), ('crashes /10 s', 'env/crashes_per_10s', 2), ('acro err', 'env/acro_err_dps', 1), ('acro yaw', 'env/acro_yaw_dps', 1), ('hold m', 'env/hold_dist', 2), ('clipfrac', 'loss/clipfrac', 3)):
    if k.endswith('good_gates_per_10s'): print(f"{'up to M steps':21s}" + ''.join(f'{b:7d}' for b in B[1:]))
    for r in sys.argv[1:]:
        T = [json.loads(l) for l in open(D + r + '/train.jsonl') if l.endswith('}\n')]; s = np.array([t['agent_steps'] for t in T]) / 1e6; v = np.array([t.get(k, np.nan) for t in T], float)
        print(f'{n:14s}{r:7s}' + ''.join(f'{np.nanmean(v[m]):7.{p}f}' if (m := (s > a) & (s <= b)).any() else '      -' for a, b in zip(B, B[1:]))); n = ''
