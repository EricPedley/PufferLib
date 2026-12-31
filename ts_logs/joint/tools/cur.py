"""cur.py RUN [REF...]: training curves side by side at the same share of the run's schedule, ten columns"""
import json, os, sys, numpy as np
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/scratch/'
K = (('gates /10 s', 'env/good_gates_per_10s', 2), ('miss m', 'env/gate_miss_m', 2), ('crashes /10 s', 'env/crashes_per_10s', 2), ('acro err', 'env/acro_err_dps', 1), ('acro yaw', 'env/acro_yaw_dps', 2), ('hold m', 'env/hold_dist', 2), ('hold motors', 'env/hold_dpwm', 2), ('elevon step', 'env/acro_el_step', 1), ('return', 'env/episode_return', 0), ('kl', 'loss/kl', 4), ('clipfrac', 'loss/clipfrac', 3), ('value loss', 'loss/value', 3))
R = {}
for r in sys.argv[1:]:
    n = json.load(open(D + r + '/config.json'))['steps']; T = [json.loads(l) for l in open(D + r + '/train.jsonl') if l.endswith('}\n')]; R[r] = np.array([t['agent_steps'] / n for t in T]), T; e = [json.loads(l) for l in open(D + r + '/evals.jsonl') if l.endswith('}\n')] if os.path.exists(D + r + '/evals.jsonl') else []
    print(f"{r}: {T[-1]['agent_steps']/1e6:.0f} of {n/1e6:.0f}M, {T[-1]['SPS']/1e6:.2f}M/s" + (' ended' if os.path.exists(D + r + '/END') else '') + ' | ' + '; '.join(f"{x['agent_steps']/1e6:.0f}M clean {x['clean']:.0%} crash {x['crashed']:.0%} lap {x['lap_s']:.0f} miss {x['miss_p50']:.2f} hold {x['hold_m']:.2f} yaw {x['acro_yaw']:.1f}" for x in e[-3:]))
print(f"{'share of run':14s}{'':6s}" + ''.join(f'{i*10+10:7d}%' for i in range(10)))
for n, k, p in K:
    for r, (s, T) in R.items():
        v = np.array([t.get(k, np.nan) for t in T], float); print(f'{n:14s}{r:6s}' + ''.join(f'{np.nanmean(v[m]):8.{p}f}' if (m := (s > i / 10) & (s <= (i + 1) / 10)).any() else '       -' for i in range(10))); n = ''
