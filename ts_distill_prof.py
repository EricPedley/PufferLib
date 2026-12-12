"""Time the parts of a DAgger rollout step (ts_distill_wp.py's host loop): the env's obs, the
host-device copies, the teacher and student steps, the labels, the env step.

    TAILSITTER_COURSES=ocean/tailsitter/courses/train300.dat LIB=ts_distill5/libdistill_wp_gpu.so \
      ~/code/PufferLib-tailsitter/.venv/bin/python ts_distill_prof.py [N_ENVS]
    CFG='{"21":0,"27":0}' ...   (override distill_wp_lib.c config entries: here INS and wind estimate off)

2026-12-11: the CPU library spent 95% in the env step (the plant's aero, ~14K env-steps/s a core;
the INS and wind negligible); the GPU library ~300-560K env-steps/s.
"""
import sys, os, time, numpy as np, torch
P5 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P5)
import ts_distill_wp as D
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
import json
cfg = [1.0, 0.15, 29.334247056394815, 0.4286837081424892, 1, 1.0, 3000, 1, 10.0, 50.0, 60.0, 1, 1, 10.0, 0.7, 10.0, 6.0, 8.0, 5.0, 0.1, 0.6, 1, 2.0, 0, 45.0, 0.64, 2, 1, 0.3, 6.0]
for k, v in json.loads(os.environ.get('CFG', '{}')).items(): cfg[int(k)] = v
env = D.Envs(os.environ.get("LIB", f"{P5}/ts_distill5/libdistill_wp6.so"), n, cfg); dev = torch.device("cuda")
T = D.MinGRUPolicy(env.n_tobs, 4, 256, 2).to(dev); T.load_flat(np.fromfile(f"{P5}/ts_logs/ft_westim_gen.bin", np.float32))
St = D.MinGRUPolicy(env.n_obs, 4, 64, 2).to(dev); pass
ht, hs = T.zero_state(n, dev), St.zero_state(n, dev); who = np.zeros(n, np.int32)
tm = dict(obs=0, h2d=0, teacher=0, student=0, d2h=0, targets=0, step=0)
def tic(): torch.cuda.synchronize(); return time.perf_counter()
K = 200
with torch.no_grad():
    for k in range(K + 20):
        t0 = tic(); to, so = env.obs(); t1 = tic()
        tt, ss = torch.as_tensor(to, device=dev), torch.as_tensor(so, device=dev); t2 = tic()
        mt, _, ht = T.step(tt, ht); t3 = tic()
        ms, _, hs = St.step(ss, hs); t4 = tic()
        at, as_ = torch.tanh(mt).cpu().numpy(), torch.tanh(ms).cpu().numpy(); t5 = tic()
        y = env.targets(at); t6 = tic()
        out = env.step(as_, at, who); t7 = tic()
        if k >= 20:
            for key, dt in zip(tm, [t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t6-t5, t7-t6]): tm[key] += dt
tot = sum(tm.values())
print(f"n {n}: {tot / K * 1e3:.2f} ms / step -> {n * K / tot / 1e3:.0f}K env-steps/s; " + ", ".join(f"{k} {v / tot * 100:.0f}%" for k, v in tm.items()))
