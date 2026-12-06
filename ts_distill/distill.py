"""Distill the tracking policy (ocean/tailsitter's `final600`: sees the planned
lap's reference and feedforward) into a waypoint-only student
(ocean/tailsitter_wp's observation: the next 3 gates and their nominal
speeds), by DAgger.

The C envs (distill_lib.c, OpenMP) give both observations of one state.  Each
iteration rolls out the envs for T steps -- a fraction beta of them flown by
the teacher, the rest by the student -- with the teacher labelling every
state (its action mapped into the student's action space), then trains the
student by BPTT on the last few iterations' sequences.  beta goes 1 -> 0.

The student is PufferLib's MinGRU policy (encoder, MinGRU layers with
highway, decoder: no biases) saved in its float weight layout, so bench_wp.py
runs it and `puffer train --load-model-path` can fine-tune it.

    .venv/bin/python ts_distill/distill.py --out ts_distill/student.bin [--iters 150]
"""

import argparse
import ctypes
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "ocean/tailsitter/tailsitter.dat")
TEACHER = os.path.join(ROOT, "ts_bench/final600.bin")


class MinGRUPolicy(torch.nn.Module):
    """PufferLib 4.0's policy: x = W_e o; per layer [h, gate, proj] = W x,
    s' = s + sigmoid(gate) (g(h) - s), x = sigmoid(proj) s' + (1 - sigmoid(proj)) x;
    [mean, value] = W_d x.  g(h) = h + 0.5 (h >= 0) else sigmoid(h)."""

    def __init__(self, obs, act, hidden, layers):
        super().__init__()
        self.obs, self.act, self.H, self.L = obs, act, hidden, layers
        self.We = torch.nn.Parameter(torch.randn(hidden, obs) * np.sqrt(2.0 / obs))
        self.Wd = torch.nn.Parameter(torch.randn(act + 1, hidden) * 0.01 / np.sqrt(hidden))
        self.logstd = torch.nn.Parameter(torch.full((act,), -1.5))
        self.Wl = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(3 * hidden, hidden) / np.sqrt(hidden))
                                          for _ in range(layers)])

    def step(self, o, h):
        x = o @ self.We.T
        hs = []
        for i, W in enumerate(self.Wl):
            hid, gate, proj = (x @ W.T).chunk(3, -1)
            g = torch.where(hid >= 0, hid + 0.5, torch.sigmoid(hid))
            s = h[i] + torch.sigmoid(gate) * (g - h[i])
            p = torch.sigmoid(proj)
            x = p * s + (1 - p) * x
            hs.append(s)
        y = x @ self.Wd.T
        return y[:, :self.act], y[:, self.act], torch.stack(hs)

    def zero_state(self, B, device):
        return torch.zeros(self.L, B, self.H, device=device)

    def flat(self):
        return torch.cat([self.We.reshape(-1), self.Wd.reshape(-1), self.logstd.reshape(-1)]
                         + [W.reshape(-1) for W in self.Wl]).detach().float().cpu().numpy()

    def load_flat(self, w):
        w = torch.as_tensor(w)
        off = 0
        for p in [self.We, self.Wd, self.logstd] + list(self.Wl):
            n = p.numel()
            p.data.copy_(w[off:off + n].reshape(p.shape))
            off += n
        assert off == len(w), (off, len(w))


class Envs:
    def __init__(self, n, cfg):
        self.L = ctypes.CDLL(os.path.join(HERE, "libdistill.so"))
        fp, dp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.L.dl_init.argtypes = [ctypes.c_int, ctypes.c_char_p, dp]
        self.L.dl_obs.argtypes = [fp, fp]
        self.L.dl_targets.argtypes = [fp, fp]
        self.L.dl_step.argtypes = [fp, fp, ip, fp]
        c = np.ascontiguousarray(cfg, np.float64)
        self.n = n
        self.n_obs = self.L.dl_init(n, DATA.encode(), c.ctypes.data_as(dp))
        self.n_tobs = self.L.dl_teacher_obs_size()
        self.so = np.zeros((n, self.n_obs), np.float32)
        self.to = np.zeros((n, self.n_tobs), np.float32)
        self.fp = fp

    def obs(self):
        self.L.dl_obs(self.so.ctypes.data_as(self.fp), self.to.ctypes.data_as(self.fp))
        return self.so, self.to

    def targets(self, a_teacher):
        a = np.ascontiguousarray(a_teacher, np.float32)
        out = np.zeros_like(a)
        self.L.dl_targets(a.ctypes.data_as(self.fp), out.ctypes.data_as(self.fp))
        return out

    def step(self, a_student, a_teacher, who):
        out = np.zeros((self.n, 4), np.float32)
        a_s = np.ascontiguousarray(a_student, np.float32)
        a_t = np.ascontiguousarray(a_teacher, np.float32)
        w = np.ascontiguousarray(who, np.int32)
        self.L.dl_step(a_s.ctypes.data_as(self.fp), a_t.ctypes.data_as(self.fp),
                       w.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), out.ctypes.data_as(self.fp))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "student.bin"))
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--beta-iters", type=int, default=40, help="iterations over which beta goes 1 -> 0")
    ap.add_argument("--keep", type=int, default=6, help="iterations of data kept")
    ap.add_argument("--grad-steps", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dr", type=float, default=1.0)
    ap.add_argument("--act-el", type=float, default=45.0)
    ap.add_argument("--act-pwm", type=float, default=0.64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="student weights to start from")
    # wind (ocean/tailsitter/wind.h); --wind-steady 0 keeps the legacy ranges
    ap.add_argument("--wind-steady", type=float, default=0.0, help="max steady horizontal wind, m/s")
    ap.add_argument("--wind-vert", type=float, default=0.5)
    ap.add_argument("--gust-max", type=float, default=0.5, help="max OU gust std per axis, m/s")
    ap.add_argument("--tau-min", type=float, default=0.1)
    ap.add_argument("--tau-max", type=float, default=0.6)
    ap.add_argument("--beta0", type=float, default=1.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cfg = [a.dr, 0.3, 1.0, 5.0, a.act_el, a.act_pwm, 1, 1.0, 5000, a.seed,
           a.wind_steady, a.wind_vert, a.gust_max, a.tau_min, a.tau_max]
    env = Envs(a.n, cfg)
    teacher = MinGRUPolicy(env.n_tobs, 4, 256, 2).to(dev)
    teacher.load_flat(np.fromfile(a.teacher, np.float32))
    teacher.requires_grad_(False)
    student = MinGRUPolicy(env.n_obs, 4, 256, 2).to(dev)
    if a.init:
        student.load_flat(np.fromfile(a.init, np.float32))
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    ht, hs = teacher.zero_state(a.n, dev), student.zero_state(a.n, dev)
    data = []
    print(f"student obs {env.n_obs}, teacher obs {env.n_tobs}, {a.n} envs x {a.T} steps per iteration", flush=True)
    for it in range(a.iters):
        t0 = time.time()
        beta = max(0.0, a.beta0 * (1.0 - it / a.beta_iters))
        who = (np.random.rand(a.n) < beta).astype(np.int32)
        O = np.zeros((a.T, a.n, env.n_obs), np.float32)
        Y = np.zeros((a.T, a.n, 4), np.float32)
        D = np.zeros((a.T, a.n), np.float32)       # 1: this step's obs starts a new episode
        h0 = hs.clone()
        stats = dict(ep=0, crash=0, gates=0, miss=0, steps=0)
        tstats = dict(ep=0, crash=0, gates=0, miss=0, steps=0)
        new = np.zeros(a.n, np.float32)
        with torch.no_grad():
            for k in range(a.T):
                so, to = env.obs()
                O[k], D[k] = so, new
                mean_t, _, ht = teacher.step(torch.as_tensor(to, device=dev), ht)
                mean_s, _, hs = student.step(torch.as_tensor(so, device=dev), hs)
                a_t = torch.tanh(mean_t).cpu().numpy()
                a_s = torch.tanh(mean_s).cpu().numpy()
                Y[k] = env.targets(a_t)
                out = env.step(a_s, a_t, who)
                done = out[:, 0] > 0
                stats["steps"] += int((who == 0).sum())
                tstats["steps"] += int((who == 1).sum())
                new = done.astype(np.float32)
                if done.any():
                    m = torch.as_tensor(~done, device=dev, dtype=torch.float32)[None, :, None]
                    ht, hs = ht * m, hs * m
                    for S, w in ((stats, 0), (tstats, 1)):
                        st = done & (who == w)
                        S["ep"] += int(st.sum())
                        S["crash"] += int(out[st, 1].sum())
                        S["gates"] += float(out[st, 2].sum())
                        S["miss"] += int((out[st, 3] > 0).sum())
        data.append((torch.as_tensor(O, device=dev), torch.as_tensor(Y, device=dev),
                     torch.as_tensor(D, device=dev), h0))
        data = data[-a.keep:]
        t1 = time.time()
        # BPTT on random sequences of the kept data
        losses = []
        for _ in range(a.grad_steps):
            j = np.random.randint(len(data))
            Oj, Yj, Dj, Hj = data[j]
            idx = torch.as_tensor(np.random.choice(a.n, min(a.batch, a.n), replace=False), device=dev)
            h = Hj[:, idx].detach()
            loss = 0.0
            for k in range(a.T):
                h = h * (1 - Dj[k, idx])[None, :, None]
                mean, _, h = student.step(Oj[k, idx], h)
                loss = loss + ((torch.tanh(mean) - Yj[k, idx]) ** 2).mean()
            loss = loss / a.T
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        # per 10 s flown: crashes, episodes with a miss, gates
        per10 = lambda S, k: S[k] / max(S["steps"] * 0.004, 1e-9) * 10
        fmt = lambda S: (f"crash/10s {per10(S, 'crash'):.2f} miss-ep/10s {per10(S, 'miss'):.2f}"
                         if S["steps"] else "-")
        print(f"it {it:3d} beta {beta:.2f}  loss {np.mean(losses):.4f}  student {fmt(stats)} | teacher {fmt(tstats)}  "
              f"[{t1 - t0:.0f}+{time.time() - t1:.0f} s]", flush=True)
        if it % 10 == 9 or it == a.iters - 1:
            student.flat().tofile(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
