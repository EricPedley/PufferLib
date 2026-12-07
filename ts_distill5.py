"""Compress a tracking policy into a small one by DAgger (PufferLib 5.0 env,
ocean/tailsitter/distill_lib.c): teacher and student see the same
observation -- for flight, the INS estimate with no oracle wind (ins=1,
oracle=0) -- each iteration rolls the envs out T steps, a fraction beta flown
by the teacher, the rest by the student, the teacher labelling every step;
the student trains by BPTT on the last few iterations.  beta goes beta0 -> 0.

The student is PufferLib's MinGRU in its float layout (export_bf.py,
`puffer train --base.load_model_path` read it).

    TS_BUILD: cc -O3 -march=native -fopenmp -shared -fPIC -DTS_WIND_OBS -o ts_distill5/libdistill5.so ocean/tailsitter/distill_lib.c -lm
    ~/code/PufferLib-tailsitter/.venv/bin/python ts_distill5.py --teacher T.bin --hidden 64 --out S.bin
"""

import argparse
import ctypes
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "ocean/tailsitter/tailsitter.dat")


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
    def __init__(self, lib, n, cfg):
        self.L = ctypes.CDLL(lib)
        fp, dp, ip = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        self.L.dl_init.argtypes = [ctypes.c_int, ctypes.c_char_p, dp]
        self.L.dl_obs.argtypes = [fp]
        self.L.dl_step.argtypes = [fp, fp, ip, fp]
        c = np.ascontiguousarray(cfg, np.float64)
        self.n = n
        self.n_obs = self.L.dl_init(n, DATA.encode(), c.ctypes.data_as(dp))
        self.o = np.zeros((n, self.n_obs), np.float32)
        self.fp, self.ip = fp, ip

    def obs(self):
        self.L.dl_obs(self.o.ctypes.data_as(self.fp))
        return self.o

    def step(self, a_s, a_t, who):
        out = np.zeros((self.n, 4), np.float32)
        a_s = np.ascontiguousarray(a_s, np.float32)
        a_t = np.ascontiguousarray(a_t, np.float32)
        w = np.ascontiguousarray(who, np.int32)
        self.L.dl_step(a_s.ctypes.data_as(self.fp), a_t.ctypes.data_as(self.fp), w.ctypes.data_as(self.ip),
                       out.ctypes.data_as(self.fp))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", default=os.path.join(HERE, "ts_distill5/libdistill5.so"))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--t-hidden", type=int, default=256)
    ap.add_argument("--t-layers", type=int, default=2)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--beta-iters", type=int, default=40)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--grad-steps", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None)
    # the env (config/tailsitter.ini's names)
    ap.add_argument("--act-el", type=float, default=29.334247056394815)
    ap.add_argument("--act-pwm", type=float, default=0.4286837081424892)
    ap.add_argument("--ground", type=float, default=10.0)
    ap.add_argument("--ground-max", type=float, default=50.0)
    ap.add_argument("--max-pos-err", type=float, default=60.0)
    ap.add_argument("--w20-max", type=float, default=10.0)
    ap.add_argument("--wind-pow", type=float, default=0.7)
    ap.add_argument("--ins-scale", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=3000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    # dr_scale, p_start_zero, act_el, act_pwm, obs_noise, noise_cap, max_steps, seed, ground, ground_max,
    # max_pos_err, ref_sync, wind_model, w20_max, wind_pow, wind_alt, gust_vref, wind_steady_max,
    # gust_std_max, gust_tau_min, gust_tau_max, ins, ins_scale, oracle
    cfg = [1.0, 0.15, a.act_el, a.act_pwm, 1, 1.0, a.max_steps, a.seed, a.ground, a.ground_max,
           a.max_pos_err, 1, 1, a.w20_max, a.wind_pow, 10.0, 6.0, 8.0, 5.0, 0.1, 0.6, 1, a.ins_scale, 0]
    env = Envs(a.lib, a.n, cfg)
    teacher = MinGRUPolicy(env.n_obs, 4, a.t_hidden, a.t_layers).to(dev)
    teacher.load_flat(np.fromfile(a.teacher, np.float32))
    teacher.requires_grad_(False)
    student = MinGRUPolicy(env.n_obs, 4, a.hidden, a.layers).to(dev)
    if a.init:
        student.load_flat(np.fromfile(a.init, np.float32))
    n_par = sum(p.numel() for p in student.parameters())
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.05)
    ht, hs = teacher.zero_state(a.n, dev), student.zero_state(a.n, dev)
    data = []
    print(f"obs {env.n_obs}, student {a.layers} x {a.hidden} ({n_par} weights), {a.n} envs x {a.T} steps / iteration",
          flush=True)
    for it in range(a.iters):
        t0 = time.time()
        beta = max(0.0, a.beta0 * (1.0 - it / a.beta_iters))
        who = (np.random.rand(a.n) < beta).astype(np.int32)
        O = np.zeros((a.T, a.n, env.n_obs), np.float32)
        Y = np.zeros((a.T, a.n, 4), np.float32)
        D = np.zeros((a.T, a.n), np.float32)
        h0 = hs.clone()
        S = {0: [0, 0, 0], 1: [0, 0, 0]}        # steps, episodes ended, crashes
        new = np.zeros(a.n, np.float32)
        with torch.no_grad():
            for k in range(a.T):
                o = torch.as_tensor(env.obs(), device=dev)
                O[k], D[k] = env.o, new
                mt, _, ht = teacher.step(o, ht)
                ms, _, hs = student.step(o, hs)
                a_t = torch.tanh(mt).cpu().numpy()
                a_s = torch.tanh(ms).cpu().numpy()
                Y[k] = a_t
                out = env.step(a_s, a_t, who)
                done = out[:, 0] > 0
                for w in (0, 1):
                    S[w][0] += int((who == w).sum())
                    S[w][1] += int((done & (who == w)).sum())
                    S[w][2] += int(out[done & (who == w), 1].sum())
                new = done.astype(np.float32)
                if done.any():
                    m = torch.as_tensor(~done, device=dev, dtype=torch.float32)[None, :, None]
                    ht, hs = ht * m, hs * m
        data.append((torch.as_tensor(O, device=dev), torch.as_tensor(Y, device=dev), torch.as_tensor(D, device=dev), h0))
        data = data[-a.keep:]
        t1 = time.time()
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
        sched.step()
        per10 = lambda w: S[w][2] / max(S[w][0] * 0.004, 1e-9) * 10
        print(f"it {it:3d} beta {beta:.2f}  loss {np.mean(losses):.5f}  crashes/10 s flown: student {per10(0):.3f}"
              f" teacher {per10(1):.3f}  [{t1 - t0:.0f}+{time.time() - t1:.0f} s]", flush=True)
        if it % 10 == 9 or it == a.iters - 1:
            student.flat().tofile(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
