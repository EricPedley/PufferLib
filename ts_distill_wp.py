"""Distill the tracking policy into a waypoint student by DAgger
(ocean/tailsitter/distill_wp_lib.c, ts_wp.h): the teacher sees the planned
lap's reference (the tracking observation), the student only the next 3
gates (no reference trajectory), both of the same state -- the INS estimate
with no oracle wind for flight; labels are the teacher's plant input in the
student's action space (about the hover trim).  Otherwise as ts_distill5.py:

Compress a tracking policy into a small one by DAgger (PufferLib 5.0 env,
ocean/tailsitter/distill_lib.c): teacher and student see the same
observation -- for flight, the INS estimate with no oracle wind (ins=1,
oracle=0) -- each iteration rolls the envs out T steps, a fraction beta flown
by the teacher, the rest by the student, the teacher labelling every step;
the student trains by BPTT on the last few iterations.  beta goes beta0 -> 0.

The student is PufferLib's MinGRU in its float layout (export_bf.py,
`puffer train --base.load_model_path` read it).

    cc -O3 -march=native -fopenmp -shared -fPIC -DTS_WIND_OBS -o ts_distill5/libdistill_wp.so ocean/tailsitter/distill_wp_lib.c -lm
    ~/code/PufferLib-tailsitter/.venv/bin/python ts_distill_wp.py --teacher T.bin --hidden 64 --out S.bin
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

    def seq(self, O, h0, D, M):
        """step() over a whole sequence (T, B, obs) from states h0, with episode starts D and
        decisions M (T, B) as the training loop applies them (h *= 1 - D before a step; no update
        where M = 0), at once: the gates depend only on the layer's input, so each layer's state is
        a linear recurrence s_t = a_t s_(t-1) + b_t, solved by a log-depth (Hillis-Steele) scan."""
        x = O @ self.We.T
        for i, W in enumerate(self.Wl):
            hid, gate, proj = (x @ W.T).chunk(3, -1)
            g = torch.where(hid >= 0, hid + 0.5, torch.sigmoid(hid))
            z = torch.sigmoid(gate) * M[..., None]
            a = (1 - D)[..., None] * (1 - z)
            b = z * g
            b = torch.cat([b[:1] + a[:1] * h0[i][None], b[1:]])
            k = 1
            while k < a.shape[0]:
                b = torch.cat([b[:k], a[k:] * b[:-k] + b[k:]])
                a = torch.cat([a[:k], a[k:] * a[:-k]])
                k *= 2
            p = torch.sigmoid(proj)
            x = p * b + (1 - p) * x
        return (x @ self.Wd.T)[..., :self.act]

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
        self.L.dl_obs.argtypes = [fp, fp]
        self.L.dl_targets.argtypes = [fp, fp]
        self.L.dl_step.argtypes = [fp, fp, ip, fp]
        c = np.ascontiguousarray(cfg, np.float64)
        self.n = n
        self.n_tobs = self.L.dl_init(n, DATA.encode(), c.ctypes.data_as(dp))
        self.n_obs = self.L.dl_student_obs_size()
        self.to = np.zeros((n, self.n_tobs), np.float32)
        self.o = np.zeros((n, self.n_obs), np.float32)
        self.fp, self.ip = fp, ip
        # the GPU library (distill_wp_gpu.cu): device-pointer calls, the rollout stays on the GPU
        self.dev = hasattr(self.L, "dl_step_d")
        if self.dev:
            vp = ctypes.c_void_p
            self.L.dl_obs_d.argtypes = [vp, vp]
            self.L.dl_targets_d.argtypes = [vp, vp]
            self.L.dl_step_d.argtypes = [vp, vp, vp, vp]

    # device mode (torch CUDA tensors, contiguous float32 / int32)
    def obs_d(self, to, so):
        self.L.dl_obs_d(to.data_ptr(), so.data_ptr())

    def targets_d(self, a_t, out):
        self.L.dl_targets_d(a_t.data_ptr(), out.data_ptr())

    def step_d(self, a_s, a_t, who, out):
        self.L.dl_step_d(a_s.data_ptr(), a_t.data_ptr(), who.data_ptr(), out.data_ptr())

    def obs(self):
        self.L.dl_obs(self.to.ctypes.data_as(self.fp), self.o.ctypes.data_as(self.fp))
        return self.to, self.o

    def targets(self, a_t):
        a = np.ascontiguousarray(a_t, np.float32)
        out = np.zeros_like(a)
        self.L.dl_targets(a.ctypes.data_as(self.fp), out.ctypes.data_as(self.fp))
        return out

    def step(self, a_s, a_t, who):
        out = np.zeros((self.n, 4), np.float32)
        a_s = np.ascontiguousarray(a_s, np.float32)
        a_t = np.ascontiguousarray(a_t, np.float32)
        w = np.ascontiguousarray(who, np.int32)
        self.L.dl_step(a_s.ctypes.data_as(self.fp), a_t.ctypes.data_as(self.fp), w.ctypes.data_as(self.ip),
                       out.ctypes.data_as(self.fp))
        return out


def rollout_d(a, env, teacher, student, dev, st, who_np):
    """The training rollout of a.T steps with the envs on the GPU (env.dev): as the host loop in
    main(), every array a torch tensor on the device, no host round trips or syncs per step.
    st: the carried state dict (ht, hs, ph, hold, new).  Returns O, Y, D, M and the stats S, G."""
    n, T = a.n, a.T
    who = torch.as_tensor(who_np, device=dev, dtype=torch.int32)
    O = torch.zeros(T, n, env.n_obs, device=dev)
    Y = torch.zeros(T, n, 4, device=dev)
    D = torch.zeros(T, n, device=dev)
    M = torch.zeros(T, n, device=dev)
    to = torch.zeros(n, env.n_tobs, device=dev)
    out = torch.zeros(n, 4, device=dev)
    wf = who.float()
    acc = torch.zeros(2, 4, device=dev)          # per who: steps, ends, crashes, gates
    ht, hs, ph, hold, new = st["ht"], st["hs"], st["ph"], st["hold"], st["new"]
    with torch.no_grad():
        for k in range(T):
            env.obs_d(to, O[k])
            D[k] = new
            dec = ph % a.decim == 0
            M[k] = dec.float()
            mt, _, ht = teacher.step(to, ht)
            ms, _, hn = student.step(O[k], hs)
            hs = torch.where(dec[None, :, None], hn, hs)
            a_t = torch.tanh(mt).contiguous()
            hold = torch.where(dec[:, None], torch.tanh(ms), hold).contiguous()
            env.targets_d(a_t, Y[k])
            env.step_d(hold, a_t, who, out)
            done = out[:, 0] > 0
            ph = (ph + 1) * (~done)
            df = done.float()
            row = torch.stack([torch.ones_like(df), df, out[:, 1] * df, out[:, 2]], 1)
            acc[0] += ((1 - wf)[:, None] * row).sum(0)
            acc[1] += (wf[:, None] * row).sum(0)
            new = df
            m = (1 - df)[None, :, None]
            ht, hs = ht * m, hs * m
    st.update(ht=ht, hs=hs, ph=ph, hold=hold, new=new)
    c = acc.cpu().numpy()
    S = {w: [int(c[w, 0]), int(c[w, 1]), int(c[w, 2])] for w in (0, 1)}
    G = [float(c[0, 3]), float(c[1, 3])]
    return O, Y, D, M, S, G


def evaluate(a, env, teacher, student, dev):
    """Fly one policy (beta 0: the student; --eval-teacher: the teacher) for a.eval x T steps."""
    who = np.full(a.n, 1 if a.eval_teacher else 0, np.int32)
    ht, hs = teacher.zero_state(a.n, dev), student.zero_state(a.n, dev)
    steps = crashes = ends = gates = 0
    errs = []
    ph, hold = np.zeros(a.n, np.int64), np.zeros((a.n, 4), np.float32)
    with torch.no_grad():
        for _ in range(a.eval * a.T):
            to, so = env.obs()
            mt, _, ht = teacher.step(torch.as_tensor(to, device=dev), ht)
            ms, _, hn = student.step(torch.as_tensor(so, device=dev), hs)
            dec = ph % a.decim == 0
            md = torch.as_tensor(dec, device=dev)[None, :, None]
            hs = torch.where(md, hn, hs)
            hold[dec] = torch.tanh(ms).cpu().numpy()[dec]
            out = env.step(hold, torch.tanh(mt).cpu().numpy(), who)
            done = out[:, 0] > 0
            ph += 1
            ph[done] = 0
            steps += a.n
            crashes += int(out[done, 1].sum())
            ends += int(done.sum())
            g = out[:, 2] > 0
            gates += int(g.sum())
            errs += list(out[g, 3])
            if done.any():
                m = torch.as_tensor(~done, device=dev, dtype=torch.float32)[None, :, None]
                ht, hs = ht * m, hs * m
    e = np.array(errs) if errs else np.array([np.nan])
    t10 = steps * 0.004 / 10
    print(f"{'teacher' if a.eval_teacher else 'student'}: {steps * 0.004 / 3600:.1f} h flown; crashes/10 s {crashes / t10:.4f} "
          f"(episodes ended {ends}); gates/10 s {gates / t10:.2f}; gate error mean {np.nanmean(e):.2f} m, "
          f"median {np.nanmedian(e):.2f}, >1 m {100 * np.mean(e > 1.0):.1f}%, >2 m {100 * np.mean(e > 2.0):.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", default=os.path.join(HERE, "ts_distill5/libdistill_wp3.so"))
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
    ap.add_argument("--wind-est", type=int, default=0, help="1: the INS estimates the wind; the student sees it (+3 obs)")
    ap.add_argument("--course-mode", type=int, default=0, help="0 the lap, 1 random courses ($TAILSITTER_COURSES), 2 any")
    ap.add_argument("--eval", type=int, default=0, help="only evaluate: the student (or --eval-teacher) for this many iterations")
    ap.add_argument("--eval-teacher", action="store_true")
    ap.add_argument("--s-act-el", type=float, default=45.0, help="the student's elevon range about the trim, deg")
    ap.add_argument("--s-act-pwm", type=float, default=0.64)
    ap.add_argument("--p-start-zero", type=float, default=0.15, help="episodes from the start of the lap (else mid-lap)")
    ap.add_argument("--p-hover", type=float, default=0.0, help="of those, the share engaging from a pilot's hover near the start")
    ap.add_argument("--hover-r", type=float, default=6.0, help="the hover's horizontal offset from the start, at most (m)")
    ap.add_argument("--smooth", type=float, default=0.0, help="action-rate penalty: this x the mean squared change of the "
                    "student's action between its decisions (tanh units), added to the loss")
    ap.add_argument("--label-lp", type=float, default=0.0, help="low-pass the teacher's labels along time, zero phase, at this "
                    "many Hz (2nd-order Butterworth, filtfilt) before training on them; 0 off")
    ap.add_argument("--scan", type=int, default=1, help="1: BPTT through MinGRU.seq (a parallel scan over time); "
                    "0: the step loop (the same gradients, ~T sequential steps)")
    ap.add_argument("--decim", type=int, default=1, help="the student decides every this many env steps (4 ms each), "
                    "holding its action between; the teacher still labels at every step")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    # dr_scale, p_start_zero, act_el, act_pwm, obs_noise, noise_cap, max_steps, seed, ground, ground_max,
    # max_pos_err, ref_sync, wind_model, w20_max, wind_pow, wind_alt, gust_vref, wind_steady_max,
    # gust_std_max, gust_tau_min, gust_tau_max, ins, ins_scale, oracle, s_act_el, s_act_pwm, course_mode,
    # wind_est, p_hover, hover_r
    cfg = [1.0, a.p_start_zero, a.act_el, a.act_pwm, 1, 1.0, a.max_steps, a.seed, a.ground, a.ground_max,
           a.max_pos_err, 1, 1, a.w20_max, a.wind_pow, 10.0, 6.0, 8.0, 5.0, 0.1, 0.6, 1, a.ins_scale, 0,
           a.s_act_el, a.s_act_pwm, a.course_mode, a.wind_est, a.p_hover, a.hover_r]
    env = Envs(a.lib, a.n, cfg)
    teacher = MinGRUPolicy(env.n_tobs, 4, a.t_hidden, a.t_layers).to(dev)
    teacher.load_flat(np.fromfile(a.teacher, np.float32))
    teacher.requires_grad_(False)
    student = MinGRUPolicy(env.n_obs, 4, a.hidden, a.layers).to(dev)
    if a.init:
        student.load_flat(np.fromfile(a.init, np.float32))
    n_par = sum(p.numel() for p in student.parameters())
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.05)
    ht, hs = teacher.zero_state(a.n, dev), student.zero_state(a.n, dev)
    ph, hold = np.zeros(a.n, np.int64), np.zeros((a.n, 4), np.float32)   # steps since the episode's start; the student's held action
    data = []
    print(f"teacher obs {env.n_tobs}, student obs {env.n_obs}, student {a.layers} x {a.hidden} ({n_par} weights), {a.n} envs x {a.T} steps / iteration",
          flush=True)
    if a.eval:
        evaluate(a, env, teacher, student, dev)
        return
    st = dict(ht=ht, hs=hs, ph=torch.zeros(a.n, dtype=torch.int64, device=dev), hold=torch.zeros(a.n, 4, device=dev),
              new=torch.zeros(a.n, device=dev))
    for it in range(a.iters):
        t0 = time.time()
        beta = max(0.0, a.beta0 * (1.0 - it / a.beta_iters))
        who = (np.random.rand(a.n) < beta).astype(np.int32)
        if env.dev:
            h0 = st["hs"].clone()
            O, Y, D, M, S, G = rollout_d(a, env, teacher, student, dev, st, who)
            if a.label_lp > 0:
                from scipy.signal import butter, filtfilt
                bb, aa = butter(2, a.label_lp, fs=1.0 / 0.004)
                Y = torch.as_tensor(filtfilt(bb, aa, Y.cpu().numpy(), axis=0).astype(np.float32), device=dev)
            data.append((O, Y, D, M, h0))
            data = data[-a.keep:]
        else:
            O = np.zeros((a.T, a.n, env.n_obs), np.float32)
            Y = np.zeros((a.T, a.n, 4), np.float32)
            D = np.zeros((a.T, a.n), np.float32)
            M = np.zeros((a.T, a.n), np.float32)
            h0 = hs.clone()
            S = {0: [0, 0, 0], 1: [0, 0, 0]}        # steps, episodes ended, crashes
            G = [0.0, 0.0]                          # gates crossed (true position)
            new = np.zeros(a.n, np.float32)
            with torch.no_grad():
                for k in range(a.T):
                    to, so = env.obs()
                    O[k], D[k] = so, new
                    dec = ph % a.decim == 0
                    M[k] = dec
                    mt, _, ht = teacher.step(torch.as_tensor(to, device=dev), ht)
                    ms, _, hn = student.step(torch.as_tensor(so, device=dev), hs)
                    hs = torch.where(torch.as_tensor(dec, device=dev)[None, :, None], hn, hs)
                    a_t = torch.tanh(mt).cpu().numpy()
                    hold[dec] = torch.tanh(ms).cpu().numpy()[dec]
                    Y[k] = env.targets(a_t)
                    out = env.step(hold, a_t, who)
                    done = out[:, 0] > 0
                    ph += 1
                    ph[done] = 0
                    G[0] += float(out[who == 0, 2].sum()); G[1] += float(out[who == 1, 2].sum())
                    for w in (0, 1):
                        S[w][0] += int((who == w).sum())
                        S[w][1] += int((done & (who == w)).sum())
                        S[w][2] += int(out[done & (who == w), 1].sum())
                    new = done.astype(np.float32)
                    if done.any():
                        m = torch.as_tensor(~done, device=dev, dtype=torch.float32)[None, :, None]
                        ht, hs = ht * m, hs * m
            if a.label_lp > 0:
                from scipy.signal import butter, filtfilt
                bb, aa = butter(2, a.label_lp, fs=1.0 / 0.004)
                Y = filtfilt(bb, aa, Y, axis=0).astype(np.float32)
            data.append((torch.as_tensor(O, device=dev), torch.as_tensor(Y, device=dev), torch.as_tensor(D, device=dev),
                         torch.as_tensor(M, device=dev), h0))
            data = data[-a.keep:]
        t1 = time.time()
        losses = []
        for _ in range(a.grad_steps):
            j = np.random.randint(len(data))
            Oj, Yj, Dj, Mj, Hj = data[j]
            idx = torch.as_tensor(np.random.choice(a.n, min(a.batch, a.n), replace=False), device=dev)
            h = Hj[:, idx].detach()
            if a.scan and a.decim == 1:
                ak = torch.tanh(student.seq(Oj[:, idx], h, Dj[:, idx], Mj[:, idx]))
                Mi, Di = Mj[:, idx], Dj[:, idx]
                loss = (((ak - Yj[:, idx]) ** 2).mean(-1) * Mi).sum()
                if a.smooth > 0:
                    loss = loss + a.smooth * (((ak[1:] - ak[:-1]) ** 2).mean(-1) * Mi[1:] * (1 - Di[1:])).sum()
                loss = loss / Mi.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
                continue
            loss = 0.0
            sm = 0.0
            ap_ = None                          # the student's last decision (tanh), for the action-rate penalty
            for k in range(a.T):
                h = h * (1 - Dj[k, idx])[None, :, None]
                mean, _, hn = student.step(Oj[k, idx], h)
                mk = Mj[k, idx]
                h = torch.where(mk[None, :, None] > 0, hn, h)
                ak = torch.tanh(mean)
                loss = loss + (((ak - Yj[k, idx]) ** 2).mean(-1) * mk).sum()
                if a.smooth > 0:
                    if ap_ is not None:
                        sm = sm + (((ak - ap_) ** 2).mean(-1) * mk * (1 - Dj[k, idx])).sum()
                    ap_ = torch.where(mk[:, None] > 0, ak, ap_ if ap_ is not None else ak)
            loss = (loss + a.smooth * sm) / Mj[:, idx].sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        per10 = lambda w: S[w][2] / max(S[w][0] * 0.004, 1e-9) * 10
        g10 = lambda w: G[w] / max(S[w][0] * 0.004, 1e-9) * 10
        print(f"it {it:3d} beta {beta:.2f}  loss {np.mean(losses):.5f}  per 10 s flown: student crashes {per10(0):.3f}"
              f" gates {g10(0):.2f} | teacher {per10(1):.3f} {g10(1):.2f}  [{t1 - t0:.0f}+{time.time() - t1:.0f} s]",
              flush=True)
        if it % 10 == 9 or it == a.iters - 1:
            student.flat().tofile(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
