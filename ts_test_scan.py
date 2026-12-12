"""MinGRUPolicy.seq (the parallel-scan BPTT) against the step loop on random data with episode
starts and decision masks: the same actions and gradients, and their times.
    ~/code/PufferLib-tailsitter/.venv/bin/python ts_test_scan.py
(2026-12-11: action difference 2e-6, gradient 4e-7, about half the time of the loop.)"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ts_distill_wp as D
torch.manual_seed(0); dev = torch.device("cuda")
st = D.MinGRUPolicy(45, 4, 64, 2).to(dev)
st.load_flat(np.fromfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ts_distill5/wp64w_gen.bin"), np.float32))
T, B = 512, 512
O = torch.randn(T, B, 45, device=dev); Y = torch.rand(T, B, 4, device=dev) * 2 - 1
Dm = (torch.rand(T, B, device=dev) < 0.003).float(); M = (torch.rand(T, B, device=dev) < 0.7).float()
h0 = torch.randn(2, B, 64, device=dev) * 0.3
def loop():
    h = h0; out = []
    for k in range(T):
        h = h * (1 - Dm[k])[None, :, None]
        mean, _, hn = st.step(O[k], h); h = torch.where(M[k][None, :, None] > 0, hn, h); out.append(mean)
    return torch.stack(out)
for f, name in [(loop, "loop"), (lambda: st.seq(O, h0, Dm, M), "scan")]:
    st.zero_grad(); torch.cuda.synchronize(); t0 = time.time()
    m = f(); l = (((torch.tanh(m) - Y) ** 2).mean(-1) * M).sum() / M.sum(); l.backward(); torch.cuda.synchronize()
    g = torch.cat([p.grad.reshape(-1) for p in st.parameters() if p.grad is not None]).clone()
    print(name, f"loss {l.item():.6f}  {time.time() - t0:.3f} s  grad norm {g.norm():.6f}")
    if name == "loop": m0, g0 = (torch.tanh(m) * M[..., None]).detach(), g
    else: print("max |action diff| on decisions", ((torch.tanh(m) * M[..., None]) - m0).abs().max().item(), " grad rel diff", ((g - g0).norm() / g0.norm()).item())
print("peak GPU mem GB", torch.cuda.max_memory_allocated() / 1e9)
