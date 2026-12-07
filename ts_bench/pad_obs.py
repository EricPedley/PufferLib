"""Pad a PufferLib MinGRU checkpoint's encoder with zero input columns (new
observations appended at the end): the padded policy acts exactly as before
until training gives the new inputs weight.
    python ts_bench/pad_obs.py IN.bin OUT.bin OBS_IN OBS_OUT [--hidden 256]"""
import sys
import numpy as np
src, dst, n_in, n_out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
H = int(sys.argv[sys.argv.index("--hidden") + 1]) if "--hidden" in sys.argv else 256
w = np.fromfile(src, np.float32)
enc = w[:H * n_in].reshape(H, n_in)
pad = np.zeros((H, n_out), np.float32)
pad[:, :n_in] = enc
out = np.concatenate([pad.reshape(-1), w[H * n_in:]])
out.tofile(dst)
print(f"{src}: {len(w)} -> {dst}: {len(out)} weights (encoder {H}x{n_in} -> {H}x{n_out})")
