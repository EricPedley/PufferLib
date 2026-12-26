"""The flown joint policy (betaflight flight/rnn_policy_data.c, int8 with a scale per row) as a PufferLib
float checkpoint: the start of a retrain when its own checkpoint is out of reach.
    python ts_import_jf3.py RNN_POLICY_DATA.c OUT.bin [--logstd -1.8]
Layout (flap_simulation bench.MinGRUPolicy): encoder H x obs, decoder 5 x H (4 action means, the value),
logstd 4, the layers' 3H x H; each on a 4-float boundary."""
import argparse
import re

import numpy as np


def arr(txt, name):
    m = re.search(r"\b%s\[\d+\][^=]*=\s*\{([^}]*)\}" % name, txt)
    return np.array([float(v.strip().rstrip("f")) for v in m.group(1).split(",") if v.strip()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--logstd", type=float, default=-1.8)
    ap.add_argument("--obs", type=int, default=71)
    ap.add_argument("--bc-cols", type=int, default=0, help="zero encoder columns appended (a TS_BC build)")
    a = ap.parse_args()
    t = open(a.src).read()
    s = {k: arr(t, k) for k in ("rnn_We", "rnn_We_s", "rnn_Wl", "rnn_Wl_s", "rnn_Wd", "rnn_Wd_s")}
    H = len(s["rnn_We_s"])
    We = (s["rnn_We"].reshape(H, -1) * s["rnn_We_s"][:, None])
    assert np.all(We[:, a.obs:] == 0), "padding"
    Wd = s["rnn_Wd"].reshape(5, H) * s["rnn_Wd_s"][:, None]
    Wl = (s["rnn_Wl"].reshape(-1, H) * s["rnn_Wl_s"][:, None]).reshape(-1, 3 * H, H)
    out = []
    for w in [np.pad(We[:, :a.obs], ((0, 0), (0, a.bc_cols))), Wd, np.full(4, a.logstd), *Wl]:
        n = sum(map(len, out))
        out += [np.zeros(-n % 4), w.ravel()]
    x = np.concatenate(out).astype(np.float32)
    x.tofile(a.out)
    print(f"H {H}, layers {len(Wl)}, {len(x)} floats -> {a.out}; value row |max| {np.abs(Wd[4]).max():.3f}")


if __name__ == "__main__":
    main()
