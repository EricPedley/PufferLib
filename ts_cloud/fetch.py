"""Fetch a cloud job's results from its container log (ts_cloud/job_*.sh print them there):
the [run] progress lines, a sweep's RESULTS block, and the checkpoints (base64 between
=====CKPTS_BEGIN===== / =====CKPTS_END=====), unpacked into OUTDIR.

    ~/.local/share/vastai/current/bin/python ts_cloud/fetch.py INSTANCE OUTDIR [--tail 6000]

Runs with the vastai CLI's own Python (it imports its package).  The log service prepares the
file asynchronously and the CLI gives up after 9 s, so this polls longer; very large tails (more
than ~10K lines) never finish on the service side -- that is why the jobs return only a few
checkpoints in short lines.  --tail must cover the whole dump (about 1 line per 300 bytes of
compressed checkpoints, plus the results).
"""

import argparse
import base64
import io
import os
import re
import tarfile


def logs(instance, tail, wait_s=120):
    import vastai.api.instances as I
    orig = I._poll_result_url
    I._poll_result_url = lambda url, retries=int(wait_s), delay=1.0: orig(url, retries=retries, delay=delay)
    import contextlib
    import sys
    from vastai.cli.main import main
    buf = io.StringIO()
    sys.argv = ["vastai", "logs", str(instance), "--tail", str(tail)]
    with contextlib.redirect_stdout(buf):
        try:
            main()
        except SystemExit:
            pass
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance")
    ap.add_argument("outdir")
    ap.add_argument("--tail", type=int, default=6000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    text = logs(a.instance, a.tail)
    open(os.path.join(a.outdir, "log.txt"), "w").write(text)
    for line in text.splitlines():
        if line.startswith("[run") or line.startswith("[build]"):
            print(line[:300])
    m = re.search(r"=====RESULTS_BEGIN=====\n(.*?)=====RESULTS_END=====", text, re.S)
    if m:
        open(os.path.join(a.outdir, "results.txt"), "w").write(m.group(1))
        print(f"results: {m.group(1).count('sweep run=')} trials -> {a.outdir}/results.txt")
    m = re.search(r"=====CKPTS_BEGIN=====\n(.*?)\n=====CKPTS_END=====", text, re.S)
    if not m:
        print("no complete checkpoint block in the log (job not finished, or --tail too small)")
        return
    tar = tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(m.group(1).split()))), mode="r:gz")
    tar.extractall(a.outdir, filter="data")
    print("checkpoints:", sorted(tar.getnames()))


if __name__ == "__main__":
    main()
