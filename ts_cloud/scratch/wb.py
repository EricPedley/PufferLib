"""The laptop side: uploads the runs that fleet.py fetches (ts_logs/joint/scratch/) to wandb (project tailsitter).
The wandb key stays here.   uv run --no-project --with wandb python ts_cloud/scratch/wb.py"""
import json, os, time
import wandb
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); L = R + "/ts_logs/joint"; D = L + "/scratch"; os.makedirs(D, exist_ok=True)
runs, pos = {}, {}


def new(p):
    """The complete lines added to a file since the last look."""
    if not os.path.exists(p): return []
    with open(p) as f:
        f.seek(pos.get(p, 0)); s = f.read(); s = s[:s.rfind("\n") + 1]; pos[p] = pos.get(p, 0) + len(s)
    r = []
    for x in s.splitlines():
        try: r.append(json.loads(x))
        except ValueError: pass          # (a file replaced by another run's of the same name)
    return r


while True:
    for n in sorted(os.listdir(D)):
        d = f"{D}/{n}"
        if not os.path.exists(d + "/config.json") or os.path.exists(d + "/uploaded"): continue
        if n not in runs:
            r = runs[n] = wandb.init(project="tailsitter", name=n, id="scratch-" + n, resume="allow", config=json.load(open(d + "/config.json")), reinit="create_new", dir=L,
                                     settings=wandb.Settings(x_disable_stats=True, disable_git=True, disable_code=True, console="off", silent=True))
            r.define_metric("agent_steps"); r.define_metric("*", step_metric="agent_steps")
        end = os.path.exists(d + "/END")
        for x in new(d + "/train.jsonl"): runs[n].log({("train/" + k if k != "agent_steps" else k): v for k, v in x.items()})
        for x in new(d + "/evals.jsonl"): runs[n].log({("lattice/" + k if k != "agent_steps" else k): v for k, v in x.items()})
        if end: runs[n].finish(); open(d + "/uploaded", "w").write(""); print("finished", n, flush=True)
    time.sleep(20)
