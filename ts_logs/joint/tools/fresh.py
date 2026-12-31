"""fresh.py EXE RUN...: 480 laps with draws no run was chosen on (seeds 5001-), on gate_fit or gate_cpu (the lattice)"""
import sys,os,glob,json
sys.path.insert(0,'/home/forge/code/PufferLib5-scratch/ts_cloud/scratch'); os.environ['EVBIN']='/tmp/claude-1000/s/183054271043/scratchpad/evb'; os.environ.setdefault('EVJOBS','1')
from ev import ev
L='/home/forge/code/PufferLib5-scratch/ts_logs/joint/'
for r in sys.argv[2:]:
    p=f'{L}policy_{r}.bin' if os.path.exists(f'{L}policy_{r}.bin') else sorted(glob.glob(f'{L}scratch/{r}/policies/*.bin'))[-1]
    m=ev(p,None,480,20,5001,sys.argv[1]); print(f"{sys.argv[1]} {r:5s} clean {m['clean']:.0%} crash {m['crashed']:.1%} (start {m['crash_start']:.1%} mid {m['crash_mid']:.1%} end {m['crash_end']:.1%}) stuck1 {m['stuck1']:.1%} lap {m['lap_s']:.1f} miss {m['miss_p50']:.2f}/{m['miss_p90']:.2f} hold {m['hold_m']:.2f}",flush=True)
