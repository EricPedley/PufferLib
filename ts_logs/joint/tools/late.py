"""late.py RUN...: 240 randomized laps: the hold's distance, in the policy's own frame, all of it and from 4 s after the finish"""
import sys,os,glob,re,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
S='/tmp/claude-1000/s/183054271043/scratchpad/'; R='/home/forge/code/PufferLib5-scratch/'; L=R+'ts_logs/joint/'
def one(a):
    P,s,h=a; o=subprocess.run(['nice','-n','15',S+'evb/gate_late',P,'ts_cloud/joint/course_lap.f64','19','1','40','4','1','1'],cwd=R,env={**os.environ,'SEED':str(s),'GROUND':'4','EST':'1','HOLD_FROM':h},capture_output=True,text=True).stdout
    return float(re.search(r'hold: at full \S+%, (\S+) m',o)[1])
for r in sys.argv[1:]:
    P=f'{L}policy_{r}.bin' if os.path.exists(f'{L}policy_{r}.bin') else sorted(glob.glob(f'{L}scratch/{r}/policies/*.bin'))[-1]
    with ThreadPoolExecutor(1) as ex: v={h:np.nanmean(list(ex.map(one,[(P,s,h) for s in range(301,304)]))) for h in ('0','4')}
    print(f"{r:6s} hold {v['0']:.2f} m, from 4 s {v['4']:.2f} m",flush=True)
