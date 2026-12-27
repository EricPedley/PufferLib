"""sitl_acro / sitl_flight with the eeprom step under a file lock (it goes over one fixed local port)."""
import fcntl, sys, os, runpy
from sim import load_cli
from sim.rl.puffer import bench as _B
_B.DATA = os.path.join(_B.PUFFER5, 'ocean/tailsitter/tailsitter.dat')     # (the old checkout is not on this machine)
_load, _ver = load_cli.load, load_cli.verify_file
def locked(fn):
    def g(*a, **k):
        with open("/home/forge/code/PufferLib5/ts_logs/joint/fw/sitl/cli.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return fn(*a, **k)
    return g
if os.environ.get('SITL_WING'):                   # another airframe file, e.g. one with the real plane's thrust
    from sim.rl.puffer import sitl_rnn as _S
    _S.WING = os.environ['SITL_WING']
load_cli.load, load_cli.verify_file = locked(_load), locked(_ver)
m = sys.argv.pop(1)
sys.argv[0] = m
runpy.run_module("sim.rl.puffer." + m, run_name="__main__")
