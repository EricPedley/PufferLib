"""The joint env's manual interface (ts_manual.h man_obs / man_input, compiled for the CPU) against the
flashed firmware's (betaflight flight/rnn_policy.c, RNN_HOST_TEST): observation and plant input, acro.
    python ts_joint_check.py BETAFLIGHT_SRC_MAIN      (run in flap_simulation: uses sim.rl.puffer.check_bf_joint)"""
import ctypes, os, subprocess, sys, tempfile
import numpy as np
from sim.rl.puffer import check_bf_joint as C
here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1]
t = tempfile.mkdtemp()
open(t + "/s.c", "w").write('''
#include "ts_core.h"
#include "ts_manual.h"
void shim(const double*g,const double*up,const double*acc,const double*rpm,const double*spd,double thr,const double*trim,
          const double*trim_u,double emax,const float*prev,const float*act,float*o,double*u){
  TSMan m={0}; real x[TS_NX]={0}, rt[2]={trim[0],trim[1]}, tu[4], uu[4]; m.acro=1; m.thr=thr;
  /* the pilot's setpoint, Betaflight deg/s -> aero body rad/s (r, -p, -y): the env draws it in the body frame */
  const real s[3]={spd[0],-spd[1],-spd[2]};
  for(int i=0;i<3;i++){m.g[i]=g[i];m.up[i]=up[i];m.acc[i]=acc[i];m.sp[i]=s[i]*TS_D2R;}
  for(int i=0;i<4;i++)tu[i]=trim_u[i];
  x[15]=rpm[0];x[16]=rpm[1]; man_obs(&m,x,rt,prev,o); man_input(tu,emax,act,thr,uu); for(int i=0;i<4;i++)u[i]=uu[i];
}''')
subprocess.check_call(["gcc", "-O2", "-w", "-shared", "-fPIC", "-I", here + "/ocean/tailsitter", "-o", t + "/s.so", t + "/s.c", "-lm"])
S = ctypes.CDLL(t + "/s.so")
d = lambda a: np.ascontiguousarray(a, np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
f = C.fptr
dfn = C.defines(src); dfn["trim"] = C.trim_u(src); n = int(dfn["RNN_OBS"])
trim = np.array([dfn["RNN_RPM_TRIM_R"], dfn["RNN_RPM_TRIM_L"]])
lib = C.build(src, "jc"); rng = np.random.default_rng(1); N = 3000
g = C.smooth(rng, N, 3, .15, 4.); up = C.smooth(rng, N, 3, .5, 1.); up /= np.linalg.norm(up, axis=1, keepdims=True)
acc = 9.81 * up + C.smooth(rng, N, 3, .1, 8.); sp = np.clip(C.smooth(rng, N, 3, .4, 250.), -400, 400)
thr = np.clip(.55 + C.smooth(rng, N, 1, 1., .4)[:, 0], 0, 1); rpm = 25000 + C.smooth(rng, N, 2, .3, 4000.)
lib.rnnPolicySetTask(1); lib.rnnPolicyReset(f(np.zeros(3)))
x = np.zeros(19, np.float32); eo = eu = 0.0; prev = np.zeros(4, np.float32); last = None
for k in range(N):
    lib.rnnPolicySetManual(f(g[k]), f(up[k]), f(acc[k]), f(rpm[k]), f(sp[k]), ctypes.c_float(thr[k]))
    uf = np.zeros(4, np.float32); lib.rnnPolicyStep(f(x), uf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    of = np.ctypeslib.as_array(lib.rnnPolicyObs(), shape=(n,)).copy()
    o = np.zeros(26, np.float32); u = np.zeros(4)
    # this step's action shows up as the next observation's previous action
    if last is not None and not np.array_equal(of[11:15], last[2]):
        kk, u_f, _ = last
        S.shim(d(g[kk]), d(up[kk]), d(acc[kk]), d(rpm[kk]), d(sp[kk]), ctypes.c_double(thr[kk]), d(trim), d(dfn["trim"]), ctypes.c_double(dfn["RNN_EMAX"]),
               f(of[11:15]), f(of[11:15]), o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        eu = max(eu, np.abs(u - u_f)[:2].max() / 45, np.abs(u - u_f)[2:].max())
    S.shim(d(g[k]), d(up[k]), d(acc[k]), d(rpm[k]), d(sp[k]), ctypes.c_double(thr[k]), d(trim), d(dfn["trim"]), ctypes.c_double(dfn["RNN_EMAX"]),
           f(of[11:15]), f(np.zeros(4)), o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    eo = max(eo, np.abs(o - of[:26]).max()); assert not of[26:].any()
    last = (k, uf.copy(), of[11:15].copy())
print(f"acro: |obs| max diff {eo:.1e}; plant input max diff (elevon / 45 deg, PWM) {eu:.1e}; {N} steps")
