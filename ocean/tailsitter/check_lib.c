// ctypes entry points for sim/rl/puffer/check_c.py (not part of the env build)
#include "plant.h"

static TSModel *g_m;

int ts_c_load(const char *path) { g_m = ts_load(path); return g_m->np; }

void ts_c_aero(const double *vel, const double *om, const double *elev, const double *thr, double *F, double *M) {
    ts_aero(g_m, vel, om, elev, thr, F, M);
}

// prm: mass, inertia[3], thrust, servo_tau, servo_rate, kv, motor_r, prop_inertia, elevon, bat_r, vfull,
//      wind[3], f_ext[3], m_ext[3]  (22)
void ts_c_step(double *x, const double *u, double dt, int n, const double *prm) {
    TSPerturb d;
    memcpy(&d, prm, sizeof(double) * 22);
    TSPlant p;
    ts_plant_init(&p, g_m, &d);
    for (int i = 0; i < n; i++) ts_step(&p, x, u, dt);
}
