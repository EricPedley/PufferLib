// ctypes entry points for flap_simulation's sim/rl/puffer/bench.py: the env's
// own observation and action mapping, so the benchmark feeds the policy
// exactly what training did (noise is added to the state by the caller).
#include "ts_core.h"

static Tailsitter g_env;
static float g_obs[TS_OBS];

int tsb_load(const char *path, double act_el, double act_pwm) {
    memset(&g_env, 0, sizeof(g_env));
    g_env.m = ts_load(path);
    g_env.observations = g_obs;
    g_env.act_el = act_el;
    g_env.act_pwm = act_pwm;
    g_env.oracle = 1;           // the caller sets the wind it sees (tsb_set_wind)
    ts_set_course(&g_env, 0);
    return TS_OBS;
}

void tsb_reset(void) {
    g_env.eint[0] = g_env.eint[1] = g_env.eint[2] = 0.0;
}

// obs for state x (call once per control step: it advances the error integral) at reference tick k (k0 = 0) after prev action a_prev
void tsb_obs(const double *x, int k, const float *a_prev, float *out) {
    memcpy(g_env.x, x, sizeof(double) * TS_NX);
    g_env.k0 = 0;
    g_env.tick = k;
    for (int i = 0; i < 5; i++) g_env.noise[i] = 0.0;
    memcpy(g_env.prev_action, a_prev, sizeof(float) * TS_ATN);
    ts_compute_obs(&g_env);
    memcpy(out, g_obs, sizeof(float) * TS_OBS);
}

// the oracle wind for the next tsb_obs (TS_WIND_OBS builds): now, +0.25, +0.5, +1 s (4 x 3, world)
void tsb_set_wind(const double *w) {
    static const int wahead[4] = {0, 62, 125, 250};
    for (int i = 0; i < 3; i++) g_env.wind_mean[i] = 0.0;
    g_env.gust_head = 0;
    for (int a = 0; a < 4; a++)
        for (int i = 0; i < 3; i++) g_env.gust_buf[wahead[a]][i] = w[3 * a + i];
}

// path following (ref_sync): the episode's own reference phase -- tsb_obs_follow
// advances it a control step (and re-phases it) on every call but the first
static int g_follow_started;

void tsb_follow_reset(void) {
    g_env.k0 = 0;
    g_env.tick = 0;
    g_follow_started = 0;
    g_env.eint[0] = g_env.eint[1] = g_env.eint[2] = 0.0;
}

void tsb_obs_follow(const double *x, const float *a_prev, int sync, float *out) {
    memcpy(g_env.x, x, sizeof(double) * TS_NX);
    if (g_follow_started) {
        g_env.tick++;
        if (sync) ts_ref_sync(&g_env);
    }
    g_follow_started = 1;
    for (int i = 0; i < 5; i++) g_env.noise[i] = 0.0;
    memcpy(g_env.prev_action, a_prev, sizeof(float) * TS_ATN);
    ts_compute_obs(&g_env);
    memcpy(out, g_obs, sizeof(float) * TS_OBS);
}

void tsb_command_follow(const float *a, double *u) {
    float ac[TS_ATN];
    for (int i = 0; i < TS_ATN; i++) ac[i] = a[i] < -1 ? -1 : (a[i] > 1 ? 1 : a[i]);
    ts_command(&g_env, ac, u);
}

int tsb_ref_index(void) { return ts_ref_idx(&g_env, 0); }

void tsb_command(const float *a, int k, double *u) {
    g_env.k0 = 0;
    g_env.tick = k;
    float ac[TS_ATN];
    for (int i = 0; i < TS_ATN; i++) ac[i] = a[i] < -1 ? -1 : (a[i] > 1 ? 1 : a[i]);
    ts_command(&g_env, ac, u);
}

// --- the GPS-aided INS (ts_ins.h): the sensors simulated from the true motion and
// the estimator fed them -------------------------------------------------------
#include "ts_ins.h"

static TSSens g_sens;
static TSIns g_ins;
static TSInsParam g_insp;

// params: gyro_noise, gyro_bias, acc_noise, acc_bias, gps_ph, gps_pv, gps_tau, gps_pw,
// gps_vh, gps_vv, gps_period, gps_delay (NULL: the defaults); the filter starts at the
// true state with velocity / tilt / heading errors of sv (m/s), sth, syaw (rad)
static int g_ins_aero;

// the force-model wind fusion on (the next tsb_ins_reset): needs tailsitter.dat's phi record
void tsb_ins_aero(int on) { g_ins_aero = on; }

// the filter's wind estimate (world)
void tsb_ins_wind(double *out) { for (int i = 0; i < 3; i++) out[i] = g_ins.wind[i]; }

void tsb_ins_reset(const double *x0, unsigned int seed, const double *params, double sv, double sth, double syaw) {
    ts_ins_default(&g_insp);
    if (params) {
        ins_real *f = &g_insp.gyro_noise;
        for (int i = 0; i < 10; i++) f[i] = (ins_real)params[i];
        g_insp.gps_period = (int)params[10];
        g_insp.gps_delay = (int)params[11];
    }
    ins_real p0[3], v0[3], q0[4];
    for (int i = 0; i < 3; i++) { p0[i] = (ins_real)x0[i]; v0[i] = (ins_real)x0[3 + i]; }
    for (int i = 0; i < 4; i++) q0[i] = (ins_real)x0[6 + i];
    ts_sens_reset(&g_sens, &g_insp, seed, p0, v0);
    // the initial error: velocity, then a body rotation (tilt sth, heading syaw about world up)
    ins_real v[3], q[4] = {q0[0], q0[1], q0[2], q0[3]};
    for (int i = 0; i < 3; i++) v[i] = v0[i] + (ins_real)sv * ins_normal(&g_sens.rng);
    ins_real R[3][3];
    ins_qrot(q0, R);
    ins_real thw[3] = {(ins_real)sth * ins_normal(&g_sens.rng), (ins_real)syaw * ins_normal(&g_sens.rng),
                       (ins_real)sth * ins_normal(&g_sens.rng)};          // world: y is the heading axis
    ins_real thb[3];
    for (int i = 0; i < 3; i++) thb[i] = R[0][i] * thw[0] + R[1][i] * thw[1] + R[2][i] * thw[2];
    ins_qrotvec(q, thb);
    ins_real sh = (ins_real)(sth > syaw ? sth : syaw);
    ts_ins_init(&g_ins, &g_insp, p0, v, q, 0.3f, (ins_real)(sv > 0.05 ? sv : 0.05), sh > 0.02f ? sh : 0.02f);
    if (g_ins_aero && g_env.m->has_phi) {
        const real *ph = g_env.m->phi;
        TSAeroModel am;
        memset(&am, 0, sizeof(am));
        am.kx = (ins_real)ph[0]; am.kz = (ins_real)ph[1]; am.c_DV = (ins_real)ph[2]; am.c_LV = (ins_real)ph[3];
        am.c_dT = (ins_real)ph[4]; am.c_dV = (ins_real)ph[5]; am.alpha0 = (ins_real)ph[6]; am.cT = (ins_real)ph[7];
        am.mass = (ins_real)ph[8];
        if (g_env.m->has_fmodel) {           // the estimation fit, when the file has it
            am.use_feat = 1;
            for (int i = 0; i < INS_NF; i++) { am.cx[i] = (ins_real)g_env.m->fmodel[i]; am.cz[i] = (ins_real)g_env.m->fmodel[INS_NF + i]; }
            am.cT = (ins_real)g_env.m->fmodel[2 * INS_NF];
        }
        g_ins.am = am;
        g_ins.aero_on = 1;
    }
}

// one control step of the true motion x0 -> x1: the sensors, the filter; xo = the
// estimate in the plant layout (servo / rpm states from x1); returns 1 on a GPS step
int tsb_ins_step(const double *x0, const double *x1, double dt, double *xo) {
    ins_real g[3], a[3], gp[3], gv[3];
    int fix = ts_sens_step(&g_sens, x0, x1, (ins_real)dt, g, a, gp, gv);
    ts_ins_predict(&g_ins, g, a, (ins_real)dt);
    if (fix) ts_ins_gps(&g_ins, gp, gv);
    if (g_ins.n_acc >= 5) {
        const ins_real rpm[2] = {(ins_real)x1[15], (ins_real)x1[16]}, d[2] = {(ins_real)x1[13], (ins_real)x1[14]};
        ts_ins_aero(&g_ins, rpm, d);
    }
    ts_ins_state(&g_ins, x1, xo);
    return fix;
}

// the filter's 1-sigma: position, velocity, attitude, gyro bias, accel bias (3 each)
void tsb_ins_sigma(double *out) {
    for (int i = 0; i < INS_N; i++) out[i] = sqrt((double)g_ins.P[i][i]);
}
