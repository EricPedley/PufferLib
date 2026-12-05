// ctypes entry points for flap_simulation's sim/rl/puffer/bench_wp.py: the
// waypoint env's own gates, observation and action mapping (noise is added to
// the state by the caller).
#include "tailsitter_wp.h"

static Tailsitter g_env;
static float g_obs[TS_OBS];

int tsw_load(const char *path, double act_el, double act_pwm, double radius) {
    memset(&g_env, 0, sizeof(g_env));
    g_env.m = ts_load(path);
    g_env.wp = wp_load(path);
    g_env.observations = g_obs;
    g_env.act_el = act_el;
    g_env.act_pwm = act_pwm;
    g_env.gate_radius = radius;
    return TS_OBS;
}

int tsw_n_wp(void) { return g_env.wp->n; }

void tsw_reset(void) { g_env.gate = 1; }

// obs for state x after prev action a_prev (at the current gate)
void tsw_obs(const double *x, const float *a_prev, float *out) {
    memcpy(g_env.x, x, sizeof(double) * TS_NX);
    for (int i = 0; i < 5; i++) g_env.noise[i] = 0.0;
    memcpy(g_env.prev_action, a_prev, sizeof(float) * TS_ATN);
    ts_compute_obs(&g_env);
    memcpy(out, g_obs, sizeof(float) * TS_OBS);
}

void tsw_command(const float *a, double *u) {
    float ac[TS_ATN];
    for (int i = 0; i < TS_ATN; i++) ac[i] = a[i] < -1 ? -1 : (a[i] > 1 ? 1 : a[i]);
    ts_command(&g_env, ac, u);
}

// the true path p0 -> p1 against the current gate: out = {status (1 pass, -1
// outside the radius, 0 none), crossing error, the gate, distance from its leg}
// -- a gate crossed outside the radius is still advanced past
void tsw_gate(const double *p0, const double *p1, double *out) {
    int g = g_env.gate;
    real err = 0.0;
    int c = wp_cross(g_env.wp, g, p0, p1, g_env.gate_radius, &err);
    out[0] = c; out[1] = err; out[2] = g;
    if (c) g_env.gate = wp_next(g_env.wp, g);
    out[3] = wp_leg_dist(g_env.wp, g_env.gate, p1);
}
