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
