// Batched tracking envs for DAgger compression (ts_distill5.py): the student
// and the teacher see the same observation (the env's own, typically on the
// INS estimate with no oracle wind), and each env steps on one of their
// actions.  OpenMP over envs.
//   cc -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp -shared -fPIC [-DTS_WIND_OBS]
#include "ts_core.h"
#include <omp.h>

static Tailsitter *E;
static float *g_obs, *g_act, *g_rew, *g_term;
static int N;

// cfg (named, as config/tailsitter.ini): dr_scale, p_start_zero, act_el, act_pwm, obs_noise, noise_cap,
// max_steps, seed, ground, ground_max, max_pos_err, ref_sync, wind_model, w20_max, wind_pow, wind_alt,
// gust_vref, wind_steady_max, gust_std_max, gust_tau_min, gust_tau_max, ins, ins_scale, oracle
int dl_init(int n, const char *path, const double *c) {
    setenv("TAILSITTER_DATA", path, 1);
    N = n;
    E = (Tailsitter *)calloc(n, sizeof(Tailsitter));
    g_obs = (float *)calloc((size_t)n * TS_OBS, sizeof(float));
    g_act = (float *)calloc((size_t)n * TS_ATN, sizeof(float));
    g_rew = (float *)calloc(n, sizeof(float));
    g_term = (float *)calloc(n, sizeof(float));
    for (int i = 0; i < n; i++) {
        Tailsitter *e = &E[i];
        e->observations = g_obs + (size_t)i * TS_OBS;
        e->actions = g_act + (size_t)i * TS_ATN;
        e->rewards = g_rew + i;
        e->terminals = g_term + i;
        e->rng = (unsigned)(c[7]) * 100003u + i;
        e->substeps = 4;
        e->dr_scale = c[0]; e->dr_start = 1.0; e->dr_ramp_steps = 0;
        e->p_start_zero = c[1]; e->act_el = c[2]; e->act_pwm = c[3]; e->obs_noise = (int)c[4]; e->noise_cap = c[5];
        e->max_steps = (int)c[6];
        e->ground = c[8]; e->ground_max = c[9]; e->max_pos_err = c[10]; e->ref_sync = (int)c[11];
        e->wind_model = (int)c[12]; e->w20_max = c[13]; e->wind_pow = c[14]; e->wind_alt = c[15]; e->gust_vref = c[16];
        e->wind_steady_max = c[17]; e->wind_vert_max = 0.5; e->gust_std_max = c[18];
        e->gust_tau_min = c[19]; e->gust_tau_max = c[20];
        e->ins = (int)c[21]; e->ins_scale = c[22]; e->oracle = (int)c[23];
        // the reward is not used here; the episode ends as in training
        e->reward_scale = 0.05; e->crash_penalty = 1.0; e->w_alive = 0.2; e->w_pos = 0.3; e->pos_scale = 2.6;
        ts_init(e);
        ts_reset(e);
    }
    return TS_OBS;
}

// the current observations (n x TS_OBS)
void dl_obs(float *obs) {
    memcpy(obs, g_obs, sizeof(float) * (size_t)N * TS_OBS);
}

// step env i on the student's action (who = 0) or the teacher's (who = 1), both
// pre-clipped tanh actions; out per env: done, crashed, mean squared position
// error and steps of the ended episode
void dl_step(const float *a_student, const float *a_teacher, const int *who, float *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        Tailsitter *e = &E[i];
        const float *a = who[i] ? a_teacher + 4 * i : a_student + 4 * i;
        for (int k = 0; k < TS_ATN; k++) e->actions[k] = a[k];
        const float n0 = e->log.n, c0 = e->log.crash;
        c_step(e);
        float *o = out + 4 * i;
        o[0] = e->terminals[0];
        o[1] = (e->log.n > n0) ? (e->log.crash - c0) : 0.0f;
        o[2] = 0.0f; o[3] = 0.0f;
    }
}
