// Batched waypoint envs for distillation (ts_distill/distill.py): each env
// gives the student's observation (gates only) and the tracking teacher's
// (the planned lap's reference + feedforward) of the same state, and steps on
// either policy's action.  OpenMP over envs.
//   cc -O3 -march=native -fno-math-errno -fno-trapping-math -fopenmp -shared -fPIC
#include "tailsitter_wp.h"
#include <omp.h>

#define WP_TOBS 52

static Tailsitter *E;
static float *g_sobs, *g_act, *g_rew, *g_term;
static int N, g_sync = 1;

void dl_set_sync(int on) { g_sync = on; }

// cfg: dr_scale, p_start_zero, gate_radius, corridor, act_el, act_pwm, obs_noise, noise_cap, max_steps, seed,
//      wind_steady_max, wind_vert_max, gust_std_max, gust_tau_min, gust_tau_max (wind.h; 0 = legacy)
int dl_init(int n, const char *path, const double *cfg) {
    setenv("TAILSITTER_DATA", path, 1);
    N = n;
    E = (Tailsitter *)calloc(n, sizeof(Tailsitter));
    g_sobs = (float *)calloc((size_t)n * TS_OBS, sizeof(float));
    g_act = (float *)calloc((size_t)n * TS_ATN, sizeof(float));
    g_rew = (float *)calloc(n, sizeof(float));
    g_term = (float *)calloc(n, sizeof(float));
    for (int i = 0; i < n; i++) {
        Tailsitter *e = &E[i];
        e->observations = g_sobs + (size_t)i * TS_OBS;
        e->actions = g_act + (size_t)i * TS_ATN;
        e->rewards = g_rew + i;
        e->terminals = g_term + i;
        e->num_agents = 1;
        e->rng = (unsigned)(cfg[9]) * 100003u + i;
        e->substeps = 4;
        e->dr_scale = cfg[0]; e->dr_start = 1.0; e->dr_ramp_steps = 0;
        e->p_start_zero = cfg[1]; e->gate_radius = e->gate_radius0 = cfg[2]; e->corridor = cfg[3];
        e->act_el = cfg[4]; e->act_pwm = cfg[5]; e->obs_noise = (int)cfg[6]; e->noise_cap = cfg[7];
        e->max_steps = (int)cfg[8];
        e->wind_steady_max = cfg[10]; e->wind_vert_max = cfg[11]; e->gust_std_max = cfg[12];
        e->gust_tau_min = cfg[13]; e->gust_tau_max = cfg[14];
        e->w_prog = 0.05; e->w_gate = 0.3; e->w_miss = 0.5; e->v_cap = 11.0;
        ts_init(e);
        ts_reset(e);
    }
    return TS_OBS;
}

int dl_teacher_obs_size(void) { return WP_TOBS; }

// student obs (n x TS_OBS) and teacher obs (n x 52) of the current states;
// the teacher's call advances its error integral: once per step
void dl_obs(float *s_obs, float *t_obs) {
    memcpy(s_obs, g_sobs, sizeof(float) * (size_t)N * TS_OBS);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        if (g_sync) wp_tsync(&E[i]);
        wp_teacher_obs(&E[i], t_obs + (size_t)i * WP_TOBS);
    }
}

// the teacher's actions (n x 4) -> the student's action space (the labels)
void dl_targets(const float *a_teacher, float *a_target) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        real u[4];
        float a_t[TS_ATN];
        wp_teacher_command(&E[i], a_teacher + 4 * i, u);
        wp_actions_of(&E[i], u, a_target + 4 * i, a_t);
    }
}

// step: env i on the student's action (who = 0) or the teacher's (who = 1);
// out per env: done, crashed, gates, misses (the last two of an ended episode)
void dl_step(const float *a_student, const float *a_teacher, const int *who, float *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        Tailsitter *e = &E[i];
        real u[4];
        float a_s[TS_ATN], a_t[TS_ATN];
        if (who[i]) wp_teacher_command(e, a_teacher + 4 * i, u);
        else ts_command(e, a_student + 4 * i, u);
        wp_actions_of(e, u, a_s, a_t);
        wp_step_u(e, u, a_s);
        float *o = out + 4 * i;
        o[0] = e->ended; o[1] = e->ended ? e->last_crash : 0;
        o[2] = e->ended ? e->last_gates : 0; o[3] = e->ended ? e->last_misses : 0;
    }
}
