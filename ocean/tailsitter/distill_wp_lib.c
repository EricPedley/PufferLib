// Batched envs for distilling the tracking policy into the waypoint student
// (ts_distill_wp.py): the 5.0 tracking env (wind, INS, ref_sync) is the
// world and the teacher's view; the student sees the next WP_K gates of the
// same state (ts_wp.h) -- both on the INS estimate when ins=1.  Each env
// steps on the student's plant input (about the hover trim) or the
// teacher's (about the planned feedforward); the labels are the teacher's
// input in the student's action space.  The student's gate advances on the
// estimated crossings, as in flight.  OpenMP over envs.
//   cc -O3 -march=native -fopenmp -shared -fPIC [-DTS_WIND_OBS] distill_wp_lib.c -lm
#include "ts_core.h"
#include "ts_wp.h"
#include <omp.h>

static Tailsitter *E;
static WPSet **WS;
#define W (WS[E[i].course])
static float *g_obs, *g_act, *g_rew, *g_term;
static int *g_gate;
static float (*g_sprev)[TS_ATN];
static int N;
static float S_EL, S_PWM;
static int S_OBS = WP_OBS;          // + 3 (the INS wind estimate) when wind_est            // the student's action ranges about the trim

static inline const real *view(const Tailsitter *e) { return e->ins ? e->xe : e->x; }

static void gate_init(int i) {
    Tailsitter *e = &E[i];
    // podium starts (k0 = 0, tick 0) target gate 1; mid-lap ones the lap's next
    g_gate[i] = wp_gate_at(W, (e->k0 + e->tick) * e->m->ctrl_dt, view(e));
    for (int k = 0; k < TS_ATN; k++) g_sprev[i][k] = 0.0f;
}

// cfg as distill_lib.c's, then the student's act_el, act_pwm, course_mode, wind_est, p_hover, hover_r
int dl_init(int n, const char *path, const double *c) {
    setenv("TAILSITTER_DATA", path, 1);
    N = n;
    E = (Tailsitter *)calloc(n, sizeof(Tailsitter));
    int nw = 0;
    WS = wp_load_all(path, getenv("TAILSITTER_COURSES"), &nw);
    g_obs = (float *)calloc((size_t)n * TS_OBS, sizeof(float));
    g_act = (float *)calloc((size_t)n * TS_ATN, sizeof(float));
    g_rew = (float *)calloc(n, sizeof(float));
    g_term = (float *)calloc(n, sizeof(float));
    g_gate = (int *)calloc(n, sizeof(int));
    g_sprev = calloc(n, sizeof(*g_sprev));
    S_EL = c[24]; S_PWM = c[25];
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
        e->course_mode = (int)c[26];
        e->wind_est = (int)c[27];
        e->p_hover = c[28]; e->hover_r = c[29];
        e->reward_scale = 0.05; e->crash_penalty = 1.0; e->w_alive = 0.2; e->w_pos = 0.3; e->pos_scale = 2.6;
        ts_init(e);
        ts_reset(e);
        gate_init(i);
    }
    S_OBS = E[0].wind_est ? WP_OBS_WIND : WP_OBS;
    return TS_OBS;
}

int dl_student_obs_size(void) { return S_OBS; }

// the teacher's (tracking) and the student's (waypoint) observations
void dl_obs(float *t_obs, float *s_obs) {
    memcpy(t_obs, g_obs, sizeof(float) * (size_t)N * TS_OBS);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        const real rt[2] = {E[i].m->trim_x[15], E[i].m->trim_x[16]};
        if (S_OBS == WP_OBS_WIND) {
            const real wnd[3] = {E[i].est.wind[0], E[i].est.wind[1], E[i].est.wind[2]};
            wp_obs_wind(W, g_gate[i], view(&E[i]), rt, g_sprev[i], wnd, s_obs + (size_t)i * S_OBS);
        } else {
            wp_obs(W, g_gate[i], view(&E[i]), rt, g_sprev[i], s_obs + (size_t)i * S_OBS);
        }
    }
}

static inline void teacher_u(const Tailsitter *e, const float *a, real u[4]) {
    float ac[TS_ATN];
    for (int k = 0; k < TS_ATN; k++) ac[k] = a[k] < -1 ? -1 : (a[k] > 1 ? 1 : a[k]);
    ts_command(e, ac, u);
}
static inline void student_u(const Tailsitter *e, const float *a, real u[4]) {
    const TSModel *m = e->m;
    for (int s = 0; s < 2; s++) u[s] = ts_clip(m->trim_u[s] + ts_clip(a[s], -1, 1) * S_EL, -m->emax, m->emax);
    for (int s = 2; s < 4; s++) u[s] = ts_clip(m->trim_u[s] + ts_clip(a[s], -1, 1) * S_PWM, TS_PWM_MIN, 1.0);
}
// a plant input in the student's / the teacher's action space
static inline void actions_of(const Tailsitter *e, const real u[4], float a_s[4], float a_t[4]) {
    const TSModel *m = e->m;
    const real *uf = m->ref_u + 4 * ts_ref_idx(e, 0);
    for (int s = 0; s < 4; s++) {
        real rs = s < 2 ? S_EL : S_PWM, rt = s < 2 ? e->act_el : e->act_pwm;
        a_s[s] = (float)ts_clip((u[s] - m->trim_u[s]) / rs, -1, 1);
        a_t[s] = (float)ts_clip((u[s] - uf[s]) / rt, -1, 1);
    }
}

// the teacher's actions (n x 4) -> labels in the student's action space
void dl_targets(const float *a_teacher, float *a_target) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        real u[4];
        float a_t[4];
        teacher_u(&E[i], a_teacher + 4 * i, u);
        actions_of(&E[i], u, a_target + 4 * i, a_t);
    }
}

// step env i on the student's input (who = 0) or the teacher's (who = 1);
// out: done, crashed, gates crossed this step (true position), crossing error
void dl_step(const float *a_student, const float *a_teacher, const int *who, float *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        Tailsitter *e = &E[i];
        real u[4];
        if (who[i]) teacher_u(e, a_teacher + 4 * i, u);
        else student_u(e, a_student + 4 * i, u);
        float a_s[4], a_t[4];
        actions_of(e, u, a_s, a_t);
        real pe0[3], pt0[3];
        for (int k = 0; k < 3; k++) { pe0[k] = view(e)[k]; pt0[k] = e->x[k]; }
        const int g = g_gate[i];
        float da2 = 0.0f, a2 = 0.0f;
        for (int k = 0; k < 4; k++) { float d = a_t[k] - e->prev_action[k]; da2 += d * d; a2 += a_t[k] * a_t[k]; }
        memcpy(e->xprev, e->x, sizeof(e->xprev));
        ts_physics(e, u);
        real pt1[3] = {e->x[0], e->x[1], e->x[2]};
        const float n0 = e->log.n, c0 = e->log.crash;
        ts_step_end(e, a_t, da2, a2);          // the teacher's view: its action equivalent of u
        float *o = out + 4 * i;
        o[0] = e->terminals[0];
        o[1] = (e->log.n > n0) ? (e->log.crash - c0) : 0.0f;
        real err = 0.0;
        o[2] = (float)wp_crossed(W, g, pt0, pt1, &err);
        o[3] = (float)err;
        if (e->terminals[0] > 0) { gate_init(i); continue; }
        for (int k = 0; k < 4; k++) g_sprev[i][k] = a_s[k];
        real e1 = 0.0;
        if (wp_crossed(W, g, pe0, view(e), &e1)) g_gate[i] = wp_advance(W, g, view(e));
    }
}

// (analysis) the true state (TS_NX... the first 19: p, v, q, om, elevons, rpm, pwm), the next gate,
// the reference index, per env: out n x 22 doubles
void dl_state(double *out) {
    for (int i = 0; i < N; i++) {
        double *o = out + 22 * (size_t)i;
        for (int k = 0; k < 19; k++) o[k] = E[i].x[k];
        o[19] = g_gate[i];
        o[20] = ts_ref_idx(&E[i], 0);
        o[21] = E[i].tick;
    }
}
