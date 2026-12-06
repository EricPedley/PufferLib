// Tailsitter, waypoint racing: the planner replaced.  Instead of a timed
// reference and its flatness feedforward, the policy sees only the next K of
// plan.py's sparse waypoints (as gates: a plane through each waypoint, normal
// to the pinned direction of travel or the chord of its neighbours, passed
// within gate_radius) and is paid for progress toward the next gate and for
// passing it -- the drone_race formulation.  The lap loops: waypoints 1..N-1
// (N-1 is the start/finish, on waypoint 0) and around again.
//
// Same plant (../tailsitter/plant.h), randomization and sensor noise as
// ocean/tailsitter; actions about the hover trim.  Data: tailsitter.dat
// (sim/rl/puffer/export.py), which carries the waypoints and the planned lap
// (whose FlatINDI flight seeds mid-lap starts).
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../tailsitter/plant.h"

#define WP_K 3
#define TS_OBS (7 * WP_K + 21)
#define TS_ATN 4
#define TS_DELAY_MAX 32
#define TS_PWM_MIN 0.05
#define WP_MAX 64

typedef struct Log {
    float episode_return;
    float episode_length;
    float crash;
    float miss;             // episodes with a gate crossed outside its radius
    float gates;            // gates passed per episode
    float laps;             // laps completed from the start podium
    float lap_time;         // summed over those laps
    float gate_err;         // mean miss distance of the passed gates, per episode
    float crash_gate;       // the target gate at a crash (summed over crashes)
    float speed;            // mean speed, per episode
    float score;
    float dr;
    float n;
} Log;

typedef struct {
    int n;                  // waypoints (the last on the first: the start/finish)
    real p[WP_MAX][3], nrm[WP_MAX][3], t[WP_MAX], v[WP_MAX];   // v: the planner's nominal speed into each
} WPSet;

typedef struct Tailsitter {
    float *observations, *actions, *rewards, *terminals;
    int num_agents;
    Log log;
    unsigned int rng;

    // config
    int substeps, max_steps;
    float dr_scale, dr_start, dr_ramp_steps;
    float p_start_zero, gate_radius, gate_radius0, corridor, w_miss;
    real radius;            // this episode's gate radius (gate_radius0 -> gate_radius over the ramp)
    float w_prog, w_gate, w_alive, w_rate, w_da, v_cap, w_over;
    float act_el, act_pwm;  // action range about the hover trim: deg, PWM
    int obs_noise;
    float noise_cap;
    // wind (wind.h): 0 = the legacy ranges
    float wind_steady_max, wind_vert_max, gust_std_max, gust_tau_min, gust_tau_max;

    // state
    const TSModel *m;
    const WPSet *wp;
    TSPlant plant;
    TSPerturb d;
    real x[TS_NX];
    real pwm_buf[TS_DELAY_MAX][2];
    int nd, buf_head;
    int tick, gate, from_start, gates, misses;
    real t_start;           // lap timing (from the start podium only)
    real wind_mean[3], gust[3], gust_std, gust_tau;
    real noise[5];
    float prev_action[TS_ATN];
    // the tracking teacher's view (ocean/tailsitter's observation of the planned
    // lap), for distillation: its reference phase, error integral, previous action
    int k0;
    real eint[3];
    float t_prev_action[TS_ATN];
    float t_act_el, t_act_pwm;
    int ended, last_crash, last_gates, last_misses;   // the episode that just ended (distillation)
    double env_steps;
    float dr;
    double ret, sum_gate_err, sum_speed;
    int laps;
    double lap_time;
} Tailsitter;

static TSModel *g_ts_model = NULL;
static WPSet *g_wp = NULL;

// --- rng ----------------------------------------------------------------------------

static inline uint32_t ts_rand(Tailsitter *env) {
    uint32_t x = env->rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    env->rng = x;
    return x;
}
static inline real ts_unif(Tailsitter *env, real a, real b) {
    return a + (b - a) * ((ts_rand(env) >> 8) * (1.0 / 16777216.0));
}
static inline real ts_normal(Tailsitter *env) {
    real u1 = ts_unif(env, 1e-7, 1.0), u2 = ts_unif(env, 0.0, 1.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * TS_PI * u2);
}
// log-uniform in [1/k^f, k^f]
static inline real ts_logu(Tailsitter *env, real k, real f) {
    real l = log(k) * f;
    return exp(ts_unif(env, -l, l));
}

// --- randomization -------------------------------------------------------------------

#include "../tailsitter/wind.h"

static void ts_sample(Tailsitter *env) {
    const TSModel *m = env->m;
    real f = env->dr;
    TSPerturb *d = &env->d;
    d->mass = ts_logu(env, 1.10, f);
    for (int i = 0; i < 3; i++) d->inertia[i] = ts_logu(env, 1.25, f);
    d->thrust = ts_logu(env, 1.05, f);
    d->servo_tau = ts_logu(env, 1.5, f);
    d->servo_rate = ts_logu(env, 1.3, f);
    d->kv = ts_logu(env, 1.05, f);
    d->motor_r = ts_logu(env, 1.2, f);
    d->prop_inertia = ts_logu(env, 1.3, f);
    d->elevon = ts_logu(env, 1.3, f);
    d->bat_r = ts_logu(env, 1.5, f);
    // open-circuit V per cell in [3.7, 4.2] at f = 1 (1S pack), the full pack at f = 0
    d->vfull = m->vfull + f * (ts_unif(env, 3.7, 4.2) - m->vfull);
    for (int i = 0; i < 3; i++) {
        d->f_ext[i] = f * ts_unif(env, -0.03, 0.03);
        d->m_ext[i] = f * ts_unif(env, -0.0008, 0.0008);
    }
    ts_sample_wind(env, f);
    for (int i = 0; i < 3; i++) {
        env->gust[i] = env->gust_std * ts_normal(env);
        d->wind[i] = env->wind_mean[i] + env->gust[i];
    }
    real delay = m->esc_delay + f * (ts_unif(env, 0.001, 0.004) - m->esc_delay);
    real sim_dt = m->ctrl_dt / env->substeps;
    env->nd = (int)lround(delay / sim_dt);
    if (env->nd < 1) env->nd = 1;
    if (env->nd > TS_DELAY_MAX - 1) env->nd = TS_DELAY_MAX - 1;
    real nf = env->obs_noise ? (f < env->noise_cap ? f : env->noise_cap) : 0.0;
    env->noise[0] = 0.05 * nf; env->noise[1] = 0.01 * nf; env->noise[2] = 0.02 * nf;
    env->noise[3] = 0.05 * nf; env->noise[4] = 200.0 * nf;
    ts_plant_init(&env->plant, m, d);
}


// --- waypoints ------------------------------------------------------------------------

static WPSet *wp_load(const char *path) {
    TSRec *recs = (TSRec *)calloc(256, sizeof(TSRec));
    int nrec = ts_read_records(path, recs, 256);
    WPSet *w = (WPSet *)calloc(1, sizeof(WPSet));
    w->n = (int)ts_get(recs, nrec, "n_wp", 1)[0];
    const double *p = ts_get(recs, nrec, "wp", 3 * w->n), *d = ts_get(recs, nrec, "wp_dir", 3 * w->n);
    const double *t = ts_get(recs, nrec, "wp_t", w->n), *vv = ts_get(recs, nrec, "wp_v", w->n);
    int n = w->n;
    for (int i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++) w->p[i][a] = p[3 * i + a];
        w->t[i] = t[i];
        w->v[i] = vv[i];
    }
    for (int i = 0; i < n; i++) {
        real v[3];
        if (fabs(d[3 * i]) + fabs(d[3 * i + 1]) + fabs(d[3 * i + 2]) > 0) {
            for (int a = 0; a < 3; a++) v[a] = d[3 * i + a];
        } else {
            // free: the chord of the neighbours (the loop wraps the start/finish onto 1)
            int ip = i == 0 ? n - 2 : i - 1, in = i == n - 1 ? 1 : i + 1;
            for (int a = 0; a < 3; a++) v[a] = w->p[in][a] - w->p[ip][a];
        }
        real nv = sqrt(ts_dot(v, v));
        for (int a = 0; a < 3; a++) w->nrm[i][a] = v[a] / nv;
    }
    for (int i = 0; i < nrec; i++) free(recs[i].data);
    free(recs);
    return w;
}

static inline int wp_next(const WPSet *w, int g) { return g + 1 < w->n ? g + 1 : 1; }
static inline int wp_prev(const WPSet *w, int g) { return g - 1; }   /* gates are 1..n-1 */

static inline real wp_side(const WPSet *w, int g, const real *p) {
    real d[3] = {p[0] - w->p[g][0], p[1] - w->p[g][1], p[2] - w->p[g][2]};
    return ts_dot(d, w->nrm[g]);
}

static inline real dist3(const real *a, const real *b) {
    real d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    return sqrt(ts_dot(d, d));
}

// distance from p to the leg into gate g
static real wp_leg_dist(const WPSet *w, int g, const real *p) {
    const real *a = w->p[wp_prev(w, g)], *b = w->p[g];
    real ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real s = ts_clip(ts_dot(ap, ab) / ts_dot(ab, ab), 0.0, 1.0);
    real c[3] = {a[0] + s * ab[0], a[1] + s * ab[1], a[2] + s * ab[2]};
    return dist3(p, c);
}

// gate g between positions p0 -> p1: 0 no crossing, 1 passed, -1 crossed outside the radius
static int wp_cross(const WPSet *w, int g, const real *p0, const real *p1, real radius, real *err) {
    real s0 = wp_side(w, g, p0), s1 = wp_side(w, g, p1);
    if (!(s0 < 0.0 && s1 >= 0.0)) return 0;
    real f = -s0 / (s1 - s0);
    real c[3] = {p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1]), p0[2] + f * (p1[2] - p0[2])};
    *err = dist3(c, w->p[g]);
    return *err <= radius ? 1 : -1;
}

// --- reset --------------------------------------------------------------------------

static void ts_compute_obs(Tailsitter *env);

static void ts_reset(Tailsitter *env) {
    const TSModel *m = env->m;
    const WPSet *w = env->wp;
    real ramp = env->dr_ramp_steps > 0 ? env->env_steps / env->dr_ramp_steps : 1.0;
    if (ramp > 1.0) ramp = 1.0;
    env->dr = env->dr_scale * (env->dr_start + (1.0 - env->dr_start) * ramp);
    env->radius = env->gate_radius + (env->gate_radius0 - env->gate_radius) * (1.0 - ramp);
    ts_sample(env);
    env->tick = 0;
    env->gates = 0;
    env->misses = 0;
    if (ts_unif(env, 0, 1) < env->p_start_zero) {
        // the start podium: the hover trim at waypoint 0, turned to the lap's heading
        memcpy(env->x, m->start_x, sizeof(real) * TS_NX);
        for (int i = 0; i < 3; i++) { env->x[i] = w->p[0][i]; env->x[3 + i] = 0.0; }
        env->gate = 1;
        env->from_start = 1;
        env->k0 = 0;
    } else {
        // somewhere on the lap: FlatINDI's nominal flight of the planned lap, perturbed
        int k = (int)(ts_rand(env) % (uint32_t)m->n_ref);
        memcpy(env->x, m->ref_X + TS_NX * k, sizeof(real) * TS_NX);
        const real *r = m->ref_pva + 9 * k;    // on the planned lap, as ocean/tailsitter starts
        for (int i = 0; i < 3; i++) {
            env->x[i] = r[i] + ts_unif(env, -0.3, 0.3);
            env->x[3 + i] += ts_unif(env, -0.3, 0.3);
            env->x[10 + i] += ts_unif(env, -0.3, 0.3);
        }
        real ax[3] = {ts_normal(env), ts_normal(env), ts_normal(env)};
        real an = sqrt(ts_dot(ax, ax)) + 1e-9, ang = ts_unif(env, 0, 0.1);
        real dq[4] = {cos(ang / 2), sin(ang / 2) * ax[0] / an, sin(ang / 2) * ax[1] / an, sin(ang / 2) * ax[2] / an};
        real q[4];
        ts_qmul(env->x + 6, dq, q);
        memcpy(env->x + 6, q, sizeof(q));
        // the next gate: the first the planned lap reaches after this time, and
        // past any whose plane the start is already beyond
        real t = k * m->ctrl_dt;
        int g = 1;
        while (g < w->n - 1 && w->t[g] <= t) g++;
        if (t >= w->t[w->n - 1]) g = 1;
        for (int i = 0; i < 3 && wp_side(w, g, env->x) >= 0.0; i++) g = wp_next(w, g);
        env->gate = g;
        env->from_start = 0;
        env->k0 = k;
    }
    for (int i = 0; i < TS_DELAY_MAX; i++) { env->pwm_buf[i][0] = env->x[17]; env->pwm_buf[i][1] = env->x[18]; }
    env->buf_head = 0;
    for (int i = 0; i < TS_ATN; i++) env->prev_action[i] = env->t_prev_action[i] = 0.0f;
    env->eint[0] = env->eint[1] = env->eint[2] = 0.0;
    env->ret = 0; env->sum_gate_err = 0; env->sum_speed = 0; env->laps = 0; env->lap_time = 0;
    env->t_start = 0;
    ts_compute_obs(env);
}

// --- observation ------------------------------------------------------------------

static void ts_compute_obs(Tailsitter *env) {
    const TSModel *m = env->m;
    const WPSet *w = env->wp;
    const real *x = env->x;
    float *o = env->observations;
    real R[3][3];
    ts_qrot(x + 6, R);
    if (env->noise[1] > 0) {
        real th[3] = {env->noise[1] * ts_normal(env), env->noise[1] * ts_normal(env), env->noise[1] * ts_normal(env)};
        real an = sqrt(ts_dot(th, th)) + 1e-12;
        real dq[4] = {cos(an / 2), sin(an / 2) * th[0] / an, sin(an / 2) * th[1] / an, sin(an / 2) * th[2] / an}, Rd[3][3], Rn[3][3];
        ts_qrot(dq, Rd);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Rn[i][j] = R[i][0] * Rd[0][j] + R[i][1] * Rd[1][j] + R[i][2] * Rd[2][j];
        memcpy(R, Rn, sizeof(R));
    }
    real p[3], v[3], om[3];
    for (int i = 0; i < 3; i++) {
        p[i] = x[i] + env->noise[2] * ts_normal(env);
        v[i] = x[3 + i] + env->noise[3] * ts_normal(env);
        om[i] = x[10 + i] + env->noise[0] * ts_normal(env);
    }
#define TS_BODY(vw, out) do { for (int _i = 0; _i < 3; _i++) \
        (out)[_i] = R[0][_i] * (vw)[0] + R[1][_i] * (vw)[1] + R[2][_i] * (vw)[2]; } while (0)
    int j = 0;
    real bv[3], wv[3];
    int g = env->gate;
    for (int k = 0; k < WP_K; k++) {
        // the gate's position (body, /10 m, clipped) and its normal (body)
        for (int i = 0; i < 3; i++) wv[i] = w->p[g][i] - p[i];
        real dn = sqrt(ts_dot(wv, wv)), sc = dn > 30.0 ? 30.0 / dn : 1.0;
        for (int i = 0; i < 3; i++) wv[i] *= sc / 10.0;
        TS_BODY(wv, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
        TS_BODY(w->nrm[g], bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
        o[j++] = (float)(w->v[g] / 10.0);
        g = wp_next(w, g);
    }
    for (int i = 0; i < 3; i++) wv[i] = v[i] / 10.0;
    TS_BODY(wv, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    for (int a = 0; a < 3; a++) o[j++] = (float)R[1][a];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) if (a != 1) o[j++] = (float)R[a][b];
#undef TS_BODY
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(om[i] / 5.0, -5, 5);
    for (int s = 0; s < 2; s++)
        o[j++] = (float)((x[15 + s] + env->noise[4] * ts_normal(env) - m->trim_x[15 + s]) / 1e4);
    for (int i = 0; i < TS_ATN; i++) o[j++] = env->prev_action[i];
}

// --- the tracking teacher's observation (distillation) --------------------------------

static inline int wp_tref_idx(const Tailsitter *env, int ahead) {
    return (env->k0 + env->tick + ahead) % env->m->n_ref;
}
static inline const real *wp_tref(const Tailsitter *env, int ahead) {
    return env->m->ref_pva + 9 * wp_tref_idx(env, ahead);
}

static void wp_teacher_obs(Tailsitter *env, float *o) {
    const TSModel *m = env->m;
    const real *x = env->x;
    const real *r = wp_tref(env, 0);
    real R[3][3];
    ts_qrot(x + 6, R);
    if (env->noise[1] > 0) {
        // attitude noise as a small body rotation
        real th[3] = {env->noise[1] * ts_normal(env), env->noise[1] * ts_normal(env), env->noise[1] * ts_normal(env)};
        real an = sqrt(ts_dot(th, th)) + 1e-12;
        real dq[4] = {cos(an / 2), sin(an / 2) * th[0] / an, sin(an / 2) * th[1] / an, sin(an / 2) * th[2] / an}, Rd[3][3], Rn[3][3];
        ts_qrot(dq, Rd);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Rn[i][j] = R[i][0] * Rd[0][j] + R[i][1] * Rd[1][j] + R[i][2] * Rd[2][j];
        memcpy(R, Rn, sizeof(R));
    }
    real p[3], v[3], om[3];
    for (int i = 0; i < 3; i++) {
        p[i] = x[i] + env->noise[2] * ts_normal(env);
        v[i] = x[3 + i] + env->noise[3] * ts_normal(env);
        om[i] = x[10 + i] + env->noise[0] * ts_normal(env);
    }
    // everything in the (measured) body frame: a tailsitter's response to a
    // world-frame error flips between hover and wing-borne flight
#define TS_BODY(vw, out) do { for (int _i = 0; _i < 3; _i++) \
        (out)[_i] = R[0][_i] * (vw)[0] + R[1][_i] * (vw)[1] + R[2][_i] * (vw)[2]; } while (0)
    int j = 0;
    real w[3], bv[3];
    for (int i = 0; i < 3; i++) w[i] = ts_clip(p[i] - r[i], -3, 3);
    TS_BODY(w, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    for (int i = 0; i < 3; i++) w[i] = ts_clip((v[i] - r[3 + i]) / 2.0, -5, 5);
    TS_BODY(w, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    for (int i = 0; i < 3; i++) w[i] = r[3 + i] / 10.0;
    TS_BODY(w, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    for (int i = 0; i < 3; i++) w[i] = r[6 + i] / 10.0;
    TS_BODY(w, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    static const int ahead[3] = {50, 125, 250};
    for (int a = 0; a < 3; a++) {
        const real *ra = wp_tref(env, ahead[a]);
        for (int i = 0; i < 3; i++) w[i] = ts_clip((ra[i] - p[i]) / 5.0, -3, 3);
        TS_BODY(w, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    }
    // gravity's direction (world up) in the body, and the world-frame
    // attitude (heading matters: the lap is fixed in the world)
    for (int a = 0; a < 3; a++) o[j++] = (float)R[1][a];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) if (a != 1) o[j++] = (float)R[a][b];
    const real *Rr = m->ref_R + 9 * wp_tref_idx(env, 0);
    for (int c = 0; c < 3; c += 2) {      // the reference nose and belly, in the body
        real rc[3] = {Rr[c], Rr[3 + c], Rr[6 + c]};
        TS_BODY(rc, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    }
#undef TS_BODY
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(om[i] / 5.0, -5, 5);
    for (int s = 0; s < 2; s++)
        o[j++] = (float)((x[15 + s] + env->noise[4] * ts_normal(env) - m->trim_x[15 + s]) / 1e4);
    for (int i = 0; i < TS_ATN; i++) o[j++] = env->t_prev_action[i];
    const real *uf = m->ref_u + 4 * wp_tref_idx(env, 0);
    o[j++] = (float)(uf[0] / 30.0); o[j++] = (float)(uf[1] / 30.0);
    o[j++] = (float)((uf[2] - 0.5) * 2.0); o[j++] = (float)((uf[3] - 0.5) * 2.0);
    // the leaky integral of the position error (tau 2 s, |.| <= 1 m s), in the
    // body: the steady force / torque / wind a feedback-only law leaves as an offset
    real lk = exp(-m->ctrl_dt / 2.0), bi[3], wi[3];
    for (int i = 0; i < 3; i++) {
        env->eint[i] = ts_clip(env->eint[i] * lk + (p[i] - r[i]) * m->ctrl_dt, -1.0, 1.0);
        wi[i] = env->eint[i];
    }
    for (int i = 0; i < 3; i++) bi[i] = R[0][i] * wi[0] + R[1][i] * wi[1] + R[2][i] * wi[2];
    for (int i = 0; i < 3; i++) o[j++] = (float)(bi[i] * 2.0);
}

// re-phase the teacher's reference to the nearest point of the planned lap
// (searched -0.5 .. +1 s about its current phase): the teacher then follows
// the path at the planned speed for wherever the vehicle is, which the
// waypoint student can infer, instead of chasing a reference that a student
// running late has fallen behind
static void wp_tsync(Tailsitter *env) {
    const TSModel *m = env->m;
    int n = m->n_ref, cur = wp_tref_idx(env, 0), best = cur;
    // only where the lap is flown fast: at a rest point (the podium, the hover
    // tail) the nearest point is "stay here" and the teacher would never leave
    const real *rc = m->ref_pva + 9 * cur;
    if (rc[3] * rc[3] + rc[4] * rc[4] + rc[5] * rc[5] < 2.0 * 2.0) return;
    real bd = 1e30;
    int dlo = cur < 125 ? -cur : -125;     // never back across the lap's start
    for (int d = dlo; d <= 250; d++) {
        int k = ((cur + d) % n + n) % n;
        const real *r = m->ref_pva + 9 * k;
        real dd = (env->x[0] - r[0]) * (env->x[0] - r[0]) + (env->x[1] - r[1]) * (env->x[1] - r[1])
                + (env->x[2] - r[2]) * (env->x[2] - r[2]);
        if (dd < bd) { bd = dd; best = k; }
    }
    env->k0 = ((best - env->tick) % n + n) % n;
}

// the teacher's action -> plant input (about the planner's feedforward), and a
// plant input -> each policy's action (for their previous-action inputs)
static inline void wp_teacher_command(const Tailsitter *env, const float a[TS_ATN], real u[4]) {
    const TSModel *m = env->m;
    const real *uf = m->ref_u + 4 * wp_tref_idx(env, 0);
    for (int s = 0; s < 2; s++) u[s] = ts_clip(uf[s] + ts_clip(a[s], -1, 1) * env->t_act_el, -m->emax, m->emax);
    for (int s = 2; s < 4; s++) u[s] = ts_clip(uf[s] + ts_clip(a[s], -1, 1) * env->t_act_pwm, TS_PWM_MIN, 1.0);
}
static inline void wp_actions_of(const Tailsitter *env, const real u[4], float a_s[TS_ATN], float a_t[TS_ATN]) {
    const TSModel *m = env->m;
    const real *uf = m->ref_u + 4 * wp_tref_idx(env, 0);
    for (int s = 0; s < 4; s++) {
        real rs = s < 2 ? env->act_el : env->act_pwm, rt = s < 2 ? env->t_act_el : env->t_act_pwm;
        a_s[s] = (float)ts_clip((u[s] - m->trim_u[s]) / rs, -1, 1);
        a_t[s] = (float)ts_clip((u[s] - uf[s]) / rt, -1, 1);
    }
}

// --- step ---------------------------------------------------------------------------

// action -> plant input: about the hover trim (no feedforward: no planner)
static inline void ts_command(const Tailsitter *env, const float a[TS_ATN], real u[4]) {
    const TSModel *m = env->m;
    for (int s = 0; s < 2; s++) u[s] = ts_clip(m->trim_u[s] + a[s] * env->act_el, -m->emax, m->emax);
    for (int s = 2; s < 4; s++) u[s] = ts_clip(m->trim_u[s] + a[s] * env->act_pwm, TS_PWM_MIN, 1.0);
}

static void ts_physics(Tailsitter *env, const real u[4]) {
    const TSModel *m = env->m;
    real cdt = m->ctrl_dt, dt = cdt / env->substeps;
    // the gust: an OU process sampled once per control period
    real ag = exp(-cdt / env->gust_tau), sg = env->gust_std * sqrt(1 - ag * ag);
    for (int i = 0; i < 3; i++) {
        env->gust[i] = ag * env->gust[i] + sg * ts_normal(env);
        env->plant.wind[i] = env->wind_mean[i] + env->gust[i];
    }
    for (int s = 0; s < env->substeps; s++) {
        // ring of length nd: the PWM the ESC sees is the one sent nd substeps ago
        int h = env->buf_head;
        real now[4] = {u[0], u[1], env->pwm_buf[h][0], env->pwm_buf[h][1]};
        env->pwm_buf[h][0] = u[2];
        env->pwm_buf[h][1] = u[3];
        env->buf_head = (h + 1) % env->nd;
        ts_step(&env->plant, env->x, now, dt);
    }
}


static void ts_end_episode(Tailsitter *env, int crashed, int missed) {
    Log *l = &env->log;
    l->episode_return += env->ret;
    l->episode_length += env->tick;
    l->crash += crashed;
    if (crashed) l->crash_gate += env->gate;
    l->miss += missed;
    l->gates += env->gates;
    l->laps += env->laps;
    l->lap_time += env->lap_time;
    l->gate_err += env->gates > 0 ? env->sum_gate_err / env->gates : 0.0;
    l->speed += env->tick > 0 ? env->sum_speed / env->tick : 0.0;
    // the sweep's objective: gates per episode (fast and alive); a crash costs
    // 5, a missed gate 2
    l->score += env->gates - 5.0f * crashed - 2.0f * env->misses;
    l->dr += env->dr;
    l->n += 1.0f;
}

void c_reset(Tailsitter *env) { ts_reset(env); }

// one control period at plant input u; a is the action it came from (for the
// action-rate cost and the previous-action input)
static void wp_step_u(Tailsitter *env, const real u[4], const float a[TS_ATN]) {
    const WPSet *w = env->wp;
    float da2 = 0.0f;
    for (int i = 0; i < TS_ATN; i++) {
        float d = a[i] - env->prev_action[i];
        da2 += d * d;
    }
    real p0[3] = {env->x[0], env->x[1], env->x[2]};
    real d0 = dist3(p0, w->p[env->gate]);
    env->ended = 0;
    float a_s[TS_ATN], a_t[TS_ATN];
    wp_actions_of(env, u, a_s, a_t);     // at this tick's reference sample
    ts_physics(env, u);
    env->tick++;
    env->env_steps += 1.0;
    for (int i = 0; i < TS_ATN; i++) { env->prev_action[i] = a[i]; env->t_prev_action[i] = a_t[i]; }
    (void)a_s;

    const real *x = env->x;
    int g = env->gate;
    real prog = d0 - dist3(x, w->p[g]);
    // progress is paid up to v_cap (a speed limit by reward: past it, racing
    // earns nothing more and the far turn's risk is all that is left)
    // ... and up to 1.2x the planner's nominal speed into this gate (its input:
    // a hover lobe is flown slowly)
    real vg = w->v[g], vlim = fmin(env->v_cap, fmax(1.2 * vg, 1.5));
    real pmax = vlim * env->m->ctrl_dt;
    if (prog > pmax) prog = pmax;
    real spd = sqrt(x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);
    real over = spd - (1.5 * vg + 1.0);
    real over_pen = over > 0 ? env->w_over * over * over : 0.0;
    real err = 0.0;
    int cr = wp_cross(w, g, p0, x, env->radius, &err);
    int passed = cr == 1, missed = cr == -1;
    if (passed) {
        env->gates++;
        env->sum_gate_err += err;
        if (g == w->n - 1 && env->from_start) {
            env->laps++;
            env->lap_time += env->tick * env->m->ctrl_dt - env->t_start;
            env->t_start = env->tick * env->m->ctrl_dt;
        }
    }
    // a miss is not the end (drone_race's lesson: a fatal miss teaches the
    // policy to stay away from the planes): it costs w_miss and the next gate is
    // the target
    if (cr) env->gate = wp_next(w, g);
    env->misses += missed;
    env->sum_speed += sqrt(x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);
    real om2 = x[10] * x[10] + x[11] * x[11] + x[12] * x[12];
    int finite = 1;
    for (int i = 0; i < TS_NX; i++) if (!isfinite(x[i])) finite = 0;
    int crashed = !finite || om2 > 30.0 * 30.0 || wp_leg_dist(w, env->gate, x) > env->corridor;
    int timeout = env->tick >= env->max_steps;

    // the gate bonus scales with how central the pass is
    real rew = env->w_alive + env->w_prog * prog + env->w_gate * passed * (1.0 - 0.5 * err / env->radius)
             - env->w_miss * missed - env->w_rate * om2 - env->w_da * da2 - over_pen;
    if (crashed) rew = -1.0;
    rew = ts_clip(rew, -1.0, 1.0);
    env->rewards[0] = (float)rew;
    env->terminals[0] = 0.0f;
    env->ret += rew;
    if (crashed || timeout) {
        env->terminals[0] = 1.0f;
        env->ended = 1; env->last_crash = crashed; env->last_gates = env->gates; env->last_misses = env->misses;
        ts_end_episode(env, crashed, env->misses > 0);
        ts_reset(env);
        return;
    }
    ts_compute_obs(env);
}

void c_step(Tailsitter *env) {
    float a[TS_ATN];
    for (int i = 0; i < TS_ATN; i++) {
        float ai = env->actions[i];
        if (!(ai == ai)) ai = 0.0f;
        a[i] = ai < -1.0f ? -1.0f : (ai > 1.0f ? 1.0f : ai);
    }
    real u[4];
    ts_command(env, a, u);
    wp_step_u(env, u, a);
}

void c_render(Tailsitter *env) { (void)env; }
void c_close(Tailsitter *env) { (void)env; }

static void ts_init(Tailsitter *env) {
    const char *path = getenv("TAILSITTER_DATA");
    if (!path) path = "ocean/tailsitter/tailsitter.dat";
    if (g_ts_model == NULL) g_ts_model = ts_load(path);
    if (g_wp == NULL) g_wp = wp_load(path);
    env->m = g_ts_model;
    env->wp = g_wp;
    uint32_t s = env->rng * 2654435761u + 0x9E3779B9u;
    env->rng = s ? s : 1u;
    for (int i = 0; i < 8; i++) ts_rand(env);
    env->env_steps = 0;
    env->t_act_el = 29.334247056394815f;
    env->t_act_pwm = 0.4286837081424892f;
    ts_perturb_nominal(env->m, &env->d);
    ts_plant_init(&env->plant, env->m, &env->d);
}
