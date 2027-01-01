// (PufferLib 5.0 copy of ocean/tailsitter/tailsitter.h from the 4.0 port,
// ~/code/PufferLib-tailsitter: the env proper; tailsitter.h wraps it in the
// 5.0 API.  Log gains `perf`, the sweep metric.)
//
// Tailsitter: track the oblong figure-eight (hover lobe, transition to
// wing-borne flight, an 11 m/s turn, transition back) under domain
// randomization of the model and the disturbances, with a recurrent policy.
//
// Plant: plant.h, a port of flap_simulation's JAX plant, held to it by
// sim/rl/puffer/check_c.py.  Data (wing lattice, reference lap, FlatINDI's
// nominal flight of it as start states): sim/rl/puffer/export.py.
// Physics at ctrl_dt / substeps (2 kHz by default: FlatINDI flies the lap the
// same at 1, 2 and 8 kHz), with the ESC transport delay; the policy at 250 Hz.
// The robustness benchmark against FlatINDI is sim/rl/puffer/bench.py.
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "plant.h"
#define TS_INS_X real
#include "ts_ins.h"

// TS_WIND_OBS (compile flag): the oracle wind observation -- the wind now and
// 0.25 / 0.5 / 1 s ahead, body frame (12 more)
#ifdef TS_WIND_OBS
#define TS_OBS 64
#else
#define TS_OBS 52
#endif
#define TS_GUST_AHEAD 256      // control steps of the gust kept ahead (> 1 s)
#define TS_ATN 4
#define TS_DELAY_MAX 32
#define TS_PWM_MIN 0.05

typedef struct Log Log;      // (pufferenv.h has it too; a repeated typedef is fine in C11 and C++)
struct Log {
    float perf;             // = score (5.0's sweep metric)
    float episode_return;
    float episode_length;
    float crash;
    float survived;
    float rms_err;          // per episode, over what was flown
    float rms_err_survived; // the same, summed over survivors only
    float max_err;
    float score;
    float dr;
#ifdef TS_GATE
    // gate racing (tailsitter.cu TS_GATE), counted as they happen (every step, not per ended
    // episode -- the trainer only folds ended episodes, which until the runs are several episodes
    // long are mostly crashes): seconds flown, gates, gates within 2 m, summed miss, crashes
    float secs, gates, gates_good, gate_miss, crashes;
#ifdef TS_JOINT
    // acro: seconds, summed |rate error| (rad/s x s), crashes, summed elevon |da| and |dda| (deg per decision), decisions
    float a_secs, a_err, a_yaw, a_crashes, a_du, a_ddu, a_n;
    // holding a finish: seconds, summed distance (m x s), motor-seconds at full throttle, summed motor |dPWM|
    float h_secs, h_dist, h_sat, h_dpwm, h_dz2;
#endif
#endif
    float n;
};

typedef struct Tailsitter {
    float *observations, *actions, *rewards, *terminals;
    int num_agents;
    Log log;
    unsigned int rng;

    // config
    int substeps, max_steps;
    float dr_scale, dr_start, dr_ramp_steps;
    float p_start_zero, max_pos_err;
    float ground;           // > 0: the lap is flown this high, below it is a crash (survival mode)
    float ground_max;       // > ground: each episode's ground drawn U[ground, ground_max] (recovery from deep sinks)
    int ref_sync;           // 1: re-phase the reference to the nearest point of the lap (path following)
    float w_pos, pos_scale, w_vel, w_alive, w_rate, w_da, w_act, w_att, reward_scale, crash_penalty;
    float act_el, act_pwm;   // action range about the feedforward: deg, PWM
    int obs_noise;
    float noise_cap;        // sensor noise scale <= this (the dynamics may go wider)
    // wind (wind.h): wind_steady_max 0 = the legacy ranges
    float wind_steady_max, wind_vert_max, gust_std_max, gust_tau_min, gust_tau_max, wind_pow;
    int course_mode;        // 0: the lap (course 0); 1: a random generated course per episode; 2: any course
    float p_hover, hover_r; // start-of-lap episodes: this share engage from a pilot's hover near the start
                            // (offset <= hover_r m, any heading, some motion and tilt) on a part-converged INS
    int hover_ep;           // this episode's start is such a hover
    int ins;                // 1: the policy sees the GPS-aided INS estimate (ts_ins.h), not the true state
    float ins_scale;        // its sensor noise scaled by a per-episode log-uniform factor in [1/ins_scale, ins_scale]
    int oracle;             // TS_WIND_OBS builds: 0 = zeros for the wind observation (what flight has)
    int wind_est;           // ins: the filter estimates the wind (force-model fusion) and the wind observation is it
    int wind_model;         // 0: the OU models above, 1: Dryden low-altitude (wind.h), scaled by height
    float w20_max, wind_alt, gust_vref;   // Dryden: max wind 20 ft up; lap height if no ground; field speed

    // state
    const TSModel *m;
    TSPlant plant;
    TSPerturb d;
    real x[TS_NX];
    real pwm_buf[TS_DELAY_MAX][2];
    int nd, buf_head;
    real el_buf[TS_DELAY_MAX][2];   // the servos' transport delay (TS_DR_FLIGHT): nde substeps
    int nde, el_head;
    int k0, tick;
    real wind_mean[3], gust[3], gust_std, gust_tau;
    // the gust's future: gust_buf[(gust_head + k) % TS_GUST_AHEAD] acts k
    // control steps from now (gust == the k = 0 one)
    real gust_buf[TS_GUST_AHEAD][3];
    int gust_head;
    real w20, wdir[2], h0, dry_T[3], dry[4];   // Dryden: this episode's W20, direction, lap height, filters
    real noise[5];          // gyro, att, pos, vel, rpm std (this episode)
    float prev_action[TS_ATN];
    real ground_ep;         // this episode's ground
    int course, nref;       // this episode's course and its reference (pointers into the model's)
    const real *rpva, *rR, *rX, *ru, *sx;
    TSSens sens;            // ins: the sensors and the estimator
    TSIns est;
    real xe[TS_NX];         // ... its estimate (p, v, q, om; the rest true)
    real xprev[TS_NX];      // the state before the step's physics
    real eint[3];           // leaky integral of the (measured) position error, world, m s
    double env_steps;
    float dr;               // this episode's randomization scale
    // episode stats
    double sum_e2, max_e, ret;
} Tailsitter;

static TSModel *g_ts_model = NULL;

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

// --- reference ---------------------------------------------------------------------

static inline int ts_ref_idx(const Tailsitter *env, int ahead) {
#ifdef TS_REF_HOLD
    // (the WP_HOLD_END distillation) the reference holds its end, the finish hover, instead of
    // starting the lap again
    // (k0 is then the plain offset, ts_ref_sync's possibly negative)
    int k = env->k0 + env->tick + ahead;
    return k < 0 ? 0 : (k < env->nref ? k : env->nref - 1);
#else
    return (env->k0 + env->tick + ahead) % env->nref;
#endif
}
static inline const real *ts_ref(const Tailsitter *env, int ahead) {
    return env->rpva + 9 * ts_ref_idx(env, ahead);
}

// path following: re-phase the reference to the nearest point of the planned lap
// (searched -0.24 .. +1 s about its phase), where the lap is flown faster than
// 2 m/s -- the reference then waits for an airframe a headwind holds back
// instead of running away from it; at the rest points (the podium, the hover
// tail) the clock runs, or the nearest point would be "stay here"
static void ts_ref_sync(Tailsitter *env) {
    const TSModel *m = env->m;
    int n = env->nref, cur = ts_ref_idx(env, 0), best = cur;
    const real *rc = env->rpva + 9 * cur;
    if (rc[3] * rc[3] + rc[4] * rc[4] + rc[5] * rc[5] < 2.0 * 2.0) return;
    real bd = 1e30;
    int dlo = cur < 60 ? -cur : -60;
    for (int d = dlo; d <= 250; d++) {
#ifdef TS_REF_HOLD
        if (cur + d >= n) break;          // the course ends (its finish is its start: never wrap onto it)
        int k = cur + d;
#else
        int k = (cur + d) % n;
#endif
        const real *r = env->rpva + 9 * k;
        const real *xs = env->ins ? env->xe : env->x;     // where the airframe thinks it is
        real dd = (xs[0] - r[0]) * (xs[0] - r[0]) + (xs[1] - r[1]) * (xs[1] - r[1])
                + (xs[2] - r[2]) * (xs[2] - r[2]);
        if (dd < bd) { bd = dd; best = k; }
    }
#ifdef TS_REF_HOLD
    env->k0 = best - env->tick;          // no wrap: ts_ref_idx clamps, so k0 must not encode a lap
#else
    env->k0 = ((best - env->tick) % n + n) % n;
#endif
}

// --- reset --------------------------------------------------------------------------

#include "wind.h"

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
#ifdef TS_DR_SIDESLIP
    // sideslip model errors, where the plant is least certain (applied in ts_accel_post): the sideways drag's
    // bluff-body Cd ~0.53-1.2 (x the nominal 0.8), a yaw stiffness of +-2x the lattice's typical 1.2e-5 m^3
    // (stable, neutral or divergent), the roll from sideslip 0.5-2x its typical 1.5e-4 m^3
    d->side_k = ts_logu(env, 1.5, f);
    d->cn_beta = f * ts_unif(env, -2.4e-5, 2.4e-5);
    d->cl_beta = (ts_logu(env, 2.0, f) - 1.0) * 1.5e-4;
#endif
    ts_sample_wind(env, f);
    if (env->wind_model == 1) {
        // stationary start: unit-variance lags (y2's variance is a T / (T + T) = 1/2 of y1's)
        for (int c = 0; c < 2; c++) {
            env->dry[2 * c] = ts_normal(env);
            env->dry[2 * c + 1] = 0.5 * env->dry[2 * c] + 0.8660254037844386 * 0.5773502691896258 * ts_normal(env);
        }
        real z[3] = {ts_normal(env), 0.0, 0.0};
        ts_dryden_next(env, z, env->gust_buf[0]);
        for (int k = 1; k < TS_GUST_AHEAD; k++) ts_dryden_next(env, env->gust_buf[k - 1], env->gust_buf[k]);
        env->gust_head = 0;
    } else {
        real ag = exp(-m->ctrl_dt / env->gust_tau), sg = env->gust_std * sqrt(1 - ag * ag);
        for (int i = 0; i < 3; i++) env->gust_buf[0][i] = env->gust_std * ts_normal(env);
        for (int k = 1; k < TS_GUST_AHEAD; k++)
            for (int i = 0; i < 3; i++) env->gust_buf[k][i] = ag * env->gust_buf[k - 1][i] + sg * ts_normal(env);
        env->gust_head = 0;
    }
    for (int i = 0; i < 3; i++) env->gust[i] = env->gust_buf[0][i];
    ts_wind_world(env, env->gust, 0.0, d->wind);
    real delay = m->esc_delay + f * (ts_unif(env, 0.001, 0.004) - m->esc_delay);
    real sim_dt = m->ctrl_dt / env->substeps;
    env->nd = (int)lround(delay / sim_dt);
    if (env->nd < 1) env->nd = 1;
    if (env->nd > TS_DELAY_MAX - 1) env->nd = TS_DELAY_MAX - 1;
    env->nde = 0;
#ifdef TS_DR_FLIGHT
    // the airframe as flown (blackbox 2026-12-16 and 12-25, sim/sysid/derivs.py over three laps) against the
    // lattice: roll power 1.6-2.1x, pitch power 0.3-0.8x, yaw per differential elevon -1.1 rad/s^2/deg more
    // at 11 m/s, roll damping 0.3-0.6x, the pitch rate term up to +16 /s more, the servos ~10-30 ms of lag
    // and 0-18 ms of delay, not 60 ms.  The ranges hold those and the design model
    d->servo_tau = exp(f * ts_unif(env, log(0.012 / 0.06), 0.0));
    env->nde = (int)lround(f * ts_unif(env, 0.0, 0.018) / sim_dt);
#ifdef TS_DR_COMPUTE
#ifndef TS_COMPUTE_LO
#define TS_COMPUTE_LO 0.005
#define TS_COMPUTE_HI 0.009
#endif
    // the network's own time: on the FC its work is spread over the PID loops and all four outputs leave 5.9 ms after the inputs
    // were read (rnn_policy.c's units, joint_unit_us.txt), the gyro's filter before that: 5-9 ms, not 0
    {
        const int late = (int)lround(f * ts_unif(env, TS_COMPUTE_LO, TS_COMPUTE_HI) / sim_dt);
        env->nde += late; env->nd += late;
        if (env->nd > TS_DELAY_MAX - 1) env->nd = TS_DELAY_MAX - 1;
    }
#endif
    if (env->nde > TS_DELAY_MAX - 1) env->nde = TS_DELAY_MAX - 1;
    d->elevon = ts_logu(env, 1.1, f);
#ifdef TS_DR_THRUST
    // the hover throttle: 0.61-0.66 in the 12-24 and 12-25 logs, 0.77 in the firmware's SITL, 0.69 here; at +-5 % the
    // policies settled up to 1-2 m high or low instead of correcting
    d->thrust = exp(f * ts_unif(env, log(0.68), log(1.5)));
#endif
    d->k_roll = 1.0 + f * ts_unif(env, 0.0, 1.2);
    d->k_pitch = 1.0 - f * ts_unif(env, 0.0, 0.7);
    d->n_da = -f * ts_unif(env, 0.0, 0.0000050);
    d->l_p = f * ts_unif(env, 0.0, 0.00018);
    d->m_q = f * ts_unif(env, 0.0, 0.00006);
    d->m_al = f * ts_unif(env, -0.000025, 0.000005);
#endif
#ifdef TS_DR_RECOIL
    // the elevons' recoil: without it no airframe here chatters as the plane does (elevons 10 deg rms, 20 Hz in acro, 15 Hz hovering);
    // fitted to ZL1's flight: pitch 0.02-0.10, mostly 0.02-0.05, roll 0.001-0.03
    d->rec_q = f * ts_unif(env, 0.0, 0.10);
    d->rec_r = f * ts_unif(env, 0.0, 0.03);
#endif
    real nf = env->obs_noise ? (f < env->noise_cap ? f : env->noise_cap) : 0.0;
    env->noise[0] = 0.05 * nf; env->noise[1] = 0.01 * nf; env->noise[2] = 0.02 * nf;
    env->noise[3] = 0.05 * nf; env->noise[4] = 200.0 * nf;
    ts_plant_init(&env->plant, m, d);
}

static void ts_compute_obs(Tailsitter *env);

// --- the GPS-aided INS (ts_ins.h) ------------------------------------------------------

// sensors and filter for a new episode, at its start state: the filter starts
// near the truth (a converged filter's velocity / tilt / heading error)
static void ts_ins_start(Tailsitter *env) {
    TSInsParam p;
    ts_ins_default(&p);
#ifdef TS_JOINT
    p.gyro_bias_prior = 0.00349f;           // (rnn_policy.c RNN_GB_PRIOR)
#endif
    if (env->ins_scale > 1.0f) {
        const real l = log(env->ins_scale);
        const ins_real k = (ins_real)exp(ts_unif(env, -l, l));
        p.gyro_noise *= k; p.gyro_bias *= k; p.acc_noise *= k; p.acc_bias *= k;
        p.gps_ph *= k; p.gps_pv *= k; p.gps_pw *= k; p.gps_vh *= k; p.gps_vv *= k;
    }
    ins_real p0[3], v0[3], q[4];
    for (int i = 0; i < 3; i++) { p0[i] = (ins_real)env->x[i]; v0[i] = (ins_real)env->x[3 + i]; }
    for (int i = 0; i < 4; i++) q[i] = (ins_real)env->x[6 + i];
    ts_sens_reset(&env->sens, &p, ts_rand(env), p0, v0);
    ins_real v[3], R[3][3], thw[3], thb[3], pe[3];
    // a pilot's hover start: the firmware's INS after its heading fit (SITL: ~0.5 m, 5 deg off)
    const ins_real sp = env->hover_ep ? 0.5f : 0.0f, sh = env->hover_ep ? 0.087f : 0.052f;
    for (int i = 0; i < 3; i++) {
        v[i] = v0[i] + (env->hover_ep ? 0.1f : 0.05f) * (ins_real)ts_normal(env);
        pe[i] = p0[i] + sp * (ins_real)ts_normal(env);
    }
    ins_qrot(q, R);
    thw[0] = 0.0175f * (ins_real)ts_normal(env); thw[1] = sh * (ins_real)ts_normal(env);
    thw[2] = 0.0175f * (ins_real)ts_normal(env);
    for (int i = 0; i < 3; i++) thb[i] = R[0][i] * thw[0] + R[1][i] * thw[1] + R[2][i] * thw[2];
    ins_qrotvec(q, thb);
    ts_ins_init(&env->est, &p, pe, v, q, env->hover_ep ? 0.6f : 0.3f, env->hover_ep ? 0.15f : 0.05f, sh);
    if (env->wind_est && env->m->has_phi) {
        const real *ph = env->m->phi;
        TSAeroModel am;
        memset(&am, 0, sizeof(am));
        am.kx = (ins_real)ph[0]; am.kz = (ins_real)ph[1]; am.c_DV = (ins_real)ph[2]; am.c_LV = (ins_real)ph[3];
        am.c_dT = (ins_real)ph[4]; am.c_dV = (ins_real)ph[5]; am.alpha0 = (ins_real)ph[6]; am.cT = (ins_real)ph[7];
        am.mass = (ins_real)ph[8];
        if (env->m->has_fmodel) {           // the estimation fit, when the file has it
            am.use_feat = 1;
            for (int i = 0; i < INS_NF; i++) { am.cx[i] = (ins_real)env->m->fmodel[i]; am.cz[i] = (ins_real)env->m->fmodel[INS_NF + i]; }
            am.cT = (ins_real)env->m->fmodel[2 * INS_NF];
        }
#ifdef TS_JOINT
        am.fuse_y = 1;                      // (as the firmware)
#endif
        env->est.am = am;
        env->est.aero_on = 1;
    }
    ts_ins_state(&env->est, env->x, env->xe);
}

// one control step: the sensors from the step's true motion, the filter
static void ts_ins_advance(Tailsitter *env) {
    ins_real g[3], a[3], gp[3], gv[3];
    const ins_real dt = (ins_real)env->m->ctrl_dt;
    const int fix = ts_sens_step(&env->sens, env->xprev, env->x, dt, g, a, gp, gv);
    ts_ins_predict(&env->est, g, a, dt);
    if (fix) ts_ins_gps(&env->est, gp, gv);
    if (env->est.n_acc >= 5) {              // the force model every 20 ms on the accelerometer's mean
        const ins_real rpm[2] = {(ins_real)env->x[15], (ins_real)env->x[16]};
        const ins_real d[2] = {(ins_real)env->x[13], (ins_real)env->x[14]};
        ts_ins_aero(&env->est, rpm, d);
    }
    ts_ins_state(&env->est, env->x, env->xe);
}

static inline void ts_set_course(Tailsitter *env, int c) {
    const TSModel *m = env->m;
    const int o = m->course_off[c];
    env->course = c;
    env->nref = m->course_n[c];
    env->rpva = m->ref_pva + 9 * (size_t)o;
    env->rR = m->ref_R + 9 * (size_t)o;
    env->rX = m->ref_X + TS_NX * (size_t)o;
    env->ru = m->ref_u + 4 * (size_t)o;
    env->sx = m->course_sx + TS_NX * (size_t)c;
}

static void ts_reset(Tailsitter *env) {
    const TSModel *m = env->m;
    {
        const int nc = m->n_courses;
        int c = 0;
        if (env->course_mode == 1 && nc > 1) c = 1 + (int)(ts_rand(env) % (uint32_t)(nc - 1));
        else if (env->course_mode == 2) c = (int)(ts_rand(env) % (uint32_t)nc);
        ts_set_course(env, c);
    }
    real ramp = env->dr_ramp_steps > 0 ? env->env_steps / env->dr_ramp_steps : 1.0;
    if (ramp > 1.0) ramp = 1.0;
    env->dr = env->dr_scale * (env->dr_start + (1.0 - env->dr_start) * ramp);
    env->ground_ep = env->ground_max > env->ground ? ts_unif(env, env->ground, env->ground_max) : env->ground;
    ts_sample(env);
    env->tick = 0;
    env->hover_ep = 0;
    if (ts_unif(env, 0, 1) < env->p_start_zero) {
        // the benchmark's start: the trim turned to the lap's heading, at the reference
        env->k0 = 0;
        memcpy(env->x, env->sx, sizeof(real) * TS_NX);
        const real *r = env->rpva;
        for (int i = 0; i < 3; i++) { env->x[i] = r[i]; env->x[3 + i] = r[3 + i]; }
        if (ts_unif(env, 0, 1) < env->p_hover) {
            // the pilot's hover where the switch is flipped: near the start, any heading, drifting
            env->hover_ep = 1;
            const real rr = env->hover_r * sqrt(ts_unif(env, 0, 1)), a = ts_unif(env, 0, 2 * TS_PI);
            env->x[0] += rr * cos(a);
            env->x[2] += rr * sin(a);
            env->x[1] += ts_unif(env, -2.0, 2.0);
            env->x[3] += ts_unif(env, -1.0, 1.0);
            env->x[4] += ts_unif(env, -0.5, 0.5);
            env->x[5] += ts_unif(env, -1.0, 1.0);
            const real psi = ts_unif(env, -TS_PI, TS_PI);
            const real qy[4] = {cos(psi / 2), 0.0, sin(psi / 2), 0.0};
            real q[4];
            ts_qmul(qy, env->x + 6, q);                     // about world up
            real ax[3] = {ts_normal(env), ts_normal(env), ts_normal(env)};
            const real an = sqrt(ts_dot(ax, ax)) + 1e-9, ang = ts_unif(env, 0, 0.17);
            const real dq[4] = {cos(ang / 2), sin(ang / 2) * ax[0] / an, sin(ang / 2) * ax[1] / an, sin(ang / 2) * ax[2] / an};
            ts_qmul(q, dq, env->x + 6);                     // a tilt up to 10 deg, body
            for (int i = 0; i < 3; i++) env->x[10 + i] += ts_unif(env, -0.3, 0.3);
        }
    } else {
        env->k0 = (int)(ts_rand(env) % (uint32_t)env->nref);
        memcpy(env->x, env->rX + TS_NX * env->k0, sizeof(real) * TS_NX);
        const real *r = env->rpva + 9 * env->k0;
        for (int i = 0; i < 3; i++) {
            env->x[i] = r[i] + ts_unif(env, -0.3, 0.3);
            env->x[3 + i] += ts_unif(env, -0.3, 0.3);
            env->x[10 + i] += ts_unif(env, -0.3, 0.3);
        }
        // a random small rotation (up to ~6 deg)
        real ax[3] = {ts_normal(env), ts_normal(env), ts_normal(env)};
        real an = sqrt(ts_dot(ax, ax)) + 1e-9, ang = ts_unif(env, 0, 0.1);
        real dq[4] = {cos(ang / 2), sin(ang / 2) * ax[0] / an, sin(ang / 2) * ax[1] / an, sin(ang / 2) * ax[2] / an};
        real q[4];
        ts_qmul(env->x + 6, dq, q);
        memcpy(env->x + 6, q, sizeof(q));
    }
    for (int i = 0; i < TS_DELAY_MAX; i++) { env->pwm_buf[i][0] = env->x[17]; env->pwm_buf[i][1] = env->x[18]; }
    env->buf_head = 0;
    for (int i = 0; i < TS_DELAY_MAX; i++) { env->el_buf[i][0] = env->x[13]; env->el_buf[i][1] = env->x[14]; }
    env->el_head = 0;
    // the previous action: the trim's (a = 0)
    for (int i = 0; i < TS_ATN; i++) env->prev_action[i] = 0.0f;
    env->eint[0] = env->eint[1] = env->eint[2] = 0.0;
    env->sum_e2 = 0; env->max_e = 0; env->ret = 0;
    memcpy(env->xe, env->x, sizeof(env->xe));
    if (env->ins) ts_ins_start(env);
    ts_compute_obs(env);
}

// --- observation ------------------------------------------------------------------

static void ts_compute_obs(Tailsitter *env) {
    const TSModel *m = env->m;
    const real *x = env->ins ? env->xe : env->x;      // ins: the estimate (its own noise, none added)
    float *o = env->observations;
    const real *r = ts_ref(env, 0);
    real R[3][3];
    ts_qrot(x + 6, R);
    if (env->noise[1] > 0 && !env->ins) {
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
    const real nz = env->ins ? 0.0 : 1.0;
    for (int i = 0; i < 3; i++) {
        p[i] = x[i] + nz * env->noise[2] * ts_normal(env);
        v[i] = x[3 + i] + nz * env->noise[3] * ts_normal(env);
        om[i] = x[10 + i] + nz * env->noise[0] * ts_normal(env);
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
        const real *ra = ts_ref(env, ahead[a]);
        for (int i = 0; i < 3; i++) w[i] = ts_clip((ra[i] - p[i]) / 5.0, -3, 3);
        TS_BODY(w, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    }
    // gravity's direction (world up) in the body, and the world-frame
    // attitude (heading matters: the lap is fixed in the world)
    for (int a = 0; a < 3; a++) o[j++] = (float)R[1][a];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) if (a != 1) o[j++] = (float)R[a][b];
    const real *Rr = env->rR + 9 * ts_ref_idx(env, 0);
    for (int c = 0; c < 3; c += 2) {      // the reference nose and belly, in the body
        real rc[3] = {Rr[c], Rr[3 + c], Rr[6 + c]};
        TS_BODY(rc, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    }
#undef TS_BODY
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(om[i] / 5.0, -5, 5);
    for (int s = 0; s < 2; s++)
        o[j++] = (float)((x[15 + s] + env->noise[4] * ts_normal(env) - m->trim_x[15 + s]) / 1e4);
    for (int i = 0; i < TS_ATN; i++) o[j++] = env->prev_action[i];
    const real *uf = env->ru + 4 * ts_ref_idx(env, 0);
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
#ifdef TS_WIND_OBS
    // the oracle: the wind now and ahead, body frame, /5 m/s
    static const int wahead[4] = {0, 62, 125, 250};
    for (int a = 0; a < 4; a++) {
        const real *gk = env->gust_buf[(env->gust_head + wahead[a]) % TS_GUST_AHEAD];
        real ww[3];
        ts_wind_world(env, gk, x[1], ww);         // (Dryden: at the current height)
        if (!env->oracle) ww[0] = ww[1] = ww[2] = 0.0;
        if (env->ins && env->wind_est)      // the filter's wind, held for the look-ahead slots
            for (int i = 0; i < 3; i++) ww[i] = env->est.wind[i];
        for (int i = 0; i < 3; i++) bi[i] = R[0][i] * ww[0] + R[1][i] * ww[1] + R[2][i] * ww[2];
        for (int i = 0; i < 3; i++) o[j++] = (float)(bi[i] / 5.0);
    }
#endif
}

// --- step ---------------------------------------------------------------------------

// action -> plant input: about the planner's feedforward at this reference sample
static inline void ts_command(const Tailsitter *env, const float a[TS_ATN], real u[4]) {
    const TSModel *m = env->m;
    const real *uf = env->ru + 4 * ts_ref_idx(env, 0);
    for (int s = 0; s < 2; s++) u[s] = ts_clip(uf[s] + a[s] * env->act_el, -m->emax, m->emax);
    for (int s = 2; s < 4; s++) u[s] = ts_clip(uf[s] + a[s] * env->act_pwm, TS_PWM_MIN, 1.0);
}

// the gust: an OU process sampled once per control period, kept
// TS_GUST_AHEAD steps ahead (the oracle observation reads the future)
static void ts_gust_advance(Tailsitter *env) {
    real cdt = env->m->ctrl_dt;
    int last = (env->gust_head + TS_GUST_AHEAD - 1) % TS_GUST_AHEAD, h = env->gust_head;
    if (env->wind_model == 1) {
        ts_dryden_next(env, env->gust_buf[last], env->gust_buf[h]);
    } else {
        real ag = exp(-cdt / env->gust_tau), sg = env->gust_std * sqrt(1 - ag * ag);
        for (int i = 0; i < 3; i++) env->gust_buf[h][i] = ag * env->gust_buf[last][i] + sg * ts_normal(env);
    }
    env->gust_head = (h + 1) % TS_GUST_AHEAD;
    for (int i = 0; i < 3; i++) env->gust[i] = env->gust_buf[env->gust_head][i];
    ts_wind_world(env, env->gust, env->x[1], env->plant.wind);
}

// a substep's plant input: the elevons as commanded, the PWM the ESC sees (the
// ring of length nd: the one sent nd substeps ago)
static void ts_substep_input(Tailsitter *env, const real u[4], real now[4]) {
    int h = env->buf_head;
    now[0] = u[0]; now[1] = u[1]; now[2] = env->pwm_buf[h][0]; now[3] = env->pwm_buf[h][1];
    env->pwm_buf[h][0] = u[2];
    env->pwm_buf[h][1] = u[3];
    env->buf_head = (h + 1) % env->nd;
    if (env->nde > 0) {
        const int j = env->el_head;
        now[0] = env->el_buf[j][0]; now[1] = env->el_buf[j][1];
        env->el_buf[j][0] = u[0]; env->el_buf[j][1] = u[1];
        env->el_head = (j + 1) % env->nde;
    }
}

static void ts_physics(Tailsitter *env, const real u[4]) {
    real dt = env->m->ctrl_dt / env->substeps;
    ts_gust_advance(env);
    for (int s = 0; s < env->substeps; s++) {
        real now[4];
        ts_substep_input(env, u, now);
        ts_step(&env->plant, env->x, now, dt);
    }
}

static void ts_end_episode(Tailsitter *env, int crashed) {
    Log *l = &env->log;
    real rms = sqrt(env->sum_e2 / (env->tick > 0 ? env->tick : 1));
#ifndef TS_GATE
    l->episode_return += env->ret;           // (TS_GATE: the gate kernel logs its own return and score)
#endif
    l->episode_length += env->tick;
    l->crash += crashed;
    l->survived += !crashed;
    l->rms_err += rms;
    if (!crashed) l->rms_err_survived += rms;
    l->max_err += env->max_e;
    // the sweep's objective: surviving first, tracking as the tiebreak
#ifndef TS_GATE
    l->score += (crashed ? 0.0f : 1.0f) - 0.2f * (float)fmin(rms, 2.0);
    l->perf += (crashed ? 0.0f : 1.0f) - 0.2f * (float)fmin(rms, 2.0);
#endif
    l->dr += env->dr;
    l->n += 1.0f;
}

void c_reset(Tailsitter *env) { ts_reset(env); }

// c_step in two halves around the physics (the GPU runs the physics with a warp)
static void ts_step_begin(Tailsitter *env, float a[TS_ATN], float *da2, float *a2, real u[4]) {
    *da2 = 0.0f; *a2 = 0.0f;
    for (int i = 0; i < TS_ATN; i++) {
        float ai = env->actions[i];
        if (!(ai == ai)) ai = 0.0f;
        a[i] = ai < -1.0f ? -1.0f : (ai > 1.0f ? 1.0f : ai);
        float d = a[i] - env->prev_action[i];
        *da2 += d * d;
        *a2 += a[i] * a[i];
    }
    ts_command(env, a, u);
    memcpy(env->xprev, env->x, sizeof(env->xprev));
}

static void ts_step_end(Tailsitter *env, const float a[TS_ATN], float da2, float a2) {
    const TSModel *m = env->m;
    if (env->ins) ts_ins_advance(env);
    env->tick++;
    env->env_steps += 1.0;
    for (int i = 0; i < TS_ATN; i++) env->prev_action[i] = a[i];
    if (env->ref_sync) ts_ref_sync(env);

    const real *x = env->x, *r = ts_ref(env, 0);
    real ep[3] = {x[0] - r[0], x[1] - r[1], x[2] - r[2]};
    real ev[3] = {x[3] - r[3], x[4] - r[4], x[5] - r[5]};
    // attitude: the angle between the nose and the flatness nose, and the belly and its
    real Rb[3][3];
    ts_qrot(x + 6, Rb);
    const real *Rr = env->rR + 9 * ts_ref_idx(env, 0);
    real cn = Rb[0][0] * Rr[0] + Rb[1][0] * Rr[3] + Rb[2][0] * Rr[6];
    real cz = Rb[0][2] * Rr[2] + Rb[1][2] * Rr[5] + Rb[2][2] * Rr[8];
    real att = 0.5 * (acos(ts_clip(cn, -1, 1)) + acos(ts_clip(cz, -1, 1)));
    real e = sqrt(ts_dot(ep, ep)), evn = sqrt(ts_dot(ev, ev));
    real om2 = x[10] * x[10] + x[11] * x[11] + x[12] * x[12];
    int finite = 1;
    for (int i = 0; i < TS_NX; i++) if (!isfinite(x[i])) finite = 0;
    int crashed = !finite || e > env->max_pos_err || om2 > 30.0 * 30.0
                || (env->ground > 0.0f && x[1] < -env->ground_ep);
    int timeout = env->tick >= env->max_steps;

    real rew = env->reward_scale * (env->w_alive + env->w_pos * exp(-e / env->pos_scale) + env->w_vel * exp(-evn) + env->w_att * exp(-att / 0.3)
                                    - env->w_rate * om2 - env->w_da * da2 - env->w_act * a2);
    if (crashed) rew = -env->crash_penalty;
    rew = ts_clip(rew, -1.0, 1.0);
    env->rewards[0] = (float)rew;
    env->terminals[0] = 0.0f;
    if (finite) {
        env->sum_e2 += e * e;
        if (e > env->max_e) env->max_e = e;
    }
    env->ret += rew;
    if (crashed || timeout) {
        env->terminals[0] = 1.0f;
        ts_end_episode(env, crashed);
        ts_reset(env);
        return;
    }
    ts_compute_obs(env);
}

void c_step(Tailsitter *env) {
    float a[TS_ATN], da2, a2;
    real u[4];
    ts_step_begin(env, a, &da2, &a2, u);
    ts_physics(env, u);
    ts_step_end(env, a, da2, a2);
}

void c_render(Tailsitter *env) { (void)env; }
void c_close(Tailsitter *env) { (void)env; }

static void ts_init(Tailsitter *env) {
    if (g_ts_model == NULL) {
        const char *path = getenv("TAILSITTER_DATA");
        g_ts_model = ts_load(path ? path : "ocean/tailsitter/tailsitter.dat");
    }
    env->m = g_ts_model;
    // decorrelate the per-env seeds (vecenv numbers them 0, 1, 2, ...)
    uint32_t s = env->rng * 2654435761u + 0x9E3779B9u;
    env->rng = s ? s : 1u;
    for (int i = 0; i < 8; i++) ts_rand(env);
    env->env_steps = 0;
    ts_perturb_nominal(env->m, &env->d);
    ts_plant_init(&env->plant, env->m, &env->d);
}
