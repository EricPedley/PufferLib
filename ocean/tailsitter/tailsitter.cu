// Tailsitter on the CUDA env backend: one GPU thread per airframe, the env
// core generated from the CPU sources by gen_gpu.py (tailsitter_gpu.cuh: the
// same plant, task and randomization in float).  Build: ./ts_build.sh tailsitter --cu --float
#define PUF_BACKEND PUF_GPU

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
#include "pufferenv.h"
#include "tailsitter_gpu.cuh"
#ifdef TS_AERO_V1
#include "aero_warp.cuh"
#else
#include "aero_warp2.cuh"
#endif
// -DTS_AERO_MLP (the gate and joint tasks): the lattice's fitted network, one thread per airframe
#ifdef TS_AERO_MLP
#include "aero_mlp.h"
#define TS_SYNCWARP()
#else
#define TS_SYNCWARP() __syncwarp()
#endif

#ifdef TS_GATE
// Gate racing, no reference (-DTS_GATE -DTS_WIND_OBS): the waypoint student's observation
// (ts_wp.h wp_obs_wind: the next 3 gates, the INS estimate, its wind) and action space (elevons
// and PWM about the hover trim), each action held GATE_HOLD control steps (125 Hz); a drone-race
// reward -- progress toward the next gate (w_pos per m), a gate term by how central the crossing
// (w_alive x max(1 - miss / GATE_BONUS_M, -GATE_MISS_CAP): a bonus near the centre, a penalty
// for a miss), -crash_penalty on a crash, - w_rate |om|^2 - w_da |da|^2.
// The tracking env underneath (its starts, courses, wind, INS, ending a crash or 30 m+ off
// the path) is unchanged; its reward and observation are replaced.
#include "ts_wp_gpu.cuh"
#ifdef TS_JOINT
// The joint policy (-DTS_JOINT with TS_GATE TS_GATE_PROC WP_NOSPEED WP_FINE): the manual inputs (RNN ACRO,
// ts_manual.h) before the gate racer's, each task zeroing the other's; a share man_p_acro of the episodes acro
#include "ts_manual_gpu.cuh"
#define GATE_OFF MAN_OBS
// The teacher (-DTS_BC, TS_TEACHER=FILE): a frozen 2 x 96 joint policy run in the env on the student's own
// observation; 5 columns after the observation carry the loss weight (man_w_bc) and its four action means.
// The trainer adds w |mean - teacher|^2 (PUF_BC_COL in algo.cu); the student's weights on them stay zero.
#ifdef TS_BC
#define BC_COLS 5
#define TCH_H 96
#else
#define BC_COLS 0
#endif
#else
#define GATE_OFF 0
#define BC_COLS 0
#endif
#ifdef TS_GATE_MODE
// ... and the task, one-hot [race, hold] (PufferLib's multitask drone: its [hover, race]): hold once a
// hover-to-hover course's finish is crossed (b.fin), race otherwise
#define OBS_SIZE (GATE_OFF + WP_OBS_WIND + 2)
#else
#ifdef TS_PRIV
// the simulator's true state after the observation, for the critic alone (algo.cu PUF_PRIV_COL)
#define PRIV_COLS 40
static_assert(PUF_PRIV_COL == GATE_OFF + WP_OBS_WIND, "PUF_PRIV_COL: the first of the critic's columns");
#else
#define PRIV_COLS 0
#endif
#define OBS_SIZE (GATE_OFF + WP_OBS_WIND + BC_COLS + PRIV_COLS)
#endif
#define GATE_HOLD 2
#define GATE_EL 45.0f
#define GATE_PWM 0.64f
#define PUF_STEPS_PER_SEC (250 / GATE_HOLD)
#else
#define OBS_SIZE TS_OBS
#define PUF_STEPS_PER_SEC 250
#endif
#define NUM_ATNS TS_ATN
#if defined(TS_BC) && defined(PUF_BC_COL)
static_assert(OBS_SIZE == PUF_BC_COL + BC_COLS, "PUF_BC_COL: the first of the teacher's columns");
#endif
#define ACT_SIZES {1, 1, 1, 1}
#define TS_BLOCK 128
#ifndef TS_WARPS
#define TS_WARPS 8                 // airframes per block in the warp kernel
#endif

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
} g_gpu;

static void* ts_dcopy(const void* src, size_t bytes) {
    void* dst = NULL;
    assert(cudaMalloc(&dst, bytes) == cudaSuccess);
    assert(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    return dst;
}

// the model with its arrays on the device
static const TSModel* ts_model_device(const TSModel* m) {
    TSModel h = *m;
    h.invT = (float*)ts_dcopy(m->invT, sizeof(float) * m->np * m->np);
    h.GT = (float*)ts_dcopy(m->GT, sizeof(float) * m->ns * m->np);
    h.H = (real*)ts_dcopy(m->H, sizeof(real) * m->ns * m->ns);
    h.ref_pva = (real*)ts_dcopy(m->ref_pva, sizeof(real) * 9 * m->n_tot);
    h.ref_R = (real*)ts_dcopy(m->ref_R, sizeof(real) * 9 * m->n_tot);
    h.ref_X = (real*)ts_dcopy(m->ref_X, sizeof(real) * TS_NX * m->n_tot);
    h.ref_u = (real*)ts_dcopy(m->ref_u, sizeof(real) * 4 * m->n_tot);
    h.course_off = (int*)ts_dcopy(m->course_off, sizeof(int) * m->n_courses);
    h.course_n = (int*)ts_dcopy(m->course_n, sizeof(int) * m->n_courses);
    h.course_sx = (real*)ts_dcopy(m->course_sx, sizeof(real) * TS_NX * m->n_courses);
    return (const TSModel*)ts_dcopy(&h, sizeof(TSModel));
}

static void ts_configure(Env* t, Dict* kwargs) {
    t->num_agents = 1;
    t->substeps = dict_get(kwargs, "substeps");
    t->max_steps = dict_get(kwargs, "max_steps");
    t->dr_scale = dict_get(kwargs, "dr_scale");
    t->dr_start = dict_get(kwargs, "dr_start");
    t->dr_ramp_steps = dict_get(kwargs, "dr_ramp_steps");
    t->p_start_zero = dict_get(kwargs, "p_start_zero");
    t->max_pos_err = dict_get(kwargs, "max_pos_err");
    t->ground = dict_get(kwargs, "ground");
    t->ground_max = dict_get(kwargs, "ground_max");
    t->ref_sync = dict_get(kwargs, "ref_sync");
    t->w_pos = dict_get(kwargs, "w_pos");
    t->pos_scale = dict_get(kwargs, "pos_scale");
    t->w_vel = dict_get(kwargs, "w_vel");
    t->w_alive = dict_get(kwargs, "w_alive");
    t->w_rate = dict_get(kwargs, "w_rate");
    t->w_da = dict_get(kwargs, "w_da");
    t->w_act = dict_get(kwargs, "w_act");
    t->w_att = dict_get(kwargs, "w_att");
    t->act_el = dict_get(kwargs, "act_el");
    t->act_pwm = dict_get(kwargs, "act_pwm");
    t->reward_scale = dict_get(kwargs, "reward_scale");
    t->crash_penalty = dict_get(kwargs, "crash_penalty");
    t->obs_noise = dict_get(kwargs, "obs_noise");
    t->noise_cap = dict_get(kwargs, "noise_cap");
    t->wind_steady_max = dict_get(kwargs, "wind_steady_max");
    t->wind_vert_max = dict_get(kwargs, "wind_vert_max");
    t->gust_std_max = dict_get(kwargs, "gust_std_max");
    t->gust_tau_min = dict_get(kwargs, "gust_tau_min");
    t->gust_tau_max = dict_get(kwargs, "gust_tau_max");
    t->wind_pow = dict_get(kwargs, "wind_pow");
    t->wind_model = (int)dict_get(kwargs, "wind_model");
    t->ins = (int)dict_get(kwargs, "ins");
    t->course_mode = (int)dict_get(kwargs, "course_mode");
    t->ins_scale = dict_get(kwargs, "ins_scale");
    t->oracle = (int)dict_get(kwargs, "oracle");
    t->wind_est = (int)dict_get(kwargs, "wind_est");
    t->w20_max = dict_get(kwargs, "w20_max");
    t->wind_alt = dict_get(kwargs, "wind_alt");
    t->gust_vref = dict_get(kwargs, "gust_vref");
}

__global__ void ts_kreset(Env* envs, obs_t* observations, float* rewards, float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    Env* e = &envs[i];
    e->observations = observations + (size_t)i * OBS_SIZE;
    e->rewards = rewards + i;
    e->terminals = terminals + i;
    c_reset(e);
    rewards[i] = 0.0f;
    terminals[i] = 0.0f;
}

__global__ void ts_kstep(Env* envs, obs_t* observations, const float* actions,
        float* rewards, float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    Env* e = &envs[i];
    e->observations = observations + (size_t)i * OBS_SIZE;
    e->rewards = rewards + i;
    e->terminals = terminals + i;
    // the policy's sample is the pre-tanh action (as the CPU wrapper)
    float a[TS_ATN];
    for (int k = 0; k < TS_ATN; k++) {
        a[k] = tanhf(actions[(size_t)i * NUM_ATNS + k]);
    }
    e->actions = a;
    c_step(e);
}

// one warp per airframe: lane 0 runs the scalar parts (actions, gust, ESC
// delay, servos, motors, rigid body, reward, reset), all 32 lanes the aero
struct WarpStep {
#ifndef TS_AERO_MLP
    WarpAero aero;
#endif
    TSLoads L;
    real vel[3], om[3], el[2], mt[2], pwmf[2], u[4];
    float acts[TS_ATN], a[TS_ATN], da2, a2;
};

#ifndef TS_AERO_MLP
__global__ void ts_kstep_warp(Env* envs, obs_t* observations, const float* actions,
        float* rewards, float* terminals, int n) {
    __shared__ WarpStep sm[TS_WARPS];
    int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * TS_WARPS + wid;
    if (i >= n) {
        return;
    }
    Env* e = &envs[i];
    WarpStep* s = &sm[wid];
    if (lane == 0) {
        e->observations = observations + (size_t)i * OBS_SIZE;
        e->rewards = rewards + i;
        e->terminals = terminals + i;
        for (int k = 0; k < TS_ATN; k++) {
            s->acts[k] = tanhf(actions[(size_t)i * NUM_ATNS + k]);
        }
        e->actions = s->acts;
        ts_step_begin(e, s->a, &s->da2, &s->a2, s->u);
        ts_gust_advance(e);
    }
    __syncwarp();
    int nsub = e->substeps;
    real dt = e->m->ctrl_dt / nsub;
    for (int k = 0; k < nsub; k++) {
        if (lane == 0) {
            real now[4];
            ts_substep_input(e, s->u, now);
            ts_step_pre(&e->plant, e->x, now, dt, s->mt, s->pwmf);
            ts_accel_pre(&e->plant, e->x, &s->L, s->vel, s->el);
            s->om[0] = e->x[10]; s->om[1] = e->x[11]; s->om[2] = e->x[12];
        }
        __syncwarp();
        real F[3], M[3];
        ts_aero_warp(e->m, s->vel, s->om, s->el, s->L.thr, F, M, lane, &s->aero);
        if (lane == 0) {
            real a[3], wd[3];
            for (int c = 0; c < 3; c++) { s->L.F[c] = F[c]; s->L.M[c] = M[c]; }
            ts_accel_post(&e->plant, e->x, s->mt, a, wd, &s->L);
            ts_step_post(&e->plant, e->x, s->mt, s->pwmf, &s->L, a, wd, dt);
        }
        __syncwarp();
    }
    if (lane == 0) {
        ts_step_end(e, s->a, s->da2, s->a2);
    }
}
#endif

#ifdef TS_GATE
struct GateBufs {
    WPSet *cws;         // TS_GATE_PROC: each env's own course, drawn at its reset
    WPSet *ws;          // gate sets by course (device)
    int *gate;          // each env's next gate
    float *prev;        // each env's last action (the observation's)
    float *tobs;        // the tracking observation's scratch (ts_step_end writes it)
    float *ep;          // per env, this episode's: return, gates, gates within 2 m, summed miss, seconds
#ifdef TS_JOINT
    TSMan *man;
    int ins;            // the waypoints' ins (acro flies without)
    float p_acro, scale, w_du, w_dd, crash;   // [env] man_*
    float w_dz_pwm;     // the gates' action-rate cost of the motors on the raw outputs, before the tanh: there the
                        // exploration noise costs the same at any throttle (after it, hardly anything at the limits)
    float w_da_pwm;     // the gates' action-rate cost of the motors (w_da is then the elevons'); < 0: w_da for both
#ifdef TS_BC
    float *tw, *th;     // the teacher's weights (encoder, decoder means, layers) and states
    float w_bc;
#endif
#endif
    float bonus_m;      // GATE_BONUS_M's value: the miss at which a gate earns nothing
    float soft_m, soft_p;   // soft_m > 0: the gate term w_alive / (1 + (miss / soft_m)^soft_p), or with soft_p 0 max(1 - miss / soft_m, 0), instead: pays for precision at any distance and never
                        // charges for a crossing (from random weights, the penalty taught the policy to avoid gates)
    float soft_end, soft_ramp;
    float fin_v;            // the fastest start past the finish (m/s): braking into the hover
    float p_poly, p_dense;  // the training courses: the share of large polygons, and of the ellipses the dense ones
    int *fin;           // per env: a hover-to-hover course's finish crossed (later crossings earn nothing)
};
#define GATE_EP 5
#define GATE_GOOD_M 2.0f
// The gate term, paid when the airframe crosses the gate's plane, linear in the miss d (the distance
// from the gate's centre where it crosses): w_alive * max(1 - d / GATE_BONUS_M, -GATE_MISS_CAP) --
// the full bonus at the centre, 0 at GATE_BONUS_M, a penalty growing with the miss beyond, capped
// (a crossing far off, up to the 30 m off-course limit, would otherwise swamp every other term).
// (Until 2026-12-12: a bonus only, max(0, 1 - d / 2 m); 4 m before 8de34392.)
#define GATE_BONUS_M 2.0f
#define GATE_MISS_CAP 3.0f
// A hover-to-hover course's held finish, once crossed: w_alive x GATE_HOLD_RATE per second x
// max(0, 1 - distance / GATE_HOLD_M) for staying on it -- the progress term alone pays an orbit at a
// fixed radius as much as a hover (nothing), and gate_proc_v3 orbited ~8 m out at ~6 m/s.  The rate
// is about the gate bonus a racing policy earns per second (~0.4 gates/s), so settling pays as racing.
#ifndef GATE_HOLD_RATE
#define GATE_HOLD_RATE 0.5f
#endif
#define GATE_HOLD_M 3.0f
// and, with it, x GATE_HOLD_V per second x the speed (m/s) off it (0: none): settle, not drift through
#ifndef GATE_HOLD_V
#define GATE_HOLD_V 0.0f
#endif
// GATE_HOLD_SHARP (m, > 0): the hold term as the drone env's hover score instead,
// w_alive x GATE_HOLD_RATE per second / (1 + d / GATE_HOLD_SHARP + 0.5 x speed) -- dense to any distance,
// sharp at the finish, slow and close in one term
#ifndef GATE_HOLD_SHARP
#define GATE_HOLD_SHARP 0.0f
#endif
// ... + GATE_HOLD_OM x |body rate| (rad/s) in its denominator: a steady hover, as the drone's score
#ifndef GATE_HOLD_OM
#define GATE_HOLD_OM 0.0f
#endif
#define GATE_OFF_M 30.0f    // off the course: farther than this from the current leg ends the episode as a crash
                            // (the tracking env's reference cutoff is off: a policy faster than the planner
                            // outran the re-phased reference and was ended for it)

// distance from p to the leg into gate g (from the previous gate; gate 0 is the start)
__device__ static inline real gate_leg_dist(const WPSet *w, int g, const real *p) {
    const real *a = w->p[g > 0 ? g - 1 : 0], *c = w->p[g];
    real ab[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]}, ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    real t = l2 > 1e-6f ? ts_clip((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2, 0.0f, 1.0f) : 0.0f;
    real d[3] = {ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]};
    return sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}
static GateBufs g_gb;
static __device__ float g_ts_noise2;     // PUF_STD: 4 sigma^2, the exploration noise's own share of a step's dz2 (set by logstd_fill)
// (set there too, each epoch, from the environment: as fields of GateBufs they made ts_kstep_gate read out of range, not explained)
static __device__ float g_ts_wdz_mul = 1.0f;     // TS_DZ_END=k: w_dz_pwm grows to k times itself over the first 60 % (flying first, smooth motors after)
static __device__ float g_ts_cost_mul = 1.0f;    // TS_COST_FROM=k: the gates' crash cost and w_rate grow from k times themselves to the whole over the first 60 % (a beginner that pays in full learns to fly slowly)
static __device__ float g_ts_w_time;             // TS_W_TIME: what a second of a course not yet finished costs (circling a gate is not free)
static __device__ float g_ts_gate_floor;         // TS_GATE_FLOOR (<= 0): the least a crossing pays, in w_alive: below 0 a wide miss still pulls inwards
static __device__ float g_ts_man_rp = 1.0f;      // TS_MAN_RP: acro's roll and pitch weigh this many times what they did (yaw, 5 to their 1, was accurate already)
static __device__ float g_ts_man_ys = 0.5f;      // TS_MAN_YS: the yaw error (rad/s) at which its pay is down to 1/e: smaller, more precise
static __device__ float g_ts_hold = 1.0f;        // TS_HOLD: the pay of holding the finish, times this
static __device__ float g_ts_man_yw = 5.0f;      // TS_MAN_YW: the yaw's weight in the manual reward
static __device__ float g_ts_warm = 0.0f;        // TS_WARM: control steps an airframe before the gate's width starts to tighten
static __device__ float g_ts_man_yl = 0.2f;      // TS_MAN_YL: what a rad/s of yaw error costs beside it
static __device__ float g_ts_hold_om = 0.0f;     // TS_HOLD_OM: how much a rad/s of turning takes off the hold's pay
static __device__ float g_ts_hold_sharp = 0.5f;  // TS_HOLD_SHARP: ... and the distance (m) at which it is half
static __device__ float g_ts_hold_dz = 1.0f;     // TS_HOLD_DZ: the motors' action-rate cost while holding, times this
static __device__ float g_ts_w_dom;              // TS_W_DOM: the gates' vibration cost, per (rad/s)^2 of change of angular velocity in a control step (4 ms)

__device__ static inline const real *gview(const Env *e) { return e->ins ? e->xe : e->x; }

#ifdef TS_GATE_PROC
__device__ static inline const WPSet *gset(const Env *e, GateBufs b, int i) { return &b.cws[i]; }
#else
__device__ static inline const WPSet *gset(const Env *e, GateBufs b, int i) { return &b.ws[e->course]; }
#endif

#ifdef TS_GATE_PROC
// Procedural courses (no planner, no reference): drawn on the device at each reset.  The loop is
//   ellipse (half): 6-10 points on a jittered, rotated ellipse, semi-axes 15-35 x 6-15 m, +-2 m height
//   polygon (half): 3-6 corners, legs ~25-60 m, sharp turns, climbs of up to 4 m a leg (0-9 m)
// and the course, as the firmware flies a mission:
//   a plain loop (1 - GATE_P_H2H): [c0, c1, .., c(K-1), c0], the gate list wrapping onto gate 1 (laps on);
//   hover to hover (GATE_P_H2H): [home, approach, c0 .. c(K-1), c0, approach, home] -- the home 4-6 m
//   out from c0, the approach halfway -- holding its last gate (WPSet.hold): the lookahead repeats the
//   finish, and once it is crossed later crossings earn nothing (no farming the gate term there).
// Starts: GATE_P_HOVER of episodes hover near c0 (nose up, any heading, still); the rest at a random
// gate with the velocity toward the next gate (0-GATE_V_MAX m/s) and the nose along it, belly down,
// wings level, no rates -- no trim, the actuators at the hover trim.
// GATE_P_FIN of hover-to-hover episodes start finished: within 5 m (2 m in height) of the crossed
// finish, 0-8 m/s horizontally, half nose up (any heading), half nose along the velocity -- station
// keeping practice (the hold reward's), rare otherwise in 20 s episodes.  GATE_HOME_MIN/MAX: the
// home's distance out from the loop's first gate (4-6 m until 2026-12-12: too short to brake in).
#ifndef GATE_P_HOVER
#define GATE_P_HOVER 0.2f
#endif
// GATE_P_DENSE of the ellipses carry 11-18 gates on a smooth loop, 4-12 m apart, as the flown missions (the others'
// 6-10 are 11-19 m apart): without them a policy slows down on such a course, 14.3 s against 10.1 with every other gate
#ifndef GATE_P_DENSE
#define GATE_P_DENSE 0.0f
#endif
#ifndef GATE_P_H2H
#define GATE_P_H2H 0.3f
#endif
#ifndef GATE_P_FIN
#define GATE_P_FIN 0.0f
#endif
// GATE_HOLD_GROUND_MIN/MAX (> 0): a hover-to-hover course's ground drawn this far below its home,
// in place of the env's ground..ground_max (6-50 m) -- with 50 m to spare a slow sink in the hold is
// free, and the policies held by sinking wing-borne loiters (into a 10 m ground in the evaluation)
#ifndef GATE_HOLD_GROUND_MIN
#define GATE_HOLD_GROUND_MIN 0.0f
#define GATE_HOLD_GROUND_MAX 0.0f
#endif
// GATE_HOME_RAND: the home in any horizontal direction from c0 (not only out from the loop): the
// final legs then include slow turnarounds into the finish, where the SITL flights sank
#ifndef GATE_HOME_RAND
#define GATE_HOME_RAND 0
#endif
#ifndef GATE_HOME_MIN
#define GATE_HOME_MIN 4.0f
#define GATE_HOME_MAX 6.0f
#endif
// GATE_P_APPR of the hover-to-hover courses begin 2-8 m from the home, with the home as the first gate: the firmware flies to the
// start from wherever the mode is switched on.  Without them some policies stop at the start for good (ts_logs/joint/tools/approach.py)
#ifndef GATE_P_APPR
#define GATE_P_APPR 0.0f
#endif
#define GATE_V_MAX 12.0f
__device__ static void proc_course(Env *e, WPSet *w, GateBufs b) {
    real P[20][3];
    int K;
    const real sgn = ts_unif(e, 0.0f, 1.0f) < 0.5f ? 1.0f : -1.0f;
    const real th0 = ts_unif(e, 0.0f, 2.0f * TS_PI);
    if (ts_unif(e, 0.0f, 1.0f) < b.p_poly) {
        K = 3 + (int)(ts_rand(e) % 4u);
        const real leg = ts_unif(e, 25.0f, 60.0f), R = leg / (2.0f * sinf(TS_PI / K));
        real y = 0.0f;
        for (int i = 0; i < K; i++) {
            const real th = th0 + sgn * (i * 2.0f * TS_PI / K + ts_unif(e, -0.25f, 0.25f) * 2.0f * TS_PI / K);
            const real r = R * (1.0f + ts_unif(e, -0.2f, 0.2f));
            if (i > 0) y = ts_clip(y + ts_unif(e, -4.0f, 4.0f), 0.0f, 9.0f);
            P[i][0] = r * cosf(th); P[i][1] = y; P[i][2] = r * sinf(th);
        }
    } else {
        const int dense = b.p_dense > 0.0f && ts_unif(e, 0.0f, 1.0f) < b.p_dense;
        K = dense ? 11 + (int)(ts_rand(e) % 8u) : 6 + (int)(ts_rand(e) % 5u);
        const real jr = dense ? 0.04f : 0.15f, jy = dense ? 0.5f : 2.0f;
        const real a = ts_unif(e, 15.0f, 35.0f), bb = ts_unif(e, 6.0f, 15.0f), rot = ts_unif(e, 0.0f, 2.0f * TS_PI);
        const real c = cosf(rot), sr = sinf(rot);
        for (int i = 0; i < K; i++) {
            const real th = th0 + sgn * (i * 2.0f * TS_PI / K + ts_unif(e, -0.2f, 0.2f) * 2.0f * TS_PI / K);
            const real r = 1.0f + ts_unif(e, -jr, jr);
            const real px = a * r * cosf(th), pz = bb * r * sinf(th);
            P[i][0] = px * c + pz * sr; P[i][1] = ts_unif(e, -jy, jy); P[i][2] = -px * sr + pz * c;
        }
    }
    const real ox = P[0][0], oz = P[0][2];
    if (ts_unif(e, 0.0f, 1.0f) < GATE_P_H2H) {
        // hover to hover: home out from c0 (away from the loop's centroid), the approach halfway
        real cx = 0.0f, cz = 0.0f;
        for (int i = 0; i < K; i++) { cx += P[i][0] / K; cz += P[i][2] / K; }
        real ux = P[0][0] - cx, uz = P[0][2] - cz, un = sqrtf(ux * ux + uz * uz) + 1e-6f;
        if (GATE_HOME_RAND) {
            const real a = ts_unif(e, 0.0f, 2.0f * TS_PI);
            ux = cosf(a); uz = sinf(a); un = 1.0f;
        }
        const real dh = ts_unif(e, GATE_HOME_MIN, GATE_HOME_MAX);
        const real H[3] = {P[0][0] + dh * ux / un, P[0][1], P[0][2] + dh * uz / un};
        const real A[3] = {0.5f * (H[0] + P[0][0]), P[0][1], 0.5f * (H[2] + P[0][2])};
        int n = 0;
        real Q[26][3];
        if (GATE_P_APPR > 0.0f && ts_unif(e, 0.0f, 1.0f) < GATE_P_APPR) {     // from a hover elsewhere to the home first, as the firmware starts a lap
            const real a = ts_unif(e, 0.0f, 2.0f * TS_PI), ds = ts_unif(e, 2.0f, 8.0f);
            Q[0][0] = H[0] + ds * cosf(a); Q[0][1] = H[1] + ts_unif(e, -1.0f, 1.0f); Q[0][2] = H[2] + ds * sinf(a);
            n = 1;
        }
        for (int q = 0; q < 3; q++) { Q[n][q] = H[q]; Q[n + 1][q] = A[q]; }
        n += 2;
        for (int i = 0; i <= K; i++, n++) for (int q = 0; q < 3; q++) Q[n][q] = P[i < K ? i : 0][q];
        for (int q = 0; q < 3; q++) { Q[n][q] = A[q]; Q[n + 1][q] = H[q]; }
        n += 2;
        w->n = n;
        w->hold = 1;
        for (int i = 0; i < n; i++) {
            w->p[i][0] = Q[i][0] - H[0]; w->p[i][1] = Q[i][1]; w->p[i][2] = Q[i][2] - H[2];
            w->t[i] = 0.0f; w->v[i] = 0.0f;
        }
    } else {
        w->n = K + 1;
        w->hold = 0;
        for (int i = 0; i <= K; i++) {
            const int k = i < K ? i : 0;
            w->p[i][0] = P[k][0] - ox; w->p[i][1] = P[k][1]; w->p[i][2] = P[k][2] - oz;
            w->t[i] = 0.0f; w->v[i] = 0.0f;
        }
    }
    const int n = w->n;
    for (int i = 0; i < n; i++) {                     // wp_load_prefix's normals
        const int ip = i == 0 ? n - 2 : i - 1, in = i == n - 1 ? 1 : i + 1;
        real v[3];
        for (int q = 0; q < 3; q++) v[q] = w->p[in][q] - w->p[ip][q];
        real nv = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (nv < 1e-6f) {
            for (int q = 0; q < 3; q++) v[q] = w->p[i][q] - w->p[ip][q];
            nv = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 1e-12f;
        }
        for (int q = 0; q < 3; q++) w->nrm[i][q] = v[q] / nv;
    }
}

// the quaternion (w, x, y, z) of R (world <- body), ts_qrot's inverse
__device__ static void proc_quat(const real R[3][3], real *q) {
    const real tr = R[0][0] + R[1][1] + R[2][2];
    if (tr > 0.0f) {
        const real s = sqrtf(tr + 1.0f) * 2.0f;
        q[0] = 0.25f * s; q[1] = (R[2][1] - R[1][2]) / s; q[2] = (R[0][2] - R[2][0]) / s; q[3] = (R[1][0] - R[0][1]) / s;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const real s = sqrtf(1.0f + R[0][0] - R[1][1] - R[2][2]) * 2.0f;
        q[0] = (R[2][1] - R[1][2]) / s; q[1] = 0.25f * s; q[2] = (R[0][1] + R[1][0]) / s; q[3] = (R[0][2] + R[2][0]) / s;
    } else if (R[1][1] > R[2][2]) {
        const real s = sqrtf(1.0f + R[1][1] - R[0][0] - R[2][2]) * 2.0f;
        q[0] = (R[0][2] - R[2][0]) / s; q[1] = (R[0][1] + R[1][0]) / s; q[2] = 0.25f * s; q[3] = (R[1][2] + R[2][1]) / s;
    } else {
        const real s = sqrtf(1.0f + R[2][2] - R[0][0] - R[1][1]) * 2.0f;
        q[0] = (R[1][0] - R[0][1]) / s; q[1] = (R[0][2] + R[2][0]) / s; q[2] = (R[1][2] + R[2][1]) / s; q[3] = 0.25f * s;
    }
}

// after ts_reset (its trim start): this env's course and start; returns the next gate
__device__ static int proc_reset(Env *e, GateBufs b, int i) {
    WPSet *w = &b.cws[i];
    proc_course(e, w, b);
#ifdef GATE_GROUND_LOW
    // the ground ground..ground_max below the course's lowest gate, not below its start
    {
        real lo = 0.0f;
        for (int k = 0; k < w->n; k++) lo = fminf(lo, w->p[k][1]);
        e->ground_ep -= lo;
    }
#endif
    if (w->hold && GATE_HOLD_GROUND_MIN > 0.0f)
        e->ground_ep = ts_unif(e, GATE_HOLD_GROUND_MIN, GATE_HOLD_GROUND_MAX) - w->p[w->n - 1][1];
    real *x = e->x;
    real pos[3], nose[3], belly[3], v = 0.0f;
    int next;
    if (w->hold && ts_unif(e, 0.0f, 1.0f) < GATE_P_FIN) {
        next = w->n - 1;
        b.fin[i] = 1;
        const real *F = w->p[next];
        pos[0] = F[0] + ts_unif(e, -5.0f, 5.0f); pos[1] = F[1] + ts_unif(e, -2.0f, 2.0f); pos[2] = F[2] + ts_unif(e, -5.0f, 5.0f);
        const real psi = ts_unif(e, 0.0f, 2.0f * TS_PI);
        v = ts_unif(e, 0.0f, b.fin_v);
        if (ts_unif(e, 0.0f, 1.0f) < 0.5f) {         // nose up, belly any heading; the velocity along it
            nose[0] = 0.0f; nose[1] = 1.0f; nose[2] = 0.0f;
            belly[0] = cosf(psi); belly[1] = 0.0f; belly[2] = sinf(psi);
            v = 0.0f;
        } else {                                      // wing-borne, level, toward psi
            nose[0] = cosf(psi); nose[1] = 0.0f; nose[2] = sinf(psi);
            belly[0] = 0.0f; belly[1] = -1.0f; belly[2] = 0.0f;
        }
    } else if (ts_unif(e, 0.0f, 1.0f) < GATE_P_HOVER) {
        next = 1;
        const real psi = ts_unif(e, 0.0f, 2.0f * TS_PI);
        pos[0] = w->p[0][0] + ts_unif(e, -3.0f, 3.0f); pos[1] = w->p[0][1] + ts_unif(e, -1.0f, 1.0f);
        pos[2] = w->p[0][2] + ts_unif(e, -3.0f, 3.0f);
        nose[0] = 0.0f; nose[1] = 1.0f; nose[2] = 0.0f;
        belly[0] = cosf(psi); belly[1] = 0.0f; belly[2] = sinf(psi);
    } else {
        const int g = (int)(ts_rand(e) % (uint32_t)(w->n - 1));
        next = g + 1;
        for (int q = 0; q < 3; q++) pos[q] = w->p[g][q] + ts_unif(e, -1.0f, 1.0f);
        real d[3] = {w->p[next][0] - pos[0], w->p[next][1] - pos[1], w->p[next][2] - pos[2]};
        const real dn = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-6f;
        for (int q = 0; q < 3; q++) nose[q] = d[q] / dn;
        v = ts_unif(e, 0.0f, GATE_V_MAX);
        // belly: down, square to the nose
        const real dd = -nose[1];
        real bz[3] = {0.0f - dd * nose[0], -1.0f - dd * nose[1], 0.0f - dd * nose[2]};
        real bn = sqrtf(bz[0] * bz[0] + bz[1] * bz[1] + bz[2] * bz[2]);
        if (bn < 1e-3f) { bz[0] = 1.0f; bz[1] = 0.0f; bz[2] = 0.0f; bn = 1.0f; }
        for (int q = 0; q < 3; q++) belly[q] = bz[q] / bn;
    }
#ifdef GATE_GROUND_LOW
    pos[1] = fmaxf(pos[1], 0.75f - e->ground_ep);        // no start under the ground
#endif
    // body: x nose, y right wing, z belly (plant.h); y = z x x
    const real wing[3] = {belly[1] * nose[2] - belly[2] * nose[1], belly[2] * nose[0] - belly[0] * nose[2],
                          belly[0] * nose[1] - belly[1] * nose[0]};
    real R[3][3];
    for (int q = 0; q < 3; q++) { R[q][0] = nose[q]; R[q][1] = wing[q]; R[q][2] = belly[q]; }
    for (int q = 0; q < 3; q++) { x[q] = pos[q]; x[3 + q] = v * nose[q]; x[10 + q] = 0.0f; }
    proc_quat(R, x + 6);
    for (int k = 0; k < TS_DELAY_MAX; k++) { e->pwm_buf[k][0] = x[17]; e->pwm_buf[k][1] = x[18]; }
    memcpy(e->xe, e->x, sizeof(e->xe));
    if (e->ins) ts_ins_start(e);
    return next;
}
#endif

__device__ static void gate_start(Env *e, GateBufs b, int i) {
    b.fin[i] = 0;                   // (proc_reset sets it for a start past the finish)
#ifdef TS_JOINT
    TSMan *mm = &b.man[i];
    for (int k = 0; k < 4; k++) { mm->a1[k] = mm->a2[k] = 0.0f; b.prev[4 * i + k] = 0.0f; }
    mm->z1[0] = mm->z1[1] = 0.0f;
    for (int k = 0; k < GATE_EP; k++) b.ep[GATE_EP * i + k] = 0.0f;
    // a fixed share of the airframes, not of the episodes: a beginner's gate episodes end in about a second and acro's
    // last 20, so drawing the task at each reset gave the gates a tenth of the data
    mm->acro = (float)((i * 37) % 100) + 0.5f < 100.0f * b.p_acro;
    e->ins = mm->acro ? 0 : b.ins;
    if (mm->acro) {
        e->ground_ep = 1e9f;        // no ground: tracking the sticks, wherever they lead
        b.gate[i] = 1;
        b.cws[i].hold = 0;
        man_start(e, mm);
        return;
    }
#endif
#ifdef TS_GATE_PROC
    b.gate[i] = proc_reset(e, b, i);
#else
    b.gate[i] = wp_gate_at(&b.ws[e->course], (e->k0 + e->tick) * e->m->ctrl_dt, gview(e));
#endif
    for (int k = 0; k < 4; k++) b.prev[4 * i + k] = 0.0f;
    for (int k = 0; k < GATE_EP; k++) b.ep[GATE_EP * i + k] = 0.0f;
}

#ifdef TS_PRIV
__device__ static void gate_priv(const Env *e, GateBufs b, int i, obs_t *o) {
    const real *x = e->x; const TSPlant *p = &e->plant; const TSMan *mm = &b.man[i];
    real R[3][3]; ts_qrot(x + 6, R);
    int j = 0;
    #define PV(v) do { const float q_ = (float)(v); o[j++] = q_ > 5.0f ? 5.0f : (q_ > -5.0f ? q_ : -5.0f); } while (0)
    #define PB(a, k) for (int c = 0; c < 3; c++) PV((R[0][c] * (a)[0] + R[1][c] * (a)[1] + R[2][c] * (a)[2]) * (k))      // a world vector in the body
    const real z[3] = {0.0f, 0.0f, 0.0f}, dp[3] = {x[0] - e->xe[0], x[1] - e->xe[1], x[2] - e->xe[2]}, dv[3] = {x[3] - e->xe[3], x[4] - e->xe[4], x[5] - e->xe[5]};
    PV(1.0f);
    PV((float)(e->max_steps - e->tick) / e->max_steps * 2.0f - 1.0f);                  // the time left
    PV(mm->acro ? 0.0f : (float)b.fin[i]);
    PV(mm->acro ? 1.0f : tanhf((float)(x[1] + e->ground_ep) / 5.0f));                 // the height above the ground
    PB(mm->acro ? z : dp, 0.5f); PB(mm->acro ? z : dv, 2.0f); PB(p->wind, 0.2f); PB(x + 3, 0.1f);
    for (int c = 0; c < 3; c++) PV(x[10 + c] * 0.2f);
    for (int c = 0; c < 3; c++) PV(R[1][c]);
    PV(mm->acro ? mm->seg - mm->t : 0.0f);
    PV(logf((float)(p->thrust_scale / e->m->thrust_scale)) * 3.0f); PV((p->mass / e->m->mass - 1.0f) * 10.0f);
    PV(logf((float)(p->servo_tau / e->m->servo_tau))); PV(e->nde / 5.0f); PV(e->nd / 3.0f);
    PV((p->k_roll - 1.0f) * 2.0f); PV((p->k_pitch - 1.0f) * 3.0f); PV((p->k_elev - 1.0f) * 10.0f);
    PV(p->n_da / 2.5e-6f); PV(p->l_p / 9e-5f); PV(p->m_q / 3e-5f); PV(p->m_al / 1.2e-5f);
    PV(p->side_k - 1.0f); PV(p->cn_beta / 1.2e-5f); PV(p->cl_beta / 1.5e-4f);
    PV(p->rec_q * 20.0f); PV(p->rec_r * 60.0f);      // (TS_DR_RECOIL; 0 without)
    #undef PV
    #undef PB
    while (j < PRIV_COLS) o[j++] = 0.0f;
}
#endif

__device__ static void gate_obs(const Env *e, GateBufs b, int i, obs_t *o) {
    const real rt[2] = {e->m->trim_x[15], e->m->trim_x[16]};
    const real wnd[3] = {e->est.wind[0], e->est.wind[1], e->est.wind[2]};
#ifdef TS_PRIV
    gate_priv(e, b, i, o + GATE_OFF + WP_OBS_WIND + BC_COLS);
#endif
#ifdef TS_JOINT
    man_obs(&b.man[i], e->x, rt, b.prev + 4 * i, o);
    o += GATE_OFF;
    if (b.man[i].acro) { for (int k = 0; k < WP_OBS_WIND; k++) o[k] = 0.0f; return; }
#endif
    wp_obs_wind(gset(e, b, i), b.gate[i], gview(e), rt, b.prev + 4 * i, wnd, o);
#ifdef TS_GATE_MODE
    o[WP_OBS_WIND] = b.fin[i] ? 0.0f : 1.0f;
    o[WP_OBS_WIND + 1] = b.fin[i] ? 1.0f : 0.0f;
#endif
}

__global__ void ts_kgate_reset(Env *envs, obs_t *observations, float *rewards, float *terminals, int n, GateBufs b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Env *e = &envs[i];
    e->observations = b.tobs + (size_t)i * TS_OBS;
    e->rewards = rewards + i;
    e->terminals = terminals + i;
    e->max_pos_err = 1e9f;          // the gate task's own off-course check (GATE_OFF_M) instead
    c_reset(e);
    gate_start(e, b, i);
    gate_obs(e, b, i, observations + (size_t)i * OBS_SIZE);
    rewards[i] = 0.0f;
    terminals[i] = 0.0f;
}

struct GateShared { float rew; int done; real pe0[3], pt0[3], d0, om2; int g; float dm2, dpwm; };

__global__ void ts_kstep_gate(Env *envs, obs_t *observations, const float *actions,
        float *rewards, float *terminals, int n, GateBufs b) {
#ifdef TS_AERO_MLP
    WarpStep sm[1];
    GateShared gs[1];
    const int wid = 0, lane = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
#else
    __shared__ WarpStep sm[TS_WARPS];
    __shared__ GateShared gs[TS_WARPS];
    int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * TS_WARPS + wid;
#endif
    if (i >= n) return;
    Env *e = &envs[i];
    WarpStep *s = &sm[wid];
    GateShared *q = &gs[wid];
    if (lane == 0) {
        e->observations = b.tobs + (size_t)i * TS_OBS;
        e->rewards = rewards + i;
        e->terminals = terminals + i;
        for (int k = 0; k < TS_ATN; k++) s->acts[k] = tanhf(actions[(size_t)i * NUM_ATNS + k]);
        q->rew = 0.0f;
        q->done = 0;
#ifdef TS_JOINT
        {
            TSMan *mm = &b.man[i];
            float du = 0.0f, dd = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int k = 0; k < TS_ATN; k++) {
                if (mm->acro) {                              // (the firmware clips acro's means, tanh for the gates)
                    const float v = actions[(size_t)i * NUM_ATNS + k];
                    s->acts[k] = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : (v == v ? v : 0.0f));
                }
                const float d1 = s->acts[k] - mm->a1[k], d2 = s->acts[k] - 2.0f * mm->a1[k] + mm->a2[k];
                du += d1 * d1; dd += d2 * d2;
                if (k < 2) { s1 += 0.5f * fabsf(d1); s2 += 0.5f * fabsf(d2); }
                mm->a2[k] = mm->a1[k]; mm->a1[k] = s->acts[k];
            }
            // (acro in its own scale; the gates' w_da is in the reward below, the second difference here for both)
            q->rew -= mm->acro ? b.scale * (b.w_du * du + b.w_dd * dd) : e->w_da * b.w_dd * dd;
            if (!mm->acro) {
                float dz2 = 0.0f;
                for (int k = 0; k < 2; k++) {
                    float z = actions[(size_t)i * NUM_ATNS + 2 + k];
                    z = z == z ? (z < -5.0f ? -5.0f : (z > 5.0f ? 5.0f : z)) : 0.0f;
                    dz2 += (z - mm->z1[k]) * (z - mm->z1[k]);
                    mm->z1[k] = z;
                }
                if (gset(e, b, i)->hold && b.fin[i]) e->log.h_dz2 += dz2;
#ifdef PUF_FIXED_LOGSTD2
                // the noise's own share, 4 sigma^2 a step, off: a constant cost would pay for ending the episode
                dz2 -= 4.0f * expf(2.0f * PUF_FIXED_LOGSTD2);
#else
                dz2 -= g_ts_noise2;          // (0 without PUF_STD)
#endif
                const float wdz = b.w_dz_pwm * g_ts_wdz_mul * (gset(e, b, i)->hold && b.fin[i] ? g_ts_hold_dz : 1.0f);
                q->rew -= wdz * dz2;
                b.ep[GATE_EP * i] -= wdz * dz2;
            }
            if (mm->acro) { e->log.a_du += 45.0f * s1; e->log.a_ddu += 45.0f * s2; e->log.a_n += 1.0f; }
        }
#endif
    }
    for (int h = 0; h < GATE_HOLD; h++) {
        if (lane == 0) {
            const TSModel *m = e->m;
            for (int c = 0; c < 2; c++) s->u[c] = ts_clip(m->trim_u[c] + s->acts[c] * GATE_EL, -m->emax, m->emax);
            for (int c = 2; c < 4; c++) s->u[c] = ts_clip(m->trim_u[c] + s->acts[c] * GATE_PWM, TS_PWM_MIN, 1.0f);
#ifdef TS_JOINT
            if (b.man[i].acro) { man_pilot(e, &b.man[i], m->ctrl_dt); man_input(m->trim_u, m->emax, s->acts, b.man[i].thr, s->u); }
#endif
            s->da2 = 0.0f; s->a2 = 0.0f;
#ifdef TS_JOINT
            q->dm2 = 0.0f; q->dpwm = 0.0f;
            for (int k = 2; k < 4; k++) {
                const float d = s->acts[k] - e->prev_action[k];
                q->dm2 += d * d;
                q->dpwm += fabsf((float)(s->u[k] - ts_clip(m->trim_u[k] + e->prev_action[k] * GATE_PWM, TS_PWM_MIN, 1.0f)));
            }
#endif
            for (int k = 0; k < 4; k++) { float d = s->acts[k] - e->prev_action[k]; s->da2 += d * d; s->a2 += s->acts[k] * s->acts[k]; }
            memcpy(e->xprev, e->x, sizeof(e->xprev));
            q->g = b.gate[i];
            const real *gp = gset(e, b, i)->p[q->g];
            for (int c = 0; c < 3; c++) { q->pe0[c] = gview(e)[c]; q->pt0[c] = e->x[c]; }
#ifdef GATE_EST         // the gates, the progress and the hold judged in the policy's own frame (the INS's): the GPS's
                        // error is not its to correct; the ground stays the true one
            const real *pv = gview(e);
#else
            const real *pv = e->x;
#endif
            real dx = pv[0] - gp[0], dy = pv[1] - gp[1], dz = pv[2] - gp[2];
            q->d0 = sqrtf(dx * dx + dy * dy + dz * dz);
            ts_gust_advance(e);
        }
        TS_SYNCWARP();
        int nsub = e->substeps;
        real dt = e->m->ctrl_dt / nsub;
        for (int k = 0; k < nsub; k++) {
            if (lane == 0) {
                real now[4];
#ifdef TS_JOINT
                if (b.man[i].acro) {
                    real uf[4] = {0.0f, 0.0f, s->u[2], s->u[3]};
                    const real kf = 1.0f - expf(-dt * 2.0f * TS_PI * MAN_OUT_LPF);
                    for (int c = 0; c < 2; c++) uf[c] = b.man[i].elf[c] += kf * (s->u[c] - b.man[i].elf[c]);
                    ts_substep_input(e, uf, now);
                } else
#endif
                ts_substep_input(e, s->u, now);
                ts_step_pre(&e->plant, e->x, now, dt, s->mt, s->pwmf);
                ts_accel_pre(&e->plant, e->x, &s->L, s->vel, s->el);
                s->om[0] = e->x[10]; s->om[1] = e->x[11]; s->om[2] = e->x[12];
            }
            TS_SYNCWARP();
            real F[3], M[3];
#ifdef TS_AERO_MLP
            ts_aero_mlp(e->m, s->vel, s->om, s->el, s->L.thr, F, M);
#else
            ts_aero_warp(e->m, s->vel, s->om, s->el, s->L.thr, F, M, lane, &s->aero);
#endif
            if (lane == 0) {
                real a[3], wd[3];
                for (int c = 0; c < 3; c++) { s->L.F[c] = F[c]; s->L.M[c] = M[c]; }
                ts_accel_post(&e->plant, e->x, s->mt, a, wd, &s->L);
                ts_step_post(&e->plant, e->x, s->mt, s->pwmf, &s->L, a, wd, dt);
            }
            TS_SYNCWARP();
        }
        if (lane == 0) {
            const WPSet *w = gset(e, b, i);
            const real *gp = w->p[q->g];
            real pt1[3] = {e->x[0], e->x[1], e->x[2]};
            real dx = pt1[0] - gp[0], dy = pt1[1] - gp[1], dz = pt1[2] - gp[2];
            real d1 = sqrtf(dx * dx + dy * dy + dz * dz);
            real om2 = e->x[10] * e->x[10] + e->x[11] * e->x[11] + e->x[12] * e->x[12];
            real dom2 = 0.0f;        // the angular velocity's change over the control step, squared: vibration
            for (int k = 10; k < 13; k++) dom2 += (e->x[k] - e->xprev[k]) * (e->x[k] - e->xprev[k]);
            const float n0 = e->log.n, c0 = e->log.crash;
#ifdef TS_JOINT
            if (b.man[i].acro) {
                TSMan *mm = &b.man[i];
                Log *l = &e->log;
                const float cdt = e->m->ctrl_dt;
                real err, yaw = fabsf(e->x[12] - mm->sp[2]);
                float r = b.scale * man_reward(mm, e->x, g_ts_man_rp, g_ts_man_yw, g_ts_man_ys, g_ts_man_yl, &err);
                man_sense(e, mm, e->xprev + 3, cdt);
                ts_step_end(e, s->acts, s->da2, s->a2);
                const int term = terminals[i] > 0.0f, crashed = term && l->n > n0 && l->crash > c0;
                l->a_secs += cdt;
                l->n += 1e-6f;
                if (crashed) { r = -b.crash; l->a_crashes += 1.0f; }
                else { l->a_err += (float)err * cdt; l->a_yaw += (float)yaw * cdt; }
                b.ep[GATE_EP * i] += r;
                if (term) { l->episode_return += b.ep[GATE_EP * i]; gate_start(e, b, i); }
                q->rew += r;
                q->done = term;
            } else {
#endif
            ts_step_end(e, s->acts, s->da2, s->a2);          // INS, ending, reset (its reward replaced)
            int term = terminals[i] > 0.0f;
            int crashed = term && e->log.n > n0 && e->log.crash > c0;
            if (!term && gate_leg_dist(w, q->g, pt1) > GATE_OFF_M) {   // off the course: a crash
                ts_end_episode(e, 1);
                ts_reset(e);
                terminals[i] = 1.0f;
                term = crashed = 1;
            }
#ifdef GATE_EST
            if (term) d1 = q->d0;
            else {
                const real *pv = gview(e);
                dx = pv[0] - gp[0]; dy = pv[1] - gp[1]; dz = pv[2] - gp[2];
                d1 = sqrtf(dx * dx + dy * dy + dz * dz);
            }
#endif
            float r = e->w_pos * (float)(q->d0 - d1) - g_ts_cost_mul * e->w_rate * (float)om2 - e->w_da * s->da2;
            if (!term) r -= g_ts_w_dom * (float)dom2;
#ifdef TS_JOINT
            if (b.w_da_pwm >= 0.0f) r -= (b.w_da_pwm - e->w_da) * q->dm2;
#endif
            float *ep = b.ep + GATE_EP * i;
            Log *l = &e->log;
            ep[4] += e->m->ctrl_dt;
            l->secs += e->m->ctrl_dt;
            l->n += 1e-6f;            // keep this env in the trainer's fold (it skips logs with n = 0); ratios only
            if (crashed) {
                r = -g_ts_cost_mul * e->crash_penalty;
                l->crashes += 1.0f;
            } else if (!term) {
                real err = 0.0f, errt = 0.0f;
                const int held = w->hold && q->g == w->n - 1 && b.fin[i];
                if (!held) r -= g_ts_w_time * e->m->ctrl_dt;
#ifdef TS_JOINT
                if (held && !b.man[i].acro) {
                    const float cdt = e->m->ctrl_dt;
                    l->h_secs += cdt;
                    l->h_dist += (float)d1 * cdt;
                    l->h_sat += 0.5f * cdt * ((s->u[2] > 0.97f) + (s->u[3] > 0.97f));
                    l->h_dpwm += 0.5f * q->dpwm;
                }
#endif
                if (held) {
                    // the finish already crossed: it stays the gate, crossing it again earns nothing;
                    // staying near it does
                    if (GATE_HOLD_SHARP > 0.0f) {
                        const float sp = sqrtf((float)(e->x[3] * e->x[3] + e->x[4] * e->x[4] + e->x[5] * e->x[5]));
                        r += g_ts_hold * e->w_alive * GATE_HOLD_RATE * e->m->ctrl_dt
                           / (1.0f + (float)d1 / g_ts_hold_sharp + 0.5f * sp + g_ts_hold_om * sqrtf((float)om2));
                    } else
                        r += e->w_alive * GATE_HOLD_RATE * e->m->ctrl_dt * fmaxf(0.0f, 1.0f - (float)d1 / GATE_HOLD_M);
                    if (GATE_HOLD_V > 0.0f) {
                        const float sp = sqrtf((float)(e->x[3] * e->x[3] + e->x[4] * e->x[4] + e->x[5] * e->x[5]));
                        r -= e->w_alive * GATE_HOLD_V * e->m->ctrl_dt * sp;
                    }
                } else if (wp_crossed(w, q->g, q->pe0, gview(e), &err)) {       // the estimate's crossing advances
                    if (w->hold && q->g == w->n - 1) b.fin[i] = 1;
#ifdef GATE_EST
                    errt = err;
#else
                    if (!wp_crossed(w, q->g, q->pt0, pt1, &errt)) errt = err;
#endif
                    // the gate's width tightens over training from soft_m to soft_end (soft_ramp control steps per airframe)
                    const float sm_ = b.soft_end > 0.0f ? b.soft_m * powf(b.soft_end / b.soft_m, fminf(1.0f, fmaxf(0.0f, (float)e->env_steps - g_ts_warm) / b.soft_ramp)) : b.soft_m;
                    r += sm_ > 0.0f ? e->w_alive * (b.soft_p > 0.0f ? 1.0f / (1.0f + powf((float)errt / sm_, b.soft_p)) : fmaxf(1.0f - (float)errt / sm_, g_ts_gate_floor))
                                    : e->w_alive * fmaxf(1.0f - (float)errt / b.bonus_m, -GATE_MISS_CAP);
                    b.gate[i] = wp_advance(w, q->g, gview(e));
                    ep[1] += 1.0f;
                    ep[2] += (float)errt < GATE_GOOD_M ? 1.0f : 0.0f;
                    ep[3] += (float)errt;
                    l->gates += 1.0f;
                    l->gates_good += (float)errt < GATE_GOOD_M ? 1.0f : 0.0f;
                    l->gate_miss += (float)errt;
                }
            }
            ep[0] += r;
            if (term) {
                // the ended episode's return (ts_end_episode, in ts_step_end, counted it and its crash)
                l->episode_return += ep[0];
                gate_start(e, b, i);
            }
            q->rew += r;
            q->done = term;
#ifdef TS_JOINT
            }
#endif
        }
        TS_SYNCWARP();
        if (q->done) break;
    }
    if (lane == 0) {
        rewards[i] = q->rew;
        terminals[i] = q->done ? 1.0f : 0.0f;
        if (!q->done) for (int k = 0; k < 4; k++) b.prev[4 * i + k] = s->acts[k];
        gate_obs(e, b, i, observations + (size_t)i * OBS_SIZE);
    }
}
#endif

#ifdef TS_BC
// one airframe per block, a thread per hidden unit
__global__ void ts_kteacher(obs_t *observations, const float *terminals, int n, GateBufs b) {
    __shared__ float x[TCH_H];
    const int i = blockIdx.x, r = threadIdx.x;
    if (i >= n) return;
    constexpr int NO = GATE_OFF + WP_OBS_WIND;
    obs_t *o = observations + (size_t)i * OBS_SIZE;
    float *h = b.th + (size_t)i * 2 * TCH_H;
    const float *We = b.tw, *Wd = We + TCH_H * NO, *Wl = Wd + 4 * TCH_H;
    if (terminals[i] > 0.0f) { h[r] = 0.0f; h[TCH_H + r] = 0.0f; }
    float v = 0.0f;
    for (int k = 0; k < NO; k++) v += We[r * NO + k] * (float)o[k];
    for (int l = 0; l < 2; l++) {
        x[r] = v;
        __syncthreads();
        float c[3] = {0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 3; j++) {
            const float *w = Wl + (size_t)(l * 3 * TCH_H + j * TCH_H + r) * TCH_H;
            for (int k = 0; k < TCH_H; k++) c[j] += w[k] * x[k];
        }
        const float g = c[0] >= 0.0f ? c[0] + 0.5f : 1.0f / (1.0f + expf(-c[0])), z = 1.0f / (1.0f + expf(-c[1]));
        const float pg = 1.0f / (1.0f + expf(-c[2]));
        h[l * TCH_H + r] += z * (g - h[l * TCH_H + r]);
        v = pg * h[l * TCH_H + r] + (1.0f - pg) * v;
        __syncthreads();
    }
    x[r] = v;
    __syncthreads();
    if (r < 4) {
        float a = 0.0f;
        for (int k = 0; k < TCH_H; k++) a += Wd[r * TCH_H + k] * x[k];
        if (b.man[i].acro) a = a < -1.0f ? -1.0f : (a > 1.0f ? 1.0f : a);
        else a = a < -2.5f ? -2.5f : (a > 2.5f ? 2.5f : a);         // (before the tanh)
        o[NO + 1 + r] = a;
    }
    if (r == 4) o[NO] = b.w_bc;
}
#endif

static int g_ts_thread_kernel;     // TS_GPU_THREAD=1: the one-thread-per-airframe kernel
static int g_ts_time;              // TS_GPU_TIME=1: time the env kernel (run with cudagraphs off)
static cudaEvent_t g_ev0, g_ev1;
static double g_ts_ms;
static long g_ts_calls;


Env* puf_vec_create(int n, Dict* env_kwargs,
        obs_t* observations, float* actions, float* rewards, float* terminals) {
    g_ts_thread_kernel = getenv("TS_GPU_THREAD") != NULL && atoi(getenv("TS_GPU_THREAD")) != 0;
    g_ts_time = getenv("TS_GPU_TIME") != NULL && atoi(getenv("TS_GPU_TIME")) != 0;
    Env* host = (Env*)calloc(n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        ts_configure(&host[i], env_kwargs);
        host[i].rng = i + 1;
        ts_init(&host[i]);
    }
    const TSModel* dm = ts_model_device(host[0].m);
    for (int i = 0; i < n; i++) {
        host[i].m = dm;
        host[i].plant.m = dm;
    }
    Env* envs = (Env*)ts_dcopy(host, (size_t)n * sizeof(Env));
    free(host);
#ifdef TS_GATE
    {
        const char* path = getenv("TAILSITTER_DATA");
        int nw = 0;
        WPSet** ws = wp_load_all(path ? path : "ocean/tailsitter/tailsitter.dat", getenv("TAILSITTER_COURSES"), &nw);
        WPSet* flat = (WPSet*)calloc(nw, sizeof(WPSet));
        for (int k = 0; k < nw; k++) { flat[k] = *ws[k]; free(ws[k]); }
        free(ws);
        g_gb.ws = (WPSet*)ts_dcopy(flat, sizeof(WPSet) * nw);
        free(flat);
        assert(cudaMalloc(&g_gb.gate, sizeof(int) * n) == cudaSuccess);
        assert(cudaMalloc(&g_gb.prev, sizeof(float) * 4 * n) == cudaSuccess);
        assert(cudaMalloc(&g_gb.tobs, sizeof(float) * TS_OBS * n) == cudaSuccess);
        assert(cudaMalloc(&g_gb.ep, sizeof(float) * GATE_EP * n) == cudaSuccess);
        assert(cudaMalloc(&g_gb.fin, sizeof(int) * n) == cudaSuccess);
#ifdef TS_GATE_PROC
        assert(cudaMalloc(&g_gb.cws, sizeof(WPSet) * n) == cudaSuccess);
        fprintf(stderr, "TS_GATE_PROC: procedural courses and starts, no reference\n");
#endif
#ifdef TS_JOINT
        assert(cudaMalloc(&g_gb.man, sizeof(TSMan) * n) == cudaSuccess);
        cudaMemset(g_gb.man, 0, sizeof(TSMan) * n);
        g_gb.ins = (int)dict_get(env_kwargs, "ins");
        g_gb.p_acro = dict_get(env_kwargs, "man_p_acro");
        g_gb.scale = dict_get(env_kwargs, "man_scale");
        g_gb.w_du = dict_get(env_kwargs, "man_w_du");
        g_gb.w_dd = dict_get(env_kwargs, "man_w_dd");
        g_gb.crash = dict_get(env_kwargs, "man_crash");
        g_gb.w_da_pwm = dict_get(env_kwargs, "w_da_pwm");
        g_gb.w_dz_pwm = dict_get(env_kwargs, "w_dz_pwm");
        g_gb.bonus_m = dict_get(env_kwargs, "gate_bonus_m") > 0.0f ? dict_get(env_kwargs, "gate_bonus_m") : GATE_BONUS_M;
        g_gb.soft_m = dict_get(env_kwargs, "gate_soft_m");
        g_gb.soft_p = dict_get(env_kwargs, "gate_soft_p");
        g_gb.soft_end = dict_get(env_kwargs, "gate_soft_end"); g_gb.soft_ramp = dict_get(env_kwargs, "gate_soft_ramp");
        g_gb.fin_v = dict_get(env_kwargs, "fin_v");
        g_gb.p_poly = dict_get(env_kwargs, "p_poly"); g_gb.p_dense = dict_get(env_kwargs, "p_dense");
        if (g_gb.p_dense < 0.0f) g_gb.p_dense = GATE_P_DENSE;
#ifdef TS_BC
        {
            const char *tp = getenv("TS_TEACHER");
            assert(tp && "TS_BC needs TS_TEACHER=FILE (2 x 96, 71 observations)");
            const int no = GATE_OFF + WP_OBS_WIND, ne = TCH_H * no, nd = 5 * TCH_H, nl = 2 * 3 * TCH_H * TCH_H;
            float *raw = (float *)malloc(sizeof(float) * (ne + nd + 4 + nl + 1));
            FILE *tf = fopen(tp, "rb");
            assert(tf);
            const size_t got = fread(raw, 4, ne + nd + 4 + nl + 1, tf);
            fclose(tf);
            assert((int)got == ne + nd + 4 + nl && "teacher size");     // (every block a multiple of 4 floats)
            float *w = (float *)malloc(sizeof(float) * (ne + 4 * TCH_H + nl));
            memcpy(w, raw, 4 * (ne + 4 * TCH_H));                        // (the value row dropped)
            memcpy(w + ne + 4 * TCH_H, raw + ne + nd + 4, 4 * nl);
            g_gb.tw = (float *)ts_dcopy(w, sizeof(float) * (ne + 4 * TCH_H + nl));
            free(raw); free(w);
            assert(cudaMalloc(&g_gb.th, sizeof(float) * 2 * TCH_H * n) == cudaSuccess);
            cudaMemset(g_gb.th, 0, sizeof(float) * 2 * TCH_H * n);
            g_gb.w_bc = dict_get(env_kwargs, "man_w_bc");
            fprintf(stderr, "TS_BC: teacher %s, weight %.3f\n", tp, g_gb.w_bc);
        }
#endif
        fprintf(stderr, "TS_JOINT: acro share %.2f, scale %.4f, w_du %.3f, w_dd %.3f\n", g_gb.p_acro, g_gb.scale, g_gb.w_du, g_gb.w_dd);
#endif
        fprintf(stderr, "TS_GATE: %d gate sets, observation %d, action held %d control steps\n", nw, OBS_SIZE, GATE_HOLD);
    }
#endif
    g_gpu.envs = envs;
    g_gpu.n = n;
    g_gpu.observations = observations;
    g_gpu.actions = actions;
    g_gpu.rewards = rewards;
    g_gpu.terminals = terminals;
    g_gpu.stream = 0;
    return envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_gpu.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env*) {
#ifdef TS_GATE
    ts_kgate_reset<<<(g_gpu.n + TS_BLOCK - 1) / TS_BLOCK, TS_BLOCK, 0, g_gpu.stream>>>(
        g_gpu.envs, g_gpu.observations, g_gpu.rewards, g_gpu.terminals, g_gpu.n, g_gb);
    assert(cudaGetLastError() == cudaSuccess);
    return;
#endif
    ts_kreset<<<(g_gpu.n + TS_BLOCK - 1) / TS_BLOCK, TS_BLOCK, 0, g_gpu.stream>>>(
        g_gpu.envs, g_gpu.observations, g_gpu.rewards, g_gpu.terminals, g_gpu.n);
    assert(cudaGetLastError() == cudaSuccess);
}

void puf_step(Env*) {
    if (g_ts_time && g_ts_calls == 0) {
        cudaEventCreate(&g_ev0);
        cudaEventCreate(&g_ev1);
    }
    if (g_ts_time) {
        cudaEventRecord(g_ev0, g_gpu.stream);
    }
#ifdef TS_GATE
    if (1) {
#ifdef TS_AERO_MLP
        ts_kstep_gate<<<(g_gpu.n + TS_BLOCK - 1) / TS_BLOCK, TS_BLOCK, 0, g_gpu.stream>>>(
#else
        ts_kstep_gate<<<(g_gpu.n + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS, 0, g_gpu.stream>>>(
#endif
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n, g_gb);
#ifdef TS_BC
        ts_kteacher<<<g_gpu.n, TCH_H, 0, g_gpu.stream>>>(g_gpu.observations, g_gpu.terminals, g_gpu.n, g_gb);
#endif
    } else
#endif
    if (g_ts_thread_kernel) {
        ts_kstep<<<(g_gpu.n + TS_BLOCK - 1) / TS_BLOCK, TS_BLOCK, 0, g_gpu.stream>>>(
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n);
    } else {
#ifndef TS_AERO_MLP
        ts_kstep_warp<<<(g_gpu.n + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS, 0, g_gpu.stream>>>(
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n);
#endif
    }
    assert(cudaGetLastError() == cudaSuccess);
    if (g_ts_time) {
        cudaEventRecord(g_ev1, g_gpu.stream);
        cudaEventSynchronize(g_ev1);
        float ms;
        cudaEventElapsedTime(&ms, g_ev0, g_ev1);
        g_ts_ms += ms;
        if (++g_ts_calls % 500 == 0) {
            fprintf(stderr, "TS_GPU_TIME %ld steps: %.3f ms per env step (%d airframes) = %.0f K airframe-steps/s\n",
                g_ts_calls, g_ts_ms / 500, g_gpu.n, g_gpu.n / (g_ts_ms / 500) );
            g_ts_ms = 0;
        }
    }
}

void puf_close(Env*) {
    cudaFree(g_gpu.envs);
    g_gpu.envs = NULL;
}

void puf_render(Env*) {
}

void puf_log(Log* log, Dict* out) {
#ifdef TS_GATE
    // gate racing: score = perf = (gates within 2 m - 10 x crashes) per 10 s flown -- the sweep
    // metric, a task measure independent of the reward's weights.  Rates from every step flown;
    // episode_return and crash are over the episodes that ended in the window (biased to crashes
    // while runs are short against an episode)
    const double t10 = log->secs > 0 ? 10.0 / log->secs : 0.0;
    const double score = (log->gates_good - 10.0 * log->crashes) * t10;
#ifdef TS_JOINT
    // the joint score: the gates' (about 4 good ones per 10 s when raced well) and acro's rate error and
    // crashes, each task worth about 1 (the elevon chatter, exploration noise included, is only reported)
    {
        const double as = log->a_secs > 0 ? log->a_secs : 1.0, an = log->a_n > 0 ? log->a_n : 1.0, r2d = 57.29577951;
        const double ae = r2d * log->a_err / as, ac = 60.0 * log->a_crashes / as, dd = log->a_ddu / an;
        const double acro = 1.0 - ae / 100.0 - 0.3 * ac;
        dict_set(out, "perf", score / 4.0 + acro);
        dict_set(out, "score", score / 4.0 + acro);
        dict_set(out, "gate_score", score);
        dict_set(out, "acro_score", acro);
        dict_set(out, "acro_err_dps", ae);
        dict_set(out, "acro_yaw_dps", r2d * log->a_yaw / as);
        dict_set(out, "acro_crash_min", ac);
        dict_set(out, "acro_el_step", log->a_du / an);
        dict_set(out, "acro_el_chatter", dd);
        const double hs = log->h_secs > 0 ? log->h_secs : 1.0;
        dict_set(out, "hold_dist", log->h_dist / hs);
        dict_set(out, "hold_full", log->h_sat / hs);         // the share of time a motor is at full throttle
        dict_set(out, "hold_dpwm", log->h_dpwm / hs);        // each motor's summed |dPWM| per s
        dict_set(out, "hold_dz2", log->h_dz2 / hs);          // the motors' summed squared raw steps per s
        dict_set(out, "hold_share", log->h_secs / (log->secs > 0 ? log->secs : 1.0));
    }
#else
    dict_set(out, "perf", score);
    dict_set(out, "score", score);
#endif
    dict_set(out, "good_gates_per_10s", log->gates_good * t10);
    dict_set(out, "gates_per_10s", log->gates * t10);
    dict_set(out, "crashes_per_10s", log->crashes * t10);
    dict_set(out, "gate_miss_m", log->gates > 0 ? log->gate_miss / log->gates : 0.0);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "crash_of_ended", log->crash);
    dict_set(out, "episodes", log->n);
    dict_set(out, "dr", log->dr);
    return;
#endif
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "crash", log->crash);
    dict_set(out, "rms_err", log->rms_err);
    dict_set(out, "rms_err_survived", log->survived > 0 ? log->rms_err_survived / log->survived : 0.0);
    dict_set(out, "max_err", log->max_err);
    dict_set(out, "dr", log->dr);
}
