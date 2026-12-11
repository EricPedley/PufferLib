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

#ifdef TS_GATE
// Gate racing, no reference (-DTS_GATE -DTS_WIND_OBS): the waypoint student's observation
// (ts_wp.h wp_obs_wind: the next 3 gates, the INS estimate, its wind) and action space (elevons
// and PWM about the hover trim), each action held GATE_HOLD control steps (125 Hz); a drone-race
// reward -- progress toward the next gate (w_pos per m), a bonus per gate by how central
// (w_alive x max(0, 1 - miss / 4 m)), -crash_penalty on a crash, - w_rate |om|^2 - w_da |da|^2.
// The tracking env underneath (its starts, courses, wind, INS, ending a crash or 30 m+ off
// the path) is unchanged; its reward and observation are replaced.
#include "ts_wp_gpu.cuh"
#define OBS_SIZE WP_OBS_WIND
#define GATE_HOLD 2
#define GATE_EL 45.0f
#define GATE_PWM 0.64f
#define PUF_STEPS_PER_SEC (250 / GATE_HOLD)
#else
#define OBS_SIZE TS_OBS
#define PUF_STEPS_PER_SEC 250
#endif
#define NUM_ATNS TS_ATN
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
    WarpAero aero;
    TSLoads L;
    real vel[3], om[3], el[2], mt[2], pwmf[2], u[4];
    float acts[TS_ATN], a[TS_ATN], da2, a2;
};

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

#ifdef TS_GATE
struct GateBufs {
    WPSet *ws;          // gate sets by course (device)
    int *gate;          // each env's next gate
    float *prev;        // each env's last action (the observation's)
    float *tobs;        // the tracking observation's scratch (ts_step_end writes it)
    float *ep;          // per env, this episode's: return, gates, gates within 2 m, summed miss, seconds
};
#define GATE_EP 5
#define GATE_GOOD_M 2.0f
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

__device__ static inline const real *gview(const Env *e) { return e->ins ? e->xe : e->x; }

__device__ static void gate_start(Env *e, GateBufs b, int i) {
    b.gate[i] = wp_gate_at(&b.ws[e->course], (e->k0 + e->tick) * e->m->ctrl_dt, gview(e));
    for (int k = 0; k < 4; k++) b.prev[4 * i + k] = 0.0f;
    for (int k = 0; k < GATE_EP; k++) b.ep[GATE_EP * i + k] = 0.0f;
}

__device__ static void gate_obs(const Env *e, GateBufs b, int i, obs_t *o) {
    const real rt[2] = {e->m->trim_x[15], e->m->trim_x[16]};
    const real wnd[3] = {e->est.wind[0], e->est.wind[1], e->est.wind[2]};
    wp_obs_wind(&b.ws[e->course], b.gate[i], gview(e), rt, b.prev + 4 * i, wnd, o);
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

struct GateShared { float rew; int done; real pe0[3], pt0[3], d0, om2; int g; };

__global__ void ts_kstep_gate(Env *envs, obs_t *observations, const float *actions,
        float *rewards, float *terminals, int n, GateBufs b) {
    __shared__ WarpStep sm[TS_WARPS];
    __shared__ GateShared gs[TS_WARPS];
    int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * TS_WARPS + wid;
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
    }
    for (int h = 0; h < GATE_HOLD; h++) {
        if (lane == 0) {
            const TSModel *m = e->m;
            for (int c = 0; c < 2; c++) s->u[c] = ts_clip(m->trim_u[c] + s->acts[c] * GATE_EL, -m->emax, m->emax);
            for (int c = 2; c < 4; c++) s->u[c] = ts_clip(m->trim_u[c] + s->acts[c] * GATE_PWM, TS_PWM_MIN, 1.0f);
            s->da2 = 0.0f; s->a2 = 0.0f;
            for (int k = 0; k < 4; k++) { float d = s->acts[k] - e->prev_action[k]; s->da2 += d * d; s->a2 += s->acts[k] * s->acts[k]; }
            memcpy(e->xprev, e->x, sizeof(e->xprev));
            q->g = b.gate[i];
            const real *gp = b.ws[e->course].p[q->g];
            for (int c = 0; c < 3; c++) { q->pe0[c] = gview(e)[c]; q->pt0[c] = e->x[c]; }
            real dx = e->x[0] - gp[0], dy = e->x[1] - gp[1], dz = e->x[2] - gp[2];
            q->d0 = sqrtf(dx * dx + dy * dy + dz * dz);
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
            const WPSet *w = &b.ws[e->course];
            const real *gp = w->p[q->g];
            real pt1[3] = {e->x[0], e->x[1], e->x[2]};
            real dx = pt1[0] - gp[0], dy = pt1[1] - gp[1], dz = pt1[2] - gp[2];
            real d1 = sqrtf(dx * dx + dy * dy + dz * dz);
            real om2 = e->x[10] * e->x[10] + e->x[11] * e->x[11] + e->x[12] * e->x[12];
            const float n0 = e->log.n, c0 = e->log.crash;
            ts_step_end(e, s->acts, s->da2, s->a2);          // INS, ending, reset (its reward replaced)
            int term = terminals[i] > 0.0f;
            int crashed = term && e->log.n > n0 && e->log.crash > c0;
            if (!term && gate_leg_dist(w, q->g, pt1) > GATE_OFF_M) {   // off the course: a crash
                ts_end_episode(e, 1);
                ts_reset(e);
                terminals[i] = 1.0f;
                term = crashed = 1;
            }
            float r = e->w_pos * (float)(q->d0 - d1) - e->w_rate * (float)om2 - e->w_da * s->da2;
            float *ep = b.ep + GATE_EP * i;
            Log *l = &e->log;
            ep[4] += e->m->ctrl_dt;
            l->secs += e->m->ctrl_dt;
            l->n += 1e-6f;            // keep this env in the trainer's fold (it skips logs with n = 0); ratios only
            if (crashed) {
                r = -e->crash_penalty;
                l->crashes += 1.0f;
            } else if (!term) {
                real err = 0.0f, errt = 0.0f;
                if (wp_crossed(w, q->g, q->pe0, gview(e), &err)) {       // the estimate's crossing advances
                    if (!wp_crossed(w, q->g, q->pt0, pt1, &errt)) errt = err;
                    r += e->w_alive * fmaxf(0.0f, 1.0f - (float)errt / 4.0f);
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
        }
        __syncwarp();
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
        ts_kstep_gate<<<(g_gpu.n + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS, 0, g_gpu.stream>>>(
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n, g_gb);
    } else
#endif
    if (g_ts_thread_kernel) {
        ts_kstep<<<(g_gpu.n + TS_BLOCK - 1) / TS_BLOCK, TS_BLOCK, 0, g_gpu.stream>>>(
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n);
    } else {
        ts_kstep_warp<<<(g_gpu.n + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS, 0, g_gpu.stream>>>(
            g_gpu.envs, g_gpu.observations, g_gpu.actions, g_gpu.rewards, g_gpu.terminals, g_gpu.n);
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
    dict_set(out, "perf", score);
    dict_set(out, "score", score);
    dict_set(out, "good_gates_per_10s", log->gates_good * t10);
    dict_set(out, "gates_per_10s", log->gates * t10);
    dict_set(out, "crashes_per_10s", log->crashes * t10);
    dict_set(out, "gate_miss_m", log->gates > 0 ? log->gate_miss / log->gates : 0.0);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "crash_of_ended", log->crash);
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
