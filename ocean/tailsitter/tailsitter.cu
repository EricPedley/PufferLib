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

#define OBS_SIZE TS_OBS
#define NUM_ATNS TS_ATN
#define ACT_SIZES {1, 1, 1, 1}
#define PUF_STEPS_PER_SEC 250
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
