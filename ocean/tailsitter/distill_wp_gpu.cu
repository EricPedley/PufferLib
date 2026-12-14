// distill_wp_lib.c on the GPU: the same C API (dl_init, dl_student_obs_size, dl_obs, dl_targets,
// dl_step, dl_state) for ts_distill_wp.py, with the envs on the device -- the env core generated
// for the CUDA backend (tailsitter_gpu.cuh, float) and the physics one warp per airframe
// (aero_warp2.cuh, as tailsitter.cu's ts_kstep_warp); the gates and the student observation
// (ts_wp.h) generated for the device by gen_wp_gpu.py.  The CPU library's env loop runs the
// physics in double at ~14K env-steps/s per core: ~95% of a DAgger iteration.
//   python ocean/tailsitter/gen_wp_gpu.py
//   nvcc -O3 -arch=native -std=c++17 -shared -Xcompiler=-fPIC,-O3 -DTS_WIND_OBS \
//        -Xcompiler=-Wno-narrowing --diag-suppress=2361,111,128 \
//        -o ts_distill5/libdistill_wp_gpu.so ocean/tailsitter/distill_wp_gpu.cu
#include <cuda_runtime.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
typedef struct Agent {                 // pufferenv.h's, for struct Env's unused CPU-path field
    obs_t *observations;
    float *actions, *rewards, *terminals;
    unsigned char *action_mask;
    int policy;
} Agent;
#include "tailsitter_gpu.cuh"
#include "aero_warp2.cuh"
#include "ts_wp_gpu.cuh"

#define TS_WARPS 8
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "distill_wp_gpu: %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); abort(); } } while (0)

static Env *d_E;                       // the envs (device)
static WPSet *d_WS;                    // the gate sets (device), indexed by the env's course
static float *d_obs, *d_rew, *d_term;  // the teacher's observation (written by ts_step_end), reward, done
static float *d_sobs, *d_as, *d_at, *d_out, *d_tgt, *d_state;
static int *d_gate, *d_who;
static float (*d_sprev)[TS_ATN];
static int N, S_OBS = WP_OBS;
static float S_EL, S_PWM;

static void *dcopy(const void *src, size_t bytes) {
    void *dst = NULL;
    CK(cudaMalloc(&dst, bytes));
    CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return dst;
}

// tailsitter.cu's: the model with its arrays on the device
static const TSModel *model_device(const TSModel *m) {
    TSModel h = *m;
    h.invT = (float *)dcopy(m->invT, sizeof(float) * m->np * m->np);
    h.GT = (float *)dcopy(m->GT, sizeof(float) * m->ns * m->np);
    h.H = (real *)dcopy(m->H, sizeof(real) * m->ns * m->ns);
    h.ref_pva = (real *)dcopy(m->ref_pva, sizeof(real) * 9 * m->n_tot);
    h.ref_R = (real *)dcopy(m->ref_R, sizeof(real) * 9 * m->n_tot);
    h.ref_X = (real *)dcopy(m->ref_X, sizeof(real) * TS_NX * m->n_tot);
    h.ref_u = (real *)dcopy(m->ref_u, sizeof(real) * 4 * m->n_tot);
    h.course_off = (int *)dcopy(m->course_off, sizeof(int) * m->n_courses);
    h.course_n = (int *)dcopy(m->course_n, sizeof(int) * m->n_courses);
    h.course_sx = (real *)dcopy(m->course_sx, sizeof(real) * TS_NX * m->n_courses);
    return (const TSModel *)dcopy(&h, sizeof(TSModel));
}

__device__ static inline const real *view(const Env *e) { return e->ins ? e->xe : e->x; }

// TS_GATE_MODE: the TS_GATE env's task one-hot [race, hold] after the student's observation; hold
// once the course's last gate (the held finish) is crossed by the estimate, as the env's b.fin
#ifdef TS_GATE_MODE
#define S_MODE 2
#else
#define S_MODE 0
#endif
static __device__ int *g_fin;

__device__ static void gate_init(Env *e, const WPSet *w, int *gate, float *sprev) {
    *gate = wp_gate_at(w, (e->k0 + e->tick) * e->m->ctrl_dt, view(e));
    for (int k = 0; k < TS_ATN; k++) sprev[k] = 0.0f;
}

__global__ void k_reset(Env *E, const WPSet *WS, float *obs, float *rew, float *term, int *gate,
                        float (*sprev)[TS_ATN], int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Env *e = &E[i];
    e->observations = obs + (size_t)i * TS_OBS;
    e->rewards = rew + i;
    e->terminals = term + i;
    e->actions = NULL;
    ts_reset(e);
    gate_init(e, &WS[e->course], &gate[i], sprev[i]);
    if (S_MODE) g_fin[i] = 0;
}

__global__ void k_obs(const Env *E, const WPSet *WS, const int *gate, const float (*sprev)[TS_ATN],
                      float *sobs, int sdim, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Env *e = &E[i];
    const real rt[2] = {e->m->trim_x[15], e->m->trim_x[16]};
    if (sdim - S_MODE == WP_OBS_WIND) {
        const real wnd[3] = {e->est.wind[0], e->est.wind[1], e->est.wind[2]};
        wp_obs_wind(&WS[e->course], gate[i], view(e), rt, sprev[i], wnd, sobs + (size_t)i * sdim);
        if (S_MODE) {
            sobs[(size_t)i * sdim + WP_OBS_WIND] = g_fin[i] ? 0.0f : 1.0f;
            sobs[(size_t)i * sdim + WP_OBS_WIND + 1] = g_fin[i] ? 1.0f : 0.0f;
        }
    } else {
        wp_obs(&WS[e->course], gate[i], view(e), rt, sprev[i], sobs + (size_t)i * sdim);
    }
}

__device__ static inline void teacher_u(const Env *e, const float *a, real u[4]) {
    float ac[TS_ATN];
    for (int k = 0; k < TS_ATN; k++) ac[k] = a[k] < -1 ? -1 : (a[k] > 1 ? 1 : a[k]);
    ts_command(e, ac, u);
}
__device__ static inline void student_u(const Env *e, const float *a, real u[4], float sel, float spwm) {
    const TSModel *m = e->m;
    for (int s = 0; s < 2; s++) u[s] = ts_clip(m->trim_u[s] + ts_clip(a[s], -1, 1) * sel, -m->emax, m->emax);
    for (int s = 2; s < 4; s++) u[s] = ts_clip(m->trim_u[s] + ts_clip(a[s], -1, 1) * spwm, TS_PWM_MIN, 1.0f);
}
__device__ static inline void actions_of(const Env *e, const real u[4], float a_s[4], float a_t[4], float sel, float spwm) {
    const TSModel *m = e->m;
    const real *uf = m->ref_u + 4 * ts_ref_idx(e, 0);
    for (int s = 0; s < 4; s++) {
        real rs = s < 2 ? sel : spwm, rt = s < 2 ? e->act_el : e->act_pwm;
        a_s[s] = (float)ts_clip((u[s] - m->trim_u[s]) / rs, -1, 1);
        a_t[s] = (float)ts_clip((u[s] - uf[s]) / rt, -1, 1);
    }
}

__global__ void k_targets(const Env *E, const float *at, float *tgt, float sel, float spwm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    real u[4];
    float a_t[4];
    teacher_u(&E[i], at + 4 * i, u);
    actions_of(&E[i], u, tgt + 4 * i, a_t, sel, spwm);
}

// one warp per airframe: lane 0 the scalar parts, all 32 lanes the aero (tailsitter.cu ts_kstep_warp)
struct WarpStep {
    WarpAero aero;
    TSLoads L;
    real vel[3], om[3], el[2], mt[2], pwmf[2], u[4], pe0[3], pt0[3];
    float a_s[TS_ATN], a_t[TS_ATN], da2, a2;
};

__global__ void k_step(Env *E, const WPSet *WS, const float *as, const float *at, const int *who,
                       float *out, int *gate, float (*sprev)[TS_ATN], float sel, float spwm, int n) {
    __shared__ WarpStep sm[TS_WARPS];
    int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    int i = blockIdx.x * TS_WARPS + wid;
    if (i >= n) return;
    Env *e = &E[i];
    WarpStep *s = &sm[wid];
    if (lane == 0) {
        if (who[i]) teacher_u(e, at + 4 * i, s->u);
        else student_u(e, as + 4 * i, s->u, sel, spwm);
        actions_of(e, s->u, s->a_s, s->a_t, sel, spwm);
        for (int k = 0; k < 3; k++) { s->pe0[k] = view(e)[k]; s->pt0[k] = e->x[k]; }
        s->da2 = 0.0f; s->a2 = 0.0f;
        for (int k = 0; k < 4; k++) { float d = s->a_t[k] - e->prev_action[k]; s->da2 += d * d; s->a2 += s->a_t[k] * s->a_t[k]; }
        memcpy(e->xprev, e->x, sizeof(e->xprev));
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
    if (lane != 0) return;
    const WPSet *w = &WS[e->course];      // the course stepped on (a reset may change it)
    const int g = gate[i];
    real pt1[3] = {e->x[0], e->x[1], e->x[2]};
    const float n0 = e->log.n, c0 = e->log.crash;
    ts_step_end(e, s->a_t, s->da2, s->a2);
    float *o = out + 4 * i;
    o[0] = e->terminals[0];
    o[1] = (e->log.n > n0) ? (e->log.crash - c0) : 0.0f;
    real err = 0.0f;
    o[2] = (float)wp_crossed(w, g, s->pt0, pt1, &err);
    o[3] = (float)err;
    if (e->terminals[0] > 0) {
        gate_init(e, &WS[e->course], &gate[i], sprev[i]);
        if (S_MODE) g_fin[i] = 0;
        return;
    }
    for (int k = 0; k < 4; k++) sprev[i][k] = s->a_s[k];
    real e1 = 0.0f;
    if (wp_crossed(w, g, s->pe0, view(e), &e1)) {
#ifdef WP_HOLD_END
        const int holds = 1;
#else
        const int holds = w->hold;     // a loop's last gate wraps onto gate 1: no finish
#endif
        if (S_MODE && holds && g == w->n - 1) g_fin[i] = 1;
        gate[i] = wp_advance(w, g, view(e));
    }
}

__global__ void k_state(const Env *E, const int *gate, float *st, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *o = st + 23 * (size_t)i;
    for (int k = 0; k < 19; k++) o[k] = E[i].x[k];
    o[19] = gate[i];
    o[20] = ts_ref_idx(&E[i], 0);
    o[21] = E[i].tick;
    o[22] = E[i].course;
}

#define B1(n) (((n) + 127) / 128), 128

extern "C" {

int dl_init(int n, const char *path, const double *c) {
    setenv("TAILSITTER_DATA", path, 1);
    N = n;
    Env *E = (Env *)calloc(n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        Env *e = &E[i];
        e->rng = (unsigned)(c[7]) * 100003u + i;
        e->substeps = 4;
        e->dr_scale = c[0]; e->dr_start = 1.0f; e->dr_ramp_steps = 0;
        e->p_start_zero = c[1]; e->act_el = c[2]; e->act_pwm = c[3]; e->obs_noise = (int)c[4]; e->noise_cap = c[5];
        e->max_steps = (int)c[6];
        e->ground = c[8]; e->ground_max = c[9]; e->max_pos_err = c[10]; e->ref_sync = (int)c[11];
        e->wind_model = (int)c[12]; e->w20_max = c[13]; e->wind_pow = c[14]; e->wind_alt = c[15]; e->gust_vref = c[16];
        e->wind_steady_max = c[17]; e->wind_vert_max = 0.5f; e->gust_std_max = c[18];
        e->gust_tau_min = c[19]; e->gust_tau_max = c[20];
        e->ins = (int)c[21]; e->ins_scale = c[22]; e->oracle = (int)c[23];
        e->course_mode = (int)c[26];
        e->wind_est = (int)c[27];
        e->p_hover = c[28]; e->hover_r = c[29];
        e->reward_scale = 0.05f; e->crash_penalty = 1.0f; e->w_alive = 0.2f; e->w_pos = 0.3f; e->pos_scale = 2.6f;
        ts_init(e);
    }
    S_EL = (float)c[24]; S_PWM = (float)c[25];
    S_OBS = (E[0].wind_est ? WP_OBS_WIND : WP_OBS) + S_MODE;
    // the gate sets: course 0 the lap, then the courses file's (wp_load_all), contiguous on the device
    int nw = 0;
    WPSet **ws = wp_load_all(path, getenv("TAILSITTER_COURSES"), &nw);
    WPSet *flat = (WPSet *)calloc(nw, sizeof(WPSet));
    for (int k = 0; k < nw; k++) { flat[k] = *ws[k]; free(ws[k]); }
    free(ws);
    d_WS = (WPSet *)dcopy(flat, sizeof(WPSet) * nw);
    free(flat);
    const TSModel *dm = model_device(E[0].m);
    for (int i = 0; i < n; i++) { E[i].m = dm; E[i].plant.m = dm; }
    d_E = (Env *)dcopy(E, sizeof(Env) * n);
    free(E);
    CK(cudaMalloc(&d_obs, sizeof(float) * n * TS_OBS));
    CK(cudaMalloc(&d_rew, sizeof(float) * n));
    CK(cudaMalloc(&d_term, sizeof(float) * n));
    CK(cudaMalloc(&d_sobs, sizeof(float) * n * (WP_OBS_WIND + S_MODE)));
    if (S_MODE) {
        int *fin;
        CK(cudaMalloc(&fin, sizeof(int) * n));
        CK(cudaMemcpyToSymbol(g_fin, &fin, sizeof(fin)));
    }
    CK(cudaMalloc(&d_as, sizeof(float) * n * 4));
    CK(cudaMalloc(&d_at, sizeof(float) * n * 4));
    CK(cudaMalloc(&d_tgt, sizeof(float) * n * 4));
    CK(cudaMalloc(&d_out, sizeof(float) * n * 4));
    CK(cudaMalloc(&d_state, sizeof(float) * n * 23));
    CK(cudaMalloc(&d_gate, sizeof(int) * n));
    CK(cudaMalloc(&d_who, sizeof(int) * n));
    CK(cudaMalloc(&d_sprev, sizeof(float) * n * TS_ATN));
    k_reset<<<B1(n)>>>(d_E, d_WS, d_obs, d_rew, d_term, d_gate, d_sprev, n);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return TS_OBS;
}

int dl_student_obs_size(void) { return S_OBS; }

void dl_obs(float *t_obs, float *s_obs) {
    k_obs<<<B1(N)>>>(d_E, d_WS, d_gate, d_sprev, d_sobs, S_OBS, N);
    CK(cudaGetLastError());
    CK(cudaMemcpy(t_obs, d_obs, sizeof(float) * N * TS_OBS, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s_obs, d_sobs, sizeof(float) * N * S_OBS, cudaMemcpyDeviceToHost));
}

void dl_targets(const float *a_teacher, float *a_target) {
    CK(cudaMemcpy(d_at, a_teacher, sizeof(float) * N * 4, cudaMemcpyHostToDevice));
    k_targets<<<B1(N)>>>(d_E, d_at, d_tgt, S_EL, S_PWM, N);
    CK(cudaGetLastError());
    CK(cudaMemcpy(a_target, d_tgt, sizeof(float) * N * 4, cudaMemcpyDeviceToHost));
}

void dl_step(const float *a_student, const float *a_teacher, const int *who, float *out) {
    CK(cudaMemcpy(d_as, a_student, sizeof(float) * N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_at, a_teacher, sizeof(float) * N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_who, who, sizeof(int) * N, cudaMemcpyHostToDevice));
    k_step<<<(N + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS>>>(d_E, d_WS, d_as, d_at, d_who, d_out, d_gate, d_sprev,
                                                            S_EL, S_PWM, N);
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, d_out, sizeof(float) * N * 4, cudaMemcpyDeviceToHost));
}

// the same on device pointers (torch tensors' memory; the default stream), no host copies:
// the DAgger rollout stays on the GPU
void dl_obs_d(float *t_obs, float *s_obs) {
    k_obs<<<B1(N)>>>(d_E, d_WS, d_gate, d_sprev, s_obs, S_OBS, N);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(t_obs, d_obs, sizeof(float) * N * TS_OBS, cudaMemcpyDeviceToDevice));
}

void dl_targets_d(const float *a_teacher, float *a_target) {
    k_targets<<<B1(N)>>>(d_E, a_teacher, a_target, S_EL, S_PWM, N);
    CK(cudaGetLastError());
}

void dl_step_d(const float *a_student, const float *a_teacher, const int *who, float *out) {
    k_step<<<(N + TS_WARPS - 1) / TS_WARPS, 32 * TS_WARPS>>>(d_E, d_WS, a_student, a_teacher, who, out, d_gate, d_sprev,
                                                            S_EL, S_PWM, N);
    CK(cudaGetLastError());
}

void dl_state(double *out) {
    k_state<<<B1(N)>>>(d_E, d_gate, d_state, N);
    CK(cudaGetLastError());
    float *h = (float *)malloc(sizeof(float) * N * 23);
    CK(cudaMemcpy(h, d_state, sizeof(float) * N * 23, cudaMemcpyDeviceToHost));
    for (int k = 0; k < N * 23; k++) out[k] = h[k];
    free(h);
}

}
