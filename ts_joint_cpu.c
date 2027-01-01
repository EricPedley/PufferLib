// jF3 (or any 2-layer joint checkpoint) flying the acro task on the CPU plant: the rebuild's check
// against the flight, before any GPU time.   gcc -O3 -march=native [-DTS_DR_FLIGHT] -Iocean/tailsitter
//   ts_joint_cpu.c -o ts_joint_cpu -lm;  ts_joint_cpu POLICY.bin OUT.f32 [episodes] [dr] [cruise 0/1] [seconds]
// OUT: per episode and 4 ms step: t, p q r (rad/s), sp p q r, elevon commands L R (deg), V, crashed (with MOT=1 also the motors' duties R L)
#include <stdio.h>
#include "ts_core.h"
#include "ts_manual.h"
#define H 96
#define NO 71
static float We[H][NO], Wd[5][H], Wl[2][3 * H][H];
static void load(const char *p) {
    static float w[70000];
    FILE *f = fopen(p, "rb"); size_t n = fread(w, 4, 70000, f); fclose(f);
    size_t o = 0;
    if (n == 63076) {        // a TS_BC build's (BC 5 more encoder columns, unused): dropped
        for (int i = 0; i < H; i++) memmove(w + i * NO, w + i * (NO + 5), 4 * NO);
        memmove(w + H * NO, w + H * (NO + 5), 4 * (n - H * (NO + 5)));
        n -= 5 * H;
    }
#define TAKE(dst, c) do { o = (o + 3) / 4 * 4; memcpy(dst, w + o, 4 * (c)); o += (c); } while (0)
    float ls[4];
    TAKE(We, H * NO); TAKE(Wd, 5 * H); TAKE(ls, 4); TAKE(Wl[0], 3 * H * H); TAKE(Wl[1], 3 * H * H);
    if (o != n) { fprintf(stderr, "size %zu %zu\n", o, n); exit(1); }
}
static float sg(float v) { return 1.0f / (1.0f + expf(-v)); }
static void net(const float *o, float h[2][H], float *a) {
    float x[H], c[3 * H];
    for (int i = 0; i < H; i++) { x[i] = 0; for (int k = 0; k < NO; k++) x[i] += We[i][k] * o[k]; }
    for (int l = 0; l < 2; l++) {
        for (int i = 0; i < 3 * H; i++) { float s = 0; for (int k = 0; k < H; k++) s += Wl[l][i][k] * x[k]; c[i] = s; }
        for (int i = 0; i < H; i++) {
            float g = c[i] >= 0 ? c[i] + 0.5f : sg(c[i]), z = sg(c[H + i]);
            h[l][i] += z * (g - h[l][i]);
            float pg = sg(c[2 * H + i]);
            x[i] = pg * h[l][i] + (1 - pg) * x[i];
        }
    }
    for (int k = 0; k < 4; k++) { a[k] = 0; for (int i = 0; i < H; i++) a[k] += Wd[k][i] * x[i]; }
}
int main(int c, char **v) {
    load(v[1]);
    FILE *f = fopen(v[2], "wb");
    int ne = c > 3 ? atoi(v[3]) : 24, cruise = c > 5 ? atoi(v[5]) : 1;
    float dr = c > 4 ? atof(v[4]) : 1.0f, T = c > 6 ? atof(v[6]) : 12.0f;
    static Tailsitter e; static float ob[256], rw, tm; float act[4] = {0};
    e.observations = ob; e.rewards = &rw; e.terminals = &tm; e.actions = act;
    e.substeps = 4; e.max_steps = 1000000; e.max_pos_err = 1e9f; e.dr_scale = dr; e.dr_start = 1; e.p_start_zero = 1;
    e.w20_max = 3; e.wind_model = 1; e.wind_pow = 1; e.wind_alt = 30; e.gust_vref = 6; e.noise_cap = 1; e.ground = 0;
    // SEED=n: every airframe's flight from its own seed, the same for any policy (without it one random stream runs through all of
    // them, and a flight lost early gives every later one other commands)
    const char *sd = getenv("SEED"); e.rng = 7; ts_init(&e);
    const TSModel *m = e.m; const real dt = m->ctrl_dt;
    for (int ep = 0; ep < ne; ep++) {
        if (sd) { uint32_t s = ((uint32_t)atoi(sd) * 1000003u + (uint32_t)ep) * 2654435761u + 0x9E3779B9u; e.rng = s ? s : 1u; for (int i = 0; i < 8; i++) ts_rand(&e); }
        ts_reset(&e);
        TSMan M = {0}; M.acro = 1; man_start(&e, &M);
        if (cruise) {        // near level at 8 m/s, the sticks at rest, a cruise throttle
            real *x = e.x; const real s = sin(0.5 * 1.35), k = cos(0.5 * 1.35);   // (from the hover trim: nose down 77 deg about the wing)
            real q[4] = {k, 0, -s, 0}, q0[4]; memcpy(q0, m->trim_x + 6, sizeof q0);
            ts_qmul(q0, q, x + 6);
            real R[3][3]; ts_qrot(x + 6, R);
            for (int i = 0; i < 3; i++) { x[3 + i] = 8 * R[i][0]; x[10 + i] = 0; M.up[i] = R[1][i]; M.acc[i] = TS_G * R[1][i]; M.sp[i] = M.sp0[i] = M.sp1[i] = 0; }
        }
        float h[2][H] = {{0}}, prev[4] = {0}, a[4] = {0}, o[NO]; real u[4]; int dead = 0;
        for (int k = 0; k < (int)(T / dt); k++) {
            if (cruise) { M.sp[0] = M.sp[1] = M.sp[2] = 0; M.thr = 0.45; } else man_pilot(&e, &M, dt);
            if (k % 2 == 0 && !dead) {
                memset(o, 0, sizeof o); real rt[2] = {m->trim_x[15], m->trim_x[16]};
                man_obs(&M, e.x, rt, prev, o); net(o, h, a);
                for (int i = 0; i < 4; i++) { a[i] = a[i] > 1 ? 1 : (a[i] < -1 ? -1 : a[i]); prev[i] = a[i]; }
                man_input(m->trim_u, m->emax, a, M.thr, u);
            }
            real v0[3] = {e.x[3], e.x[4], e.x[5]};
            if (!dead) {
                ts_gust_advance(&e);
                const real sd = dt / e.substeps, kf = 1 - exp(-sd * 2 * TS_PI * MAN_OUT_LPF);
                for (int s = 0; s < e.substeps; s++) {
                    real uu[4] = {0, 0, u[2], u[3]}, now[4];
                    for (int i = 0; i < 2; i++) { M.elf[i] += kf * (u[i] - M.elf[i]); uu[i] = M.elf[i]; }
                    ts_substep_input(&e, uu, now); ts_step(&e.plant, e.x, now, sd);
                }
                man_sense(&e, &M, v0, dt);
                if (!(ts_dot(e.x + 10, e.x + 10) < 900)) dead = 1;
            }
            float r[11] = {k * dt, e.x[10], e.x[11], e.x[12], M.sp[0], M.sp[1], M.sp[2], M.elf[0], M.elf[1], sqrt(ts_dot(e.x + 3, e.x + 3)), dead};
            fwrite(r, 4, 11, f);
            if (getenv("MOT")) { float q[2] = {u[2], u[3]}; fwrite(q, 4, 2, f); }      // MOT=1: the motors' duties (R L) too
        }
    }
    fclose(f);
}
