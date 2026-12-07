// GPS-aided inertial navigation for the tailsitter (no baro, no magnetometer):
// the sensors the flight controller has, simulated, and the estimator that
// fuses them.  One header for the training env, the bench (bench_lib.c) and
// the firmware (Betaflight flight/rnn_policy.c), so all three run the same
// filter on the same kind of data.
//
// Frames as the plant: world y up; attitude q (w x y z) body (aero: x nose,
// y right, z belly) -> world; body rates and specific force in the body.
//
// Sensors (TSSens), sampled at the control period dt:
//   gyro   body rate + bias (constant per episode) + white noise
//   accel  specific force (a - g) in the body + bias + white noise; the mean
//          over the step (the true delta-velocity / dt), as an integrating IMU
//   GPS    every gps_period steps (u-blox M10 NAV-PVT at 10 Hz): position and
//          velocity gps_delay steps old; position error a Gauss-Markov drift
//          (horizontal / vertical std, tau) plus white noise, velocity white
//          noise (horizontal / vertical std)
// The estimator (TSIns): an error-state EKF on position, velocity, attitude,
// gyro and accel bias (15 states), propagated with the IMU every step and
// corrected with GPS position and velocity.  The GPS is compared with the
// estimate from gps_delay steps back (a ring of past estimates) and the
// correction applied now.  Heading is observable only through accelerations
// (GPS velocity vs the integrated accel): the lap frame is the estimator's
// own, anchored where the policy engages, so absolute heading never matters.
#pragma once

#include <math.h>
#include <string.h>

#ifndef TS_INS_REAL
#define TS_INS_REAL float
#endif
#ifndef TS_INS_X
#define TS_INS_X double          // the true / plant state's element type (the env's real)
#endif
typedef TS_INS_X ins_x;
typedef TS_INS_REAL ins_real;

#define INS_N 15
#define INS_HIST 64            // past estimates kept (control steps) > the GPS delay
#define INS_G 9.81

typedef struct {
    // sensor noise (per control-step sample) and the GPS
    ins_real gyro_noise, gyro_bias;        // rad/s: white std, bias std (per axis, per episode)
    ins_real acc_noise, acc_bias;          // m/s^2
    ins_real gps_ph, gps_pv, gps_tau;      // position drift std horizontal / vertical (m), its time constant (s)
    ins_real gps_pw;                       // position white noise std (m)
    ins_real gps_vh, gps_vv;               // velocity white std horizontal / vertical (m/s)
    int gps_period, gps_delay;             // control steps
} TSInsParam;

// the defaults: a 250 Hz loop, an M10 at 10 Hz with ~100 ms latency, an IMU on
// a vibrating airframe (the white noise is mostly vibration)
static inline void ts_ins_default(TSInsParam *p) {
    p->gyro_noise = 0.02f; p->gyro_bias = 0.01f;          // ~1.1 deg/s, ~0.6 deg/s
    p->acc_noise = 0.5f; p->acc_bias = 0.2f;              // m/s^2
    p->gps_ph = 0.8f; p->gps_pv = 1.5f; p->gps_tau = 60.0f; p->gps_pw = 0.2f;
    p->gps_vh = 0.08f; p->gps_vv = 0.15f;
    p->gps_period = 25; p->gps_delay = 25;
}

// --- small math ---------------------------------------------------------------------

static inline void ins_qrot(const ins_real q[4], ins_real R[3][3]) {
    const ins_real w = q[0], x = q[1], y = q[2], z = q[3];
    R[0][0] = 1 - 2 * (y * y + z * z); R[0][1] = 2 * (x * y - w * z);     R[0][2] = 2 * (x * z + w * y);
    R[1][0] = 2 * (x * y + w * z);     R[1][1] = 1 - 2 * (x * x + z * z); R[1][2] = 2 * (y * z - w * x);
    R[2][0] = 2 * (x * z - w * y);     R[2][1] = 2 * (y * z + w * x);     R[2][2] = 1 - 2 * (x * x + y * y);
}
// q <- q (x) exp(th / 2): a body-frame rotation vector th
static inline void ins_qrotvec(ins_real q[4], const ins_real th[3]) {
    const ins_real a = sqrtf((float)(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]));
    ins_real d[4];
    if (a < 1e-8f) { d[0] = 1; d[1] = th[0] / 2; d[2] = th[1] / 2; d[3] = th[2] / 2; }
    else {
        const ins_real s = sinf((float)(a / 2)) / a;
        d[0] = cosf((float)(a / 2)); d[1] = th[0] * s; d[2] = th[1] * s; d[3] = th[2] * s;
    }
    const ins_real o[4] = {q[0] * d[0] - q[1] * d[1] - q[2] * d[2] - q[3] * d[3],
                           q[0] * d[1] + q[1] * d[0] + q[2] * d[3] - q[3] * d[2],
                           q[0] * d[2] - q[1] * d[3] + q[2] * d[0] + q[3] * d[1],
                           q[0] * d[3] + q[1] * d[2] - q[2] * d[1] + q[3] * d[0]};
    const ins_real n = sqrtf((float)(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]));
    for (int i = 0; i < 4; i++) q[i] = o[i] / n;
}

// --- the sensors (simulation side) --------------------------------------------------

typedef struct {
    TSInsParam p;
    unsigned int rng;
    ins_real bg[3], ba[3];                 // this episode's biases
    ins_real gm[3];                        // GPS position drift
    ins_real hist_p[INS_HIST][3], hist_v[INS_HIST][3];   // the true past, for the GPS delay
    int head, tick;
} TSSens;

static inline ins_real ins_unif(unsigned int *s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
    return (ins_real)((*s >> 8) * (1.0 / 16777216.0));
}
static inline ins_real ins_normal(unsigned int *s) {
    ins_real u1 = ins_unif(s), u2 = ins_unif(s);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf((float)u1)) * cosf((float)(6.2831853f * u2));
}

static void ts_sens_reset(TSSens *s, const TSInsParam *p, unsigned int seed, const ins_real p0[3], const ins_real v0[3]) {
    s->p = *p;
    s->rng = seed ? seed : 1;
    for (int i = 0; i < 3; i++) {
        s->bg[i] = p->gyro_bias * ins_normal(&s->rng);
        s->ba[i] = p->acc_bias * ins_normal(&s->rng);
        s->gm[i] = 0;                      // the lap is anchored at engage: only the drift since then matters
    }
    for (int k = 0; k < INS_HIST; k++)
        for (int i = 0; i < 3; i++) { s->hist_p[k][i] = p0[i]; s->hist_v[k][i] = v0[i]; }
    s->head = 0;
    s->tick = 0;
}

// one control step of the true motion, x0 -> x1 (the plant's 19-state layout,
// doubles from the env), dt: the IMU over the step; returns 1 with a GPS fix
// in gps_p, gps_v (gps_delay steps old) on the steps one arrives
static int ts_sens_step(TSSens *s, const ins_x *x0, const ins_x *x1, ins_real dt,
                        ins_real gyro[3], ins_real acc[3], ins_real gps_p[3], ins_real gps_v[3]) {
    // the mean specific force over the step, world, in the mid-step body
    const ins_real fw[3] = {(ins_real)((x1[3] - x0[3]) / dt), (ins_real)((x1[4] - x0[4]) / dt + INS_G),
                            (ins_real)((x1[5] - x0[5]) / dt)};
    ins_real qm[4], R[3][3];
    for (int i = 0; i < 4; i++) qm[i] = (ins_real)(0.5 * (x0[6 + i] + x1[6 + i]));
    const ins_real n = sqrtf((float)(qm[0] * qm[0] + qm[1] * qm[1] + qm[2] * qm[2] + qm[3] * qm[3]));
    for (int i = 0; i < 4; i++) qm[i] /= n;
    ins_qrot(qm, R);
    for (int i = 0; i < 3; i++) {
        acc[i] = R[0][i] * fw[0] + R[1][i] * fw[1] + R[2][i] * fw[2] + s->ba[i] + s->p.acc_noise * ins_normal(&s->rng);
        gyro[i] = (ins_real)(0.5 * (x0[10 + i] + x1[10 + i])) + s->bg[i] + s->p.gyro_noise * ins_normal(&s->rng);
    }
    // the GPS drift (Gauss-Markov) and the delay line of the true position / velocity
    const ins_real ag = expf((float)(-dt / s->p.gps_tau)), sg = sqrtf((float)(1 - ag * ag));
    for (int i = 0; i < 3; i++) s->gm[i] = ag * s->gm[i] + sg * (i == 1 ? s->p.gps_pv : s->p.gps_ph) * ins_normal(&s->rng);
    s->head = (s->head + 1) % INS_HIST;
    for (int i = 0; i < 3; i++) { s->hist_p[s->head][i] = (ins_real)x1[i]; s->hist_v[s->head][i] = (ins_real)x1[3 + i]; }
    s->tick++;
    if (s->tick % s->p.gps_period) return 0;
    const int k = (s->head - s->p.gps_delay + INS_HIST) % INS_HIST;
    for (int i = 0; i < 3; i++) {
        gps_p[i] = s->hist_p[k][i] + s->gm[i] + s->p.gps_pw * ins_normal(&s->rng);
        gps_v[i] = s->hist_v[k][i] + (i == 1 ? s->p.gps_vv : s->p.gps_vh) * ins_normal(&s->rng);
    }
    return 1;
}

// --- the estimator (flight side) ----------------------------------------------------

typedef struct {
    TSInsParam p;                          // the noise the filter assumes
    ins_real pos[3], vel[3], q[4], bg[3], ba[3];
    ins_real P[INS_N][INS_N];
    ins_real hp[INS_HIST][3], hv[INS_HIST][3];   // past estimates (the GPS delay)
    int head;
    ins_real om[3];                        // the last bias-corrected body rate
} TSIns;

// start from an estimate (p, v, q) with these 1-sigma uncertainties
static void ts_ins_init(TSIns *e, const TSInsParam *p, const ins_real pos[3], const ins_real vel[3], const ins_real q[4],
                        ins_real sp, ins_real sv, ins_real sth) {
    memset(e, 0, sizeof(*e));
    e->p = *p;
    for (int i = 0; i < 3; i++) { e->pos[i] = pos[i]; e->vel[i] = vel[i]; }
    for (int i = 0; i < 4; i++) e->q[i] = q[i];
    const ins_real d[5] = {sp, sv, sth, 2 * p->gyro_bias, 2 * p->acc_bias};
    for (int b = 0; b < 5; b++)
        for (int i = 0; i < 3; i++) e->P[3 * b + i][3 * b + i] = d[b] * d[b];
    for (int k = 0; k < INS_HIST; k++)
        for (int i = 0; i < 3; i++) { e->hp[k][i] = pos[i]; e->hv[k][i] = vel[i]; }
    e->head = 0;
}

// the IMU over one step dt
static void ts_ins_predict(TSIns *e, const ins_real gyro[3], const ins_real acc[3], ins_real dt) {
    ins_real R[3][3], om[3], f[3];
    for (int i = 0; i < 3; i++) { om[i] = gyro[i] - e->bg[i]; f[i] = acc[i] - e->ba[i]; e->om[i] = om[i]; }
    ins_qrot(e->q, R);
    ins_real a[3];
    for (int i = 0; i < 3; i++) a[i] = R[i][0] * f[0] + R[i][1] * f[1] + R[i][2] * f[2];
    a[1] -= (ins_real)INS_G;
    for (int i = 0; i < 3; i++) {
        e->pos[i] += e->vel[i] * dt + 0.5f * a[i] * dt * dt;
        e->vel[i] += a[i] * dt;
    }
    const ins_real th[3] = {om[0] * dt, om[1] * dt, om[2] * dt};
    ins_qrotvec(e->q, th);
    // covariance: F = I + A dt, blocks [p v th bg ba]:
    //   dp/dv = I; dv/dth = -R [f]x; dv/dba = -R; dth/dth = -[om]x; dth/dbg = -I
    ins_real Rf[3][3];                     // R [f]x
    const ins_real fx[3][3] = {{0, -f[2], f[1]}, {f[2], 0, -f[0]}, {-f[1], f[0], 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Rf[i][j] = R[i][0] * fx[0][j] + R[i][1] * fx[1][j] + R[i][2] * fx[2][j];
    ins_real F[INS_N][INS_N], T[INS_N][INS_N];
    memset(F, 0, sizeof(F));
    for (int i = 0; i < INS_N; i++) F[i][i] = 1;
    for (int i = 0; i < 3; i++) {
        F[i][3 + i] = dt;
        F[6 + i][9 + i] = -dt;
        for (int j = 0; j < 3; j++) {
            F[3 + i][6 + j] = -Rf[i][j] * dt;
            F[3 + i][12 + j] = -R[i][j] * dt;
        }
    }
    const ins_real omx[3][3] = {{0, -om[2], om[1]}, {om[2], 0, -om[0]}, {-om[1], om[0], 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) F[6 + i][6 + j] -= omx[i][j] * dt;
    // T = F P, P = T F^T (+ Q)
    for (int i = 0; i < INS_N; i++)
        for (int j = 0; j < INS_N; j++) {
            ins_real s = 0;
            for (int k = 0; k < INS_N; k++) s += F[i][k] * e->P[k][j];
            T[i][j] = s;
        }
    for (int i = 0; i < INS_N; i++)
        for (int j = i; j < INS_N; j++) {
            ins_real s = 0;
            for (int k = 0; k < INS_N; k++) s += T[i][k] * F[j][k];
            e->P[i][j] = e->P[j][i] = s;
        }
    const ins_real qv = e->p.acc_noise * dt, qth = e->p.gyro_noise * dt;
    const ins_real qbg = 1e-5f * dt, qba = 1e-3f * dt;    // slow bias walks: the filter keeps listening
    for (int i = 0; i < 3; i++) {
        e->P[3 + i][3 + i] += qv * qv;
        e->P[6 + i][6 + i] += qth * qth;
        e->P[9 + i][9 + i] += qbg * qbg;
        e->P[12 + i][12 + i] += qba * qba;
    }
    e->head = (e->head + 1) % INS_HIST;
    for (int i = 0; i < 3; i++) { e->hp[e->head][i] = e->pos[i]; e->hv[e->head][i] = e->vel[i]; }
}

// a GPS fix gps_delay steps old: the innovation against the estimate of then,
// the correction applied now (sequential scalar updates: no matrix inverse)
static void ts_ins_gps(TSIns *e, const ins_real gp[3], const ins_real gv[3]) {
    const int k = (e->head - e->p.gps_delay + INS_HIST) % INS_HIST;
    ins_real dx[INS_N];
    memset(dx, 0, sizeof(dx));
    for (int m = 0; m < 6; m++) {
        const int s = m;                   // state index: p 0..2, v 3..5
        const int ax = m % 3;
        ins_real r;
        if (m < 3) {
            const ins_real sd = ax == 1 ? e->p.gps_pv : e->p.gps_ph;
            r = sd * sd + e->p.gps_pw * e->p.gps_pw;
        } else {
            const ins_real sd = ax == 1 ? e->p.gps_vv : e->p.gps_vh;
            r = sd * sd;
        }
        const ins_real z = m < 3 ? gp[ax] : gv[ax];
        const ins_real hx = (m < 3 ? e->hp[k][ax] : e->hv[k][ax]) + dx[s];
        const ins_real S = e->P[s][s] + r;
        ins_real K[INS_N];
        for (int i = 0; i < INS_N; i++) K[i] = e->P[i][s] / S;
        const ins_real y = z - hx;
        for (int i = 0; i < INS_N; i++) dx[i] += K[i] * y;
        // P = (I - K H) P, symmetric
        ins_real row[INS_N];
        for (int j = 0; j < INS_N; j++) row[j] = e->P[s][j];
        for (int i = 0; i < INS_N; i++)
            for (int j = 0; j < INS_N; j++) e->P[i][j] -= K[i] * row[j];
    }
    // inject; shift the stored past by the position / velocity correction too
    for (int i = 0; i < 3; i++) {
        e->pos[i] += dx[i];
        e->vel[i] += dx[3 + i];
        e->bg[i] += dx[9 + i];
        e->ba[i] += dx[12 + i];
    }
    ins_qrotvec(e->q, dx + 6);
    for (int h = 0; h < INS_HIST; h++)
        for (int i = 0; i < 3; i++) { e->hp[h][i] += dx[i]; e->hv[h][i] += dx[3 + i]; }
    for (int i = 0; i < INS_N; i++)
        for (int j = i + 1; j < INS_N; j++) e->P[i][j] = e->P[j][i] = 0.5f * (e->P[i][j] + e->P[j][i]);
}

// the estimate in the plant's state layout (p, v, q, om; the rest from x_rest:
// the servo positions and rpm come from their own sensors)
static inline void ts_ins_state(const TSIns *e, const ins_x *x_rest, ins_x *xo) {
    for (int i = 0; i < 19; i++) xo[i] = x_rest[i];
    for (int i = 0; i < 3; i++) { xo[i] = e->pos[i]; xo[3 + i] = e->vel[i]; xo[10 + i] = e->om[i]; }
    for (int i = 0; i < 4; i++) xo[6 + i] = e->q[i];
}
