// The joint policy's manual part: RNN ACRO without GPS (rebuilt 2026-12-25 while the original
// ts_manual.cuh was out of reach; the interface is the flown firmware's, betaflight
// flight/rnn_policy.c computeObsManual / stepOutput under RNN_JOINT, held to it by
// ts_joint_check.py; the pilot, reward and starts follow flap_simulation docs/controllers.md 5m).
// Plain C over plant.h / ts_core.h: the CPU check and the GPU kernels (gen_wp_gpu.py) share it.
#pragma once

#define MAN_OBS 26              // the manual inputs, the last four the task one-hot (0 acro, 3 waypoints)
#define MAN_HOT_WP 25           // ... the waypoints' column
#define MAN_EL 45.0
#define MAN_DIFF 0.47           // the motors' difference range about the throttle stick
#define MAN_OUT_LPF 40.0        // Hz, the elevon commands'
#define MAN_ACC_LPF 10.0        // Hz, the specific force's
#define MAN_KP 0.25             // Betaflight's imu.c (Mahony, no integral)

typedef struct {
    int acro;                   // this episode's task: 1 acro, 0 the waypoints
    real up[3], acc[3], g[3], gb[3];   // the AHRS's up, the specific force (10 Hz), the gyro, its bias: aero body
    real elf[2];                // the low-passed elevon commands
    real sp[3], sp0[3], sp1[3]; // commanded body rates now, at the segment's start and target (rad/s)
    real thr, thr0, thr1;       // throttle stick, 0..1
    real t, seg, ramp, stick;   // time in the segment, its length, the stick's ramp; the pilot's stick scale
    float a1[4], a2[4];         // the last two actions
    float z1[2];                // the gates: the motors' last raw outputs (before the tanh)
} TSMan;

// Betaflight's ACTUAL rates: centre 70, max 400 deg/s, no expo
static inline real man_rate(real x) { return (70.0 * x + 330.0 * x * fabs(x)) * TS_D2R; }

static inline real man_stick(Tailsitter *e, real scale) {
    const real k = ts_unif(e, 0.0, 1.0);
    if (k < 0.3) return 0.0;
    if (k < 0.45) return (ts_unif(e, 0.0, 1.0) < 0.5 ? -1.0 : 1.0) * scale;
    return ts_unif(e, -1.0, 1.0) * scale;
}

static void man_segment(Tailsitter *e, TSMan *m) {
    for (int i = 0; i < 3; i++) { m->sp0[i] = m->sp[i]; m->sp1[i] = man_rate(man_stick(e, m->stick)); }
    m->thr0 = m->thr;
    m->thr1 = ts_unif(e, 0.2, 1.0);
    m->t = 0.0;
    m->seg = ts_unif(e, 0.2, 2.5);
    m->ramp = ts_unif(e, 0.0, 1.0) < 0.3 ? 0.0 : ts_unif(e, 0.03, 0.4);
}

// the pilot, one control step
static void man_pilot(Tailsitter *e, TSMan *m, real dt) {
    m->t += dt;
    if (m->t >= m->seg) man_segment(e, m);
    const real k = m->ramp > 0.0 ? ts_clip(m->t / m->ramp, 0.0, 1.0) : 1.0;
    for (int i = 0; i < 3; i++) m->sp[i] = m->sp0[i] + k * (m->sp1[i] - m->sp0[i]);
    m->thr = m->thr0 + k * (m->thr1 - m->thr0);
}

// the state's start: a third in a hover, the rest flying 0-15 m/s along the nose at any attitude
static void man_start(Tailsitter *e, TSMan *m) {
    real *x = e->x;
    m->stick = ts_unif(e, 0.3, 1.0);
    if (ts_unif(e, 0.0, 1.0) > 0.33) {
        real q[4], n = 0.0;
        for (int i = 0; i < 4; i++) { q[i] = ts_normal(e); n += q[i] * q[i]; }
        n = sqrt(n) + 1e-6;
        for (int i = 0; i < 4; i++) x[6 + i] = q[i] / n;
        real R[3][3];
        ts_qrot(x + 6, R);
        const real v = ts_unif(e, 0.0, 15.0);
        for (int i = 0; i < 3; i++) { x[3 + i] = v * R[i][0]; x[10 + i] = ts_unif(e, -1.5, 1.5); }
    }
    real R[3][3];
    ts_qrot(x + 6, R);
    for (int i = 0; i < 3; i++) {
        m->up[i] = R[1][i];
        m->acc[i] = TS_G * R[1][i];
        m->gb[i] = 0.005 * ts_normal(e);
        m->g[i] = x[10 + i];
        m->sp[i] = 0.0;
    }
    for (int s = 0; s < 2; s++) m->elf[s] = x[13 + s];
    m->thr = 0.6;
    for (int k = 0; k < 4; k++) m->a1[k] = m->a2[k] = 0.0f;
    man_segment(e, m);
}

// one control step of the sensors: v0 the velocity before it
static void man_sense(Tailsitter *e, TSMan *m, const real *v0, real dt) {
    const real *x = e->x;
    real R[3][3], fw[3], u[3], a[3];
    ts_qrot(x + 6, R);
    for (int i = 0; i < 3; i++) fw[i] = (x[3 + i] - v0[i]) / dt + (i == 1 ? TS_G : 0.0);
    const real k = 1.0 - exp(-dt * 2.0 * TS_PI * MAN_ACC_LPF);
    for (int i = 0; i < 3; i++) {
        m->g[i] = x[10 + i] + m->gb[i] + 0.02 * ts_normal(e);
        a[i] = R[0][i] * fw[0] + R[1][i] * fw[1] + R[2][i] * fw[2] + 0.4 * ts_normal(e);
        m->acc[i] += k * (a[i] - m->acc[i]);
    }
    real w[3] = {m->g[0], m->g[1], m->g[2]};
    const real an = sqrt(ts_dot(m->acc, m->acc));
    if (an > 0.9 * TS_G && an < 1.1 * TS_G) {
        real h[3] = {m->acc[0] / an, m->acc[1] / an, m->acc[2] / an}, c[3];
        ts_cross(h, m->up, c);
        for (int i = 0; i < 3; i++) w[i] += MAN_KP * c[i];
    }
    ts_cross(m->up, w, u);                    // d(up)/dt = up x omega, in the body
    real n = 0.0;
    for (int i = 0; i < 3; i++) { m->up[i] += dt * u[i]; n += m->up[i] * m->up[i]; }
    n = sqrt(n) + 1e-9;
    for (int i = 0; i < 3; i++) m->up[i] /= n;
}

// the 26 manual inputs (rnn_policy.c computeObsManual); the waypoints: zero but the one-hot
static void man_obs(const TSMan *m, const real *x, const real *rpm_trim, const float *prev, float *o) {
    for (int i = 0; i < MAN_OBS; i++) o[i] = 0.0f;
    if (!m->acro) { o[MAN_HOT_WP] = 1.0f; return; }
    int j = 0;
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(m->g[i] / 5.0, -5.0, 5.0);
    for (int i = 0; i < 3; i++) o[j++] = (float)m->up[i];
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(m->acc[i] / TS_G, -4.0, 4.0);
    for (int s = 0; s < 2; s++) o[j++] = (float)((x[15 + s] - rpm_trim[s]) / 10000.0);
    for (int i = 0; i < 4; i++) o[j++] = prev[i];
    for (int i = 0; i < 3; i++) o[j++] = (float)(m->sp[i] / 5.0);
    j += 3;
    o[j++] = (float)((ts_clip(m->thr, 0.0, 1.0) - 0.5) * 2.0);
    o[j++] = 1.0f;
}

// the plant input of a (clipped) action (rnn_policy.c stepOutput, the acro branch)
static void man_input(const real *trim_u, real emax, const float *a, real thr, real *u) {
    for (int s = 0; s < 2; s++) u[s] = ts_clip(trim_u[s] + a[s] * MAN_EL, -emax, emax);
    const real c = TS_PWM_MIN + ts_clip(thr, 0.0, 1.0) * (1.0 - TS_PWM_MIN), d = 0.5 * (a[2] - a[3]) * MAN_DIFF;
    real r = c + d, l = c - d;
    const real hi = r > l ? r : l, lo = r < l ? r : l;
    if (hi > 1.0) { r -= hi - 1.0; l -= hi - 1.0; }
    else if (lo < TS_PWM_MIN) { r += TS_PWM_MIN - lo; l += TS_PWM_MIN - lo; }
    u[2] = ts_clip(r, TS_PWM_MIN, 1.0);
    u[3] = ts_clip(l, TS_PWM_MIN, 1.0);
}

// the acro reward of a control step (before its scale): each axis exp(-|e| / s) less a linear term, yaw
// weighted up, roll and pitch rp times theirs, ys and yl yaw's s and line; a cap on body rates beyond any command and on airspeed (docs 5m-2, 5m-3)
static real man_reward(const TSMan *m, const real *x, real rp, real yw, real ys, real yl, real *err) {
    const real w[3] = {rp, rp, yw}, s[3] = {1.0, 1.0, ys}, l[3] = {0.2, 0.2, yl};
    real r = 0.0;
    *err = 0.0;
    for (int i = 0; i < 3; i++) {
        const real e = fabs(x[10 + i] - m->sp[i]);
        *err += e / 3.0;
        r += w[i] / 7.0 * (exp(-e / s[i]) - l[i] * e);
    }
    const real om = sqrt(ts_dot(x + 10, x + 10)), V = sqrt(ts_dot(x + 3, x + 3));
    if (om > 10.0) r -= 0.3 * (om - 10.0);
    if (V > 12.0) r -= 0.05 * (V - 12.0);
    return r;
}
