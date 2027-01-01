// The tailsitter plant in C: a port of flap_simulation's sim/mpc/plant.py
// (Plant._step_impl, with sim/rl/env.py's Perturbed hooks) and the strip +
// vortex-lattice aero of sim/wing_jax.py (flow / _forces).  Everything that is
// constant per wing comes from the file written by sim/rl/puffer/export.py,
// evaluated there with the JAX expressions, so this file repeats only the
// per-state arithmetic.  Held to the JAX plant by sim/rl/puffer/check_c.py.
//
// Frames as the plant: world y up (gravity -y); body aero axes x nose, y right
// wing, z belly.  State (19): p v q(w,x,y,z) om servo(L,R deg) rpm(R,L)
// pwmf(R,L).  Input: servo command (L,R deg), PWM (R,L) already delayed.
#pragma once

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TS_NX 19
#define TS_NS_MAX 64
#define TS_NC_MAX 8
#define TS_NP_MAX (TS_NS_MAX * TS_NC_MAX)
#define TS_NREF_MAX 16384
#define TS_G 9.81
#define TS_PI 3.14159265358979323846
#define TS_D2R (TS_PI / 180.0)
#define TS_PWM_LPF_HZ 100.0

typedef double real;

typedef struct {
    int ns, nc, np;
    real rho, mu;
    real cgX, cgZ, motor_y, motor_x_aft, motor_z, prop_diameter, slipstream_dev;
    real cl_max_re_gain, cl_max_ceiling, flap_effectiveness, flap_stall_deg, flap_sat_deg;
    real flap_clmax_keep, flap_post_fade_deg, cd0_w, cdmax, parasite_cda;
    real body_side_cda, body_side_x, body_side_z;   // sideways (cross-flow) drag of the airframe: wing_jax.body_side_forces
    // plant
    real mass, I[3][3], arm[2][3], spin[2], yaw_scale, thrust_scale, servo_tau, servo_rate, emax;
    real kv, motor_r, motor_i0, Jp, D, ct[3], cp[3], Rb, I_av, vfull, esc_delay;
    real trim_x[TS_NX], trim_u[4], start_x[TS_NX];
    // strips
    real chord[TS_NS_MAX], right[TS_NS_MAX], lift[TS_NS_MAX], flap[TS_NS_MAX], k_len[TS_NS_MAX];
    real dA[TS_NS_MAX], in_wash[TS_NS_MAX], clmax_c[TS_NS_MAX], cd0[TS_NS_MAX];
    real lift_fwd0[TS_NS_MAX], mom_fwd0[TS_NS_MAX], lift_rev0[TS_NS_MAX], scale[TS_NS_MAX];
    real alpha_l0[TS_NS_MAX], flap_cd0[TS_NS_MAX], cm0[TS_NS_MAX], xl[TS_NS_MAX];
    real c_hat[TS_NS_MAX][3], n_hat[TS_NS_MAX][3], s_hat[TS_NS_MAX][3], c_flat[TS_NS_MAX][3];
    real z_down[TS_NS_MAX][3], r_c4[TS_NS_MAX][3], rf25[TS_NS_MAX][3], rf75[TS_NS_MAX][3];
    real w2d[TS_NS_MAX][TS_NC_MAX];
    // panels
    real theta0[TS_NP_MAX], flap_panel[TS_NP_MAX], P[TS_NP_MAX][3];
    real nrm0[TS_NP_MAX][3], tng0[TS_NP_MAX][3];   // panel normal at theta0, and d(normal)/d(theta)
    real la[TS_NP_MAX][3], ma[TS_NP_MAX][3], lb[TS_NP_MAX][3], mb[TS_NP_MAX][3];
    float *invT;           // np x np, transposed (column k contiguous): gam += invT[k] rhs[k]
    float *GT;             // ns x np, transposed G
    real *H;               // ns x ns
    // reference
    real ctrl_dt, lap_period;
    int n_ref;
    real *ref_pva;         // n_ref x 9
    real *ref_R;           // n_ref x 9 (row-major body -> world)
    real *ref_X;           // n_ref x 19
    real *ref_u;           // n_ref x 4: the planner's feedforward (elevon L, R deg; PWM R, L)
    // courses: 0 the lap above, then any from $TAILSITTER_COURSES (sim/rl/puffer/courses.py),
    // concatenated in the ref_* arrays (n_tot samples): course c's samples start at course_off[c]
    int n_courses, n_tot;
    real phi[9];           // the fitted force model (kx kz c_DV c_LV c_dT c_dV alpha0 cT mass), if the file has it
    int has_phi;
    real fmodel[33];       // the estimation force model (fit_force.py: 16 x, 16 z coefficients, cT), if the file has it
    int has_fmodel;
    int *course_off, *course_n;
    real *course_sx;       // n_courses x TS_NX: each course's start (the hover trim at its heading)
} TSModel;

// Per-episode parameter scales and disturbances (sim/rl/env.py Perturbed)
typedef struct {
    real mass, inertia[3], thrust, servo_tau, servo_rate, kv, motor_r, prop_inertia, elevon, bat_r, vfull;
    real wind[3], f_ext[3], m_ext[3];
    // sideslip model errors (ts_core.h TS_DR_SIDESLIP): the sideways drag area's scale, and extra yaw and
    // roll moments c q beta (m^3; beta the sideslip, q the dynamic pressure) -- 1, 0, 0 nominal
    real side_k, cn_beta, cl_beta;
    // rate-dynamics errors as flown (ts_core.h TS_DR_FLIGHT; the 2026-12-25 log): the elevons' roll / pitch
    // power scales, yaw per differential elevon (N m / deg / (m/s)^2), roll / pitch rate moments (N m s /
    // (m/s)) and pitch stiffness (N m / rad / (m/s)^2) added to the lattice's -- 1, 1, 0, 0, 0, 0 nominal
    real k_roll, k_pitch, n_da, l_p, m_q, m_al;
    // the elevons' recoil on the body (ts_core.h TS_DR_RECOIL; the 2027-01-01 log): when the elevons' rate changes the body's changes by
    // rec_q (pitch, both elevons) and rec_r (roll, half their difference) times as much, the way their lift turns it (angular momentum:
    // their mass behind the hinge and behind the CG over the body's inertia) -- 0, 0 nominal
    real rec_q, rec_r;
} TSPerturb;

// The model with an episode's parameters applied
typedef struct {
    const TSModel *m;
    real mass, I[3][3], Iinv[3][3], thrust_scale, servo_tau, servo_rate, kv, R, Jp, Rb, vfull, k_elev;
    real wind[3], f_ext[3], m_ext[3];
    real side_k, cn_beta, cl_beta;
    real k_roll, k_pitch, n_da, l_p, m_q, m_al;
    real rec_q, rec_r, el_v[2];      // (el_v: the elevons' rates now, deg/s, L R: a state, 0 at the episode's start)
} TSPlant;

// --- file ------------------------------------------------------------------------------

typedef struct { char name[64]; int n; double *data; } TSRec;

static int ts_read_records(const char *path, TSRec *recs, int max) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "tailsitter: cannot open %s\n", path); exit(1); }
    int k = 0, len;
    while (k < max && fread(&len, 4, 1, f) == 1) {
        if (len <= 0 || len >= 64) { fprintf(stderr, "tailsitter: bad record\n"); exit(1); }
        if (fread(recs[k].name, 1, len, f) != (size_t)len) exit(1);
        recs[k].name[len] = 0;
        if (fread(&recs[k].n, 4, 1, f) != 1) exit(1);
        recs[k].data = (double *)malloc(sizeof(double) * recs[k].n);
        if (fread(recs[k].data, 8, recs[k].n, f) != (size_t)recs[k].n) exit(1);
        k++;
    }
    fclose(f);
    return k;
}

static const double *ts_find(TSRec *recs, int nrec, const char *name, int n) {
    for (int i = 0; i < nrec; i++)
        if (strcmp(recs[i].name, name) == 0 && recs[i].n == n) return recs[i].data;
    return NULL;
}

static const double *ts_get(TSRec *recs, int nrec, const char *name, int n) {
    for (int i = 0; i < nrec; i++) {
        if (strcmp(recs[i].name, name) == 0) {
            if (n >= 0 && recs[i].n != n) {
                fprintf(stderr, "tailsitter: %s has %d values, expected %d\n", name, recs[i].n, n);
                exit(1);
            }
            return recs[i].data;
        }
    }
    fprintf(stderr, "tailsitter: record %s missing\n", name);
    exit(1);
}

#define TS_SC(field) m->field = ts_get(recs, nrec, #field, 1)[0]
#define TS_ARR(dst, name, cnt) memcpy((dst), ts_get(recs, nrec, name, (cnt)), sizeof(double) * (cnt))

// append the courses of a courses file (n_courses; c{i}_n_ref, c{i}_ref_pva, ...) to m's
// reference arrays; with no file, the one lap is course 0
static void ts_load_courses(TSModel *m, const char *path) {
    int nc = 0;
    TSRec *recs = NULL;
    int nrec = 0;
    if (path && path[0]) {
        recs = (TSRec *)calloc(65536, sizeof(TSRec));
        nrec = ts_read_records(path, recs, 65536);
        nc = (int)ts_get(recs, nrec, "n_courses", 1)[0];
    }
    m->n_courses = 1 + nc;
    m->course_off = (int *)malloc(sizeof(int) * m->n_courses);
    m->course_n = (int *)malloc(sizeof(int) * m->n_courses);
    m->course_sx = (real *)malloc(sizeof(real) * TS_NX * m->n_courses);
    m->course_off[0] = 0; m->course_n[0] = m->n_ref;
    for (int k = 0; k < TS_NX; k++) m->course_sx[k] = m->start_x[k];
    int tot = m->n_ref;
    char nm[64];
    for (int c = 0; c < nc; c++) {
        snprintf(nm, sizeof(nm), "c%d_n_ref", c);
        m->course_off[1 + c] = tot;
        m->course_n[1 + c] = (int)ts_get(recs, nrec, nm, 1)[0];
        tot += m->course_n[1 + c];
    }
    m->n_tot = tot;
    if (nc == 0) return;
    m->ref_pva = (real *)realloc(m->ref_pva, sizeof(real) * 9 * tot);
    m->ref_R = (real *)realloc(m->ref_R, sizeof(real) * 9 * tot);
    m->ref_X = (real *)realloc(m->ref_X, sizeof(real) * TS_NX * tot);
    m->ref_u = (real *)realloc(m->ref_u, sizeof(real) * 4 * tot);
    for (int c = 0; c < nc; c++) {
        const int o = m->course_off[1 + c], n = m->course_n[1 + c];
#define TS_CARR(dst, key, cnt) do { snprintf(nm, sizeof(nm), "c%d_" key, c); TS_ARR(dst, nm, cnt); } while (0)
        TS_CARR(m->ref_pva + 9 * (size_t)o, "ref_pva", 9 * n);
        TS_CARR(m->ref_R + 9 * (size_t)o, "ref_R", 9 * n);
        TS_CARR(m->ref_X + TS_NX * (size_t)o, "ref_X", TS_NX * n);
        TS_CARR(m->ref_u + 4 * (size_t)o, "ref_u", 4 * n);
        TS_CARR(m->course_sx + TS_NX * (size_t)(1 + c), "start_x", TS_NX);
#undef TS_CARR
    }
    for (int i = 0; i < nrec; i++) free(recs[i].data);
    free(recs);
}

static TSModel *ts_load(const char *path) {
    TSRec *recs = (TSRec *)calloc(256, sizeof(TSRec));
    int nrec = ts_read_records(path, recs, 256);
    TSModel *m = (TSModel *)calloc(1, sizeof(TSModel));
    m->ns = (int)ts_get(recs, nrec, "n_strip", 1)[0];
    m->nc = (int)ts_get(recs, nrec, "n_chord", 1)[0];
    m->np = m->ns * m->nc;
    if (m->ns > TS_NS_MAX || m->nc > TS_NC_MAX) { fprintf(stderr, "tailsitter: lattice too big\n"); exit(1); }
    int ns = m->ns, np = m->np;
    TS_SC(rho); TS_SC(mu); TS_SC(cgX); TS_SC(cgZ); TS_SC(motor_y); TS_SC(motor_x_aft); TS_SC(motor_z);
    TS_SC(prop_diameter); TS_SC(slipstream_dev); TS_SC(cl_max_re_gain); TS_SC(cl_max_ceiling);
    TS_SC(flap_effectiveness); TS_SC(flap_stall_deg); TS_SC(flap_sat_deg); TS_SC(flap_clmax_keep);
    TS_SC(flap_post_fade_deg); TS_SC(cd0_w); TS_SC(cdmax); TS_SC(parasite_cda);
    {   // optional (files exported before it have none: no sideways drag beyond the wing's skin friction)
        const double *b = ts_find(recs, nrec, "body_side_cda", 1), *bx = ts_find(recs, nrec, "body_side_x", 1),
                     *bz = ts_find(recs, nrec, "body_side_z", 1);
        m->body_side_cda = b ? b[0] : 0.0; m->body_side_x = bx ? bx[0] : 0.0; m->body_side_z = bz ? bz[0] : 0.0;
    }
    TS_SC(mass); TS_SC(yaw_scale); TS_SC(thrust_scale); TS_SC(servo_tau); TS_SC(servo_rate); TS_SC(emax);
    TS_SC(kv); TS_SC(motor_r); TS_SC(motor_i0); TS_SC(Jp); TS_SC(D); TS_SC(Rb); TS_SC(I_av); TS_SC(vfull);
    TS_SC(esc_delay); TS_SC(ctrl_dt); TS_SC(lap_period);
    TS_ARR(m->I, "inertia", 9); TS_ARR(m->arm, "arm", 6); TS_ARR(m->spin, "spin", 2);
    TS_ARR(m->ct, "ct", 3); TS_ARR(m->cp, "cp", 3);
    TS_ARR(m->trim_x, "trim_x", TS_NX); TS_ARR(m->trim_u, "trim_u", 4); TS_ARR(m->start_x, "start_x", TS_NX);
#define TS_S1(f) TS_ARR(m->f, "s_" #f, ns)
#define TS_S3(f) TS_ARR(m->f, "s_" #f, 3 * ns)
    TS_S1(chord); TS_S1(right); TS_S1(lift); TS_S1(flap); TS_S1(k_len); TS_S1(dA); TS_S1(in_wash);
    TS_S1(clmax_c); TS_S1(cd0); TS_S1(lift_fwd0); TS_S1(mom_fwd0); TS_S1(lift_rev0); TS_S1(scale);
    TS_S1(alpha_l0); TS_S1(flap_cd0); TS_S1(cm0); TS_S1(xl);
    TS_S3(c_hat); TS_S3(n_hat); TS_S3(s_hat); TS_S3(c_flat); TS_S3(z_down); TS_S3(r_c4); TS_S3(rf25); TS_S3(rf75);
    const double *w2d = ts_get(recs, nrec, "s_w2d", ns * m->nc);
    for (int i = 0; i < ns; i++) for (int k = 0; k < m->nc; k++) m->w2d[i][k] = w2d[i * m->nc + k];
    TS_ARR(m->theta0, "p_theta0", np); TS_ARR(m->flap_panel, "p_flap_panel", np);
    TS_ARR(m->P, "p_P", 3 * np); TS_ARR(m->la, "p_la", 3 * np); TS_ARR(m->ma, "p_ma", 3 * np);
    TS_ARR(m->lb, "p_lb", 3 * np); TS_ARR(m->mb, "p_mb", 3 * np);
    for (int k = 0; k < np; k++) {
        int i = k / m->nc;
        real st = sin(m->theta0[k]), ct = cos(m->theta0[k]);
        for (int a = 0; a < 3; a++) {
            m->nrm0[k][a] = m->c_flat[i][a] * st + m->z_down[i][a] * ct;
            m->tng0[k][a] = m->c_flat[i][a] * ct - m->z_down[i][a] * st;
        }
    }
    const double *inv = ts_get(recs, nrec, "m_inv", np * np);
    m->invT = (float *)aligned_alloc(64, sizeof(float) * np * np + 64);
    for (int r = 0; r < np; r++)
        for (int k = 0; k < np; k++) m->invT[(size_t)k * np + r] = (float)inv[(size_t)r * np + k];
    m->H = (real *)malloc(sizeof(real) * ns * ns); TS_ARR(m->H, "m_H", ns * ns);
    const double *G = ts_get(recs, nrec, "m_G", np * ns);
    m->GT = (float *)aligned_alloc(64, sizeof(float) * np * ns + 64);
    for (int k = 0; k < np; k++)
        for (int j = 0; j < ns; j++) m->GT[(size_t)j * np + k] = (float)G[(size_t)k * ns + j];
    m->n_ref = (int)ts_get(recs, nrec, "n_ref", 1)[0];
    m->ref_pva = (real *)malloc(sizeof(real) * 9 * m->n_ref); TS_ARR(m->ref_pva, "ref_pva", 9 * m->n_ref);
    m->ref_R = (real *)malloc(sizeof(real) * 9 * m->n_ref); TS_ARR(m->ref_R, "ref_R", 9 * m->n_ref);
    m->ref_X = (real *)malloc(sizeof(real) * TS_NX * m->n_ref); TS_ARR(m->ref_X, "ref_X", TS_NX * m->n_ref);
    m->ref_u = (real *)malloc(sizeof(real) * 4 * m->n_ref); TS_ARR(m->ref_u, "ref_u", 4 * m->n_ref);
    {
        const double *ph = ts_find(recs, nrec, "phi", 9);
        m->has_phi = ph != NULL;
        for (int i = 0; i < 9; i++) m->phi[i] = ph ? (real)ph[i] : 0;
        const double *fm = ts_find(recs, nrec, "fmodel", 33);
        m->has_fmodel = fm != NULL;
        for (int i = 0; i < 33; i++) m->fmodel[i] = fm ? (real)fm[i] : 0;
    }
    for (int i = 0; i < nrec; i++) free(recs[i].data);
    free(recs);
    ts_load_courses(m, getenv("TAILSITTER_COURSES"));
    return m;
}

// --- small vector helpers -----------------------------------------------------------

static inline void ts_cross(const real a[3], const real b[3], real o[3]) {
    real x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    o[0] = x; o[1] = y; o[2] = z;
}
static inline real ts_dot(const real a[3], const real b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline real ts_clip(real v, real lo, real hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline void ts_qrot(const real q[4], real R[3][3]) {
    real w = q[0], x = q[1], y = q[2], z = q[3];
    R[0][0] = 1 - 2 * (y * y + z * z); R[0][1] = 2 * (x * y - w * z); R[0][2] = 2 * (x * z + w * y);
    R[1][0] = 2 * (x * y + w * z); R[1][1] = 1 - 2 * (x * x + z * z); R[1][2] = 2 * (y * z - w * x);
    R[2][0] = 2 * (x * z - w * y); R[2][1] = 2 * (y * z + w * x); R[2][2] = 1 - 2 * (x * x + y * y);
}

static inline void ts_qmul(const real a[4], const real b[4], real o[4]) {
    real w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    real x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    real y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    real z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}

static void ts_inv3(const real A[3][3], real B[3][3]) {
    real det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
             + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    real id = 1.0 / det;
    B[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) * id;
    B[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * id;
    B[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * id;
    B[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) * id;
    B[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * id;
    B[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * id;
    B[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) * id;
    B[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * id;
    B[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * id;
}

// --- the episode's plant -------------------------------------------------------------

static void ts_plant_init(TSPlant *p, const TSModel *m, const TSPerturb *d) {
    p->m = m;
    p->mass = m->mass * d->mass;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) p->I[i][j] = m->I[i][j] * sqrt(d->inertia[i]) * sqrt(d->inertia[j]);
    ts_inv3(p->I, p->Iinv);
    p->thrust_scale = m->thrust_scale * d->thrust;
    p->servo_tau = m->servo_tau * d->servo_tau;
    p->servo_rate = m->servo_rate * d->servo_rate;
    p->kv = m->kv * d->kv;
    p->R = m->motor_r * d->motor_r;
    p->Jp = m->Jp * d->prop_inertia;
    p->Rb = m->Rb * d->bat_r;
    p->vfull = d->vfull;
    p->k_elev = d->elevon;
    for (int i = 0; i < 3; i++) { p->wind[i] = d->wind[i]; p->f_ext[i] = d->f_ext[i]; p->m_ext[i] = d->m_ext[i]; }
    p->side_k = d->side_k; p->cn_beta = d->cn_beta; p->cl_beta = d->cl_beta;
    p->k_roll = d->k_roll; p->k_pitch = d->k_pitch; p->n_da = d->n_da;
    p->l_p = d->l_p; p->m_q = d->m_q; p->m_al = d->m_al;
    p->rec_q = d->rec_q; p->rec_r = d->rec_r; p->el_v[0] = p->el_v[1] = 0.0;
}

static void ts_perturb_nominal(const TSModel *m, TSPerturb *d) {
    memset(d, 0, sizeof(*d));
    d->mass = d->thrust = d->servo_tau = d->servo_rate = d->kv = d->motor_r = d->prop_inertia = 1.0;
    d->elevon = d->bat_r = 1.0;
    d->inertia[0] = d->inertia[1] = d->inertia[2] = 1.0;
    d->vfull = m->vfull;
    d->side_k = 1.0;
    d->k_roll = d->k_pitch = 1.0;
}

static inline real ts_vbat(const TSPlant *p, const real pwm[2], const real rpm[2]) {
    real d0 = ts_clip(pwm[0], 0, 1), d1 = ts_clip(pwm[1], 0, 1);
    real e0 = rpm[0] / p->kv, e1 = rpm[1] / p->kv;
    real num = p->vfull + p->Rb * (d0 * e0 + d1 * e1) / p->R - p->Rb * p->m->I_av;
    real den = 1.0 + p->Rb * (d0 * d0 + d1 * d1) / p->R;
    real v = num / den;
    return v > 1.0 ? v : 1.0;
}

static inline void ts_prop(const TSPlant *p, real rpm, real vax, real *T, real *Q, real *dQ) {
    const TSModel *m = p->m;
    real n = rpm / 60.0, vd = vax / m->D, D4 = m->D * m->D * m->D * m->D;
    *T = m->rho * D4 * (m->ct[0] * n * n + m->ct[1] * n * vd + m->ct[2] * vd * vd) * p->thrust_scale;
    real qk = m->rho * D4 * m->D / (2 * TS_PI) * p->thrust_scale;
    *Q = qk * (m->cp[0] * n * n + m->cp[1] * n * vd + m->cp[2] * vd * vd);
    *dQ = qk * (2 * m->cp[0] * n + m->cp[1] * vd) / 60.0;
}

static inline real ts_motor_torque(const TSPlant *p, real volts, real rpm) {
    real nm = 8.3 / p->kv;
    return (volts - rpm / p->kv) / p->R * nm - p->m->motor_i0 * nm * tanh(rpm / 50.0);
}

// --- aero (wing_jax.forces_moments, one elevon pair, no fins) -------------------------

static inline real ts_flap_fade(const TSModel *m, real a_curve, real a_s) {
    return ts_clip(1.0 - (fabs(a_curve) - a_s) / (m->flap_post_fade_deg * TS_D2R), 0.0, 1.0);
}

// The airframe moving along its span (sideslip): cross-flow drag on the side the body and the wing's
// cut tips present, -0.5 rho |v_y| v_y body_side_cda, at (body_side_x fwd of the CG, 0, body_side_z
// below it) -- the strips' spanwise flow gets only skin friction (wing_jax.body_side_forces)
static inline void ts_body_side(const TSModel *m, const real vel[3], const real om[3], real F[3], real M[3]) {
    const real r[3] = {m->body_side_x, 0.0, m->body_side_z};
    real c[3];
    ts_cross(om, r, c);
    const real vy = vel[1] + c[1];
    const real f[3] = {0.0, -0.5 * m->rho * fabs(vy) * vy * m->body_side_cda, 0.0};
    real t[3];
    ts_cross(r, f, t);
    for (int a = 0; a < 3; a++) { F[a] += f[a]; M[a] += t[a]; }
}

static void ts_aero(const TSModel *m, const real vel[3], const real om[3], const real elev[2],
                    const real thr[2], real F[3], real M[3]) {
    int ns = m->ns, nc = m->nc, np = m->np;
    real rho = m->rho;
    real disk = 0.25 * TS_PI * m->prop_diameter * m->prop_diameter;
    // _frame
    real un[TS_NS_MAX], wn[TS_NS_MAX], vs[TS_NS_MAX], v2[TS_NS_MAX], vn[TS_NS_MAX], a_q[TS_NS_MAX];
    real washx[TS_NS_MAX];
    int rev[TS_NS_MAX];
    for (int i = 0; i < ns; i++) {
        real v[3];
        ts_cross(om, m->r_c4[i], v);
        v[0] += vel[0]; v[1] += vel[1]; v[2] += vel[2];
        real thrust = m->right[i] > 0.5 ? thr[0] : thr[1];
        real hv = 0.5 * v[0];
        real tpos = thrust > 0 ? thrust : 0.0;
        real wash = -hv + sqrt(hv * hv + tpos / (2.0 * rho * disk));
        washx[i] = m->in_wash[i] * m->slipstream_dev * 2.0 * wash;
        v[0] += washx[i];
        un[i] = ts_dot(v, m->c_hat[i]);
        wn[i] = ts_dot(v, m->n_hat[i]);
        vs[i] = ts_dot(v, m->s_hat[i]);
        v2[i] = un[i] * un[i] + wn[i] * wn[i];
        vn[i] = sqrt(v2[i]);
        rev[i] = un[i] < 0.0;
        real arm[3] = {-0.5 * m->chord[i], 0.0, 0.0}, dv[3];
        ts_cross(om, arm, dv);
        a_q[i] = rev[i] ? 0.0 : ts_dot(dv, m->n_hat[i]) / (vn[i] > 0.5 ? vn[i] : 0.5);
    }
    static __thread real vp[TS_NP_MAX][3];
    for (int k = 0; k < np; k++) {
        real c[3];
        ts_cross(om, m->P[k], c);
        vp[k][0] = vel[0] + c[0] + washx[k / nc];
        vp[k][1] = vel[1] + c[1];
        vp[k][2] = vel[2] + c[2];
    }
    // flow
    real alpha[TS_NS_MAX], clmax[TS_NS_MAX], vfl[TS_NS_MAX], a_s[TS_NS_MAX], g2a[TS_NS_MAX];
    real shift[TS_NS_MAX], kf[TS_NS_MAX], flap_m[TS_NS_MAX], flap_cd[TS_NS_MAX], d_eff[TS_NS_MAX];
    real wid = m->flap_sat_deg - m->flap_stall_deg;
    real eff_s[2], delta_s[2], sd2_s[2];
    for (int side = 0; side < 2; side++) {
        real deg = elev[side];
        real adeg = fabs(deg);
        real excess = adeg - m->flap_stall_deg;
        real lost = 0.0;
        if (excess > 0) lost = excess - wid * (1.0 - exp(-excess / wid));
        eff_s[side] = m->flap_effectiveness * (1.0 - lost / (adeg > m->flap_stall_deg ? adeg : m->flap_stall_deg));
        delta_s[side] = deg * TS_D2R;
        real sd = sin(delta_s[side]);
        sd2_s[side] = sd * sd;
    }
    for (int i = 0; i < ns; i++) {
        alpha[i] = rev[i] ? atan2(wn[i], -un[i]) : atan2(wn[i], un[i]);
        real re = rho * vn[i] * m->chord[i] / m->mu;
        clmax[i] = ts_clip(m->clmax_c[i] + m->cl_max_re_gain * log(re > 1e3 ? re : 1e3), 0.2, m->cl_max_ceiling);
        vfl[i] = vn[i] > 0.5 ? vn[i] : 0.5;
        a_s[i] = clmax[i] / (2.0 * TS_PI);
        g2a[i] = m->k_len[i] / (TS_PI * vfl[i] * m->chord[i]);
        int side = m->right[i] > 0.5 ? 1 : 0;
        real eff = eff_s[side], delta = delta_s[side];
        real fls = (rev[i] ? m->lift_rev0[i] : m->lift_fwd0[i]) * eff;
        real fms = rev[i] ? 0.0 : m->mom_fwd0[i] * eff;
        fls *= m->flap[i] * m->scale[i];
        fms *= m->flap[i] * m->scale[i];
        real al0 = rev[i] ? 0.0 : m->alpha_l0[i];
        shift[i] = fls * delta / (2.0 * TS_PI) - al0 + a_q[i];
        kf[i] = rev[i] ? 0.0 : m->flap_clmax_keep * fls * delta / (2.0 * TS_PI);
        flap_m[i] = fms * delta;
        flap_cd[i] = rev[i] ? 0.0 : m->flap_cd0[i] * sd2_s[side];
        d_eff[i] = m->flap[i] * eff * m->scale[i] * delta;
    }
    static __thread float rhs[TS_NP_MAX];
    static __thread real gam[TS_NP_MAX];
    real sde[TS_NS_MAX], cde[TS_NS_MAX];
    for (int i = 0; i < ns; i++) {
        if (d_eff[i] != 0.0) { sde[i] = sin(d_eff[i]); cde[i] = cos(d_eff[i]); } else { sde[i] = 0.0; cde[i] = 1.0; }
    }
    for (int k = 0; k < np; k++) {
        int i = k / nc;
        if (m->flap_panel[k] > 0.5 && sde[i] != 0.0) {
            // the panel turned by d_eff: n(theta0 + d) = n0 cos d + t0 sin d
            real nrm[3] = {m->nrm0[k][0] * cde[i] + m->tng0[k][0] * sde[i],
                           m->nrm0[k][1] * cde[i] + m->tng0[k][1] * sde[i],
                           m->nrm0[k][2] * cde[i] + m->tng0[k][2] * sde[i]};
            rhs[k] = (float)ts_dot(vp[k], nrm);
        } else {
            rhs[k] = (float)ts_dot(vp[k], m->nrm0[k]);
        }
    }
    // gam_lin = inv @ rhs, as a sum of columns (vectorizes without reassociation)
    static __thread float gamf[TS_NP_MAX];
    for (int r = 0; r < np; r++) gamf[r] = 0.0f;
    for (int k = 0; k < np; k++) {
        const float *col = m->invT + (size_t)k * np;
        float rk = rhs[k];
        if (rk == 0.0f) continue;
        for (int r = 0; r < np; r++) gamf[r] += col[r] * rk;
    }
    for (int r = 0; r < np; r++) gam[r] = gamf[r];
    real gam0[TS_NS_MAX], a2d[TS_NS_MAX], dal[TS_NS_MAX], a_ind[TS_NS_MAX], vdal[TS_NS_MAX];
    for (int i = 0; i < ns; i++) {
        real g = 0, a = 0;
        for (int k = 0; k < nc; k++) { g += gam[i * nc + k]; a += rhs[i * nc + k] * m->w2d[i][k]; }
        gam0[i] = g;
        a2d[i] = a / (TS_PI * vfl[i]);
        real a_c = alpha[i] + shift[i] - kf[i];
        real kept = rev[i] ? 0.0 : m->lift[i] * (ts_clip(a_c, -a_s[i], a_s[i]) + kf[i] * ts_flap_fade(m, a_c, a_s[i]));
        dal[i] = a2d[i] - kept;
        vdal[i] = vfl[i] * dal[i];
    }
    for (int i = 0; i < ns; i++) {
        real h = 0;
        for (int j = 0; j < ns; j++) h += m->H[i * ns + j] * vdal[j];
        real a3d = (gam0[i] - h) * g2a[i];
        a_ind[i] = rev[i] ? 0.0 : (a2d[i] - dal[i]) - a3d;
    }
    for (int r = 0; r < np; r++) gamf[r] = 0.0f;
    for (int j = 0; j < ns; j++) {
        const float *col = m->GT + (size_t)j * np;
        float vj = (float)vdal[j];
        if (vj == 0.0f) continue;
        for (int r = 0; r < np; r++) gamf[r] += col[r] * vj;
    }
    for (int k = 0; k < np; k++) gam[k] -= gamf[k];
    // _forces
    F[0] = F[1] = F[2] = 0.0;
    M[0] = M[1] = M[2] = 0.0;
    real My = 0.0;
    for (int i = 0; i < ns; i++) {
        real a_flow = alpha[i] - a_ind[i];
        real a_c = a_flow + shift[i] - kf[i];
        // section_cl_cd
        real sgn = a_c >= 0.0 ? 1.0 : -1.0, aa = fabs(a_c), as = a_s[i], cm_ = m->cdmax;
        real cl, cd;
        if (aa <= as) {
            cl = 2.0 * TS_PI * a_c;
            cd = m->cd0[i];
        } else {
            real sa = sin(as), ca = cos(as);
            real a2 = (clmax[i] - cm_ * sa * ca) * sa / (ca * ca);
            real sp = sin(aa), cp = cos(aa);
            cl = sgn * (0.5 * cm_ * sin(2.0 * aa) + a2 * cp * cp / (sp > 1e-6 ? sp : 1e-6));
            real s2 = sp * sp, s2s = sa * sa, den = 1.0 - s2s;
            cd = m->cd0[i] + (cm_ - m->cd0[i]) * (s2 - s2s) / (den > 1e-6 ? den : 1e-6);
            if (cd < 0) cd = 0;
        }
        cl += 2.0 * TS_PI * kf[i] * ts_flap_fade(m, a_c, as);
        cl *= m->lift[i];
        cd += flap_cd[i];
        real cm = rev[i] ? 0.0 : (m->cm0[i] - 0.25 * TS_PI * a_q[i] + flap_m[i]) * m->lift[i];
        real qd = 0.5 * rho * v2[i], dA = m->dA[i];
        real sa = sin(a_flow), ca = cos(a_flow), xs = rev[i] ? -1.0 : 1.0;
        real fl = qd * dA * cl, fd = qd * dA * cd;
        real fspan = -0.5 * rho * fabs(vs[i]) * vs[i] * 0.5 * m->cd0_w * dA;
        real f_l[3], f_d[3];
        for (int a = 0; a < 3; a++) {
            real fdir = m->c_hat[i][a] * (sa * xs) - m->n_hat[i][a] * ca;
            real ddir = -m->c_hat[i][a] * (ca * xs) - m->n_hat[i][a] * sa;
            f_l[a] = fdir * fl;
            f_d[a] = ddir * fd + m->s_hat[i][a] * fspan;
            F[a] += f_l[a] + f_d[a];
        }
        const real *rf = rev[i] ? m->rf75[i] : m->rf25[i];
        real rl[3] = {rev[i] ? rf[0] : m->xl[i], rf[1], rf[2]};
        real t1[3], t2[3];
        ts_cross(rl, f_l, t1);
        ts_cross(rf, f_d, t2);
        M[0] += t1[0] + t2[0]; M[1] += t1[1] + t2[1]; M[2] += t1[2] + t2[2];
        My += qd * m->chord[i] * dA * cm;
    }
    M[1] += My;
    // trailing legs: rho (-vp) x (gam dl)
    for (int k = 0; k < np; k++) {
        real air[3] = {-vp[k][0], -vp[k][1], -vp[k][2]};
        for (int leg = 0; leg < 2; leg++) {
            const real *dl = leg ? m->lb[k] : m->la[k];
            const real *mid = leg ? m->mb[k] : m->ma[k];
            real gdl[3] = {gam[k] * dl[0], gam[k] * dl[1], gam[k] * dl[2]}, fl[3], t[3];
            ts_cross(air, gdl, fl);
            fl[0] *= rho; fl[1] *= rho; fl[2] *= rho;
            ts_cross(mid, fl, t);
            for (int a = 0; a < 3; a++) { F[a] += fl[a]; M[a] += t[a]; }
        }
    }
    real sp = sqrt(ts_dot(vel, vel));
    for (int a = 0; a < 3; a++) F[a] -= 0.5 * rho * sp * vel[a] * m->parasite_cda;
    ts_body_side(m, vel, om, F, M);
    real mx = m->cgX - m->motor_x_aft;
    for (int i = 0; i < 2; i++) {
        real side = i == 0 ? 1.0 : -1.0;
        real r[3] = {mx, side * m->motor_y, m->motor_z + m->cgZ}, ft[3] = {thr[i], 0, 0}, t[3];
        F[0] += thr[i];
        ts_cross(r, ft, t);
        M[0] += t[0]; M[1] += t[1]; M[2] += t[2];
    }
}

#ifdef TS_AERO_MLP_CPU
#include "aero_mlp.h"
#endif
// --- loads / accel / step (Plant + Perturbed) -----------------------------------------

typedef struct { real T[2], thr[2], Q[2], dQ[2], F[3], M[3], R[3][3], vb[3]; } TSLoads;

// ts_accel in two halves around the aero (the GPU runs ts_aero across a warp):
// the airflow, prop loads and the aero's inputs; then moments and accelerations
static void ts_accel_pre(const TSPlant *p, const real *x, TSLoads *L, real vel[3], real el[2]) {
    const TSModel *m = p->m;
    const real *q = x + 6, *om = x + 10, *rpm = x + 15;
    ts_qrot(q, L->R);
    real va[3] = {x[3] - p->wind[0], x[4] - p->wind[1], x[5] - p->wind[2]};
    for (int i = 0; i < 3; i++) L->vb[i] = L->R[0][i] * va[0] + L->R[1][i] * va[1] + L->R[2][i] * va[2];
    for (int s = 0; s < 2; s++) {
        real c[3];
        ts_cross(om, m->arm[s], c);
        ts_prop(p, rpm[s], L->vb[0] + c[0], &L->T[s], &L->Q[s], &L->dQ[s]);
    }
    real tm = 0.5 * (L->T[0] + L->T[1]), tsd = 0.5 * m->yaw_scale * (L->T[0] - L->T[1]);
    L->thr[0] = tm + tsd; L->thr[1] = tm - tsd;
    vel[0] = L->vb[0] + 1e-5; vel[1] = L->vb[1]; vel[2] = L->vb[2];
    el[0] = x[13] * p->k_elev; el[1] = x[14] * p->k_elev;
}

// an elevon's effective deflection (deg): the lattice's flap stall (30 deg) and saturation (45 deg)
static inline real ts_el_eff(real deg) {
    const real a = fabs(deg);
    if (a <= 30.0) return deg;
    const real e = 30.0 + 15.0 * (1.0 - exp(-(a - 30.0) / 15.0));
    return deg < 0.0 ? -e : e;
}

static void ts_accel_post(const TSPlant *p, const real *x, const real mt[2], real a[3], real wd[3], const TSLoads *L) {
    const TSModel *m = p->m;
    const real *om = x + 10, *rpm = x + 15;
    real Mx[3] = {L->M[0], L->M[1], L->M[2]}, Fb[3] = {L->F[0], L->F[1], L->F[2]};
    Mx[0] += -m->spin[0] * mt[0] - m->spin[1] * mt[1];
    // the episode's sideslip model errors (nominal: none): the sideways drag scaled, yaw and roll per sideslip
    {
        const real *vb = L->vb, sp2 = ts_dot(vb, vb);
        Fb[1] -= (p->side_k - 1.0) * 0.5 * m->rho * fabs(vb[1]) * vb[1] * m->body_side_cda;
        if (sp2 > 1.0) {
            const real sp = sqrt(sp2), q = 0.5 * m->rho * sp2, beta = asin(ts_clip(vb[1] / sp, -1, 1));
            Mx[0] += p->cl_beta * q * beta;
            Mx[2] += p->cn_beta * q * beta;
        }
    }
    // the rate dynamics' errors.  The elevons' moments (N m / deg) are the lattice's own, fitted over
    // 0-16 m/s, alpha 0-12 deg, 0-0.9 N a side: a V^2 + b T + c V sqrt(T)
    {
        const real u = L->vb[0] > 0.0 ? L->vb[0] : 0.0, u2 = u * u;
        real T = 0.5 * (L->T[0] + L->T[1]);
        if (T < 0.0) T = 0.0;
        const real us = u * sqrt(T), eL = ts_el_eff(x[13] * p->k_elev), eR = ts_el_eff(x[14] * p->k_elev);
        const real dif = 0.5 * (eL - eR), sym = 0.5 * (eL + eR);
        Mx[0] += (p->k_roll - 1.0) * (0.00000931298 * u2 + 0.000853514 * T + 0.0000748446 * us) * dif;
        Mx[1] -= (p->k_pitch - 1.0) * (0.00000213201 * u2 + 0.000201688 * T + 0.00000690532 * us) * sym;
        Mx[2] += p->n_da * u2 * dif;
        Mx[0] += p->l_p * u * om[0];
        Mx[1] += p->m_q * u * om[1];
        Mx[1] += p->m_al * u2 * ts_clip(atan2(L->vb[2], u + 0.5), -0.35, 0.35);
    }
    real Lh = p->Jp * (m->spin[0] * rpm[0] + m->spin[1] * rpm[1]) * 2 * TS_PI / 60.0;
    real hv[3] = {Lh, 0, 0}, c[3];
    ts_cross(om, hv, c);
    for (int i = 0; i < 3; i++) Mx[i] -= c[i];
    for (int i = 0; i < 3; i++)
        a[i] = (L->R[i][0] * Fb[0] + L->R[i][1] * Fb[1] + L->R[i][2] * Fb[2] + p->f_ext[i]) / p->mass;
    a[1] -= TS_G;
    real Iom[3], gy[3];
    for (int i = 0; i < 3; i++) Iom[i] = p->I[i][0] * om[0] + p->I[i][1] * om[1] + p->I[i][2] * om[2];
    ts_cross(om, Iom, gy);
    for (int i = 0; i < 3; i++) Mx[i] = Mx[i] - gy[i] + p->m_ext[i];
    for (int i = 0; i < 3; i++) wd[i] = p->Iinv[i][0] * Mx[0] + p->Iinv[i][1] * Mx[1] + p->Iinv[i][2] * Mx[2];
}

static void ts_accel(const TSPlant *p, const real *x, const real mt[2], real a[3], real wd[3], TSLoads *L) {
    real vel[3], el[2];
    ts_accel_pre(p, x, L, vel, el);
#ifdef TS_AERO_MLP_CPU       // the evaluators' quick version: the fitted network (aero_mlp.h), as in training
    ts_aero_mlp(p->m, vel, x + 10, el, L->thr, L->F, L->M);
#else
    ts_aero(p->m, vel, x + 10, el, L->thr, L->F, L->M);
#endif
    ts_accel_post(p, x, mt, a, wd, L);
}

#define TS_EL_TAU 0.002      // an elevon's own speed builds up over this (s)
// One TailsitterPhysics::updatePhysics: u = servo cmd (L,R deg), PWM (R,L) the ESC sees now.
// ts_step in two halves around ts_accel: servos, ESC filter, pack and motor
// torque; then the rpm and the rigid body
static void ts_step_pre(TSPlant *p, real *x, const real u[4], real dt, real mt[2], real pwmf[2]) {
    const TSModel *m = p->m;
    real emax = m->emax;
    real pwm[2] = {ts_clip(u[2], 0, 1), ts_clip(u[3], 0, 1)}, dv[2];
    for (int s = 0; s < 2; s++) {
        real cmd = ts_clip(u[s], -emax, emax);
        real rate = ts_clip((cmd - x[13 + s]) / p->servo_tau, -p->servo_rate, p->servo_rate), el0 = x[13 + s];
        x[13 + s] = ts_clip(x[13 + s] + rate * dt, -emax, emax);
        dv[s] = ((x[13 + s] - el0) / dt - p->el_v[s]) * (1.0 - exp(-dt / TS_EL_TAU)); p->el_v[s] += dv[s];
    }
    // the recoil (the lift of both elevons down pitches the nose down, a negative rate; of the left one alone, rolls to the right)
    x[11] -= p->rec_q * (dv[0] + dv[1]) * (0.5 * TS_PI / 180.0);
    x[10] += p->rec_r * (dv[0] - dv[1]) * (0.5 * TS_PI / 180.0);
    real e = 1.0 - exp(-dt * 2 * TS_PI * TS_PWM_LPF_HZ);
    pwmf[0] = x[17] + (pwm[0] - x[17]) * e;
    pwmf[1] = x[18] + (pwm[1] - x[18]) * e;
    real vb = ts_vbat(p, pwmf, x + 15);
    mt[0] = ts_motor_torque(p, pwmf[0] * vb, x[15]);
    mt[1] = ts_motor_torque(p, pwmf[1] * vb, x[16]);
}

static void ts_step_post(const TSPlant *p, real *x, const real mt[2], const real pwmf[2], const TSLoads *L,
                         const real a[3], const real wd[3], real dt) {
    real kM = 8.3 / (p->kv * p->kv * p->R);
    real rpn = 60.0 / (2 * TS_PI) / p->Jp;
    for (int s = 0; s < 2; s++) {
        real k = kM + L->dQ[s];
        if (k < 0) k = 0;
        x[15 + s] += (mt[s] - L->Q[s]) * rpn * dt / (1.0 + rpn * k * dt);
    }
    for (int i = 0; i < 3; i++) { x[3 + i] += a[i] * dt; x[10 + i] += wd[i] * dt; }
    real *q = x + 6, wq[4] = {0, x[10], x[11], x[12]}, qd[4];
    ts_qmul(q, wq, qd);
    for (int i = 0; i < 4; i++) q[i] += 0.5 * dt * qd[i];
    real qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int i = 0; i < 4; i++) q[i] /= qn;
    for (int i = 0; i < 3; i++) x[i] += x[3 + i] * dt;
    x[17] = pwmf[0]; x[18] = pwmf[1];
}

static void ts_step(TSPlant *p, real *x, const real u[4], real dt) {
    real mt[2], pwmf[2], a[3], wd[3];
    TSLoads L;
    ts_step_pre(p, x, u, dt, mt, pwmf);
    ts_accel(p, x, mt, a, wd, &L);
    ts_step_post(p, x, mt, pwmf, &L, a, wd, dt);
}
