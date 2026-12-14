// Waypoint (gate) view of the tailsitter lap: the 4.0 waypoint env's
// (ocean/tailsitter_wp) gates, crossing test and student observation, for
// distilling the tracking policy into a policy that sees only the next WP_K
// gates (no reference trajectory).  The gates are tailsitter.dat's
// (export.py: n_wp, wp, wp_dir, wp_t, wp_v): positions, plane normals, the
// planned lap's time at each and its nominal speed into each.
#pragma once

#include "plant.h"

#define WP_K 3
// (ablations, compile flags) WP_NOSPEED: no nominal speed per gate in the observation;
// WP_HOLD_END: a hover-to-hover course -- past its last gate (the finish) the next gates are the
// finish again (the observation's later slots repeat it) and the gate stays there, no second lap
#ifdef WP_NOSPEED
#define WP_GATE_OBS 6
#else
#define WP_GATE_OBS 7
#endif
#define WP_OBS (WP_GATE_OBS * WP_K + 21)
// ... and the INS's wind estimate (body, /5 m/s); WP_FINE: then the next gate's offset again, fine,
// tanh(body offset / 2 m) (the PufferLib drone's two-scale target: /10 m resolves a hover badly)
#ifdef WP_FINE
#define WP_FINE_N 3
#else
#define WP_FINE_N 0
#endif
#define WP_OBS_WIND (WP_OBS + 3 + WP_FINE_N)
#define WP_MAX 64

typedef struct {
    int n;                  // waypoints (the last on the first: the start/finish)
    real p[WP_MAX][3], nrm[WP_MAX][3], t[WP_MAX], v[WP_MAX];
    int hold;               // 1: a hover-to-hover course -- past its last gate (the finish) the next gates are the
                            // finish again and the gate stays there (WP_HOLD_END does it for every course); 0: a loop
} WPSet;

// the gates of tailsitter.dat (prefix "") or of a courses file's course i (prefix "c<i>_")
static WPSet *wp_load_prefix(TSRec *recs, int nrec, const char *pre) {
    char k[5][64];
    const char *nm[5] = {"n_wp", "wp", "wp_dir", "wp_t", "wp_v"};
    for (int i = 0; i < 5; i++) snprintf(k[i], 64, "%s%s", pre, nm[i]);
    WPSet *w = (WPSet *)calloc(1, sizeof(WPSet));
    w->n = (int)ts_get(recs, nrec, k[0], 1)[0];
    const double *p = ts_get(recs, nrec, k[1], 3 * w->n), *d = ts_get(recs, nrec, k[2], 3 * w->n);
    const double *t = ts_get(recs, nrec, k[3], w->n), *vv = ts_get(recs, nrec, k[4], w->n);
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
        if (nv < 1e-6) {
            // the neighbours coincide (a course that leaves and returns through the
            // same point): the direction of arrival
            int ip = i == 0 ? n - 2 : i - 1;
            for (int a = 0; a < 3; a++) v[a] = w->p[i][a] - w->p[ip][a];
            nv = sqrt(ts_dot(v, v)) + 1e-12;
        }
        for (int a = 0; a < 3; a++) w->nrm[i][a] = v[a] / nv;
    }
    return w;
}

static WPSet *wp_load(const char *path) {
    TSRec *recs = (TSRec *)calloc(256, sizeof(TSRec));
    int nrec = ts_read_records(path, recs, 256);
    WPSet *w = wp_load_prefix(recs, nrec, "");
    for (int i = 0; i < nrec; i++) free(recs[i].data);
    free(recs);
    return w;
}

// course 0 = tailsitter.dat's lap, then the courses file's (as ts_load_courses): n_courses gate sets
static WPSet **wp_load_all(const char *path, const char *courses, int *n_out) {
    int nc = 0, nrec = 0;
    TSRec *recs = NULL;
    if (courses && courses[0]) {
        recs = (TSRec *)calloc(65536, sizeof(TSRec));
        nrec = ts_read_records(courses, recs, 65536);
        nc = (int)ts_get(recs, nrec, "n_courses", 1)[0];
    }
    WPSet **w = (WPSet **)calloc(1 + nc, sizeof(WPSet *));
    w[0] = wp_load(path);
    char pre[32];
    for (int c = 0; c < nc; c++) {
        snprintf(pre, sizeof(pre), "c%d_", c);
        w[1 + c] = wp_load_prefix(recs, nrec, pre);
    }
    for (int i = 0; i < nrec; i++) free(recs[i].data);
    free(recs);
    *n_out = 1 + nc;
    return w;
}

static inline int wp_next(const WPSet *w, int g) {
#ifdef WP_HOLD_END
    return g + 1 < w->n ? g + 1 : g;
#else
    return g + 1 < w->n ? g + 1 : (w->hold ? g : 1);
#endif
}

static inline real wp_side(const WPSet *w, int g, const real *p) {
    real d[3] = {p[0] - w->p[g][0], p[1] - w->p[g][1], p[2] - w->p[g][2]};
    return ts_dot(d, w->nrm[g]);
}

// gate g between positions p0 -> p1: 0 no crossing, 1 crossed (err: distance from the waypoint)
static inline int wp_crossed(const WPSet *w, int g, const real *p0, const real *p1, real *err) {
    real s0 = wp_side(w, g, p0), s1 = wp_side(w, g, p1);
    if (!(s0 < 0.0 && s1 >= 0.0)) return 0;
    real f = -s0 / (s1 - s0), c[3];
    for (int i = 0; i < 3; i++) c[i] = p0[i] + f * (p1[i] - p0[i]) - w->p[g][i];
    *err = sqrt(ts_dot(c, c));
    return 1;
}

// after crossing gate g at p: the next gate, past any close one (within 4 m) whose plane p is
// already beyond -- a sharp turn just after a gate can carry the airframe through the next
// plane sideways, and a gate that can only be crossed from behind would hold it there
static inline int wp_advance(const WPSet *w, int g, const real *p) {
    g = wp_next(w, g);
    for (int i = 0; i < 2; i++) {
        real d[3] = {p[0] - w->p[g][0], p[1] - w->p[g][1], p[2] - w->p[g][2]};
        if (wp_side(w, g, p) < 0.0 || ts_dot(d, d) > 16.0) break;
        g = wp_next(w, g);
    }
    return g;
}

// the next gate for an airframe at x on the planned lap at time t (s): the first
// the lap reaches after t, past any whose plane x is already beyond
static inline int wp_gate_at(const WPSet *w, real t, const real *x) {
    int g = 1;
    while (g < w->n - 1 && w->t[g] <= t) g++;
#ifndef WP_HOLD_END
    if (t >= w->t[w->n - 1]) g = 1;
#endif
    for (int i = 0; i < 3 && wp_side(w, g, x) >= 0.0; i++) g = wp_next(w, g);
    return g;
}

// the waypoint student's observation of state x (p, v, q, om, ..., rpm) with
// the next gate g: the next WP_K gates (position in the body /10 m within 30
// m, normal in the body, nominal speed /10), velocity (body, /10), world up and
// the attitude's other rows, body rates /5, rpm about the trim /1e4, the
// previous action
static void wp_obs(const WPSet *w, int g, const real *x, const real rpm_trim[2], const float prev[4], float *o) {
    real R[3][3];
    ts_qrot(x + 6, R);
#define WP_BODY(vw, out) do { for (int _i = 0; _i < 3; _i++) \
        (out)[_i] = R[0][_i] * (vw)[0] + R[1][_i] * (vw)[1] + R[2][_i] * (vw)[2]; } while (0)
    int j = 0;
    real bv[3], wv[3];
    for (int k = 0; k < WP_K; k++) {
        for (int i = 0; i < 3; i++) wv[i] = w->p[g][i] - x[i];
        real dn = sqrt(ts_dot(wv, wv)), sc = dn > 30.0 ? 30.0 / dn : 1.0;
        for (int i = 0; i < 3; i++) wv[i] *= sc / 10.0;
        WP_BODY(wv, bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
        WP_BODY(w->nrm[g], bv);
        for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
#ifndef WP_NOSPEED
        o[j++] = (float)(w->v[g] / 10.0);
#endif
        g = wp_next(w, g);
    }
    for (int i = 0; i < 3; i++) wv[i] = x[3 + i] / 10.0;
    WP_BODY(wv, bv);
    for (int i = 0; i < 3; i++) o[j++] = (float)bv[i];
    for (int a = 0; a < 3; a++) o[j++] = (float)R[1][a];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) if (a != 1) o[j++] = (float)R[a][b];
#undef WP_BODY
    for (int i = 0; i < 3; i++) o[j++] = (float)ts_clip(x[10 + i] / 5.0, -5, 5);
    for (int s = 0; s < 2; s++) o[j++] = (float)((x[15 + s] - rpm_trim[s]) / 1e4);
    for (int i = 0; i < 4; i++) o[j++] = prev[i];
}

// wp_obs, then the wind (world) in the body, /5 m/s
static void wp_obs_wind(const WPSet *w, int g, const real *x, const real rpm_trim[2], const float prev[4],
                        const real wind[3], float *o) {
    wp_obs(w, g, x, rpm_trim, prev, o);
    real R[3][3];
    ts_qrot(x + 6, R);
    for (int i = 0; i < 3; i++) o[WP_OBS + i] = (float)((R[0][i] * wind[0] + R[1][i] * wind[1] + R[2][i] * wind[2]) / 5.0);
#ifdef WP_FINE
    const real d[3] = {w->p[g][0] - x[0], w->p[g][1] - x[1], w->p[g][2] - x[2]};
    for (int i = 0; i < 3; i++) o[WP_OBS + 3 + i] = (float)tanh((R[0][i] * d[0] + R[1][i] * d[1] + R[2][i] * d[2]) / 2.0);
#endif
}
