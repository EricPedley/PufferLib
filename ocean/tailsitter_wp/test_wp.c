// gate logic on FlatINDI's nominal flight, then a zero-action episode
//   clang -O2 -o /tmp/test_wp ocean/tailsitter_wp/test_wp.c -lm && /tmp/test_wp
#include "tailsitter_wp.h"
int main(void) {
    static float obs[TS_OBS], act[TS_ATN], rew[1], term[1];
    Tailsitter env; memset(&env, 0, sizeof env);
    env.observations = obs; env.actions = act; env.rewards = rew; env.terminals = term;
    env.rng = 1; env.substeps = 4; env.max_steps = 5000; env.gate_radius = 1.0; env.corridor = 5.0;
    env.p_start_zero = 1.0; env.act_el = 29; env.act_pwm = 0.43; env.w_prog = 0.1; env.w_gate = 0.2;
    ts_init(&env);
    const WPSet *w = env.wp; const TSModel *m = env.m;
    for (int i = 0; i < w->n; i++)
        printf("wp %2d (%6.1f %4.1f %6.1f) n (%5.2f %5.2f %5.2f) t %5.2f\n", i, w->p[i][0], w->p[i][1], w->p[i][2],
               w->nrm[i][0], w->nrm[i][1], w->nrm[i][2], w->t[i]);
    int g = 1, passed = 0; real maxcorr = 0;
    for (int k = 1; k < m->n_ref; k++) {
        const real *p0 = m->ref_X + TS_NX * (k - 1), *p1 = m->ref_X + TS_NX * k;
        real err; int c = wp_cross(w, g, p0, p1, 1.0, &err);
        real cd = wp_leg_dist(w, g, p1); if (cd > maxcorr) maxcorr = cd;
        if (c) { printf("  t %5.2f gate %2d %s err %.2f m\n", k * m->ctrl_dt, g, c > 0 ? "pass" : "MISS", err); if (c > 0) passed++; g = wp_next(w, g); }
    }
    printf("FlatINDI nominal: %d gates, max distance from the leg %.2f m\n", passed, maxcorr);
    ts_reset(&env);
    int k; for (k = 0; k < 5000; k++) { c_step(&env); if (term[0] > 0) break; }
    printf("zero action from the podium: ended at %.2f s, gates %d\n", k * m->ctrl_dt, (int)env.log.gates);
    return 0;
}
