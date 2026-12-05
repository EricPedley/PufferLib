// Standalone checks of the env (not part of the build): replay FlatINDI's
// commands open loop against its recorded flight, and fly the feedforward.
//   clang -O2 -Iocean/tailsitter -o /tmp/test_env ocean/tailsitter/test_env.c -lm && /tmp/test_env [substeps]
#include "tailsitter.h"

static void setup(Tailsitter *env, float *obs, float *act, float *rew, float *term, int substeps) {
    memset(env, 0, sizeof(*env));
    env->observations = obs; env->actions = act; env->rewards = rew; env->terminals = term;
    env->num_agents = 1; env->rng = 1;
    env->substeps = substeps; env->max_steps = 100000;
    env->dr_scale = 0; env->dr_start = 0; env->dr_ramp_steps = 0;
    env->p_start_zero = 1.0; env->max_pos_err = 1e9;
    env->pos_scale = 0.5; env->reward_scale = 0.02; env->crash_penalty = 1; env->act_el = 25; env->act_pwm = 0.4;
    ts_init(env);
    ts_reset(env);
}

int main(int argc, char **argv) {
    int substeps = argc > 1 ? atoi(argv[1]) : 4;
    static float obs[TS_OBS], act[TS_ATN], rew[1], term[1];
    Tailsitter env;
    setup(&env, obs, act, rew, term, substeps);
    TSRec *recs = calloc(256, sizeof(TSRec));
    int nrec = ts_read_records(getenv("TAILSITTER_DATA") ? getenv("TAILSITTER_DATA") : "ocean/tailsitter/tailsitter.dat", recs, 256);
    const double *U = ts_get(recs, nrec, "indi_U", -1);
    const TSModel *m = env.m;
    printf("replay FlatINDI's commands (substeps %d): |x - x_indi| and |p - p_ref|\n", substeps);
    for (int k = 0; k < 1500; k++) {
        real u[4] = {U[4 * k], U[4 * k + 1], U[4 * k + 2], U[4 * k + 3]};
        ts_physics(&env, u);
        env.tick++;
        const real *xi = m->ref_X + TS_NX * (k + 1), *r = ts_ref(&env, 0);
        if ((k + 1) % 125 == 0) {
            real dp = 0, dq = 0, dpr = 0;
            for (int i = 0; i < 3; i++) { dp += pow(env.x[i] - xi[i], 2); dpr += pow(env.x[i] - r[i], 2); }
            for (int i = 0; i < 4; i++) dq += pow(env.x[6 + i] - xi[6 + i], 2);
            printf("  t %5.2f  |dp| %.4f  |dq| %.4f  |dw| %.3f  rpm %.0f/%.0f vs %.0f/%.0f  |p-ref| %.3f\n", (k + 1) * m->ctrl_dt,
                   sqrt(dp), sqrt(dq), fabs(env.x[10] - xi[10]) + fabs(env.x[11] - xi[11]) + fabs(env.x[12] - xi[12]),
                   env.x[15], env.x[16], xi[15], xi[16], sqrt(dpr));
        }
    }
    for (int start = 0; start < 6; start++) {
        setup(&env, obs, act, rew, term, substeps);
        env.k0 = start * 1000;
        memcpy(env.x, m->ref_X + TS_NX * env.k0, sizeof(real) * TS_NX);
        for (int i = 0; i < TS_DELAY_MAX; i++) { env.pwm_buf[i][0] = env.x[17]; env.pwm_buf[i][1] = env.x[18]; }
        int k;
        real e = 0;
        for (k = 0; k < 1500; k++) {
            act[0] = act[1] = act[2] = act[3] = 0.0f;
            c_step(&env);
            const real *r = ts_ref(&env, 0);
            e = sqrt(pow(env.x[0] - r[0], 2) + pow(env.x[1] - r[1], 2) + pow(env.x[2] - r[2], 2));
            if (e > 3.0) break;
        }
        printf("feedforward only from t %.1f s: %s after %.2f s (err %.2f m)\n", env.k0 * m->ctrl_dt,
               e > 3.0 ? "3 m off" : "still within 3 m", k * m->ctrl_dt, e);
    }
    return 0;
}
