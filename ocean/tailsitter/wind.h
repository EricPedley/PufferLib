// The episode's wind, shared by ocean/tailsitter and ocean/tailsitter_wp
// (included after each env's struct and rng; f is the randomization scale).
//
// Legacy (wind_steady_max == 0, the default and what final600 / student3 were
// trained on): mean wind uniform +-1 m/s per axis, OU gust std 0.5 m/s, tau
// 0.5 s, all times f.
//
// Wide (wind_steady_max > 0): a steady wind of speed U(0, wind_steady_max)
// from a random horizontal direction (world x-z; y is up) plus a vertical
// U(-wind_vert_max, wind_vert_max); a 3-axis OU gust whose std is drawn per
// episode, U(0, gust_std_max), with tau U(gust_tau_min, gust_tau_max) -- so
// calm, steady, gusty and sharp episodes all occur.  Speeds times f.
#pragma once

static void ts_sample_wind(Tailsitter *env, real f) {
    if (env->wind_steady_max <= 0.0f) {
        for (int i = 0; i < 3; i++) env->wind_mean[i] = f * ts_unif(env, -1.0, 1.0);
        env->gust_std = 0.5 * f;
        env->gust_tau = 0.5;
        return;
    }
    // wind_pow < 1 draws the strong end more often (U^p of the range)
    real pw = env->wind_pow > 0.0f ? env->wind_pow : 1.0f;
    real s = f * env->wind_steady_max * pow(ts_unif(env, 0.0, 1.0), pw), th = ts_unif(env, 0.0, 2.0 * TS_PI);
    env->wind_mean[0] = s * cos(th);
    env->wind_mean[1] = f * ts_unif(env, -env->wind_vert_max, env->wind_vert_max);
    env->wind_mean[2] = s * sin(th);
    env->gust_std = f * env->gust_std_max * pow(ts_unif(env, 0.0, 1.0), pw);
    env->gust_tau = ts_unif(env, env->gust_tau_min, env->gust_tau_max);
}
