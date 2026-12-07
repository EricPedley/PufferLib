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
//
// Dryden (wind_model 1): MIL-F-8785C / MIL-HDBK-1797 low-altitude turbulence,
// scaled by the height above the ground h (the lap is flown h0 up: the
// episode's ground, else wind_alt; h = h0 + y, at least 3 m):
//   W20 (the wind 20 ft up) drawn U(0, w20_max)^wind_pow, from a random
//   horizontal direction; the mean wind W(h) = W20 ln(h/z0) / ln(20 ft/z0),
//   z0 = 0.15 ft;
//   sigma_w = 0.1 W20, sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h_ft)^0.4;
//   L_w = h, L_u = L_v = h / (0.177 + 0.000823 h_ft)^1.2 (h, L in ft);
//   u along the mean wind, v across it, w vertical.  u is first order, v and w
//   the Dryden second-order shape (1 + sqrt3 T s) / (1 + T s)^2, T = L / V.
// The gust is generated unit-variance at the lap height h0 (time constants
// from h0, V = max(W(h0), gust_vref): the airframe flies through the frozen
// field at about the lap speed) and scaled to the intensities, plus the mean
// wind, at the current height each step -- so a sinking airframe sees less
// wind and stronger, shorter vertical gusts, as in the spec.
#pragma once

#define TS_FT 0.3048
#define TS_Z0 (0.15 * TS_FT)

// mean wind speed and the u/v and w gust intensities at height h (m)
static inline void ts_dryden_at(const Tailsitter *env, real h, real *W, real *su, real *sw) {
    if (h < 3.0) h = 3.0;
    real hf = h / TS_FT;
    *W = env->w20 * log(h / TS_Z0) / log(20.0 * TS_FT / TS_Z0);
    *sw = 0.1 * env->w20;
    *su = *sw / pow(0.177 + 0.000823 * hf, 0.4);
}

// the world wind from a gust sample g (Dryden: unit u, v, w), the airframe at
// world height y (the lap at 0)
static inline void ts_wind_world(const Tailsitter *env, const real g[3], real y, real out[3]) {
    if (env->wind_model != 1) {
        for (int i = 0; i < 3; i++) out[i] = env->wind_mean[i] + g[i];
        return;
    }
    real W, su, sw;
    ts_dryden_at(env, env->h0 + y, &W, &su, &sw);
    real c = env->wdir[0], s = env->wdir[1], u = W + su * g[0], v = su * g[1];
    out[0] = c * u - s * v;
    out[1] = sw * g[2];
    out[2] = s * u + c * v;
}

// one step of the unit Dryden gust: dry = {v y1, v y2, w y1, w y2} (the two
// first-order lags), prev = the last sample; out = the next
static inline void ts_dryden_next(Tailsitter *env, const real prev[3], real out[3]) {
    real dt = env->m->ctrl_dt;
    real au = exp(-dt / env->dry_T[0]);
    out[0] = au * prev[0] + sqrt(1.0 - au * au) * ts_normal(env);
    for (int c = 0; c < 2; c++) {
        real T = env->dry_T[1 + c], a = exp(-dt / T);
        real *y = env->dry + 2 * c;
        y[1] += (1.0 - a) * (y[0] - y[1]);
        y[0] = a * y[0] + sqrt(1.0 - a * a) * ts_normal(env);
        // (1 + sqrt3 T s) / (1 + T s)^2 = sqrt3 y1 + (1 - sqrt3) y2; variance 2 -> 1
        out[1 + c] = (1.7320508075688772 * y[0] + (1.0 - 1.7320508075688772) * y[1]) * 0.7071067811865476;
    }
}

static void ts_sample_wind(Tailsitter *env, real f) {
    if (env->wind_model == 1) {
        real pw = env->wind_pow > 0.0f ? env->wind_pow : 1.0f;
        env->w20 = f * env->w20_max * pow(ts_unif(env, 0.0, 1.0), pw);
        real th = ts_unif(env, 0.0, 2.0 * TS_PI);
        env->wdir[0] = cos(th); env->wdir[1] = sin(th);
        env->h0 = env->ground > 0.0f ? env->ground_ep : env->wind_alt;
        real h = env->h0 < 3.0 ? 3.0 : env->h0, hf = h / TS_FT, W, su, sw;
        ts_dryden_at(env, h, &W, &su, &sw);
        real V = W > env->gust_vref ? W : env->gust_vref;
        real Lu = h / pow(0.177 + 0.000823 * hf, 1.2);
        env->dry_T[0] = env->dry_T[1] = Lu / V;
        env->dry_T[2] = h / V;
        for (int i = 0; i < 3; i++) env->wind_mean[i] = 0.0;
        env->gust_std = 1.0;
        return;
    }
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
