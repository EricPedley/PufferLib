#include "tailsitter_wp.h"

#define OBS_SIZE TS_OBS
#define NUM_ATNS TS_ATN
#define ACT_SIZES {1, 1, 1, 1}
#define OBS_TENSOR_T FloatTensor

#define Env Tailsitter
#include "vecenv.h"

#define KW(name) ((float)dict_get(kwargs, #name)->value)

void my_init(Env *env, Dict *kwargs) {
    env->num_agents = 1;
    env->substeps = (int)KW(substeps);
    env->max_steps = (int)KW(max_steps);
    env->dr_scale = KW(dr_scale);
    env->dr_start = KW(dr_start);
    env->dr_ramp_steps = KW(dr_ramp_steps);
    env->p_start_zero = KW(p_start_zero);
    env->gate_radius = KW(gate_radius);
    env->gate_radius0 = KW(gate_radius0);
    env->corridor = KW(corridor);
    env->w_miss = KW(w_miss);
    env->w_prog = KW(w_prog);
    env->w_gate = KW(w_gate);
    env->w_alive = KW(w_alive);
    env->w_rate = KW(w_rate);
    env->w_da = KW(w_da);
    env->v_cap = KW(v_cap);
    env->w_over = KW(w_over);
    env->act_el = KW(act_el);
    env->act_pwm = KW(act_pwm);
    env->obs_noise = (int)KW(obs_noise);
    env->noise_cap = KW(noise_cap);
    env->wind_steady_max = KW(wind_steady_max);
    env->wind_vert_max = KW(wind_vert_max);
    env->gust_std_max = KW(gust_std_max);
    env->gust_tau_min = KW(gust_tau_min);
    env->gust_tau_max = KW(gust_tau_max);
    ts_init(env);
}

void my_log(Log *log, Dict *out) {
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "crash", log->crash);
    dict_set(out, "miss", log->miss);
    dict_set(out, "gates", log->gates);
    dict_set(out, "laps", log->laps);
    dict_set(out, "lap_time", log->laps > 0 ? log->lap_time / log->laps : 0.0);
    dict_set(out, "gate_err", log->gate_err);
    dict_set(out, "speed", log->speed);
    dict_set(out, "dr", log->dr);
    dict_set(out, "crash_gate", log->crash > 0 ? log->crash_gate / log->crash : 0.0);
}
