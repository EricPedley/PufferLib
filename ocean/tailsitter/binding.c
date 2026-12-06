#include "tailsitter.h"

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
    env->max_pos_err = KW(max_pos_err);
    env->ground = KW(ground);
    env->w_pos = KW(w_pos);
    env->pos_scale = KW(pos_scale);
    env->w_vel = KW(w_vel);
    env->w_alive = KW(w_alive);
    env->w_rate = KW(w_rate);
    env->w_da = KW(w_da);
    env->w_act = KW(w_act);
    env->w_att = KW(w_att);
    env->act_el = KW(act_el);
    env->act_pwm = KW(act_pwm);
    env->reward_scale = KW(reward_scale);
    env->crash_penalty = KW(crash_penalty);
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
    dict_set(out, "rms_err", log->rms_err);
    dict_set(out, "rms_err_survived", log->survived > 0 ? log->rms_err_survived / log->survived : 0.0);
    dict_set(out, "max_err", log->max_err);
    dict_set(out, "dr", log->dr);
}
