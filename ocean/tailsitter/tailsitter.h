// Tailsitter (oblong figure-eight tracking) in the PufferLib 5.0 CPU API: the
// env proper is ts_core.h (the 4.0 port's, one airframe per Env); this binds
// its buffers to the Agent's and moves its episode log into Env.log.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef float obs_t;
#include "pufferenv.h"
#include "ts_core.h"

#define OBS_SIZE TS_OBS
#define NUM_ATNS TS_ATN
#define ACT_SIZES {1, 1, 1, 1}
#define PUF_STEPS_PER_SEC 250

struct Env {
    Log log;
    int num_agents;
    unsigned int rng;
    Agent agents[1];
    int tag, boundary_reached;      // required by pufferl (policy routing)
    Tailsitter ts;
};

static void ts_bind(Env* env) {
    Tailsitter* t = &env->ts;
    Agent* a = &env->agents[0];
    t->observations = a->observations;
    t->actions = a->actions;
    t->rewards = a->rewards;
    t->terminals = a->terminals;
}

static void ts_flush_log(Env* env) {
    float* dst = (float*)&env->log;
    float* src = (float*)&env->ts.log;
    for (int k = 0; k < (int)(sizeof(Log) / sizeof(float)); k++) {
        dst[k] += src[k];
    }
    memset(&env->ts.log, 0, sizeof(Log));
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
    Tailsitter* t = &env->ts;
    t->num_agents = 1;
    t->substeps = dict_get(kwargs, "substeps");
    t->max_steps = dict_get(kwargs, "max_steps");
    t->dr_scale = dict_get(kwargs, "dr_scale");
    t->dr_start = dict_get(kwargs, "dr_start");
    t->dr_ramp_steps = dict_get(kwargs, "dr_ramp_steps");
    t->p_start_zero = dict_get(kwargs, "p_start_zero");
    t->max_pos_err = dict_get(kwargs, "max_pos_err");
    t->ground = dict_get(kwargs, "ground");
    t->ground_max = dict_get(kwargs, "ground_max");
    t->ref_sync = dict_get(kwargs, "ref_sync");
    t->w_pos = dict_get(kwargs, "w_pos");
    t->pos_scale = dict_get(kwargs, "pos_scale");
    t->w_vel = dict_get(kwargs, "w_vel");
    t->w_alive = dict_get(kwargs, "w_alive");
    t->w_rate = dict_get(kwargs, "w_rate");
    t->w_da = dict_get(kwargs, "w_da");
    t->w_act = dict_get(kwargs, "w_act");
    t->w_att = dict_get(kwargs, "w_att");
    t->act_el = dict_get(kwargs, "act_el");
    t->act_pwm = dict_get(kwargs, "act_pwm");
    t->reward_scale = dict_get(kwargs, "reward_scale");
    t->crash_penalty = dict_get(kwargs, "crash_penalty");
    t->obs_noise = dict_get(kwargs, "obs_noise");
    t->noise_cap = dict_get(kwargs, "noise_cap");
    t->wind_steady_max = dict_get(kwargs, "wind_steady_max");
    t->wind_vert_max = dict_get(kwargs, "wind_vert_max");
    t->gust_std_max = dict_get(kwargs, "gust_std_max");
    t->gust_tau_min = dict_get(kwargs, "gust_tau_min");
    t->gust_tau_max = dict_get(kwargs, "gust_tau_max");
    t->wind_pow = dict_get(kwargs, "wind_pow");
    t->wind_model = (int)dict_get(kwargs, "wind_model");
    t->ins = (int)dict_get(kwargs, "ins");
    t->course_mode = (int)dict_get(kwargs, "course_mode");
    t->ins_scale = dict_get(kwargs, "ins_scale");
    t->oracle = (int)dict_get(kwargs, "oracle");
    t->wind_est = (int)dict_get(kwargs, "wind_est");
    t->w20_max = dict_get(kwargs, "w20_max");
    t->wind_alt = dict_get(kwargs, "wind_alt");
    t->gust_vref = dict_get(kwargs, "gust_vref");
    t->rng = env->rng;
    ts_init(t);
}

void puf_reset(Env* env) {
    ts_bind(env);
    c_reset(&env->ts);
}

void puf_step(Env* env) {
    ts_bind(env);
    // the policy's Gaussian sample is the pre-tanh action (as the 4.0 fork's
    // squashed policy): the env applies the tanh, so PPO needs no Jacobian term
    float a[TS_ATN];
    for (int i = 0; i < TS_ATN; i++) {
        a[i] = tanhf(env->agents[0].actions[i]);
    }
    env->ts.actions = a;
    c_step(&env->ts);
    ts_flush_log(env);
}

void puf_render(Env* env) {
}

void puf_close(Env* env) {
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "crash", log->crash);
    dict_set(out, "rms_err", log->rms_err);
    dict_set(out, "rms_err_survived", log->survived > 0 ? log->rms_err_survived / log->survived : 0.0);
    dict_set(out, "max_err", log->max_err);
    dict_set(out, "dr", log->dr);
}
