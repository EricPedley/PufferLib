#define DR_HAS_RENDER
#include "drone_race.h"
#include "render.h"

#define OBS_SIZE 20
#define NUM_ATNS 4
#define ACT_SIZES {1, 1, 1, 1}
#define OBS_TENSOR_T FloatTensor

#define Env DroneRaceEnv
#include "vecenv.h"

void my_init(Env *env, Dict *kwargs) {
    env->num_agents = 1;
    env->dt = (float)dict_get(kwargs, "dt")->value;
    env->max_episode_length = (int)dict_get(kwargs, "max_episode_length")->value;
    env->gate_hole_size = (float)dict_get(kwargs, "gate_hole_size")->value;
    env->gate_outer_size = (float)dict_get(kwargs, "gate_outer_size")->value;
    env->initialize_at_random_gates = (int)dict_get(kwargs, "initialize_at_random_gates")->value;
    env->gates_ahead = 1;
    init(env);
}

void my_log(Log *log, Dict *out) {
    dict_set(out, "score", log->gates_passed);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "gates_passed", log->gates_passed);
    dict_set(out, "gate_collisions", log->gate_collisions);
    dict_set(out, "ground_collisions", log->ground_collisions);
    dict_set(out, "oob", log->oob);
    dict_set(out, "timeout", log->timeout);
}
