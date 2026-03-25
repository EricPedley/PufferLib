#include <time.h>
#include <stdio.h>
#define DR_HAS_RENDER
#include "drone_race.h"
#include "render.h"

void test_performance(int timeout) {
    DroneRaceEnv env = {0};
    env.num_agents = 1;
    env.dt = 0.01f;
    env.max_episode_length = 5000;
    env.gate_hole_size = 1.5f;
    env.gate_outer_size = 2.7f;
    env.initialize_at_random_gates = 1;
    env.gates_ahead = 1;

    float obs[20] = {0};
    float actions[4] = {0};
    float rewards[1] = {0};
    float terminals[1] = {0};
    env.observations = obs;
    env.actions = actions;
    env.rewards = rewards;
    env.terminals = terminals;

    init(&env);
    c_reset(&env);

    int start = time(NULL);
    int num_steps = 0;
    while (time(NULL) - start < timeout) {
        for (int i = 0; i < 1000; i++) {
            for (int j = 0; j < 4; j++) {
                env.actions[j] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
            }
            c_step(&env);
            num_steps++;
        }
    }

    int elapsed = time(NULL) - start;
    if (elapsed > 0) {
        printf("SPS: %.0f\n", (float)num_steps / elapsed);
    }

    if (env.log.n > 0) {
        printf("Episodes: %.0f  Avg return: %.2f  Avg length: %.0f  Gates passed: %.0f\n",
               env.log.n,
               env.log.episode_return / env.log.n,
               env.log.episode_length / env.log.n,
               env.log.gates_passed);
    }

    c_close(&env);
}

void render_loop(void) {
    DroneRaceEnv env = {0};
    env.num_agents = 1;
    env.dt = 0.01f;
    env.max_episode_length = 5000;
    env.gate_hole_size = 1.5f;
    env.gate_outer_size = 2.7f;
    env.initialize_at_random_gates = 0;
    env.gates_ahead = 1;

    float obs[20] = {0};
    float actions[4] = {0.5f, 0.5f, 0.5f, 0.5f};  // hover-ish
    float rewards[1] = {0};
    float terminals[1] = {0};
    env.observations = obs;
    env.actions = actions;
    env.rewards = rewards;
    env.terminals = terminals;

    init(&env);
    c_reset(&env);

    while (1) {
        for (int j = 0; j < 4; j++) {
            env.actions[j] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        }
        c_step(&env);
        c_render(&env);
    }
}

int main(int argc, char **argv) {
    srand(time(NULL));
    if (argc > 1 && argv[1][0] == 'r') {
        printf("Render loop!\n");
        render_loop();
    } else {
        test_performance(5);
    }
    return 0;
}
