// Drone Race environment - C port of reference/race_env.py
// Quadcopter gate-racing with z-up coordinate convention.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// ============================================================================
// Math utilities (Vec3, Quat, quaternion ops)
// ============================================================================

typedef struct { float x, y, z; } Vec3;
typedef struct { float w, x, y, z; } Quat;

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float rndf_range(unsigned int *rng, float a, float b) {
    return a + ((float)rand_r(rng) / (float)RAND_MAX) * (b - a);
}

static inline Vec3 add3(Vec3 a, Vec3 b) {
    return (Vec3){a.x+b.x, a.y+b.y, a.z+b.z};
}

static inline Vec3 sub3(Vec3 a, Vec3 b) {
    return (Vec3){a.x-b.x, a.y-b.y, a.z-b.z};
}

static inline Vec3 scalmul3(Vec3 a, float s) {
    return (Vec3){a.x*s, a.y*s, a.z*s};
}

static inline float dot3(Vec3 a, Vec3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

static inline float norm3(Vec3 a) {
    return sqrtf(dot3(a, a));
}

static inline Vec3 cross3(Vec3 a, Vec3 b) {
    return (Vec3){a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}

static inline Quat quat_mul(Quat q1, Quat q2) {
    return (Quat){
        q1.w*q2.w - q1.x*q2.x - q1.y*q2.y - q1.z*q2.z,
        q1.w*q2.x + q1.x*q2.w + q1.y*q2.z - q1.z*q2.y,
        q1.w*q2.y - q1.x*q2.z + q1.y*q2.w + q1.z*q2.x,
        q1.w*q2.z + q1.x*q2.y - q1.y*q2.x + q1.z*q2.w,
    };
}

static inline void quat_normalize(Quat *q) {
    float n = sqrtf(q->w*q->w + q->x*q->x + q->y*q->y + q->z*q->z);
    if (n > 0.0f) { q->w /= n; q->x /= n; q->y /= n; q->z /= n; }
}

static inline Vec3 quat_rotate(Quat q, Vec3 v) {
    // Rotate v by quaternion: q * [0,v] * q_conj
    Quat qv = {0.0f, v.x, v.y, v.z};
    Quat tmp = quat_mul(q, qv);
    Quat qc = {q.w, -q.x, -q.y, -q.z};
    Quat res = quat_mul(tmp, qc);
    return (Vec3){res.x, res.y, res.z};
}

// ============================================================================
// Physics constants (from my_quad_parameters.json)
// ============================================================================

#define MASS 0.8f
#define IXX 9.302855870049069e-05f
#define IYY 1.0631070332963809e-04f
#define IZZ 1.794053358271159e-04f
#define IXX_INV (1.0f / IXX)
#define IYY_INV (1.0f / IYY)
#define IZZ_INV (1.0f / IZZ)
#define DR_MAX_RPM 23317.0f
#define DR_GRAVITY 9.81f

// Thrust polynomial: T = c0 + c1*w + c2*w^2 (per rotor, all identical).
// Refit 2026-06-15 from clean open-loop transient data (thrust_curve.py +
// sysid_cli NNLS, exponents [0,1,2]). The old [0,0,6.857e-9] was the borrowed
// l2f default, never fit to DCL -> hover frac 0.725 vs measured 0.212, 8.6x
// too weak. Real DCL thrust is ~affine in motor frac (dominant c0,c1).
#define THRUST_C0 0.08614791013287121f
#define THRUST_C1 0.0003713115883537286f
#define THRUST_C2 1.489321488646434e-09f

// Rotor torque constant (all 4 identical)
#define TORQUE_CONSTANT 0.0026277931580438244f

// Torque direction z-signs per rotor. Sign verified against the DCL sim:
// in the sysid recording, yaw acceleration anti-correlates (r=-0.98 at the
// 30ms motor lag) with the (m0+m3)-(m1+m2) diagonal under the old
// [+,-,-,+] assumption -- the real drone's props spin the other way.
static const float TORQUE_DIR_Z[4] = {-1.0f, 1.0f, 1.0f, -1.0f};

// Rotor positions in body frame
static const float ROTOR_POS[4][3] = {
    {-0.07778174593052023f, -0.07778174593052023f, 0.0f},
    { 0.07778174593052023f, -0.07778174593052023f, 0.0f},
    {-0.07778174593052023f,  0.07778174593052023f, 0.0f},
    { 0.07778174593052023f,  0.07778174593052023f, 0.0f},
};

// Motor delay constants (stored as 1/delay for multiplication)
#define DELAY_RISING_INV  (1.0f / 0.07730277168264207f)
#define DELAY_FALLING_INV (1.0f / 0.06799660081172451f)

// First-order body-rate response fitted to the DCL sim recording
// (omega' = (K*tau - omega)/tc): steady-state rate = K * torque.
// Refit 2026-06-15 against the new (affine) thrust model on the clean
// betaflight rate square-waves (replay corr 0.99 all axes). K shrank ~3x
// because the new thrust is ~3x stronger per motor at typical fracs; yaw K
// is negative -- self-consistent since tau now uses the new thrust here too.
#define DR_RATE_K_ROLL  19.89f
#define DR_RATE_K_PITCH 20.32f
#define DR_RATE_K_YAW   -469.10f
#define DR_RATE_TC_ROLL_INV  (1.0f / 0.0557f)
#define DR_RATE_TC_PITCH_INV (1.0f / 0.0537f)
#define DR_RATE_TC_YAW_INV   (1.0f / 0.1015f)

// ============================================================================
// Gate track data (z-negated from Python z-down to z-up)
// ============================================================================

// Easy track: 13 gates (positions_with_extr_gate)
#define NUM_EASY_GATES 13
static const float EASY_GATE_POS[NUM_EASY_GATES][3] = {
    {-13.5f,  6.0f,  1.45f},
    {-11.0f, 14.0f,  1.45f},
    { -6.0f, 22.0f,  1.45f},
    {-11.0f, 30.0f,  1.45f},
    {-12.05f, 31.81863713f, 5.1f},   // -11 - 2.1*cos(pi/3), 30 + 2.1*sin(pi/3)
    {-11.0f, 30.0f,  4.15f},
    {-19.0f, 34.0f,  1.45f},
    {-27.0f, 30.0f,  1.45f},
    {-32.0f, 22.0f,  1.45f},
    {-29.0f, 14.0f,  1.45f},
    {-30.0f,  6.0f,  1.45f},
    {-17.0f, 18.0f,  1.45f},
    {-13.5f,  6.0f,  4.15f},
};

static const float EASY_GATE_YAW[NUM_EASY_GATES] = {
     7.0f/12.0f * (float)M_PI,   //  7/12 pi
     1.0f/ 3.0f * (float)M_PI,   //  1/3  pi
     2.0f/ 3.0f * (float)M_PI,   //  2/3  pi
     1.0f/ 6.0f * (float)M_PI,   //  1/6  pi
    -5.0f/ 6.0f * (float)M_PI,   // -5/6  pi
     1.0f/ 6.0f * (float)M_PI,   //  1/6  pi
     0.0f,                        //  0
    -1.0f/ 6.0f * (float)M_PI,   // -1/6  pi
    -1.0f/ 2.0f * (float)M_PI,   // -1/2  pi
    -5.0f/12.0f * (float)M_PI,   // -5/12 pi
    -7.0f/12.0f * (float)M_PI,   // -7/12 pi
     1.0f       * (float)M_PI,   //  pi
    -5.0f/12.0f * (float)M_PI,   // -5/12 pi
};

static const float EASY_START[3] = {-12.5f, 3.0f, 1.45f};

// Hard track: 12 gates (easy track with gate index 4 removed)
#define NUM_HARD_GATES 12
static const float HARD_GATE_POS[NUM_HARD_GATES][3] = {
    {-13.5f,  6.0f,  1.45f},
    {-11.0f, 14.0f,  1.45f},
    { -6.0f, 22.0f,  1.45f},
    {-11.0f, 30.0f,  1.45f},
    {-11.0f, 30.0f,  4.15f},
    {-19.0f, 34.0f,  1.45f},
    {-27.0f, 30.0f,  1.45f},
    {-32.0f, 22.0f,  1.45f},
    {-29.0f, 14.0f,  1.45f},
    {-30.0f,  6.0f,  1.45f},
    {-17.0f, 18.0f,  1.45f},
    {-13.5f,  6.0f,  4.15f},
};

static const float HARD_GATE_YAW[NUM_HARD_GATES] = {
     7.0f/12.0f * (float)M_PI,
     1.0f/ 3.0f * (float)M_PI,
     2.0f/ 3.0f * (float)M_PI,
     1.0f/ 6.0f * (float)M_PI,
     1.0f/ 6.0f * (float)M_PI,
     0.0f,
    -1.0f/ 6.0f * (float)M_PI,
    -1.0f/ 2.0f * (float)M_PI,
    -5.0f/12.0f * (float)M_PI,
    -7.0f/12.0f * (float)M_PI,
     1.0f       * (float)M_PI,
    -5.0f/12.0f * (float)M_PI,
};

static const float HARD_START[3] = {-12.5f, 3.0f, 0.0f};

// Anduril track01: 6 gates datamined from DCL FlightSim
// (pypilot/anduril_track01_gates.csv + mining/extract_gates.py). Unreal world
// frame is left-handed z-up cm; converted to right-handed meters by /100 and
// negating y. CSV order IS race order: the BP_StartingGrid_C podium
// (PlayerStart pads) sits at world (55220, 9930, 7729) cm with yaw 180, i.e.
// 23.3 m behind gate 0 facing -x, so travel direction is -x (gate yaw pi).
// The drone's local odometry origin is the spawn pad, NOT the world origin.
// z is shifted so env ground (z=0) = world z 48 m, ~4 m below the lowest
// gate (real terrain descends along the track; actual terrain heights are
// not mined, so the flat ground plane is approximate).
#define NUM_ANDURIL_GATES 6
// y NOT negated: with positive-y world coordinates this frame is an exact
// translation of the drone's local odometry FLU frame (verified during
// deployment bring-up; the previous negated-y version mirrored the world,
// inverting lateral feedback when the policy ran on the real sim).
static const float ANDURIL_GATE_POS[NUM_ANDURIL_GATES][3] = {
    {528.90f,  98.40f, 29.80f},
    {505.30f,  96.30f, 24.70f},
    {477.60f, 100.00f, 16.10f},
    {440.70f,  93.70f,  5.20f},
    {416.70f,  98.00f,  4.41f},
    {393.00f,  94.40f,  3.80f},
};

static const float ANDURIL_GATE_YAW[NUM_ANDURIL_GATES] = {
    (float)M_PI, (float)M_PI, (float)M_PI, (float)M_PI, (float)M_PI, (float)M_PI,
};

// Starting grid podium (world 55220, 9930, 7729 cm), nudged 0.5 m up
static const float ANDURIL_START[3] = {552.20f, 99.30f, 29.79f};

// ============================================================================
// Logging
// ============================================================================

typedef struct Log {
    float episode_return;
    float episode_length;
    float gates_passed;
    float gate_collisions;
    float ground_collisions;
    float oob;
    float timeout;
    float n;
} Log;

// ============================================================================
// Environment struct
// ============================================================================

typedef struct DroneRaceEnv {
    // Required by vecenv.h
    float *observations;
    float *actions;
    float *rewards;
    float *terminals;
    int num_agents;
    Log log;

    // RNG
    unsigned int rng;

    // Config
    float dt;
    int max_episode_length;
    float gate_hole_size;
    float gate_outer_size;
    int initialize_at_random_gates;
    int gates_ahead;

    // Gate track (pointers to static const data)
    const float (*gate_positions)[3];
    const float *gate_yaws;
    int num_gates;
    float start_position[3];

    // Per-episode track scaling (schedule-free curriculum): gates are
    // contracted about the start pad by a random factor each episode, so
    // short-spacing episodes keep dense gate rewards flowing while
    // full-scale episodes extend the behavior to the real track.
    const float (*track_gates_full)[3];
    float scaled_gates[16][3];
    float track_scale;

    // Precomputed relative gate info
    float (*gate_pos_rel)[3];
    float *gate_yaw_rel;

    // Drone state
    Vec3 position;
    Vec3 velocity;
    Quat quaternion;
    Vec3 angular_velocity;
    float rotor_speeds[4];
    Vec3 prev_position;

    // Race state
    int target_gate_idx;
    float prev_dist_to_gate;

    // Episode tracking
    int tick;
    float cumulative_reward;

    // Domain randomization (per-episode dynamics; for sim2real transfer to DCL/
    // betaflight whose real rate response differs from the fitted nominal model).
    float dr_k_roll, dr_k_pitch, dr_k_yaw;
    float dr_tc_roll_inv, dr_tc_pitch_inv, dr_tc_yaw_inv;
    float dr_thrust_scale, dr_mass, dr_delay_rise_inv, dr_delay_fall_inv;
    float prev_action[4];  // for action-rate (jerk) penalty

    // Rendering (NULL when not rendering)
    void *client;
} DroneRaceEnv;

// ============================================================================
// Gate event detection result
// ============================================================================

typedef struct {
    bool gate_passed;
    bool gate_collision;
    bool in_gate_deadzone;
} GateEvents;

// ============================================================================
// Precompute relative gate info (Python: _precompute_relative_gates)
// ============================================================================

static void precompute_relative_gates(DroneRaceEnv *env) {
    for (int i = 0; i < env->num_gates; i++) {
        int prev = (i - 1 + env->num_gates) % env->num_gates;
        float dx = env->gate_positions[i][0] - env->gate_positions[prev][0];
        float dy = env->gate_positions[i][1] - env->gate_positions[prev][1];
        float dz = env->gate_positions[i][2] - env->gate_positions[prev][2];
        float cy = cosf(env->gate_yaws[prev]);
        float sy = sinf(env->gate_yaws[prev]);
        env->gate_pos_rel[i][0] = cy * dx + sy * dy;
        env->gate_pos_rel[i][1] = -sy * dx + cy * dy;
        env->gate_pos_rel[i][2] = dz;
        float rel_yaw = env->gate_yaws[i] - env->gate_yaws[prev];
        // Wrap to [-pi, pi] — match Python: (x + pi) % (2*pi) - pi
        rel_yaw = fmodf(rel_yaw + (float)M_PI, 2.0f * (float)M_PI);
        if (rel_yaw < 0.0f) rel_yaw += 2.0f * (float)M_PI;
        rel_yaw -= (float)M_PI;
        env->gate_yaw_rel[i] = rel_yaw;
    }
}

// ============================================================================
// Init
// ============================================================================

static void init(DroneRaceEnv *env) {
    // Default to easy track
    env->track_gates_full = ANDURIL_GATE_POS;
    env->track_scale = 1.0f;
    env->gate_positions = ANDURIL_GATE_POS;
    env->gate_yaws = ANDURIL_GATE_YAW;
    env->num_gates = NUM_ANDURIL_GATES;
    env->start_position[0] = ANDURIL_START[0];
    env->start_position[1] = ANDURIL_START[1];
    env->start_position[2] = ANDURIL_START[2];

    env->gate_pos_rel = (float (*)[3])calloc(env->num_gates, sizeof(float[3]));
    env->gate_yaw_rel = (float *)calloc(env->num_gates, sizeof(float));
    precompute_relative_gates(env);

    env->log = (Log){0};
    env->tick = 0;
    env->rng = 42;
}

// ============================================================================
// Physics step (Python: _physics_step_impl, Euler integration)
// ============================================================================

static void physics_step(DroneRaceEnv *env, float actions_0_1[4]) {
    // 1. Motor delay (asymmetric rising/falling)
    for (int i = 0; i < 4; i++) {
        float diff = actions_0_1[i] - env->rotor_speeds[i];
        float delay_const = (diff > 0) ? env->dr_delay_rise_inv : env->dr_delay_fall_inv;
        env->rotor_speeds[i] += diff * delay_const * env->dt;
    }

    // 2. Thrust per rotor (quadratic polynomial)
    float thrust_mag[4];
    for (int i = 0; i < 4; i++) {
        float w = env->rotor_speeds[i];
        thrust_mag[i] = env->dr_thrust_scale * (THRUST_C0 + THRUST_C1 * w + THRUST_C2 * w * w);
    }

    // 3. Total thrust in body frame (all thrust directions are [0,0,1])
    float total_z = thrust_mag[0] + thrust_mag[1] + thrust_mag[2] + thrust_mag[3];
    Vec3 total_thrust_body = {0.0f, 0.0f, total_z};

    // 4. Torques in body frame
    //    a) Reaction torque from torque constants * directions
    Vec3 torque_body = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; i++) {
        torque_body.z += thrust_mag[i] * TORQUE_CONSTANT * TORQUE_DIR_Z[i];
    }
    //    b) Cross product: sum of rotor_pos x rotor_thrust
    for (int i = 0; i < 4; i++) {
        Vec3 rpos = {ROTOR_POS[i][0], ROTOR_POS[i][1], ROTOR_POS[i][2]};
        Vec3 rthrust = {0.0f, 0.0f, thrust_mag[i]};
        Vec3 cp = cross3(rpos, rthrust);
        torque_body = add3(torque_body, cp);
    }

    // 5. World-frame thrust and linear acceleration
    Vec3 thrust_world = quat_rotate(env->quaternion, total_thrust_body);
    Vec3 linear_acc = {
        thrust_world.x / env->dr_mass,
        thrust_world.y / env->dr_mass,
        thrust_world.z / env->dr_mass - DR_GRAVITY
    };

    // 6. Integrate velocity and position (Euler)
    env->velocity = add3(env->velocity, scalmul3(linear_acc, env->dt));
    env->position = add3(env->position, scalmul3(env->velocity, env->dt));

    // 7. Angular dynamics: first-order rate response, NOT a rigid body.
    // Re-identified from the DCL sim recording (experiment_sysid_data.npz):
    // body rate tracks torque first-order (replay corr 0.992-0.995 per
    // axis), while the rigid-body model with the sysid-CLI inertia
    // predicts ~500x the measured rate energy (corr -0.45 on roll). The
    // sim's rotational response is heavily damped: omega_ss = K * tau.
    env->angular_velocity.x += (env->dr_k_roll  * torque_body.x - env->angular_velocity.x) * (env->dt * env->dr_tc_roll_inv);
    env->angular_velocity.y += (env->dr_k_pitch * torque_body.y - env->angular_velocity.y) * (env->dt * env->dr_tc_pitch_inv);
    env->angular_velocity.z += (env->dr_k_yaw   * torque_body.z - env->angular_velocity.z) * (env->dt * env->dr_tc_yaw_inv);

    // 8. Quaternion integration
    Quat omega_quat = {0.0f, env->angular_velocity.x, env->angular_velocity.y, env->angular_velocity.z};
    Quat q_dot = quat_mul(env->quaternion, omega_quat);
    env->quaternion.w += 0.5f * q_dot.w * env->dt;
    env->quaternion.x += 0.5f * q_dot.x * env->dt;
    env->quaternion.y += 0.5f * q_dot.y * env->dt;
    env->quaternion.z += 0.5f * q_dot.z * env->dt;
    quat_normalize(&env->quaternion);
}

// ============================================================================
// Compute observations (Python: _compute_observations, 20 floats)
// ============================================================================

static void compute_observations(DroneRaceEnv *env) {
    int idx = 0;
    int gi = env->target_gate_idx;
    float gx = env->gate_positions[gi][0];
    float gy = env->gate_positions[gi][1];
    float gz = env->gate_positions[gi][2];
    float gate_yaw = env->gate_yaws[gi];
    float cy = cosf(gate_yaw);
    float sy = sinf(gate_yaw);

    // pos_gate (3): position relative to gate in gate frame
    float rx = env->position.x - gx;
    float ry = env->position.y - gy;
    float rz = env->position.z - gz;
    env->observations[idx++] = cy * rx + sy * ry;
    env->observations[idx++] = -sy * rx + cy * ry;
    env->observations[idx++] = rz;

    // vel_gate (3): velocity in gate frame
    env->observations[idx++] = cy * env->velocity.x + sy * env->velocity.y;
    env->observations[idx++] = -sy * env->velocity.x + cy * env->velocity.y;
    env->observations[idx++] = env->velocity.z;

    // euler_gate (3): roll, pitch, yaw relative to gate
    float qw = env->quaternion.w, qx = env->quaternion.x;
    float qy = env->quaternion.y, qz = env->quaternion.z;
    float phi   = atan2f(2.0f*(qw*qx + qy*qz), 1.0f - 2.0f*(qx*qx + qy*qy));
    float theta = asinf(clampf(2.0f*(qw*qy - qz*qx), -1.0f, 1.0f));
    float psi   = atan2f(2.0f*(qw*qz + qx*qy), 1.0f - 2.0f*(qy*qy + qz*qz));
    // Wrap to [-pi, pi]
    float yaw_rel = fmodf(psi - gate_yaw + (float)M_PI, 2.0f * (float)M_PI);
    if (yaw_rel < 0.0f) yaw_rel += 2.0f * (float)M_PI;
    yaw_rel -= (float)M_PI;
    env->observations[idx++] = phi;
    env->observations[idx++] = theta;
    env->observations[idx++] = yaw_rel;

    // ang_vel (3)
    env->observations[idx++] = env->angular_velocity.x;
    env->observations[idx++] = env->angular_velocity.y;
    env->observations[idx++] = env->angular_velocity.z;

    // rpm_scaled (4): normalized to [-1, 1]
    for (int i = 0; i < 4; i++) {
        env->observations[idx++] = env->rotor_speeds[i] / DR_MAX_RPM * 2.0f - 1.0f;
    }

    // future gates (4 per gates_ahead)
    for (int a = 0; a < env->gates_ahead; a++) {
        int ni = (gi + a + 1) % env->num_gates;
        env->observations[idx++] = env->gate_pos_rel[ni][0];
        env->observations[idx++] = env->gate_pos_rel[ni][1];
        env->observations[idx++] = env->gate_pos_rel[ni][2];
        env->observations[idx++] = env->gate_yaw_rel[ni];
    }
}

// ============================================================================
// Gate event detection (Python: _detect_gate_events)
// ============================================================================

static GateEvents detect_gate_events(DroneRaceEnv *env) {
    GateEvents events = {false, false, false};
    float half_hole = env->gate_hole_size / 2.0f;
    float half_outer = env->gate_outer_size / 2.0f;

    // Check target gate (offset 0) and previous gate (offset -1)
    for (int offset = 0; offset >= -1; offset--) {
        bool is_target = (offset == 0);
        int gi = (env->target_gate_idx + offset + env->num_gates) % env->num_gates;
        float gx = env->gate_positions[gi][0];
        float gy = env->gate_positions[gi][1];
        float gz = env->gate_positions[gi][2];
        float cy = cosf(env->gate_yaws[gi]);
        float sy = sinf(env->gate_yaws[gi]);

        // Old position in gate frame (forward axis)
        float old_rx = env->prev_position.x - gx;
        float old_ry = env->prev_position.y - gy;
        float old_x = cy * old_rx + sy * old_ry;

        // New position in gate frame
        float new_rx = env->position.x - gx;
        float new_ry = env->position.y - gy;
        float new_x = cy * new_rx + sy * new_ry;
        float new_y = -sy * new_rx + cy * new_ry;
        float new_z = env->position.z - gz;

        bool crossed_fwd = (old_x < 0.0f) && (new_x >= 0.0f);
        bool crossed_rev = (old_x > 0.0f) && (new_x <= 0.0f);
        bool in_hole  = (fabsf(new_y) < half_hole)  && (fabsf(new_z) < half_hole);
        bool in_frame = (fabsf(new_y) < half_outer) && (fabsf(new_z) < half_outer);

        if (is_target) {
            events.gate_passed = crossed_fwd && in_hole;
            events.in_gate_deadzone = (new_x > 0.0f) && in_frame;
        }

        // Frame strikes and reverse crossings are crashes; a wide miss
        // (crossing the gate plane outside the physical frame) is not fatal,
        // it just forfeits the pass -- vital exploration signal for learning.
        events.gate_collision |= (crossed_fwd && in_frame && !in_hole) || (crossed_rev && in_frame);
        if (is_target && crossed_fwd && !in_frame) {
            events.in_gate_deadzone = true;  // reuse the deadzone penalty
        }
    }

    // Gate passing overrides collision
    if (events.gate_passed) events.gate_collision = false;
    return events;
}

// ============================================================================
// Distance to gate helper
// ============================================================================

static inline float dist_to_gate(DroneRaceEnv *env, int gi) {
    float dx = env->position.x - env->gate_positions[gi][0];
    float dy = env->position.y - env->gate_positions[gi][1];
    float dz = env->position.z - env->gate_positions[gi][2];
    return sqrtf(dx*dx + dy*dy + dz*dz);
}

// ============================================================================
// Reset agent (Python: _reset_idx)
// ============================================================================

// --- env-0 trajectory logging (viz only; gated by DR_TRAJ_LOG env var) ---
static DroneRaceEnv *g_log_env = NULL;
static FILE *g_traj_fp = NULL;
static int g_log_ep = -1;
static inline int dr_logging(DroneRaceEnv *env) {
    return g_traj_fp != NULL && env == g_log_env;
}

// Domain randomization: per-episode dynamics scale ranges (sim2real transfer).
// 0 disables (-> nominal model). The DCL/betaflight deploy has a different real
// rate response than the fitted nominal; training across a band makes the policy
// robust instead of overfit. Rate model (K, tc) is the dominant gap.
#define DR_DOMAIN_RAND 1
#define DR_RAND_RATE   0.35f   // K and tc per axis +/- 35%
#define DR_RAND_THRUST 0.15f   // thrust coeff +/- 15%
#define DR_RAND_MASS   0.15f   // mass +/- 15%
#define DR_RAND_DELAY  0.30f   // motor delay +/- 30%

static inline float dr_samp(unsigned int *rng, float nominal, float r) {
    return nominal * rndf_range(rng, 1.0f - r, 1.0f + r);
}

static void sample_dynamics(DroneRaceEnv *env) {
#if DR_DOMAIN_RAND
    env->dr_k_roll  = dr_samp(&env->rng, DR_RATE_K_ROLL,  DR_RAND_RATE);
    env->dr_k_pitch = dr_samp(&env->rng, DR_RATE_K_PITCH, DR_RAND_RATE);
    env->dr_k_yaw   = dr_samp(&env->rng, DR_RATE_K_YAW,   DR_RAND_RATE);
    env->dr_tc_roll_inv  = dr_samp(&env->rng, DR_RATE_TC_ROLL_INV,  DR_RAND_RATE);
    env->dr_tc_pitch_inv = dr_samp(&env->rng, DR_RATE_TC_PITCH_INV, DR_RAND_RATE);
    env->dr_tc_yaw_inv   = dr_samp(&env->rng, DR_RATE_TC_YAW_INV,   DR_RAND_RATE);
    env->dr_thrust_scale = dr_samp(&env->rng, 1.0f, DR_RAND_THRUST);
    env->dr_mass      = dr_samp(&env->rng, MASS,      DR_RAND_MASS);
    env->dr_delay_rise_inv = dr_samp(&env->rng, DELAY_RISING_INV,  DR_RAND_DELAY);
    env->dr_delay_fall_inv = dr_samp(&env->rng, DELAY_FALLING_INV, DR_RAND_DELAY);
#else
    env->dr_k_roll = DR_RATE_K_ROLL; env->dr_k_pitch = DR_RATE_K_PITCH; env->dr_k_yaw = DR_RATE_K_YAW;
    env->dr_tc_roll_inv = DR_RATE_TC_ROLL_INV; env->dr_tc_pitch_inv = DR_RATE_TC_PITCH_INV; env->dr_tc_yaw_inv = DR_RATE_TC_YAW_INV;
    env->dr_thrust_scale = 1.0f; env->dr_mass = MASS;
    env->dr_delay_rise_inv = DELAY_RISING_INV; env->dr_delay_fall_inv = DELAY_FALLING_INV;
#endif
}

static void reset_agent(DroneRaceEnv *env) {
    env->tick = 0;
    env->cumulative_reward = 0.0f;
    sample_dynamics(env);
    env->prev_action[0] = env->prev_action[1] = env->prev_action[2] = env->prev_action[3] = 0.0f;
    // Rotors start at hover rpm (reference repo + Eschmann'23 both do this):
    // zero-rpm init plus ~70 ms spin-up is an unrecoverable free-fall/moment
    // transient on agile airframes.
    for (int i = 0; i < 4; i++) {
        env->rotor_speeds[i] = 0.2124f * DR_MAX_RPM;
    }

    // Curriculum-free: always full-scale track. The earlier track_scale
    // contraction [1/3,1] was a band-aid for the pre-KL-fix optimizer collapse
    // ("full-scale peaked at 0.1 and collapsed" predates the target_kl trust
    // region). The reference racers train curriculum-free at the FULL track via
    // near-gate init alone (1 m before a random gate). We replicate that with
    // gate-biased distance-uniform init below, not by shrinking the track.
    if (env->track_gates_full != NULL) {
        env->track_scale = 1.0f;
        for (int i = 0; i < env->num_gates; i++) {
            for (int k = 0; k < 3; k++) {
                env->scaled_gates[i][k] = env->start_position[k]
                    + env->track_scale
                      * (env->track_gates_full[i][k] - env->start_position[k]);
            }
        }
        env->gate_positions = env->scaled_gates;
        precompute_relative_gates(env);
    }

    // 15% of resets start from the podium like the real race: stationary,
    // tilted on the angled start pad (~18 deg measured in the DCL sim),
    // facing the travel direction. The other 85% init near a random gate so the
    // +10 pass signal is reachable from reset on the full-scale track (the
    // curriculum replacement). Pad fraction dropped 30->15 to weight near-gate
    // bootstrapping over the hard far-from-gate-0 podium start.
    bool pad_start = dr_logging(env) ? true
        : (env->initialize_at_random_gates && (rand_r(&env->rng) % 100) < 15);
    float init_yaw, init_pitch;
    if (env->initialize_at_random_gates && !pad_start) {
        // Distance-uniform init: anywhere along the segment from the
        // previous waypoint (pad for gate 0) to 1 m before the target gate.
        // The anduril gates are 23-37 m apart; with sigma <= 1 exploration
        // the drone can only luck into a gate from a few meters out, so
        // near inits bootstrap the +10 gate signal and far inits act as a
        // schedule-free curriculum.
        int gi = rand_r(&env->rng) % env->num_gates;
        env->target_gate_idx = gi;
        float cy = cosf(env->gate_yaws[gi]);
        float sy = sinf(env->gate_yaws[gi]);
        float from[3];
        if (gi == 0) {
            from[0] = env->start_position[0];
            from[1] = env->start_position[1];
            from[2] = env->start_position[2];
        } else {
            from[0] = env->gate_positions[gi - 1][0];
            from[1] = env->gate_positions[gi - 1][1];
            from[2] = env->gate_positions[gi - 1][2];
        }
        float to[3] = {
            env->gate_positions[gi][0] - cy,
            env->gate_positions[gi][1] - sy,
            env->gate_positions[gi][2],
        };
        // Bias the spawn toward the gate (density 2f, like the reference's
        // always-1-m-before-gate init): sqrt(U) puts most starts inside the
        // gate's capture radius so the +10 bonus bootstraps, while the tail
        // still covers the full segment for long-range progress learning.
        float f = sqrtf(rndf_range(&env->rng, 0.0f, 1.0f));
        env->position.x = from[0] + f * (to[0] - from[0]) + rndf_range(&env->rng, -0.5f, 0.5f);
        env->position.y = from[1] + f * (to[1] - from[1]) + rndf_range(&env->rng, -0.5f, 0.5f);
        env->position.z = from[2] + f * (to[2] - from[2]) + rndf_range(&env->rng, -0.3f, 0.3f);
        init_yaw = env->gate_yaws[gi] + rndf_range(&env->rng, -0.5f, 0.5f);
        init_pitch = rndf_range(&env->rng, -0.15f, 0.15f);
        env->velocity.x = rndf_range(&env->rng, -0.5f, 0.5f);
        env->velocity.y = rndf_range(&env->rng, -0.5f, 0.5f);
        env->velocity.z = rndf_range(&env->rng, -0.5f, 0.5f);
    } else {
        env->target_gate_idx = 0;
        env->position.x = env->start_position[0] + rndf_range(&env->rng, -0.5f, 0.5f);
        env->position.y = env->start_position[1] + rndf_range(&env->rng, -0.5f, 0.5f);
        env->position.z = env->start_position[2] + rndf_range(&env->rng, 0.0f, 0.3f);
        init_yaw = env->gate_yaws[0] + rndf_range(&env->rng, -0.3f, 0.3f);
        init_pitch = rndf_range(&env->rng, -0.35f, 0.35f);
        env->velocity.x = 0.0f;
        env->velocity.y = 0.0f;
        env->velocity.z = 0.0f;
    }

    // quat = qz(yaw) * qy(pitch)
    {
        float cy2 = cosf(init_yaw * 0.5f), sy2 = sinf(init_yaw * 0.5f);
        float cp2 = cosf(init_pitch * 0.5f), sp2 = sinf(init_pitch * 0.5f);
        env->quaternion = (Quat){cy2 * cp2, -sy2 * sp2, cy2 * sp2, sy2 * cp2};
    }

    env->angular_velocity.x = rndf_range(&env->rng, -0.1f, 0.1f);
    env->angular_velocity.y = rndf_range(&env->rng, -0.1f, 0.1f);
    env->angular_velocity.z = rndf_range(&env->rng, -0.1f, 0.1f);

    env->prev_position = env->position;
    env->prev_dist_to_gate = dist_to_gate(env, env->target_gate_idx);
}

// ============================================================================
// c_reset, c_step, c_render, c_close
// ============================================================================

void c_reset(DroneRaceEnv *env) {
    reset_agent(env);
    compute_observations(env);
}

// Direct motor actions: actions = per-rotor commands in [-1, 1], mapped
// hover-centered to rpm: a = 0 -> hover rpm fraction
// (sqrt(m g / (4 c2)) / MAX_RPM ~ 0.726), piecewise linear to 0 at a = -1
// and MAX_RPM at a = +1, so the full actuator range stays reachable with
// no saturation dead zones and the neutral-init policy starts at hover.
// Deployment must use the same map.
#define DR_HOVER_FRAC 0.2124f

void c_step(DroneRaceEnv *env) {
    env->rewards[0] = 0.0f;
    env->terminals[0] = 0.0f;

    if (dr_logging(env) && env->tick == 0) {
        g_log_ep++;
        fprintf(g_traj_fp, "G %d %d %.3f", g_log_ep, env->num_gates,
                env->gate_hole_size);
        for (int i = 0; i < env->num_gates; i++) {
            fprintf(g_traj_fp, " %.3f %.3f %.3f", env->gate_positions[i][0],
                    env->gate_positions[i][1], env->gate_positions[i][2]);
        }
        fprintf(g_traj_fp, "\n");
    }

    float actions_0_1[4];
    float d_action = 0.0f;  // sum |a - prev_a| for the action-rate (jerk) penalty
    for (int i = 0; i < 4; i++) {
        float a = clampf(env->actions[i], -1.0f, 1.0f);
        d_action += fabsf(a - env->prev_action[i]);
        env->prev_action[i] = a;
        float frac = a < 0.0f ? DR_HOVER_FRAC * (a + 1.0f)
                              : DR_HOVER_FRAC + (1.0f - DR_HOVER_FRAC) * a;
        actions_0_1[i] = DR_MAX_RPM * frac;
    }

    float prog = 0.0f;
    int passes = 0;
    bool gate_collision = false, deadzone = false;

    float d0 = dist_to_gate(env, env->target_gate_idx);
    env->prev_position = env->position;
    physics_step(env, actions_0_1);
    prog = d0 - dist_to_gate(env, env->target_gate_idx);

    GateEvents ev = detect_gate_events(env);
    gate_collision = ev.gate_collision;
    deadzone = ev.in_gate_deadzone;
    if (ev.gate_passed) {
        passes = 1;
        env->target_gate_idx = (env->target_gate_idx + 1) % env->num_gates;
    }

    bool ground_collision = env->position.z < 0.0f;
    bool oob = env->position.x < 370.0f || env->position.x > 580.0f ||
               env->position.y < 60.0f || env->position.y > 130.0f ||
               env->position.z > 60.0f ||
               fabsf(env->angular_velocity.x) > 1000.0f ||
               fabsf(env->angular_velocity.y) > 1000.0f ||
               fabsf(env->angular_velocity.z) > 1000.0f;

    bool terminal = gate_collision || ground_collision || oob;
    bool truncated = env->tick >= env->max_episode_length - 1;

    // Alive bonus instead of the reference time penalty: with 23-37 m gate
    // spacing, zero-progress flight is unavoidable for long stretches, and
    // a per-step penalty plus discounting makes crashing immediately optimal
    // (-10 now beats -0.03/step plus -10 later). Bonus ordering: racing
    // (progress + gates) >> hovering alive >> crashing.
    // Progress coeff 1.0 (was 10): at 28 m gates, 10x telescopes to +280/gate
    // approach, which dwarfs the +10 pass so approach-then-crash ~= threading.
    // At 1.0, per-gate approach ~+28, thread +10, crash -5 -> threading wins.
    float omega_norm = norm3(env->angular_velocity);
    // Action-rate (jerk) penalty: smoother motor commands -> less aggressive
    // over-correction, which transfers better to the deploy's real dynamics
    // (the aggressive sweep policy tipped over on takeoff in DCL/betaflight).
    float reward = 1.0f * prog - 0.0005f * omega_norm - 0.01f * d_action + 0.005f;
    // Ground-proximity penalty (v5/v7 base = BEST so far, 1.19 gates @52M). v6's
    // gate-relative floor over-suppressed descent (drone flew high -> OOB 0.4, gates
    // collapsed to 0.15), so reverted to this. Lowest gate z=3.8 so z<2 = diving at the
    // floor; cut ground_coll only modestly but raised gates 0.97->1.19.
    if (env->position.z < 2.0f) {
        reward -= 0.1f * (2.0f - env->position.z);
    }

    if (deadzone && passes == 0) {
        reward = -0.1f;
    }
    reward += 30.0f * (float)passes;
    if (terminal) {
        reward = -5.0f;  // softer (was -10): far-off discounted +10 must not be dominated by an immediate crash
    }
    env->log.gates_passed += (float)passes;

    env->prev_dist_to_gate = dist_to_gate(env, env->target_gate_idx);

    env->tick++;
    env->cumulative_reward += reward;
    env->rewards[0] = reward;

    if (dr_logging(env)) {
        fprintf(g_traj_fp, "S %d %d %.4f %.4f %.4f %.5f %.5f %.5f %.5f %d %d %d\n",
                g_log_ep, env->tick, env->position.x, env->position.y,
                env->position.z, env->quaternion.w, env->quaternion.x,
                env->quaternion.y, env->quaternion.z, env->target_gate_idx,
                passes, (terminal || truncated) ? 1 : 0);
        if (terminal || truncated) fflush(g_traj_fp);
    }

    if (terminal || truncated) {
        env->terminals[0] = 1.0f;
        env->log.episode_return += env->cumulative_reward;
        env->log.episode_length += (float)env->tick;
        if (gate_collision) env->log.gate_collisions += 1.0f;
        if (ground_collision) env->log.ground_collisions += 1.0f;
        if (oob) env->log.oob += 1.0f;
        if (truncated && !terminal) env->log.timeout += 1.0f;
        env->log.n += 1.0f;

        reset_agent(env);
    }

    compute_observations(env);
}

#ifndef DR_HAS_RENDER
void c_render(DroneRaceEnv *env) {
    g_log_env = env;
    if (g_traj_fp == NULL) {
        const char *p = getenv("DR_TRAJ_LOG");
        if (p) g_traj_fp = fopen(p, "w");
    }
    (void)env;
}
#endif

void c_close(DroneRaceEnv *env) {
    free(env->gate_pos_rel);
    free(env->gate_yaw_rel);
}
