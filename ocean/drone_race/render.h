#pragma once
// render.h must be included AFTER drone_race.h
// (drone_race.h must be included first to define DroneRaceEnv, Vec3, etc.)
#include "raylib.h"

#define DR_TRAIL_LENGTH 200
#define DR_WIDTH  1280
#define DR_HEIGHT 720

typedef struct {
    Vec3 pos[DR_TRAIL_LENGTH];
    int index;
    int count;
} DrTrail;

typedef struct {
    Camera3D camera;
    float camera_distance;
    float camera_azimuth;
    float camera_elevation;
    bool is_dragging;
    Vector2 last_mouse_pos;
    DrTrail trail;
} DrClient;

static void dr_update_camera(DrClient *c) {
    float r = c->camera_distance;
    float az = c->camera_azimuth;
    float el = c->camera_elevation;
    c->camera.position = (Vector3){r*cosf(el)*cosf(az), r*cosf(el)*sinf(az), r*sinf(el)};
    c->camera.target   = (Vector3){0, 0, 0};
}

static void dr_handle_camera(DrClient *c) {
    Vector2 mp = GetMousePosition();
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT))  { c->is_dragging = true;  c->last_mouse_pos = mp; }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) { c->is_dragging = false; }
    if (c->is_dragging && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        float sens = 0.005f;
        c->camera_azimuth   -= (mp.x - c->last_mouse_pos.x) * sens;
        c->camera_elevation += (mp.y - c->last_mouse_pos.y) * sens;
        c->camera_elevation  = clampf(c->camera_elevation, -(float)M_PI/2+0.1f, (float)M_PI/2-0.1f);
        c->last_mouse_pos = mp;
        dr_update_camera(c);
    }
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        c->camera_distance = clampf(c->camera_distance - wheel * 2.0f, 5.0f, 200.0f);
        dr_update_camera(c);
    }
}

static DrClient *dr_make_client(void) {
    DrClient *c = (DrClient *)calloc(1, sizeof(DrClient));
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(DR_WIDTH, DR_HEIGHT, "PufferLib Drone Race");
    SetTargetFPS(60);
    c->camera_distance  = 20.0f;
    c->camera_azimuth   = 0.0f;
    c->camera_elevation = 0.3f;
    c->camera.up         = (Vector3){0, 0, 1};
    c->camera.fovy       = 60.0f;
    c->camera.projection = CAMERA_PERSPECTIVE;
    dr_update_camera(c);
    return c;
}

void c_render(DroneRaceEnv *env) {
    g_log_env = env;
    if (g_traj_fp == NULL) {
        const char *p = getenv("DR_TRAJ_LOG");
        if (p) g_traj_fp = fopen(p, "w");
    }
    if (env->client == NULL) {
        env->client = dr_make_client();
    }

    if (WindowShouldClose() || IsKeyDown(KEY_ESCAPE)) {
        c_close(env);
        exit(0);
    }

    DrClient *c = (DrClient *)env->client;

    // Update trail
    DrTrail *trail = &c->trail;
    trail->pos[trail->index] = env->position;
    trail->index = (trail->index + 1) % DR_TRAIL_LENGTH;
    if (trail->count < DR_TRAIL_LENGTH) trail->count++;
    if (env->terminals[0]) { trail->index = 0; trail->count = 0; }

    dr_handle_camera(c);

    // Make camera follow drone
    c->camera.target = (Vector3){env->position.x, env->position.y, env->position.z};
    float r = c->camera_distance;
    float az = c->camera_azimuth;
    float el = c->camera_elevation;
    c->camera.position = (Vector3){
        env->position.x + r*cosf(el)*cosf(az),
        env->position.y + r*cosf(el)*sinf(az),
        env->position.z + r*sinf(el)
    };

    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    BeginMode3D(c->camera);

    // Draw all gates
    for (int i = 0; i < env->num_gates; i++) {
        Color c_col = (i == env->target_gate_idx)
            ? (Color){255, 200, 0, 255}
            : (Color){100, 100, 100, 180};
        float gx = env->gate_positions[i][0];
        float gy = env->gate_positions[i][1];
        float gz = env->gate_positions[i][2];
        float yaw = env->gate_yaws[i];
        float cy = cosf(yaw), sy = sinf(yaw);
        float ho = env->gate_outer_size / 2.0f;
        float hh = env->gate_hole_size / 2.0f;
        float ts[4][2] = {{-hh,-hh},{hh,-hh},{hh,hh},{-hh,hh}};
        float to[4][2] = {{-ho,-ho},{ho,-ho},{ho,ho},{-ho,ho}};
        Vector3 ih[4], oh[4];
        for (int j = 0; j < 4; j++) {
            ih[j] = (Vector3){gx - sy*ts[j][0], gy + cy*ts[j][0], gz + ts[j][1]};
            oh[j] = (Vector3){gx - sy*to[j][0], gy + cy*to[j][0], gz + to[j][1]};
        }
        Color hole_col = (i == env->target_gate_idx)
            ? (Color){0, 255, 100, 255} : (Color){80, 160, 80, 180};
        for (int j = 0; j < 4; j++) {
            DrawLine3D(ih[j], ih[(j+1)%4], hole_col);
            DrawLine3D(oh[j], oh[(j+1)%4], c_col);
            DrawLine3D(ih[j], oh[j], c_col);
        }
        (void)c_col;
    }

    // Draw drone body
    Vector3 drone_pos = {env->position.x, env->position.y, env->position.z};
    DrawSphere(drone_pos, 0.08f, WHITE);

    // Draw rotors
    float arm = 0.14f;
    Vec3 rotor_offsets[4] = {
        {-arm, -arm, 0}, {arm, -arm, 0}, {-arm, arm, 0}, {arm, arm, 0}
    };
    for (int i = 0; i < 4; i++) {
        Vec3 wo = quat_rotate(env->quaternion, rotor_offsets[i]);
        Vector3 rp = {drone_pos.x+wo.x, drone_pos.y+wo.y, drone_pos.z+wo.z};
        float rpm_frac = env->rotor_speeds[i] / DR_MAX_RPM;
        Color rc = ColorFromHSV(200.0f, 0.8f, 0.4f + 0.6f*rpm_frac);
        DrawSphere(rp, 0.04f, rc);
        DrawCylinderEx(drone_pos, rp, 0.01f, 0.01f, 4, DARKGRAY);
    }

    // Velocity arrow
    float vlen = norm3(env->velocity);
    if (vlen > 0.2f) {
        Vector3 vel_end = {
            drone_pos.x + env->velocity.x * 0.1f,
            drone_pos.y + env->velocity.y * 0.1f,
            drone_pos.z + env->velocity.z * 0.1f,
        };
        DrawLine3D(drone_pos, vel_end, MAGENTA);
    }

    // Trail
    if (trail->count > 2) {
        for (int j = 0; j < trail->count - 1; j++) {
            int i0 = (trail->index - j - 1 + DR_TRAIL_LENGTH) % DR_TRAIL_LENGTH;
            int i1 = (trail->index - j - 2 + DR_TRAIL_LENGTH) % DR_TRAIL_LENGTH;
            float alpha = (float)(DR_TRAIL_LENGTH - j) / (float)trail->count * 0.8f;
            DrawLine3D(
                (Vector3){trail->pos[i0].x, trail->pos[i0].y, trail->pos[i0].z},
                (Vector3){trail->pos[i1].x, trail->pos[i1].y, trail->pos[i1].z},
                ColorAlpha((Color){0, 187, 187, 255}, alpha));
        }
    }

    // Ground plane grid
    for (int i = -5; i <= 5; i++) {
        DrawLine3D((Vector3){i*10.0f, -50.0f, 0}, (Vector3){i*10.0f, 50.0f, 0}, (Color){40,60,40,255});
        DrawLine3D((Vector3){-50.0f, i*10.0f, 0}, (Vector3){50.0f, i*10.0f, 0}, (Color){40,60,40,255});
    }

    EndMode3D();

    DrawText("Drone Race", 10, 10, 20, WHITE);
    DrawText(TextFormat("Gate: %d/%d", env->target_gate_idx, env->num_gates), 10, 35, 16, YELLOW);
    DrawText(TextFormat("Pos: %.1f %.1f %.1f", env->position.x, env->position.y, env->position.z), 10, 55, 16, WHITE);
    DrawText(TextFormat("Speed: %.1f m/s", norm3(env->velocity)), 10, 75, 16, WHITE);
    DrawText("Left drag: rotate | Scroll: zoom", 10, DR_HEIGHT-25, 14, GRAY);

    EndDrawing();
}

void c_close_client(DroneRaceEnv *env) {
    if (env->client) {
        CloseWindow();
        free(env->client);
        env->client = NULL;
    }
}
