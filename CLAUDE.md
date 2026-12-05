# PufferLib

C environments, CUDA PPO backend, no PyTorch in the hot path.

## Build

```bash
./local/build.sh <env>           # bf16, Python binding (.so)
./local/build.sh <env> --float   # float32, required for eval
./build.sh <env> --fast          # standalone executable
```

## Train / eval

```bash
puffer train <env>
puffer eval <env> --load-model-path latest
```

Config: `config/ocean/<env>.ini` overrides `config/default.ini`.

## Env structure

`ocean/<env>/`: `<env>.h` (all logic), `binding.c` (glue), `config.ini` (symlink).

**Struct must start with:**
```c
float *observations, *actions, *rewards, *terminals;
int num_agents;
Log log;
unsigned int rng;
```

**Log must end with `float n`** and include `float score` — wandb logging is silently skipped if `env/score` is missing from `my_log`.

**binding.c:**
```c
#include "<env>.h"
#define OBS_SIZE <n>
#define NUM_ATNS <n>
#define ACT_SIZES {<n>, ...}   // all-1s = continuous, otherwise discrete
#define OBS_TENSOR_T FloatTensor  // or ByteTensor
#define Env MyEnv
#include "vecenv.h"

void my_init(Env *env, Dict *kwargs) { /* dict_get(kwargs, "key")->value */ }
void my_log(Log *log, Dict *out) { /* dict_set(out, "score", ...) always required */ }
```

## Rendering

Real `c_render` lives in `render.h`. Opt in from `binding.c`:
```c
#define DR_HAS_RENDER
#include "<env>.h"
#include "render.h"
```
Guard the stub in `<env>.h` with `#ifndef DR_HAS_RENDER`. Never call `c_render` from worker threads.

## Gotchas

- **logstd bug (fixed):** In `src/pufferlib.cu` `ppo_loss_compute`, continuous `logstd` must be indexed as `a.logstd[h]`, not `a.logstd[logits_base + h * stride]`.
- **eval uses `horizon=1`** (set in `pufferl.py`) so render happens every step.
- **bf16 vs float32:** default build is bf16; eval requires `--float`.

## tailsitter notes
- Sweep trials are `multiprocessing.spawn` children: killing the `pufferl sweep` parent orphans them; kill the children too.
- Sweeps print no dashboard; results land in logs/tailsitter/<run_id>.json, final weights in checkpoints/tailsitter/<run_id>/.
