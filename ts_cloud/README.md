# Cloud training (vast.ai + S3)

Run a `puffer_gate` training job or Protein sweep on a rented interruptible RTX 4090 (~1.5M
decisions/s, 4.2x a 5060 Ti; ~$0.10-0.25/h).  Used for the 2026-12-11 gate-racing runs
(flap_simulation docs/controllers.md 5l).

## Once: a public-read bucket

The instance downloads with plain `curl` and holds no credentials.  Anything in the bucket is
public, so put only what you are happy to publish there.

```bash
aws s3api create-bucket --bucket MY-BUCKET --region us-west-1 --create-bucket-configuration LocationConstraint=us-west-1
aws s3api delete-public-access-block --bucket MY-BUCKET
aws s3api put-bucket-policy --bucket MY-BUCKET --policy '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":"*","Action":"s3:GetObject","Resource":"arn:aws:s3:::MY-BUCKET/*"}]}'
```

## A job

```bash
export BUCKET=MY-BUCKET
ts_cloud/bundle.sh [ocean/tailsitter/courses/train300.dat ts_distill5/INIT.bin]   # upload once per code change
ID=$(ts_cloud/launch.sh ts_cloud/jobs/gate_proc.env job_train.sh gate_proc)      # or a jobs/*.env with job_sweep.sh
vastai logs $ID --tail 50 | grep '\[run'                                          # progress every 2 min (sweeps: 5)
~/.local/share/vastai/current/bin/python ts_cloud/fetch.py $ID results/           # after "[run ...] DONE"
vastai destroy instance $ID -y                                                    # billing stops here
```

A job is a `jobs/*.env` file sourced on the instance: `BUILD_FLAGS`, and `TOTAL` + `TRAIN_ARGS`
(job_train.sh) or `SWEEP_ARGS` (job_sweep.sh), optionally `INIT` / `COURSES` (files uploaded by
bundle.sh).  Results come back through the container log: progress lines, a sweep's trials and
their parameters, and checkpoints (every 10th and the last for training; the best `TOP` trials'
last for a sweep) as base64.

## What went wrong before (and is handled now)

- **Hosts with no network.**  Two of five hosts (Vietnam, Hong Kong) downloaded under 1 MB in
  20 min.  launch.sh skips Hong Kong / mainland China offers and keeps an instance only once its
  apt stage finishes (4 min limit).
- **The image has no curl.**  The args command installs it first.
- **Build dependencies** beyond the CUDA devel image: clang, ccache, libomp-dev (`-lomp5`),
  libgl1-mesa-dev and the X11 dev headers (raylib), NCCL / cuDNN from pip, and
  `/usr/local/cuda/lib64/stubs` for `-lnvidia-ml`.  `ts_build.sh` hides the linker's message;
  the job calls build.sh directly and prints the errors.
- **Preemption restarts the container**, which reruns the job script.  Every stage skips if done;
  training resumes from its newest checkpoint.  A sweep cannot resume and starts over (sweep 1 ran
  ~2.3 h instead of ~1 h for this).
- **`vastai logs`** cuts lines at 500 characters and cannot serve much more than ~10K lines (the
  service times out); base64 goes out in lines of 400 and only the checkpoints needed.  Its CLI
  waits 9 s for the log file; fetch.py waits longer.
- **`vastai destroy`** asks for confirmation; pass `-y`.
- **Presigned upload URLs** in a script in a public bucket would let anyone write those keys --
  the reason results come back through the log instead.
- **Per-trial overhead:** each sweep trial reloads train300.dat (760 MB, ~1-2 min).
