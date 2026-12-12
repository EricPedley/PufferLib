#!/bin/bash
# A training job on a rented GPU (vast.ai, args mode: this script's stdout is the container log).
# Run on the instance as:  curl -s $BASE/job_train.sh | BASE=$BASE bash
# with $BASE/job.env (from launch.sh) setting:
#   BUILD_FLAGS  e.g. "-DTS_WIND_OBS -DTS_GATE -DTS_GATE_PROC -DWP_NOSPEED"
#   TOTAL        decisions to train in all (resumes across preemptions)
#   TRAIN_ARGS   ./puffer_gate train arguments (without total_timesteps / load_model_path)
#   INIT         (optional) a policy file in $BASE to start from
#   COURSES      (optional) a courses file in $BASE (TAILSITTER_COURSES)
#   KEEP_EVERY   (optional, 10) return every Nth checkpoint and the last
# Re-entrant: an interruptible instance restarted after a preemption reruns this; every stage
# skips if done, training resumes from its newest checkpoint, a finished job only re-prints.
# Results go back in the log (no credentials on the box): progress lines, then the checkpoints
# as base64 between =====CKPTS_BEGIN===== / =====CKPTS_END===== in lines of 400 (vastai logs
# cuts lines at 500 characters and cannot serve much more than ~10K lines).
say() { echo "[run $(date -u +%H:%M:%S)] $*"; }
: "${BASE:?BASE (the bucket URL) is required}"
cd /root && curl -s -o job.env "$BASE/job.env" && source job.env
say start
if [ ! -x /root/PufferLib5/puffer_gate ]; then
  export DEBIAN_FRONTEND=noninteractive
  say apt; apt-get install -y -qq python3 python3-pip clang ccache unzip libomp-dev libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev >/dev/null 2>&1
  say "apt done: $(which clang python3 pip3 | tr '\n' ' ')"
  pip3 install -q nvidia-nccl-cu12 nvidia-cudnn-cu12 2>&1 | tail -2; say pip done
  cd /root && curl -s "$BASE/src.tar.gz" | tar xz; say src done
  cd /root/PufferLib5
  [ -n "$COURSES" ] && mkdir -p ocean/tailsitter/courses && curl -s -o "ocean/tailsitter/courses/$COURSES" "$BASE/$COURSES"
  [ -n "$INIT" ] && curl -s -o "$INIT" "$BASE/$INIT"
  say "downloaded: $(ls -la ocean/tailsitter/courses/$COURSES $INIT 2>/dev/null | awk '{print $9, $5}' | tr '\n' ' ')"
  NV=$(python3 -c "import nvidia.nccl, os; print(os.path.dirname(nvidia.nccl.__path__[0]))")
  mkdir -p local/lib; ln -sf $NV/nccl/lib/libnccl.so.2 local/lib/libnccl.so; ln -sf $NV/cudnn/lib/libcudnn.so.9 local/lib/libcudnn.so
  { echo "export CPATH=$NV/nccl/include:$NV/cudnn/include"
    echo "export LIBRARY_PATH=/root/PufferLib5/local/lib:$NV/nccl/lib:$NV/cudnn/lib:/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs"
    echo "export LD_LIBRARY_PATH=$NV/nccl/lib:$NV/cudnn/lib"
    echo "export PATH=/usr/local/cuda/bin:\$PATH"; } > local/env.sh
  python3 ocean/tailsitter/gen_gpu.py && python3 ocean/tailsitter/gen_wp_gpu.py
  say building; source local/env.sh
  NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math $BUILD_FLAGS" \
    ./build.sh tailsitter puffer_gate --cu --float > build.log 2>&1
  grep -iE "undefined reference|cannot find|error|Built" build.log | sort -u | head -25 | sed 's/^/[build] /'
  [ -x puffer_gate ] || { say BUILD_FAILED; sleep infinity; }
fi
cd /root/PufferLib5; source local/env.sh
if [ ! -f /root/finished ]; then
  DONE=0; LOAD=""; [ -n "$INIT" ] && LOAD="--base.load_model_path=$PWD/$INIT"
  for d in $(ls -tr checkpoints/tailsitter 2>/dev/null); do
    c=$(ls checkpoints/tailsitter/$d | sort | tail -1); [ -n "$c" ] || continue
    DONE=$((DONE + 10#${c%.bin})); LOAD="--base.load_model_path=$PWD/checkpoints/tailsitter/$d/$c"
  done
  LEFT=$((TOTAL - DONE))
  say "training: done $DONE left $LEFT $LOAD"
  ( while sleep 120; do say "progress: $(sed 's/\x1b\[[0-9;]*[mH]//g' gate.log | grep -a 'Steps \|SPS\|score\|crashes_per\|good_gates' | tail -5 | tr -s ' ' | tr -d '|' | tr '\n' ' ' | cut -c1-450)"; done ) &
  SYNC=$!
  [ -n "$COURSES" ] && export TAILSITTER_COURSES=$PWD/ocean/tailsitter/courses/$COURSES
  [ $LEFT -gt 20000000 ] && stdbuf -oL ./puffer_gate train $LOAD \
    --train.total_timesteps=$LEFT $TRAIN_ARGS >> gate.log 2>&1
  kill $SYNC; touch /root/finished
fi
say "final: $(sed 's/\x1b\[[0-9;]*[mH]//g' gate.log | grep -a 'Steps \|score\|good_gates\|crashes_per' | tail -4 | tr -s ' ' | tr -d '|' | tr '\n' ' ' | cut -c1-450)"
mkdir -p /root/keep; for d in checkpoints/tailsitter/*/; do
  ls $d | sort | awk -v k=${KEEP_EVERY:-10} 'NR%k==0' | while read c; do cp $d$c /root/keep/$(basename $d)_$c; done
  c=$(ls $d | sort | tail -1); cp $d$c /root/keep/$(basename $d)_$c; done
echo "=====CKPTS_BEGIN====="; tar czf - -C /root keep | base64 -w 400; echo "=====CKPTS_END====="
say DONE
sleep infinity
